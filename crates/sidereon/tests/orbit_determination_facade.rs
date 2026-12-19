//! Orbit fitting through `sidereon::orbit_determination`.
//!
//! Each fit runs once through the facade path and once through
//! `sidereon_core::orbit_determination`; the results are compared bit for bit.

use sidereon::astro::math::least_squares::{SolveOptions, TrustRegionSolve};
use sidereon::astro::state::CartesianState;
use sidereon::astro::time::{Instant, TimeScale, ValidityMode};
use sidereon::astro::{coe2rv, ClassicalElements, OrbitType};
use sidereon::ephemeris::PreciseEphemerisSample;
use sidereon::orbit_determination as facade;
use sidereon::{ForceModelKind, GnssSatelliteId, GnssSystem};
use sidereon_core::orbit_determination as engine;

/// Earth's gravitational parameter, km^3/s^2 (IERS Conventions 2010).
const MU_KM3_S2: f64 = 398_600.441_8;

fn gps(prn: u8) -> GnssSatelliteId {
    GnssSatelliteId::new(GnssSystem::Gps, prn).expect("valid GPS satellite")
}

fn state_bits(state: &CartesianState) -> [u64; 7] {
    let [x, y, z] = state.position_array();
    let [vx, vy, vz] = state.velocity_array();
    [state.epoch_tdb_seconds, x, y, z, vx, vy, vz].map(f64::to_bits)
}

/// Three positions of a satellite moving along +Y at GPS altitude, 30 s apart.
fn short_arc(sat: GnssSatelliteId) -> [PreciseEphemerisSample; 3] {
    [0_i128, 30, 60].map(|t_s| {
        PreciseEphemerisSample::new(
            sat,
            Instant::from_nanos(TimeScale::Tdb, t_s * 1_000_000_000),
            [26_560_000.0, 1935.0 * t_s as f64, 0.0],
            None,
        )
    })
}

fn assert_reports_match(
    through_facade: &facade::OrbitFitReport,
    through_engine: &engine::OrbitFitReport,
    sat: GnssSatelliteId,
    label: &str,
) {
    assert_eq!(through_facade, through_engine, "{label}");
    let facade_fit = &through_facade.fits[&sat];
    let engine_fit = &through_engine.fits[&sat];
    assert_eq!(
        state_bits(&facade_fit.initial_state),
        state_bits(&engine_fit.initial_state),
        "{label}: state"
    );
    assert_eq!(
        facade_fit.fit_rms_3d_m.to_bits(),
        engine_fit.fit_rms_3d_m.to_bits(),
        "{label}: fit RMS"
    );
    assert_eq!(
        through_facade.ledger.per_sat[&sat].rms_3d_m.to_bits(),
        through_engine.ledger.per_sat[&sat].rms_3d_m.to_bits(),
        "{label}: ledger RMS"
    );
}

#[test]
fn estimator_selection_matches_the_engine() {
    let sat = gps(3);
    let samples = short_arc(sat);
    assert_eq!(
        facade::OrbitFitEstimator::default(),
        facade::OrbitFitEstimator::Auto
    );

    let estimators = [
        (
            facade::OrbitFitEstimator::Auto,
            engine::OrbitFitEstimator::Auto,
        ),
        (
            facade::OrbitFitEstimator::NormalizedQr,
            engine::OrbitFitEstimator::NormalizedQr,
        ),
        (
            facade::OrbitFitEstimator::TrustRegion,
            engine::OrbitFitEstimator::TrustRegion,
        ),
    ];
    for (facade_estimator, engine_estimator) in estimators {
        assert_eq!(facade_estimator, engine_estimator);
        let label = format!("{facade_estimator:?}");

        let mut facade_options = facade::OrbitFitOptions::default();
        facade_options.force_model = ForceModelKind::two_body();
        facade_options.estimator = facade_estimator;
        let mut engine_options = engine::OrbitFitOptions::default();
        engine_options.force_model = ForceModelKind::two_body();
        engine_options.estimator = engine_estimator;

        let through_facade =
            facade::fit_precise_ephemeris_sample_orbit(&samples, sat, &facade_options)
                .expect("fit through the facade");
        let through_engine =
            engine::fit_precise_ephemeris_sample_orbit(&samples, sat, &engine_options)
                .expect("fit through the engine");
        assert_reports_match(&through_facade, &through_engine, sat, &label);
        assert_eq!(through_facade.fits[&sat].geometry_quality.rank, 6);

        let validated = facade::fit_precise_ephemeris_sample_orbit_with_validity(
            &samples,
            sat,
            &facade_options,
            ValidityMode::Strict,
        )
        .expect("validated fit through the facade");
        assert_reports_match(&validated.value, &through_engine, sat, &label);

        let seed = through_facade.fits[&sat].initial_state;
        let seeded_facade = facade::fit_precise_ephemeris_sample_orbit_with_initial_state(
            &samples,
            sat,
            seed,
            &facade_options,
        )
        .expect("seeded fit through the facade");
        let seeded_engine = engine::fit_precise_ephemeris_sample_orbit_with_initial_state(
            &samples,
            sat,
            seed,
            &engine_options,
        )
        .expect("seeded fit through the engine");
        assert_reports_match(&seeded_facade, &seeded_engine, sat, &label);
    }
}

#[test]
fn trust_region_options_match_the_engine() {
    let sat = gps(3);
    let samples = short_arc(sat);

    // The option struct `ephemeris` re-exports is the one this module defines.
    let from_ephemeris: sidereon::ephemeris::OrbitFitOptions = facade::OrbitFitOptions::default();
    assert_eq!(from_ephemeris.estimator, facade::OrbitFitEstimator::Auto);

    let mut solver_options = SolveOptions::default();
    solver_options.gtol = 1.0e-13;
    solver_options.ftol = 1.0e-13;
    solver_options.xtol = 1.0e-13;
    solver_options.max_nfev = 600;

    for linear_solve in [
        TrustRegionSolve::OwnedGaussianFirstTie,
        TrustRegionSolve::default(),
    ] {
        let mut facade_options = facade::OrbitFitOptions::trust_region(linear_solve);
        assert_eq!(
            facade_options.estimator,
            facade::OrbitFitEstimator::TrustRegion
        );
        facade_options.force_model = ForceModelKind::two_body();
        facade_options.solver_options = solver_options;
        let mut engine_options = engine::OrbitFitOptions::trust_region(linear_solve);
        engine_options.force_model = ForceModelKind::two_body();
        engine_options.solver_options = solver_options;

        let through_facade =
            facade::fit_precise_ephemeris_sample_orbit(&samples, sat, &facade_options)
                .expect("trust-region fit through the facade");
        let through_engine =
            engine::fit_precise_ephemeris_sample_orbit(&samples, sat, &engine_options)
                .expect("trust-region fit through the engine");
        assert_reports_match(
            &through_facade,
            &through_engine,
            sat,
            &format!("{linear_solve:?}"),
        );
    }
}

/// Positions of a circular two-body orbit in GCRF, 300 s apart, each moved
/// radially by a fixed sequence of centimetre-level offsets.
fn inertial_arc() -> Vec<facade::InertialPositionSample> {
    const RADIUS_KM: f64 = 7078.0;
    const OFFSETS_M: [f64; 9] = [0.02, -0.01, 0.03, -0.02, 0.01, -0.03, 0.02, -0.01, 0.01];
    let rate_rad_s = (MU_KM3_S2 / (RADIUS_KM * RADIUS_KM * RADIUS_KM)).sqrt();
    OFFSETS_M
        .iter()
        .enumerate()
        .map(|(index, offset_m)| {
            let t_s = 300 * index as i128;
            let elements = ClassicalElements {
                p: RADIUS_KM,
                a: RADIUS_KM,
                ecc: 0.0,
                incl: 0.9,
                raan: 0.3,
                argp: f64::NAN,
                nu: f64::NAN,
                arglat: rate_rad_s * t_s as f64,
                truelon: f64::NAN,
                lonper: f64::NAN,
                orbit_type: OrbitType::CircularInclined,
            };
            let (position_km, _) =
                coe2rv(&elements, MU_KM3_S2).expect("circular inclined elements");
            let scale = 1000.0 * (1.0 + offset_m / (RADIUS_KM * 1000.0));
            facade::InertialPositionSample {
                epoch: Instant::from_nanos(TimeScale::Tdb, t_s * 1_000_000_000),
                position_gcrf_m: position_km.map(|x| x * scale),
            }
        })
        .collect()
}

fn assert_formal_fits_match(
    through_facade: &facade::FormalOrbitParameterFit,
    through_engine: &engine::FormalOrbitParameterFit,
    label: &str,
) {
    assert_eq!(through_facade, through_engine, "{label}");
    assert_eq!(
        state_bits(&through_facade.fit.initial_state),
        state_bits(&through_engine.fit.initial_state),
        "{label}: state"
    );
    assert_eq!(
        through_facade.evaluations, through_engine.evaluations,
        "{label}"
    );
    let facade_covariance: &facade::FormalOrbitParameterCovariance = through_facade
        .formal_covariance
        .as_ref()
        .expect("formal covariance through the facade");
    let engine_covariance: &engine::FormalOrbitParameterCovariance = through_engine
        .formal_covariance
        .as_ref()
        .expect("formal covariance through the engine");
    let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(facade_covariance.matrix.as_slice()),
        bits(engine_covariance.matrix.as_slice()),
        "{label}: formal covariance"
    );
    assert_eq!(
        bits(facade_covariance.correlation.as_slice()),
        bits(engine_covariance.correlation.as_slice()),
        "{label}: correlation"
    );
    assert_eq!(
        facade_covariance.variance_factor.map(f64::to_bits),
        engine_covariance.variance_factor.map(f64::to_bits),
        "{label}: variance factor"
    );
    assert_eq!(
        facade_covariance.degrees_of_freedom, engine_covariance.degrees_of_freedom,
        "{label}"
    );
    for name in facade::STATE_PARAMETER_NAMES {
        assert_eq!(
            through_facade.sigma(name).map(f64::to_bits),
            through_engine.sigma(name).map(f64::to_bits),
            "{label}: sigma of {name}"
        );
    }
}

#[test]
fn inertial_formal_covariance_fits_match_the_engine() {
    let sat = gps(3);
    let samples = inertial_arc();
    assert_eq!(
        facade::OrbitParameterEstimator::default(),
        facade::OrbitParameterEstimator::NormalizedQr(facade::NormalizedQrOptions::default())
    );

    let mut tight = facade::NormalizedQrOptions::default();
    tight.max_evaluations = 60;
    let estimators = [
        facade::OrbitParameterEstimator::NormalizedQr(facade::NormalizedQrOptions::default()),
        facade::OrbitParameterEstimator::NormalizedQr(tight),
        facade::OrbitParameterEstimator::ColumnScaled,
    ];
    for estimator in estimators {
        let label = format!("{estimator:?}");
        let mut facade_options = facade::OrbitParameterFitOptions::default();
        facade_options.force_model = ForceModelKind::two_body();
        facade_options.estimator = estimator.clone();
        let mut engine_options = engine::OrbitParameterFitOptions::default();
        engine_options.force_model = ForceModelKind::two_body();
        engine_options.estimator = estimator;

        let through_facade = facade::fit_inertial_orbit_parameters_with_formal_covariance(
            &samples,
            sat,
            None,
            &facade_options,
        )
        .expect("formal fit through the facade");
        let through_engine = engine::fit_inertial_orbit_parameters_with_formal_covariance(
            &samples,
            sat,
            None,
            &engine_options,
        )
        .expect("formal fit through the engine");
        assert_formal_fits_match(&through_facade, &through_engine, &label);

        let validated_facade =
            facade::fit_inertial_orbit_parameters_with_formal_covariance_and_validity(
                &samples,
                sat,
                None,
                &facade_options,
                ValidityMode::Strict,
            )
            .expect("validated formal fit through the facade");
        let validated_engine =
            engine::fit_inertial_orbit_parameters_with_formal_covariance_and_validity(
                &samples,
                sat,
                None,
                &engine_options,
                ValidityMode::Strict,
            )
            .expect("validated formal fit through the engine");
        assert_formal_fits_match(&validated_facade.value, &validated_engine.value, &label);
        assert_eq!(validated_facade.degraded, validated_engine.degraded);
        assert_eq!(validated_facade.value, through_facade, "{label}");

        // The fit without the formal covariance is the same solution.
        let plain = facade::fit_inertial_orbit_parameters(&samples, sat, None, &facade_options)
            .expect("fit through the facade");
        assert_eq!(plain, through_facade.fit, "{label}");
    }
}

#[cfg(sidereon_repo_tests)]
#[test]
fn sp3_formal_covariance_fits_match_the_engine() {
    let product = sidereon::load_sp3(include_bytes!(
        "../../sidereon-core/tests/fixtures/sp3/IGS0OPSFIN_20261330000_03H_15M_ORB.SP3"
    ))
    .expect("SP3 fixture");
    let sat = gps(3);
    let provider = sidereon::TdbEarthOrientationProvider::new();
    let facade_options = facade::OrbitParameterFitOptions::default();
    let engine_options = engine::OrbitParameterFitOptions::default();

    let through_facade = facade::fit_sp3_ecef_orbit_parameters_with_formal_covariance(
        &product,
        sat,
        &provider,
        None,
        &facade_options,
    )
    .expect("SP3 formal fit through the facade");
    let through_engine = engine::fit_sp3_ecef_orbit_parameters_with_formal_covariance(
        &product,
        sat,
        &provider,
        None,
        &engine_options,
    )
    .expect("SP3 formal fit through the engine");
    assert_formal_fits_match(&through_facade, &through_engine, "SP3");

    let validated_facade =
        facade::fit_sp3_ecef_orbit_parameters_with_formal_covariance_and_validity(
            &product,
            sat,
            &provider,
            None,
            &facade_options,
            ValidityMode::Strict,
        )
        .expect("validated SP3 formal fit through the facade");
    let validated_engine =
        engine::fit_sp3_ecef_orbit_parameters_with_formal_covariance_and_validity(
            &product,
            sat,
            &provider,
            None,
            &engine_options,
            ValidityMode::Strict,
        )
        .expect("validated SP3 formal fit through the engine");
    assert_formal_fits_match(&validated_facade.value, &validated_engine.value, "SP3");
    assert_eq!(validated_facade.degraded, validated_engine.degraded);
    assert_eq!(validated_facade.value, through_facade);

    let plain =
        facade::fit_sp3_ecef_orbit_parameters(&product, sat, &provider, None, &facade_options)
            .expect("SP3 fit through the facade");
    assert_eq!(plain, through_facade.fit);
}
