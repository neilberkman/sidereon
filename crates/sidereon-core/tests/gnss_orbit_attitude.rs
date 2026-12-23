#![cfg(sidereon_repo_tests)]

use sidereon_core::astro::attitude::gnss::{
    gnss_attitude, gnss_attitude_batch, AttitudeMode, AttitudeSample, AttitudeTrajectory, DybAxes,
    GnssAttitude, GnssAttitudeError, GnssAttitudeLaw, GnssAttitudeProvider, GnssBlock,
    OrbitAttitudeTrajectory,
};
use sidereon_core::astro::bodies::sun_moon::sun_moon_gcrs_at_tdb_seconds;
use sidereon_core::astro::de::DeEphemeris;
use sidereon_core::astro::frames::{
    EarthOrientationProvider, Iers2010EarthOrientationProvider, Iers2010EopSample,
    TdbEarthOrientationProvider,
};
use sidereon_core::astro::math::vec3::norm3;
use sidereon_core::astro::propagator::analytic::{
    BrouwerLyddanePropagator, CircularElements, EcksteinHechlerPropagator, KeplerianElements,
    ZonalHarmonics,
};
use sidereon_core::astro::propagator::dense_output::{DenseOutput, DenseSegment};
use sidereon_core::astro::propagator::{
    ForceModelKind, IntegrationMethod, IntegratorKind, IntegratorOptions, StatePropagator,
};
use sidereon_core::astro::state::{CartesianState, StateDerivative};
use sidereon_core::astro::time::{
    j2000_seconds, j2000_seconds_from_split, tdb_from_tt_j2000_seconds, tt_from_tdb_j2000_seconds,
    Instant, TimeScale, TimeScales,
};
use sidereon_core::ephemeris::{BroadcastEphemeris, Sp3};
use sidereon_core::observables::ObservableEphemerisSource;
use sidereon_core::orbit_scoring::{
    BroadcastOrbit, OrbitTrajectory, PredictedSp3, TrajectorySample, MIN_VELOCITY_HALF_STEP_S,
};
use sidereon_core::GnssSatelliteId;

fn gps_03() -> GnssSatelliteId {
    "G03".parse().unwrap()
}

fn gps_to_tdb(gps: f64) -> f64 {
    tdb_from_tt_j2000_seconds(gps + 51.184)
}

fn assert_sample_bits(actual: AttitudeSample, expected: AttitudeSample) {
    assert_eq!(
        actual.position_m.map(f64::to_bits),
        expected.position_m.map(f64::to_bits)
    );
    assert_eq!(
        actual.velocity_m_s.map(f64::to_bits),
        expected.velocity_m_s.map(f64::to_bits)
    );
    assert_eq!(
        actual.sun_position_m.map(f64::to_bits),
        expected.sun_position_m.map(f64::to_bits)
    );
}

fn inertial_sample(state: CartesianState, tdb: f64) -> AttitudeSample {
    AttitudeSample {
        position_m: <[f64; 3]>::from(state.position_km).map(|x| x * 1000.0),
        velocity_m_s: <[f64; 3]>::from(state.velocity_km_s).map(|x| x * 1000.0),
        sun_position_m: sun_moon_gcrs_at_tdb_seconds(tdb).unwrap().sun,
    }
}

fn assert_gnss_derivatives(trajectory: &OrbitAttitudeTrajectory<'_>, tdb: f64) {
    let (acceleration, sun_velocity) = trajectory.derivatives(tdb).unwrap();
    let sample = trajectory.sample(tdb).unwrap();
    let radius = norm3(sample.position_m);
    let expected_acceleration = 3.986_004_418e14 / (radius * radius);
    assert!((norm3(acceleration) / expected_acceleration - 1.0).abs() < 0.02);
    assert!((29_000.0..31_000.0).contains(&norm3(sun_velocity)));
}

fn eckstein_hechler() -> EcksteinHechlerPropagator {
    EcksteinHechlerPropagator::from_mean_elements(
        0.0,
        CircularElements {
            a_km: 26_560.0,
            ex: 0.001,
            ey: 0.002,
            i_rad: 0.95,
            raan_rad: 0.3,
            mean_latitude_argument_rad: 1.7,
        },
        &ZonalHarmonics::earth(),
    )
    .unwrap()
}

#[test]
fn analytic_samples_match_propagated_states() {
    let eckstein = eckstein_hechler();
    let brouwer = BrouwerLyddanePropagator::from_mean_elements(
        0.0,
        KeplerianElements {
            a_km: 26_560.0,
            e: 0.03,
            i_rad: 0.95,
            raan_rad: 0.6,
            arg_perigee_rad: 0.9,
            mean_anomaly_rad: 1.7,
        },
        &ZonalHarmonics::earth(),
        0.0,
    )
    .unwrap();
    let eckstein_trajectory = OrbitAttitudeTrajectory::from_eckstein_hechler(&eckstein);
    let brouwer_trajectory = OrbitAttitudeTrajectory::from_brouwer_lyddane(&brouwer);
    for tdb in [-1800.75, 8641.25] {
        assert_sample_bits(
            eckstein_trajectory.sample(tdb).unwrap(),
            inertial_sample(eckstein.propagate(tdb).unwrap(), tdb),
        );
        assert_sample_bits(
            brouwer_trajectory.sample(tdb).unwrap(),
            inertial_sample(brouwer.propagate(tdb).unwrap(), tdb),
        );
        assert_gnss_derivatives(&eckstein_trajectory, tdb);
        assert_gnss_derivatives(&brouwer_trajectory, tdb);
    }
    assert!(eckstein_trajectory.sample(f64::NAN).is_none());
}

#[test]
fn numerical_samples_use_the_continuous_propagation_arc() {
    let start = 646_315_251.184;
    let mut options = IntegratorOptions::default();
    options.method = Some(IntegrationMethod::DormandPrince54);
    options.dense_output = true;
    let integrator = StatePropagator::new(
        start,
        [26_560.0, 0.0, 0.0],
        [0.0, 2.5, 2.9],
        ForceModelKind::two_body(),
        IntegratorKind::Dp54,
    )
    .with_options(options);
    for end in [start - 1800.0, start + 1800.0] {
        let result = integrator.propagate_to(end).unwrap();
        let dense = result.dense.as_ref().unwrap();
        let trajectory = OrbitAttitudeTrajectory::from_dense_output(dense);
        let segment = &dense.segments[0];
        let interior = segment.t_start + 0.375 * segment.h;
        assert!(interior > start.min(end) && interior < start.max(end));
        assert!(dense.segments.iter().all(|s| interior != s.t_end()));
        for tdb in [start, interior, end] {
            assert_sample_bits(
                trajectory.sample(tdb).unwrap(),
                inertial_sample(dense.eval(tdb).unwrap(), tdb),
            );
            assert_gnss_derivatives(&trajectory, tdb);
        }
        assert!(trajectory.sample(start.min(end).next_down()).is_none());
        assert!(trajectory.sample(start.max(end).next_up()).is_none());
    }
}

#[test]
fn numerical_samples_use_the_recorded_final_epoch_for_coverage() {
    let start = 3.0;
    let y_start = CartesianState::new(start, [26_560.0, 0.0, 0.0], [0.0, 2.5, 2.9]);
    let stages = [StateDerivative {
        dpos_km_s: nalgebra::Vector3::zeros(),
        dvel_km_s2: nalgebra::Vector3::zeros(),
    }; 7];

    for (end, computed_end, accepts_computed_end) in [
        (1.0_f64.next_down(), 1.0, true),
        (0.75_f64.next_up(), 0.75, false),
    ] {
        let y_end = CartesianState::new(end, [26_560.0, -5.0, -5.8], [0.0, 2.5, 2.9]);
        let dense = DenseOutput {
            segments: vec![DenseSegment::from_dp54_stages(
                start,
                end - start,
                y_start,
                y_end,
                &stages,
            )],
        };
        let trajectory = OrbitAttitudeTrajectory::from_dense_output(&dense);
        assert_eq!(dense.coverage_tdb_seconds(), Some((computed_end, start)));
        assert_eq!(dense.eval(computed_end), Ok(y_end));
        assert_sample_bits(trajectory.sample(end).unwrap(), inertial_sample(y_end, end));
        assert_eq!(
            trajectory.sample(computed_end).is_some(),
            accepts_computed_end
        );
    }
}

fn earth_fixed_sample(
    provider: &dyn EarthOrientationProvider,
    tdb: f64,
    position_m: [f64; 3],
    velocity_m_s: [f64; 3],
) -> AttitudeSample {
    let orientation = provider.orientation_at_tdb_seconds(tdb).unwrap();
    let (r, v) = orientation
        .itrf_to_gcrf_state_km(
            position_m.map(|x| x / 1000.0),
            velocity_m_s.map(|x| x / 1000.0),
        )
        .unwrap();
    AttitudeSample {
        position_m: r.map(|x| x * 1000.0),
        velocity_m_s: v.map(|x| x * 1000.0),
        sun_position_m: sun_moon_gcrs_at_tdb_seconds(tdb).unwrap().sun,
    }
}

#[test]
fn broadcast_samples_match_navigation_positions_and_orientation() {
    let nav = BroadcastEphemeris::from_nav(include_str!(
        "fixtures/nav/ESBC00DNK_R_20201770000_01D_MN.rnx"
    ))
    .unwrap();
    let sat = gps_03();
    let gps = j2000_seconds(2020, 6, 25, 18, 10, 0.25);
    let tdb = gps_to_tdb(gps);
    let orientation = TdbEarthOrientationProvider::new();
    let position = |t| {
        nav.observable_state_at_j2000_s(sat, t)
            .unwrap()
            .position_ecef_m
    };
    let before = position(gps - 0.5);
    let after = position(gps + 0.5);
    let velocity = std::array::from_fn(|i| after[i] - before[i]);
    let expected = earth_fixed_sample(&orientation, tdb, position(gps), velocity);
    let broadcast = BroadcastOrbit::new(&nav, Instant::from_nanos(TimeScale::Gpst, 0)).unwrap();
    for trajectory in [
        OrbitAttitudeTrajectory::from_broadcast(&nav, sat, &orientation),
        OrbitAttitudeTrajectory::from_orbit_source(&broadcast, sat, &orientation),
    ] {
        assert_sample_bits(trajectory.sample(tdb).unwrap(), expected);
        assert_gnss_derivatives(&trajectory, tdb);
        assert!(trajectory.sample(tdb + 14.0 * 86_400.0).is_none());
    }
}

#[test]
fn discrete_utc_samples_use_the_source_axis_and_neighbours() {
    let utc = j2000_seconds(2020, 6, 25, 12, 0, 0.0);
    let satellite = gps_03();
    let tdb = gps_to_tdb(utc + 18.0);
    let epoch =
        |shift| Instant::from_nanos(TimeScale::Utc, (646_358_400_i128 + shift) * 1_000_000_000);
    let positions = [
        [21_002_000.0, -15_002_000.0, 8_001_000.0],
        [21_000_000.0, -15_000_000.0, 8_000_000.0],
        [20_996_000.0, -14_997_000.0, 7_998_000.0],
    ];
    let source = OrbitTrajectory::new(
        "ITRF",
        epoch(0),
        [-2, 0, 2]
            .into_iter()
            .zip(positions)
            .map(|(shift, position_ecef_m)| TrajectorySample {
                satellite,
                epoch: epoch(shift),
                position_ecef_m,
                clock_s: None,
            }),
    )
    .unwrap();
    let provider = TdbEarthOrientationProvider::new();
    let with_default_step =
        OrbitAttitudeTrajectory::from_orbit_source(&source, satellite, &provider);
    assert!(with_default_step.sample(tdb).is_none());
    assert!(with_default_step
        .with_velocity_half_step_s(MIN_VELOCITY_HALF_STEP_S / 2.0)
        .is_err());
    let trajectory = OrbitAttitudeTrajectory::from_orbit_source(&source, satellite, &provider)
        .with_velocity_half_step_s(2.0)
        .unwrap();
    assert_sample_bits(
        trajectory.sample(tdb).unwrap(),
        earth_fixed_sample(&provider, tdb, positions[1], [-1500.0, 1250.0, -750.0]),
    );
    let first = gps_to_tdb(utc + 16.0);
    assert_sample_bits(
        trajectory.sample(first).unwrap(),
        earth_fixed_sample(&provider, first, positions[0], [-1000.0, 1000.0, -500.0]),
    );
    assert!(trajectory.sample(tdb + 1.0).is_none());
}

#[test]
fn sp3_samples_and_attitude_match_an_independent_trajectory() {
    let product = Sp3::parse(include_bytes!(
        "fixtures/sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3"
    ))
    .unwrap();
    let sat = gps_03();
    let provider = Iers2010EarthOrientationProvider::new(vec![
        Iers2010EopSample {
            mjd_utc: 59024,
            xp_arcsec: 0.153959,
            yp_arcsec: 0.435032,
            ut1_minus_utc_s: -0.2435776,
            lod_s: -0.0010683,
            dx_arcsec: 0.000204,
            dy_arcsec: -0.000124,
            pole_rates_rad_s: Some([8.03159701652918e-14, -3.5977589336964334e-14]),
        },
        Iers2010EopSample {
            mjd_utc: 59025,
            xp_arcsec: 0.155398,
            yp_arcsec: 0.434469,
            ut1_minus_utc_s: -0.2426081,
            lod_s: -0.00086,
            dx_arcsec: 0.000224,
            dy_arcsec: -0.000140,
            pole_rates_rad_s: Some([7.995123765056706e-14, -3.3415109618138886e-14]),
        },
        Iers2010EopSample {
            mjd_utc: 59026,
            xp_arcsec: 0.156921,
            yp_arcsec: 0.433871,
            ut1_minus_utc_s: -0.2418658,
            lod_s: -0.0006103,
            dx_arcsec: 0.000245,
            dy_arcsec: -0.000157,
            pole_rates_rad_s: Some([1.0083451214743489e-13, -3.148857377113773e-14]),
        },
    ])
    .unwrap();
    let position = |gps| {
        Some(
            product
                .position_at_j2000_seconds(sat, gps)
                .ok()?
                .position
                .as_array(),
        )
    };
    let closure = |tdb| {
        let gps = tt_from_tdb_j2000_seconds(tdb) - 51.184;
        let before = position(gps - 0.5)?;
        let after = position(gps + 0.5)?;
        let velocity =
            std::array::from_fn(|i| (after[i] - before[i]) / ((gps + 0.5) - (gps - 0.5)));
        Some(earth_fixed_sample(&provider, tdb, position(gps)?, velocity))
    };
    let gps = j2000_seconds(2020, 6, 25, 12, 0, 0.0);
    let tdb = gps_to_tdb(gps);
    let scored = PredictedSp3::with_cutoff(&product, product.epochs[0]).unwrap();
    let trajectory = OrbitAttitudeTrajectory::from_sp3(&product, sat, &provider);
    let scored_trajectory = OrbitAttitudeTrajectory::from_orbit_source(&scored, sat, &provider);
    for t in [tdb, tdb + 6.0 * 3600.0 + 123.25] {
        let expected = closure(t).unwrap();
        assert_sample_bits(trajectory.sample(t).unwrap(), expected);
        assert_sample_bits(scored_trajectory.sample(t).unwrap(), expected);
        assert_gnss_derivatives(&trajectory, t);
        assert_gnss_derivatives(&scored_trajectory, t);
        assert_eq!(
            gnss_attitude(&GnssAttitudeLaw::OrbitNormal, &trajectory, t).unwrap(),
            gnss_attitude(&GnssAttitudeLaw::OrbitNormal, &closure, t).unwrap()
        );
    }

    let t_turn = tdb + 6.0 * 3600.0;
    let law = GnssAttitudeLaw::GpsIIR {
        yaw_rate_rad_s: 0.2_f64.to_radians(),
    };
    assert_eq!(
        gnss_attitude(&law, &trajectory, t_turn).unwrap(),
        gnss_attitude(&law, &closure, t_turn).unwrap()
    );

    let start = product.epochs_j2000_seconds()[0];
    // The velocity difference at the first record reaches half a second before it.
    let first = gps_to_tdb(start) + 1.0e-6;
    assert_eq!(
        trajectory.sample(first).unwrap(),
        scored_trajectory.sample(first).unwrap()
    );
    let options = product.interpolation_options().with_extrapolate(true);
    let extrapolating = product.clone().with_interpolation_options(options);
    let extended = OrbitAttitudeTrajectory::from_sp3(&extrapolating, sat, &provider);
    assert_eq!(trajectory.sample(first), extended.sample(first));
    let before = gps_to_tdb(start - 600.0);
    assert!(trajectory.sample(before).is_none());
    assert!(extended.sample(before).is_some());
    let outside = gps_to_tdb(start - 901.0);
    assert!(provider.orientation_at_tdb_seconds(outside).is_ok());
    assert!(trajectory.sample(outside).is_none());
    assert!(extended.sample(outside).is_none());
    assert_eq!(
        gnss_attitude(&GnssAttitudeLaw::OrbitNormal, &trajectory, outside),
        Err(GnssAttitudeError::TrajectoryUnavailable { t_s: outside })
    );
}

#[test]
fn sp3_gcrf_position_matches_orekit_arc() {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/attitude/gnss_attitude_orekit.json")).unwrap();
    let arc = &fixture["gcrf_sp3_arc"];
    let from_hex = |value: &serde_json::Value| {
        f64::from_bits(u64::from_str_radix(value.as_str().unwrap(), 16).unwrap())
    };
    let provider = Iers2010EarthOrientationProvider::new(
        arc["eop"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| Iers2010EopSample {
                mjd_utc: i32::try_from(row[0].as_i64().unwrap()).unwrap(),
                xp_arcsec: from_hex(&row[1]),
                yp_arcsec: from_hex(&row[2]),
                ut1_minus_utc_s: from_hex(&row[3]),
                lod_s: from_hex(&row[4]),
                dx_arcsec: from_hex(&row[5]),
                dy_arcsec: from_hex(&row[6]),
                pole_rates_rad_s: Some([from_hex(&row[7]), from_hex(&row[8])]),
            })
            .collect(),
    )
    .unwrap();
    let product = Sp3::parse(include_bytes!(
        "fixtures/sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3"
    ))
    .unwrap();

    let rows = arc["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 5);
    let gps_midnight = j2000_seconds(2020, 6, 25, 0, 0, 0.0);
    let satellite = gps_03();
    let trajectory = OrbitAttitudeTrajectory::from_sp3(&product, satellite, &provider);
    for (i, row) in rows.iter().enumerate() {
        let tdb = from_hex(&row[0]);
        let nominal_seconds = 43_200.0 + (i as f64 - 2.0) * 300.0;
        let expected_tdb = gps_to_tdb(gps_midnight + nominal_seconds);
        assert_eq!(tdb.to_bits(), expected_tdb.to_bits(), "row {i} tdb");

        let itrf_m: [f64; 3] = std::array::from_fn(|k| from_hex(&row[1 + k]));
        let itrf_km: [f64; 3] = std::array::from_fn(|k| from_hex(&row[4 + k]));
        let position_km: [f64; 3] = std::array::from_fn(|k| from_hex(&row[7 + k]));
        let position_m: [f64; 3] = std::array::from_fn(|k| from_hex(&row[10 + k]));

        let gpst = tt_from_tdb_j2000_seconds(tdb) - 51.184;
        assert_eq!(gpst.to_bits(), from_hex(&row[13]).to_bits(), "row {i} gpst");
        let interpolated_m = product
            .position_at_j2000_seconds(satellite, gpst)
            .unwrap()
            .position
            .as_array();
        assert_eq!(
            interpolated_m.map(f64::to_bits),
            itrf_m.map(f64::to_bits),
            "row {i} pephpos"
        );
        let orientation = provider.orientation_at_tdb_seconds(tdb).unwrap();
        let actual_km = orientation.itrf_to_gcrf_position_km(itrf_km).unwrap();
        assert_eq!(
            actual_km.map(f64::to_bits),
            position_km.map(f64::to_bits),
            "row {i} gcrf_km"
        );
        assert_eq!(
            earth_fixed_sample(&provider, tdb, itrf_m, [0.0; 3])
                .position_m
                .map(f64::to_bits),
            position_m.map(f64::to_bits),
            "row {i} gcrf_m"
        );

        assert_eq!(
            trajectory.sample(tdb).unwrap().position_m.map(f64::to_bits),
            position_m.map(f64::to_bits),
            "row {i} trajectory position"
        );
    }
}

#[test]
fn de_sun_matches_ephemeris_and_requires_coverage() {
    let de = DeEphemeris::from_bytes(include_bytes!("fixtures/bodies/de440/lnxp1990.440")).unwrap();
    let propagator = eckstein_hechler();
    let analytic = OrbitAttitudeTrajectory::from_eckstein_hechler(&propagator);
    let trajectory =
        OrbitAttitudeTrajectory::from_eckstein_hechler(&propagator).with_de_ephemeris(&de);
    let tdb = 646_358_451.25;
    let mut reference = inertial_sample(propagator.propagate(tdb).unwrap(), tdb);
    let sun = de.sun_moon_at_tdb_seconds(tdb).unwrap().sun;
    assert_ne!(reference.sun_position_m, sun.position_m);
    reference.sun_position_m = sun.position_m;
    assert_eq!(
        trajectory.derivatives(tdb).unwrap().1.map(f64::to_bits),
        sun.velocity_m_s.map(f64::to_bits)
    );
    assert_sample_bits(trajectory.sample(tdb).unwrap(), reference);
    let outside = de.coverage_tdb_seconds().0 - 1.0;
    assert!(analytic.sample(outside).is_some());
    assert!(trajectory.sample(outside).is_none());
}

#[test]
fn sp3_samples_require_earth_orientation_coverage() {
    let product = Sp3::parse(include_bytes!(
        "fixtures/sp3/IGS0OPSFIN_20261330000_03H_15M_ORB.SP3"
    ))
    .unwrap();
    let gpst = product.epochs_j2000_seconds()[5];
    let tdb = gps_to_tdb(gpst);
    let orientation = TdbEarthOrientationProvider::new();
    let sat = gps_03();
    let covered = OrbitAttitudeTrajectory::from_sp3(&product, sat, &orientation);
    assert!(covered.sample(tdb).is_some());

    let scales = TimeScales::from_utc(2020, 6, 25, 12, 0, 0.0).unwrap();
    let old = j2000_seconds_from_split(scales.jd_whole, scales.tdb_fraction);
    let samples = [old, old + 86_400.0]
        .into_iter()
        .map(|time| {
            sidereon_core::astro::frames::PolarMotionSample::from_radians(time, 0.0, 0.0).unwrap()
        })
        .collect();
    let orientation =
        sidereon_core::astro::frames::PolarMotionSeriesEarthOrientationProvider::new(samples)
            .unwrap();
    let uncovered = OrbitAttitudeTrajectory::from_sp3(&product, sat, &orientation);
    assert!(uncovered.sample(tdb).is_none());
}

fn assert_dyb_bits(actual: Option<DybAxes>, expected: Option<DybAxes>, label: &str, epoch: usize) {
    match (actual, expected) {
        (None, None) => {}
        (Some(a), Some(e)) => {
            assert_eq!(
                a.d.map(f64::to_bits),
                e.d.map(f64::to_bits),
                "{label} epoch {epoch} dyb.d"
            );
            assert_eq!(
                a.y.map(f64::to_bits),
                e.y.map(f64::to_bits),
                "{label} epoch {epoch} dyb.y"
            );
            assert_eq!(
                a.b.map(f64::to_bits),
                e.b.map(f64::to_bits),
                "{label} epoch {epoch} dyb.b"
            );
        }
        _ => panic!("{label} epoch {epoch} dyb presence differs"),
    }
}

fn assert_attitude_bits(actual: &GnssAttitude, expected: &GnssAttitude, label: &str, epoch: usize) {
    assert_eq!(actual.mode, expected.mode, "{label} epoch {epoch} mode");
    assert_eq!(
        actual.yaw_rad.to_bits(),
        expected.yaw_rad.to_bits(),
        "{label} epoch {epoch} yaw_rad"
    );
    assert_eq!(
        actual.nominal_yaw_rad.to_bits(),
        expected.nominal_yaw_rad.to_bits(),
        "{label} epoch {epoch} nominal_yaw_rad"
    );
    assert_eq!(
        actual.beta_rad.to_bits(),
        expected.beta_rad.to_bits(),
        "{label} epoch {epoch} beta_rad"
    );
    assert_eq!(
        actual.orbit_angle_rad.to_bits(),
        expected.orbit_angle_rad.to_bits(),
        "{label} epoch {epoch} orbit_angle_rad"
    );
    assert_eq!(
        actual.body_x.map(f64::to_bits),
        expected.body_x.map(f64::to_bits),
        "{label} epoch {epoch} body_x"
    );
    assert_eq!(
        actual.body_y.map(f64::to_bits),
        expected.body_y.map(f64::to_bits),
        "{label} epoch {epoch} body_y"
    );
    assert_eq!(
        actual.body_z.map(f64::to_bits),
        expected.body_z.map(f64::to_bits),
        "{label} epoch {epoch} body_z"
    );
    assert_dyb_bits(actual.dyb, expected.dyb, label, epoch);
}

#[test]
fn full_day_cached_attitude_matches_uncached_bits_for_iir_iif_and_glonass_m() {
    struct CountingTrajectory<'a, T: AttitudeTrajectory> {
        inner: &'a T,
        reads: std::cell::Cell<u64>,
    }
    impl<T: AttitudeTrajectory> AttitudeTrajectory for CountingTrajectory<'_, T> {
        fn sample(&self, t_s: f64) -> Option<AttitudeSample> {
            self.reads.set(self.reads.get() + 1);
            self.inner.sample(t_s)
        }
        fn derivatives(&self, t_s: f64) -> Option<([f64; 3], [f64; 3])> {
            self.inner.derivatives(t_s)
        }
    }

    // Vernal equinox 2020 with RAAN near Sun right ascension keeps |beta| near 1 deg
    // so noon turns, midnight turns and Earth-shadow crossings occur across the day.
    let t0 = tdb_from_tt_j2000_seconds(j2000_seconds(2020, 3, 20, 0, 0, 0.0) + 69.184);
    let sun = sun_moon_gcrs_at_tdb_seconds(t0).unwrap().sun;
    let sun_ra = libm::atan2(sun[1], sun[0]);
    let epochs: Vec<f64> = (0..2880).map(|i| t0 + (i as f64) * 30.0).collect();

    let make_prop = |a_km: f64, inc_deg: f64, raan_offset_deg: f64| {
        EcksteinHechlerPropagator::from_mean_elements(
            t0,
            CircularElements {
                a_km,
                ex: 0.005,
                ey: 0.003,
                i_rad: inc_deg.to_radians(),
                raan_rad: sun_ra + raan_offset_deg.to_radians(),
                mean_latitude_argument_rad: 0.25,
            },
            &ZonalHarmonics::earth(),
        )
        .unwrap()
    };

    let gps_prop = make_prop(26_560.0, 55.0, 1.2);
    let gps_traj = OrbitAttitudeTrajectory::from_eckstein_hechler(&gps_prop);
    let glo_prop = make_prop(25_508.0, 64.8, 1.2);
    let glo_traj = OrbitAttitudeTrajectory::from_eckstein_hechler(&glo_prop);

    let cases = [
        (
            "GPS IIR",
            GnssAttitudeLaw::for_block(GnssBlock::GpsIIR, None).unwrap(),
            &gps_traj,
            AttitudeMode::MidnightTurn,
        ),
        (
            "GPS IIF",
            GnssAttitudeLaw::for_block(GnssBlock::GpsIIF, None).unwrap(),
            &gps_traj,
            AttitudeMode::Shadow,
        ),
        (
            "GLONASS-M",
            GnssAttitudeLaw::for_block(GnssBlock::GlonassM, None).unwrap(),
            &glo_traj,
            AttitudeMode::Shadow,
        ),
    ];

    for (label, law, traj, night_mode) in cases {
        let uncached_traj = CountingTrajectory {
            inner: traj,
            reads: std::cell::Cell::new(0),
        };
        let cached_traj = CountingTrajectory {
            inner: traj,
            reads: std::cell::Cell::new(0),
        };
        let batch = gnss_attitude_batch(&law, &cached_traj, &epochs).unwrap();
        assert_eq!(batch.len(), epochs.len());

        let mut provider = GnssAttitudeProvider::new(law);
        let mut noon_turns = 0usize;
        let mut night_turns = 0usize;
        for (i, &t) in epochs.iter().enumerate() {
            let uncached = gnss_attitude(&law, &uncached_traj, t).unwrap();
            let from_provider = provider.attitude(traj, t).unwrap();
            assert_attitude_bits(&batch[i], &uncached, label, i);
            assert_attitude_bits(&from_provider, &uncached, label, i);
            if uncached.mode == AttitudeMode::NoonTurn {
                noon_turns += 1;
            } else if uncached.mode == night_mode {
                night_turns += 1;
            }
        }
        assert!(noon_turns > 0, "{label}: expected noon turns over 24 h");
        assert!(
            night_turns > 0,
            "{label}: expected {night_mode:?} events over 24 h"
        );
        let uncached_reads = uncached_traj.reads.get();
        let cached_reads = cached_traj.reads.get();
        assert!(
            cached_reads * 4 < uncached_reads,
            "{label}: expected cached trajectory reads ({cached_reads}) to be more than 4x below uncached ({uncached_reads})"
        );
    }

    // Outside the eclipse season (high |beta|), cached evaluation avoids half-orbit re-solving
    // and cuts trajectory reads by more than 50x while keeping every output bit-identical.
    let gps_high_prop = make_prop(26_560.0, 55.0, 45.0);
    let gps_high_traj = OrbitAttitudeTrajectory::from_eckstein_hechler(&gps_high_prop);
    let high_epochs: Vec<f64> = (0..2880).map(|i| t0 + (i as f64) * 30.0).collect();
    for (label, law) in [
        (
            "GPS IIR high-beta",
            GnssAttitudeLaw::for_block(GnssBlock::GpsIIR, None).unwrap(),
        ),
        (
            "GPS IIF high-beta",
            GnssAttitudeLaw::for_block(GnssBlock::GpsIIF, None).unwrap(),
        ),
    ] {
        let uncached_traj = CountingTrajectory {
            inner: &gps_high_traj,
            reads: std::cell::Cell::new(0),
        };
        let cached_traj = CountingTrajectory {
            inner: &gps_high_traj,
            reads: std::cell::Cell::new(0),
        };
        let batch = gnss_attitude_batch(&law, &cached_traj, &high_epochs).unwrap();
        for (i, &t) in high_epochs.iter().enumerate() {
            let uncached = gnss_attitude(&law, &uncached_traj, t).unwrap();
            assert_attitude_bits(&batch[i], &uncached, label, i);
        }
        let uncached_reads = uncached_traj.reads.get();
        let cached_reads = cached_traj.reads.get();
        assert!(
            cached_reads * 50 < uncached_reads,
            "{label}: expected cached trajectory reads ({cached_reads}) to be at least 50x below uncached ({uncached_reads})"
        );
    }
}
