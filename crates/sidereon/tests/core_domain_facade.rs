#[test]
fn core_domain_modules_are_reachable_through_facade() {
    assert_eq!(
        sidereon::constellation::gnss_sp3_id(sidereon::GnssSystem::Gps, 3),
        "G03"
    );

    assert_eq!(
        sidereon::sat_metadata::Svn::new(sidereon::GnssSystem::Gps, 74)
            .map(|svn| svn.to_string())
            .as_deref(),
        Ok("G074")
    );

    assert!(sidereon::ppp_corrections::PppCorrections::default()
        .diagnostics
        .warnings
        .is_empty());

    let double_difference = sidereon::rtk::DoubleDifference {
        satellite_id: "G03".to_string(),
        reference_satellite_id: "G01".to_string(),
        ambiguity_id: "G03-G01".to_string(),
        code_m: 0.0,
        phase_m: 0.0,
    };
    assert_eq!(double_difference.reference_satellite_id, "G01");

    assert_eq!(
        sidereon::staleness::StalenessPolicy::default().max_staleness_s,
        3.0 * sidereon::constants::SECONDS_PER_DAY
    );

    assert_eq!(
        sidereon::tides::TideInputErrorKind::Missing.to_string(),
        "missing"
    );

    assert!(sidereon::ils::lambda_ils_search(&[1.2], &[vec![1.0]], 3.0).is_ok());

    assert_eq!(
        sidereon::terrain::DtedLookupOptions::default().interpolation,
        sidereon::terrain::DtedInterpolation::Bilinear
    );

    let phase = [0.0, 1.0, 2.0];
    let oadev = sidereon::clock_stability::overlapping_adev(
        sidereon::clock_stability::AllanSeries::PhaseSeconds(&phase),
        1.0,
        &[1],
    )
    .expect("facade clock stability");
    assert_eq!(oadev.deviation[0].to_bits(), 0.0_f64.to_bits());

    let _options = sidereon::clock_stability::PowerLawNoiseOptions::sampled_at_nyquist(1.0);
    assert_eq!(
        sidereon::clock_stability::allan_deviation_power_law_slope(
            sidereon::clock_stability::PowerLawNoiseType::WhiteFM
        )
        .to_bits(),
        (-0.5_f64).to_bits()
    );

    assert_eq!(
        sidereon::atmosphere::troposphere::NIELL_MIN_MAPPING_ELEVATION_RAD.to_bits(),
        0x3faa_cee9_f37b_ebd6
    );

    let core_fixture_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../sidereon-core/tests/fixtures");
    let dted_tile = core_fixture_dir
        .join("dted/tiles")
        .join("n36_w107_1arc_v3.dt2");
    let terrain_id = sidereon::terrain_store::TerrainTileId::new(36, -107);
    let entries = [sidereon::terrain_store::DtedTileListEntry::new(
        terrain_id, dted_tile,
    )];
    let store_bytes =
        sidereon::terrain_store::dted_tile_list_to_mmap_store(&entries).expect("facade list build");
    let store =
        sidereon::terrain_store::MmapTerrain::from_bytes(&store_bytes).expect("facade store read");
    assert_eq!(store.tile_count(), 1);
    assert_eq!(store.tile_ids(), &[terrain_id]);

    let ionex_bytes = std::fs::read(core_fixture_dir.join("ionex/synthetic_2map_7x7.20i"))
        .expect("IONEX fixture");
    let ionex = sidereon::atmosphere::Ionex::parse(&ionex_bytes).expect("facade IONEX parse");
    let frequency_hz = sidereon::frequencies::frequency_hz(
        sidereon::GnssSystem::Gps,
        sidereon::frequencies::CarrierBand::L1,
    )
    .expect("facade GPS L1 frequency");
    let request = sidereon::atmosphere::IonexSlantRequest::new(
        sidereon::Wgs84Geodetic::new(30.0_f64.to_radians(), 0.0_f64.to_radians(), 0.0)
            .expect("facade receiver"),
        45.0_f64.to_radians(),
        90.0_f64.to_radians(),
        ionex.map_epochs()[0],
        frequency_hz,
    );
    let mut batch = [f64::NAN];
    ionex
        .slant_delays_batch(&[request], &mut batch)
        .expect("facade IONEX batch");
    let scalar = sidereon::atmosphere::ionex_slant_delay(
        &ionex,
        request.receiver,
        request.elevation_rad,
        request.azimuth_rad,
        request.epoch,
        request.frequency_hz,
    )
    .expect("facade IONEX scalar");
    assert_eq!(batch[0].to_bits(), scalar.to_bits());

    let _shadow_model = sidereon::astro::events::eclipse::EarthShadowModel::Wgs84Oblate;
    let _shadow_fn = sidereon::astro::events::eclipse::ShadowFunction::ApparentDisc;
    let _shadow_fn_forces = sidereon::astro::forces::ShadowFunction::Conical;
    assert_eq!(
        sidereon::astro::events::eclipse::WGS84_FLATTENING.to_bits(),
        0x3f6b_775a_84f3_e128
    );
}

#[test]
fn ocean_tide_loading_arg2_matches_core() {
    use sidereon::tides::{OceanLoadingBlq, NUM_OCEAN_CONSTITUENTS};

    let station = [4_075_580.3, 931_854.1, 4_801_568.3];
    let blq = OceanLoadingBlq {
        amplitude_m: [[0.003; NUM_OCEAN_CONSTITUENTS]; 3],
        phase_deg: [[25.0; NUM_OCEAN_CONSTITUENTS]; 3],
    };
    let actual =
        sidereon::tides::ocean_tide_loading_arg2(&station, 2020, 6, 25, 7.5, &blq).unwrap();
    let expected =
        sidereon_core::tides::ocean_tide_loading_arg2(&station, 2020, 6, 25, 7.5, &blq).unwrap();
    assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits));
}

#[test]
fn try_dop_rtklib_matches_core() {
    let pairs = [[0.0, 0.45], [1.5, 0.5], [3.0, 0.6], [4.5, 0.3], [2.0, 1.4]];
    let bits = |d: sidereon::dop::Dop| {
        assert!(d.system_tdops.is_empty());
        [d.gdop, d.pdop, d.hdop, d.vdop, d.tdop].map(f64::to_bits)
    };
    let expected = bits(sidereon_core::dop::try_dop_rtklib(&pairs, 0.2).unwrap());
    assert_eq!(
        bits(sidereon::dop::try_dop_rtklib(&pairs, 0.2).unwrap()),
        expected
    );
    assert_eq!(
        bits(sidereon::geometry::try_dop_rtklib(&pairs, 0.2).unwrap()),
        expected
    );
}

#[test]
fn automatic_integration_matches_core() {
    use sidereon::propagator::{
        ForceModelKind, IntegrationMethod, IntegratorKind, IntegratorOptions, StatePropagator,
    };

    let force = ForceModelKind::TwoBody {
        mu_km3_s2: 398_600.441_8,
    };
    let position = [7000.0, 0.0, 0.0];
    let velocity = [0.0, 7.5, 1.0];
    let mut options = IntegratorOptions::default();
    options.method = Some(IntegrationMethod::Automatic);
    let actual = StatePropagator::new(0.0, position, velocity, force, IntegratorKind::Dp54)
        .with_options(options)
        .propagate_to(600.0)
        .unwrap()
        .final_state;
    options.method = Some(sidereon_core::astro::propagator::IntegrationMethod::DormandPrince853);
    let expected = sidereon_core::astro::propagator::StatePropagator::new(
        0.0,
        position,
        velocity,
        force,
        IntegratorKind::Dp54,
    )
    .with_options(options)
    .propagate_to(600.0)
    .unwrap()
    .final_state;
    assert_eq!(
        actual.epoch_tdb_seconds.to_bits(),
        expected.epoch_tdb_seconds.to_bits()
    );
    assert_eq!(
        actual.position_array().map(f64::to_bits),
        expected.position_array().map(f64::to_bits)
    );
    assert_eq!(
        actual.velocity_array().map(f64::to_bits),
        expected.velocity_array().map(f64::to_bits)
    );
}

#[test]
fn try_find_leap_seconds_matches_core() {
    let jd = 2_438_000.25;
    let actual = sidereon::astro::time::try_find_leap_seconds(jd).unwrap();
    let expected = sidereon_core::astro::time::try_find_leap_seconds(jd).unwrap();
    assert_eq!(actual.to_bits(), expected.to_bits());
}

#[test]
fn utc_to_tai_jd_matches_core() {
    let utc = [2_457_753.5, 86_400.5 / 86_401.0];
    let actual = sidereon::astro::time::utc_to_tai_jd(utc).unwrap();
    let expected = sidereon_core::astro::time::utc_to_tai_jd(utc).unwrap();
    assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits));
}

#[test]
fn tai_to_utc_jd_matches_core() {
    let tai = [36.5 / 86_400.0, 2_457_754.5];
    let actual = sidereon::astro::time::tai_to_utc_jd(tai).unwrap();
    let expected = sidereon_core::astro::time::tai_to_utc_jd(tai).unwrap();
    assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits));
}

#[test]
fn eclipse_seasons_match_core() {
    use sidereon::astro::attitude::gnss::{
        AttitudeSample, GnssAttitudeLaw, GnssBlock, OrbitAttitudeTrajectory,
    };
    use sidereon::astro::propagator::analytic::{
        CircularElements, EcksteinHechlerPropagator, ZonalHarmonics,
    };
    use sidereon::eclipse_season::{
        constellation_seasons_parallel, constellation_seasons_serial, eclipse_seasons,
        gnss_turn_limits, gnss_turn_seasons, season_geometry, yaw_rate_beta_limit_rad, BetaLimit,
        EclipseSeasonLimit, SeasonError, SeasonOptions,
    };
    use sidereon_core::astro::events::season as core;

    let start = 9_132.0 * 86_400.0;
    let end = start + 120.0 * 86_400.0;
    let orbit = EcksteinHechlerPropagator::from_mean_elements(
        start,
        CircularElements {
            a_km: 26_560.0,
            ex: 0.001,
            ey: 0.002,
            i_rad: 55.0_f64.to_radians(),
            raan_rad: 0.5,
            mean_latitude_argument_rad: 0.2,
        },
        &ZonalHarmonics::earth(),
    )
    .expect("valid mean elements");
    let trajectory = OrbitAttitudeTrajectory::from_eckstein_hechler(&orbit);
    let law = GnssAttitudeLaw::for_block(GnssBlock::GpsIIF, None).expect("published law");
    let options = SeasonOptions::default()
        .with_limit(EclipseSeasonLimit::Penumbra)
        .with_time_tolerance_s(1.0e-2);

    let seasons = eclipse_seasons(&trajectory, start, end, &options).expect("seasons");
    assert_eq!(
        seasons,
        core::eclipse_seasons(&trajectory, start, end, &options).expect("core seasons")
    );
    assert!(!seasons.is_empty());
    assert!(seasons[0].longest_pass().is_some());

    let turns = gnss_turn_seasons(&law, &trajectory, start, end, &options).expect("turns");
    assert_eq!(
        turns,
        core::gnss_turn_seasons(&law, &trajectory, start, end, &options).expect("core turns")
    );
    let limits = gnss_turn_limits(&law).expect("limits");
    assert!(matches!(
        limits.noon.map(|turn| turn.limit),
        Some(BetaLimit::YawRate { .. })
    ));
    assert_eq!(
        yaw_rate_beta_limit_rad(1.0, 1.0).map(f64::to_bits),
        Ok(std::f64::consts::FRAC_PI_4.to_bits())
    );
    assert!(matches!(
        yaw_rate_beta_limit_rad(1.0, 0.0),
        Err(SeasonError::InvalidInput {
            field: "yaw_rate_rad_s",
            ..
        })
    ));

    let build = |_: usize| OrbitAttitudeTrajectory::from_eckstein_hechler(&orbit);
    let laws = [Some(law), None];
    let serial = constellation_seasons_serial(&laws, build, start, end, &options);
    assert_eq!(
        serial,
        constellation_seasons_parallel(&laws, build, start, end, &options)
    );
    let first = serial[0].as_ref().expect("satellite seasons");
    assert_eq!(first.eclipse, seasons);
    assert_eq!(first.turns, turns);

    let sample: AttitudeSample = {
        use sidereon::astro::attitude::gnss::AttitudeTrajectory;
        trajectory.sample(start).expect("state at the epoch")
    };
    let geometry = season_geometry(&sample, &SeasonOptions::default()).expect("geometry");
    assert!(geometry.umbra_clearance_rad > geometry.penumbra_clearance_rad);
    assert!(matches!(
        eclipse_seasons(&trajectory, end, start, &options),
        Err(SeasonError::InvalidInput { field: "end_s", .. })
    ));
}
