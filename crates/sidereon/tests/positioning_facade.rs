use sidereon::astro::time::RtklibEpoch;
use sidereon::rtk_filter::{
    rtklib_satellite_number, rtklib_satellite_system, RelposAmbiguityMode, RelposEpoch,
    RelposError, RelposGlonassAmbiguityMode, RelposMode, RelposObservation, RelposOptions,
    RelposReceiver, RelposRoverFix, RelposStatus, RtklibRelpos, RTKLIB_MAXSAT,
};
use sidereon::GnssSystem;

#[test]
fn ppp_filter_update_matches_core() {
    use sidereon::precise_positioning::{ppp_filter_update, PppFilterError};

    let mut state = [12.5, -3.0];
    let mut covariance = [4.0, 0.25, 0.25, 2.0];
    let (mut expected_state, mut expected_covariance) = (state, covariance);
    let design = [1.0, -0.5];
    let innovation = [0.875];
    let noise = [0.1];
    ppp_filter_update(&mut state, &mut covariance, &design, &innovation, &noise).unwrap();
    sidereon_core::precise_positioning::ppp_filter_update(
        &mut expected_state,
        &mut expected_covariance,
        &design,
        &innovation,
        &noise,
    )
    .unwrap();
    assert_eq!(state.map(f64::to_bits), expected_state.map(f64::to_bits));
    assert_eq!(
        covariance.map(f64::to_bits),
        expected_covariance.map(f64::to_bits)
    );
    assert_eq!(
        ppp_filter_update(&mut state, &mut covariance, &[], &innovation, &noise),
        Err(PppFilterError::Dimensions)
    );
}

#[test]
fn rtklib_satellite_numbers_match_core() {
    assert_eq!(RTKLIB_MAXSAT, sidereon_core::rtk_filter::RTKLIB_MAXSAT);
    for sat in 1..=RTKLIB_MAXSAT {
        let (system, prn) = rtklib_satellite_system(sat).unwrap();
        assert_eq!(
            Some((system, prn)),
            sidereon_core::rtk_filter::rtklib_satellite_system(sat)
        );
        assert_eq!(
            rtklib_satellite_number(system, prn),
            sidereon_core::rtk_filter::rtklib_satellite_number(system, prn)
        );
    }
}

#[test]
fn rtklib_relpos_epoch_matches_core() {
    let mut options = RelposOptions::default();
    assert!(matches!(
        RtklibRelpos::new(options.clone()),
        Err(RelposError::InvalidOptions(_))
    ));
    options.mode = RelposMode::Static;
    options.dynamics = false;
    options.frequencies = 1;
    options.glonass_ambiguity_mode = RelposGlonassAmbiguityMode::Off;
    options.ambiguity_mode = RelposAmbiguityMode::Off;
    options.base_ecef_m = [6_378_137.0, 0.0, 0.0];

    let time = RtklibEpoch::new(630_000_000, 0.25).unwrap();
    let positions = [
        [26.0e6, 0.0, 0.0],
        [20.0e6, 17.0e6, 0.0],
        [20.0e6, -17.0e6, 0.0],
        [20.0e6, 0.0, 17.0e6],
        [20.0e6, 0.0, -17.0e6],
    ];
    let mut observations = Vec::new();
    for receiver in [RelposReceiver::Rover, RelposReceiver::Base] {
        for (prn, position) in (1..).zip(positions) {
            let mut obs = RelposObservation::new(GnssSystem::Gps, prn, receiver, time);
            obs.satellite_position_m = position;
            obs.satellite_health = 0;
            obs.codes[0] = 1;
            obs.frequency_hz[0] = 1_575_420_000.0;
            obs.pseudorange_m[0] = 21_000_000.0;
            obs.carrier_phase_cycles[0] = 110_000_000.0;
            if receiver == RelposReceiver::Rover {
                obs.carrier_phase_cycles[0] += f64::from(prn);
            }
            observations.push(obs);
        }
    }
    let mut fix = RelposRoverFix::new(true, time, [6_378_137.0, 1.0, -0.5]);
    fix.azimuth_elevation_rad = vec![[0.0, 0.7]; positions.len()];
    let epoch = RelposEpoch::new(observations, fix);
    let mut actual = RtklibRelpos::new(options.clone()).unwrap();
    let mut expected = sidereon_core::rtk_filter::RtklibRelpos::new(options).unwrap();
    assert!(actual.update(&epoch).unwrap());
    assert!(expected.update(&epoch).unwrap());
    assert_eq!(actual.status(), RelposStatus::Float);
    assert_eq!(
        actual.status().rtklib_code(),
        expected.status().rtklib_code()
    );
    assert_eq!(actual.satellites(), expected.satellites());
    assert_eq!(actual.ratio().to_bits(), expected.ratio().to_bits());
    assert_eq!(
        actual.position_ecef_m().map(f64::to_bits),
        expected.position_ecef_m().map(f64::to_bits)
    );
    for (left, right) in [
        (actual.state(), expected.state()),
        (actual.covariance(), expected.covariance()),
        (actual.fixed_state(), expected.fixed_state()),
        (actual.fixed_covariance(), expected.fixed_covariance()),
    ] {
        assert_eq!(left.len(), right.len());
        for (a, b) in left.iter().zip(right) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}

#[test]
fn galileo_ionosphere_matches_core() {
    use sidereon::positioning::GalileoNequickCoeffs;
    use sidereon::{
        GalileoIonosphereModel, RinexSppAssemblySource, RinexSppBroadcastCorrections,
        RinexSppError, RinexSppOptions,
    };

    struct Source(Option<GalileoNequickCoeffs>);
    impl RinexSppAssemblySource for Source {
        fn rinex_spp_broadcast_corrections(&self) -> RinexSppBroadcastCorrections {
            RinexSppBroadcastCorrections {
                galileo_nequick: self.0,
                ..Default::default()
            }
        }
    }

    let obs = sidereon::parse_rinex_obs(
        "     3.05           OBSERVATION DATA    M (MIXED)           RINEX VERSION / TYPE
  3582105.2910   532589.7313  5232754.8054                  APPROX POSITION XYZ
E    1 C1C                                                  SYS / # / OBS TYPES
                                                            END OF HEADER
> 2020 06 25 00 00  0.0000000  0  1
E01  23456789.125\n",
    )
    .unwrap();
    let source = Source(Some(GalileoNequickCoeffs {
        ai0: 78.5,
        ai1: -0.375,
        ai2: 0.015625,
    }));
    let options = RinexSppOptions::default_for(&obs).unwrap();
    assert_eq!(
        options.galileo_ionosphere,
        GalileoIonosphereModel::GpsKlobuchar
    );
    let options = options.with_galileo_ionosphere(GalileoIonosphereModel::NequickG);
    let actual = sidereon::spp_inputs_from_rinex_obs(&obs, &source, &options).unwrap();
    let expected =
        sidereon_core::positioning::spp_inputs_from_rinex_obs(&obs, &source, &options).unwrap();
    let bits = |c: GalileoNequickCoeffs| [c.ai0, c.ai1, c.ai2].map(f64::to_bits);
    assert_eq!(
        bits(actual[0].inputs.galileo_nequick.unwrap()),
        bits(expected[0].inputs.galileo_nequick.unwrap())
    );
    assert_eq!(
        sidereon::spp_inputs_from_rinex_obs(&obs, &Source(None), &options).unwrap_err(),
        RinexSppError::MissingGalileoNequickCoefficients { epoch_index: 0 }
    );
}
