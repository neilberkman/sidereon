//! The broadcast ionosphere set each system takes in a solve, and what a solve without a
//! usable set does.

use sidereon_core::astro::time::RtklibEpoch;
use sidereon_core::atmosphere::NequickGArithmetic;
use sidereon_core::ephemeris::{BroadcastEphemeris, Sp3};
use sidereon_core::observables::ObservableEphemerisSource;
use sidereon_core::positioning::{
    solve, solve_rtklib, solve_spp_batch_serial, solve_static, solve_with_fallback,
    spp_inputs_from_rinex_obs, AppliedIonosphere, BroadcastIonosphere, Corrections,
    EphemerisSource, GalileoIonosphereModel, GalileoNequickCoeffs, KlobucharArea, KlobucharCoeffs,
    NavicL1Klobuchar, NequickGArithmeticSource, Observation, PseudorangeCode, ReceiverSolution,
    RinexSppOptions, RinexSppSource, RobustConfig, RtklibSppError, RtklibSppOptions, SolveInputs,
    SolvePolicy, SppError, SppInputErrorKind, StaticEpoch, StaticSolveError, StaticSolveOptions,
    SurfaceMet,
};
use sidereon_core::quality::{fde_spp, FdeError, FdeSppError, FdeSppOptions};
use sidereon_core::rinex::observations::ObservationFile;
use sidereon_core::staleness::StalenessPolicy;
use sidereon_core::{GnssSatelliteId, GnssSystem};

const GPS: KlobucharCoeffs = set(1.0e-8);
const REGIONAL: KlobucharCoeffs = set(4.0e-8);
const JAPAN: KlobucharCoeffs = set(7.0e-8);

/// A set whose daytime term is `amplitude_s` everywhere.
const fn set(amplitude_s: f64) -> KlobucharCoeffs {
    KlobucharCoeffs {
        alpha: [amplitude_s, 0.0, 0.0, 0.0],
        beta: [120_000.0, 0.0, 0.0, 0.0],
    }
}

fn fixture(path: &str) -> String {
    let path = format!("{}/tests/fixtures/{path}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("{path}: {error}"))
}

/// Satellites at rest over one receiver, and the sets of a navigation product.
struct Sky {
    satellites: Vec<(GnssSatelliteId, [f64; 3])>,
    receiver: [f64; 3],
    sets: BroadcastIonosphere,
}

impl EphemerisSource for Sky {
    fn position_clock_at_j2000_s(&self, sat: GnssSatelliteId, _: f64) -> Option<([f64; 3], f64)> {
        let (_, position) = self.satellites.iter().find(|(id, _)| *id == sat)?;
        Some((*position, 0.0))
    }

    fn broadcast_ionosphere_at_gpst_j2000_s(&self, _: f64) -> BroadcastIonosphere {
        self.sets
    }
}

/// Six satellites of `system` in the sky of a place in degrees.
fn sky(system: GnssSystem, [lat, lon]: [f64; 2], sets: BroadcastIonosphere) -> Sky {
    let (sin_lat, cos_lat) = libm::sincos(lat.to_radians());
    let (sin_lon, cos_lon) = libm::sincos(lon.to_radians());
    let up = [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat];
    let east = [-sin_lon, cos_lon, 0.0];
    let north = [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat];
    let receiver = up.map(|axis| axis * 6_378_137.0);
    let directions = [
        (0.0, 80.0),
        (30.0, 35.0),
        (100.0, 50.0),
        (170.0, 25.0),
        (240.0, 45.0),
        (310.0, 60.0),
    ];
    let satellites = (1..)
        .zip(directions)
        .map(|(prn, (azimuth, elevation))| {
            let (sin_az, cos_az) = libm::sincos(f64::to_radians(azimuth));
            let (sin_el, cos_el) = libm::sincos(f64::to_radians(elevation));
            let position = core::array::from_fn(|i| {
                let level = cos_el * (cos_az * north[i] + sin_az * east[i]);
                receiver[i] + 2.3e7 * (level + sin_el * up[i])
            });
            (GnssSatelliteId::new(system, prn).unwrap(), position)
        })
        .collect();
    Sky {
        satellites,
        receiver,
        sets,
    }
}

/// Inputs without a set, at noon of the place, for ranges without delays.
fn inputs(sky: &Sky, lon: f64) -> SolveInputs {
    let [x, y, z] = sky.receiver;
    SolveInputs {
        observations: sky
            .satellites
            .iter()
            .map(|&(satellite_id, position)| Observation {
                satellite_id,
                pseudorange_m: distance_m(position, sky.receiver),
            })
            .collect(),
        t_rx_j2000_s: 646_315_200.0,
        t_rx_second_of_day_s: (43_200.0 - lon * 240.0).rem_euclid(86_400.0),
        day_of_year: 177.0,
        initial_guess: [x + 100.0, y - 100.0, z + 100.0, 0.0],
        ..SolveInputs::default()
    }
}

fn distance_m(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3)
        .map(|i| (a[i] - b[i]) * (a[i] - b[i]))
        .sum::<f64>()
        .sqrt()
}

fn sets(change: impl Fn(&mut BroadcastIonosphere)) -> BroadcastIonosphere {
    let mut sets = BroadcastIonosphere::default();
    change(&mut sets);
    sets
}

const TROPOSPHERE_ONLY: Corrections = Corrections {
    ionosphere: false,
    troposphere: true,
};

/// Whether a solve was refused for the field `klobuchar`, which nothing states.
fn lacks_gps_set(error: &SppError) -> bool {
    refused_for(error, "klobuchar", SppInputErrorKind::Missing)
}

fn refused_for(error: &SppError, name: &str, reason: SppInputErrorKind) -> bool {
    matches!(error, SppError::InvalidInput { field, kind } if *field == name && *kind == reason)
}

/// The refusal of the first epoch of a static solve.
fn first_epoch_error(error: StaticSolveError) -> SppError {
    match error {
        StaticSolveError::EpochInput {
            epoch_index: 0,
            source,
        } => source,
        other => panic!("{other:?}"),
    }
}

/// The delay of a set is the one on the carrier its interface document names. The same
/// ranges of GPS satellites with the same set on L1 therefore give the same position.
/// Only the BeiDou set has a geometry of its own.
#[test]
fn each_system_takes_its_set_in_its_area() {
    let regional = sets(|sets| {
        sets.gps = Some(GPS);
        sets.beidou = Some(REGIONAL);
        sets.navic = Some(REGIONAL);
        sets.qzss_wide_area = Some(REGIONAL);
        sets.qzss_japan_area = Some(JAPAN);
    });
    let wide_only = sets(|sets| {
        sets.gps = Some(GPS);
        sets.qzss_wide_area = Some(REGIONAL);
    });
    let gps_only = sets(|sets| sets.gps = Some(GPS));
    let (prague, tokyo) = ([50.1, 14.4], [35.7, 139.7]);
    let (bangkok, bangalore) = ([13.7, 100.5], [13.0, 77.6]);
    let solution = |system, place: [f64; 2], sets| -> ReceiverSolution {
        let mut sky = sky(system, place, sets);
        // Four satellites, so that the weights of a system do not move the position.
        sky.satellites
            .retain(|(satellite, _)| [1, 2, 4, 5].contains(&satellite.prn));
        solve(&sky, &inputs(&sky, place[1]), false).unwrap()
    };
    use AppliedIonosphere::{
        BeidouKlobuchar, GpsKlobuchar, NavicKlobuchar, QzssJapanAreaKlobuchar,
        QzssWideAreaKlobuchar,
    };
    use GnssSystem::{BeiDou, Navic, Qzss};
    for (system, place, held, model, set) in [
        (BeiDou, prague, regional, BeidouKlobuchar, REGIONAL),
        (Navic, bangalore, regional, NavicKlobuchar, REGIONAL),
        (Navic, bangkok, regional, NavicKlobuchar, REGIONAL),
        (Qzss, tokyo, regional, QzssJapanAreaKlobuchar, JAPAN),
        (Qzss, bangkok, regional, QzssWideAreaKlobuchar, REGIONAL),
        (Qzss, tokyo, wide_only, QzssWideAreaKlobuchar, REGIONAL),
        (Qzss, prague, regional, GpsKlobuchar, GPS),
    ] {
        let name = format!("{system:?} at {place:?}");
        let found = solution(system, place, held);
        assert_eq!(found.ionosphere_models, [(system, model)], "{name}");
        let on_l1 = solution(GnssSystem::Gps, place, sets(|sets| sets.gps = Some(set)));
        assert_eq!(on_l1.ionosphere_models, [(GnssSystem::Gps, GpsKlobuchar)]);
        let apart = distance_m(found.position.as_array(), on_l1.position.as_array());
        if model == BeidouKlobuchar {
            assert!(apart > 0.1 && apart < 2.0, "{name}: {apart} m");
        } else {
            assert!(apart < 1.0e-6, "{name}: {apart} m");
        }
        let with_gps_set = solution(system, place, gps_only);
        assert_eq!(with_gps_set.ionosphere_models, [(system, GpsKlobuchar)]);
        let moved = distance_m(found.position.as_array(), with_gps_set.position.as_array());
        assert_eq!(moved > 0.5, model != GpsKlobuchar, "{name}: {moved} m");
    }
    // The NavIC set of the L1 message comes first inside the area it states, here with
    // another amplitude, also outside the service area.
    let of_l1 = |longitude_deg: [f64; 2]| {
        sets(|sets| {
            *sets = regional;
            let area = KlobucharArea::new(longitude_deg, [-10.0, 60.0]);
            sets.navic_l1 = Some(NavicL1Klobuchar::new(JAPAN, area));
        })
    };
    for (place, held, model, set) in [
        (bangalore, of_l1([70.0, 90.0]), NavicKlobuchar, JAPAN),
        (bangalore, of_l1([80.0, 90.0]), NavicKlobuchar, REGIONAL),
        (prague, of_l1([10.0, 90.0]), NavicKlobuchar, JAPAN),
        (prague, of_l1([70.0, 90.0]), GpsKlobuchar, GPS),
    ] {
        let found = solution(Navic, place, held);
        assert_eq!(found.ionosphere_models, [(Navic, model)], "{place:?}");
        if model == GpsKlobuchar {
            // The delay of this set is on L1, not on L5.
            assert_eq!(found.position, solution(Navic, place, gps_only).position);
            continue;
        }
        let on_l1 = solution(GnssSystem::Gps, place, sets(|sets| sets.gps = Some(set)));
        let apart = distance_m(found.position.as_array(), on_l1.position.as_array());
        assert!(apart < 1.0e-6, "{place:?}: {apart} m");
    }
    // Outside its area NavIC takes the GPS set, scaled from L1 to L5.
    let (inside, outside) = (
        solution(Navic, prague, gps_only),
        solution(Navic, prague, regional),
    );
    assert_eq!(outside.ionosphere_models, [(Navic, GpsKlobuchar)]);
    assert_eq!(inside.position, outside.position);
}

/// Ranges with the B1I delays of `beidou_klobuchar_mpmath.json`, which come from the
/// formulas of BDS-SIS-ICD-B1I-3.0, 5.2.4.7, give the position that ranges without
/// delays give without the ionosphere.
#[test]
fn a_beidou_set_corrects_the_delays_of_the_interface_document() {
    let doc: serde_json::Value =
        serde_json::from_str(&fixture("beidou_klobuchar_mpmath.json")).unwrap();
    let lon = doc["sky"]["lon_deg"].as_f64().unwrap();
    let of_set = &doc["sets"][doc["sky"]["set"].as_str().unwrap()];
    let four = |name: &str| core::array::from_fn(|i| of_set[name][i].as_f64().unwrap());
    let beidou = KlobucharCoeffs {
        alpha: four("alpha"),
        beta: four("beta"),
    };
    let held = sets(|sets| {
        sets.gps = Some(GPS);
        sets.beidou = Some(beidou);
    });
    let sky = sky(GnssSystem::BeiDou, [0.0, lon], held);
    let without_delays = SolveInputs {
        corrections: Corrections::NONE,
        ..inputs(&sky, lon)
    };
    assert_eq!(
        without_delays.t_rx_second_of_day_s,
        doc["sky"]["gps_second_of_day"].as_f64().unwrap()
    );
    let rows = doc["sky"]["rows"].as_array().unwrap();
    assert_eq!(rows.len(), without_delays.observations.len());
    let mut with_delays = SolveInputs {
        corrections: Corrections::IONO,
        ..without_delays.clone()
    };
    for (observation, row) in with_delays.observations.iter_mut().zip(rows) {
        observation.pseudorange_m += row[2].as_f64().unwrap();
    }
    let run = |inputs: &SolveInputs| {
        let robust = SolveInputs {
            robust: Some(RobustConfig::default()),
            ..inputs.clone()
        };
        let epochs = [StaticEpoch::from_solve_inputs(inputs.clone())];
        let options = StaticSolveOptions::from_solve_inputs(inputs, false);
        [
            solve(&sky, inputs, false).unwrap().position,
            solve(&sky, &robust, false).unwrap().position,
            solve_static(&sky, &epochs, options).unwrap().position,
        ]
        .map(|position| position.as_array())
    };
    for (found, expected) in run(&with_delays).into_iter().zip(run(&without_delays)) {
        let apart = distance_m(found, expected);
        assert!(apart < 1.0e-4, "{apart} m");
    }
    // The same set as the GPS one, on the same ranges, does not.
    let as_gps = SolveInputs {
        klobuchar: beidou,
        ..with_delays.clone()
    };
    let gps_form = NequickGArithmeticSource::new(&sky, NequickGArithmetic::Exact)
        .with_broadcast_ionosphere(BroadcastIonosphere::default());
    let moved = distance_m(
        solve(&gps_form, &as_gps, false)
            .unwrap()
            .position
            .as_array(),
        run(&without_delays)[0],
    );
    assert!(moved > 0.5, "{moved} m");
}

/// The first ESBC epoch from its files with the default options.
fn assembled(
    product: &BroadcastEphemeris,
    options: impl Fn(RinexSppOptions) -> RinexSppOptions,
) -> SolveInputs {
    let observations =
        ObservationFile::parse(&fixture("obs/ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx"))
            .expect("observation file");
    let options = options(RinexSppOptions::default_for(&observations).unwrap());
    let mut epochs = spp_inputs_from_rinex_obs(&observations, product, &options).unwrap();
    // The second of day moves only the ionosphere, here to the middle of the day.
    SolveInputs {
        t_rx_second_of_day_s: 41_000.0,
        ..epochs.remove(0).inputs
    }
}

fn product() -> BroadcastEphemeris {
    BroadcastEphemeris::from_nav(&fixture("nav/ESBC00DNK_R_20201770000_01D_MN.rnx")).unwrap()
}

/// `inputs` without the sets that assembly put in.
fn without_sets(inputs: &SolveInputs) -> SolveInputs {
    SolveInputs {
        klobuchar: KlobucharCoeffs::UNSTATED,
        beidou_klobuchar: None,
        galileo_nequick: None,
        ..inputs.clone()
    }
}

#[test]
fn both_corrections_are_on_by_default() {
    assert_eq!(Corrections::default(), Corrections::IONO_TROPO);
    assert_eq!(SolveInputs::default().corrections, Corrections::IONO_TROPO);
    let options =
        RinexSppOptions::new(sidereon_core::rinex::observations::SignalPolicy::rtcm_default());
    assert_eq!(options.corrections, Corrections::IONO_TROPO);
    assert_eq!(
        options.galileo_ionosphere,
        GalileoIonosphereModel::Broadcast
    );
}

/// Rows without a set and epochs assembled from the files give the same bits: the GPS
/// and the Galileo set of the product.
#[test]
fn rows_and_files_take_the_sets_of_the_product() {
    let product = product();
    let from_files = assembled(&product, |options| options);
    let rows = without_sets(&from_files);
    let expected = solve(&product, &from_files, false).unwrap();
    let found = solve(&product, &rows, false).unwrap();
    assert_eq!(found.position, expected.position);
    assert_eq!(found.ionosphere_models, expected.ionosphere_models);
    let model = |solution: &ReceiverSolution, system| {
        let models = &solution.ionosphere_models;
        models.iter().find(|row| row.0 == system).map(|row| row.1)
    };
    let galileo = GnssSystem::Galileo;
    assert_eq!(model(&found, galileo), Some(AppliedIonosphere::NequickG));
    assert_eq!(
        model(&found, GnssSystem::Gps),
        Some(AppliedIonosphere::GpsKlobuchar)
    );

    // The GPS set on Galileo is stated.
    let stated = SolveInputs {
        galileo_nequick: Some(GalileoNequickCoeffs::USE_GPS_KLOBUCHAR),
        ..rows.clone()
    };
    let on_galileo = solve(&product, &stated, false).unwrap();
    assert_eq!(
        model(&on_galileo, galileo),
        Some(AppliedIonosphere::GpsKlobuchar)
    );
    assert_ne!(on_galileo.position, found.position);
    let option = assembled(&product, |options| {
        options.with_galileo_ionosphere(GalileoIonosphereModel::GpsKlobuchar)
    });
    let from_option = solve(&product, &option, false).unwrap();
    assert_eq!(from_option.position, on_galileo.position);

    // Without the ionosphere no model is listed.
    let off = SolveInputs {
        corrections: TROPOSPHERE_ONLY,
        ..rows.clone()
    };
    assert!(solve(&product, &off, false)
        .unwrap()
        .ionosphere_models
        .is_empty());

    // The static solve and the batch read the same sets.
    let options = StaticSolveOptions::from_solve_inputs(&rows, false);
    let run = |inputs: &SolveInputs| {
        let epochs = [StaticEpoch::from_solve_inputs(inputs.clone())];
        solve_static(&product, &epochs, options).unwrap().position
    };
    assert_eq!(run(&rows), run(&from_files));
    let batch = solve_spp_batch_serial(&product, &[rows], false, SolvePolicy::default());
    assert_eq!(batch[0].as_ref().unwrap().position, expected.position);
}

/// Without a GPS set in the inputs or the product a solve that needs one is refused.
#[test]
fn a_missing_gps_set_is_refused() {
    let prague = [50.1, 14.4];
    let gps = sky(GnssSystem::Gps, prague, BroadcastIonosphere::default());
    let rows = inputs(&gps, prague[1]);
    assert!(lacks_gps_set(&solve(&gps, &rows, false).unwrap_err()));
    let epochs = [StaticEpoch::from_solve_inputs(rows.clone())];
    let options = StaticSolveOptions::from_solve_inputs(&rows, false);
    let error = solve_static(&gps, &epochs, options).unwrap_err();
    assert!(lacks_gps_set(&first_epoch_error(error)));
    // Stated, given with the source, or not needed.
    let stated = SolveInputs {
        klobuchar: KlobucharCoeffs::GPS_2004_01_01,
        ..rows.clone()
    };
    let expected = solve(&gps, &stated, false).unwrap();
    let of_2004 = sets(|sets| sets.gps = Some(KlobucharCoeffs::GPS_2004_01_01));
    let with_sets = NequickGArithmeticSource::new(&gps, NequickGArithmetic::Exact)
        .with_broadcast_ionosphere(of_2004);
    assert_eq!(
        solve(&with_sets, &rows, false).unwrap().position,
        expected.position
    );
    let off = SolveInputs {
        corrections: TROPOSPHERE_ONLY,
        ..rows
    };
    solve(&gps, &off, false).unwrap();
    // BeiDou with its own set reads no GPS set.
    let own = sets(|sets| sets.beidou = Some(REGIONAL));
    let beidou = sky(GnssSystem::BeiDou, prague, own);
    solve(&beidou, &inputs(&beidou, prague[1]), false).unwrap();
}

/// QZSS and NavIC alone take their own set inside the area it is for, and a solve needs
/// no GPS set there. Outside, or without a set of their own, it is refused.
#[test]
fn a_regional_system_needs_a_gps_set_only_outside_the_area_of_its_own() {
    use GnssSystem::{Navic, Qzss};
    let (prague, tokyo) = ([50.1, 14.4], [35.7, 139.7]);
    let (bangkok, bangalore) = ([13.7, 100.5], [13.0, 77.6]);
    let none = BroadcastIonosphere::default();
    let wide = sets(|sets| sets.qzss_wide_area = Some(REGIONAL));
    let japan = sets(|sets| sets.qzss_japan_area = Some(JAPAN));
    let l5 = sets(|sets| sets.navic = Some(REGIONAL));
    let l1 = sets(|sets| {
        let area = KlobucharArea::new([70.0, 90.0], [-10.0, 60.0]);
        sets.navic_l1 = Some(NavicL1Klobuchar::new(JAPAN, area));
    });
    for (system, place, own, inside) in [
        (Qzss, tokyo, wide, true),
        (Qzss, tokyo, japan, true),
        (Qzss, bangkok, wide, true),
        (Qzss, bangkok, japan, false),
        (Qzss, prague, wide, false),
        (Qzss, prague, japan, false),
        (Qzss, tokyo, none, false),
        (Qzss, tokyo, l5, false),
        (Navic, bangalore, l5, true),
        (Navic, bangalore, l1, true),
        (Navic, bangkok, l5, true),
        (Navic, bangkok, l1, false),
        (Navic, prague, l5, false),
        (Navic, prague, l1, false),
        (Navic, bangalore, none, false),
        (Navic, bangalore, wide, false),
    ] {
        let name = format!("{system:?} at {place:?} with {own:?}");
        let held = sky(system, place, own);
        let with_gps_set = sky(system, place, own.or(sets(|sets| sets.gps = Some(GPS))));
        let near = inputs(&held, place[1]);
        // From the centre of the Earth the iterations pass through other places.
        let far = SolveInputs {
            initial_guess: [0.0; 4],
            ..near.clone()
        };
        for rows in [near, far] {
            let robust = SolveInputs {
                robust: Some(RobustConfig::default()),
                ..rows.clone()
            };
            for rows in [&rows, &robust] {
                let found = solve(&held, rows, false);
                let expected = solve(&with_gps_set, rows, false).unwrap();
                if inside {
                    let found = found.unwrap_or_else(|error| panic!("{name}: {error}"));
                    assert_eq!(
                        found.ionosphere_models, expected.ionosphere_models,
                        "{name}"
                    );
                    let apart = distance_m(found.position.as_array(), expected.position.as_array());
                    assert!(apart < 1.0e-6, "{name}: {apart} m");
                } else {
                    assert!(lacks_gps_set(&found.unwrap_err()), "{name}");
                }
            }
            let found = fde_spp(&held, &rows, false, &FdeSppOptions::default());
            match found {
                Ok(_) => assert!(inside, "{name}"),
                Err(FdeError::Solve(FdeSppError::Spp(error))) => {
                    assert!(!inside && lacks_gps_set(&error), "{name}: {error}");
                }
                Err(other) => panic!("{name}: {other:?}"),
            }
            for epochs in 1..=2 {
                let epochs = vec![StaticEpoch::from_solve_inputs(rows.clone()); epochs];
                let options = StaticSolveOptions::from_solve_inputs(&rows, false);
                let found = solve_static(&held, &epochs, options);
                if inside {
                    let found = found.unwrap_or_else(|error| panic!("{name}: {error}"));
                    let expected = solve_static(&with_gps_set, &epochs, options).unwrap();
                    let apart = distance_m(found.position.as_array(), expected.position.as_array());
                    assert!(apart < 1.0e-6, "{name}: {apart} m");
                } else {
                    let error = first_epoch_error(found.unwrap_err());
                    assert!(lacks_gps_set(&error), "{name}: {error}");
                }
            }
        }
    }
}

/// An ionosphere-free pseudorange holds no delay to correct.
#[test]
fn an_ionosphere_free_code_with_the_ionosphere_corrected_is_refused() {
    let product = product();
    let mut rows = assembled(&product, |options| options);
    rows.pseudorange_code = PseudorangeCode::IonosphereFree;
    let refused = |error: &SppError| {
        refused_for(
            error,
            "corrections.ionosphere",
            SppInputErrorKind::OutOfRange,
        )
    };
    assert!(refused(&solve(&product, &rows, false).unwrap_err()));
    let epochs = [StaticEpoch::from_solve_inputs(rows.clone())];
    let options = StaticSolveOptions::from_solve_inputs(&rows, false);
    let error = solve_static(&product, &epochs, options).unwrap_err();
    assert!(refused(&first_epoch_error(error)));
    rows.corrections = TROPOSPHERE_ONLY;
    solve(&product, &rows, false).unwrap();
}

/// The precise solve of a fallback takes the sets of the broadcast product, which the
/// SP3 product has not.
#[test]
fn the_precise_solve_of_a_fallback_takes_the_sets_of_the_broadcast_product() {
    let product = product();
    let sp3 = Sp3::parse(fixture("sp3/made_up_day_20201770000_01D_05M.sp3").as_bytes()).unwrap();
    let rows = without_sets(&assembled(&product, |options| options));
    assert!(lacks_gps_set(&solve(&sp3, &rows, false).unwrap_err()));
    let of_product = product.broadcast_ionosphere_at_gpst_j2000_s(rows.t_rx_j2000_s);
    assert!(of_product.gps.is_some() && of_product.galileo.is_some());
    let with_sets = NequickGArithmeticSource::new(&sp3, NequickGArithmetic::Exact)
        .with_broadcast_ionosphere(of_product);
    let expected = solve(&with_sets, &rows, false).unwrap();
    let sourced = solve_with_fallback(
        std::slice::from_ref(&sp3),
        &product,
        &rows,
        StalenessPolicy::days(0.0),
        false,
    )
    .unwrap();
    assert_eq!(sourced.solution.position, expected.position);
    assert_eq!(
        sourced.solution.ionosphere_models,
        expected.ionosphere_models
    );
}

/// `solve_rtklib` gives the GPS set to every system. An epoch assembled from files keeps
/// what the files state; any other statement it does not read is refused.
#[test]
fn solve_rtklib_refuses_what_it_does_not_read() {
    let product = product();
    let inputs = assembled(&product, |options| options);
    assert!(inputs.galileo_nequick.is_some());
    let epoch = RtklibEpoch::from_civil(2020, 6, 25, 0, 0, 0.0).unwrap();
    let run = |inputs: &SolveInputs| {
        solve_rtklib(&product, inputs, epoch, RtklibSppOptions::default())
            .map(|solution| solution.position_m)
    };
    let expected = run(&inputs).unwrap();
    assert_eq!(run(&without_sets(&inputs)), Ok(expected));
    let refused = [
        SolveInputs {
            beidou_klobuchar: Some(REGIONAL),
            ..inputs.clone()
        },
        SolveInputs {
            galileo_nequick: Some(GalileoNequickCoeffs {
                ai0: 60.0,
                ai1: 0.0,
                ai2: 0.0,
            }),
            ..inputs.clone()
        },
        SolveInputs {
            met: SurfaceMet::STANDARD_SEA_LEVEL,
            ..inputs.clone()
        },
        SolveInputs {
            robust: Some(RobustConfig::default()),
            ..inputs.clone()
        },
    ];
    for inputs in refused {
        assert_eq!(run(&inputs), Err(RtklibSppError::InvalidInput));
    }
}

/// A precise source with its broadcast context gives the observables of the source.
#[test]
fn a_source_with_broadcast_context_gives_the_observables_of_its_ephemeris() {
    let product = product();
    let sp3 = Sp3::parse(fixture("sp3/made_up_day_20201770000_01D_05M.sp3").as_bytes()).unwrap();
    let source = RinexSppSource::with_broadcast_context(&sp3, &product);
    let t = 646_315_200.0 + 3_600.0;
    for name in ["G07", "E05", "C19"] {
        let sat = name.parse::<GnssSatelliteId>().unwrap();
        assert_eq!(
            source.observable_state_at_j2000_s(sat, t),
            sp3.observable_state_at_j2000_s(sat, t),
            "{name}"
        );
    }
    assert_eq!(source.observable_time_scale(), sp3.observable_time_scale());
}
