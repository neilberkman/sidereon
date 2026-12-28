//! A solve over an SBAS-corrected source takes the ionosphere grid of the GEO where its
//! inputs state no ionosphere.

use std::sync::Arc;

use sidereon_core::astro::math::vec3::norm3;
use sidereon_core::astro::time::model::{GnssWeekTow, TimeScale};
use sidereon_core::astro::time::ExactEpoch;
use sidereon_core::atmosphere::NequickGArithmetic;
use sidereon_core::constants::{C_M_S, F_L1_HZ, GPS_EPOCH_TO_J2000_S, SECONDS_PER_WEEK};
use sidereon_core::ephemeris::{BroadcastEphemeris, Sp3};
use sidereon_core::estimation::recipe::SolverRecipe;
use sidereon_core::frame::ItrfPositionM;
use sidereon_core::observables::{predict, PredictOptions};
use sidereon_core::positioning::{
    solve, solve_spp_batch_parallel, solve_spp_batch_serial, solve_spp_from_rinex_obs,
    solve_spp_from_rinex_obs_exact, solve_spp_from_rinex_obs_exact_with_policy, solve_static,
    solve_with_doppler_velocity, solve_with_exact_epoch, solve_with_fallback,
    solve_with_placement_pseudoranges, solve_with_policy, solve_with_solver,
    spp_inputs_from_rinex_obs, AppliedIonosphere, Corrections, EphemerisSource, ExactSolveInputs,
    GalileoIonosphereModel, GalileoNequickCoeffs, KlobucharCoeffs, NequickGArithmeticSource,
    Observation, ReceiverSolution, RinexSppOptions, RinexSppSource, RobustConfig, SolveInputs,
    SolvePolicy, SppPlacementOptions, StaticEpoch, StaticSolveOptions,
};
use sidereon_core::quality::{fde_spp, FdeSppOptions};
use sidereon_core::rinex::observations::ObservationFile;
use sidereon_core::sbas::{
    sbas_prn_to_sat, SbasCorrectedEphemeris, SbasCorrectedEphemerisOwned, SbasCorrectionStore,
    SbasIgpDelay, SbasIgpMask, SbasIonoDelays, SbasMessage, SpareBits,
};
use sidereon_core::staleness::StalenessPolicy;
use sidereon_core::{itrf_to_geodetic, GnssSatelliteId, GnssSystem};

const TROPOSPHERE_ONLY: Corrections = Corrections {
    ionosphere: false,
    troposphere: true,
};

/// Every band that has points for a receiver in Denmark.
const EUROPE: [u8; 4] = [3, 4, 5, 9];

fn fixture(path: &str) -> String {
    std::fs::read_to_string(format!(
        "{}/tests/fixtures/{path}",
        env!("CARGO_MANIFEST_DIR")
    ))
    .expect("fixture")
}

fn product() -> BroadcastEphemeris {
    BroadcastEphemeris::from_nav(&fixture("nav/ESBC00DNK_R_20201770000_01D_MN.rnx")).unwrap()
}

/// The first two epochs of the ESBC observations.
fn observations() -> ObservationFile {
    let text = fixture("obs/ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx");
    let end = text
        .match_indices("\n>")
        .nth(2)
        .map_or(text.len(), |(index, _)| index + 1);
    ObservationFile::parse(&text[..end]).unwrap()
}

fn options() -> RinexSppOptions {
    RinexSppOptions::default_for(&observations()).unwrap()
}

fn geo() -> GnssSatelliteId {
    sbas_prn_to_sat(123).unwrap()
}

/// A store with the delay messages of `bands`, sent at `t_j2000_s`: 6 m at every point.
fn store(bands: &[u8], t_j2000_s: f64) -> SbasCorrectionStore {
    let gps_s = t_j2000_s + GPS_EPOCH_TO_J2000_S;
    let week = (gps_s / SECONDS_PER_WEEK).floor();
    let epoch = GnssWeekTow::new(
        TimeScale::Gpst,
        week as u32,
        gps_s - week * SECONDS_PER_WEEK,
    )
    .unwrap();
    let mut store = SbasCorrectionStore::new();
    let mut ingest = |message| store.ingest(&message, geo(), epoch).unwrap();
    for &band_number in bands {
        let points = if band_number == 9 { 192 } else { 201 };
        ingest(SbasMessage::IgpMask(SbasIgpMask {
            preamble: 0x53,
            band_number,
            iodi: 1,
            mask: std::array::from_fn(|index| index < points),
            reserved: SpareBits(vec![(0, 4), (0, 1)]),
        }));
        for block_id in 0..14 {
            ingest(SbasMessage::IonoDelays(SbasIonoDelays {
                preamble: 0x53,
                band_number,
                block_id,
                iodi: 1,
                entries: std::array::from_fn(|_| SbasIgpDelay {
                    vertical_delay: 48,
                    givei: 5,
                }),
                reserved: SpareBits(vec![(0, 7)]),
            }));
        }
    }
    store
}

/// The rows of the two epochs, without the coefficients of the product.
fn rows(product: &BroadcastEphemeris) -> Vec<SolveInputs> {
    spp_inputs_from_rinex_obs(&observations(), product, &options())
        .unwrap()
        .into_iter()
        .map(|epoch| SolveInputs {
            klobuchar: KlobucharCoeffs::UNSTATED,
            beidou_klobuchar: None,
            galileo_nequick: None,
            ..epoch.inputs
        })
        .collect()
}

fn only_grid(solution: &ReceiverSolution) -> bool {
    let models = &solution.ionosphere_models;
    !models.is_empty()
        && models
            .iter()
            .all(|(_, model)| *model == AppliedIonosphere::SbasGrid)
}

/// The debug text of a solution states every number so that it reads back to the same bits.
fn assert_same(found: &ReceiverSolution, expected: &ReceiverSolution) {
    assert_eq!(format!("{found:?}"), format!("{expected:?}"));
}

fn takes_the_grid(source: &dyn EphemerisSource, inputs: &SolveInputs) -> bool {
    only_grid(&solve(source, inputs, false).unwrap())
}

/// Each kind of solve gives the bits it gives after `apply_ionosphere`.
#[test]
fn every_solve_takes_the_grid_of_the_source() {
    let product = product();
    let rows = rows(&product);
    let store = store(&EUROPE, rows[0].t_rx_j2000_s - 10.0);
    let source = SbasCorrectedEphemeris::new(&product, &store, geo());
    let applied: Vec<SolveInputs> = rows
        .iter()
        .map(|inputs| {
            let mut inputs = inputs.clone();
            source.apply_ionosphere(&mut inputs, None);
            assert!(inputs.sbas_iono.is_some());
            inputs
        })
        .collect();
    let policy = SolvePolicy::default();
    let same = |name: &str, run: &dyn Fn(&[SolveInputs]) -> String| {
        let found = run(&rows);
        assert_eq!(found, run(&applied), "{name}");
        assert!(!found.contains("Err("), "{name}: {found}");
    };

    let expected = solve(&source, &applied[0], true).unwrap();
    assert!(only_grid(&expected));
    assert!(takes_the_grid(&source, &rows[0]));
    same("solve", &|rows| {
        format!("{:?}", solve(&source, &rows[0], true).unwrap())
    });
    same("solve_with_policy", &|rows| {
        let policy = SolvePolicy {
            coarse_search_seeds: Some(12),
            ..policy
        };
        format!(
            "{:?}",
            solve_with_policy(&source, &rows[0], true, policy).unwrap()
        )
    });
    same("solve_with_solver", &|rows| {
        let solver = SolverRecipe::OwnedDeterministicTrf;
        format!(
            "{:?}",
            solve_with_solver(&source, &rows[0], true, solver).unwrap()
        )
    });
    same("a robust solve", &|rows| {
        let robust = SolveInputs {
            robust: Some(RobustConfig::default()),
            ..rows[0].clone()
        };
        format!("{:?}", solve(&source, &robust, true).unwrap())
    });
    same("solve_with_exact_epoch", &|rows| {
        let exact = ExactSolveInputs {
            inputs: rows[0].clone(),
            receive_epoch: ExactEpoch::new(rows[0].t_rx_j2000_s as i64, 0).unwrap(),
        };
        format!(
            "{:?}",
            solve_with_exact_epoch(&source, &exact, true).unwrap()
        )
    });
    same("solve_with_placement_pseudoranges", &|rows| {
        let codes = rows[0]
            .observations
            .iter()
            .map(|row| (row.satellite_id, row.pseudorange_m))
            .collect();
        let placement = SppPlacementOptions::new(&codes);
        let solution = solve_with_placement_pseudoranges(&source, &rows[0], placement, true);
        format!("{:?}", solution.unwrap())
    });
    same("solve_with_doppler_velocity", &|rows| {
        format!(
            "{:?}",
            solve_with_doppler_velocity(&source, &rows[0], &[], true)
                .unwrap()
                .receiver
        )
    });
    same("solve_spp_batch_serial", &|rows| {
        format!("{:?}", solve_spp_batch_serial(&source, rows, true, policy))
    });
    same("fde_spp", &|rows| {
        let result = fde_spp(&source, &rows[0], true, &FdeSppOptions::default()).unwrap();
        assert!(only_grid(&result.solution));
        format!("{result:?}")
    });
    for count in [1, 2] {
        same("solve_static", &|rows| {
            let epochs: Vec<StaticEpoch> = rows[..count]
                .iter()
                .cloned()
                .map(StaticEpoch::from_solve_inputs)
                .collect();
            let options = StaticSolveOptions::from_solve_inputs(&rows[0], true);
            format!("{:?}", solve_static(&source, &epochs, options).unwrap())
        });
    }
    same("the broadcast solve of a fallback", &|rows| {
        let stale = StalenessPolicy::default();
        format!(
            "{:?}",
            solve_with_fallback(&[], &source, &rows[0], stale, true)
                .unwrap()
                .solution
        )
    });

    // The owned source, from several threads.
    let owned =
        SbasCorrectedEphemerisOwned::new(Arc::new(product.clone()), Arc::new(store.clone()), geo());
    assert_eq!(
        format!(
            "{:?}",
            solve_spp_batch_parallel(&owned, &rows, true, policy)
        ),
        format!(
            "{:?}",
            solve_spp_batch_serial(&source, &applied, true, policy)
        )
    );
    assert_same(&solve(&owned, &rows[0], true).unwrap(), &expected);
}

/// Epochs assembled from files take the grid, with and without a navigation product
/// beside the source, before the coefficients of that product.
#[test]
fn solves_from_rinex_files_take_the_grid_of_the_source() {
    let product = product();
    let rows = rows(&product);
    let store = store(&EUROPE, rows[0].t_rx_j2000_s - 10.0);
    let corrected = SbasCorrectedEphemeris::new(&product, &store, geo());
    let source = RinexSppSource::with_broadcast_context(&corrected, &product);
    let observations = observations();
    let options = options();
    let policy = SolvePolicy::default();

    let mut assembled = spp_inputs_from_rinex_obs(&observations, &product, &options).unwrap();
    assert_eq!(assembled.len(), 2);
    let expected: Vec<ReceiverSolution> = assembled
        .iter_mut()
        .map(|epoch| {
            assert_ne!(epoch.inputs.klobuchar, KlobucharCoeffs::UNSTATED);
            corrected.apply_ionosphere(&mut epoch.inputs, None);
            solve(&corrected, &epoch.inputs, true).unwrap()
        })
        .collect();
    assert!(expected.iter().all(only_grid));
    let serial = solve_spp_from_rinex_obs(&source, &observations, &options, true, policy);
    let exact = solve_spp_from_rinex_obs_exact(&source, &observations, &options, true);
    let exact_policy =
        solve_spp_from_rinex_obs_exact_with_policy(&source, &observations, &options, true, policy);
    let bare = RinexSppSource::new(&corrected);
    let without_context = solve_spp_from_rinex_obs(&bare, &observations, &options, true, policy);
    for (epoch, expected) in serial.unwrap().iter().zip(&expected) {
        assert_same(epoch.solution.as_ref().unwrap(), expected);
    }
    for epoch in exact.unwrap() {
        assert!(only_grid(&epoch.solution.unwrap()));
    }
    for epoch in exact_policy.unwrap() {
        assert!(only_grid(&epoch.solution.unwrap()));
    }
    for epoch in without_context.unwrap() {
        assert!(only_grid(&epoch.solution.unwrap()));
    }

    // A model stated for Galileo goes before the grid, and no grid is assembled without
    // the ionosphere.
    for options in [
        options
            .clone()
            .with_galileo_ionosphere(GalileoIonosphereModel::NequickG),
        options
            .clone()
            .with_galileo_ionosphere(GalileoIonosphereModel::GpsKlobuchar),
        options.clone().with_corrections(TROPOSPHERE_ONLY),
    ] {
        let epochs = spp_inputs_from_rinex_obs(&observations, &source, &options).unwrap();
        assert!(epochs.iter().all(|epoch| epoch.inputs.sbas_iono.is_none()));
        let solution = solve(&source, &epochs[0].inputs, false).unwrap();
        assert!(!only_grid(&solution));
    }
}

/// What the inputs state wins, a grid older than the limit of the store counts as none,
/// and the precise solve of a fallback keeps the coefficients.
#[test]
fn stated_coefficients_and_an_old_grid_leave_the_broadcast_models() {
    let product = product();
    let rows = rows(&product).remove(0);
    let t = rows.t_rx_j2000_s;
    let fresh = store(&EUROPE, t - 360.0);
    let source = SbasCorrectedEphemeris::new(&product, &fresh, geo());
    assert!(takes_the_grid(&source, &rows));
    let zeros = SolveInputs {
        beidou_klobuchar: Some(KlobucharCoeffs::UNSTATED),
        ..rows.clone()
    };
    assert!(takes_the_grid(&source, &zeros));

    let sets = product.broadcast_ionosphere_at_gpst_j2000_s(t);
    for stated in [
        SolveInputs {
            klobuchar: sets.gps.unwrap(),
            ..rows.clone()
        },
        SolveInputs {
            beidou_klobuchar: Some(KlobucharCoeffs::GPS_2004_01_01),
            ..rows.clone()
        },
        SolveInputs {
            galileo_nequick: sets.galileo,
            ..rows.clone()
        },
        SolveInputs {
            galileo_nequick: Some(GalileoNequickCoeffs::USE_GPS_KLOBUCHAR),
            ..rows.clone()
        },
    ] {
        // As over the product alone, which has no grid.
        let models =
            |source: &dyn EphemerisSource| solve(source, &stated, false).unwrap().ionosphere_models;
        assert_eq!(models(&source), models(&product));
    }
    let off = SolveInputs {
        corrections: TROPOSPHERE_ONLY,
        ..rows.clone()
    };
    let without = solve(&source, &off, false).unwrap();
    assert!(without.ionosphere_models.is_empty());

    let with_sets = NequickGArithmeticSource::new(&source, NequickGArithmetic::Exact)
        .with_broadcast_ionosphere(sets);
    let by_coefficients = solve(&with_sets, &rows, true).unwrap();
    assert!(!only_grid(&by_coefficients));
    let expired = store(&EUROPE, t - 361.0);
    let source_of_old_grid = SbasCorrectedEphemeris::new(&product, &expired, geo());
    assert_same(
        &solve(&source_of_old_grid, &rows, true).unwrap(),
        &by_coefficients,
    );

    let sp3 = Sp3::parse(fixture("sp3/made_up_day_20201770000_01D_05M.sp3").as_bytes()).unwrap();
    let precise = |broadcast: &dyn EphemerisSource| {
        let precise = std::slice::from_ref(&sp3);
        let stale = StalenessPolicy::days(0.0);
        solve_with_fallback(precise, broadcast, &rows, stale, false).unwrap()
    };
    let sourced = precise(&source);
    assert!(sourced.source.is_precise());
    assert_same(&sourced.solution, &precise(&product).solution);
}

/// Ranges with the delay of the grid give the receiver back; the coefficients leave the
/// difference of the two in the position. A satellite outside of the grid is left out.
#[test]
fn the_grid_of_the_source_gives_the_receiver_back() {
    let product = product();
    let mut inputs = rows(&product).remove(0);
    let t = inputs.t_rx_j2000_s;
    let store_of = |bands: &[u8]| store(bands, t - 10.0);
    let full = store_of(&EUROPE);
    let source = SbasCorrectedEphemeris::new(&product, &full, geo());
    let truth = [3_582_105.291, 532_589.731, 5_232_754.805];
    let receiver =
        itrf_to_geodetic(ItrfPositionM::new(truth[0], truth[1], truth[2]).unwrap()).unwrap();
    let grid = source.iono_grid().unwrap();
    inputs.corrections = Corrections::IONO;
    inputs
        .observations
        .retain(|row| row.satellite_id.system == GnssSystem::Gps);
    inputs.observations = inputs
        .observations
        .iter()
        .map(|row| {
            let sat = row.satellite_id;
            let seen = predict(&product, sat, truth, t, PredictOptions::default()).unwrap();
            let group_delay_s =
                EphemerisSource::single_frequency_group_delay_s(&product, sat, t).unwrap();
            let ionosphere_m = grid
                .slant_delay_m(
                    receiver,
                    seen.elevation_deg.to_radians(),
                    seen.azimuth_deg.to_radians(),
                    F_L1_HZ,
                )
                .unwrap();
            Observation {
                satellite_id: sat,
                pseudorange_m: seen.geometric_range_m
                    + C_M_S * (group_delay_s - seen.sat_clock_s.unwrap())
                    + ionosphere_m,
            }
        })
        .collect();
    let error_m = |solution: &ReceiverSolution| {
        let found = solution.position.as_array();
        norm3(std::array::from_fn(|axis| found[axis] - truth[axis]))
    };

    let with_grid = solve(&source, &inputs, false).unwrap();
    assert!(only_grid(&with_grid));
    let by_coefficients = solve(&product, &inputs, false).unwrap();
    let (grid_m, coefficients_m) = (error_m(&with_grid), error_m(&by_coefficients));
    println!("grid {grid_m} m, coefficients {coefficients_m} m");
    assert!(grid_m < 0.01, "{grid_m} m");
    assert!(coefficients_m > 1.0, "{coefficients_m} m");

    let part = store_of(&[4, 9]);
    let source = SbasCorrectedEphemeris::new(&product, &part, geo());
    let solution = solve(&source, &inputs, false).unwrap();
    assert!(only_grid(&solution));
    assert!(
        solution.used_sats.len() < with_grid.used_sats.len(),
        "{:?}",
        solution.used_sats
    );
    assert!(error_m(&solution) < 0.05, "{} m", error_m(&solution));
}
