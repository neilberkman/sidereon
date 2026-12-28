use std::path::PathBuf;

use sidereon_core::constants::{C_M_S, GPS_EPOCH_TO_J2000_S, SECONDS_PER_WEEK};
use sidereon_core::ephemeris::{
    observable_states_at_j2000_s, observable_states_at_shared_j2000_s, BroadcastEphemeris,
    ObservableEphemerisSource, ObservableStateBatch, ObservableStateElementStatus,
    PreciseEphemerisInterpolant, Sp3, OBSERVABLE_STATE_MISSING_POSITION_ECEF_M,
};
use sidereon_core::observables::{
    predict, pseudorange_transmit_geometry, pseudorange_transmit_satellite_state,
    pseudorange_transmit_velocity_m_s, ObservableState, ObservablesError, PredictOptions,
};
use sidereon_core::positioning::{solve, Corrections, Observation, SolveInputs};
use sidereon_core::ppp_corrections::CivilDateTime;
use sidereon_core::precise_positioning::{extrapolated_sats, FloatEpoch, FloatObservation};
use sidereon_core::scenario::{
    DeclaredScenarioSource, ScenarioExternalProduct, ScenarioExternalProductKind,
};
use sidereon_core::velocity::{self, VelocityObservation, VelocitySolveOptions};
use sidereon_core::{Error, GnssSatelliteId, GnssSystem};

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn load_sp3_fixture(name: &str) -> Sp3 {
    let bytes = std::fs::read(fixture_path(name)).expect("read SP3 fixture");
    Sp3::parse(&bytes).expect("parse SP3 fixture")
}

fn load_broadcast_fixture(name: &str) -> BroadcastEphemeris {
    let text = std::fs::read_to_string(fixture_path(name)).expect("read NAV fixture");
    BroadcastEphemeris::from_nav(&text).expect("parse NAV fixture")
}

fn sbas(prn: u8) -> GnssSatelliteId {
    GnssSatelliteId::new(GnssSystem::Sbas, prn).expect("valid SBAS satellite")
}

fn toe_j2000_s(record: &sidereon_core::ephemeris::BroadcastRecord) -> f64 {
    f64::from(record.toe.week) * SECONDS_PER_WEEK + record.toe.tow_s - GPS_EPOCH_TO_J2000_S
}

fn assert_state_bits_eq(actual: ObservableState, expected: ObservableState) {
    assert_eq!(
        actual.position_ecef_m.map(f64::to_bits),
        expected.position_ecef_m.map(f64::to_bits)
    );
    assert_eq!(
        actual.clock_s.map(f64::to_bits),
        expected.clock_s.map(f64::to_bits)
    );
}

fn assert_element_matches_scalar(
    batch: &ObservableStateBatch,
    index: usize,
    expected: Result<ObservableState, ObservablesError>,
) {
    match expected {
        Ok(state) => {
            assert_eq!(batch.element_results[index], Ok(()));
            assert_state_bits_eq(
                ObservableState {
                    position_ecef_m: batch.positions_ecef_m[index],
                    clock_s: batch.clocks_s[index],
                },
                state,
            );
            assert_state_bits_eq(batch.element(index).unwrap().unwrap(), state);
            assert_eq!(
                batch.element_status(index),
                Some(ObservableStateElementStatus::Valid)
            );
        }
        Err(error) => {
            assert_eq!(batch.element_results[index], Err(error.clone()));
            assert_eq!(
                batch.positions_ecef_m[index].map(f64::to_bits),
                OBSERVABLE_STATE_MISSING_POSITION_ECEF_M.map(f64::to_bits)
            );
            assert_eq!(batch.clocks_s[index], None);
            assert_eq!(batch.element(index).unwrap().unwrap_err(), &error);
        }
    }
}

fn assert_batch_bits_eq(actual: &ObservableStateBatch, expected: &ObservableStateBatch) {
    assert_eq!(actual.len(), expected.len());
    assert_eq!(actual.element_results, expected.element_results);
    for index in 0..actual.len() {
        assert_eq!(
            actual.positions_ecef_m[index].map(f64::to_bits),
            expected.positions_ecef_m[index].map(f64::to_bits),
            "position bits differ at index {index}"
        );
        assert_eq!(
            actual.clocks_s[index].map(f64::to_bits),
            expected.clocks_s[index].map(f64::to_bits),
            "clock bits differ at index {index}"
        );
    }
}

fn assert_batch_matches_scalar(
    source: &dyn ObservableEphemerisSource,
    satellites: &[GnssSatelliteId],
    epochs_j2000_s: &[f64],
    batch: &ObservableStateBatch,
) {
    assert_eq!(batch.len(), satellites.len());
    assert_eq!(batch.positions_ecef_m.len(), satellites.len());
    assert_eq!(batch.clocks_s.len(), satellites.len());
    assert_eq!(batch.element_results.len(), satellites.len());

    for (index, (&sat, &epoch_j2000_s)) in satellites.iter().zip(epochs_j2000_s.iter()).enumerate()
    {
        let expected = source.observable_state_at_j2000_s(sat, epoch_j2000_s);
        assert_element_matches_scalar(batch, index, expected);
    }
}

#[test]
fn precise_and_broadcast_state_batches_match_scalar_loop() {
    let sp3 = load_sp3_fixture("sp3/IGS0OPSFIN_20261330000_03H_15M_ORB.SP3");
    let options = sp3.interpolation_options().with_extrapolate(true);
    let sp3 = sp3.with_interpolation_options(options);
    let handle = PreciseEphemerisInterpolant::from_sp3(&sp3);
    let epochs = sp3.epochs_j2000_seconds();
    let nominal_step_s = epochs[1] - epochs[0];
    let shared_epoch = 0.5 * (epochs[1] + epochs[2]);
    let boundary_epoch = epochs[0] - nominal_step_s;
    let missing_precise = sbas(20);
    let precise_sats = [sp3.satellites()[0], sp3.satellites()[1], missing_precise];

    let direct_shared = observable_states_at_shared_j2000_s(&sp3, &precise_sats, shared_epoch);
    let shared_epochs = vec![shared_epoch; precise_sats.len()];
    assert_batch_matches_scalar(&sp3, &precise_sats, &shared_epochs, &direct_shared);
    assert_eq!(
        direct_shared.element_status(2),
        Some(ObservableStateElementStatus::Gap)
    );

    let handle_shared = handle.observable_states_at_shared_j2000_s(&precise_sats, shared_epoch);
    assert_batch_matches_scalar(&handle, &precise_sats, &shared_epochs, &handle_shared);
    assert_batch_bits_eq(&direct_shared, &handle_shared);

    let precise_epoch_sats = [
        sp3.satellites()[0],
        sp3.satellites()[1],
        missing_precise,
        sp3.satellites()[0],
    ];
    let precise_epochs = [
        epochs[0],
        0.25 * epochs[1] + 0.75 * epochs[2],
        epochs[1],
        boundary_epoch,
    ];
    let direct_epochs = observable_states_at_j2000_s(&sp3, &precise_epoch_sats, &precise_epochs)
        .expect("matching precise batch lengths");
    assert_batch_matches_scalar(&sp3, &precise_epoch_sats, &precise_epochs, &direct_epochs);

    let handle_epochs = handle
        .observable_states_at_j2000_s(&precise_epoch_sats, &precise_epochs)
        .expect("matching handle batch lengths");
    assert_batch_matches_scalar(
        &handle,
        &precise_epoch_sats,
        &precise_epochs,
        &handle_epochs,
    );
    assert_batch_bits_eq(&direct_epochs, &handle_epochs);

    let broadcast = load_broadcast_fixture("nav/ESBC00DNK_R_20201770000_01D_MN.rnx");
    let gps_record = broadcast
        .records()
        .iter()
        .find(|record| record.satellite_id.system == GnssSystem::Gps)
        .expect("GPS broadcast record");
    let broadcast_sat = gps_record.satellite_id;
    let broadcast_epoch = toe_j2000_s(gps_record);
    let missing_broadcast = sbas(20);
    assert!(
        broadcast
            .observable_state_at_j2000_s(missing_broadcast, broadcast_epoch)
            .is_err(),
        "fixture unexpectedly serves the missing broadcast satellite"
    );

    let broadcast_sats = [broadcast_sat, missing_broadcast, broadcast_sat];
    let broadcast_shared =
        observable_states_at_shared_j2000_s(&broadcast, &broadcast_sats, broadcast_epoch);
    let broadcast_shared_epochs = vec![broadcast_epoch; broadcast_sats.len()];
    assert_batch_matches_scalar(
        &broadcast,
        &broadcast_sats,
        &broadcast_shared_epochs,
        &broadcast_shared,
    );
    assert_eq!(
        broadcast_shared.element_status(1),
        Some(ObservableStateElementStatus::Gap)
    );

    let broadcast_epochs = [broadcast_epoch, broadcast_epoch, broadcast_epoch + 60.0];
    let broadcast_parallel =
        observable_states_at_j2000_s(&broadcast, &broadcast_sats, &broadcast_epochs)
            .expect("matching broadcast batch lengths");
    assert_batch_matches_scalar(
        &broadcast,
        &broadcast_sats,
        &broadcast_epochs,
        &broadcast_parallel,
    );
}

/// Predictions and states outside the records of a satellite are refused unless the
/// options or the source state the extrapolation. A signal that is received or left the
/// satellite within the records is served.
#[test]
fn predictions_outside_the_records_need_a_stated_extrapolation() {
    let sp3 = load_sp3_fixture("sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3");
    let stated = sp3
        .clone()
        .with_interpolation_options(sp3.interpolation_options().with_extrapolate(true));
    let sat = sp3.satellites()[0];
    let nodes = sp3.epochs_j2000_seconds();
    let (first, last) = (nodes[0], nodes[nodes.len() - 1]);
    let receiver = [3_512_900.0, 780_500.0, 5_248_700.0];
    let flight_s = 0.07;
    let refused = Err(ObservablesError::Ephemeris(Error::EpochOutOfRange));
    let identity = ScenarioExternalProduct {
        kind: ScenarioExternalProductKind::Sp3,
        product_id: "GRG0MGXFIN".into(),
        content_digest: "20201760000".into(),
    };
    let declared = DeclaredScenarioSource::new(&sp3, identity.clone());
    let declared_stated = DeclaredScenarioSource::new(&stated, identity);

    let default = PredictOptions::default();
    let extrapolate = default.with_extrapolate(true);
    for (t_rx, served) in [
        (first - 0.01, false),
        (first, true),
        (last, true),
        (last + 0.01, true),
        (last + 1.0, false),
        (last + 890.0, false),
    ] {
        let expected = predict(&sp3, sat, receiver, t_rx, extrapolate).expect("stated");
        assert_eq!(predict(&stated, sat, receiver, t_rx, default), Ok(expected));
        assert_eq!(
            predict(&declared_stated, sat, receiver, t_rx, default),
            Ok(expected)
        );
        assert_eq!(
            predict(&declared, sat, receiver, t_rx, default),
            predict(&sp3, sat, receiver, t_rx, default)
        );
        let geometry = |source| {
            pseudorange_transmit_geometry(source, sat, receiver, t_rx, t_rx - flight_s, true)
        };
        let velocity =
            |source| pseudorange_transmit_velocity_m_s(source, sat, t_rx, t_rx - flight_s);
        let state = |source| {
            pseudorange_transmit_satellite_state(source, sat, receiver, t_rx, t_rx - flight_s, true)
        };
        if served {
            assert_eq!(predict(&sp3, sat, receiver, t_rx, default), Ok(expected));
            assert_eq!(geometry(&sp3), geometry(&stated));
            assert_eq!(velocity(&sp3), velocity(&stated));
            assert_eq!(state(&sp3), state(&stated));
        } else {
            assert_eq!(
                predict(&sp3, sat, receiver, t_rx, default).map(|_| ()),
                refused
            );
            assert_eq!(geometry(&sp3).map(|_| ()), refused);
            assert_eq!(velocity(&sp3).map(|_| ()), refused);
            assert_eq!(state(&sp3).map(|_| ()), refused);
        }
        geometry(&stated).expect("stated");
        velocity(&stated).expect("stated");
        state(&stated).expect("stated");
    }

    let epochs = [first - 1.0, first, last, last + 1.0];
    let sats = [sat; 4];
    let batch = observable_states_at_j2000_s(&sp3, &sats, &epochs).unwrap();
    let all = observable_states_at_j2000_s(&stated, &sats, &epochs).unwrap();
    for (k, served) in [false, true, true, false].into_iter().enumerate() {
        assert!(all.element_results[k].is_ok());
        assert_eq!(batch.element_results[k].is_ok(), served);
        if served {
            assert_eq!(batch.positions_ecef_m[k], all.positions_ecef_m[k]);
        }
        let shared = observable_states_at_shared_j2000_s(&sp3, &[sat], epochs[k]);
        assert_eq!(shared.element_results[0], batch.element_results[k]);
    }
}

/// The velocity solve and the list for the PPP solves name the satellites whose signal
/// was received and left the satellite outside the records.
#[test]
fn velocity_and_ppp_name_the_extrapolated_satellites() {
    let sp3 = load_sp3_fixture("sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3");
    let sats: Vec<_> = sp3.satellites().iter().copied().take(8).collect();
    let last = *sp3.epochs_j2000_seconds().last().unwrap();
    let receiver = [3_512_900.0, 780_500.0, 5_248_700.0];
    let observations: Vec<_> = sats
        .iter()
        .map(|&satellite_id| VelocityObservation {
            satellite_id,
            value: 0.0,
            carrier_hz: 0.0,
            sat_clock_drift_s_s: 0.0,
        })
        .collect();
    for (t_rx, extrapolated) in [(last, false), (last + 0.03, false), (last + 600.0, true)] {
        let options = VelocitySolveOptions::default();
        let solved = velocity::solve(&sp3, &observations, receiver, t_rx, options).unwrap();
        assert_eq!(solved.used_sats, sats);
        let expected = if extrapolated { sats.clone() } else { vec![] };
        assert_eq!(solved.extrapolated_sats, expected);

        let epoch = FloatEpoch {
            epoch: CivilDateTime {
                year: 2020,
                month: 6,
                day: 24,
                hour: 23,
                minute: 45,
                second: 0.0,
            },
            jd_whole: 2_459_025.0,
            jd_fraction: 0.4,
            t_rx_j2000_s: t_rx,
            observations: sats
                .iter()
                .map(|&sat| FloatObservation {
                    sat,
                    satellite_id: sat.to_string(),
                    ambiguity_id: sat.to_string(),
                    code_m: 2.2e7,
                    phase_m: 2.2e7,
                    freq1_hz: 1_575.42e6,
                    freq2_hz: 1_227.6e6,
                    glonass_channel: None,
                    signals: None,
                })
                .collect(),
        };
        assert_eq!(extrapolated_sats(&sp3, &[epoch]), [expected]);
    }
}

/// A single-point solve names the satellites whose signal was received and left the
/// satellite after the last record. 0.03 s after it the signals left before.
#[test]
fn a_single_point_solve_names_the_extrapolated_satellites() {
    let sp3 = load_sp3_fixture("sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3");
    let last = *sp3.epochs_j2000_seconds().last().unwrap();
    let receiver = [3_512_900.0, 780_500.0, 5_248_700.0];
    let extrapolate = PredictOptions::default().with_extrapolate(true);
    for (after_s, extrapolated) in [(0.0, false), (0.03, false), (0.5, true)] {
        let t_rx = last + after_s;
        let observations: Vec<_> = sp3
            .satellites()
            .iter()
            .filter(|sat| sat.system == GnssSystem::Gps)
            .filter_map(|&satellite_id| {
                let seen = predict(&sp3, satellite_id, receiver, t_rx, extrapolate).ok()?;
                (seen.elevation_deg > 15.0).then_some(Observation {
                    satellite_id,
                    pseudorange_m: seen.geometric_range_m - C_M_S * seen.sat_clock_s?,
                })
            })
            .collect();
        let inputs = SolveInputs {
            observations,
            t_rx_j2000_s: t_rx,
            t_rx_second_of_day_s: 85_500.0 + after_s,
            day_of_year: 175.0,
            corrections: Corrections::NONE,
            ..SolveInputs::default()
        };
        let solved = solve(&sp3, &inputs, false).expect("a fix");
        assert!(solved.used_sats.len() >= 5);
        let expected = if extrapolated {
            solved.used_sats.clone()
        } else {
            vec![]
        };
        assert_eq!(solved.extrapolated_sats, expected, "{after_s} s");
    }
}
