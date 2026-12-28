#[path = "common/spp_broadcast_oracle.rs"]
mod spp_broadcast_oracle;

use spp_broadcast_oracle::{assert_solution_bits, broadcast_oracle};
use std::path::PathBuf;

use sidereon_core::ephemeris::{BroadcastEphemeris, PreciseEphemerisInterpolant, Sp3};
use sidereon_core::estimation::recipe::SolverRecipe;
use sidereon_core::positioning::{
    solve_spp_from_rinex_obs, solve_spp_from_rinex_obs_exact_with_policy, solve_with_policy,
    solve_with_solver, spp_inputs_from_rinex_obs, Corrections, Dop, ReceiverSolution,
    RinexSppOptions, RinexSppSource, SolvePolicy,
};
use sidereon_core::rinex::observations::{ObservationFile, SignalPolicy};
use sidereon_core::{GnssSatelliteId, GnssSystem};

const RTKLIB_USED_SATS: &[&str] = &[
    "G05", "G07", "G09", "G13", "G15", "G18", "G27", "G28", "G30", "R01", "R02", "R08", "R09",
    "R10", "R11", "R17", "R18",
];

fn fixture_path(parts: &[&str]) -> PathBuf {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    for part in parts {
        path.push(part);
    }
    path
}

fn load_text(parts: &[&str]) -> String {
    let path = fixture_path(parts);
    std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read fixture {path:?}: {err}"))
}

fn load_obs() -> ObservationFile {
    ObservationFile::parse(&load_text(&[
        "obs",
        "ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx",
    ]))
    .expect("parse ESBC observation fixture")
}

fn load_sp3() -> Sp3 {
    let bytes = std::fs::read(fixture_path(&[
        "sp3",
        "made_up_day_20201770000_01D_05M.sp3",
    ]))
    .expect("read the made-up SP3 day");
    Sp3::parse(&bytes).expect("parse the made-up SP3 day")
}

fn combined_broadcast_store() -> BroadcastEphemeris {
    let gps = load_text(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]);
    let glo = load_text(&["nav", "ESBC00DNK_R_20201770000_01D_RN.rnx"]);
    let glo_body = glo
        .split_once("END OF HEADER")
        .map(|(_, body)| body.trim_start_matches(['\r', '\n']))
        .expect("GLONASS nav END OF HEADER");
    BroadcastEphemeris::from_nav(&format!("{gps}{glo_body}"))
        .expect("parse combined GPS and GLONASS NAV")
}

fn satellite_id(token: &str) -> GnssSatelliteId {
    let mut chars = token.chars();
    let system = GnssSystem::from_letter(chars.next().expect("system char"))
        .expect("known GNSS system code");
    let prn = chars.as_str().parse::<u8>().expect("PRN integer");
    GnssSatelliteId::new(system, prn).expect("valid satellite id")
}

#[allow(clippy::disallowed_methods)] // literal exponents
fn distance_m(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn assert_f64_bits_eq(left: f64, right: f64) {
    assert_eq!(left.to_bits(), right.to_bits());
}

fn assert_f64_vec_bits_eq(left: &[f64], right: &[f64]) {
    assert_eq!(
        left.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
        right
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    );
}

fn assert_matrix3_bits_eq(left: &[[f64; 3]; 3], right: &[[f64; 3]; 3]) {
    assert_eq!(
        left.iter()
            .flatten()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        right
            .iter()
            .flatten()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    );
}

fn assert_geodetic_bits_eq(
    left: Option<sidereon_core::Wgs84Geodetic>,
    right: Option<sidereon_core::Wgs84Geodetic>,
) {
    match (left, right) {
        (Some(left), Some(right)) => {
            assert_f64_bits_eq(left.lat_rad, right.lat_rad);
            assert_f64_bits_eq(left.lon_rad, right.lon_rad);
            assert_f64_bits_eq(left.height_m, right.height_m);
        }
        (None, None) => {}
        _ => panic!("geodetic presence mismatch"),
    }
}

fn assert_dop_bits_eq(left: &Option<Dop>, right: &Option<Dop>) {
    match (left, right) {
        (Some(left), Some(right)) => {
            assert_f64_bits_eq(left.gdop, right.gdop);
            assert_f64_bits_eq(left.pdop, right.pdop);
            assert_f64_bits_eq(left.hdop, right.hdop);
            assert_f64_bits_eq(left.vdop, right.vdop);
            assert_f64_bits_eq(left.tdop, right.tdop);
            assert_eq!(left.system_tdops.len(), right.system_tdops.len());
            for ((left_system, left_tdop), (right_system, right_tdop)) in
                left.system_tdops.iter().zip(right.system_tdops.iter())
            {
                assert_eq!(left_system, right_system);
                assert_f64_bits_eq(*left_tdop, *right_tdop);
            }
        }
        (None, None) => {}
        _ => panic!("DOP presence mismatch"),
    }
}

fn assert_receiver_solution_bits_eq(left: &ReceiverSolution, right: &ReceiverSolution) {
    assert_f64_bits_eq(left.position.x_m, right.position.x_m);
    assert_f64_bits_eq(left.position.y_m, right.position.y_m);
    assert_f64_bits_eq(left.position.z_m, right.position.z_m);
    assert_geodetic_bits_eq(left.geodetic, right.geodetic);
    assert_f64_bits_eq(left.rx_clock_s, right.rx_clock_s);
    assert_eq!(left.rx_clock_drift_s_s, right.rx_clock_drift_s_s);
    assert_eq!(left.system_clocks_s.len(), right.system_clocks_s.len());
    for ((left_system, left_clock), (right_system, right_clock)) in left
        .system_clocks_s
        .iter()
        .zip(right.system_clocks_s.iter())
    {
        assert_eq!(left_system, right_system);
        assert_f64_bits_eq(*left_clock, *right_clock);
    }
    assert_dop_bits_eq(&left.dop, &right.dop);
    assert_eq!(left.system_tdops.len(), right.system_tdops.len());
    for ((left_system, left_tdop), (right_system, right_tdop)) in
        left.system_tdops.iter().zip(right.system_tdops.iter())
    {
        assert_eq!(left_system, right_system);
        assert_f64_bits_eq(*left_tdop, *right_tdop);
    }
    assert_matrix3_bits_eq(
        &left.position_covariance.ecef_m2,
        &right.position_covariance.ecef_m2,
    );
    assert_matrix3_bits_eq(
        &left.position_covariance.enu_m2,
        &right.position_covariance.enu_m2,
    );
    assert_f64_vec_bits_eq(&left.residuals_m, &right.residuals_m);
    assert_eq!(left.used_sats, right.used_sats);
    assert_eq!(left.rejected_sats, right.rejected_sats);
    assert_eq!(left.geometry_quality.tier, right.geometry_quality.tier);
    assert_eq!(
        left.geometry_quality.redundancy,
        right.geometry_quality.redundancy
    );
    assert_eq!(left.geometry_quality.rank, right.geometry_quality.rank);
    assert_f64_bits_eq(
        left.geometry_quality.condition_number,
        right.geometry_quality.condition_number,
    );
    assert_f64_bits_eq(left.geometry_quality.gdop, right.geometry_quality.gdop);
    assert_eq!(
        left.geometry_quality.raim_checkable,
        right.geometry_quality.raim_checkable
    );
    assert_eq!(
        left.geometry_quality.covariance_validated,
        right.geometry_quality.covariance_validated
    );
    assert_eq!(left.metadata, right.metadata);
}

#[test]
fn spp_inputs_from_rinex_obs_assembles_esbc_first_epoch() {
    let obs = load_obs();
    let sp3 = load_sp3();
    let options = RinexSppOptions::new(SignalPolicy {
        codes: [(GnssSystem::Gps, vec!["C1C".to_string()])].into(),
    })
    .with_corrections(Corrections {
        ionosphere: false,
        troposphere: true,
    });

    let epochs = spp_inputs_from_rinex_obs(&obs, &sp3, &options).expect("assemble SPP inputs");
    assert_eq!(epochs.len(), 2);

    let first = &epochs[0];
    assert_eq!(first.epoch_index, 0);
    assert_eq!(
        (first.epoch.year, first.epoch.month, first.epoch.day),
        (2020, 6, 25)
    );
    assert_eq!((first.epoch.hour, first.epoch.minute), (0, 0));
    assert_eq!(first.inputs.observations.len(), 12);
    assert!(first
        .inputs
        .observations
        .iter()
        .all(|obs| obs.satellite_id.system == GnssSystem::Gps));
    assert_eq!(
        first.inputs.initial_guess,
        [3582105.2910, 532589.7313, 5232754.8054, 0.0]
    );
    assert!(first.inputs.corrections.troposphere);
    assert!(!first.inputs.corrections.ionosphere);
    assert_eq!(first.inputs.glonass_channels.len(), 23);
    assert_eq!(first.inputs.glonass_channels.get(&1), Some(&1));
    assert_eq!(first.inputs.glonass_channels.get(&10), Some(&-7));
    assert_eq!(first.inputs.t_rx_j2000_s, 646315200.0);
    assert_eq!(first.inputs.t_rx_second_of_day_s, 0.0);
    assert_eq!(first.inputs.day_of_year, 177.0);
}

#[test]
fn default_broadcast_rinex_spp_preserves_fractional_receive_time() {
    let text = load_text(&["obs", "ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx"]);
    let obs = ObservationFile::parse(&text.replacen(
        "> 2020 06 25 00 00 30.0000000",
        "> 2020 06 25 00 00 30.1000000",
        1,
    ))
    .unwrap();
    let store = combined_broadcast_store();
    let options = RinexSppOptions::new(SignalPolicy {
        codes: [(GnssSystem::Gps, vec!["C1C".to_owned()])].into(),
    });
    let policy = SolvePolicy::default();
    let actual = solve_spp_from_rinex_obs(&store, &obs, &options, false, policy).unwrap();
    let expected =
        solve_spp_from_rinex_obs_exact_with_policy(&store, &obs, &options, false, policy).unwrap();

    assert_eq!(actual[1].epoch.second, 30.1);
    let actual = actual[1].solution.as_ref().unwrap();
    let expected = expected[1].solution.as_ref().unwrap();
    assert_eq!(
        actual.position.as_array().map(f64::to_bits),
        expected.position.as_array().map(f64::to_bits)
    );
    assert_f64_bits_eq(actual.rx_clock_s, expected.rx_clock_s);
}

#[test]
fn default_precise_rinex_spp_preserves_fractional_receive_time() {
    let text = load_text(&["obs", "ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx"]);
    let obs = ObservationFile::parse(&text.replacen(
        "> 2020 06 25 00 00 30.0000000",
        "> 2020 06 25 00 00 30.1000000",
        1,
    ))
    .unwrap();
    let product = load_sp3();
    let broadcast = combined_broadcast_store();
    let source = RinexSppSource::with_broadcast_context(&product, &broadcast);
    let options = RinexSppOptions::new(SignalPolicy {
        codes: [(GnssSystem::Gps, vec!["C1C".to_owned()])].into(),
    });
    let policy = SolvePolicy::default();
    let actual = solve_spp_from_rinex_obs(&source, &obs, &options, false, policy).unwrap();
    let expected =
        solve_spp_from_rinex_obs_exact_with_policy(&source, &obs, &options, false, policy).unwrap();

    assert_f64_bits_eq(actual[1].epoch.second, 30.1);
    assert_receiver_solution_bits_eq(
        actual[1].solution.as_ref().unwrap(),
        expected[1].solution.as_ref().unwrap(),
    );
}

#[test]
fn staged_precise_interpolant_spp_is_bit_identical_to_sp3() {
    let obs = load_obs();
    let sp3 = load_sp3();
    let precise = PreciseEphemerisInterpolant::from_sp3(&sp3);
    let source = RinexSppSource::new(&precise);
    let options = RinexSppOptions::new(SignalPolicy {
        codes: [(GnssSystem::Gps, vec!["C1C".to_string()])].into(),
    })
    .with_corrections(Corrections {
        ionosphere: false,
        troposphere: true,
    });

    let epochs = spp_inputs_from_rinex_obs(&obs, &source, &options).expect("assemble SPP inputs");
    assert!(!epochs.is_empty());
    let batch = solve_spp_from_rinex_obs(&source, &obs, &options, true, SolvePolicy::default())
        .expect("assemble and solve RINEX SPP");
    assert_eq!(batch.len(), epochs.len());
    for (epoch, result) in epochs.iter().zip(batch) {
        assert_eq!(result.epoch_index, epoch.epoch_index);
        let direct = solve_with_policy(&sp3, &epoch.inputs, true, SolvePolicy::default())
            .expect("direct SP3 solve");
        let individual = solve_with_policy(&precise, &epoch.inputs, true, SolvePolicy::default())
            .expect("individual precise solve");
        let staged = result.solution.expect("staged precise solve");
        assert_receiver_solution_bits_eq(&direct, &individual);
        assert_receiver_solution_bits_eq(&direct, &staged);
    }
}

#[test]
fn broadcast_rinex_spp_matches_scipy_trf() {
    let obs = load_obs();
    let mut store = combined_broadcast_store();
    // The reference takes the records RTKLIB selects.
    store.set_selection_policy(
        sidereon_core::ephemeris::BroadcastSelectionPolicy::RtklibNearestReference,
    );
    let options = RinexSppOptions::default_for(&obs)
        .expect("default signal policy")
        .with_corrections(Corrections::IONO)
        .with_satellites(RTKLIB_USED_SATS.iter().map(|sat| satellite_id(sat)));

    let inputs = spp_inputs_from_rinex_obs(&obs, &store, &options).unwrap();
    let solutions: Vec<_> = inputs
        .iter()
        .map(|epoch| {
            solve_with_solver(
                &store,
                &epoch.inputs,
                true,
                SolverRecipe::ScipyHostLapackReference,
            )
            .unwrap()
        })
        .collect();
    assert_eq!(solutions.len(), 2);

    let first = &solutions[0];
    assert_eq!(first.used_sats.len(), RTKLIB_USED_SATS.len());
    assert!(first
        .used_sats
        .iter()
        .any(|sat| sat.system == GnssSystem::Glonass));
    assert_eq!(first.system_clocks_s.len(), 2);

    let oracle = broadcast_oracle();
    let expected = oracle["gps_glonass"].as_array().unwrap();
    assert_eq!(solutions.len(), expected.len());
    for (solution, reference) in solutions.iter().zip(expected) {
        assert_solution_bits(solution, reference);
    }
    let pos = include_str!("fixtures/rtk/esbc_gps_glonass_spp_l1_demo5.pos");
    assert!(pos
        .lines()
        .any(|line| line == "% RTKLIB revision: 968da9a5791bed08767758409664a317cd90a302"));
    assert!(
        pos.lines()
            .any(|line| line
                == "% arithmetic: -ffp-contract=off -fno-fast-math; portable libm 0.2.16")
    );
    let mut record = pos
        .lines()
        .find(|line| line.starts_with("2111 345600.000"))
        .unwrap()
        .split_whitespace()
        .skip(2);
    let reference = std::array::from_fn(|_| record.next().unwrap().parse().unwrap());
    let delta = distance_m(first.position.as_array(), reference);
    assert!(
        delta < 2.0,
        "GLONASS SPP position delta to RTKLIB-demo5 is {delta:.4} m"
    );
}
