//! Single-frequency GPS and GLONASS broadcast positioning with RTKLIB EX 2.5.1.
#![cfg(sidereon_repo_tests)]

#[path = "common/rtklib_provenance.rs"]
mod rtklib_provenance;

use sidereon_core::astro::time::model::JulianDateSplit;
use sidereon_core::astro::time::{split_julian_date, RtklibEpoch};
use sidereon_core::constants::{SECONDS_PER_DAY, SECONDS_PER_HOUR, SECONDS_PER_MINUTE};
use sidereon_core::ephemeris::BroadcastEphemeris;
use sidereon_core::observables::j2000_seconds_from_split;
use sidereon_core::positioning::{
    solve_rtklib, Corrections, KlobucharCoeffs, Observation, RtklibSppError, RtklibSppOptions,
    SolveInputs, SurfaceMet,
};
use sidereon_core::rinex::observations::{
    observation_values, ObsEpochTime, ObservationFilter, RinexObs,
};
use sidereon_core::GnssSystem;
#[path = "common/spp_broadcast_oracle.rs"]
mod spp_broadcast_oracle;

use spp_broadcast_oracle::{assert_solution_bits, broadcast_oracle};
use std::path::PathBuf;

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

fn civil_to_julian_split(epoch: ObsEpochTime) -> JulianDateSplit {
    let (jd_whole, fraction) = split_julian_date(
        epoch.year,
        i32::from(epoch.month),
        i32::from(epoch.day),
        i32::from(epoch.hour),
        i32::from(epoch.minute),
        epoch.second,
    );
    JulianDateSplit::new(jd_whole, fraction).expect("valid split Julian date")
}

fn j2000_seconds(epoch: ObsEpochTime) -> f64 {
    let split = civil_to_julian_split(epoch);
    j2000_seconds_from_split(split.jd_whole, split.fraction).expect("valid split Julian date")
}

/// Build a single broadcast ephemeris source carrying both the GPS Keplerian
/// records (multi-GNSS `MN` nav) and the GLONASS state vectors (`RN` nav) by
/// concatenating the GLONASS record body onto the GPS file.
fn combined_broadcast_store(case: &str) -> BroadcastEphemeris {
    let gps = load_text(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]);
    // The reference uses the RINEX 3.04 zero delay. The extended fourth line
    // still carries the status and health fields for the health cases.
    let glo = load_text(&["nav", "ESBC00DNK_R_20201770000_01D_RN.rnx"])
        .replace(".999999999999e+09", ".000000000000e+00");
    let glo_body = glo
        .split_once("END OF HEADER")
        .map(|(_, body)| body.trim_start_matches(['\r', '\n']))
        .expect("GLONASS nav END OF HEADER");
    let mut combined = gps;
    let mut r02 = false;
    let mut line_in_record = 0;
    for line in glo_body.lines() {
        if line.starts_with('R') {
            r02 = line.starts_with("R02 ");
            line_in_record = 0;
        }
        const ZERO: &str = " 0.000000000000e+00";
        match (r02, line_in_record, case) {
            (true, 0, "zero_clock" | "unhealthy_zero_clock") => {
                combined.push_str(&line[..23]);
                combined.push_str(ZERO);
                combined.push_str(ZERO);
                combined.push_str(&line[61..]);
            }
            (true, 2, "channel_plus_seven") => {
                combined.push_str(&line[..61]);
                combined.push_str(" 7.000000000000e+00");
            }
            (true, 4, "string3_health" | "unhealthy_zero_clock") => {
                combined.push_str(&line[..4]);
                combined.push_str(ZERO);
                combined.push_str(&line[23..61]);
                combined.push_str(" 4.000000000000e+00");
            }
            _ => combined.push_str(line),
        }
        combined.push('\n');
        line_in_record += 1;
    }
    BroadcastEphemeris::from_nav(&combined).expect("parse combined GPS+GLONASS nav")
}

/// GPS and GLONASS observations and broadcast data for the first ESBC epoch.
fn broadcast_inputs() -> (BroadcastEphemeris, SolveInputs, RtklibEpoch) {
    let obs_text = load_text(&["obs", "ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx"]);
    let obs = RinexObs::parse(&obs_text).expect("parse ESBC observation file");
    let store = combined_broadcast_store("nominal");

    let epoch = obs.epochs().first().expect("at least one obs epoch");
    let time = epoch.epoch.expect("the first epoch carries a time");
    let t_rx_j2000_s = j2000_seconds(time);
    let sod = f64::from(time.hour) * SECONDS_PER_HOUR
        + f64::from(time.minute) * SECONDS_PER_MINUTE
        + time.second;
    let day_of_year = 177.0 + sod / SECONDS_PER_DAY;

    // Broadcast Klobuchar coefficients (GPSA/GPSB) from the nav header; the same
    // L1 set RTKLIB scales per carrier, GLONASS G1 included.
    let gps_klob = store
        .iono_corrections()
        .gps
        .expect("GPS Klobuchar coefficients in nav header");
    let klobuchar = KlobucharCoeffs {
        alpha: gps_klob.alpha,
        beta: gps_klob.beta,
    };

    // GLONASS FDMA channel numbers from the observation header.
    let glonass_channels = obs.header().glonass_slots.clone();

    let filter = ObservationFilter::from_entries([
        (GnssSystem::Gps, vec!["C1C".to_string()]),
        (GnssSystem::Glonass, vec!["C1C".to_string()]),
    ]);
    let values = observation_values(&obs, epoch, &filter).expect("observation values");
    let observations = values
        .into_iter()
        .filter_map(|(satellite_id, rows)| {
            let pseudorange_m = rows.iter().find(|r| r.code == "C1C")?.value?;
            Some(Observation {
                satellite_id,
                pseudorange_m,
            })
        })
        .collect();

    let inputs = SolveInputs {
        observations,
        t_rx_j2000_s,
        t_rx_second_of_day_s: sod,
        day_of_year,
        initial_guess: [0.0; 4],
        corrections: Corrections::IONO,
        klobuchar,
        beidou_klobuchar: None,
        galileo_nequick: None,
        sbas_iono: None,
        glonass_channels,
        met: SurfaceMet::UNSTATED,
        robust: None,
        pseudorange_code: sidereon_core::positioning::PseudorangeCode::SingleFrequency,
        qzss_clock: sidereon_core::positioning::QzssClock::Gps,
        troposphere_model: sidereon_core::positioning::TroposphereModel::Rtklib,
    };

    let epoch = RtklibEpoch::from_civil(
        time.year,
        time.month.into(),
        time.day.into(),
        time.hour.into(),
        time.minute.into(),
        time.second,
    )
    .unwrap();
    (store, inputs, epoch)
}

#[test]
fn solve_rtklib_validates_only_active_klobuchar_coefficients() {
    let (store, mut inputs, epoch) = broadcast_inputs();
    let solve =
        |inputs: &SolveInputs| solve_rtklib(&store, inputs, epoch, RtklibSppOptions::default());
    inputs.klobuchar.beta[0] = f64::NAN;
    assert_eq!(solve(&inputs).unwrap_err(), RtklibSppError::InvalidInput);
    inputs.klobuchar.beta[0] = 0.0;
    inputs.klobuchar.alpha[3] = f64::INFINITY;
    assert_eq!(solve(&inputs).unwrap_err(), RtklibSppError::InvalidInput);

    inputs.corrections = Corrections::NONE;
    solve(&inputs).expect("inactive broadcast coefficients are ignored");
}

/// The solve takes the channels of the broadcast records. A channel stated for a slot has
/// to be that of its record.
#[test]
fn solve_rtklib_refuses_a_channel_that_contradicts_the_record() {
    let (store, mut inputs, epoch) = broadcast_inputs();
    let solve = |inputs: &SolveInputs| {
        solve_rtklib(&store, inputs, epoch, RtklibSppOptions::default())
            .map(|solution| solution.position_m)
    };
    let expected = solve(&inputs).unwrap();
    inputs.glonass_channels.clear();
    assert_eq!(solve(&inputs), Ok(expected));
    let of_record = store.glonass_frequency_channels()[&2];
    inputs.glonass_channels.insert(2, of_record);
    assert_eq!(solve(&inputs), Ok(expected));
    inputs.glonass_channels.insert(2, of_record + 1);
    assert_eq!(solve(&inputs), Err(RtklibSppError::InvalidInput));
}

#[test]
fn glonass_spp_matches_rtklib_ex_251() {
    let (store, mut inputs, receive_epoch) = broadcast_inputs();
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/rtklib_ex_251_spp.json")).unwrap();
    let bits =
        |field: &serde_json::Value| u64::from_str_radix(field.as_str().unwrap(), 16).unwrap();
    rtklib_provenance::assert_provenance(
        &reference,
        "968da9a5791bed08767758409664a317cd90a302",
        "fixtures-generators/rtklib_spp_oracle/generate_broadcast.sh",
        false,
    );
    let (whole, fraction) = receive_epoch.parts();
    assert_eq!(
        whole,
        reference["receive_epoch_whole_j2000_s"].as_i64().unwrap()
    );
    assert_eq!(
        fraction.to_bits(),
        bits(&reference["receive_epoch_fraction_s_bits"])
    );
    for case in reference["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let case_store;
        let source = if name == "nominal" {
            &store
        } else {
            case_store = combined_broadcast_store(name);
            inputs.glonass_channels = case_store.glonass_frequency_channels();
            inputs.observations = case["observations"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| Observation {
                    satellite_id: row["id"].as_str().unwrap().parse().unwrap(),
                    pseudorange_m: f64::from_bits(bits(&row["pseudorange_m_bits"])),
                })
                .collect();
            &case_store
        };
        let solution =
            solve_rtklib(source, &inputs, receive_epoch, RtklibSppOptions::default()).unwrap();
        let expected = core::array::from_fn(|i| bits(&case["position_m_bits"][i]));
        assert_eq!(solution.position_m.map(f64::to_bits), expected, "{name}");
        assert_eq!(
            solution.gps_clock_s.to_bits(),
            bits(&case["clock_s_bits"][0]),
            "{name}"
        );
        assert_eq!(
            solution.inter_system_clock_s.map(f64::to_bits),
            core::array::from_fn(|i| bits(&case["clock_s_bits"][i + 1])),
            "{name}"
        );
        assert_eq!(
            solution.iterations as u64,
            case["iterations"].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(
            solution.chi_square.to_bits(),
            bits(&case["chi_square_bits"]),
            "{name}"
        );
        let satellites = case["satellites"].as_array().unwrap();
        assert_eq!(solution.used_satellites.len(), satellites.len(), "{name}");
        for (i, satellite) in satellites.iter().enumerate() {
            let id = satellite["id"].as_str().unwrap();
            assert_eq!(solution.used_satellites[i].to_string(), id, "{name}");
            let input = inputs
                .observations
                .iter()
                .find(|observation| observation.satellite_id == solution.used_satellites[i])
                .unwrap();
            assert_eq!(
                input.pseudorange_m.to_bits(),
                bits(&satellite["pseudorange_m_bits"]),
                "{name} {id}"
            );
            assert_eq!(
                solution.residuals_m[i].to_bits(),
                bits(&satellite["residual_m_bits"]),
                "{name} {id}"
            );
            assert_eq!(
                solution.variances_m2[i].to_bits(),
                bits(&satellite["variance_m2_bits"]),
                "{name} {id}"
            );
        }
        assert!(solution
            .used_satellites
            .iter()
            .any(|id| id.system == GnssSystem::Glonass));
    }
}

#[test]
fn default_glonass_spp_uses_the_observation_channels() {
    use sidereon_core::positioning::{solve, RejectionReason};
    let (store, mut inputs, _) = broadcast_inputs();
    let r02 = "R02".parse().unwrap();
    inputs.glonass_channels.insert(2, 7);
    let invalid = solve(&store, &inputs, false).unwrap();
    assert!(invalid
        .rejected_sats
        .iter()
        .any(|row| row.satellite_id == r02
            && row.reason == RejectionReason::IonosphereCarrierUnresolved));
    inputs.glonass_channels.clear();
    let missing = solve(&store, &inputs, false).unwrap();
    assert!(missing
        .used_sats
        .iter()
        .all(|sat| sat.system == GnssSystem::Gps));
    // The nominal observation channels restore RTKLIB's GPS and GLONASS solution
    // even where the navigation file gives R02 an invalid channel.
    let (_, nominal, _) = broadcast_inputs();
    let restored = solve(
        &combined_broadcast_store("channel_plus_seven"),
        &nominal,
        false,
    )
    .unwrap();
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/rtk/rtklib_spp_glonass_bits.json")).unwrap();
    assert_eq!(
        restored.position.as_array().map(f64::to_bits),
        core::array::from_fn(|i| u64::from_str_radix(
            reference["position_m_bits"][i].as_str().unwrap(),
            16
        )
        .unwrap())
    );
}

#[test]
fn uncorrected_glonass_spp_keeps_satellites_with_unresolved_carriers() {
    let (nominal, mut inputs, _) = broadcast_inputs();
    inputs.corrections = Corrections::NONE;

    let store = combined_broadcast_store("channel_plus_seven");
    let expected = sidereon_core::positioning::solve(&nominal, &inputs, false).unwrap();
    let recovered = sidereon_core::positioning::solve(&store, &inputs, false).unwrap();
    assert_eq!(recovered.used_sats, expected.used_sats);
    assert_eq!(
        recovered.position.as_array().map(f64::to_bits),
        expected.position.as_array().map(f64::to_bits)
    );

    inputs.glonass_channels.clear();
    let solution = sidereon_core::positioning::solve(&store, &inputs, false).unwrap();
    assert!(solution.used_sats.contains(&"R02".parse().unwrap()));
}

/// The GPS and GLONASS navigation as published: every GLONASS record states `ΔτN` as
/// not known (`.999999999999E+09`).
fn published_broadcast_store() -> BroadcastEphemeris {
    let mut combined = load_text(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]);
    let glo = load_text(&["nav", "ESBC00DNK_R_20201770000_01D_RN.rnx"]);
    let glo_body = glo
        .split_once("END OF HEADER")
        .map(|(_, body)| body.trim_start_matches(['\r', '\n']))
        .expect("GLONASS nav END OF HEADER");
    assert_eq!(glo_body.matches(".999999999999e+09").count(), 510);
    combined.push_str(glo_body);
    BroadcastEphemeris::from_nav(&combined).expect("parse combined GPS+GLONASS nav")
}

/// The default solve reads a GLONASS `ΔτN` stated as not known as absent, the value
/// RTKLIB gives a record without the field. The reference is RTKLIB demo5 `pntpos` on
/// the same epoch and navigation, with each such record's `dtaun` set to zero after
/// reading; read as stated, RTKLIB subtracts 1e9 s of group delay.
#[test]
fn default_glonass_spp_matches_rtklib_pntpos() {
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/rtk/rtklib_spp_glonass_bits.json")).unwrap();
    let provenance = &reference["provenance"];
    assert_eq!(
        provenance["rtklib"],
        "75a2e56275485b21a67bd35bc94bbeb8936e1a74"
    );
    assert_eq!(provenance["portable_libm_version"], "0.2.16");
    let flags = provenance["compiler_flags"].as_str().unwrap();
    assert!(flags.contains("-ffp-contract=off"));
    assert!(flags.contains("-fno-fast-math"));
    assert!(flags.contains("-include portable-math/math.h"));
    assert_eq!(reference["cleared_dtaun_records"], 510);
    let bits =
        |field: &serde_json::Value| u64::from_str_radix(field.as_str().unwrap(), 16).unwrap();
    let (_, inputs, _) = broadcast_inputs();
    let mut assembled: Vec<_> = inputs
        .observations
        .iter()
        .map(|observation| {
            (
                observation.satellite_id.to_string(),
                observation.pseudorange_m.to_bits(),
            )
        })
        .collect();
    assembled.sort();
    // RTKLIB also reads R19, the last row, with no C1C code; `rescode` drops it, and the
    // assembly leaves it out.
    let mut rows: Vec<_> = reference["observations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            (
                row["id"].as_str().unwrap().to_owned(),
                bits(&row["pseudorange_m_bits"]),
            )
        })
        .filter(|&(_, pseudorange_bits)| pseudorange_bits != 0)
        .collect();
    rows.sort();
    assert_eq!(assembled, rows);

    let store = published_broadcast_store();
    let solution = sidereon_core::positioning::solve(&store, &inputs, false).unwrap();
    assert_eq!(
        solution.position.as_array().map(f64::to_bits),
        core::array::from_fn(|i| bits(&reference["position_m_bits"][i]))
    );
    assert_eq!(
        solution.rx_clock_s.to_bits(),
        bits(&reference["clock_s_bits"])
    );
    // The GLONASS clock is the receiver clock plus RTKLIB's GLONASS offset, x[3] + x[4].
    let state = |i: usize| f64::from_bits(bits(&reference["state_bits"][i]));
    let glonass_clock_s = solution
        .system_clocks_s
        .iter()
        .find(|(system, _)| *system == GnssSystem::Glonass)
        .map(|&(_, clock_s)| clock_s)
        .unwrap();
    assert_eq!(
        glonass_clock_s.to_bits(),
        ((state(3) + state(4)) / sidereon_core::constants::C_M_S).to_bits()
    );
    assert_eq!(
        serde_json::json!(solution
            .used_sats
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()),
        reference["used"]
    );
}

#[test]
fn explicit_glonass_spp_matches_scipy_trf() {
    let (store, mut inputs, _) = broadcast_inputs();
    // GPS and GLONASS observations used in the position record.
    let used = [
        "G05", "G07", "G09", "G13", "G15", "G18", "G27", "G28", "G30", "R01", "R02", "R08", "R09",
        "R10", "R11", "R17", "R18",
    ];
    inputs
        .observations
        .retain(|observation| used.contains(&observation.satellite_id.to_string().as_str()));
    assert_eq!(inputs.observations.len(), used.len());
    let obs = RinexObs::parse(&load_text(&[
        "obs",
        "ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx",
    ]))
    .unwrap();
    inputs.initial_guess[..3].copy_from_slice(&obs.header().approx_position_m.unwrap());
    let solution = sidereon_core::positioning::solve_with_solver(
        &store,
        &inputs,
        true,
        sidereon_core::estimation::recipe::SolverRecipe::ScipyHostLapackReference,
    )
    .unwrap();
    assert!(solution
        .used_sats
        .iter()
        .any(|satellite| satellite.system == GnssSystem::Glonass));
    assert_eq!(solution.system_clocks_s.len(), 2);
    let oracle = broadcast_oracle();
    assert_solution_bits(&solution, &oracle["gps_glonass"][0]);
    let pos = load_text(&["rtk", "esbc_gps_glonass_spp_l1_demo5.pos"]);
    assert!(pos
        .lines()
        .any(|line| line == "% RTKLIB revision: 968da9a5791bed08767758409664a317cd90a302"));
    assert!(
        pos.lines()
            .any(|line| line
                == "% arithmetic: -ffp-contract=off -fno-fast-math; portable libm 0.2.16")
    );
    let line = pos
        .lines()
        .find(|line| line.starts_with("2111 345600.000"))
        .unwrap();
    let reference: Vec<f64> = line
        .split_whitespace()
        .skip(2)
        .take(3)
        .map(|value| value.parse().unwrap())
        .collect();
    #[allow(clippy::disallowed_methods)] // literal exponent
    let error = solution
        .position
        .as_array()
        .into_iter()
        .zip(reference)
        .map(|(actual, expected)| (actual - expected).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!(error < 2.0, "{error:.4} m");
}
