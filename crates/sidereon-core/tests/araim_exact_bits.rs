//! Every ARAIM output against the correctly rounded value.
//!
//! `fixtures/araim_exact_bits.json` holds the published examples, the other
//! cases of `araim_add_matrix.json` and generated geometries with one to four
//! constellations, uneven sigmas and priors, small and nearly used-up budgets,
//! nearly and exactly singular subsets, levels at a jump of the modified tail,
//! constellations with one to three satellites, satellites with a very large
//! integrity sigma, priors that take a target up to `1e-9` to `1e-16` of it or
//! exactly, a mode whose tails are 1/2 on two axes and tiny on the third, jumps
//! that differ by about `1e-200` of their value, mirrored satellites with
//! very uneven sigmas, and sigmas at the ends of their accepted ranges.
//! `fixtures-generators/generate_araim_exact_bits.py` evaluates the
//! published equations for the inputs in the fixture with 80 and again with 120
//! digits, and with 640 or more where a decision asks for them.

#![cfg(sidereon_repo_tests)]

use serde_json::Value;
use sha2::{Digest, Sha256};
use sidereon_core::araim::ism::{ConstellationIsm, Ism, SatelliteIsm, SatelliteIsmModel};
use sidereon_core::araim::{
    araim_detailed, enumerate_fault_modes, AraimAlgorithm, AraimDetailedResult, AraimError,
    AraimGeometry, AraimRow, FaultModeStatus, IntegrityAllocation,
};
use sidereon_core::dop::LineOfSight;
use sidereon_core::frame::Wgs84Geodetic;
use sidereon_core::{GnssSatelliteId, GnssSystem};

const FIXTURE: &str = include_str!("fixtures/araim_exact_bits.json");

struct Case {
    name: String,
    geometry: AraimGeometry,
    ism: Ism,
    allocation: IntegrityAllocation,
}

fn double(text: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(text, 16).expect("sixteen hexadecimal digits"))
}

fn doubles(text: &str) -> Vec<f64> {
    text.split_whitespace().map(double).collect()
}

fn system(letter: char) -> GnssSystem {
    match letter {
        'G' => GnssSystem::Gps,
        'E' => GnssSystem::Galileo,
        'R' => GnssSystem::Glonass,
        'C' => GnssSystem::BeiDou,
        other => panic!("unexpected constellation {other}"),
    }
}

fn satellite(name: &str) -> GnssSatelliteId {
    let letter = name.chars().next().expect("a satellite name");
    GnssSatelliteId::new(system(letter), name[1..].parse().unwrap()).unwrap()
}

fn read_case(case: &Value) -> Case {
    let text = |key: &str| case[key].as_str().expect(key);
    let receiver = doubles(text("receiver"));
    let budgets = doubles(text("allocation"));
    let mut rows = Vec::new();
    let mut satellites = Vec::new();
    for line in case["satellites"].as_array().unwrap() {
        let fields: Vec<&str> = line.as_str().unwrap().split_whitespace().collect();
        let id = satellite(fields[0]);
        let value = |index: usize| double(fields[index]);
        rows.push(AraimRow {
            id,
            line_of_sight: LineOfSight::new(value(1), value(2), value(3)),
            system: id.system,
            elevation_rad: value(4),
        });
        let optional = |index: usize| (fields[index] != "-").then(|| value(index));
        let mut model = SatelliteIsm::new(id, value(7), value(8), value(9), value(10));
        model.effective_sigma_int_m = optional(5);
        model.effective_sigma_acc_m = optional(6);
        satellites.push(model);
    }
    let constellations = text("p_const")
        .split_whitespace()
        .map(|entry| {
            let (letter, prior) = entry.split_once(':').unwrap();
            ConstellationIsm::new(
                system(letter.chars().next().unwrap()),
                double(prior),
                SatelliteIsmModel::new(1.0, 0.5, 0.0, 0.0),
            )
        })
        .collect();
    Case {
        name: text("name").to_owned(),
        geometry: AraimGeometry {
            rows,
            receiver: Wgs84Geodetic::new(receiver[0], receiver[1], 0.0).unwrap(),
            clock_systems: text("clocks").chars().map(system).collect(),
            ut1_degraded: None,
        },
        ism: Ism::new(constellations, satellites),
        allocation: IntegrityAllocation {
            phmi_total: budgets[0],
            phmi_vert: budgets[1],
            phmi_hor: budgets[2],
            pfa_vert: budgets[3],
            pfa_hor: budgets[4],
            p_threshold_unmonitored: budgets[5],
            p_emt: budgets[6],
            max_fault_order: case["max_fault_order"].as_u64().unwrap() as usize,
        },
    }
}

/// The expected results of an algorithm; a string names the algorithm with the
/// same results.
fn expected<'a>(case: &'a Value, algorithm: &str) -> &'a Value {
    match case[algorithm].as_str() {
        Some(same) => expected(case, same),
        None => &case[algorithm],
    }
}

fn hex(values: &[f64]) -> String {
    values
        .iter()
        .map(|value| format!("{:016x}", value.to_bits()))
        .collect()
}

/// The results in the form of the fixture: levels, monitor threshold, accuracy
/// and unmonitored probability, then one line per mode.
fn encode(detailed: &AraimDetailedResult) -> (String, String, Vec<String>) {
    let result = &detailed.result;
    let values = hex(&[
        result.hpl_m,
        result.vpl_m,
        result.emt_m,
        result.sigma_acc_h_m,
        result.sigma_acc_v_m,
        result.p_unmonitored,
    ]);
    let statuses = detailed
        .mode_statuses
        .iter()
        .map(|status| match status {
            FaultModeStatus::Monitored => 'M',
            FaultModeStatus::Unmonitorable => 'U',
            FaultModeStatus::RemovedInAllocation => 'R',
            _ => '?',
        })
        .collect();
    let modes = result
        .fault_modes
        .iter()
        .map(|mode| {
            let names: Vec<String> = mode.excluded.iter().map(ToString::to_string).collect();
            let excluded = if names.is_empty() {
                "-".to_owned()
            } else {
                names.join(",")
            };
            let constellation = match mode.excluded_constellation {
                None => '-',
                Some(GnssSystem::Gps) => 'G',
                Some(GnssSystem::Galileo) => 'E',
                Some(GnssSystem::Glonass) => 'R',
                Some(GnssSystem::BeiDou) => 'C',
                Some(other) => panic!("unexpected constellation {other:?}"),
            };
            let numbers = [
                &[mode.prior][..],
                &mode.sigma_int_enu_m,
                &mode.bias_enu_m,
                &mode.threshold_enu_m,
            ]
            .concat();
            format!("{excluded} {constellation} {}", hex(&numbers))
        })
        .collect();
    (values, statuses, modes)
}

const ALGORITHMS: [(&str, AraimAlgorithm); 3] = [
    ("first_pass", AraimAlgorithm::AddFirstPass),
    ("conservative", AraimAlgorithm::Conservative),
    ("automatic", AraimAlgorithm::MaastAutomatic),
];

fn check(case: &Value, input: &Case, order: &str) {
    for (name, algorithm) in ALGORITHMS {
        let label = format!("{} {name} {order}", input.name);
        let expected = expected(case, name);
        let detailed = araim_detailed(&input.geometry, &input.ism, &input.allocation, algorithm);
        if expected.get("error").is_some() {
            assert_eq!(detailed, Err(AraimError::InsufficientGeometry), "{label}");
            continue;
        }
        let detailed = detailed.unwrap_or_else(|error| panic!("{label}: {error}"));
        let (values, statuses, modes) = encode(&detailed);
        assert_eq!(
            Value::from(detailed.result.available),
            expected["available"],
            "{label}"
        );
        assert_eq!(detailed.result.availability, detailed.result.available);
        assert_eq!(Value::from(statuses), expected["statuses"], "{label}");
        assert_eq!(Value::from(values), expected["values"], "{label}");
        let expected_modes = expected["modes"].as_array().unwrap();
        assert_eq!(modes.len(), expected_modes.len(), "{label}");
        for (index, (mode, expected)) in modes.iter().zip(expected_modes).enumerate() {
            assert_eq!(
                Some(mode.as_str()),
                expected.as_str(),
                "{label} mode {index}"
            );
        }
    }
}

fn fixture() -> Value {
    serde_json::from_str(FIXTURE).expect("valid fixture")
}

#[test]
fn fixture_belongs_to_its_generator() {
    let document = fixture();
    let provenance = &document["provenance"];
    let generator = include_bytes!("../fixtures-generators/generate_araim_exact_bits.py");
    let digest = format!("{:x}", Sha256::digest(generator));
    assert_eq!(
        provenance["generator_sha256"].as_str(),
        Some(digest.as_str())
    );
    assert_eq!(provenance["decimal_digits"], serde_json::json!([80, 120]));
    assert!(document["cases"].as_array().unwrap().len() >= 639);
}

#[test]
fn every_output_is_the_correctly_rounded_value() {
    for case in fixture()["cases"].as_array().unwrap() {
        check(case, &read_case(case), "as given");
    }
}

#[test]
fn no_output_depends_on_the_order_of_the_rows() {
    for case in fixture()["cases"].as_array().unwrap() {
        let mut input = read_case(case);
        input.geometry.rows.reverse();
        input.geometry.clock_systems.reverse();
        input.ism.constellations.reverse();
        check(case, &input, "reversed");
        let half = input.geometry.rows.len() / 2;
        input.geometry.rows.rotate_left(half);
        check(case, &input, "rotated");
    }
}

#[test]
fn enumerated_priors_are_the_correctly_rounded_values() {
    for case in fixture()["cases"].as_array().unwrap() {
        let input = read_case(case);
        let modes = enumerate_fault_modes(&input.geometry, &input.ism, &input.allocation).unwrap();
        let expected = expected(case, "first_pass");
        let Some(expected) = expected["modes"].as_array() else {
            continue;
        };
        let priors: Vec<&str> = expected
            .iter()
            .map(|mode| &mode.as_str().unwrap().rsplit(' ').next().unwrap()[..16])
            .collect();
        let actual: Vec<String> = modes.iter().map(|mode| hex(&[mode.prior])).collect();
        assert_eq!(actual, priors, "{}", input.name);
    }
}

#[test]
fn satellites_with_one_common_component_give_no_position() {
    let document = fixture();
    let case = document["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "equal_elevation")
        .unwrap();
    let input = read_case(case);
    for (_, algorithm) in ALGORITHMS {
        let detailed =
            araim_detailed(&input.geometry, &input.ism, &input.allocation, algorithm).unwrap();
        // Without R01 the other six have the same up component.
        let index = detailed
            .result
            .fault_modes
            .iter()
            .position(|mode| mode.excluded == [satellite("R01")])
            .unwrap();
        assert_eq!(
            detailed.mode_statuses[index],
            FaultModeStatus::Unmonitorable
        );
        assert!(!detailed.result.available);
        assert_eq!(detailed.result.hpl_m, f64::INFINITY);
        assert_eq!(detailed.result.vpl_m, f64::INFINITY);
    }
}
