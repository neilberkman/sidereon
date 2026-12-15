//! Carrier coordinate assembly against the references recorded by
//! `fixtures-generators/generate_static_reference_station.sh`: NumPy 2.5.5 on
//! FlexiBLAS NETLIB 3.12.1 for the position sum, baseline length and residual
//! RMS, Skyfield 1.54 for the geodetic position and RTKLIB demo5 `covenu` for
//! the ENU covariance at that position.

use std::path::PathBuf;

use serde_json::Value;

use super::*;
use crate::rtk_filter::FloatResidual;

fn fixture() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/rtk/static_reference_station_assembly.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    serde_json::from_str(&text).expect("parse static reference-station fixture")
}

fn hex(value: &Value) -> f64 {
    let text = value.as_str().expect("hex string");
    f64::from_bits(u64::from_str_radix(text, 16).expect("16 hex digits"))
}

fn hex3(value: &Value) -> [f64; 3] {
    let values = value.as_array().expect("three hex values");
    assert_eq!(values.len(), 3);
    std::array::from_fn(|i| hex(&values[i]))
}

fn hex33(value: &Value) -> [[f64; 3]; 3] {
    let rows = value.as_array().expect("three hex rows");
    assert_eq!(rows.len(), 3);
    std::array::from_fn(|i| hex3(&rows[i]))
}

struct ExpectedEpoch {
    epoch_index: usize,
    used_satellites: Vec<String>,
    code_rms_m: f64,
    phase_rms_m: f64,
    rms_m: f64,
}

struct Branch {
    baseline_m: [f64; 3],
    covariance_ecef_m2: [[f64; 3]; 3],
    residuals: Vec<FloatResidual>,
    position_m: [f64; 3],
    geodetic_rad_m: [f64; 3],
    baseline_length_m: f64,
    covariance_enu_m2: [[f64; 3]; 3],
    epochs: Vec<ExpectedEpoch>,
}

impl Branch {
    fn carrier(&self) -> CarrierBranch<'_> {
        CarrierBranch {
            baseline_m: self.baseline_m,
            covariance_ecef_m2: self.covariance_ecef_m2,
            residuals: &self.residuals,
        }
    }
}

struct Case {
    name: String,
    reference_m: [f64; 3],
    fixed: Branch,
    float: Branch,
}

impl Case {
    fn assemble(&self, status: IntegerStatus, with_geodetic: bool) -> CarrierAssembly {
        assemble_carrier(
            self.reference_m,
            status,
            self.fixed.carrier(),
            self.float.carrier(),
            with_geodetic,
        )
        .unwrap_or_else(|error| panic!("{}: carrier assembly failed: {error}", self.name))
    }
}

/// Residual rows in fixture order. The assembly reads the epoch index,
/// satellite and the code and phase residuals; every other field is NaN or
/// empty so that a read of it shows in the results.
fn residuals(rows: &Value, branch: &Value) -> Vec<FloatResidual> {
    let rows = rows.as_array().expect("rows");
    let code = branch["code_m"].as_array().expect("code residuals");
    let phase = branch["phase_m"].as_array().expect("phase residuals");
    assert_eq!(code.len(), rows.len());
    assert_eq!(phase.len(), rows.len());
    rows.iter()
        .zip(code.iter().zip(phase))
        .map(|(row, (code_m, phase_m))| FloatResidual {
            epoch_index: row["epoch_index"].as_u64().expect("epoch index") as usize,
            satellite_id: row["satellite_id"].as_str().expect("satellite").to_string(),
            reference_satellite_id: String::new(),
            ambiguity_id: String::new(),
            code_m: hex(code_m),
            phase_m: hex(phase_m),
            code_sigma_m: f64::NAN,
            phase_sigma_m: f64::NAN,
            code_normalized: f64::NAN,
            phase_normalized: f64::NAN,
        })
        .collect()
}

fn branch(rows: &Value, branch: &Value) -> Branch {
    let expected = &branch["expected"];
    Branch {
        baseline_m: hex3(&branch["baseline_m"]),
        covariance_ecef_m2: hex33(&branch["covariance_ecef_m2"]),
        residuals: residuals(rows, branch),
        position_m: hex3(&expected["position_m"]),
        geodetic_rad_m: hex3(&expected["geodetic_rad_m"]),
        baseline_length_m: hex(&expected["baseline_length_m"]),
        covariance_enu_m2: hex33(&expected["covariance_enu_m2"]),
        epochs: expected["epochs"]
            .as_array()
            .expect("expected epochs")
            .iter()
            .map(|epoch| ExpectedEpoch {
                epoch_index: epoch["epoch_index"].as_u64().expect("epoch index") as usize,
                used_satellites: epoch["used_satellites"]
                    .as_array()
                    .expect("used satellites")
                    .iter()
                    .map(|sat| sat.as_str().expect("satellite").to_string())
                    .collect(),
                code_rms_m: hex(&epoch["code_rms_m"]),
                phase_rms_m: hex(&epoch["phase_rms_m"]),
                rms_m: hex(&epoch["rms_m"]),
            })
            .collect(),
    }
}

fn cases() -> Vec<Case> {
    let fixture = fixture();
    let cases = fixture["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 3);
    cases
        .iter()
        .map(|case| Case {
            name: case["name"].as_str().expect("case name").to_string(),
            reference_m: hex3(&case["reference_m"]),
            fixed: branch(&case["rows"], &case["fixed"]),
            float: branch(&case["rows"], &case["float"]),
        })
        .collect()
}

fn bits3(values: [f64; 3]) -> [u64; 3] {
    values.map(f64::to_bits)
}

fn option_bits(value: Option<f64>) -> Option<u64> {
    value.map(f64::to_bits)
}

/// Every field of `assembly` whose bits differ from the reference values of
/// `expected`, named. The baseline and ECEF covariance are reported as given.
fn mismatches(
    assembly: &CarrierAssembly,
    expected: &Branch,
    mode: StaticReferenceStationMode,
    with_geodetic: bool,
) -> Vec<String> {
    let mut found = Vec::new();
    let mut check = |field: String, same: bool| {
        if !same {
            found.push(field);
        }
    };
    check(
        "position".into(),
        bits3(assembly.position.as_array()) == bits3(expected.position_m),
    );
    match (assembly.geodetic, with_geodetic) {
        (Some(geodetic), true) => {
            let [lat_rad, lon_rad, height_m] = expected.geodetic_rad_m;
            check(
                "latitude".into(),
                geodetic.lat_rad.to_bits() == lat_rad.to_bits(),
            );
            check(
                "longitude".into(),
                geodetic.lon_rad.to_bits() == lon_rad.to_bits(),
            );
            check(
                "height".into(),
                geodetic.height_m.to_bits() == height_m.to_bits(),
            );
        }
        (None, false) => {}
        (geodetic, _) => check(format!("geodetic presence {geodetic:?}"), false),
    }
    check(
        "baseline".into(),
        bits3(assembly.baseline_vector_m) == bits3(expected.baseline_m),
    );
    check(
        "baseline length".into(),
        assembly.baseline_m.to_bits() == expected.baseline_length_m.to_bits(),
    );
    for i in 0..3 {
        for j in 0..3 {
            check(
                format!("ECEF covariance [{i}][{j}]"),
                assembly.covariance.position_ecef_m2[i][j].to_bits()
                    == expected.covariance_ecef_m2[i][j].to_bits(),
            );
            check(
                format!("ENU covariance [{i}][{j}]"),
                assembly.covariance.position_enu_m2[i][j].to_bits()
                    == expected.covariance_enu_m2[i][j].to_bits(),
            );
        }
    }
    check(
        "diagnostic count".into(),
        assembly.diagnostics.len() == expected.epochs.len(),
    );
    for (row, epoch) in assembly.diagnostics.iter().zip(&expected.epochs) {
        let at = epoch.epoch_index;
        check(format!("epoch {at} mode"), row.mode == mode);
        check(format!("epoch {at} index"), row.epoch_index == at);
        check(
            format!("epoch {at} satellites"),
            row.used_satellites == epoch.used_satellites,
        );
        check(
            format!("epoch {at} rejected"),
            row.rejected_satellite_count == 0,
        );
        check(
            format!("epoch {at} code RMS"),
            option_bits(row.code_residual_rms_m) == Some(epoch.code_rms_m.to_bits()),
        );
        check(
            format!("epoch {at} phase RMS"),
            option_bits(row.phase_residual_rms_m) == Some(epoch.phase_rms_m.to_bits()),
        );
        check(
            format!("epoch {at} RMS"),
            option_bits(row.residual_rms_m) == Some(epoch.rms_m.to_bits()),
        );
    }
    found
}

/// Each branch reports its coordinate, geodetic position, baseline, length,
/// ECEF and ENU covariance and per-epoch code, phase and combined RMS with
/// the reference bits. The cases put the station in the northern and eastern,
/// southern and western, and Arctic quadrants, with epochs of 1 to 11 rows.
///
/// Branch choice has no reference counterpart. Regression lock: a fixed
/// integer status reports the fixed baseline as `CarrierFixed`, and a status
/// that did not fix reports the float baseline as `CarrierFloat`.
#[test]
fn carrier_assembly_matches_numpy_skyfield_and_rtklib_for_each_branch() {
    let mut failures = Vec::new();
    for case in cases() {
        for (status, expected, mode) in [
            (
                IntegerStatus::Fixed,
                &case.fixed,
                StaticReferenceStationMode::CarrierFixed,
            ),
            (
                IntegerStatus::NotFixed,
                &case.float,
                StaticReferenceStationMode::CarrierFloat,
            ),
        ] {
            for with_geodetic in [true, false] {
                let assembly = case.assemble(status, with_geodetic);
                let found = mismatches(&assembly, expected, mode, with_geodetic);
                if !found.is_empty() {
                    failures.push(format!(
                        "{} {mode:?} with_geodetic={with_geodetic}: {found:?}",
                        case.name
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The checks above tell the branches apart: the other branch's covariance,
/// the other branch altogether, or diagnostics formed without the phase rows
/// each fail them.
#[test]
fn carrier_assembly_checks_reject_the_other_branch_and_missing_phase_rows() {
    for case in cases() {
        for (status, expected, other, mode) in [
            (
                IntegerStatus::Fixed,
                &case.fixed,
                &case.float,
                StaticReferenceStationMode::CarrierFixed,
            ),
            (
                IntegerStatus::NotFixed,
                &case.float,
                &case.fixed,
                StaticReferenceStationMode::CarrierFloat,
            ),
        ] {
            let mut swapped = expected.carrier();
            swapped.covariance_ecef_m2 = other.covariance_ecef_m2;
            let (fixed, float) = if status == IntegerStatus::Fixed {
                (swapped, other.carrier())
            } else {
                (other.carrier(), swapped)
            };
            let assembly = assemble_carrier(case.reference_m, status, fixed, float, true)
                .expect("assembly with the other covariance");
            let found = mismatches(&assembly, expected, mode, true);
            assert_eq!(
                found
                    .iter()
                    .filter(|field| field.contains("covariance"))
                    .count(),
                18,
                "{} {mode:?}: {found:?}",
                case.name
            );

            let other_status = if status == IntegerStatus::Fixed {
                IntegerStatus::NotFixed
            } else {
                IntegerStatus::Fixed
            };
            let assembly = case.assemble(other_status, true);
            assert!(
                mismatches(&assembly, expected, mode, true).len() > 18,
                "{} {mode:?}: the other branch passes",
                case.name
            );

            let mut assembly = case.assemble(status, true);
            for row in &mut assembly.diagnostics {
                row.phase_residual_rms_m = None;
                row.residual_rms_m = row.code_residual_rms_m;
            }
            let omitted: Vec<String> = expected
                .epochs
                .iter()
                .flat_map(|epoch| {
                    let at = epoch.epoch_index;
                    [format!("epoch {at} phase RMS"), format!("epoch {at} RMS")]
                })
                .collect();
            assert_eq!(
                mismatches(&assembly, expected, mode, true),
                omitted,
                "{} {mode:?}",
                case.name
            );
        }
    }
}
