//! Stage-by-stage comparison with the netlib reference of
//! `tests/fixtures/sbas_protection_netlib.json`.

use super::*;
use crate::astro::math::netlib::symmetric_eigen_2x2;
use crate::dop::LineOfSight;
use crate::id::{GnssSatelliteId, GnssSystem};
use crate::Wgs84Geodetic;
use serde_json::Value;

const CLOCK_SYSTEMS: [GnssSystem; 3] = [GnssSystem::Gps, GnssSystem::Galileo, GnssSystem::BeiDou];

fn value(bits: &Value) -> f64 {
    f64::from_bits(u64::from_str_radix(bits.as_str().expect("hex bits"), 16).expect("hex bits"))
}

fn values(row: &Value) -> Vec<f64> {
    row.as_array().expect("array").iter().map(value).collect()
}

fn matrix(rows: &Value) -> Vec<Vec<f64>> {
    rows.as_array()
        .expect("matrix")
        .iter()
        .map(values)
        .collect()
}

fn geometry(inputs: &Value) -> ProtectionGeometry {
    let n_clocks = inputs["n_clocks"].as_u64().expect("clock count") as usize;
    let rows = matrix(&inputs["los_ecef"])
        .iter()
        .zip(inputs["clock_index"].as_array().expect("clock columns"))
        .zip(values(&inputs["elevation_rad"]))
        .enumerate()
        .map(|(idx, ((los, clock), elevation_rad))| ProtectionRow {
            id: GnssSatelliteId::new(GnssSystem::Gps, (idx + 1) as u8).expect("satellite"),
            line_of_sight: LineOfSight::new(los[0], los[1], los[2]),
            system: CLOCK_SYSTEMS[clock.as_u64().expect("clock column") as usize],
            elevation_rad,
        })
        .collect();
    ProtectionGeometry {
        rows,
        receiver: Wgs84Geodetic::new(value(&inputs["lat_rad"]), value(&inputs["lon_rad"]), 0.0)
            .expect("receiver"),
        clock_systems: CLOCK_SYSTEMS[..n_clocks].to_vec(),
        ut1_degraded: None,
    }
}

fn assert_bits(case: &str, stage: &str, actual: &[Vec<f64>], expected: &[Vec<f64>]) {
    assert_eq!(actual.len(), expected.len(), "{case} {stage} rows");
    for (i, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(actual.len(), expected.len(), "{case} {stage} row {i}");
        for (j, (a, e)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "{case} {stage}[{i}][{j}]: {a:e} != {e:e}"
            );
        }
    }
}

struct UnitSigma;

impl ProtectionModel for UnitSigma {
    fn sigma_int_m(&self, _row: &ProtectionRow) -> Result<f64, AraimError> {
        Ok(1.0)
    }

    fn sigma_acc_m(&self, _row: &ProtectionRow) -> Result<f64, AraimError> {
        Ok(1.0)
    }
}

#[test]
fn a_satellite_named_twice_is_refused() {
    let doc: Value = serde_json::from_str(include_str!(
        "../../tests/fixtures/sbas_protection_netlib.json"
    ))
    .expect("fixture");
    let mut geometry = geometry(&doc["ordinary"][0]["inputs"]);
    let k = SbasKMultipliers::PRECISION_APPROACH;
    sbas_protection_levels(&geometry, &UnitSigma, k).expect("protection levels");
    geometry.rows.push(geometry.rows[0]);
    assert_eq!(
        sbas_protection_levels(&geometry, &UnitSigma, k),
        Err(SbasPlError::InsufficientGeometry)
    );
}

#[test]
fn every_stage_matches_the_netlib_reference() {
    let doc: Value = serde_json::from_str(include_str!(
        "../../tests/fixtures/sbas_protection_netlib.json"
    ))
    .expect("fixture");
    let cases = doc["ordinary"]
        .as_array()
        .expect("ordinary cases")
        .iter()
        .chain(doc["correlated"].as_array().expect("correlated cases"));
    let mut checked = 0;
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let geometry = geometry(&case["inputs"]);
        let sigmas_m = values(&case["inputs"]["sigma_m"]);
        let weights: Vec<f64> = sigmas_m.iter().map(|s| 1.0 / (s * s)).collect();
        let stages = &case["stages"];

        let system = weighted_system(&geometry, &weights).expect("weighted system");
        assert_bits(name, "normal", &system.normal, &matrix(&stages["normal"]));
        let gain = weighted_gain(system).expect("gain");
        assert_bits(name, "gain", &gain, &matrix(&stages["gain"]));
        let gain_enu = enu_gain(&gain, &geometry);
        assert_bits(name, "gain_enu", &gain_enu, &matrix(&stages["gain_enu"]));

        let reference = matrix(&stages["covariance_enu"]);
        for (a, b) in [(0, 0), (0, 1), (1, 1), (2, 2)] {
            let covariance = projected_covariance(&gain_enu[a], &gain_enu[b], &sigmas_m, &weights);
            assert_eq!(
                covariance.to_bits(),
                reference[a][b].to_bits(),
                "{name} covariance_enu[{a}][{b}]"
            );
        }

        let ([minor, major], scale, _) =
            symmetric_eigen_2x2(reference[0][0], reference[0][1], reference[1][1]);
        let eigenvalues = matrix(&stages["horizontal_eigenvalues"]);
        assert_bits(
            name,
            "horizontal_eigenvalues",
            &[vec![minor * scale, major * scale]],
            &eigenvalues,
        );
        checked += 1;
    }
    assert_eq!(checked, 56);
}
