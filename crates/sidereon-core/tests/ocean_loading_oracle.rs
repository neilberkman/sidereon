#![cfg(sidereon_repo_tests)]

#[path = "common/rtklib_provenance.rs"]
mod rtklib_provenance;

use serde_json::Value;
use sidereon_core::tides::{
    ocean_tide_loading, ocean_tide_loading_rtklib, parse_ocean_loading_blq_block, OceanLoadingBlq,
};

#[test]
fn hardisp_scales_large_m2_admittance() {
    let mut coefficients = OceanLoadingBlq {
        amplitude_m: [[0.0; 11]; 3],
        phase_deg: [[0.0; 11]; 3],
    };
    coefficients.amplitude_m[0][0] = 1e200;
    let displacement =
        ocean_tide_loading_rtklib(&[6378137.0, 0.0, 0.0], 2026, 5, 13, 0.5, &coefficients).unwrap();
    assert_eq!(
        displacement.map(f64::to_bits),
        [0xe953_81d7_0f59_23ed, 0, 0]
    );
}

#[test]
fn ocean_loading_matches_rtklib_tidedisp() {
    let station =
        parse_ocean_loading_blq_block(include_str!("fixtures/zim2_ocean_loading.blq")).unwrap();
    let document: Value =
        serde_json::from_str(include_str!("fixtures/rtklib_ocean_loading.json")).unwrap();
    rtklib_provenance::assert_provenance(
        &document,
        "75a2e56275485b21a67bd35bc94bbeb8936e1a74",
        "fixtures-generators/generate_rtklib_dops_and_ocean_loading.sh",
        false,
    );
    let bits = |field: &Value| u64::from_str_radix(field.as_str().unwrap(), 16).unwrap();
    let receiver =
        core::array::from_fn(|i| f64::from_bits(bits(&document["receiver_ecef_m_bits"][i])));
    for case in document["cases"].as_array().unwrap() {
        let hour = f64::from_bits(bits(&case["fractional_hour_bits"]));
        let expected = core::array::from_fn(|i| bits(&case["displacement_ecef_m_bits"][i]));
        let displacement =
            ocean_tide_loading_rtklib(&receiver, 2026, 5, 13, hour, &station.coefficients).unwrap();
        assert_eq!(displacement.map(f64::to_bits), expected, "UTC hour {hour}");

        // The default ARG2 omits the nodal modulation and minor constituents.
        // The assertion above pins RTKLIB's HARDISP translation.
        let default =
            ocean_tide_loading(&receiver, 2026, 5, 13, hour, &station.coefficients).unwrap();
        let difference = default
            .into_iter()
            .zip(expected.map(f64::from_bits))
            .map(|(actual, reference)| (actual - reference).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(difference < 7.0e-4, "UTC hour {hour}: {difference:e} m");
    }
}
