use sidereon::{
    geodesic_direct, geodesic_direct_detailed, geodesic_inverse, geodesic_inverse_detailed,
    GeodesicDirectResult, GeodesicInverseResult,
};

#[test]
fn geodesic_inverse_detailed_matches_core() {
    let (s12, azi1, azi2) = geodesic_inverse(40.64, -73.78, 33.0, 49.0).unwrap();
    let inverse: GeodesicInverseResult =
        geodesic_inverse_detailed(40.64, -73.78, 33.0, 49.0).unwrap();
    assert_eq!(
        [s12, azi1, azi2].map(f64::to_bits),
        [inverse.s12_m, inverse.azi1_deg, inverse.azi2_deg].map(f64::to_bits),
    );

    let expected = sidereon_core::geodesic_inverse_detailed(40.64, -73.78, 33.0, 49.0).unwrap();
    let bits = |r: GeodesicInverseResult| {
        [
            r.s12_m, r.azi1_deg, r.azi2_deg, r.a12_deg, r.m12_m, r.scale12, r.scale21,
        ]
        .map(f64::to_bits)
    };
    assert_eq!(bits(inverse), bits(expected));
}

#[test]
fn geodesic_direct_detailed_matches_core() {
    let (lat2, lon2, azi2) = geodesic_direct(40.64, -73.78, 45.0, 10_000_000.0).unwrap();
    let direct: GeodesicDirectResult =
        geodesic_direct_detailed(40.64, -73.78, 45.0, 10_000_000.0).unwrap();
    assert_eq!(
        [lat2, lon2, azi2].map(f64::to_bits),
        [direct.lat2_deg, direct.lon2_deg, direct.azi2_deg].map(f64::to_bits),
    );

    let expected =
        sidereon_core::geodesic_direct_detailed(40.64, -73.78, 45.0, 10_000_000.0).unwrap();
    let bits = |r: GeodesicDirectResult| {
        [
            r.lat2_deg, r.lon2_deg, r.azi2_deg, r.s12_m, r.a12_deg, r.m12_m, r.scale12, r.scale21,
        ]
        .map(f64::to_bits)
    };
    assert_eq!(bits(direct), bits(expected));
}
