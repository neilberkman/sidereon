use sidereon::{
    geodesic_direct, geodesic_direct_detailed, geodesic_inverse, geodesic_inverse_detailed,
    GeodesicDirectResult, GeodesicInverseResult,
};

#[test]
fn facade_reexports_geodesic_helpers() {
    let (s12, azi1, azi2) = geodesic_inverse(40.64, -73.78, 33.0, 49.0).unwrap();
    let inverse: GeodesicInverseResult =
        geodesic_inverse_detailed(40.64, -73.78, 33.0, 49.0).unwrap();
    assert_eq!(
        [s12, azi1, azi2].map(f64::to_bits),
        [inverse.s12_m, inverse.azi1_deg, inverse.azi2_deg].map(f64::to_bits),
    );

    let (lat2, lon2, azi2) = geodesic_direct(40.64, -73.78, 45.0, 10_000_000.0).unwrap();
    let direct: GeodesicDirectResult =
        geodesic_direct_detailed(40.64, -73.78, 45.0, 10_000_000.0).unwrap();
    assert_eq!(
        [lat2, lon2, azi2].map(f64::to_bits),
        [direct.lat2_deg, direct.lon2_deg, direct.azi2_deg].map(f64::to_bits),
    );
}
