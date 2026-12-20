use sidereon::{
    geodesic_direct, geodesic_direct_detailed, geodesic_inverse, geodesic_inverse_detailed,
    geodesic_polygon_area_perimeter, geodesic_polygon_with_holes_area_perimeter,
    geodesic_polyline_length, plate_velocity, propagate_position_on_plate,
    transform_between_epochs, GeodesicDirectResult, GeodesicEllipsoid, GeodesicInverseResult,
    GeodesicPolygon, GeodesicPolygonOptions, PlateMotionModel, TectonicPlate, TerrestrialFrame,
    TerrestrialPositionM, ITRF2014_PMM_POLES, ITRF2020_PMM_ORIGIN_RATE_BIAS, ITRF2020_PMM_POLES,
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

#[test]
fn geodesic_polygon_and_plate_motion_facade_match_core() {
    let tri = [(0.0, 0.0), (0.0, 90.0), (90.0, 0.0)];
    let poly = geodesic_polygon_area_perimeter(&tri).unwrap();
    let core_poly = sidereon_core::geodesic_polygon_area_perimeter(&tri).unwrap();
    assert_eq!(poly.perimeter_m.to_bits(), core_poly.perimeter_m.to_bits());
    assert_eq!(
        poly.area_m2.unwrap().to_bits(),
        core_poly.area_m2.unwrap().to_bits()
    );

    let line = geodesic_polyline_length(&tri).unwrap();
    assert!(line.area_m2.is_none());

    let mut inc = GeodesicPolygon::new(GeodesicEllipsoid::grs80());
    inc.add_point(0.0, 0.0).unwrap();
    inc.add_point(0.0, 90.0).unwrap();
    inc.add_point(90.0, 0.0).unwrap();
    let grs80 = inc.compute_with(GeodesicPolygonOptions::default()).unwrap();
    assert!(grs80.area_m2.unwrap() > 6.3e13);

    let outer = [(0.0, 0.0), (0.0, 2.0), (2.0, 2.0), (2.0, 0.0)];
    let hole = [(0.5, 0.5), (1.5, 0.5), (1.5, 1.5), (0.5, 1.5)];
    let holed = geodesic_polygon_with_holes_area_perimeter(&outer, &[&hole]).unwrap();
    assert_eq!(holed.hole_count, 1);

    assert_eq!(ITRF2014_PMM_POLES.len(), 11);
    assert_eq!(ITRF2020_PMM_POLES.len(), 13);
    assert_eq!(
        ITRF2020_PMM_ORIGIN_RATE_BIAS.translation_mm_per_year,
        [0.37, 0.35, 0.74]
    );

    let wtzr = TerrestrialPositionM::new(4_075_580.396_2, 931_853.968_5, 4_801_568.234_2).unwrap();
    let v = plate_velocity(wtzr, TectonicPlate::Eurasia, PlateMotionModel::Itrf2020Pmm).unwrap();
    let v_core =
        sidereon_core::plate_velocity(wtzr, TectonicPlate::Eurasia, PlateMotionModel::Itrf2020Pmm)
            .unwrap();
    assert_eq!(
        v.as_array().map(f64::to_bits),
        v_core.as_array().map(f64::to_bits)
    );

    let moved = propagate_position_on_plate(
        wtzr,
        TectonicPlate::Eurasia,
        PlateMotionModel::Itrf2014Pmm,
        2010.0,
        2020.0,
    )
    .unwrap();
    let composed = transform_between_epochs(
        wtzr,
        TerrestrialFrame::Itrf2014,
        2010.0,
        TerrestrialFrame::Itrf2014,
        2020.0,
        TectonicPlate::Eurasia,
        PlateMotionModel::Itrf2014Pmm,
    )
    .unwrap();
    assert_eq!(
        moved.as_array().map(f64::to_bits),
        composed.position.as_array().map(f64::to_bits)
    );
}
