//! Bit-exact validation of geodesic polygon area, polyline length, incremental
//! operations, and general ellipsoids against GeographicLib 2.2.
//!
//! `geographiclib_polygon.bits` is produced by
//! `fixtures-generators/generate_geodesic_polygon.sh` from GeographicLib 2.2
//! (`geodesic.c` / `geodesic.h`) compiled with `-ffp-contract=off -fno-fast-math`
//! and `libm 0.2.16`.

use sidereon_core::geodesic::{
    geodesic_polygon_area_perimeter, geodesic_polygon_area_perimeter_with,
    geodesic_polygon_with_holes_area_perimeter, geodesic_polyline_length, GeodesicEllipsoid,
    GeodesicError, GeodesicPolygon, GeodesicPolygonOptions,
};

const FIXTURE: &str = include_str!("fixtures/geodesic/geographiclib_polygon.bits");

fn ellipsoid_by_name(name: &str) -> GeodesicEllipsoid {
    match name {
        "wgs84" => GeodesicEllipsoid::wgs84(),
        "grs80" => GeodesicEllipsoid::grs80(),
        "sphere" => GeodesicEllipsoid::sphere(6_371_000.0).unwrap(),
        "oblate-50" => GeodesicEllipsoid::new(6_378_137.0, 1.0 / 50.0).unwrap(),
        "prolate-100" => GeodesicEllipsoid::new(6_378_137.0, -1.0 / 100.0).unwrap(),
        "mars" => GeodesicEllipsoid::new(3_396_190.0, 1.0 / 169.894_447_223_611_8).unwrap(),
        other => panic!("unknown ellipsoid {other}"),
    }
}

fn vertices_by_name(name: &str) -> &'static [(f64, f64)] {
    match name {
        "octant-ccw" | "octant-line" => &[(0.0, 0.0), (0.0, 90.0), (90.0, 0.0)],
        "octant-cw" => &[(0.0, 0.0), (90.0, 0.0), (0.0, 90.0)],
        "antarctica" | "antarctica-line" => &[
            (-72.9, -74.0),
            (-71.9, -102.0),
            (-74.9, -102.0),
            (-74.3, -131.0),
            (-77.5, -163.0),
            (-77.4, 163.0),
            (-71.7, 172.0),
            (-65.9, 140.0),
            (-65.7, 113.0),
            (-66.6, 88.0),
            (-66.9, 59.0),
            (-69.8, 25.0),
            (-70.0, -4.0),
            (-71.0, -14.0),
            (-77.3, -33.0),
            (-77.9, -46.0),
            (-74.7, -61.0),
        ],
        "antarctica-cw" => &[
            (-74.7, -61.0),
            (-77.9, -46.0),
            (-77.3, -33.0),
            (-71.0, -14.0),
            (-70.0, -4.0),
            (-69.8, 25.0),
            (-66.9, 59.0),
            (-66.6, 88.0),
            (-65.7, 113.0),
            (-65.9, 140.0),
            (-71.7, 172.0),
            (-77.4, 163.0),
            (-77.5, -163.0),
            (-74.3, -131.0),
            (-74.9, -102.0),
            (-71.9, -102.0),
            (-72.9, -74.0),
        ],
        "arctic-ccw" => &[(80.0, 0.0), (80.0, 90.0), (80.0, 180.0), (80.0, -90.0)],
        "arctic-cw" => &[(80.0, 0.0), (80.0, -90.0), (80.0, 180.0), (80.0, 90.0)],
        "antimeridian-ccw" | "antimeridian-line" => {
            &[(10.0, 179.0), (10.0, -179.0), (12.0, -179.0), (12.0, 179.0)]
        }
        "antimeridian-cw" => &[(10.0, 179.0), (12.0, 179.0), (12.0, -179.0), (10.0, -179.0)],
        "antimeridian-unwrapped" => &[(10.0, 179.0), (10.0, 181.0), (12.0, 181.0), (12.0, 179.0)],
        "prime-meridian" => &[(48.0, -2.0), (48.0, 2.0), (52.0, 2.0), (52.0, -2.0)],
        "prime-vertex-zero" => &[(10.0, -1.0), (10.0, 0.0), (11.0, 1.0), (11.0, -1.0)],
        "repeated" | "repeated-line" => &[
            (0.0, 0.0),
            (0.0, 0.0),
            (0.0, 90.0),
            (90.0, 0.0),
            (90.0, 0.0),
        ],
        "explicitly-closed" => &[(0.0, 0.0), (0.0, 90.0), (90.0, 0.0), (0.0, 0.0)],
        "degen-0" | "degen-0-line" => &[],
        "degen-1" | "degen-1-line" => &[(45.0, 10.0)],
        "degen-2" => &[(45.0, 10.0), (46.0, 11.0)],
        "all-identical" => &[(45.0, 10.0), (45.0, 10.0), (45.0, 10.0)],
        "small-5m-equator" => &[(0.0, 0.0), (0.0, 4.5e-5), (4.5e-5, 4.5e-5), (4.5e-5, 0.0)],
        "small-5m-midlat" => &[
            (45.0, 10.0),
            (45.0, 10.000_063),
            (45.000_045, 10.000_063),
            (45.000_045, 10.0),
        ],
        "small-5m-highlat" => &[
            (80.0, 20.0),
            (80.0, 20.000_26),
            (80.000_045, 20.000_26),
            (80.000_045, 20.0),
        ],
        "small-1m" => &[
            (60.0, 11.0),
            (60.0, 11.000_018),
            (60.000_009, 11.000_018),
            (60.000_009, 11.0),
        ],
        "large-over-half" => &[(-10.0, 0.0), (-10.0, 90.0), (-10.0, 180.0), (-10.0, -90.0)],
        "large-complement-small" => &[(10.0, 10.0), (11.0, 10.0), (10.0, 11.0)],
        "hemisphere-eq" => &[(0.0, 0.0), (0.0, 90.0), (0.0, 180.0), (0.0, -90.0)],
        "bowtie-sym" => &[(-1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (1.0, -1.0)],
        "figure8-asym" => &[
            (0.0, 0.0),
            (0.0, 2.0),
            (2.0, 2.0),
            (0.0, 0.0),
            (0.0, -1.0),
            (1.0, -1.0),
        ],
        "hole-ext" => &[(40.0, -5.0), (40.0, 5.0), (50.0, 5.0), (50.0, -5.0)],
        "hole-in-cw" => &[(42.0, -2.0), (45.0, -2.0), (45.0, 2.0), (42.0, 2.0)],
        "hole-in-ccw" => &[(42.0, -2.0), (42.0, 2.0), (45.0, 2.0), (45.0, -2.0)],
        "hole-in2-cw" => &[(46.0, 0.0), (48.0, 0.0), (48.0, 3.0), (46.0, 3.0)],
        other => panic!("unknown vertex ring {other}"),
    }
}

fn parse_bits(hex: &str) -> u64 {
    u64::from_str_radix(hex, 16).expect("hex binary64 bits")
}

fn assert_bits_eq(label: &str, actual: f64, expected_bits: u64) {
    assert_eq!(
        actual.to_bits(),
        expected_bits,
        "{label}: actual={actual:.17e} (0x{:016x}) vs expected={:.17e} (0x{expected_bits:016x})",
        actual.to_bits(),
        f64::from_bits(expected_bits)
    );
}

#[test]
fn non_wgs84_direct_and_inverse_match_geographiclib_bits() {
    let mut ed_count = 0;
    let mut ei_count = 0;
    for line in FIXTURE.lines() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let mut fields = line.split_whitespace();
        let kind = fields.next().unwrap();
        if kind != "ED" && kind != "EI" {
            continue;
        }
        let ellps_name = fields.next().unwrap();
        let case_name = fields.next().unwrap();
        let ellps = ellipsoid_by_name(ellps_name);
        let nums: Vec<u64> = fields.map(parse_bits).collect();
        let args: [f64; 4] = std::array::from_fn(|i| f64::from_bits(nums[i]));
        if kind == "ED" {
            assert_eq!(nums.len(), 12);
            let res = ellps.direct(args[0], args[1], args[2], args[3]).unwrap();
            let actual = [
                res.lat2_deg,
                res.lon2_deg,
                res.azi2_deg,
                res.s12_m,
                res.a12_deg,
                res.m12_m,
                res.scale12,
                res.scale21,
            ];
            for (idx, (&a, &e)) in actual.iter().zip(&nums[4..]).enumerate() {
                assert_bits_eq(&format!("ED {ellps_name}/{case_name}[{idx}]"), a, e);
            }
            ed_count += 1;
        } else {
            assert_eq!(nums.len(), 11);
            let res = ellps.inverse(args[0], args[1], args[2], args[3]).unwrap();
            let actual = [
                res.s12_m,
                res.azi1_deg,
                res.azi2_deg,
                res.a12_deg,
                res.m12_m,
                res.scale12,
                res.scale21,
            ];
            for (idx, (&a, &e)) in actual.iter().zip(&nums[4..]).enumerate() {
                assert_bits_eq(&format!("EI {ellps_name}/{case_name}[{idx}]"), a, e);
            }
            ei_count += 1;
        }
    }
    assert_eq!(ed_count, 10);
    assert_eq!(ei_count, 20);
}

#[test]
fn polygon_and_polyline_slices_match_geographiclib_bits() {
    let mut poly_count = 0;
    let mut line_count = 0;
    for line in FIXTURE.lines() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let mut fields = line.split_whitespace();
        let kind = fields.next().unwrap();
        match kind {
            "POLY" => {
                let ellps_name = fields.next().unwrap();
                let case_name = fields.next().unwrap();
                let reverse = fields.next().unwrap() == "1";
                let signed = fields.next().unwrap() == "1";
                let expected_num: usize = fields.next().unwrap().parse().unwrap();
                let expected_perim = parse_bits(fields.next().unwrap());
                let expected_area = parse_bits(fields.next().unwrap());

                let ellps = ellipsoid_by_name(ellps_name);
                let pts = vertices_by_name(case_name);
                let opts = GeodesicPolygonOptions::new(reverse, signed);
                let res = ellps.polygon_area_perimeter_with(pts, opts).unwrap();
                assert_eq!(res.vertices, expected_num, "POLY {ellps_name}/{case_name}");
                assert_bits_eq(
                    &format!("POLY {ellps_name}/{case_name} rev={reverse} sgn={signed} perim"),
                    res.perimeter_m,
                    expected_perim,
                );
                assert_bits_eq(
                    &format!("POLY {ellps_name}/{case_name} rev={reverse} sgn={signed} area"),
                    res.area_m2.expect("polygon has area"),
                    expected_area,
                );

                if ellps_name == "wgs84" {
                    let wgs_res = geodesic_polygon_area_perimeter_with(pts, opts).unwrap();
                    assert_eq!(wgs_res.perimeter_m.to_bits(), expected_perim);
                    assert_eq!(wgs_res.area_m2.unwrap().to_bits(), expected_area);
                    if !reverse && signed {
                        let def_res = geodesic_polygon_area_perimeter(pts).unwrap();
                        assert_eq!(def_res.perimeter_m.to_bits(), expected_perim);
                        assert_eq!(def_res.area_m2.unwrap().to_bits(), expected_area);
                    }
                }
                poly_count += 1;
            }
            "LINE" => {
                let ellps_name = fields.next().unwrap();
                let case_name = fields.next().unwrap();
                let expected_num: usize = fields.next().unwrap().parse().unwrap();
                let expected_perim = parse_bits(fields.next().unwrap());

                let ellps = ellipsoid_by_name(ellps_name);
                let pts = vertices_by_name(case_name);
                let res = ellps.polyline_length(pts).unwrap();
                assert_eq!(res.vertices, expected_num, "LINE {ellps_name}/{case_name}");
                assert!(res.area_m2.is_none());
                assert_bits_eq(
                    &format!("LINE {ellps_name}/{case_name} perim"),
                    res.perimeter_m,
                    expected_perim,
                );
                if ellps_name == "wgs84" {
                    let wgs_res = geodesic_polyline_length(pts).unwrap();
                    assert_eq!(wgs_res.perimeter_m.to_bits(), expected_perim);
                    assert!(wgs_res.area_m2.is_none());
                }
                line_count += 1;
            }
            _ => {}
        }
    }
    assert!(
        poly_count >= 90,
        "expected >= 90 POLY rows, got {poly_count}"
    );
    assert_eq!(line_count, 11);
}

#[test]
fn incremental_add_edge_and_test_methods_match_geographiclib_bits() {
    let mut addedge_poly = GeodesicPolygon::wgs84();
    addedge_poly.add_point(40.64, -73.78).unwrap();
    addedge_poly.add_edge(50.0, 6_000_000.0).unwrap();
    addedge_poly.add_edge(120.0, 5_000_000.0).unwrap();
    addedge_poly.add_edge(210.0, -500_000.0).unwrap();
    addedge_poly.add_edge(-100.0, 4_500_000.0).unwrap();
    let saved_state = addedge_poly;

    let mut long_unroll = GeodesicPolygon::wgs84();
    long_unroll.add_point(70.0, -10.0).unwrap();
    long_unroll.add_edge(85.0, 8_000_000.0).unwrap();
    long_unroll.add_edge(95.0, 8_000_000.0).unwrap();

    let mut mixed = GeodesicPolygon::wgs84();
    mixed.add_point(10.0, 175.0).unwrap();
    mixed.add_edge(90.0, 1_000_000.0).unwrap();
    mixed.add_point(20.0, -175.0).unwrap();
    mixed.add_point(20.0, 175.0).unwrap();

    let mut addedge_line = GeodesicPolygon::wgs84_polyline();
    addedge_line.add_point(40.64, -73.78).unwrap();
    addedge_line.add_edge(50.0, 6_000_000.0).unwrap();
    addedge_line.add_edge(120.0, 5_000_000.0).unwrap();

    let empty = GeodesicPolygon::wgs84();
    let mut one_pt = GeodesicPolygon::wgs84();
    one_pt.add_point(10.0, 20.0).unwrap();

    let mut inc_count = 0;
    let mut incline_count = 0;
    for line in FIXTURE.lines() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let mut fields = line.split_whitespace();
        let kind = fields.next().unwrap();
        match kind {
            "INC" => {
                let case_name = fields.next().unwrap();
                let reverse = fields.next().unwrap() == "1";
                let signed = fields.next().unwrap() == "1";
                let expected_num: usize = fields.next().unwrap().parse().unwrap();
                let opts = GeodesicPolygonOptions::new(reverse, signed);
                let bits: Vec<u64> = fields.map(parse_bits).collect();

                let (res, pt) = match case_name {
                    "addedge-poly" => (
                        addedge_poly.compute_with(opts).unwrap(),
                        addedge_poly.current_point_deg(),
                    ),
                    "testpoint-poly" => (
                        addedge_poly.test_point_with(25.0, -40.0, opts).unwrap(),
                        None,
                    ),
                    "testedge-pos" => (
                        addedge_poly
                            .test_edge_with(75.0, 2_500_000.0, opts)
                            .unwrap(),
                        None,
                    ),
                    "testedge-neg" => (
                        addedge_poly
                            .test_edge_with(75.0, -1_200_000.0, opts)
                            .unwrap(),
                        None,
                    ),
                    "addedge-long-unroll" => (
                        long_unroll.compute_with(opts).unwrap(),
                        long_unroll.current_point_deg(),
                    ),
                    "mixed-antimeridian" => {
                        (mixed.compute_with(opts).unwrap(), mixed.current_point_deg())
                    }
                    "testpoint-empty" => (empty.test_point_with(10.0, 20.0, opts).unwrap(), None),
                    "testpoint-one" => (one_pt.test_point_with(11.0, 21.0, opts).unwrap(), None),
                    "testedge-one" => (one_pt.test_edge_with(45.0, 100_000.0, opts).unwrap(), None),
                    other => panic!("unknown INC case {other}"),
                };

                assert_eq!(res.vertices, expected_num, "INC {case_name}");
                assert_bits_eq(&format!("INC {case_name} perim"), res.perimeter_m, bits[0]);
                assert_bits_eq(
                    &format!("INC {case_name} area"),
                    res.area_m2.expect("polygon area"),
                    bits[1],
                );
                if bits.len() == 4 {
                    let (lat, lon) = pt.expect("current point");
                    assert_bits_eq(&format!("INC {case_name} lat"), lat, bits[2]);
                    assert_bits_eq(&format!("INC {case_name} lon"), lon, bits[3]);
                }
                inc_count += 1;
            }
            "INCLINE" => {
                let case_name = fields.next().unwrap();
                let expected_num: usize = fields.next().unwrap().parse().unwrap();
                let bits: Vec<u64> = fields.map(parse_bits).collect();

                let (res, pt) = match case_name {
                    "addedge-line" => (
                        addedge_line.compute().unwrap(),
                        addedge_line.current_point_deg(),
                    ),
                    "testpoint-line" => (addedge_line.test_point(25.0, -40.0).unwrap(), None),
                    "testedge-line" => (addedge_line.test_edge(75.0, 2_500_000.0).unwrap(), None),
                    other => panic!("unknown INCLINE case {other}"),
                };
                assert_eq!(res.vertices, expected_num, "INCLINE {case_name}");
                assert!(res.area_m2.is_none());
                assert_bits_eq(
                    &format!("INCLINE {case_name} perim"),
                    res.perimeter_m,
                    bits[0],
                );
                if bits.len() == 3 {
                    let (lat, lon) = pt.expect("current point");
                    assert_bits_eq(&format!("INCLINE {case_name} lat"), lat, bits[1]);
                    assert_bits_eq(&format!("INCLINE {case_name} lon"), lon, bits[2]);
                }
                incline_count += 1;
            }
            _ => {}
        }
    }
    assert_eq!(inc_count, 18);
    assert_eq!(incline_count, 3);
    // Verify test_point and test_edge left the polygon state untouched.
    assert_eq!(addedge_poly, saved_state);
}

#[test]
fn polygon_properties_small_large_holes_self_intersecting_and_clear() {
    let wgs84 = GeodesicEllipsoid::wgs84();
    let total_earth = wgs84.total_area_m2();

    // Very small polygons (a few metres): ~5m x 5m square has ~25 m^2 area.
    let small5 = geodesic_polygon_area_perimeter(vertices_by_name("small-5m-equator")).unwrap();
    assert!((small5.area_m2.unwrap() - 25.0).abs() < 0.25);
    assert!((small5.perimeter_m - 20.0).abs() < 0.1);

    let small1 = geodesic_polygon_area_perimeter(vertices_by_name("small-1m")).unwrap();
    assert!((small1.area_m2.unwrap() - 1.0).abs() < 0.02);

    // Very large polygon (> half the Earth) with signed = false vs signed = true.
    let over_half_unsigned = geodesic_polygon_area_perimeter_with(
        vertices_by_name("large-over-half"),
        GeodesicPolygonOptions::new(false, false),
    )
    .unwrap();
    let over_half_signed = geodesic_polygon_area_perimeter_with(
        vertices_by_name("large-over-half"),
        GeodesicPolygonOptions::new(false, true),
    )
    .unwrap();
    assert!(over_half_unsigned.area_m2.unwrap() > 0.55 * total_earth);
    assert!(over_half_unsigned.area_m2.unwrap() < 0.65 * total_earth);
    assert!(over_half_signed.area_m2.unwrap() < 0.0);
    assert!(
        (over_half_unsigned.area_m2.unwrap() - over_half_signed.area_m2.unwrap() - total_earth)
            .abs()
            < 1.0
    );

    // Exact hemisphere on equator.
    let hemi = geodesic_polygon_area_perimeter(vertices_by_name("hemisphere-eq")).unwrap();
    assert!((hemi.area_m2.unwrap() - total_earth / 2.0).abs() < 1.0);

    // Repeated closing vertex gives identical area and perimeter.
    let open_tri = geodesic_polygon_area_perimeter(vertices_by_name("octant-ccw")).unwrap();
    let closed_tri =
        geodesic_polygon_area_perimeter(vertices_by_name("explicitly-closed")).unwrap();
    assert_eq!(
        open_tri.area_m2.unwrap().to_bits(),
        closed_tri.area_m2.unwrap().to_bits()
    );
    assert_eq!(
        open_tri.perimeter_m.to_bits(),
        closed_tri.perimeter_m.to_bits()
    );

    // Self-intersecting rings: symmetric bowtie cancels algebraically to zero;
    // asymmetric figure-8 equals larger CCW loop minus smaller CW loop.
    let bowtie = geodesic_polygon_area_perimeter(vertices_by_name("bowtie-sym")).unwrap();
    assert!(bowtie.area_m2.unwrap().abs() < 1.0e-3);
    let fig8 = geodesic_polygon_area_perimeter(vertices_by_name("figure8-asym")).unwrap();
    let ccw_loop = geodesic_polygon_area_perimeter(&[(0.0, 0.0), (0.0, 2.0), (2.0, 2.0)]).unwrap();
    let cw_loop = geodesic_polygon_area_perimeter(&[(0.0, 0.0), (0.0, -1.0), (1.0, -1.0)]).unwrap();
    assert!(ccw_loop.area_m2.unwrap() > 0.0);
    assert!(cw_loop.area_m2.unwrap() < 0.0);
    assert!(
        (fig8.area_m2.unwrap() - (ccw_loop.area_m2.unwrap() + cw_loop.area_m2.unwrap())).abs()
            < 1.0e-3
    );

    // Holes as separate rings: CW and CCW holes produce identical net area.
    let ext = vertices_by_name("hole-ext");
    let hole_cw = vertices_by_name("hole-in-cw");
    let hole_ccw = vertices_by_name("hole-in-ccw");
    let hole2 = vertices_by_name("hole-in2-cw");
    let res_cw = geodesic_polygon_with_holes_area_perimeter(ext, &[hole_cw]).unwrap();
    let res_ccw = geodesic_polygon_with_holes_area_perimeter(ext, &[hole_ccw]).unwrap();
    assert_eq!(res_cw.area_m2.to_bits(), res_ccw.area_m2.to_bits());
    assert_eq!(
        res_cw.holes_area_m2.to_bits(),
        res_ccw.holes_area_m2.to_bits()
    );
    assert_eq!(res_cw.perimeter_m.to_bits(), res_ccw.perimeter_m.to_bits());

    let res_two = geodesic_polygon_with_holes_area_perimeter(ext, &[hole_cw, hole2]).unwrap();
    assert_eq!(res_two.hole_count, 2);
    assert!(res_two.area_m2 < res_cw.area_m2);
    assert!(res_two.perimeter_m > res_cw.perimeter_m);

    // Clear and reuse an incremental accumulator.
    let mut poly = GeodesicPolygon::wgs84();
    poly.add_point(0.0, 0.0).unwrap();
    poly.add_point(0.0, 90.0).unwrap();
    poly.add_point(90.0, 0.0).unwrap();
    let first = poly.compute().unwrap();
    poly.clear();
    assert_eq!(poly.count(), 0);
    assert!(poly.current_point_deg().is_none());
    poly.add_point(0.0, 0.0).unwrap();
    poly.add_point(0.0, 90.0).unwrap();
    poly.add_point(90.0, 0.0).unwrap();
    let second = poly.compute().unwrap();
    assert_eq!(first.perimeter_m.to_bits(), second.perimeter_m.to_bits());
    assert_eq!(
        first.area_m2.unwrap().to_bits(),
        second.area_m2.unwrap().to_bits()
    );
}

#[test]
fn invalid_ellipsoids_and_polygon_inputs_return_typed_errors() {
    assert!(matches!(
        GeodesicEllipsoid::new(0.0, 0.0),
        Err(GeodesicError::InvalidInput {
            field: "equatorial_radius_m",
            ..
        })
    ));
    assert!(matches!(
        GeodesicEllipsoid::new(-1.0, 0.0),
        Err(GeodesicError::InvalidInput {
            field: "equatorial_radius_m",
            ..
        })
    ));
    assert!(matches!(
        GeodesicEllipsoid::new(f64::NAN, 0.0),
        Err(GeodesicError::InvalidInput {
            field: "equatorial_radius_m",
            ..
        })
    ));
    assert!(matches!(
        GeodesicEllipsoid::new(6_378_137.0, 1.0),
        Err(GeodesicError::InvalidInput {
            field: "flattening",
            ..
        })
    ));
    assert!(matches!(
        GeodesicEllipsoid::new(6_378_137.0, f64::INFINITY),
        Err(GeodesicError::InvalidInput {
            field: "flattening",
            ..
        })
    ));
    assert!(matches!(
        GeodesicEllipsoid::new(6_378_137.0, -1.0e200),
        Err(GeodesicError::InvalidInput {
            field: "flattening",
            ..
        })
    ));

    let mut poly = GeodesicPolygon::wgs84();
    assert!(poly.add_edge(45.0, 100.0).is_err());
    assert!(poly.test_edge(45.0, 100.0).is_err());
    assert!(poly.add_point(91.0, 0.0).is_err());
    assert!(poly.add_point(0.0, f64::NAN).is_err());
    assert_eq!(poly.count(), 0);

    poly.add_point(10.0, 20.0).unwrap();
    let before = poly;
    assert!(poly.add_point(-90.1, 0.0).is_err());
    assert!(poly.add_edge(f64::NAN, 100.0).is_err());
    assert!(poly.add_edge(45.0, f64::INFINITY).is_err());
    assert_eq!(poly, before);

    // First huge edge is finite; a second huge edge overflows perimeter and is rejected
    // without mutating the accumulator.
    poly.add_edge(45.0, f64::MAX).unwrap();
    let after_huge = poly;
    assert!(poly.add_edge(45.0, f64::MAX).is_err());
    assert_eq!(poly, after_huge);
}

#[test]
fn singular_ellipsoids_and_non_finite_geodesics_return_typed_errors() {
    // Extreme prolate flattenings where ep2 = e2 / (1 - f)^2 collapses to -1.0
    // (1 + ep2 == 0) or n = f / (2 - f) reaches -1.0, and extreme oblate flattenings
    // where (1 - f)^2 vanishes relative to 1.0, must be rejected.
    for flattening in [-1.0e9, -1.0e17, 1.0 - 1.0e-10, 1.0 - 1.0e-16] {
        assert!(matches!(
            GeodesicEllipsoid::new(6_378_137.0, flattening),
            Err(GeodesicError::InvalidInput {
                field: "flattening",
                ..
            })
        ));
    }

    // Direct solutions whose auxiliary arc or intermediates overflow must return Err,
    // never Ok containing NaN or infinity.
    let unit_sphere = GeodesicEllipsoid::sphere(1.0).unwrap();
    assert!(matches!(
        unit_sphere.direct(0.0, 0.0, 45.0, f64::MAX),
        Err(GeodesicError::InvalidInput { field: "s12_m", .. })
    ));

    let tiny_sphere = GeodesicEllipsoid::sphere(1.0e-100).unwrap();
    assert!(matches!(
        tiny_sphere.direct(0.0, 0.0, 45.0, 1.0e300),
        Err(GeodesicError::InvalidInput { field: "s12_m", .. })
    ));

    // A sphere large enough that a12_deg remains finite at s12 = f64::MAX still succeeds
    // with all output fields finite.
    let res = GeodesicEllipsoid::sphere(100.0)
        .unwrap()
        .direct(0.0, 0.0, 45.0, f64::MAX)
        .unwrap();
    assert!(
        res.lat2_deg.is_finite()
            && res.lon2_deg.is_finite()
            && res.azi2_deg.is_finite()
            && res.s12_m.is_finite()
            && res.a12_deg.is_finite()
            && res.m12_m.is_finite()
            && res.scale12.is_finite()
            && res.scale21.is_finite()
    );

    // Non-singular prolate ellipsoids keep all direct and inverse fields finite.
    let steep_prolate = GeodesicEllipsoid::new(6_378_137.0, -1.0e7).unwrap();
    let dir = steep_prolate.direct(0.0, 0.0, 0.0, 1000.0).unwrap();
    assert!(
        dir.lat2_deg.is_finite()
            && dir.lon2_deg.is_finite()
            && dir.azi2_deg.is_finite()
            && dir.a12_deg.is_finite()
            && dir.m12_m.is_finite()
            && dir.scale12.is_finite()
            && dir.scale21.is_finite()
    );
    let inv = steep_prolate.inverse(90.0, 0.0, 0.0, 0.0).unwrap();
    assert!(
        inv.s12_m.is_finite()
            && inv.azi1_deg.is_finite()
            && inv.azi2_deg.is_finite()
            && inv.a12_deg.is_finite()
            && inv.m12_m.is_finite()
            && inv.scale12.is_finite()
            && inv.scale21.is_finite()
    );
}
