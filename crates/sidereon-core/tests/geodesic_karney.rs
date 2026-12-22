//! `geodtest_subset.dat` contains the first ten rows from each of the nine
//! categories of Charles F. F. Karney's WGS84 `GeodTest.dat`.
//! <https://sourceforge.net/projects/geographiclib/files/testdata/GeodTest.dat.gz/download>
//!
//! `geographiclib.bits` holds GeographicLib 2.2 output bits for those rows and
//! for edge cases, written by `fixtures-generators/generate_geodesic.sh`.

#[path = "common/geographiclib.rs"]
mod geographiclib;

use geographiclib::{reference_cases, ReferenceCase};
use sidereon_core::constants::{DEG_TO_RAD, WGS84_A_M};
use sidereon_core::{
    geodesic_direct, geodesic_direct_detailed, geodesic_inverse, geodesic_inverse_detailed,
    GeodesicEllipsoid, GeodesicError,
};

const GEODTEST: &str = include_str!("fixtures/geodesic/geodtest_subset.dat");

fn table_cases() -> impl Iterator<Item = [f64; 10]> {
    GEODTEST.lines().map(|line| {
        let fields = line
            .split_whitespace()
            .map(|field| field.parse().expect("GeodTest decimal"))
            .collect::<Vec<_>>();
        fields.try_into().expect("GeodTest columns")
    })
}

fn assert_bits<const N: usize>(actual: [f64; N], expected: &[u64], case: &str) {
    assert_eq!(expected.len(), N, "{case} output count");
    for (index, (actual, &expected)) in actual.into_iter().zip(expected).enumerate() {
        assert!(
            f64::from_bits(expected).is_finite(),
            "{case} output {index}"
        );
        assert_eq!(
            actual.to_bits(),
            expected,
            "{case} output {index}: {actual:.17e} versus {:.17e}",
            f64::from_bits(expected),
        );
    }
}

fn check_direct(case: &ReferenceCase, [lat1, lon1, azi1, s12]: [f64; 4]) {
    let result = geodesic_direct_detailed(lat1, lon1, azi1, s12).unwrap();
    assert_bits(
        [
            result.lat2_deg,
            result.lon2_deg,
            result.azi2_deg,
            result.s12_m,
            result.a12_deg,
            result.m12_m,
            result.scale12,
            result.scale21,
        ],
        &case.expected,
        case.name,
    );
    let (lat2, lon2, azi2) = geodesic_direct(lat1, lon1, azi1, s12).unwrap();
    assert_bits([lat2, lon2, azi2], &case.expected[..3], case.name);
}

#[test]
fn geographiclib_direct_bits() {
    let mut cases = reference_cases("D");
    for [lat1, lon1, azi1, _, _, _, s12, _, _, _] in table_cases() {
        let case = cases.next().expect("direct table reference");
        assert_eq!(
            case.args.map(f64::to_bits),
            [lat1, lon1, azi1, s12].map(f64::to_bits)
        );
        check_direct(&case, case.args);
    }
    let mut edges = 0;
    for case in cases {
        check_direct(&case, case.args);
        edges += 1;
    }
    assert_eq!(edges, 17);
}

#[test]
fn geographiclib_inverse_bits() {
    let mut cases = reference_cases("I");
    for [lat1, lon1, _, lat2, lon2, _, _, _, _, _] in table_cases() {
        let case = cases.next().expect("inverse table reference");
        assert_eq!(
            case.args.map(f64::to_bits),
            [lat1, lon1, lat2, lon2].map(f64::to_bits)
        );
        check_inverse(&case);
    }
    let mut edges = 0;
    for case in cases {
        check_inverse(&case);
        edges += 1;
    }
    assert_eq!(edges, 35);
}

fn check_inverse(case: &ReferenceCase) {
    let [lat1, lon1, lat2, lon2] = case.args;
    let result = geodesic_inverse_detailed(lat1, lon1, lat2, lon2).unwrap();
    assert_bits(
        [
            result.s12_m,
            result.azi1_deg,
            result.azi2_deg,
            result.a12_deg,
            result.m12_m,
            result.scale12,
            result.scale21,
        ],
        &case.expected,
        case.name,
    );
    let (s12, azi1, azi2) = geodesic_inverse(lat1, lon1, lat2, lon2).unwrap();
    assert_bits([s12, azi1, azi2], &case.expected[..3], case.name);
}

#[test]
fn geographiclib_inverse_then_direct_bits() {
    let mut count = 0;
    for (inverse, direct) in reference_cases("I").zip(reference_cases("C")) {
        assert_eq!(inverse.name, direct.name);
        let [lat1, lon1, lat2, lon2] = inverse.args;
        let (s12, azi1, _) = geodesic_inverse(lat1, lon1, lat2, lon2).unwrap();
        let args = [lat1, lon1, azi1, s12];
        assert_eq!(args.map(f64::to_bits), direct.args.map(f64::to_bits));
        check_direct(&direct, args);
        count += 1;
    }
    assert_eq!(count, 90);
}

fn angle_error(actual: f64, expected: f64) -> f64 {
    libm::remainder(actual - expected, 360.0).abs()
}

fn close(actual: f64, expected: f64, tolerance: f64, row: usize, field: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "row {row} {field}: {actual:.17e} versus {expected:.17e} (limit {tolerance:.1e})",
    );
}

#[test]
fn direct_matches_published_geodtest() {
    // GeodTest.dat gives high-precision results for the printed decimal inputs.
    // geographiclib_direct_bits fixes the binary64 evaluation against GeographicLib 2.2.
    for (row, [lat1, lon1, azi1, lat2, lon2, azi2, s12, a12, m12, _]) in table_cases().enumerate() {
        let result = geodesic_direct_detailed(lat1, lon1, azi1, s12).unwrap();
        let north = (result.lat2_deg - lat2) * DEG_TO_RAD * WGS84_A_M;
        let east = angle_error(result.lon2_deg, lon2)
            * DEG_TO_RAD
            * WGS84_A_M
            * libm::cos(lat2 * DEG_TO_RAD);
        close(libm::hypot(north, east), 0.0, 1e-8, row, "endpoint (m)");
        // At nearly opposite poles the endpoint azimuth is sensitive to rounding.
        let azimuth_tolerance = if row / 10 == 4 { 1e-10 } else { 5e-13 };
        close(
            angle_error(result.azi2_deg, azi2),
            0.0,
            azimuth_tolerance,
            row,
            "azi2",
        );
        close(result.a12_deg, a12, 1e-13, row, "a12");
        close(result.m12_m, m12, 1e-8, row, "m12");
    }
}

#[test]
fn inverse_matches_published_geodtest() {
    // geographiclib_inverse_bits fixes the binary64 evaluation against GeographicLib 2.2.
    // Rounding the endpoint coordinates to binary64 can move the inverse azimuth.
    for (row, [lat1, lon1, azi1, lat2, lon2, azi2, s12, a12, m12, _]) in table_cases().enumerate() {
        let result = geodesic_inverse_detailed(lat1, lon1, lat2, lon2).unwrap();
        let azimuth_tolerance = match row / 10 {
            1 => 5e-12,    // Near antipodes
            2 => 1e-9,     // Short lines
            4 => 5e-11,    // Nearly opposite poles
            7 | 8 => 5e-5, // At or near a vertex
            _ => 5e-13,
        };
        close(result.s12_m, s12, 1e-8, row, "s12");
        close(
            angle_error(result.azi1_deg, azi1),
            0.0,
            azimuth_tolerance,
            row,
            "azi1",
        );
        close(
            angle_error(result.azi2_deg, azi2),
            0.0,
            azimuth_tolerance,
            row,
            "azi2",
        );
        // Near a vertex, the azimuth perturbation also affects the arc and reduced length.
        let (arc_tolerance, reduced_length_tolerance) = if row / 10 == 8 {
            (2e-11, 5e-6)
        } else {
            (1e-13, 1e-8)
        };
        close(result.a12_deg, a12, arc_tolerance, row, "a12");
        close(result.m12_m, m12, reduced_length_tolerance, row, "m12");
    }
}

/// The first input that is non-finite, or a latitude outside `[-90, 90]`.
fn rejected_input(fields: [&'static str; 4], args: [f64; 4]) -> GeodesicError {
    let (field, value) = fields
        .into_iter()
        .zip(args)
        .find(|&(field, value)| {
            !value.is_finite() || (field.starts_with("lat") && value.abs() > 90.0)
        })
        .expect("undefined input");
    let reason = if value.is_finite() {
        "must be in [-90, 90] degrees"
    } else {
        "must be finite"
    };
    GeodesicError::InvalidInput { field, reason }
}

fn assert_reference_undefined(case: &ReferenceCase, error: &GeodesicError) {
    let GeodesicError::InvalidInput { field, .. } = error;
    assert!(
        field.starts_with(case.name.split('-').next().expect("field prefix")),
        "{}: {error}",
        case.name
    );
    // Each call returns these three outputs together, so one NaN leaves the
    // result undefined.
    assert!(
        case.expected[..3]
            .iter()
            .any(|&bits| f64::from_bits(bits).is_nan()),
        "{} has a defined GeographicLib result",
        case.name
    );
}

#[test]
fn direct_rejects_inputs_where_geographiclib_returns_nan() {
    let mut count = 0;
    for case in reference_cases("DU") {
        let [lat1, lon1, azi1, s12] = case.args;
        let error = rejected_input(["lat1_deg", "lon1_deg", "azi1_deg", "s12_m"], case.args);
        assert_reference_undefined(&case, &error);
        assert_eq!(
            geodesic_direct_detailed(lat1, lon1, azi1, s12),
            Err(error),
            "{}",
            case.name
        );
        assert_eq!(
            geodesic_direct(lat1, lon1, azi1, s12),
            Err(error),
            "{}",
            case.name
        );
        count += 1;
    }
    assert_eq!(count, 11);
}

#[test]
fn inverse_rejects_inputs_where_geographiclib_returns_nan() {
    let mut count = 0;
    for case in reference_cases("IU") {
        let [lat1, lon1, lat2, lon2] = case.args;
        let error = rejected_input(["lat1_deg", "lon1_deg", "lat2_deg", "lon2_deg"], case.args);
        assert_reference_undefined(&case, &error);
        assert_eq!(
            geodesic_inverse_detailed(lat1, lon1, lat2, lon2),
            Err(error),
            "{}",
            case.name
        );
        assert_eq!(
            geodesic_inverse(lat1, lon1, lat2, lon2),
            Err(error),
            "{}",
            case.name
        );
        count += 1;
    }
    assert_eq!(count, 10);
}

/// Quarter of the perimeter of an ellipse, from the arithmetic-geometric mean.
fn ellipse_quadrant_m(a_m: f64, b_m: f64) -> f64 {
    let (mut a, mut b) = (a_m.max(b_m), a_m.min(b_m));
    let mut sum = a * a - 0.5 * (a * a - b * b);
    let mut weight = 1.0;
    while (a - b).abs() > 1e-15 * a {
        let c = 0.5 * (a - b);
        (a, b) = (0.5 * (a + b), (a * b).sqrt());
        sum -= weight * c * c;
        weight *= 2.0;
    }
    std::f64::consts::FRAC_PI_2 * sum / a
}

#[test]
fn meridian_quadrant_keeps_the_documented_accuracy() {
    for (flattening, documented_m) in [
        (0.0, 1e-8),
        (1.0 / 298.257_223_563, 1e-8),
        (0.05, 1e-8),
        (0.1, 9e-7),
        (0.2, 0.4e-3),
        (0.3, 12.5e-3),
        (0.5, 1.9),
        (0.8, 465.0),
        (0.95, 6.55e3),
        (-0.3, 1.55e-3),
        (-1.0, 3.75),
        (-4.0, 2.35e3),
    ] {
        let a_m = 6_378_137.0;
        let ellipsoid = GeodesicEllipsoid::new(a_m, flattening).unwrap();
        let quadrant = ellipsoid.inverse(0.0, 0.0, 90.0, 0.0).unwrap().s12_m;
        let error = (quadrant - ellipse_quadrant_m(a_m, a_m * (1.0 - flattening))).abs();
        assert!(error <= documented_m, "f = {flattening}: {error:e} m");
        assert!(
            documented_m <= 1e-8 || error > 0.8 * documented_m,
            "f = {flattening}: {error:e} m"
        );
    }
}
