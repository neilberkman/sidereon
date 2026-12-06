//! WGS84 boundary distances use GeographicLib 2.2 inverse results to known
//! points on the edge. Probability checks use Gaussian half-space formulas
//! and fixed angular quadrature.

#[path = "common/geographiclib.rs"]
mod geographiclib;

use geographiclib::reference_cases;
use sidereon_core::{
    containment, containment_probability, containment_probability_with_options, crossing,
    crossing_probability, distance_to_boundary, geodesic_direct, CrossingKind, Fence,
    GeofenceError, GeofencePositionEstimate, PositionUncertainty, ProbabilityHysteresis,
    ProbabilityMethod, ProbabilityOptions, Wgs84Geodetic,
};

fn geo(lat_deg: f64, lon_deg: f64) -> Wgs84Geodetic {
    Wgs84Geodetic::new(lat_deg.to_radians(), lon_deg.to_radians(), 0.0).expect("valid geodetic")
}

fn east_from(lat_deg: f64, lon_deg: f64, distance_m: f64) -> Wgs84Geodetic {
    let (lat2, lon2, _) =
        geodesic_direct(lat_deg, lon_deg, 90.0, distance_m).expect("direct geodesic");
    geo(lat2, lon2)
}

fn boundary_reference(name: &str) -> (Wgs84Geodetic, f64) {
    let case = reference_cases("I")
        .find(|case| case.name == name)
        .expect("GeographicLib boundary reference");
    let [lat, lon, _, _] = case.args;
    (geo(lat, lon), f64::from_bits(case.expected[0]))
}

fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "actual={actual} expected={expected} diff={}",
        (actual - expected).abs()
    );
}

fn normal_cdf(x: f64) -> f64 {
    0.5 * (1.0 + libm::erf(x * core::f64::consts::FRAC_1_SQRT_2))
}

#[test]
fn dateline_long_edge_contains_the_short_geodesic_polygon() {
    let fence = Fence::new([
        geo(-10.0, 170.0),
        geo(-10.0, -170.0),
        geo(10.0, -170.0),
        geo(10.0, 170.0),
    ])
    .expect("fence");

    assert!(containment(geo(0.0, 180.0), &fence).expect("dateline point"));
    assert!(!containment(geo(0.0, 0.0), &fence).expect("greenwich point"));
    assert!(!fence.planar_fast_path_applies(geo(0.0, 179.0)));

    let (point, expected) = boundary_reference("geofence-dateline");
    let signed = distance_to_boundary(point, &fence).expect("distance");
    // The equator meets the nearest meridian edge at right angles. The 64-step
    // search leaves less than 12 µm of that edge in the bracket before rounding.
    assert_close(signed, expected, 1e-4);
}

#[test]
fn boundary_distance_matches_meridian_at_equator() {
    let fence = Fence::new([
        geo(-1.0, -1.0),
        geo(-1.0, 1.0),
        geo(1.0, 1.0),
        geo(1.0, -1.0),
    ])
    .expect("fence");
    let (point, expected) = boundary_reference("geofence-equator");
    let signed = distance_to_boundary(point, &fence).expect("distance");
    // The same search leaves less than 2 µm of this shorter meridian edge.
    assert_close(signed, -expected, 1e-4);
}

#[test]
fn planar_fast_path_stays_inside_its_bound() {
    let fence = Fence::new([
        geo(44.999, -122.001),
        geo(44.999, -121.999),
        geo(45.001, -121.999),
        geo(45.001, -122.001),
    ])
    .expect("fence");
    let (point, expected) = boundary_reference("geofence-planar");
    assert!(fence.planar_fast_path_applies(point));
    let planar = fence
        .distance_to_boundary_planar_fast(point)
        .expect("planar distance")
        .expect("inside bound");
    let signed = distance_to_boundary(point, &fence).expect("distance");
    // The perpendicular foot lies 0.12 mm north of the same-latitude point,
    // which shortens the distance by 2e-10 m. The search bracket on the 222 m
    // edge is under 2 nm, and converting degrees to radians and back moves the
    // query point by under 2 nm. Every point lies within 300 m of the planar
    // anchor, where geodesic polar coordinates scale transverse lengths by at
    // most K r^2 / 6 < 4e-10 (Gaussian curvature K < 2.5e-14 m^-2 at 45°), or
    // 2e-8 m over this distance. The projected edges bow from their chords by
    // less than K r L^2 / 8 < 5e-8 m. 1 µm covers both paths.
    assert_close(signed, expected, 1e-6);
    assert_close(planar, expected, 1e-6);
}

#[test]
fn containment_probability_matches_circular_gaussian_half_space() {
    let fence = Fence::new([
        geo(-0.01, 0.0),
        geo(-0.01, 0.02),
        geo(0.01, 0.02),
        geo(0.01, 0.0),
    ])
    .expect("fence");
    let sigma_m = 20.0;
    let (point, expected_distance_m) = boundary_reference("geofence-half-space");
    let covariance = [
        [sigma_m * sigma_m, 0.0, 0.0],
        [0.0, sigma_m * sigma_m, 0.0],
        [0.0, 0.0, 0.0],
    ];
    let probability = containment_probability(
        point,
        PositionUncertainty::EnuCovarianceM2(covariance),
        &fence,
    )
    .expect("probability");
    // The search bracket is under 12 nm before rounding. Distance error
    // propagates through a CDF slope bounded by 0.02 per metre.
    let expected = normal_cdf(expected_distance_m / sigma_m);
    assert_close(probability, expected, 2.0e-9);

    let cep_m = sigma_m * libm::sqrt(2.0_f64 * libm::log(2.0));
    let from_cep = containment_probability(point, PositionUncertainty::CepRadiusM(cep_m), &fence)
        .expect("cep probability");
    // Allow rounding in the conversion between CEP and isotropic covariance.
    assert_close(from_cep, probability, 1.0e-12);
}

#[test]
fn quadrature_agrees_with_half_space_approximation_inside_bound() {
    let fence = Fence::new([
        geo(-0.02, 0.0),
        geo(-0.02, 0.04),
        geo(0.02, 0.04),
        geo(0.02, 0.0),
    ])
    .expect("fence");
    let point = east_from(0.0, 0.0, 25.0);
    let covariance = [[400.0, 0.0, 0.0], [0.0, 400.0, 0.0], [0.0, 0.0, 0.0]];
    let approximation = containment_probability_with_options(
        point,
        PositionUncertainty::EnuCovarianceM2(covariance),
        &fence,
        {
            let mut options = ProbabilityOptions::default();
            options.method = ProbabilityMethod::BoundaryNormal;
            options
        },
    )
    .expect("approximation");
    let quadrature = containment_probability_with_options(
        point,
        PositionUncertainty::EnuCovarianceM2(covariance),
        &fence,
        {
            let mut options = ProbabilityOptions::default();
            options.method = ProbabilityMethod::PlanarQuadrature;
            options
        },
    )
    .expect("quadrature");
    // The finite planar polygon and the half-space are different integration
    // domains, and fixed angular quadrature introduces discretization error.
    assert_close(quadrature, approximation, 0.02);
}

#[test]
fn probabilistic_crossing_does_not_chatter_below_confidence() {
    let fence = Fence::new([
        geo(-0.01, 0.0),
        geo(-0.01, 0.02),
        geo(0.01, 0.02),
        geo(0.01, 0.0),
    ])
    .expect("fence");
    let covariance = [[900.0, 0.0, 0.0], [0.0, 900.0, 0.0], [0.0, 0.0, 0.0]];
    let samples: Vec<_> = [-5.0, 5.0, -4.0, 4.0]
        .into_iter()
        .map(|offset_m| GeofencePositionEstimate {
            position: east_from(0.0, 0.0, offset_m),
            uncertainty: PositionUncertainty::EnuCovarianceM2(covariance),
        })
        .collect();
    let hysteresis = ProbabilityHysteresis::new(0.8, 0.8).expect("hysteresis");
    let events = crossing_probability(&samples, &fence, hysteresis).expect("events");
    assert!(events.is_empty());
}

#[test]
fn hysteresis_rejects_non_confident_thresholds() {
    assert!(ProbabilityHysteresis::new(0.5, 0.8).is_err());
    assert!(ProbabilityHysteresis::new(0.8, 0.5).is_err());
    assert!(ProbabilityHysteresis::new(0.49, 0.9).is_err());
}

#[test]
fn probabilistic_crossing_waits_for_confident_initial_state() {
    let fence = Fence::new([
        geo(-0.01, 0.0),
        geo(-0.01, 0.02),
        geo(0.01, 0.02),
        geo(0.01, 0.0),
    ])
    .expect("fence");
    let covariance = [[900.0, 0.0, 0.0], [0.0, 900.0, 0.0], [0.0, 0.0, 0.0]];
    let samples: Vec<_> = [3.0, -30.0, 30.0]
        .into_iter()
        .map(|offset_m| GeofencePositionEstimate {
            position: east_from(0.0, 0.0, offset_m),
            uncertainty: PositionUncertainty::EnuCovarianceM2(covariance),
        })
        .collect();
    let hysteresis = ProbabilityHysteresis::new(0.8, 0.8).expect("hysteresis");
    let events = crossing_probability(&samples, &fence, hysteresis).expect("events");
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].sample_index, 2);
    assert_eq!(events[0].kind, CrossingKind::Entered);
}

#[test]
fn planar_quadrature_boundary_edge_and_corner_probabilities() {
    let fence = Fence::new([
        geo(0.0, 0.0),
        geo(0.0, 0.02),
        geo(0.02, 0.02),
        geo(0.02, 0.0),
    ])
    .expect("fence");
    let sigma_m = 20.0;
    let covariance = [
        [sigma_m * sigma_m, 0.0, 0.0],
        [0.0, sigma_m * sigma_m, 0.0],
        [0.0, 0.0, 0.0],
    ];
    let mut options = ProbabilityOptions::default();
    options.method = ProbabilityMethod::PlanarQuadrature;
    let edge_probability = containment_probability_with_options(
        geo(0.01, 0.0),
        PositionUncertainty::EnuCovarianceM2(covariance),
        &fence,
        options,
    )
    .expect("edge probability");
    // The local plane and fixed angular quadrature approximate the Gaussian
    // half-plane and right-angle wedge masses to within 0.03 for this fence.
    assert_close(edge_probability, 0.5, 0.03);

    let corner_probability = containment_probability_with_options(
        geo(0.0, 0.0),
        PositionUncertainty::EnuCovarianceM2(covariance),
        &fence,
        options,
    )
    .expect("corner probability");
    assert_close(corner_probability, 0.25, 0.03);
}

#[test]
fn zero_uncertainty_boundary_probability_matches_containment() {
    let fence = Fence::new([
        geo(0.0, 0.0),
        geo(0.0, 0.02),
        geo(0.02, 0.02),
        geo(0.02, 0.0),
    ])
    .expect("fence");
    let point = geo(0.0, 0.0);
    assert!(containment(point, &fence).expect("containment"));

    let default_probability =
        containment_probability(point, PositionUncertainty::CepRadiusM(0.0), &fence)
            .expect("default probability");
    assert_eq!(default_probability.to_bits(), 1.0_f64.to_bits());

    let quadrature_probability = containment_probability_with_options(
        point,
        PositionUncertainty::CepRadiusM(0.0),
        &fence,
        {
            let mut options = ProbabilityOptions::default();
            options.method = ProbabilityMethod::PlanarQuadrature;
            options
        },
    )
    .expect("quadrature probability");
    assert_eq!(quadrature_probability.to_bits(), 1.0_f64.to_bits());
}

#[test]
fn dateline_equivalent_closing_vertex_is_removed() {
    let fence = Fence::new([
        geo(0.0, 180.0),
        geo(0.0, 179.9),
        geo(0.1, 179.9),
        geo(0.0, -180.0),
    ])
    .expect("fence");
    assert_eq!(fence.edge_count(), 3);
}

#[test]
fn ambiguous_hemisphere_fence_is_rejected() {
    let fence = Fence::new([
        geo(0.0, 0.0),
        geo(0.0, 90.0),
        geo(0.0, 180.0),
        geo(0.0, -90.0),
    ]);
    assert!(matches!(
        fence,
        Err(GeofenceError::InvalidInput {
            field: "vertices",
            reason: "interior orientation is ambiguous",
        })
    ));
}

#[test]
fn repeated_nonclosing_vertices_are_rejected() {
    let too_few_distinct =
        Fence::new([geo(0.0, 0.0), geo(0.0, 0.01), geo(0.0, 0.0), geo(0.0, 0.01)]);
    assert!(matches!(
        too_few_distinct,
        Err(GeofenceError::TooFewVertices)
    ));

    let repeated_with_three_distinct = Fence::new([
        geo(0.0, 0.0),
        geo(0.0, 0.01),
        geo(0.01, 0.01),
        geo(0.0, 0.01),
    ]);
    assert!(matches!(
        repeated_with_three_distinct,
        Err(GeofenceError::InvalidInput {
            field: "vertices",
            reason: "vertices must be distinct",
        })
    ));
}

#[test]
fn crossing_reports_boolean_entry_and_exit() {
    let fence = Fence::new([
        geo(-0.01, 0.0),
        geo(-0.01, 0.02),
        geo(0.01, 0.02),
        geo(0.01, 0.0),
    ])
    .expect("fence");
    let positions = [
        east_from(0.0, 0.0, -20.0),
        east_from(0.0, 0.0, 20.0),
        east_from(0.0, 0.0, -20.0),
    ];
    let events = crossing(&positions, &fence).expect("events");
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].kind, CrossingKind::Entered);
    assert_eq!(events[1].kind, CrossingKind::Left);
}

#[test]
fn degenerate_covariance_at_corner_is_not_overconfident() {
    let fence = Fence::new([
        geo(0.0, 0.0),
        geo(0.0, 0.01),
        geo(0.01, 0.01),
        geo(0.01, 0.0),
    ])
    .expect("fence");
    let covariance = [[100.0, 100.0, 0.0], [100.0, 100.0, 0.0], [0.0, 0.0, 0.0]];
    let probability = containment_probability(
        geo(0.0, 0.0),
        PositionUncertainty::EnuCovarianceM2(covariance),
        &fence,
    )
    .expect("probability");
    assert!(
        (0.45..=0.55).contains(&probability),
        "probability={probability}"
    );
}

#[test]
fn rank_one_ecef_covariance_survives_rotation_rounding() {
    let v = [1.0_f64, 2.0, 3.0];
    let cov_ecef = std::array::from_fn(|i| std::array::from_fn(|j| v[i] * v[j]));
    for idx in 0..20 {
        let lat_deg = -40.0 + 4.1 * idx as f64;
        let lon_deg = -100.0 + 9.3 * idx as f64;
        let position = geo(lat_deg, lon_deg);
        let fence = Fence::new([
            geo(lat_deg - 0.01, lon_deg - 0.01),
            geo(lat_deg - 0.01, lon_deg + 0.01),
            geo(lat_deg + 0.01, lon_deg + 0.01),
            geo(lat_deg + 0.01, lon_deg - 0.01),
        ])
        .expect("fence");
        let probability = containment_probability(
            position,
            PositionUncertainty::EcefCovarianceM2(cov_ecef),
            &fence,
        )
        .unwrap_or_else(|err| panic!("location ({lat_deg}, {lon_deg}) failed: {err:?}"));
        assert!(
            (0.999..=1.0).contains(&probability),
            "probability={probability}"
        );
    }
}

#[test]
fn position_covariance_from_geometry_and_rotation_survive_rounding() {
    let receiver = geo(45.0, 45.0);
    let fence = Fence::new([
        geo(44.0, 44.0),
        geo(44.0, 46.0),
        geo(46.0, 46.0),
        geo(46.0, 44.0),
    ])
    .expect("fence");
    let weights = [1.0_f64; 5];
    let mut positive_det_geometry_count = 0usize;
    let mut negative_det_geometry_count = 0usize;
    for k in 0..30 {
        let az0_deg = 10.0 + 11.3 * k as f64;
        for delta_deg in [1.0e-4, 1.0e-5, 1.0e-6, 1.0e-7, 1.0e-8] {
            let los = [
                (az0_deg, 20.0),
                (az0_deg, 50.0),
                (az0_deg, 80.0),
                (az0_deg + delta_deg, 50.0),
                (az0_deg + 180.0, 30.0),
            ]
            .map(|(az, el)| {
                sidereon_core::dop::line_of_sight_from_az_el_deg(az, el, receiver).unwrap()
            });
            let Ok(cov) = sidereon_core::dop::position_covariance_from_geometry_m2(
                &los, &weights, receiver, 1.0,
            ) else {
                continue;
            };
            let block = [
                [cov.enu_m2[0][0], cov.enu_m2[0][1]],
                [cov.enu_m2[1][0], cov.enu_m2[1][1]],
            ];
            let negative_det = sidereon_core::dop::error_ellipse_2x2_unit(block).is_err();
            if negative_det {
                negative_det_geometry_count += 1;
            } else if positive_det_geometry_count >= 4 {
                continue;
            } else {
                positive_det_geometry_count += 1;
            }
            let from_pos = containment_probability(
                receiver,
                PositionUncertainty::PositionCovariance(cov),
                &fence,
            )
            .unwrap_or_else(|err| panic!("geometry ({az0_deg}, {delta_deg}) failed: {err:?}"));
            let from_ecef = containment_probability(
                receiver,
                PositionUncertainty::EcefCovarianceM2(cov.ecef_m2),
                &fence,
            )
            .unwrap();
            assert_eq!(from_pos.to_bits(), from_ecef.to_bits());
            assert!((0.0..=1.0).contains(&from_pos));
        }
    }
    assert!(positive_det_geometry_count > 0);
    assert!(
        negative_det_geometry_count > 0,
        "geometry cases must exercise negative rotated determinants"
    );

    let v = [1.0_f64, 2.0, 3.0];
    let ecef_m2 = std::array::from_fn(|i| std::array::from_fn(|j| v[i] * v[j]));
    let mut negative_det_rotation_count = 0usize;
    for idx in 0..20 {
        let lat_deg = -40.0 + 4.1 * idx as f64;
        let lon_deg = -100.0 + 9.3 * idx as f64;
        let position = geo(lat_deg, lon_deg);
        let enu_m2 =
            sidereon_core::dop::rotate_covariance_ecef_to_enu_m2(ecef_m2, position).unwrap();
        let cov = sidereon_core::dop::PositionCovariance { ecef_m2, enu_m2 };
        let block = [[enu_m2[0][0], enu_m2[0][1]], [enu_m2[1][0], enu_m2[1][1]]];
        if sidereon_core::dop::error_ellipse_2x2_unit(block).is_err() {
            negative_det_rotation_count += 1;
        }
        let local_fence = Fence::new([
            geo(lat_deg - 0.01, lon_deg - 0.01),
            geo(lat_deg - 0.01, lon_deg + 0.01),
            geo(lat_deg + 0.01, lon_deg + 0.01),
            geo(lat_deg + 0.01, lon_deg - 0.01),
        ])
        .expect("fence");
        let from_pos = containment_probability(
            position,
            PositionUncertainty::PositionCovariance(cov),
            &local_fence,
        )
        .unwrap_or_else(|err| panic!("location ({lat_deg}, {lon_deg}) failed: {err:?}"));
        let from_ecef = containment_probability(
            position,
            PositionUncertainty::EcefCovarianceM2(ecef_m2),
            &local_fence,
        )
        .unwrap();
        assert_eq!(from_pos.to_bits(), from_ecef.to_bits());
        assert!((0.999..=1.0).contains(&from_pos));
    }
    assert!(
        negative_det_rotation_count > 0,
        "rotation sweep must exercise negative rotated determinants"
    );

    let indefinite = sidereon_core::dop::PositionCovariance {
        ecef_m2: [[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        enu_m2: [[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    };
    assert_eq!(
        containment_probability(
            receiver,
            PositionUncertainty::PositionCovariance(indefinite),
            &fence,
        ),
        Err(GeofenceError::ErrorMetrics(
            sidereon_core::ErrorMetricsError::NotPositiveSemidefinite
        ))
    );
}
