#![cfg(sidereon_repo_tests)]

use sidereon_core::araim::ism::{ConstellationIsm, Ism, SatelliteIsm, SatelliteIsmModel};
use sidereon_core::araim::{
    araim, araim_detailed, araim_with_algorithm, enumerate_fault_modes, reliability_araim,
    reliability_design, wtest_noncentrality, wtest_noncentrality_components, AraimAlgorithm,
    AraimError, AraimGeometry, AraimResult, AraimRow, FaultModeStatus, IntegrityAllocation,
    ProtectionModel, RangeReliabilityRow, ReliabilityOptions,
};
use sidereon_core::dop::LineOfSight;
use sidereon_core::frame::Wgs84Geodetic;
use sidereon_core::quality::QualityError;
use sidereon_core::{GnssSatelliteId, GnssSystem};

const FIXTURE: &str = include_str!("fixtures/araim_oracles.json");
const ADD_MATRIX: &str = include_str!("fixtures/araim_add_matrix.json");
const MAAST_MATRIX: &str = include_str!("fixtures/araim_maast_matrix.json");
const APP_D: [(GnssSystem, u8, [f64; 3], f64, f64); 10] = [
    (
        GnssSystem::Gps,
        1,
        [0.0225, 0.9951, -0.0966],
        3.8865,
        3.5740,
    ),
    (
        GnssSystem::Gps,
        2,
        [0.6750, -0.6900, -0.2612],
        1.4377,
        1.1252,
    ),
    (
        GnssSystem::Gps,
        3,
        [0.0723, -0.6601, -0.7477],
        0.8604,
        0.5479,
    ),
    (
        GnssSystem::Gps,
        4,
        [-0.9398, 0.2553, -0.2269],
        1.6383,
        1.3258,
    ),
    (
        GnssSystem::Gps,
        5,
        [-0.5907, -0.7539, -0.2877],
        1.3229,
        1.0104,
    ),
    (
        GnssSystem::Galileo,
        1,
        [-0.3236, -0.0354, -0.9455],
        0.8434,
        0.5309,
    ),
    (
        GnssSystem::Galileo,
        2,
        [-0.6748, 0.4356, -0.5957],
        0.8963,
        0.5838,
    ),
    (
        GnssSystem::Galileo,
        3,
        [0.0938, -0.7004, -0.7075],
        0.8669,
        0.5544,
    ),
    (
        GnssSystem::Galileo,
        4,
        [0.5571, 0.3088, -0.7709],
        0.8573,
        0.5448,
    ),
    (
        GnssSystem::Galileo,
        5,
        [0.6622, 0.6958, -0.2780],
        1.3616,
        1.0491,
    ),
];

#[test]
fn maast_reports_small_unenumerated_priors_directly() {
    let (geometry, ism) = four_satellite_geometry(1.0, libm::scalbn(1.0, -60));
    let result = araim(&geometry, &ism, &IntegrityAllocation::lpv_200()).unwrap();
    // Four independent priors p: 4p - 6p² + 4p³ - p⁴ rounds to 4p.
    assert_eq!(
        result.p_unmonitored.to_bits(),
        libm::scalbn(1.0, -58).to_bits()
    );
    assert_eq!(result.fault_modes.len(), 1);
}

#[test]
fn maast_scales_large_effective_sigmas() {
    let (geometry, ism) = four_satellite_geometry(1.0e200, 0.0);
    let result = araim(&geometry, &ism, &IntegrityAllocation::lpv_200()).unwrap();
    assert!(result.available);
    // MAAST 0.4 cannot evaluate this input. Its range variance sigma^2 = 1e400
    // overflows to infinity, so compute_subset_solutions forms W = diag(1/Inf)
    // = 0, drops every column of the zero normal matrix, and fails indexing the
    // empty gain. With that non-finite intermediate in the reference, the
    // default solves in relative weights (minimum sigma over each sigma,
    // squared) and scales sigmas without forming variances. These bits are a
    // regression lock on that path. The accuracy sigma is 15 ulp above
    // 1e200 * sqrt(Q_uu) = 0x6990001495ed36d4 from mpmath, because the gain
    // comes from rounded normal equations; MAAST's sigma = 1 result for this
    // geometry is 21 ulp above its exact value for the same reason. The
    // protection levels are upper endpoints of MAAST's ten-step bisection.
    let maast = find_maast_extreme("four_sat_sigma_1e200");
    for variance in maast["binary64"]["cint_m2"][0].as_array().unwrap() {
        assert_reference_bits(f64::INFINITY, variance, "MAAST variance");
    }
    assert!(maast["error"].as_str().unwrap().contains("out of bound"));
    let actual = [result.sigma_acc_v_m, result.vpl_m, result.hpl_m].map(f64::to_bits);
    assert_eq!(
        actual,
        [
            0x6990_0014_95ed_36e3,
            0x69b5_526e_32cf_68db,
            0x69ac_37fd_7177_6f26
        ],
        "{actual:#018x?}"
    );
}

#[test]
fn maast_uses_logarithmic_normal_tails_for_subnormal_phmi() {
    let (geometry, ism) = four_satellite_geometry(1.0, 0.0);
    let mut allocation = IntegrityAllocation::lpv_200();
    allocation.phmi_total = 1.0e-320;
    allocation.phmi_vert = 1.0e-320;
    allocation.phmi_hor = 0.0;
    allocation.pfa_vert = 0.0;
    allocation.pfa_hor = 0.0;
    allocation.p_threshold_unmonitored = 0.0;
    let result = araim(&geometry, &ism, &allocation).unwrap();
    assert!(result.available);
    let maast = find_maast_extreme("four_sat_phmi_1e-320");
    let bits = &maast["binary64"];
    assert_reference_bits(
        result.sigma_acc_v_m,
        &bits["sigma_acc_v_m"][0][0],
        "sigma_acc_v_m",
    );
    assert_reference_bits(result.emt_m, &bits["emt_m"][0][0], "emt_m");
    // MAAST's vertical level is defective here. Octave's erfcinv(1e-320) is
    // NaN: its Halley step multiplies erf(y) - (1 - x) = 0 by exp(y^2), which
    // overflows for y > sqrt(log(DBL_MAX)) = 26.64, and here y = 27.07. With
    // only the fault-free mode, compute_protection_level_v4
    // takes max(0, NaN) = 0 for the upper multiplier and NaN for the lower,
    // skips the bisection on the NaN bracket width, and returns the monitor
    // threshold eps.
    assert_reference_bits(f64::EPSILON, &bits["vpl_m"][0][0], "MAAST vpl_m");
    // The default takes Q^-1(PHMI / 2) from log(PHMI / 2) instead, so the
    // level is sigma_up * Q^-1(PHMI / 2) + eps. These bits are a regression
    // lock on that path. With mpmath's Q^-1(PHMI / 2) = 38.28722116682777866
    // and the MAAST-pinned sigma_up above, the correctly rounded level is
    // 0x405d4ebb81556bc2, one ulp higher.
    assert_eq!(
        result.vpl_m.to_bits(),
        0x405d_4ebb_8155_6bc1,
        "vpl_m: {:#018x}",
        result.vpl_m.to_bits()
    );
    // The horizontal allocation is zero, so no finite level bounds the
    // horizontal error at zero risk. MAAST's level is -norminv(0) = +Inf,
    // which is not a defect, and the default returns the same bits.
    assert_reference_bits(f64::INFINITY, &bits["hpl_m"][0][0], "MAAST hpl_m");
    assert_reference_bits(result.hpl_m, &bits["hpl_m"][0][0], "hpl_m");
}

fn four_satellite_geometry(sigma: f64, prior: f64) -> (AraimGeometry, Ism) {
    let system = GnssSystem::Gps;
    let geometry = AraimGeometry {
        rows: [
            [1.0, 0.0, 0.0],
            [0.6, 0.8, 0.0],
            [0.6, -0.8, 0.0],
            [0.6, 0.0, 0.8],
        ]
        .into_iter()
        .enumerate()
        .map(|(i, [x, y, z])| AraimRow {
            id: sat(system, i as u8 + 1),
            line_of_sight: LineOfSight::new(x, y, z),
            system,
            elevation_rad: libm::asin(x),
        })
        .collect(),
        receiver: Wgs84Geodetic::new(0.0, 0.0, 0.0).unwrap(),
        clock_systems: vec![system],
        ut1_degraded: None,
    };
    let ism = Ism::new(
        vec![ConstellationIsm::new(
            system,
            0.0,
            SatelliteIsmModel::new_with_effective_sigmas(1.0, 1.0, 0.0, prior, sigma, sigma),
        )],
        vec![],
    );
    (geometry, ism)
}

#[test]
fn appendix_d_v3_0_matches_public_protection_levels_and_add_equations() {
    let fixture: serde_json::Value = serde_json::from_str(FIXTURE).expect("valid fixture");
    let geometry = app_d_geometry(false);
    let ism = app_d_ism(1.0e-4);
    let allocation = IntegrityAllocation::lpv_200();
    let result = araim(&geometry, &ism, &allocation).expect("Appendix D solve");
    let oracle = &fixture["appendix_d_v3_0"];
    assert_eq!(
        result.fault_modes.len() - 1,
        oracle["mode_count"].as_u64().unwrap() as usize
    );
    let maast_case = find_fixture_case(MAAST_MATRIX, "appendix_d_v3_0");
    let maast = assert_maast_case_both_algorithms(&geometry, &ism, &allocation, &maast_case);
    assert_eq!(maast.result, result);
    // Appendix D prints each protection level to the nearest decimetre. The
    // same default solve is pinned to MAAST 0.4 bits just above.
    assert_close(
        result.vpl_m,
        oracle["published_pl_m"]["vertical"].as_f64().unwrap(),
        0.05,
    );
    assert_close(
        result.hpl_m,
        oracle["published_pl_m"]["horizontal"].as_f64().unwrap(),
        0.05,
    );
    let add =
        araim_with_algorithm(&geometry, &ism, &allocation, AraimAlgorithm::AddFirstPass).unwrap();
    assert_add_truth(&add, &oracle["add_reference"]);
}

#[test]
fn two_constellation_synthetic_control_agrees_with_add_roots() {
    let fixture: serde_json::Value = serde_json::from_str(FIXTURE).expect("valid fixture");
    let oracle = &fixture["edge_cases"]["synthetic_two_constellations"];
    let result = solve_add_case(
        oracle,
        22,
        2,
        1e-05,
        0.0001,
        0.75,
        &IntegrityAllocation::lpv_200(),
    );
    assert_eq!(result.fault_modes.len() - 1, 24);
    assert_add_truth(&result, oracle);
}

#[test]
fn maast_matrix_n06_c1_nominal() {
    compare_maast_matrix_case("n06_c1_nominal");
}

#[test]
fn maast_matrix_n12_c2_consolidation() {
    compare_maast_matrix_case("n12_c2_consolidation");
}

#[test]
fn maast_matrix_n10_c1_zero_probability() {
    compare_maast_matrix_case("n10_c1_zero_probability");
}

#[test]
fn maast_matrix_n12_c2_low_prior() {
    compare_maast_matrix_case("n12_c2_low_prior");
}

#[test]
fn maast_matrix_n18_c3_milestone3() {
    compare_maast_matrix_case("n18_c3_milestone3");
}

#[test]
fn maast_matrix_n24_c2_varied() {
    compare_maast_matrix_case("n24_c2_varied");
}

#[test]
fn maast_matrix_n30_c3_low_prior() {
    compare_maast_matrix_case("n30_c3_low_prior");
}

#[test]
fn maast_matrix_n12_c3_nmax3_under_default_lpv_200() {
    let case = find_fixture_case(MAAST_MATRIX, "n12_c3_nmax3");
    assert_eq!(case["max_fault_order"].as_u64().unwrap(), 3);
    assert!(case["unmonitorable_mode_count"].as_u64().unwrap() > 0);
    let (geometry, ism, allocation) = maast_case_inputs(&case);
    assert_eq!(allocation, IntegrityAllocation::lpv_200());
    let detailed = assert_maast_case(
        &geometry,
        &ism,
        &allocation,
        &case,
        AraimAlgorithm::MaastAutomatic,
    );
    let first_unmon = detailed
        .mode_statuses
        .iter()
        .position(|&s| s == FaultModeStatus::Unmonitorable)
        .expect("unmonitorable mode");
    let last_mon = detailed
        .mode_statuses
        .iter()
        .rposition(|&s| s == FaultModeStatus::Monitored)
        .expect("monitored mode");
    assert!(
        first_unmon < last_mon,
        "unmonitorable modes keep their enumeration order instead of sorting to the end"
    );
}

#[test]
fn maast_matrix_n12_c3_default_stops_at_order_two() {
    // MAAST enumerates n12_c3_nmax3 to order three. This record is MAAST's
    // run of the same inputs with no subset above two fault events, the
    // max_fault_order of lpv_200.
    let case = find_fixture_case(MAAST_MATRIX, "n12_c3_nmax2");
    assert_eq!(case["max_fault_order"].as_u64(), Some(2));
    let (geometry, ism, allocation) = maast_case_inputs(&case);
    assert_eq!(allocation, IntegrityAllocation::lpv_200());
    assert_maast_case(
        &geometry,
        &ism,
        &allocation,
        &case,
        AraimAlgorithm::default(),
    );
}

#[test]
fn maast_matrix_n08_c1_pass2_removal() {
    let case = find_fixture_case(MAAST_MATRIX, "n08_c1_pass2_removal");
    assert!(case["removed_mode_count"].as_u64().unwrap() > 0);
    let (geometry, ism, allocation) = maast_case_inputs(&case);
    let fit = assert_maast_case_both_algorithms(&geometry, &ism, &allocation, &case);
    assert!(fit
        .mode_statuses
        .contains(&FaultModeStatus::RemovedInAllocation));
    assert!(!fit.mode_statuses.contains(&FaultModeStatus::Unmonitorable));
    // All single and double faults were enumerated. Allocation removals
    // leave the reported mass at the computed tail for three or more faults.
    assert_eq!(fit.result.p_unmonitored.to_bits(), 0x3d9e_c7d2_5c67_a056);
}

#[test]
fn maast_matrix_n05_c1_rounded_no_fault() {
    let case = find_fixture_case(MAAST_MATRIX, "n05_c1_rounded_no_fault");
    let (geometry, ism, mut allocation) = maast_case_inputs(&case);
    assert_eq!(case["max_fault_order"].as_u64(), Some(0));
    allocation.phmi_total = allocation.phmi_vert + allocation.phmi_hor;
    allocation.max_fault_order = 0;
    let fit = assert_maast_case(
        &geometry,
        &ism,
        &allocation,
        &case,
        AraimAlgorithm::default(),
    );
    assert_reference_bits(0.0, &case["binary64"]["p_unmonitored"][0][0], "MAAST mass");
    // The complement of the five independent fault-free probabilities
    // rounds to 5 * 2^-55 when rounded only after forming the complement.
    assert_eq!(fit.result.p_unmonitored.to_bits(), 0x3ca4_0000_0000_0000);

    allocation.max_fault_order = 1;
    assert_eq!(araim(&geometry, &ism, &allocation).unwrap(), fit.result);
}

#[test]
fn constellation_fault_multi_event_modes_are_enumerated() {
    let fixture: serde_json::Value = serde_json::from_str(FIXTURE).expect("valid fixture");
    let oracle = &fixture["edge_cases"]["synthetic_fifteen_satellites_three_constellations"];
    let result = solve_add_case(
        oracle,
        15,
        3,
        1e-05,
        0.0001,
        0.75,
        &IntegrityAllocation::lpv_200(),
    );
    assert_eq!(result.fault_modes.len() - 1, 19);
    assert_add_truth(&result, oracle);
}

#[test]
fn unmonitored_mass_reduces_budget_instead_of_forcing_unavailability() {
    let fixture: serde_json::Value = serde_json::from_str(FIXTURE).expect("valid fixture");
    let oracle = &fixture["edge_cases"]["single_constellation_unmonitored_mass"];
    let mut allocation = IntegrityAllocation::lpv_200();
    allocation.p_threshold_unmonitored = 8.0e-8;
    let result = araim_with_algorithm(
        &app_d_geometry(true),
        &app_d_one_constellation_ism(9.0e-8),
        &allocation,
        AraimAlgorithm::AddFirstPass,
    )
    .unwrap();
    assert!(result.available);
    assert_add_truth(&result, oracle);
}

#[test]
fn first_order_selection_uses_exact_mode_probabilities() {
    let result = araim_with_algorithm(
        &app_d_geometry(true),
        &app_d_one_constellation_ism(1.0e-8),
        &IntegrityAllocation::lpv_200(),
        AraimAlgorithm::AddFirstPass,
    )
    .unwrap();
    assert_eq!(result.fault_modes.len() - 1, 10);
    let enumerated = enumerate_fault_modes(
        &app_d_geometry(true),
        &app_d_one_constellation_ism(1.0e-8),
        &IntegrityAllocation::lpv_200(),
    )
    .unwrap();
    assert_eq!(result.fault_modes[0].prior, enumerated[0].prior);
    let fixture: serde_json::Value = serde_json::from_str(FIXTURE).expect("valid fixture");
    let oracle = &fixture["edge_cases"]["unobservable_constellation"];
    assert_add_truth(&result, oracle);
    let truth = &fixture["edge_cases"]["low_constellation_prior"];
    assert_close(
        result.p_unmonitored,
        truth["p_unmonitored"].as_f64().unwrap(),
        5.0e-14,
    );
    assert_close(
        result.fault_modes[1].prior,
        truth["first_order_satellite_prior"].as_f64().unwrap(),
        5.0e-15,
    );
    assert_eq!(result.emt_m.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn add_fault_mode_count_includes_only_observable_modes() {
    let fixture: serde_json::Value = serde_json::from_str(FIXTURE).expect("valid fixture");
    let oracle = &fixture["edge_cases"]["unobservable_constellation"];
    let result = araim_with_algorithm(
        &app_d_geometry(true),
        &app_d_one_constellation_ism(1.0e-8),
        &IntegrityAllocation::lpv_200(),
        AraimAlgorithm::AddFirstPass,
    )
    .unwrap();
    assert_add_truth(&result, oracle);
}

#[test]
fn rnp_horizontal_only_allocation_is_valid() {
    let allocation = IntegrityAllocation {
        phmi_total: 1e-7,
        phmi_vert: 0.0,
        phmi_hor: 1e-7,
        pfa_vert: 0.0,
        pfa_hor: 1e-6,
        p_threshold_unmonitored: 4e-8,
        p_emt: 1e-5,
        max_fault_order: 2,
    };
    // With no vertical allocation, the vertical level is MAAST's
    // -norminv(0) = +Inf, and availability rests on the horizontal level.
    for algorithm in [
        AraimAlgorithm::default(),
        AraimAlgorithm::MaastAutomatic,
        AraimAlgorithm::AddFirstPass,
    ] {
        let result = araim_with_algorithm(
            &app_d_geometry(false),
            &app_d_ism(1.0e-4),
            &allocation,
            algorithm,
        )
        .unwrap();
        assert!(result.available, "{algorithm:?}");
        assert!(result.hpl_m.is_finite(), "{algorithm:?}");
        assert_eq!(result.vpl_m, f64::INFINITY, "{algorithm:?}");
    }
    assert_eq!(
        araim(&app_d_geometry(false), &app_d_ism(1.0e-4), &allocation),
        araim_with_algorithm(
            &app_d_geometry(false),
            &app_d_ism(1.0e-4),
            &allocation,
            AraimAlgorithm::default()
        )
    );
}

#[test]
fn default_sigma_is_a_documented_local_model_not_add_appendix_a() {
    // At zenith the local variance is 0.3^2 + 0.3^2 = 0.18 m^2; ADD v3.0
    // Eq. (3), Eqs. (57)-(58) give 0.27847436379754925 m^2.
    #[allow(clippy::disallowed_methods)] // literal exponents
    let local = 0.3_f64.powi(2) + 0.3_f64.powi(2);
    assert_close(local, 0.18, 1.0e-15);
    assert!((local - 0.27847436379754925).abs() > 0.09);
}

#[test]
fn add_v3_0_sigma_constructor_matches_appendix_a_worked_values() {
    let fixture: serde_json::Value = serde_json::from_str(FIXTURE).expect("valid fixture");
    for case in fixture["sigma_model"].as_array().unwrap() {
        let elevation_deg = case["elevation_deg"].as_f64().unwrap();
        let model = SatelliteIsmModel::add_v3_0(
            GnssSystem::Gps,
            elevation_deg.to_radians(),
            0.75,
            0.5,
            0.5,
            1.0e-5,
        )
        .unwrap();
        #[allow(clippy::disallowed_methods)] // literal exponents
        let local = model.effective_sigma_int_m.unwrap().powi(2) - 0.75_f64.powi(2);
        assert_close(local, case["v3_0_variance_m2"].as_f64().unwrap(), 2.0e-15);
    }
}

#[test]
fn add_v3_0_uses_the_galileo_appendix_a_table() {
    let fixture: serde_json::Value = serde_json::from_str(FIXTURE).expect("valid fixture");
    let table = fixture["galileo_user_sigma_model"].as_array().unwrap();
    for case in table {
        assert_galileo_user_sigma(
            case["elevation_deg"].as_f64().unwrap(),
            case["user_sigma_m"].as_f64().unwrap(),
        );
    }
    for pair in table.windows(2) {
        let low_elevation = pair[0]["elevation_deg"].as_f64().unwrap();
        let high_elevation = pair[1]["elevation_deg"].as_f64().unwrap();
        let expected = 0.5
            * (pair[0]["user_sigma_m"].as_f64().unwrap()
                + pair[1]["user_sigma_m"].as_f64().unwrap());
        assert_galileo_user_sigma(0.5 * (low_elevation + high_elevation), expected);
    }
    for elevation in [f64::NAN, 0.0, 2.0_f64.to_radians(), 91.0_f64.to_radians()] {
        assert_eq!(
            SatelliteIsmModel::add_v3_0(GnssSystem::Galileo, elevation, 0.0, 0.0, 0.0, 1.0e-5),
            Err(AraimError::InvalidIsm)
        );
    }
    assert_eq!(
        SatelliteIsmModel::add_v3_0(
            GnssSystem::BeiDou,
            30.0_f64.to_radians(),
            0.75,
            0.5,
            0.5,
            1.0e-5,
        ),
        Err(AraimError::UnsupportedConstellation(GnssSystem::BeiDou))
    );
}

fn assert_galileo_user_sigma(elevation_deg: f64, expected: f64) {
    let elevation_rad = elevation_deg.to_radians();
    let model =
        SatelliteIsmModel::add_v3_0(GnssSystem::Galileo, elevation_rad, 0.0, 0.0, 0.0, 1.0e-5)
            .unwrap();
    #[allow(clippy::disallowed_methods)] // literal exponent
    let tropo = 0.12 * 1.001 / libm::sqrt(0.002001 + libm::sin(elevation_rad).powi(2));
    #[allow(clippy::disallowed_methods)] // literal exponents
    let recovered_user = (model.effective_sigma_int_m.unwrap().powi(2) - tropo.powi(2)).sqrt();
    let rounding_bound = 8.0 * f64::EPSILON * expected.abs().max(1.0);
    assert_close(recovered_user, expected, rounding_bound);
}

#[test]
fn large_marginal_priors_form_a_valid_probability_partition() {
    let geometry = synthetic_geometry(5, 1);
    let ism = synthetic_ism(1, 0.3, 0.0);
    let mut allocation = IntegrityAllocation::lpv_200();
    allocation.max_fault_order = 1;
    allocation.p_threshold_unmonitored = 0.0;
    let modes = enumerate_fault_modes(&geometry, &ism, &allocation).unwrap();
    assert_close(modes[0].prior, 0.16807, 1.0e-15);
    assert_close(modes[1].prior, 0.07203, 1.0e-15);
}

#[test]
fn negative_wtest_noncentrality_is_rejected() {
    assert_eq!(
        wtest_noncentrality_components(0.9, 0.9),
        Err(QualityError::InvalidReliabilityParameter)
    );
}

#[test]
fn unmonitored_threshold_must_be_below_phmi() {
    let mut allocation = IntegrityAllocation::lpv_200();
    allocation.p_threshold_unmonitored = 1.5e-7;
    assert_eq!(
        araim(&app_d_geometry(false), &app_d_ism(1e-4), &allocation),
        Err(AraimError::InvalidAllocation)
    );
}

#[test]
fn default_sigma_rejects_nonpositive_elevation_per_row() {
    for elevation in [0.0, (-10.0_f64).to_radians()] {
        let mut geometry = app_d_geometry(false);
        geometry.rows[0].elevation_rad = elevation;
        assert!(araim(&geometry, &app_d_ism(1e-4), &IntegrityAllocation::lpv_200()).is_err());
    }
}

#[test]
fn varied_prior_two_constellation_stop_test_matches_reference() {
    let fixture: serde_json::Value = serde_json::from_str(FIXTURE).expect("valid fixture");
    let oracle = &fixture["edge_cases"]["varied_prior_two_constellations"];
    let result = solve_add_case(
        oracle,
        24,
        2,
        1.2e-5,
        1e-4,
        0.75,
        &IntegrityAllocation::lpv_200(),
    );
    assert!(result.available);
    assert_add_truth(&result, oracle);
}

#[test]
fn reliability_matches_scipy_and_hand_derived_equal_weight_design() {
    let lambda = wtest_noncentrality(1.0e-3, 0.2).unwrap();
    let fixture: serde_json::Value = serde_json::from_str(FIXTURE).unwrap();
    assert_reference_bits(lambda, &fixture["reliability"]["lambda0_bits"], "lambda0");
    let rows = vec![
        RangeReliabilityRow {
            id: "a".into(),
            design_row: vec![1.0],
            sigma_m: 1.0,
        },
        RangeReliabilityRow {
            id: "b".into(),
            design_row: vec![1.0],
            sigma_m: 1.0,
        },
    ];
    let report = reliability_design(&rows, &ReliabilityOptions::default()).unwrap();
    for row in report.per_observation {
        assert_close(row.redundancy, 0.5, 1.0e-15);
        assert_close(row.mdb_m.unwrap(), (2.0 * lambda).sqrt(), 1.0e-14);
        assert_close(row.bias_to_noise.unwrap(), lambda.sqrt(), 1.0e-14);
    }
}

#[test]
fn reliability_noncentral_chi_square_fixture_covers_multiple_tail_allocations() {
    let fixture: serde_json::Value = serde_json::from_str(FIXTURE).expect("valid fixture");
    for case in fixture["reliability"]["noncentral_chi_square_cases"]
        .as_array()
        .unwrap()
    {
        let alpha = case["alpha"].as_f64().unwrap();
        let beta = case["beta"].as_f64().unwrap();
        let components = wtest_noncentrality_components(alpha, beta).unwrap();
        assert_reference_bits(components.delta0, &case["delta0_bits"], "delta0");
        assert_reference_bits(components.lambda0, &case["lambda0_bits"], "lambda0");
        let cdf = case["ncx2_cdf_df1"].as_f64().unwrap();
        let survival = case["ncx2_sf_df1"].as_f64().unwrap();
        assert_close(cdf + survival, 1.0, 2.0e-15);
        assert!(case["chi_square_critical"].as_f64().unwrap() > 0.0);
    }
}

#[test]
fn public_ism_constructors_and_protection_model_match_closed_forms() {
    let row = AraimRow {
        id: sat(GnssSystem::Gps, 1),
        line_of_sight: LineOfSight::new(1.0, 0.0, 0.0),
        system: GnssSystem::Gps,
        elevation_rad: core::f64::consts::FRAC_PI_2,
    };
    let default = Ism::new(
        vec![ConstellationIsm::new(
            GnssSystem::Gps,
            0.0,
            SatelliteIsmModel::new(0.75, 0.50, 0.25, 0.0),
        )],
        vec![],
    );
    #[allow(clippy::disallowed_methods)] // literal exponent
    assert_close(
        default.sigma_int_m(&row).unwrap(),
        libm::sqrt(0.75_f64.powi(2) + 0.18),
        1.0e-15,
    );
    #[allow(clippy::disallowed_methods)] // literal exponent
    assert_close(
        default.sigma_acc_m(&row).unwrap(),
        libm::sqrt(0.50_f64.powi(2) + 0.18),
        1.0e-15,
    );

    let direct = Ism::new(
        vec![ConstellationIsm::new(
            GnssSystem::Gps,
            0.0,
            SatelliteIsmModel::new_with_effective_sigmas(
                0.75,
                0.50,
                0.25,
                0.0,
                1.2345678901234567,
                0.9876543210123456,
            ),
        )],
        vec![SatelliteIsm::new_with_effective_sigmas(
            row.id,
            0.75,
            0.50,
            0.25,
            0.0,
            1.345678901234567,
            0.8765432101234567,
        )],
    );
    assert_eq!(direct.sigma_int_m(&row).unwrap(), 1.345678901234567);
    assert_eq!(direct.sigma_acc_m(&row).unwrap(), 0.8765432101234567);

    let allocation = IntegrityAllocation::lpv_200();
    assert_eq!(allocation.phmi_total, 1.0e-7);
    assert_eq!(allocation.phmi_vert, 9.8e-8);
    assert_eq!(allocation.phmi_hor, 2.0e-9);
    assert_eq!(allocation.pfa_vert, 3.9e-6);
    assert_eq!(allocation.pfa_hor, 9.0e-8);
    assert_eq!(allocation.p_threshold_unmonitored, 8.0e-8);
    assert_eq!(allocation.p_emt, 1.0e-5);
}

#[test]
fn reliability_araim_matches_the_same_hand_formed_design() {
    let geometry = synthetic_geometry(8, 1);
    let ism = synthetic_ism(1, 0.0, 0.0);
    let mut options = ReliabilityOptions::default();
    options.lambda0_override = Some(17.075);
    let araim_report = reliability_araim(&geometry, &ism, &options).unwrap();
    let design_rows: Vec<_> = geometry
        .rows
        .iter()
        .map(|row| RangeReliabilityRow {
            id: row.id.to_string(),
            design_row: vec![
                -row.line_of_sight.e_x,
                -row.line_of_sight.e_y,
                -row.line_of_sight.e_z,
                1.0,
            ],
            sigma_m: 1.4,
        })
        .collect();
    let design_report = reliability_design(&design_rows, &options).unwrap();
    assert_close(
        araim_report.summary.sum_redundancy,
        design_report.summary.sum_redundancy,
        2.0e-14,
    );
    for (actual, expected) in araim_report
        .per_observation
        .iter()
        .zip(&design_report.per_observation)
    {
        assert_close(actual.redundancy, expected.redundancy, 2.0e-14);
        assert_close(actual.mdb_m.unwrap(), expected.mdb_m.unwrap(), 2.0e-13);
        assert_close(
            actual.bias_to_noise.unwrap(),
            expected.bias_to_noise.unwrap(),
            2.0e-13,
        );
    }
}

#[test]
fn invalid_and_degenerate_inputs_are_typed_errors() {
    let mut too_few = synthetic_geometry(3, 1);
    assert_eq!(
        araim(
            &too_few,
            &synthetic_ism(1, 0.0, 0.0),
            &IntegrityAllocation::lpv_200()
        ),
        Err(AraimError::InsufficientGeometry)
    );
    too_few.rows[0].elevation_rad = f64::NAN;
    assert_eq!(
        araim(
            &too_few,
            &synthetic_ism(1, 0.0, 0.0),
            &IntegrityAllocation::lpv_200()
        ),
        Err(AraimError::InsufficientGeometry)
    );
    let mut singular = synthetic_geometry(6, 1);
    for row in &mut singular.rows {
        row.line_of_sight = LineOfSight::new(1.0, 0.0, 0.0);
    }
    assert_eq!(
        araim(
            &singular,
            &synthetic_ism(1, 0.0, 0.0),
            &IntegrityAllocation::lpv_200()
        ),
        Err(AraimError::InsufficientGeometry)
    );
    let bad_ism = Ism::new(
        vec![ConstellationIsm::new(
            GnssSystem::Gps,
            f64::INFINITY,
            SatelliteIsmModel::new(1.0, 1.0, 0.0, 0.0),
        )],
        vec![],
    );
    assert_eq!(
        araim(
            &synthetic_geometry(6, 1),
            &bad_ism,
            &IntegrityAllocation::lpv_200()
        ),
        Err(AraimError::InvalidIsm)
    );

    let mut infinite_geometry = synthetic_geometry(6, 1);
    infinite_geometry.rows[0].line_of_sight = LineOfSight::new(f64::INFINITY, 0.0, 0.0);
    assert_eq!(
        araim(
            &infinite_geometry,
            &synthetic_ism(1, 0.0, 0.0),
            &IntegrityAllocation::lpv_200()
        ),
        Err(AraimError::InsufficientGeometry)
    );
    let mut bad_allocation = IntegrityAllocation::lpv_200();
    bad_allocation.pfa_hor = f64::NAN;
    assert_eq!(
        araim(
            &synthetic_geometry(6, 1),
            &synthetic_ism(1, 0.0, 0.0),
            &bad_allocation
        ),
        Err(AraimError::InvalidAllocation)
    );
}

#[test]
fn singular_fault_subset_is_unmonitorable_without_invalidating_full_geometry() {
    let horizontal = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ];
    let mut rows: Vec<_> = horizontal
        .into_iter()
        .enumerate()
        .map(|(idx, los)| AraimRow {
            id: sat(GnssSystem::Gps, idx as u8 + 1),
            line_of_sight: LineOfSight::new(los[0], los[1], los[2]),
            system: GnssSystem::Gps,
            elevation_rad: 0.1,
        })
        .collect();
    rows.push(AraimRow {
        id: sat(GnssSystem::Gps, 5),
        line_of_sight: LineOfSight::new(0.0, 0.0, 1.0),
        system: GnssSystem::Gps,
        elevation_rad: core::f64::consts::FRAC_PI_2,
    });
    let geometry = AraimGeometry {
        rows,
        receiver: receiver(),
        clock_systems: vec![GnssSystem::Gps],
        ut1_degraded: None,
    };
    let mut allocation = IntegrityAllocation::lpv_200();
    allocation.p_threshold_unmonitored = 1.0e-12;
    let result = araim(&geometry, &synthetic_ism(1, 1.0e-9, 0.0), &allocation).unwrap();
    let unmonitorable = result
        .fault_modes
        .iter()
        .find(|mode| mode.excluded == vec![sat(GnssSystem::Gps, 5)])
        .expect("unmonitorable fault remains represented");
    assert!(!unmonitorable.monitorable);
    assert!(result.p_unmonitored >= 1.0e-9);
}

#[test]
fn public_enumeration_honors_the_unmonitored_threshold() {
    let geometry = synthetic_geometry(10, 1);
    let mut allocation = IntegrityAllocation::lpv_200();
    allocation.max_fault_order = 2;
    let modes = enumerate_fault_modes(&geometry, &app_d_one_constellation_ism(1.0e-8), &allocation)
        .unwrap();
    assert_eq!(modes.len(), 11);
}

#[test]
fn selection_has_no_first_order_exemption() {
    let geometry = synthetic_geometry(10, 2);
    let modes = enumerate_fault_modes(
        &geometry,
        &synthetic_ism(2, 1.0e-9, 1.0e-4),
        &IntegrityAllocation::lpv_200(),
    )
    .unwrap();
    assert_eq!(modes.len(), 3);
}

#[test]
fn equal_probability_modes_follow_maast_stable_event_order() {
    let geometry = synthetic_geometry(6, 2);
    let mut allocation = IntegrityAllocation::lpv_200();
    allocation.max_fault_order = 1;
    allocation.p_threshold_unmonitored = 0.0;
    let modes =
        enumerate_fault_modes(&geometry, &synthetic_ism(2, 1.0e-5, 0.0), &allocation).unwrap();
    let actual: Vec<_> = modes
        .iter()
        .skip(1)
        .map(|mode| mode.excluded.as_slice())
        .collect();
    let expected: Vec<_> = geometry
        .rows
        .iter()
        .map(|row| core::slice::from_ref(&row.id))
        .collect();
    assert_eq!(actual, expected);
}

fn find_maast_extreme(name: &str) -> serde_json::Value {
    let document: serde_json::Value = serde_json::from_str(MAAST_MATRIX).expect("valid matrix");
    document["extremes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == name)
        .expect("named MAAST extreme")
        .clone()
}

fn find_fixture_case(fixture: &str, name: &str) -> serde_json::Value {
    let document: serde_json::Value = serde_json::from_str(fixture).expect("valid matrix");
    document["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == name)
        .expect("named matrix case")
        .clone()
}

fn maast_case_inputs(case: &serde_json::Value) -> (AraimGeometry, Ism, IntegrityAllocation) {
    let bits = &case["binary64"];
    let scalar = |key| reference_value(&bits[key][0][0]);
    let mut allocation = IntegrityAllocation::lpv_200();
    allocation.p_threshold_unmonitored = scalar("p_threshold_unmonitored");
    allocation.phmi_vert = scalar("phmi_vert");
    allocation.phmi_hor = scalar("phmi_hor");
    let inputs = serde_json::json!({
        "design_bits": bits["design_matrix"],
        "elevation_bits": bits["elevation_rad"][0],
        "sigma_i_bits": bits["sigma_int_m"][0],
        "sigma_a_bits": bits["sigma_acc_m"][0],
    });
    let n = case["n_sat"].as_u64().unwrap() as usize;
    let nc = case["n_const"].as_u64().unwrap() as usize;
    let (geometry, ism) = matrix_case_inputs(
        &inputs,
        n,
        nc,
        scalar("p_sat"),
        scalar("p_const"),
        scalar("bias_m"),
    );
    for (i, satellite) in ism.satellites.iter().enumerate() {
        for (sigma, variance) in [
            (satellite.effective_sigma_int_m.unwrap(), "cint_m2"),
            (satellite.effective_sigma_acc_m.unwrap(), "cacc_m2"),
        ] {
            assert_reference_bits(sigma * sigma, &bits[variance][0][i], variance);
        }
    }
    (geometry, ism, allocation)
}

fn assert_maast_case(
    geometry: &AraimGeometry,
    ism: &Ism,
    allocation: &IntegrityAllocation,
    case: &serde_json::Value,
    algorithm: AraimAlgorithm,
) -> sidereon_core::araim::AraimDetailedResult {
    let name = case["name"].as_str().unwrap();
    let bits = &case["binary64"];
    let detailed = araim_detailed(geometry, ism, allocation, algorithm).expect("MAAST solve");
    let result = &detailed.result;
    let expected_available = case["available"].as_bool().unwrap();
    assert_eq!(result.available, expected_available, "{name} available");
    assert_eq!(
        result.availability, expected_available,
        "{name} availability"
    );
    for (actual, key) in [
        (result.vpl_m, "vpl_m"),
        (result.hpl_m, "hpl_m"),
        (result.sigma_acc_v_m, "sigma_acc_v_m"),
        (result.emt_m, "emt_m"),
    ] {
        assert_reference_bits(actual, &bits[key][0][0], &format!("{name} {key}"));
    }
    assert_eq!(
        result.fault_modes.len(),
        case["enumerated_mode_count"].as_u64().unwrap() as usize,
        "{name} enumerated mode count"
    );
    assert_eq!(detailed.mode_statuses.len(), result.fault_modes.len());
    let unmonitorable_count = detailed
        .mode_statuses
        .iter()
        .filter(|&&status| status == FaultModeStatus::Unmonitorable)
        .count();
    assert_eq!(
        unmonitorable_count,
        case["unmonitorable_mode_count"].as_u64().unwrap() as usize,
        "{name} unmonitorable count"
    );
    let removed_count = detailed
        .mode_statuses
        .iter()
        .filter(|&&status| status == FaultModeStatus::RemovedInAllocation)
        .count();
    assert_eq!(
        removed_count,
        case["removed_mode_count"].as_u64().unwrap() as usize,
        "{name} removed count"
    );
    let p_sat = reference_value(&bits["p_sat"][0][0]);
    let p_const = reference_value(&bits["p_const"][0][0]);
    let n = case["n_sat"].as_u64().unwrap() as usize;
    let nc = case["n_const"].as_u64().unwrap() as usize;
    let expected_p0: f64 = std::iter::repeat_n(1.0 - p_sat, n).product::<f64>()
        * std::iter::repeat_n(1.0 - p_const, nc).product::<f64>();
    assert_eq!(
        result.fault_modes[0].prior.to_bits(),
        expected_p0.to_bits(),
        "{name} fault-free prior reports p0"
    );
    let modes: Vec<_> = result
        .fault_modes
        .iter()
        .zip(&detailed.mode_statuses)
        .filter_map(|(mode, &status)| (status == FaultModeStatus::Monitored).then_some(mode))
        .collect();
    assert_eq!(
        modes.len(),
        bits["excluded"].as_array().unwrap().len(),
        "{name} monitored mode count"
    );
    for (i, mode) in modes.into_iter().enumerate() {
        assert!(mode.monitorable, "{name} mode {i} monitorable");
        for (j, row) in geometry.rows.iter().enumerate() {
            let excluded =
                mode.excluded_constellation == Some(row.system) || mode.excluded.contains(&row.id);
            let mask = if excluded { 1.0 } else { 0.0 };
            assert_reference_bits(
                mask,
                &bits["excluded"][i][j],
                &format!("{name} mode {i} mask {j}"),
            );
        }
        if i > 0 {
            assert_reference_bits(
                mode.prior,
                &bits["mode_probability"][0][i],
                &format!("{name} mode {i} prior"),
            );
        }
        for (values, key) in [
            (mode.sigma_int_enu_m, "sigma_int_enu_m"),
            (mode.bias_enu_m, "bias_enu_m"),
            (mode.threshold_enu_m, "threshold_enu_m"),
        ] {
            for (axis, value) in values.into_iter().enumerate() {
                assert_reference_bits(
                    value,
                    &bits[key][i][axis],
                    &format!("{name} mode {i} {key} axis {axis}"),
                );
            }
        }
    }
    detailed
}

fn compare_maast_matrix_case(name: &str) {
    let add_case = find_fixture_case(ADD_MATRIX, name);
    let add = &add_case["add_reference"];
    let mut allocation = IntegrityAllocation::lpv_200();
    allocation.max_fault_order = add_case["max_fault_order"].as_u64().unwrap() as usize;
    allocation.p_threshold_unmonitored = add_case["p_threshold_unmonitored"].as_f64().unwrap();
    let (geometry, ism) = matrix_case_inputs(
        add,
        add_case["n_sat"].as_u64().unwrap() as usize,
        add_case["n_const"].as_u64().unwrap() as usize,
        add_case["p_sat"].as_f64().unwrap(),
        add_case["p_const"].as_f64().unwrap(),
        add_case["bias_m"].as_f64().unwrap(),
    );
    let result = araim_with_algorithm(&geometry, &ism, &allocation, AraimAlgorithm::AddFirstPass)
        .expect("ADD solve");
    assert_add_truth(&result, add);

    let case = find_fixture_case(MAAST_MATRIX, name);
    let (geometry, ism, allocation) = maast_case_inputs(&case);
    assert_maast_case_both_algorithms(&geometry, &ism, &allocation, &case);
}

/// Asserts MAAST's bits for both the default algorithm and the automatic
/// fault-order selection. The case's MAAST fault order must be within the
/// allocation's `max_fault_order`, so the default enumerates the same modes.
fn assert_maast_case_both_algorithms(
    geometry: &AraimGeometry,
    ism: &Ism,
    allocation: &IntegrityAllocation,
    case: &serde_json::Value,
) -> sidereon_core::araim::AraimDetailedResult {
    assert!(case["max_fault_order"].as_u64().unwrap() <= allocation.max_fault_order as u64);
    let automatic = assert_maast_case(
        geometry,
        ism,
        allocation,
        case,
        AraimAlgorithm::MaastAutomatic,
    );
    let default = assert_maast_case(geometry, ism, allocation, case, AraimAlgorithm::default());
    assert_eq!(default, automatic, "{}", case["name"]);
    default
}

fn assert_add_truth(result: &AraimResult, oracle: &serde_json::Value) {
    assert!(result.available);
    let count = oracle["mode_count"].as_u64().unwrap() as usize;
    let n = oracle["design_bits"].as_array().unwrap().len();
    let design = oracle["design_bits"].as_array().unwrap();
    let nc = design[0].as_array().unwrap().len() - 3;
    let systems = [GnssSystem::Gps, GnssSystem::Galileo, GnssSystem::BeiDou];
    let mut prns = [0_u8; 3];
    let ids: Vec<_> = design
        .iter()
        .map(|row| {
            let clock = (0..nc)
                .find(|&j| reference_value(&row[3 + j]) == 1.0)
                .unwrap();
            prns[clock] += 1;
            (sat(systems[clock], prns[clock]), clock)
        })
        .collect();
    let probability_rel = (4 * (n + nc) + count) as f64 * f64::EPSILON;
    let mass_bound = probability_rel * decimal(&oracle["p_fault"]);
    let unmonitored = decimal(&oracle["p_unmonitored"]);
    assert_close(result.p_unmonitored, unmonitored, mass_bound);

    // Forming the normal equations, Cholesky inversion, and projecting the
    // gain use O(n) roundings per entry. The condition of the worst normal
    // matrix amplifies the backward error. Propagate it through the ENU
    // norms, bias, and separation of two gains, including cancellation.
    let matrix_rel =
        256.0 * n as f64 * f64::EPSILON * oracle["normal_condition_inf"].as_f64().unwrap();
    let metric_scale = oracle["sigma_int_enu_m"]
        .as_array()
        .unwrap()
        .iter()
        .chain(oracle["bias_enu_m"].as_array().unwrap())
        .chain(oracle["threshold_enu_m"].as_array().unwrap())
        .flat_map(|row| row.as_array().unwrap())
        .map(decimal)
        .fold(1.0_f64, f64::max);
    assert_close(
        result.emt_m,
        decimal(&oracle["emt_m"]),
        matrix_rel * metric_scale,
    );
    assert_close(
        result.sigma_acc_v_m,
        decimal(&oracle["sigma_acc_v_m"]),
        matrix_rel * metric_scale,
    );

    // The relative risk error includes both the priors and the PHMI budget
    // after subtraction. Each fixture supplies the local inverse risk slope.
    let budget = 9.8e-8 + 2.0e-9 - unmonitored;
    let risk_rel = mass_bound / budget + probability_rel;
    let coordinate_bound = |axis, key| {
        let root = decimal(&oracle[key]);
        let sensitivity = oracle["relative_risk_to_pl_m"][axis].as_f64().unwrap();
        matrix_rel * (2.0 * metric_scale + root)
            + 2.0 * risk_rel * sensitivity
            + 5e-15
            + 4.0 * f64::EPSILON * root
    };
    let vertical_bound = coordinate_bound(2, "vpl_root_m");
    let horizontal_bound = libm::hypot(
        coordinate_bound(0, "east_pl_root_m"),
        coordinate_bound(1, "north_pl_root_m"),
    );
    assert_close(result.vpl_m, decimal(&oracle["vpl_root_m"]), vertical_bound);
    assert_close(
        result.hpl_m,
        decimal(&oracle["hpl_root_m"]),
        horizontal_bound,
    );

    assert_eq!(result.fault_modes.len(), count);
    let mut monitored = 0;
    for (index, mode) in result.fault_modes.iter().enumerate() {
        let expected = &oracle["modes"][index];
        let constellations = expected["constellations"].as_array().unwrap();
        assert_eq!(
            mode.excluded_constellation,
            constellations
                .first()
                .map(|clock| systems[clock.as_u64().unwrap() as usize])
        );
        for (row, &(id, clock)) in ids.iter().enumerate() {
            let excluded =
                mode.excluded.contains(&id) || mode.excluded_constellation == Some(id.system);
            assert_eq!(
                excluded,
                expected["satellites"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|i| i.as_u64() == Some(row as u64))
                    || constellations
                        .iter()
                        .any(|i| i.as_u64() == Some(clock as u64)),
                "mode {index}, satellite {id}"
            );
        }
        let prior = decimal(&expected["prior"]);
        assert_close(mode.prior, prior, probability_rel * prior);
        assert_eq!(mode.monitorable, expected["monitorable"].as_bool().unwrap());
        if mode.monitorable {
            for axis in 0..3 {
                for (value, key) in [
                    (mode.sigma_int_enu_m[axis], "sigma_int_enu_m"),
                    (mode.bias_enu_m[axis], "bias_enu_m"),
                    (mode.threshold_enu_m[axis], "threshold_enu_m"),
                ] {
                    assert_close(
                        value,
                        decimal(&oracle[key][monitored][axis]),
                        matrix_rel * metric_scale,
                    );
                }
            }
            monitored += 1;
        }
    }
    assert_eq!(
        monitored,
        oracle["monitorable_mode_count"].as_u64().unwrap() as usize
    );
}

fn decimal(value: &serde_json::Value) -> f64 {
    value.as_str().unwrap().parse().unwrap()
}

fn solve_add_case(
    oracle: &serde_json::Value,
    n: usize,
    nc: usize,
    p_sat: f64,
    p_const: f64,
    bias: f64,
    allocation: &IntegrityAllocation,
) -> AraimResult {
    let (geometry, ism) = matrix_case_inputs(oracle, n, nc, p_sat, p_const, bias);
    araim_with_algorithm(&geometry, &ism, allocation, AraimAlgorithm::AddFirstPass)
        .expect("ADD solve")
}

fn matrix_case_inputs(
    oracle: &serde_json::Value,
    n: usize,
    nc: usize,
    p_sat: f64,
    p_const: f64,
    bias: f64,
) -> (AraimGeometry, Ism) {
    let mut geometry = synthetic_geometry(n, nc);
    let satellites: Vec<_> = geometry
        .rows
        .iter_mut()
        .enumerate()
        .map(|(i, row)| {
            let design = &oracle["design_bits"][i];
            row.line_of_sight = LineOfSight::new(
                -reference_value(&design[2]),
                -reference_value(&design[0]),
                -reference_value(&design[1]),
            );
            row.elevation_rad = reference_value(&oracle["elevation_bits"][i]);
            SatelliteIsm::new_with_effective_sigmas(
                row.id,
                0.75,
                0.5,
                bias,
                p_sat,
                reference_value(&oracle["sigma_i_bits"][i]),
                reference_value(&oracle["sigma_a_bits"][i]),
            )
        })
        .collect();
    let defaults = geometry
        .clock_systems
        .iter()
        .map(|&system| {
            ConstellationIsm::new(
                system,
                p_const,
                SatelliteIsmModel::new(0.75, 0.5, bias, p_sat),
            )
        })
        .collect();
    (geometry, Ism::new(defaults, satellites))
}

fn reference_value(value: &serde_json::Value) -> f64 {
    f64::from_bits(u64::from_str_radix(value.as_str().expect("binary64"), 16).unwrap())
}

fn assert_reference_bits(actual: f64, expected: &serde_json::Value, label: &str) {
    let expected = reference_value(expected);
    assert_eq!(
        actual.to_bits(),
        expected.to_bits(),
        "{label}: actual={actual:.17e} expected={expected:.17e}"
    );
}

fn app_d_geometry(one_constellation: bool) -> AraimGeometry {
    let rows = APP_D
        .iter()
        .enumerate()
        .map(|(idx, &(system, prn, los, _, _))| {
            let actual = if one_constellation {
                GnssSystem::Gps
            } else {
                system
            };
            AraimRow {
                id: sat(
                    actual,
                    if one_constellation {
                        idx as u8 + 1
                    } else {
                        prn
                    },
                ),
                // At latitude/longitude zero, ECEF [x,y,z] is ENU [up,east,north].
                // ADD G is minus receiver-to-satellite LOS.
                line_of_sight: LineOfSight::new(-los[2], -los[0], -los[1]),
                system: actual,
                elevation_rad: libm::asin(-los[2]),
            }
        })
        .collect();
    AraimGeometry {
        rows,
        receiver: receiver(),
        clock_systems: if one_constellation {
            vec![GnssSystem::Gps]
        } else {
            vec![GnssSystem::Gps, GnssSystem::Galileo]
        },
        ut1_degraded: None,
    }
}

fn app_d_ism(p_const: f64) -> Ism {
    let constellations = [GnssSystem::Gps, GnssSystem::Galileo]
        .into_iter()
        .map(|system| {
            ConstellationIsm::new(
                system,
                p_const,
                SatelliteIsmModel::new(1.0, 1.0, 0.5, 1.0e-5),
            )
        })
        .collect();
    let satellites = APP_D
        .iter()
        .map(|&(system, prn, _, cint, cacc)| {
            SatelliteIsm::new_with_effective_sigmas(
                sat(system, prn),
                0.75,
                0.5,
                0.5,
                1.0e-5,
                cint.sqrt(),
                cacc.sqrt(),
            )
        })
        .collect();
    Ism::new(constellations, satellites)
}

fn app_d_one_constellation_ism(p_const: f64) -> Ism {
    let satellites = APP_D
        .iter()
        .enumerate()
        .map(|(idx, &(_, _, _, cint, cacc))| {
            SatelliteIsm::new_with_effective_sigmas(
                sat(GnssSystem::Gps, idx as u8 + 1),
                0.75,
                0.5,
                0.5,
                1.0e-5,
                libm::sqrt(cint),
                libm::sqrt(cacc),
            )
        })
        .collect();
    Ism::new(
        vec![ConstellationIsm::new(
            GnssSystem::Gps,
            p_const,
            SatelliteIsmModel::new(0.75, 0.5, 0.5, 1.0e-5),
        )],
        satellites,
    )
}

fn synthetic_geometry(n: usize, constellations: usize) -> AraimGeometry {
    let systems = [GnssSystem::Gps, GnssSystem::Galileo, GnssSystem::BeiDou];
    let rows = (0..n)
        .map(|i| {
            let az = (137.50776 * i as f64).to_radians();
            let el = (15.0 + 60.0 * ((0.61803 * i as f64).fract())).to_radians();
            let system = systems[i % constellations];
            AraimRow {
                id: sat(system, (i / constellations + 1) as u8),
                // Synthetic ADD design is [-cos(el)sin(az), -cos(el)cos(az),
                // -sin(el)]. Convert minus that ENU row to ECEF at lat/lon 0.
                line_of_sight: LineOfSight::new(
                    libm::sin(el),
                    libm::cos(el) * libm::sin(az),
                    libm::cos(el) * libm::cos(az),
                ),
                system,
                elevation_rad: el,
            }
        })
        .collect();
    AraimGeometry {
        rows,
        receiver: receiver(),
        clock_systems: systems[..constellations].to_vec(),
        ut1_degraded: None,
    }
}

fn synthetic_ism(constellations: usize, p_sat: f64, p_const: f64) -> Ism {
    let systems = [GnssSystem::Gps, GnssSystem::Galileo, GnssSystem::BeiDou];
    Ism::new(
        systems[..constellations]
            .iter()
            .map(|&system| {
                ConstellationIsm::new(
                    system,
                    p_const,
                    SatelliteIsmModel::new_with_effective_sigmas(0.75, 0.5, 0.75, p_sat, 1.4, 1.1),
                )
            })
            .collect(),
        vec![],
    )
}

fn sat(system: GnssSystem, prn: u8) -> GnssSatelliteId {
    GnssSatelliteId::new(system, prn).unwrap()
}
fn receiver() -> Wgs84Geodetic {
    Wgs84Geodetic::new(0.0, 0.0, 0.0).unwrap()
}
fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "actual={actual:.17e} expected={expected:.17e} tolerance={tolerance:.3e}"
    );
}
