#![cfg(sidereon_repo_tests)]

use sidereon_core::araim::ism::{ConstellationIsm, Ism, SatelliteIsm, SatelliteIsmModel};
use sidereon_core::araim::{
    araim, araim_detailed, araim_with_algorithm, enumerate_fault_modes, reliability_araim,
    reliability_design, wtest_noncentrality, wtest_noncentrality_components, AraimAlgorithm,
    AraimError, AraimGeometry, AraimResult, AraimRow, FaultModeStatus, IntegrityAllocation,
    ProtectionModel, RangeReliabilityRow, ReliabilityOptions,
};
use sidereon_core::astro::math::special::normal_q;
use sidereon_core::dop::LineOfSight;
use sidereon_core::frame::Wgs84Geodetic;
use sidereon_core::quality::QualityError;
use sidereon_core::{GnssSatelliteId, GnssSystem};

const FIXTURE: &str = include_str!("fixtures/araim_oracles.json");
const ADD_MATRIX: &str = include_str!("fixtures/araim_add_matrix.json");

const APP_D_V3_0: [(GnssSystem, u8, [f64; 3], f64, f64); 10] = [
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

const APP_D_V3_1_CINT: [f64; 10] = [
    3.2899, 1.2792, 0.7901, 1.4430, 1.1847, 0.7737, 0.8233, 0.7962, 0.7871, 1.2166,
];
const APP_D_V3_1_CACC: [f64; 10] = [
    2.9774, 0.9667, 0.4776, 1.1305, 0.8722, 0.4612, 0.5108, 0.4837, 0.4746, 0.9041,
];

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
fn appendix_d_v3_1_matches_published_values_and_mpmath() {
    let fixture: serde_json::Value = serde_json::from_str(FIXTURE).expect("valid fixture");
    let geometry = app_d_geometry(false);
    let ism = app_d_v3_1_ism(1.0e-4);
    let allocation = IntegrityAllocation::lpv_200();
    let oracle = &fixture["appendix_d_v3_1"];

    for algorithm in [
        AraimAlgorithm::Conservative,
        AraimAlgorithm::MaastAutomatic,
        AraimAlgorithm::AddFirstPass,
    ] {
        let detailed = araim_detailed(&geometry, &ism, &allocation, algorithm)
            .expect("ADD v3.1 Appendix D solve");
        let result = &detailed.result;
        assert_eq!(
            result.fault_modes.len() - 1,
            oracle["mode_count"].as_u64().unwrap() as usize
        );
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
        assert_close(
            result.emt_m,
            oracle["published_pl_m"]["emt"].as_f64().unwrap(),
            5.0e-4,
        );
        assert_close(
            result.sigma_acc_v_m,
            oracle["published_pl_m"]["sigma_acc_v"].as_f64().unwrap(),
            5.0e-4,
        );
        assert_add_truth(
            result,
            &oracle["add_reference"],
            Some(&detailed.mode_statuses),
        );
    }
}

#[test]
fn appendix_d_v3_0_matches_published_values_and_mpmath() {
    let fixture: serde_json::Value = serde_json::from_str(FIXTURE).expect("valid fixture");
    let geometry = app_d_geometry(false);
    let ism = app_d_ism(1.0e-4);
    let allocation = IntegrityAllocation::lpv_200();
    let oracle = &fixture["appendix_d_v3_0"];

    for algorithm in [
        AraimAlgorithm::Conservative,
        AraimAlgorithm::MaastAutomatic,
        AraimAlgorithm::AddFirstPass,
    ] {
        let detailed = araim_detailed(&geometry, &ism, &allocation, algorithm)
            .expect("ADD v3.0 Appendix D solve");
        let result = &detailed.result;
        assert_eq!(
            result.fault_modes.len() - 1,
            oracle["mode_count"].as_u64().unwrap() as usize
        );
        assert_close(
            result.vpl_m,
            oracle["published_pl_m"]["vertical"].as_f64().unwrap(),
            0.05,
        );
        // ADD v3.0 prints HPL rounded to 0.1 m from a 0.05 m per-axis upper bound.
        assert_close(
            result.hpl_m,
            oracle["published_pl_m"]["horizontal"].as_f64().unwrap(),
            0.10,
        );
        assert_add_truth(
            result,
            &oracle["add_reference"],
            Some(&detailed.mode_statuses),
        );
    }
    assert_eq!(
        araim(&geometry, &ism, &allocation).unwrap(),
        araim_with_algorithm(&geometry, &ism, &allocation, AraimAlgorithm::Conservative).unwrap()
    );
}

#[test]
fn add_matrix_all_cases_match_60_digit_mpmath() {
    let document: serde_json::Value = serde_json::from_str(ADD_MATRIX).expect("valid matrix");
    let cases = document["cases"].as_array().expect("cases array");
    assert_eq!(cases.len(), 12);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let (geometry, ism, allocation) = matrix_case_from_json(case);

        let first_pass = araim_detailed(&geometry, &ism, &allocation, AraimAlgorithm::AddFirstPass)
            .unwrap_or_else(|e| panic!("{name} AddFirstPass failed: {e:?}"));
        assert_add_truth(
            &first_pass.result,
            &case["add_reference"],
            Some(&first_pass.mode_statuses),
        );

        let two_pass = araim_detailed(&geometry, &ism, &allocation, AraimAlgorithm::Conservative)
            .unwrap_or_else(|e| panic!("{name} Conservative failed: {e:?}"));
        assert_eq!(
            araim(&geometry, &ism, &allocation).unwrap(),
            two_pass.result,
            "{name} default must equal Conservative"
        );
        assert_add_truth(
            &two_pass.result,
            &case["two_pass_reference"],
            Some(&two_pass.mode_statuses),
        );

        if let Some(auto_ref) = case.get("automatic_reference") {
            let automatic =
                araim_detailed(&geometry, &ism, &allocation, AraimAlgorithm::MaastAutomatic)
                    .unwrap_or_else(|e| panic!("{name} automatic-order solve failed: {e:?}"));
            assert!(
                automatic.result.fault_modes.len() > two_pass.result.fault_modes.len(),
                "{name}: automatic order should enumerate beyond max_fault_order"
            );
            assert_add_truth(&automatic.result, auto_ref, Some(&automatic.mode_statuses));
        }
    }
}

#[test]
fn pass2_double_counting_removes_triple_counted_modes_and_tightens_vpl() {
    let document: serde_json::Value = serde_json::from_str(ADD_MATRIX).expect("valid matrix");
    for (name, expected_removed) in [
        ("n08_c1_pass2_removal", 1usize),
        ("n12_c2_consolidation", 4),
    ] {
        let case = find_matrix_case(&document, name);
        let (geometry, ism, allocation) = matrix_case_from_json(case);
        let first_pass =
            araim_detailed(&geometry, &ism, &allocation, AraimAlgorithm::AddFirstPass).unwrap();
        let two_pass =
            araim_detailed(&geometry, &ism, &allocation, AraimAlgorithm::Conservative).unwrap();

        let removed_count = two_pass
            .mode_statuses
            .iter()
            .filter(|&&st| st == FaultModeStatus::RemovedInAllocation)
            .count();
        assert_eq!(removed_count, expected_removed, "{name}");
        assert!(
            two_pass.result.vpl_m < first_pass.result.vpl_m,
            "{name}: Pass-2 removal should tighten VPL ({} vs {})",
            two_pass.result.vpl_m,
            first_pass.result.vpl_m
        );
        assert!(two_pass.result.p_unmonitored > first_pass.result.p_unmonitored);
        // Removed modes remain full-rank (`monitorable == true`) and preserve
        // their Pass-1 monitor thresholds.
        for (idx, (mode, &status)) in two_pass
            .result
            .fault_modes
            .iter()
            .zip(&two_pass.mode_statuses)
            .enumerate()
        {
            if status == FaultModeStatus::RemovedInAllocation {
                assert!(mode.monitorable);
                assert_eq!(
                    mode.threshold_enu_m, first_pass.result.fault_modes[idx].threshold_enu_m,
                    "{name} mode {idx}: RemovedInAllocation should preserve Pass-1 thresholds"
                );
                assert!(mode.threshold_enu_m[2] > 0.0);
            }
        }
    }
}

#[test]
fn protection_levels_satisfy_integrity_equation_to_tolerance() {
    let document: serde_json::Value = serde_json::from_str(ADD_MATRIX).expect("valid matrix");
    let check_names = [
        "appendix_d_v3_1",
        "appendix_d_v3_0",
        "n06_c1_nominal",
        "n12_c2_consolidation",
        "n10_c1_zero_probability",
        "n18_c3_milestone3",
        "n24_c2_varied",
        "n08_c1_pass2_removal",
        "n12_c3_order3_automatic",
        "n10_c2_rnp_horizontal_only",
    ];

    for name in check_names {
        let case = find_matrix_case(&document, name);
        let (geometry, ism, allocation) = matrix_case_from_json(case);

        for algorithm in [
            AraimAlgorithm::Conservative,
            AraimAlgorithm::MaastAutomatic,
            AraimAlgorithm::AddFirstPass,
        ] {
            let detailed = araim_detailed(&geometry, &ism, &allocation, algorithm).unwrap();
            let result = &detailed.result;
            assert!(result.available, "{name} {algorithm:?}");

            let phmi_budget = allocation.phmi_vert + allocation.phmi_hor;
            let scale = (phmi_budget - result.p_unmonitored) / phmi_budget;

            if allocation.phmi_vert > 0.0 {
                let target_v = allocation.phmi_vert * scale;
                let risk_at_vpl =
                    evaluate_integrity_lhs(result, &detailed.mode_statuses, 2, result.vpl_m);
                let step = 16.0 * f64::EPSILON * result.vpl_m.abs().max(1.0);
                let risk_below = evaluate_integrity_lhs(
                    result,
                    &detailed.mode_statuses,
                    2,
                    (result.vpl_m - step).max(0.0),
                );
                let risk_above =
                    evaluate_integrity_lhs(result, &detailed.mode_statuses, 2, result.vpl_m + step);
                match algorithm {
                    AraimAlgorithm::Conservative | AraimAlgorithm::MaastAutomatic => {
                        assert!(
                            risk_at_vpl <= target_v * (1.0 + 64.0 * f64::EPSILON),
                            "{name} {algorithm:?}: conservative VPL exceeded target: {risk_at_vpl:.17e} > {target_v:.17e}"
                        );
                        assert!(
                            risk_below >= target_v * (1.0 - 64.0 * f64::EPSILON),
                            "{name} {algorithm:?}: VPL not tight within 16 ULPs: {risk_below:.17e} < {target_v:.17e}"
                        );
                    }
                    AraimAlgorithm::AddFirstPass => {
                        assert!(
                            risk_below >= target_v * (1.0 - 64.0 * f64::EPSILON)
                                && risk_above <= target_v * (1.0 + 64.0 * f64::EPSILON),
                            "{name} AddFirstPass: VPL root not bracketed within tolerance"
                        );
                    }
                    _ => {}
                }
            } else {
                assert_eq!(result.vpl_m, f64::INFINITY);
            }

            if allocation.phmi_hor > 0.0 {
                let target_h = 0.5 * allocation.phmi_hor * scale;
                // Because HPL = sqrt(HPL_1^2 + HPL_2^2) >= max(HPL_1, HPL_2),
                // evaluating each horizontal axis at HPL must stay at or below target_h.
                let risk_e =
                    evaluate_integrity_lhs(result, &detailed.mode_statuses, 0, result.hpl_m);
                let risk_n =
                    evaluate_integrity_lhs(result, &detailed.mode_statuses, 1, result.hpl_m);
                assert!(
                    risk_e <= target_h * (1.0 + 64.0 * f64::EPSILON)
                        && risk_n <= target_h * (1.0 + 64.0 * f64::EPSILON),
                    "{name} {algorithm:?}: HPL horizontal risk exceeded axis target"
                );
            }
        }
    }
}

#[test]
fn protection_levels_are_invariant_to_satellite_order() {
    let document: serde_json::Value = serde_json::from_str(ADD_MATRIX).expect("valid matrix");
    let fixture: serde_json::Value = serde_json::from_str(FIXTURE).expect("valid fixture");

    // Build a set of geometries covering Appendix D v3.1, 3-constellation,
    // constellation consolidation + Pass-2 removal, Pass-2 removal, and
    // mid-tie stopping (`varied_prior_two_constellations`).
    let mut test_inputs: Vec<(&str, AraimGeometry, Ism, IntegrityAllocation)> = Vec::new();
    for name in [
        "appendix_d_v3_1",
        "n12_c2_consolidation",
        "n18_c3_milestone3",
        "n08_c1_pass2_removal",
    ] {
        let case = find_matrix_case(&document, name);
        let (g, i, a) = matrix_case_from_json(case);
        test_inputs.push((name, g, i, a));
    }
    let varied_oracle = &fixture["edge_cases"]["varied_prior_two_constellations"];
    let (vg, vi) = matrix_case_inputs(varied_oracle, 24, 2, 1.2e-5, 1e-4, 0.75);
    test_inputs.push((
        "varied_prior_mid_tie",
        vg,
        vi,
        IntegrityAllocation::lpv_200(),
    ));

    for (name, geometry, ism, allocation) in test_inputs {
        let permutations = [
            reverse_geometry_and_ism(&geometry, &ism),
            rotate_geometry_and_ism(&geometry, &ism, 3),
            shuffle_geometry_and_ism(&geometry, &ism, 0x9E37_79B9_7F4A_7C15),
        ];

        for algorithm in [
            AraimAlgorithm::Conservative,
            AraimAlgorithm::MaastAutomatic,
            AraimAlgorithm::AddFirstPass,
        ] {
            let baseline = araim_detailed(&geometry, &ism, &allocation, algorithm).unwrap();
            for (perm_idx, (perm_geom, perm_ism)) in permutations.iter().enumerate() {
                let permuted = araim_detailed(perm_geom, perm_ism, &allocation, algorithm).unwrap();
                assert_eq!(
                    permuted.mode_statuses, baseline.mode_statuses,
                    "{name} {algorithm:?} perm {perm_idx}: statuses changed"
                );
                assert_eq!(
                    permuted.result.fault_modes.len(),
                    baseline.result.fault_modes.len(),
                    "{name} {algorithm:?} perm {perm_idx}: mode count changed"
                );
                for (a, b) in permuted
                    .result
                    .fault_modes
                    .iter()
                    .zip(&baseline.result.fault_modes)
                {
                    assert_eq!(
                        a.excluded, b.excluded,
                        "{name} {algorithm:?} perm {perm_idx}"
                    );
                    assert_eq!(
                        a.excluded_constellation, b.excluded_constellation,
                        "{name} {algorithm:?} perm {perm_idx}"
                    );
                    assert_close(a.prior, b.prior, 1.0e-14 * b.prior.max(1.0e-30));
                }

                let rel_tol = 1.0e-11;
                assert_close(
                    permuted.result.vpl_m,
                    baseline.result.vpl_m,
                    rel_tol * baseline.result.vpl_m.abs().max(1.0),
                );
                assert_close(
                    permuted.result.hpl_m,
                    baseline.result.hpl_m,
                    rel_tol * baseline.result.hpl_m.abs().max(1.0),
                );
                assert_close(
                    permuted.result.emt_m,
                    baseline.result.emt_m,
                    rel_tol * baseline.result.emt_m.abs().max(1.0),
                );
                assert_close(
                    permuted.result.sigma_acc_v_m,
                    baseline.result.sigma_acc_v_m,
                    rel_tol * baseline.result.sigma_acc_v_m.abs().max(1.0),
                );
                assert_close(
                    permuted.result.sigma_acc_h_m,
                    baseline.result.sigma_acc_h_m,
                    rel_tol * baseline.result.sigma_acc_h_m.abs().max(1.0),
                );
                assert_close(
                    permuted.result.p_unmonitored,
                    baseline.result.p_unmonitored,
                    1.0e-14 * baseline.result.p_unmonitored.max(1.0e-30),
                );
            }
        }
    }
}

#[test]
fn protection_levels_grow_with_fault_probabilities() {
    let geometry = app_d_geometry(false);
    let allocation = IntegrityAllocation::lpv_200();

    // 1. Fine and wide p_sat sweep (keeping p_const = 1e-4).
    let p_sat_grid = [
        2.0e-6, 5.0e-6, 1.0e-5, 1.01e-5, 1.02e-5, 1.05e-5, 1.1e-5, 2.0e-5, 4.0e-5,
    ];
    for algorithm in [
        AraimAlgorithm::Conservative,
        AraimAlgorithm::MaastAutomatic,
        AraimAlgorithm::AddFirstPass,
    ] {
        let mut prev_vpl = 0.0_f64;
        let mut prev_hpl = 0.0_f64;
        for &p_sat in &p_sat_grid {
            let ism = app_d_v3_1_ism_with_priors(p_sat, 1.0e-4);
            let res = araim_with_algorithm(&geometry, &ism, &allocation, algorithm).unwrap();
            assert!(res.available);
            assert!(
                res.vpl_m > prev_vpl,
                "{algorithm:?} p_sat={p_sat}: VPL did not strictly grow ({} <= {})",
                res.vpl_m,
                prev_vpl
            );
            assert!(
                res.hpl_m > prev_hpl,
                "{algorithm:?} p_sat={p_sat}: HPL did not strictly grow ({} <= {})",
                res.hpl_m,
                prev_hpl
            );
            prev_vpl = res.vpl_m;
            prev_hpl = res.hpl_m;
        }
    }

    // 2. Wide p_const sweep (keeping p_sat = 1e-5; P_const^2 < 1e-7 so dual-constellation
    // unobservable pair mass stays below PHMI).
    let p_const_grid = [1.0e-6, 1.0e-5, 5.0e-5, 1.0e-4, 1.5e-4, 2.0e-4];
    for algorithm in [
        AraimAlgorithm::Conservative,
        AraimAlgorithm::MaastAutomatic,
        AraimAlgorithm::AddFirstPass,
    ] {
        let mut prev_vpl = 0.0_f64;
        let mut prev_hpl = 0.0_f64;
        for &p_const in &p_const_grid {
            let ism = app_d_v3_1_ism_with_priors(1.0e-5, p_const);
            let res = araim_with_algorithm(&geometry, &ism, &allocation, algorithm).unwrap();
            assert!(res.available);
            assert!(
                res.vpl_m > prev_vpl,
                "{algorithm:?} p_const={p_const}: VPL did not strictly grow ({} <= {})",
                res.vpl_m,
                prev_vpl
            );
            assert!(
                res.hpl_m > prev_hpl,
                "{algorithm:?} p_const={p_const}: HPL did not strictly grow ({} <= {})",
                res.hpl_m,
                prev_hpl
            );
            prev_vpl = res.vpl_m;
            prev_hpl = res.hpl_m;
        }
        // Once P_const^2 > PHMI (e.g. 5e-4 -> 2.5e-7 > 1e-7), the unobservable
        // dual-constellation fault exhausts the integrity budget.
        let exhausted = araim_with_algorithm(
            &geometry,
            &app_d_v3_1_ism_with_priors(1.0e-5, 5.0e-4),
            &allocation,
            algorithm,
        )
        .unwrap();
        assert!(!exhausted.available);
        assert_eq!(exhausted.vpl_m, f64::INFINITY);
        assert_eq!(exhausted.hpl_m, f64::INFINITY);
    }
}

#[test]
fn small_unenumerated_priors_avoid_one_minus_p0_cancellation() {
    let fixture: serde_json::Value = serde_json::from_str(FIXTURE).expect("valid fixture");
    let expected =
        decimal(&fixture["edge_cases"]["small_unenumerated_prior_2_neg55"]["p_unmonitored"]);
    let p_tiny = libm::scalbn(1.0, -55);
    let geometry = synthetic_geometry(5, 1);
    let ism = synthetic_ism(1, p_tiny, 0.0);
    let mut allocation = IntegrityAllocation::lpv_200();
    allocation.max_fault_order = 0;

    for algorithm in [AraimAlgorithm::Conservative, AraimAlgorithm::AddFirstPass] {
        let res = araim_with_algorithm(&geometry, &ism, &allocation, algorithm).unwrap();
        assert!(res.available);
        assert_eq!(res.fault_modes.len(), 1);
        assert_close(res.p_unmonitored, expected, 16.0 * f64::EPSILON * expected);
        assert!(res.p_unmonitored > 0.0);
    }
}

#[test]
fn boundary_effective_sigmas_scale_linearly() {
    let allocation = IntegrityAllocation {
        max_fault_order: 0,
        ..IntegrityAllocation::lpv_200()
    };
    let (base_geom, base_ism) = four_satellite_geometry(1.0, 0.0);
    let base = araim(&base_geom, &base_ism, &allocation).unwrap();

    for scale in [1.0e30, 1.0e-30] {
        let (geom, ism) = four_satellite_geometry(scale, 0.0);
        for algorithm in [
            AraimAlgorithm::Conservative,
            AraimAlgorithm::MaastAutomatic,
            AraimAlgorithm::AddFirstPass,
        ] {
            let res = araim_with_algorithm(&geom, &ism, &allocation, algorithm).unwrap();
            assert!(res.available, "scale={scale:e} {algorithm:?}");
            assert!(res.vpl_m.is_finite() && res.hpl_m.is_finite());
            assert_close(res.vpl_m, base.vpl_m * scale, 1.0e-13 * base.vpl_m * scale);
            assert_close(res.hpl_m, base.hpl_m * scale, 1.0e-13 * base.hpl_m * scale);
            assert_close(
                res.sigma_acc_v_m,
                base.sigma_acc_v_m * scale,
                1.0e-13 * base.sigma_acc_v_m * scale,
            );
            assert_close(
                res.sigma_acc_h_m,
                base.sigma_acc_h_m * scale,
                1.0e-13 * base.sigma_acc_h_m * scale,
            );
        }
    }
}

#[test]
fn min_range_phmi_1e_100_matches_mpmath() {
    let fixture: serde_json::Value = serde_json::from_str(FIXTURE).expect("valid fixture");
    let oracle = &fixture["edge_cases"]["four_sat_min_phmi_1e_100"];
    let expected_vpl = decimal(&oracle["vpl_m"]);
    let expected_hpl = decimal(&oracle["hpl_m"]);

    let (geometry, ism) = four_satellite_geometry(1.0, 0.0);
    let allocation = IntegrityAllocation {
        phmi_total: 2.0e-100,
        phmi_vert: 1.0e-100,
        phmi_hor: 1.0e-100,
        pfa_vert: 3.9e-6,
        pfa_hor: 9.0e-8,
        p_threshold_unmonitored: 0.0,
        p_emt: 1.0e-5,
        max_fault_order: 0,
    };

    for algorithm in [
        AraimAlgorithm::Conservative,
        AraimAlgorithm::MaastAutomatic,
        AraimAlgorithm::AddFirstPass,
    ] {
        let result = araim_with_algorithm(&geometry, &ism, &allocation, algorithm).unwrap();
        assert!(result.available, "{algorithm:?}");
        assert_close(result.vpl_m, expected_vpl, 1.0e-12 * expected_vpl);
        assert_close(result.hpl_m, expected_hpl, 1.0e-12 * expected_hpl);
    }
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
    assert_add_truth(&result, oracle, None);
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
    assert_add_truth(&result, oracle, None);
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
    assert_add_truth(&result, oracle, None);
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
    assert_add_truth(&result, oracle, None);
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
    assert_add_truth(&result, oracle, None);
}

#[test]
fn rnp_horizontal_only_and_vertical_only_allocations_are_valid() {
    let horizontal_only = IntegrityAllocation {
        phmi_total: 1e-7,
        phmi_vert: 0.0,
        phmi_hor: 1e-7,
        pfa_vert: 0.0,
        pfa_hor: 1e-6,
        p_threshold_unmonitored: 4e-8,
        p_emt: 1e-5,
        max_fault_order: 2,
    };
    // With zero vertical integrity allocation (ADD v3.1 Table 5 RNP), VPL is
    // +Inf and availability depends on the finite horizontal protection level.
    for algorithm in [
        AraimAlgorithm::default(),
        AraimAlgorithm::MaastAutomatic,
        AraimAlgorithm::AddFirstPass,
    ] {
        let result = araim_with_algorithm(
            &app_d_geometry(false),
            &app_d_ism(1.0e-4),
            &horizontal_only,
            algorithm,
        )
        .unwrap();
        assert!(result.available, "{algorithm:?}");
        assert!(result.hpl_m.is_finite(), "{algorithm:?}");
        assert_eq!(result.vpl_m, f64::INFINITY, "{algorithm:?}");
    }
    assert_eq!(
        araim(&app_d_geometry(false), &app_d_ism(1.0e-4), &horizontal_only),
        araim_with_algorithm(
            &app_d_geometry(false),
            &app_d_ism(1.0e-4),
            &horizontal_only,
            AraimAlgorithm::default()
        )
    );

    let vertical_only = IntegrityAllocation {
        phmi_total: 1e-7,
        phmi_vert: 1e-7,
        phmi_hor: 0.0,
        pfa_vert: 3.9e-6,
        pfa_hor: 0.0,
        p_threshold_unmonitored: 4e-8,
        p_emt: 1e-5,
        max_fault_order: 2,
    };
    for algorithm in [
        AraimAlgorithm::default(),
        AraimAlgorithm::MaastAutomatic,
        AraimAlgorithm::AddFirstPass,
    ] {
        let result = araim_with_algorithm(
            &app_d_geometry(false),
            &app_d_ism(1.0e-4),
            &vertical_only,
            algorithm,
        )
        .unwrap();
        assert!(result.available, "{algorithm:?}");
        assert!(result.vpl_m.is_finite(), "{algorithm:?}");
        assert_eq!(result.hpl_m, f64::INFINITY, "{algorithm:?}");
    }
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
    assert_add_truth(&result, oracle, None);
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
    let mut dup_sat = synthetic_geometry(6, 1);
    dup_sat.rows[1].id = dup_sat.rows[0].id;
    assert_eq!(
        araim(
            &dup_sat,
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
    let inverted_sigma_ism = Ism::new(
        vec![ConstellationIsm::new(
            GnssSystem::Gps,
            0.0,
            SatelliteIsmModel::new(0.5, 1.0, 0.0, 0.0),
        )],
        vec![],
    );
    assert_eq!(
        araim(
            &synthetic_geometry(6, 1),
            &inverted_sigma_ism,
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

    // Zero total PHMI or zero on both axes is rejected.
    let zero_phmi = IntegrityAllocation {
        phmi_total: 0.0,
        phmi_vert: 0.0,
        phmi_hor: 0.0,
        ..IntegrityAllocation::lpv_200()
    };
    assert_eq!(
        araim(
            &synthetic_geometry(6, 1),
            &synthetic_ism(1, 0.0, 0.0),
            &zero_phmi
        ),
        Err(AraimError::InvalidAllocation)
    );

    // Zero PFA on an active axis when fault modes are monitored is rejected.
    let zero_active_pfa = IntegrityAllocation {
        pfa_vert: 0.0,
        ..IntegrityAllocation::lpv_200()
    };
    assert_eq!(
        araim(
            &synthetic_geometry(6, 1),
            &synthetic_ism(1, 1.0e-5, 0.0),
            &zero_active_pfa
        ),
        Err(AraimError::InvalidAllocation)
    );

    // Effective sigma above 1e30 m returns InvalidIsm at entry.
    let (ovf_geom, ovf_ism) = four_satellite_geometry(1.0e308, 0.0);
    let ovf_alloc = IntegrityAllocation {
        max_fault_order: 0,
        ..IntegrityAllocation::lpv_200()
    };
    assert_eq!(
        araim(&ovf_geom, &ovf_ism, &ovf_alloc),
        Err(AraimError::InvalidIsm)
    );

    // Automatic order with a zero threshold asks for all 2^99 fault modes.
    let huge_alloc = IntegrityAllocation {
        p_threshold_unmonitored: 0.0,
        ..IntegrityAllocation::lpv_200()
    };
    assert_eq!(
        araim_with_algorithm(
            &synthetic_geometry(99, 1),
            &synthetic_ism(1, 0.25, 0.0),
            &huge_alloc,
            AraimAlgorithm::MaastAutomatic,
        ),
        Err(AraimError::NumericalFailure)
    );
}

#[test]
fn singular_and_tilted_coplanar_subsets_are_unmonitorable_without_invalidating_full_geometry() {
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
    for algorithm in [
        AraimAlgorithm::Conservative,
        AraimAlgorithm::MaastAutomatic,
        AraimAlgorithm::AddFirstPass,
    ] {
        let result = araim_with_algorithm(
            &geometry,
            &synthetic_ism(1, 1.0e-9, 0.0),
            &allocation,
            algorithm,
        )
        .unwrap();
        let unmonitorable = result
            .fault_modes
            .iter()
            .find(|mode| mode.excluded == vec![sat(GnssSystem::Gps, 5)])
            .expect("unmonitorable fault remains represented");
        assert!(!unmonitorable.monitorable);
        assert_eq!(unmonitorable.sigma_int_enu_m, [f64::INFINITY; 3]);
        assert_eq!(unmonitorable.bias_enu_m, [f64::INFINITY; 3]);
        assert_eq!(unmonitorable.threshold_enu_m, [f64::INFINITY; 3]);
        assert!(result.p_unmonitored >= 1.0e-9);
    }

    // Rotate the entire 5-satellite constellation by 37 degrees about [1, 1, 0]
    // so the 4 coplanar satellites are tilted and Cholesky can see a tiny rounding pivot.
    let angle = 37.0_f64.to_radians();
    let (s, c) = (libm::sin(angle), libm::cos(angle));
    let mut tilted_rows = Vec::new();
    for (idx, los) in horizontal.into_iter().enumerate() {
        let rx = los[0];
        let ry = c * los[1] - s * los[2];
        let rz = s * los[1] + c * los[2];
        tilted_rows.push(AraimRow {
            id: sat(GnssSystem::Gps, idx as u8 + 1),
            line_of_sight: LineOfSight::new(rx, ry, rz),
            system: GnssSystem::Gps,
            elevation_rad: 0.2,
        });
    }
    tilted_rows.push(AraimRow {
        id: sat(GnssSystem::Gps, 5),
        line_of_sight: LineOfSight::new(0.0, -s, c),
        system: GnssSystem::Gps,
        elevation_rad: 0.5,
    });
    let tilted = AraimGeometry {
        rows: tilted_rows,
        receiver: receiver(),
        clock_systems: vec![GnssSystem::Gps],
        ut1_degraded: None,
    };
    let tilted_res = araim(&tilted, &synthetic_ism(1, 1.0e-9, 0.0), &allocation).unwrap();
    let tilted_unmon = tilted_res
        .fault_modes
        .iter()
        .find(|mode| mode.excluded == vec![sat(GnssSystem::Gps, 5)])
        .expect("tilted coplanar subset mode");
    assert!(!tilted_unmon.monitorable);
    assert_eq!(tilted_unmon.sigma_int_enu_m, [f64::INFINITY; 3]);
    assert_eq!(tilted_unmon.bias_enu_m, [f64::INFINITY; 3]);
    assert_eq!(tilted_unmon.threshold_enu_m, [f64::INFINITY; 3]);
    assert!(tilted_res.p_unmonitored >= 1.0e-9);
}

#[test]
fn geometry_validation_rejects_non_unit_los_invalid_elevation_and_system_mismatch() {
    let base_geom = app_d_geometry(false);
    let ism = app_d_v3_1_ism(1.0e-4);
    let alloc = IntegrityAllocation::lpv_200();

    // 1. Non-unit line-of-sight vectors (scaled by 10x or zero norm).
    let mut scaled_geom = base_geom.clone();
    for row in &mut scaled_geom.rows {
        row.line_of_sight = LineOfSight::new(
            row.line_of_sight.e_x * 10.0,
            row.line_of_sight.e_y * 10.0,
            row.line_of_sight.e_z * 10.0,
        );
    }
    let mut zero_los_geom = base_geom.clone();
    zero_los_geom.rows[0].line_of_sight = LineOfSight::new(0.0, 0.0, 0.0);

    // 2. Out-of-range elevations above zenith or below nadir.
    let mut high_el_geom = base_geom.clone();
    high_el_geom.rows[0].elevation_rad = 10.0;
    let mut just_above_zenith = base_geom.clone();
    just_above_zenith.rows[0].elevation_rad = core::f64::consts::FRAC_PI_2 + 1.0e-3;
    let mut below_nadir = base_geom.clone();
    below_nadir.rows[0].elevation_rad = -2.0;

    // 3. Mismatched `row.id.system != row.system` (GPS satellite ID tagged as Galileo).
    let mut mismatch_geom = base_geom.clone();
    mismatch_geom.rows[5].id = sat(GnssSystem::Gps, 9);
    assert_ne!(
        mismatch_geom.rows[5].id.system,
        mismatch_geom.rows[5].system
    );

    for bad_geom in [
        &scaled_geom,
        &zero_los_geom,
        &high_el_geom,
        &just_above_zenith,
        &below_nadir,
        &mismatch_geom,
    ] {
        for algorithm in [
            AraimAlgorithm::Conservative,
            AraimAlgorithm::MaastAutomatic,
            AraimAlgorithm::AddFirstPass,
        ] {
            assert_eq!(
                araim_with_algorithm(bad_geom, &ism, &alloc, algorithm),
                Err(AraimError::InsufficientGeometry),
                "{algorithm:?}"
            );
        }
    }
    assert_eq!(
        enumerate_fault_modes(&mismatch_geom, &ism, &alloc),
        Err(AraimError::InsufficientGeometry)
    );
}

#[test]
fn allocation_zero_pfa_and_disabled_axis_validation() {
    let geometry = synthetic_geometry(6, 1);
    let ism_zero = synthetic_ism(1, 0.0, 0.0);
    let ism_nonzero = synthetic_ism(1, 1.0e-5, 0.0);

    // Fault-free allocations with zero pfa succeed across all algorithms.
    let ff_zero_pfa = IntegrityAllocation {
        pfa_vert: 0.0,
        pfa_hor: 0.0,
        max_fault_order: 0,
        ..IntegrityAllocation::lpv_200()
    };
    for algorithm in [
        AraimAlgorithm::Conservative,
        AraimAlgorithm::MaastAutomatic,
        AraimAlgorithm::AddFirstPass,
    ] {
        let res = araim_with_algorithm(&geometry, &ism_zero, &ff_zero_pfa, algorithm).unwrap();
        assert!(res.available, "{algorithm:?}");
        assert!(res.vpl_m.is_finite() && res.hpl_m.is_finite());
    }

    // Active axis with zero pfa fails once fault modes are monitored.
    let mon_zero_pfa_v = IntegrityAllocation {
        pfa_vert: 0.0,
        ..IntegrityAllocation::lpv_200()
    };
    let mon_zero_pfa_h = IntegrityAllocation {
        pfa_hor: 0.0,
        ..IntegrityAllocation::lpv_200()
    };
    // Disabled axis with nonzero pfa is rejected.
    let disabled_v_nonzero_pfa = IntegrityAllocation {
        phmi_vert: 0.0,
        phmi_hor: 1.0e-7,
        pfa_vert: 1.0e-6,
        pfa_hor: 1.0e-6,
        ..IntegrityAllocation::lpv_200()
    };
    let disabled_h_nonzero_pfa = IntegrityAllocation {
        phmi_vert: 1.0e-7,
        phmi_hor: 0.0,
        pfa_vert: 1.0e-6,
        pfa_hor: 1.0e-6,
        ..IntegrityAllocation::lpv_200()
    };
    // p_emt == 1.0 is outside [0, 1).
    let bad_p_emt = IntegrityAllocation {
        p_emt: 1.0,
        ..IntegrityAllocation::lpv_200()
    };
    // Both axis PHMI budgets zero is rejected even when phmi_total > 0 and pfa == 0.
    let zero_both_axes = IntegrityAllocation {
        phmi_total: 1.0e-7,
        phmi_vert: 0.0,
        phmi_hor: 0.0,
        pfa_vert: 0.0,
        pfa_hor: 0.0,
        ..IntegrityAllocation::lpv_200()
    };
    for invalid in [
        mon_zero_pfa_v,
        mon_zero_pfa_h,
        disabled_v_nonzero_pfa,
        disabled_h_nonzero_pfa,
        bad_p_emt,
        zero_both_axes,
    ] {
        for algorithm in [
            AraimAlgorithm::Conservative,
            AraimAlgorithm::MaastAutomatic,
            AraimAlgorithm::AddFirstPass,
        ] {
            assert_eq!(
                araim_with_algorithm(&geometry, &ism_nonzero, &invalid, algorithm),
                Err(AraimError::InvalidAllocation),
                "{algorithm:?}"
            );
        }
    }

    // Active axes with zero pfa and nonzero fault priors succeed when no fault
    // modes are monitored (either max_fault_order == 0 or total fault mass <= p_threshold_unmonitored).
    for algorithm in [AraimAlgorithm::Conservative, AraimAlgorithm::AddFirstPass] {
        // Total fault mass ~6e-5 exceeds phmi_budget = 1e-7 -> Ok(available = false), not InvalidAllocation.
        let res = araim_with_algorithm(&geometry, &ism_nonzero, &ff_zero_pfa, algorithm).unwrap();
        assert_eq!(res.fault_modes.len(), 1, "{algorithm:?}");
        assert!(
            !res.available && res.p_unmonitored > 5.0e-5,
            "{algorithm:?}"
        );

        // Total fault mass ~6e-8 fits within phmi_budget = 1e-7 -> Ok(available = true) with finite PLs.
        let ism_sub_budget = synthetic_ism(1, 1.0e-8, 0.0);
        let strict_thresh_ff = IntegrityAllocation {
            p_threshold_unmonitored: 1.0e-9,
            ..ff_zero_pfa
        };
        let res_avail =
            araim_with_algorithm(&geometry, &ism_sub_budget, &strict_thresh_ff, algorithm).unwrap();
        assert_eq!(res_avail.fault_modes.len(), 1, "{algorithm:?}");
        assert!(
            res_avail.available && res_avail.vpl_m.is_finite() && res_avail.hpl_m.is_finite(),
            "{algorithm:?}"
        );
    }
    let ism_tiny_prior = synthetic_ism(1, 1.0e-10, 0.0);
    let below_threshold_zero_pfa = IntegrityAllocation {
        pfa_vert: 0.0,
        pfa_hor: 0.0,
        p_threshold_unmonitored: 8.0e-8,
        ..IntegrityAllocation::lpv_200()
    };
    for algorithm in [
        AraimAlgorithm::Conservative,
        AraimAlgorithm::MaastAutomatic,
        AraimAlgorithm::AddFirstPass,
    ] {
        let res = araim_with_algorithm(
            &geometry,
            &ism_tiny_prior,
            &below_threshold_zero_pfa,
            algorithm,
        )
        .unwrap();
        assert_eq!(res.fault_modes.len(), 1, "{algorithm:?}");
        assert!(res.available && res.vpl_m.is_finite() && res.hpl_m.is_finite());
    }

    // enumerate_fault_modes validates p_threshold_unmonitored in [0, 1).
    for bad_thresh in [
        -1.0e-9,
        1.0,
        1.5,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        let bad_alloc = IntegrityAllocation {
            p_threshold_unmonitored: bad_thresh,
            ..IntegrityAllocation::lpv_200()
        };
        assert_eq!(
            enumerate_fault_modes(&geometry, &ism_nonzero, &bad_alloc),
            Err(AraimError::InvalidAllocation),
            "bad p_threshold_unmonitored={bad_thresh:?}"
        );
    }

    // p_emt == 0.0 is accepted and includes all monitored modes in EMT.
    let zero_p_emt = IntegrityAllocation {
        p_emt: 0.0,
        ..IntegrityAllocation::lpv_200()
    };
    let res = araim(&geometry, &ism_nonzero, &zero_p_emt).unwrap();
    assert!(res.available && res.emt_m > 0.0);
}

#[test]
fn widely_separated_priors_retain_small_modes_without_cancellation() {
    // Case 1: Single constellation with p_const = 0.01 and 5 satellites with p_sat = 1e-19.
    // All 5 satellite modes (~9.9e-20 each) exceed p_threshold_unmonitored = 1e-20 and
    // must not be swallowed when subtracting 0.01 from order_mass.
    let geom1 = synthetic_geometry(5, 1);
    let ism1 = Ism::new(
        vec![ConstellationIsm::new(
            GnssSystem::Gps,
            0.01,
            SatelliteIsmModel::new_with_effective_sigmas(0.75, 0.5, 0.5, 1.0e-19, 1.4, 1.1),
        )],
        vec![],
    );
    let alloc1 = IntegrityAllocation {
        phmi_total: 1.0e-19,
        phmi_vert: 9.8e-20,
        phmi_hor: 2.0e-21,
        pfa_vert: 3.9e-6,
        pfa_hor: 9.0e-8,
        p_threshold_unmonitored: 1.0e-20,
        p_emt: 1.0e-5,
        max_fault_order: 1,
    };
    // Because GPS single-satellite modes have combined mass 4.95e-19 <= 0.01 * 0.01,
    // ADD v3.1 Eq. (18) consolidates them into the GPS constellation mode (adding
    // their mass to its prior), which is unmonitorable on a 1-constellation geometry.
    // Putting the 1e-19 satellites in a second constellation with p_const = 0 prevents
    // consolidation and tests direct retention of all 5 satellite modes and exact p_unmonitored.
    let res1 = araim(&geom1, &ism1, &alloc1).unwrap();
    assert!(!res1.available);
    assert!(res1.p_unmonitored >= 0.01);

    let geom2 = synthetic_geometry(10, 2);
    let ism2 = Ism::new(
        vec![
            ConstellationIsm::new(
                GnssSystem::Gps,
                0.01,
                SatelliteIsmModel::new_with_effective_sigmas(0.75, 0.5, 0.5, 0.0, 1.4, 1.1),
            ),
            ConstellationIsm::new(
                GnssSystem::Galileo,
                0.0,
                SatelliteIsmModel::new_with_effective_sigmas(0.75, 0.5, 0.5, 1.0e-19, 1.4, 1.1),
            ),
        ],
        vec![],
    );
    let alloc2 = IntegrityAllocation {
        phmi_total: 1.0e-18,
        phmi_vert: 9.8e-19,
        phmi_hor: 2.0e-20,
        pfa_vert: 3.9e-6,
        pfa_hor: 9.0e-8,
        p_threshold_unmonitored: 1.0e-20,
        p_emt: 1.0e-5,
        max_fault_order: 1,
    };
    let modes2 = enumerate_fault_modes(&geom2, &ism2, &alloc2).unwrap();
    assert_eq!(
        modes2.len(),
        7,
        "fault-free + GPS const + all 5 Galileo sats"
    );
    let res2 = araim(&geom2, &ism2, &alloc2).unwrap();
    assert!(res2.available);
    assert_eq!(res2.fault_modes.len(), 7);
    // Exact order-2 mass is 5 * 0.01 * 1e-19 = 5e-21 (no cancellation).
    assert_close(res2.p_unmonitored, 5.0e-21, 1.0e-34);

    // Mid-tier cutoff after 3 of the 5 small satellite modes leaves 2 * 0.99e-19 + 5e-21 = 2.03e-19.
    let alloc2_mid = IntegrityAllocation {
        p_threshold_unmonitored: 2.5e-19,
        ..alloc2
    };
    let res2_mid = araim(&geom2, &ism2, &alloc2_mid).unwrap();
    assert_eq!(res2_mid.fault_modes.len(), 5);
    assert_close(res2_mid.p_unmonitored, 2.03e-19, 1.0e-32);

    // Order-2 cancellation check: two constellations (0.01 each -> pair prior ~1e-4)
    // plus 5 Galileo satellites (1e-19 each -> const+sat pair priors ~9.8e-22).
    let geom3 = synthetic_geometry(15, 3);
    let ism3 = Ism::new(
        vec![
            ConstellationIsm::new(
                GnssSystem::Gps,
                0.01,
                SatelliteIsmModel::new_with_effective_sigmas(0.75, 0.5, 0.5, 0.0, 1.4, 1.1),
            ),
            ConstellationIsm::new(
                GnssSystem::Galileo,
                0.01,
                SatelliteIsmModel::new_with_effective_sigmas(0.75, 0.5, 0.5, 0.0, 1.4, 1.1),
            ),
            ConstellationIsm::new(
                GnssSystem::BeiDou,
                0.0,
                SatelliteIsmModel::new_with_effective_sigmas(0.75, 0.5, 0.5, 1.0e-19, 1.4, 1.1),
            ),
        ],
        vec![],
    );
    let alloc3 = IntegrityAllocation {
        phmi_total: 1.0e-18,
        phmi_vert: 9.8e-19,
        phmi_hor: 2.0e-20,
        pfa_vert: 3.9e-6,
        pfa_hor: 9.0e-8,
        p_threshold_unmonitored: 1.0e-22,
        p_emt: 1.0e-5,
        max_fault_order: 2,
    };
    let res3 = araim(&geom3, &ism3, &alloc3).unwrap();
    // Order-1: 2 consts + 5 BeiDou sats (7 modes); Order-2: Gps+Gal + 10 const+sat pairs (11 modes)
    // before remaining order-2 (sat+sat ~ 1e-37) + order-3 (~5e-23) <= 1e-22.
    assert_eq!(res3.fault_modes.len(), 1 + 7 + 11);
    assert_close(res3.p_unmonitored, 5.0e-23, 1.0e-35);
}

#[test]
fn equal_probability_order3_tie_breaking_is_canonical_and_order_invariant() {
    // 7 GPS satellites with probabilities whose order-3 combinations (0, 1, 5)
    // and (0, 2, 4) have exact equal prior probabilities; direct log-odds
    // summation guarantees canonical lexicographic GNSS-identity order.
    let probs = [
        1.2415479030545906e-4,
        1.0384856163057355e-4,
        1.0384856163057355e-4,
        1.0384856163057355e-4,
        1.4292958052015171e-6,
        1.4292958052015171e-6,
        1.4292958052015171e-6,
    ];
    let geometry = synthetic_geometry(7, 1);
    let satellites: Vec<SatelliteIsm> = (0..7)
        .map(|i| {
            SatelliteIsm::new_with_effective_sigmas(
                sat(GnssSystem::Gps, (i + 1) as u8),
                0.75,
                0.5,
                0.5,
                probs[i],
                1.4,
                1.1,
            )
        })
        .collect();
    let ism = Ism::new(
        vec![ConstellationIsm::new(
            GnssSystem::Gps,
            0.0,
            SatelliteIsmModel::new_with_effective_sigmas(0.75, 0.5, 0.5, 0.0, 1.4, 1.1),
        )],
        satellites,
    );
    let full_order3_alloc = IntegrityAllocation {
        p_threshold_unmonitored: 0.0,
        max_fault_order: 3,
        ..IntegrityAllocation::lpv_200()
    };
    let modes = enumerate_fault_modes(&geometry, &ism, &full_order3_alloc).unwrap();
    let triple_015 = vec![
        sat(GnssSystem::Gps, 1),
        sat(GnssSystem::Gps, 2),
        sat(GnssSystem::Gps, 6),
    ];
    let triple_024 = vec![
        sat(GnssSystem::Gps, 1),
        sat(GnssSystem::Gps, 3),
        sat(GnssSystem::Gps, 5),
    ];
    let pos_015 = modes
        .iter()
        .position(|m| m.excluded == triple_015)
        .expect("(0,1,5) present");
    let pos_024 = modes
        .iter()
        .position(|m| m.excluded == triple_024)
        .expect("(0,2,4) present");
    assert!(
        pos_015 < pos_024,
        "canonical tie-breaking must emit (0,1,5) at {pos_015} before (0,2,4) at {pos_024}"
    );

    // Stopping mid-tier right after (0, 1, 5) selects (0, 1, 5) and excludes (0, 2, 4),
    // identically under row permutation.
    let exact_mass_after_015: f64 = modes[pos_015 + 1..].iter().map(|m| m.prior).sum();
    let mid_tier_alloc = IntegrityAllocation {
        p_threshold_unmonitored: exact_mass_after_015 + 1.0e-18,
        max_fault_order: 3,
        ..IntegrityAllocation::lpv_200()
    };
    let cut_modes = enumerate_fault_modes(&geometry, &ism, &mid_tier_alloc).unwrap();
    assert!(cut_modes.iter().any(|m| m.excluded == triple_015));
    assert!(!cut_modes.iter().any(|m| m.excluded == triple_024));

    let (rev_geom, rev_ism) = reverse_geometry_and_ism(&geometry, &ism);
    let rev_cut = enumerate_fault_modes(&rev_geom, &rev_ism, &mid_tier_alloc).unwrap();
    assert_eq!(cut_modes, rev_cut);
}

#[test]
fn near_exhausted_min_range_phmi_solves_accurately() {
    let (geometry, _) = four_satellite_geometry(1.0, 0.0);

    // Near-exhausted budgets with phmi_hor = 1e-100 (the lower edge of the
    // documented probability range), driving derived horizontal axis targets
    // below 1e-100 (~5.1e-106 and 1e-112).
    let cases = [
        (
            "lpv_near_exhausted",
            1.0e-7,
            9.8e-8,
            1.0e-100,
            9.7999e-8,
            9.9e-8,
            7.130_506_848_171_324,
            21.869_221_639_528_48,
        ),
        (
            "half_near_exhausted",
            0.5,
            0.5,
            1.0e-100,
            0.5 - libm::scalbn(1.0, -40),
            0.5 - libm::scalbn(1.0, -41),
            7.143_552_034_352_189,
            22.567_239_613_241_717,
        ),
    ];

    for (label, phmi_total, phmi_vert, phmi_hor, p_const, p_thres, exp_kv, exp_kh) in cases {
        let ism_unmon = Ism::new(
            vec![ConstellationIsm::new(
                GnssSystem::Gps,
                p_const,
                SatelliteIsmModel::new_with_effective_sigmas(1.0, 1.0, 0.0, 0.0, 1.0, 1.0),
            )],
            vec![],
        );
        let alloc = IntegrityAllocation {
            phmi_total,
            phmi_vert,
            phmi_hor,
            pfa_vert: 0.0,
            pfa_hor: 0.0,
            p_threshold_unmonitored: p_thres,
            p_emt: 1.0e-5,
            max_fault_order: 0,
        };
        for algorithm in [
            AraimAlgorithm::Conservative,
            AraimAlgorithm::MaastAutomatic,
            AraimAlgorithm::AddFirstPass,
        ] {
            let res = araim_with_algorithm(&geometry, &ism_unmon, &alloc, algorithm)
                .unwrap_or_else(|e| panic!("{label} {algorithm:?} failed: {e:?}"));
            assert!(res.available, "{label} {algorithm:?}");
            assert!(res.vpl_m.is_finite() && res.hpl_m.is_finite());
            let ff = &res.fault_modes[0];
            let k_v = res.vpl_m / ff.sigma_int_enu_m[2];
            let k_h = res.hpl_m / libm::hypot(ff.sigma_int_enu_m[0], ff.sigma_int_enu_m[1]);
            assert_close(k_v, exp_kv, 1.0e-9);
            assert_close(k_h, exp_kh, 1.0e-9);
        }
    }
}

#[test]
fn wide_bracket_in_range_constellation_converges_to_exact_vpl() {
    let geometry = app_d_geometry(false);
    let allocation = IntegrityAllocation::lpv_200();
    let ism = Ism::new(
        vec![
            ConstellationIsm::new(
                GnssSystem::Gps,
                1.85e-7,
                SatelliteIsmModel::new_with_effective_sigmas(1.0, 0.1, 0.0, 0.0, 1.0, 0.1),
            ),
            ConstellationIsm::new(
                GnssSystem::Galileo,
                0.0,
                SatelliteIsmModel::new_with_effective_sigmas(1.0, 0.1, 0.0, 0.0, 1.0e15, 0.1),
            ),
        ],
        vec![],
    );

    // Exact 120-digit mpmath roots of ADD v3.1 Eqs. (33)-(35):
    // VPL = 14.707564690284430481 m, HPL = 3.7846478596715605171e15 m.
    let expected_vpl_m = 14.707_564_690_284_43;
    let expected_hpl_m = 3.784_647_859_671_560_5e15;

    for algorithm in [
        AraimAlgorithm::Conservative,
        AraimAlgorithm::MaastAutomatic,
        AraimAlgorithm::AddFirstPass,
    ] {
        let detailed = araim_detailed(&geometry, &ism, &allocation, algorithm)
            .unwrap_or_else(|e| panic!("{algorithm:?} failed on wide-bracket 1e15 case: {e:?}"));
        let result = &detailed.result;
        assert!(result.available, "{algorithm:?}");
        assert_eq!(
            detailed.mode_statuses,
            vec![FaultModeStatus::Monitored, FaultModeStatus::Monitored],
            "{algorithm:?}"
        );
        assert_close(result.vpl_m, expected_vpl_m, 1.0e-11);
        assert_close(result.hpl_m, expected_hpl_m, 1.0e-12 * expected_hpl_m);
        if algorithm != AraimAlgorithm::AddFirstPass {
            let risk_at_vpl =
                evaluate_integrity_lhs(result, &detailed.mode_statuses, 2, result.vpl_m);
            let risk_below = evaluate_integrity_lhs(
                result,
                &detailed.mode_statuses,
                2,
                result.vpl_m * (1.0 - 1.0e-11),
            );
            assert!(
                risk_at_vpl <= allocation.phmi_vert * (1.0 + 1.0e-12),
                "{algorithm:?}: vertical integrity risk {risk_at_vpl:.12e} exceeds budget"
            );
            assert!(
                risk_below > allocation.phmi_vert,
                "{algorithm:?}: VPL not tight ({risk_below:.12e} <= {:.12e})",
                allocation.phmi_vert
            );
        }
    }
}

#[test]
fn in_range_boundary_sigmas_ratios_biases_and_probabilities_match_mpmath() {
    let geometry = app_d_geometry(false);
    let allocation = IntegrityAllocation::lpv_200();

    // 1. Two-constellation ratio-1e15 boundary cases across [1e-30, 1e30] m.
    let ratio_cases = [
        (
            "1e-30_vs_1e-15",
            1.0e-30,
            1.0e-30,
            1.0e-15,
            1.0e-15,
            2.522_179_631_898_101_5e-30,
            2.522_179_631_898_101_5e-30,
            1.155_293_983_294_259_4e-30,
            1.344_421_080_463_554_7e-29,
            7.058_164_851_162_163e-30,
        ),
        (
            "1.0_vs_1e15",
            1.0,
            1.0,
            1.0e15,
            1.0e15,
            2.522_179_631_898_101_5,
            2.522_179_631_898_101_5,
            1.155_293_983_294_259_4,
            13.444_210_804_635_547,
            7.058_164_851_162_163_5,
        ),
        (
            "1e15_vs_1e30",
            1.0e15,
            1.0e15,
            1.0e30,
            1.0e30,
            2.522_179_631_898_101_5e15,
            2.522_179_631_898_101_5e15,
            1.155_293_983_294_259_4e15,
            1.344_421_080_463_554_7e16,
            7.058_164_851_162_164e15,
        ),
        (
            "1_0.5_vs_1e15_0.5e15",
            1.0,
            0.5,
            1.0e15,
            0.5e15,
            2.522_179_631_898_101_5,
            1.261_089_815_949_050_7,
            0.577_646_991_647_129_7,
            13.444_210_804_635_547,
            7.058_164_851_162_163_5,
        ),
    ];

    for (label, sg_i, sg_a, se_i, se_a, exp_si_v, exp_sa_v, exp_sa_h, exp_vpl, exp_hpl) in
        ratio_cases
    {
        let ism = Ism::new(
            vec![
                ConstellationIsm::new(
                    GnssSystem::Gps,
                    0.0,
                    SatelliteIsmModel::new_with_effective_sigmas(sg_i, sg_a, 0.0, 0.0, sg_i, sg_a),
                ),
                ConstellationIsm::new(
                    GnssSystem::Galileo,
                    0.0,
                    SatelliteIsmModel::new_with_effective_sigmas(se_i, se_a, 0.0, 0.0, se_i, se_a),
                ),
            ],
            vec![],
        );
        for algorithm in [
            AraimAlgorithm::Conservative,
            AraimAlgorithm::MaastAutomatic,
            AraimAlgorithm::AddFirstPass,
        ] {
            let res = araim_with_algorithm(&geometry, &ism, &allocation, algorithm)
                .unwrap_or_else(|e| panic!("{label} {algorithm:?} failed: {e:?}"));
            assert!(res.available, "{label} {algorithm:?}");
            assert_close(
                res.fault_modes[0].sigma_int_enu_m[2],
                exp_si_v,
                1.0e-12 * exp_si_v,
            );
            assert_close(res.sigma_acc_v_m, exp_sa_v, 1.0e-12 * exp_sa_v);
            assert_close(res.sigma_acc_h_m, exp_sa_h, 1.0e-12 * exp_sa_h);
            assert_close(res.vpl_m, exp_vpl, 1.0e-12 * exp_vpl);
            assert_close(res.hpl_m, exp_hpl, 1.0e-12 * exp_hpl);
        }
    }

    // Faulted ratio-1e15 subset solves across all algorithms.
    let ism_faulted_1e15 = Ism::new(
        vec![
            ConstellationIsm::new(
                GnssSystem::Gps,
                0.0,
                SatelliteIsmModel::new_with_effective_sigmas(1.0, 1.0, 0.0, 2.0e-5, 1.0, 1.0),
            ),
            ConstellationIsm::new(
                GnssSystem::Galileo,
                0.0,
                SatelliteIsmModel::new_with_effective_sigmas(
                    1.0e15, 1.0e15, 0.0, 0.0, 1.0e15, 1.0e15,
                ),
            ),
        ],
        vec![],
    );
    for algorithm in [
        AraimAlgorithm::Conservative,
        AraimAlgorithm::MaastAutomatic,
        AraimAlgorithm::AddFirstPass,
    ] {
        let res = araim_with_algorithm(&geometry, &ism_faulted_1e15, &allocation, algorithm)
            .unwrap_or_else(|e| panic!("faulted 1e15 {algorithm:?} failed: {e:?}"));
        assert!(res.available, "{algorithm:?}");
        assert_eq!(res.fault_modes.len(), 6, "{algorithm:?}");
        assert!(res.fault_modes.iter().all(|m| m.monitorable));
        assert!(res.vpl_m.is_finite() && res.hpl_m.is_finite() && res.emt_m > 0.0);
    }

    // 2. Single constellation with 9 normal satellites and 1 degraded satellite at ratio 1e15.
    let geom_one = app_d_geometry(true);
    let ism_single_1e15 = Ism::new(
        vec![ConstellationIsm::new(
            GnssSystem::Gps,
            0.0,
            SatelliteIsmModel::new_with_effective_sigmas(1.0, 1.0e-15, 0.0, 0.0, 1.0, 1.0e-15),
        )],
        vec![SatelliteIsm::new_with_effective_sigmas(
            sat(GnssSystem::Gps, 10),
            1.0e15,
            1.0,
            0.0,
            0.0,
            1.0e15,
            1.0,
        )],
    );
    let exp_single_v = 1.213_741_574_689_494_2e-15;
    let exp_single_h = 8.767_581_913_698_065e-16;
    for algorithm in [
        AraimAlgorithm::Conservative,
        AraimAlgorithm::MaastAutomatic,
        AraimAlgorithm::AddFirstPass,
    ] {
        let res = araim_with_algorithm(&geom_one, &ism_single_1e15, &allocation, algorithm)
            .unwrap_or_else(|e| panic!("single 1e15 {algorithm:?} failed: {e:?}"));
        assert!(res.available, "{algorithm:?}");
        assert_close(res.sigma_acc_v_m, exp_single_v, 1.0e-12 * exp_single_v);
        assert_close(res.sigma_acc_h_m, exp_single_h, 1.0e-12 * exp_single_h);
    }

    // 3. Upper bias boundary b_nom = 1e30 m (fault-free and faulted, unit and 1e-30 sigmas).
    let ism_bnom_ff = Ism::new(
        vec![
            ConstellationIsm::new(
                GnssSystem::Gps,
                0.0,
                SatelliteIsmModel::new_with_effective_sigmas(1.0, 1.0, 1.0e30, 0.0, 1.0, 1.0),
            ),
            ConstellationIsm::new(
                GnssSystem::Galileo,
                0.0,
                SatelliteIsmModel::new_with_effective_sigmas(1.0, 1.0, 1.0e30, 0.0, 1.0, 1.0),
            ),
        ],
        vec![],
    );
    let exp_bnom_vpl = 4.856_144_401_537_259_4e30;
    let exp_bnom_hpl = 2.421_820_876_606_455e30;
    for algorithm in [
        AraimAlgorithm::Conservative,
        AraimAlgorithm::MaastAutomatic,
        AraimAlgorithm::AddFirstPass,
    ] {
        let res = araim_with_algorithm(&geometry, &ism_bnom_ff, &allocation, algorithm)
            .unwrap_or_else(|e| panic!("b_nom=1e30 ff {algorithm:?} failed: {e:?}"));
        assert!(res.available, "{algorithm:?}");
        assert_close(res.vpl_m, exp_bnom_vpl, 1.0e-12 * exp_bnom_vpl);
        assert_close(res.hpl_m, exp_bnom_hpl, 1.0e-12 * exp_bnom_hpl);
    }

    for sigma in [1.0_f64, 1.0e-30_f64] {
        let ism_bnom_faulted = Ism::new(
            vec![
                ConstellationIsm::new(
                    GnssSystem::Gps,
                    0.0,
                    SatelliteIsmModel::new_with_effective_sigmas(
                        1.0, 1.0, 1.0e30, 1.0e-5, sigma, sigma,
                    ),
                ),
                ConstellationIsm::new(
                    GnssSystem::Galileo,
                    0.0,
                    SatelliteIsmModel::new_with_effective_sigmas(
                        1.0, 1.0, 1.0e30, 1.0e-5, sigma, sigma,
                    ),
                ),
            ],
            vec![],
        );
        for algorithm in [
            AraimAlgorithm::Conservative,
            AraimAlgorithm::MaastAutomatic,
            AraimAlgorithm::AddFirstPass,
        ] {
            let res = araim_with_algorithm(&geometry, &ism_bnom_faulted, &allocation, algorithm)
                .unwrap_or_else(|e| {
                    panic!("b_nom=1e30 sigma={sigma:e} faulted {algorithm:?} failed: {e:?}")
                });
            assert!(res.available, "sigma={sigma:e} {algorithm:?}");
            assert!(res.vpl_m.is_finite() && res.vpl_m > 4.0e30);
            assert!(res.hpl_m.is_finite() && res.hpl_m > 2.0e30);
        }
    }

    // 4. Lower probability boundary 1e-100 across fault priors and integrity/continuity budgets.
    let ism_min_prob = Ism::new(
        vec![
            ConstellationIsm::new(
                GnssSystem::Gps,
                1.0e-100,
                SatelliteIsmModel::new_with_effective_sigmas(1.0, 0.5, 0.5, 1.0e-100, 1.0, 0.5),
            ),
            ConstellationIsm::new(
                GnssSystem::Galileo,
                1.0e-100,
                SatelliteIsmModel::new_with_effective_sigmas(1.0, 0.5, 0.5, 1.0e-100, 1.0, 0.5),
            ),
        ],
        vec![],
    );
    let alloc_min_prob = IntegrityAllocation {
        phmi_total: 2.0e-100,
        phmi_vert: 1.0e-100,
        phmi_hor: 1.0e-100,
        pfa_vert: 1.0e-100,
        pfa_hor: 1.0e-100,
        p_threshold_unmonitored: 0.0,
        p_emt: 1.0e-100,
        max_fault_order: 1,
    };
    for algorithm in [
        AraimAlgorithm::Conservative,
        AraimAlgorithm::MaastAutomatic,
        AraimAlgorithm::AddFirstPass,
    ] {
        let res = araim_with_algorithm(&geometry, &ism_min_prob, &alloc_min_prob, algorithm)
            .unwrap_or_else(|e| panic!("min_prob=1e-100 {algorithm:?} failed: {e:?}"));
        assert!(res.available, "{algorithm:?}");
        assert!(res.vpl_m.is_finite() && res.hpl_m.is_finite());
        assert!(res.fault_modes.len() > 1);
        // Every single-fault prior is p (1 - p)^11, which is below p = P_EMT,
        // although it rounds to it.
        assert_eq!(res.fault_modes[1].prior, 1.0e-100, "{algorithm:?}");
        assert_eq!(res.emt_m, 0.0, "{algorithm:?}");
        let all_modes = IntegrityAllocation {
            p_emt: 0.0,
            ..alloc_min_prob
        };
        let res = araim_with_algorithm(&geometry, &ism_min_prob, &all_modes, algorithm).unwrap();
        assert!(res.emt_m > 0.0, "{algorithm:?}");
    }

    // 5. Simultaneous corner: b_nom = 1e30 m, unit sigmas, monitored fault modes
    //    (p_sat = 1e-60), and phmi = pfa = 1e-100 across all three algorithms.
    let ism_corner = Ism::new(
        vec![
            ConstellationIsm::new(
                GnssSystem::Gps,
                0.0,
                SatelliteIsmModel::new_with_effective_sigmas(1.0, 0.5, 1.0e30, 1.0e-60, 1.0, 0.5),
            ),
            ConstellationIsm::new(
                GnssSystem::Galileo,
                0.0,
                SatelliteIsmModel::new_with_effective_sigmas(1.0, 0.5, 1.0e30, 1.0e-60, 1.0, 0.5),
            ),
        ],
        vec![],
    );
    let alloc_corner = IntegrityAllocation {
        phmi_total: 2.0e-100,
        phmi_vert: 1.0e-100,
        phmi_hor: 1.0e-100,
        pfa_vert: 1.0e-100,
        pfa_hor: 1.0e-100,
        p_threshold_unmonitored: 1.0e-100,
        p_emt: 1.0e-100,
        max_fault_order: 1,
    };
    for algorithm in [
        AraimAlgorithm::Conservative,
        AraimAlgorithm::MaastAutomatic,
        AraimAlgorithm::AddFirstPass,
    ] {
        let res = araim_with_algorithm(&geometry, &ism_corner, &alloc_corner, algorithm)
            .unwrap_or_else(|e| panic!("simultaneous corner {algorithm:?} failed: {e:?}"));
        assert!(res.available, "{algorithm:?}");
        assert_eq!(res.fault_modes.len(), 11, "{algorithm:?}");
        assert!(res.vpl_m.is_finite() && res.vpl_m > 4.0e30);
        assert!(res.hpl_m.is_finite() && res.hpl_m > 2.0e30);
        assert!(res.emt_m.is_finite() && res.emt_m > 0.0);
    }
}

#[test]
fn underdetermined_high_weight_ratio_1e15_solves_accurately_across_algorithms() {
    let lpv = IntegrityAllocation::lpv_200();
    let mut ff_alloc = lpv;
    ff_alloc.max_fault_order = 0;

    let normalize_geometry = |geometry: &AraimGeometry| -> AraimGeometry {
        let mut g = geometry.clone();
        for row in &mut g.rows {
            let l = row.line_of_sight;
            let n = libm::hypot(libm::hypot(l.e_x, l.e_y), l.e_z);
            row.line_of_sight = LineOfSight::new(l.e_x / n, l.e_y / n, l.e_z / n);
        }
        g
    };

    let algorithms = [
        AraimAlgorithm::Conservative,
        AraimAlgorithm::MaastAutomatic,
        AraimAlgorithm::AddFirstPass,
    ];

    // 1. Single-constellation 3 GPS @ 1.0 m + 7 GPS @ 1e15 m (high-weight rows
    //    have rank 3 < 4 unknowns; degraded rows determine the 4th direction).
    let geom_1c = app_d_geometry(true);
    let ism_3g_7g_1e15 = Ism::new(
        vec![ConstellationIsm::new(
            GnssSystem::Gps,
            0.0,
            SatelliteIsmModel::new_with_effective_sigmas(1.0e15, 1.0e15, 0.0, 0.0, 1.0e15, 1.0e15),
        )],
        (1..=3)
            .map(|prn| {
                SatelliteIsm::new_with_effective_sigmas(
                    sat(GnssSystem::Gps, prn),
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                )
            })
            .collect(),
    );
    let exp_3g7g_vpl = 2.980_168_051_921_263e15;
    let exp_3g7g_hpl = 3.168_443_605_294_027e15;
    let exp_3g7g_sav = 5.590_896_534_884_417_5e14;
    let exp_3g7g_sah = 5.186_169_366_674_176e14;
    for algorithm in algorithms {
        let res = araim_with_algorithm(&geom_1c, &ism_3g_7g_1e15, &ff_alloc, algorithm)
            .unwrap_or_else(|e| panic!("3G+7G@1e15 {algorithm:?} failed: {e:?}"));
        assert!(res.available, "3G+7G@1e15 {algorithm:?}");
        assert_close(res.vpl_m, exp_3g7g_vpl, 1.0e-12 * exp_3g7g_vpl);
        assert_close(res.hpl_m, exp_3g7g_hpl, 1.0e-12 * exp_3g7g_hpl);
        assert_close(res.sigma_acc_v_m, exp_3g7g_sav, 1.0e-12 * exp_3g7g_sav);
        assert_close(res.sigma_acc_h_m, exp_3g7g_sah, 1.0e-12 * exp_3g7g_sah);
    }

    // 2. Dual-constellation 3 GPS @ 1.0 m + 5 Galileo @ 1e15 m (8 sats, 5 unknowns).
    let mut geom_3g5e = app_d_geometry(false);
    geom_3g5e
        .rows
        .retain(|row| row.id != sat(GnssSystem::Gps, 4) && row.id != sat(GnssSystem::Gps, 5));
    assert_eq!(geom_3g5e.rows.len(), 8);
    let ism_3g_5e_1e15 = Ism::new(
        vec![
            ConstellationIsm::new(
                GnssSystem::Gps,
                0.0,
                SatelliteIsmModel::new_with_effective_sigmas(1.0, 1.0, 0.0, 0.0, 1.0, 1.0),
            ),
            ConstellationIsm::new(
                GnssSystem::Galileo,
                0.0,
                SatelliteIsmModel::new_with_effective_sigmas(
                    1.0e15, 1.0e15, 0.0, 0.0, 1.0e15, 1.0e15,
                ),
            ),
        ],
        vec![],
    );
    let exp_3g5e_vpl = 5.740_150_886_428_058e15;
    let exp_3g5e_hpl = 6.102_791_538_148_58e15;
    let exp_3g5e_sav = 1.076_871_811_975_663_9e15;
    let exp_3g5e_sah = 9.989_166_439_150_636e14;
    for algorithm in algorithms {
        let res = araim_with_algorithm(&geom_3g5e, &ism_3g_5e_1e15, &ff_alloc, algorithm)
            .unwrap_or_else(|e| panic!("3G+5E@1e15 {algorithm:?} failed: {e:?}"));
        assert!(res.available, "3G+5E@1e15 {algorithm:?}");
        assert_close(res.vpl_m, exp_3g5e_vpl, 1.0e-12 * exp_3g5e_vpl);
        assert_close(res.hpl_m, exp_3g5e_hpl, 1.0e-12 * exp_3g5e_hpl);
        assert_close(res.sigma_acc_v_m, exp_3g5e_sav, 1.0e-12 * exp_3g5e_sav);
        assert_close(res.sigma_acc_h_m, exp_3g5e_sah, 1.0e-12 * exp_3g5e_sah);
    }

    // Scale invariance at the lower [1e-30, 1e-15] and upper [1e15, 1e30] sigma corners.
    for scale in [1.0e-30_f64, 1.0e15_f64] {
        let ism_scaled = Ism::new(
            vec![
                ConstellationIsm::new(
                    GnssSystem::Gps,
                    0.0,
                    SatelliteIsmModel::new_with_effective_sigmas(
                        scale, scale, 0.0, 0.0, scale, scale,
                    ),
                ),
                ConstellationIsm::new(
                    GnssSystem::Galileo,
                    0.0,
                    SatelliteIsmModel::new_with_effective_sigmas(
                        scale * 1.0e15,
                        scale * 1.0e15,
                        0.0,
                        0.0,
                        scale * 1.0e15,
                        scale * 1.0e15,
                    ),
                ),
            ],
            vec![],
        );
        let res = araim(&geom_3g5e, &ism_scaled, &ff_alloc)
            .unwrap_or_else(|e| panic!("scaled 3G+5E scale={scale:e} failed: {e:?}"));
        assert!(res.available);
        assert_close(
            res.vpl_m,
            exp_3g5e_vpl * scale,
            1.0e-12 * exp_3g5e_vpl * scale,
        );
        assert_close(
            res.hpl_m,
            exp_3g5e_hpl * scale,
            1.0e-12 * exp_3g5e_hpl * scale,
        );
    }

    // 3. Single-constellation faulted snapshot: 4 GPS @ 1.0 m (p_sat = 1e-5) +
    //    6 GPS @ 1e15 m (p_sat = 0.0). Every single-GPS fault leaves 3 precise +
    //    6 degraded satellites and must remain monitorable.
    let ism_4g_6g_faulted = Ism::new(
        vec![ConstellationIsm::new(
            GnssSystem::Gps,
            0.0,
            SatelliteIsmModel::new_with_effective_sigmas(1.0e15, 1.0e15, 0.0, 0.0, 1.0e15, 1.0e15),
        )],
        (1..=4)
            .map(|prn| {
                SatelliteIsm::new_with_effective_sigmas(
                    sat(GnssSystem::Gps, prn),
                    1.0,
                    1.0,
                    0.0,
                    1.0e-5,
                    1.0,
                    1.0,
                )
            })
            .collect(),
    );
    let exp_4g6g_vpl = 8.835_852_360_878_207e15;
    let exp_4g6g_hpl = 6.888_060_154_215_795e15;
    let exp_4g6g_pun = 5.999_920_000_3e-10;
    let exp_4g6g_sav = 2.972_278_657_691_996;
    let exp_4g6g_sah = 1.545_354_682_486_300_4;
    for algorithm in algorithms {
        let detailed = araim_detailed(&geom_1c, &ism_4g_6g_faulted, &lpv, algorithm)
            .unwrap_or_else(|e| panic!("4G+6G@1e15 faulted {algorithm:?} failed: {e:?}"));
        let res = &detailed.result;
        assert!(res.available, "4G+6G@1e15 {algorithm:?}");
        assert_eq!(res.fault_modes.len(), 5, "4G+6G@1e15 {algorithm:?}");
        assert!(
            res.fault_modes.iter().all(|m| m.monitorable),
            "all 4 single-fault subsets must be monitorable ({algorithm:?})"
        );
        assert!(detailed
            .mode_statuses
            .iter()
            .all(|&st| st == FaultModeStatus::Monitored));
        assert_close(res.vpl_m, exp_4g6g_vpl, 1.0e-12 * exp_4g6g_vpl);
        assert_close(res.hpl_m, exp_4g6g_hpl, 1.0e-12 * exp_4g6g_hpl);
        assert_close(res.p_unmonitored, exp_4g6g_pun, 1.0e-12 * exp_4g6g_pun);
        assert_close(res.sigma_acc_v_m, exp_4g6g_sav, 1.0e-12 * exp_4g6g_sav);
        assert_close(res.sigma_acc_h_m, exp_4g6g_sah, 1.0e-12 * exp_4g6g_sah);
        assert_eq!(res.emt_m, 0.0);
    }

    // 4. Dual-constellation faulted snapshot: 5 GPS @ 1.0 m (p_sat = 1e-3) +
    //    5 Galileo @ 1e15 m (p_sat = 0.0). All 10 dual-GPS fault modes leave
    //    3 GPS + 5 Galileo and must remain monitorable.
    let geom_2c = app_d_geometry(false);
    let ism_5g_5e_dual = Ism::new(
        vec![
            ConstellationIsm::new(
                GnssSystem::Gps,
                0.0,
                SatelliteIsmModel::new_with_effective_sigmas(1.0, 1.0, 0.0, 1.0e-3, 1.0, 1.0),
            ),
            ConstellationIsm::new(
                GnssSystem::Galileo,
                0.0,
                SatelliteIsmModel::new_with_effective_sigmas(
                    1.0e15, 1.0e15, 0.0, 0.0, 1.0e15, 1.0e15,
                ),
            ),
        ],
        vec![],
    );
    let exp_5g5e_vpl = 1.667_108_991_233_635_5e16;
    let exp_5g5e_hpl = 1.152_382_486_512_47e16;
    let exp_5g5e_emt = 216.246_633_395_869_75;
    let exp_5g5e_pun = 9.985_006e-9;
    let exp_5g5e_sav = 2.522_179_631_898_101_5;
    let exp_5g5e_sah = 1.155_293_983_294_259_4;
    for algorithm in algorithms {
        let detailed = araim_detailed(&geom_2c, &ism_5g_5e_dual, &lpv, algorithm)
            .unwrap_or_else(|e| panic!("5G+5E@1e15 dual-fault {algorithm:?} failed: {e:?}"));
        let res = &detailed.result;
        assert!(res.available, "5G+5E@1e15 {algorithm:?}");
        assert_eq!(res.fault_modes.len(), 16, "5G+5E@1e15 {algorithm:?}");
        assert!(
            res.fault_modes.iter().all(|m| m.monitorable),
            "all single and dual GPS subsets must be monitorable ({algorithm:?})"
        );
        assert!(detailed
            .mode_statuses
            .iter()
            .all(|&st| st == FaultModeStatus::Monitored));
        assert_close(res.vpl_m, exp_5g5e_vpl, 1.0e-12 * exp_5g5e_vpl);
        assert_close(res.hpl_m, exp_5g5e_hpl, 1.0e-12 * exp_5g5e_hpl);
        assert_close(res.emt_m, exp_5g5e_emt, 1.0e-12 * exp_5g5e_emt);
        assert_close(res.p_unmonitored, exp_5g5e_pun, 1.0e-12 * exp_5g5e_pun);
        assert_close(res.sigma_acc_v_m, exp_5g5e_sav, 1.0e-12 * exp_5g5e_sav);
        assert_close(res.sigma_acc_h_m, exp_5g5e_sah, 1.0e-12 * exp_5g5e_sah);
    }

    // Row and clock permutation invariance on the ratio-1e15 dual-fault snapshot.
    let (rev_geom, rev_ism) = reverse_geometry_and_ism(&geom_2c, &ism_5g_5e_dual);
    let (shuf_geom, shuf_ism) = shuffle_geometry_and_ism(&geom_2c, &ism_5g_5e_dual, 0x9e37_79b9);
    let base_res = araim(&geom_2c, &ism_5g_5e_dual, &lpv).unwrap();
    for (label, g, i) in [
        ("reversed", rev_geom, rev_ism),
        ("shuffled", shuf_geom, shuf_ism),
    ] {
        let perm_res = araim(&g, &i, &lpv).unwrap();
        assert_close(perm_res.vpl_m, base_res.vpl_m, 1.0e-13 * base_res.vpl_m);
        assert_close(perm_res.hpl_m, base_res.hpl_m, 1.0e-13 * base_res.hpl_m);
        assert_close(perm_res.emt_m, base_res.emt_m, 1.0e-13 * base_res.emt_m);
        assert_eq!(
            perm_res.fault_modes.len(),
            base_res.fault_modes.len(),
            "{label}"
        );
    }

    // 5. Intermediate ratios (5e5 and 6e5) on both raw and unit-normalized APP_D
    //    vectors where normal-equation rounding previously produced corrupted or
    //    non-conservative protection levels.
    let ism_3g_5e_5e5 = Ism::new(
        vec![
            ConstellationIsm::new(
                GnssSystem::Gps,
                0.0,
                SatelliteIsmModel::new_with_effective_sigmas(1.0, 1.0, 0.0, 0.0, 1.0, 1.0),
            ),
            ConstellationIsm::new(
                GnssSystem::Galileo,
                0.0,
                SatelliteIsmModel::new_with_effective_sigmas(5.0e5, 5.0e5, 0.0, 0.0, 5.0e5, 5.0e5),
            ),
        ],
        vec![],
    );
    let geom_3g5e_unit = normalize_geometry(&geom_3g5e);
    let geom_1c_unit = normalize_geometry(&geom_1c);
    let ism_3g_7g_6e5 = Ism::new(
        vec![ConstellationIsm::new(
            GnssSystem::Gps,
            0.0,
            SatelliteIsmModel::new_with_effective_sigmas(6.0e5, 6.0e5, 0.0, 0.0, 6.0e5, 6.0e5),
        )],
        (1..=3)
            .map(|prn| {
                SatelliteIsm::new_with_effective_sigmas(
                    sat(GnssSystem::Gps, prn),
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                )
            })
            .collect(),
    );

    let mid_cases = [
        (
            "raw_3G+5E@5e5",
            &geom_3g5e,
            &ism_3g_5e_5e5,
            2_870_075.443_253_635_4,
            3_051_395.769_079_634_5,
        ),
        (
            "unit_3G+5E@5e5",
            &geom_3g5e_unit,
            &ism_3g_5e_5e5,
            2_870_150.050_138_063,
            3_051_403.026_582_814_6,
        ),
        (
            "unit_3G+7G@6e5",
            &geom_1c_unit,
            &ism_3g_7g_6e5,
            1_788_125.554_591_636_2,
            1_901_047.552_862_450_7,
        ),
    ];
    for (label, geom, ism, exp_vpl, exp_hpl) in mid_cases {
        for algorithm in algorithms {
            let res = araim_with_algorithm(geom, ism, &ff_alloc, algorithm)
                .unwrap_or_else(|e| panic!("{label} {algorithm:?} failed: {e:?}"));
            assert!(res.available, "{label} {algorithm:?}");
            assert_close(res.vpl_m, exp_vpl, 1.0e-12 * exp_vpl);
            assert_close(res.hpl_m, exp_hpl, 1.0e-12 * exp_hpl);
            if !matches!(algorithm, AraimAlgorithm::AddFirstPass) {
                let risk = 2.0 * sidereon_core::integrity::normal_q(res.vpl_m / res.sigma_acc_v_m);
                assert!(
                    risk <= lpv.phmi_vert,
                    "{label} {algorithm:?}: non-conservative VPL (risk={risk:.12e} > {:.12e})",
                    lpv.phmi_vert
                );
            }
        }
    }

    // 6. Weighted tilted coplanar 4-satellite geometry (3 @ 1.0 m + 1 @ 1e15 m)
    //    is rank-deficient and must still be rejected cleanly.
    let angle = 37.0_f64.to_radians();
    let (s, c) = (libm::sin(angle), libm::cos(angle));
    let horizontal = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ];
    let tilted_coplanar = AraimGeometry {
        rows: horizontal
            .into_iter()
            .enumerate()
            .map(|(idx, los)| AraimRow {
                id: sat(GnssSystem::Gps, idx as u8 + 1),
                line_of_sight: LineOfSight::new(
                    los[0],
                    c * los[1] - s * los[2],
                    s * los[1] + c * los[2],
                ),
                system: GnssSystem::Gps,
                elevation_rad: 0.2,
            })
            .collect(),
        receiver: receiver(),
        clock_systems: vec![GnssSystem::Gps],
        ut1_degraded: None,
    };
    let ism_weighted_coplanar = Ism::new(
        vec![ConstellationIsm::new(
            GnssSystem::Gps,
            0.0,
            SatelliteIsmModel::new_with_effective_sigmas(1.0, 1.0, 0.0, 0.0, 1.0, 1.0),
        )],
        vec![SatelliteIsm::new_with_effective_sigmas(
            sat(GnssSystem::Gps, 4),
            1.0e15,
            1.0e15,
            0.0,
            0.0,
            1.0e15,
            1.0e15,
        )],
    );
    for algorithm in algorithms {
        assert_eq!(
            araim_with_algorithm(
                &tilted_coplanar,
                &ism_weighted_coplanar,
                &ff_alloc,
                algorithm
            ),
            Err(AraimError::InsufficientGeometry),
            "weighted coplanar rank-deficient geometry must fail ({algorithm:?})"
        );
    }
}

#[test]
fn out_of_range_inputs_return_typed_errors() {
    let geometry = app_d_geometry(false);
    let base_ism = app_d_v3_1_ism(1.0e-4);
    let base_alloc = IntegrityAllocation::lpv_200();

    // 1. Out-of-range effective sigmas, sigma_ura, biases, and fault probabilities -> InvalidIsm.
    let invalid_isms = [
        (
            "eff_sigma_below_1e-30",
            Ism::new(
                vec![
                    ConstellationIsm::new(
                        GnssSystem::Gps,
                        0.0,
                        SatelliteIsmModel::new_with_effective_sigmas(
                            1.0, 1.0, 0.0, 0.0, 1.0e-31, 1.0e-31,
                        ),
                    ),
                    ConstellationIsm::new(
                        GnssSystem::Galileo,
                        0.0,
                        SatelliteIsmModel::new_with_effective_sigmas(
                            1.0, 1.0, 0.0, 0.0, 1.0e-31, 1.0e-31,
                        ),
                    ),
                ],
                vec![],
            ),
        ),
        (
            "eff_sigma_above_1e30",
            Ism::new(
                vec![
                    ConstellationIsm::new(
                        GnssSystem::Gps,
                        0.0,
                        SatelliteIsmModel::new_with_effective_sigmas(
                            1.0, 1.0, 0.0, 0.0, 1.0e31, 1.0e31,
                        ),
                    ),
                    ConstellationIsm::new(
                        GnssSystem::Galileo,
                        0.0,
                        SatelliteIsmModel::new_with_effective_sigmas(
                            1.0, 1.0, 0.0, 0.0, 1.0e31, 1.0e31,
                        ),
                    ),
                ],
                vec![],
            ),
        ),
        (
            "eff_sigma_1e305",
            Ism::new(
                vec![
                    ConstellationIsm::new(
                        GnssSystem::Gps,
                        0.0,
                        SatelliteIsmModel::new_with_effective_sigmas(1.0, 1.0, 0.0, 0.0, 1.0, 1.0),
                    ),
                    ConstellationIsm::new(
                        GnssSystem::Galileo,
                        0.0,
                        SatelliteIsmModel::new_with_effective_sigmas(
                            1.0, 1.0, 0.0, 0.0, 1.0e305, 1.0e305,
                        ),
                    ),
                ],
                vec![],
            ),
        ),
        (
            "sigma_ura_above_1e30",
            Ism::new(
                vec![
                    ConstellationIsm::new(
                        GnssSystem::Gps,
                        0.0,
                        SatelliteIsmModel::new(1.0e31, 1.0e31, 0.0, 0.0),
                    ),
                    ConstellationIsm::new(
                        GnssSystem::Galileo,
                        0.0,
                        SatelliteIsmModel::new(1.0, 1.0, 0.0, 0.0),
                    ),
                ],
                vec![],
            ),
        ),
        (
            "bias_above_1e30",
            Ism::new(
                vec![
                    ConstellationIsm::new(
                        GnssSystem::Gps,
                        0.0,
                        SatelliteIsmModel::new_with_effective_sigmas(
                            1.0, 1.0, 1.0e31, 0.0, 1.0, 1.0,
                        ),
                    ),
                    ConstellationIsm::new(
                        GnssSystem::Galileo,
                        0.0,
                        SatelliteIsmModel::new_with_effective_sigmas(1.0, 1.0, 0.0, 0.0, 1.0, 1.0),
                    ),
                ],
                vec![],
            ),
        ),
        (
            "bias_2e307",
            Ism::new(
                vec![
                    ConstellationIsm::new(
                        GnssSystem::Gps,
                        0.0,
                        SatelliteIsmModel::new_with_effective_sigmas(
                            1.0, 1.0, 2.0e307, 1.0e-5, 1.0, 1.0,
                        ),
                    ),
                    ConstellationIsm::new(
                        GnssSystem::Galileo,
                        0.0,
                        SatelliteIsmModel::new_with_effective_sigmas(
                            1.0, 1.0, 2.0e307, 1.0e-5, 1.0, 1.0,
                        ),
                    ),
                ],
                vec![],
            ),
        ),
        (
            "p_sat_below_1e-100",
            Ism::new(
                vec![
                    ConstellationIsm::new(
                        GnssSystem::Gps,
                        0.0,
                        SatelliteIsmModel::new_with_effective_sigmas(
                            1.0, 1.0, 0.0, 1.0e-101, 1.0, 1.0,
                        ),
                    ),
                    ConstellationIsm::new(
                        GnssSystem::Galileo,
                        0.0,
                        SatelliteIsmModel::new_with_effective_sigmas(1.0, 1.0, 0.0, 0.0, 1.0, 1.0),
                    ),
                ],
                vec![],
            ),
        ),
        (
            "p_const_below_1e-100",
            Ism::new(
                vec![
                    ConstellationIsm::new(
                        GnssSystem::Gps,
                        f64::from_bits(1),
                        SatelliteIsmModel::new_with_effective_sigmas(1.0, 1.0, 0.0, 0.0, 1.0, 1.0),
                    ),
                    ConstellationIsm::new(
                        GnssSystem::Galileo,
                        0.0,
                        SatelliteIsmModel::new_with_effective_sigmas(1.0, 1.0, 0.0, 0.0, 1.0, 1.0),
                    ),
                ],
                vec![],
            ),
        ),
    ];

    for (label, bad_ism) in &invalid_isms {
        assert_eq!(
            enumerate_fault_modes(&geometry, bad_ism, &base_alloc),
            Err(AraimError::InvalidIsm),
            "enumerate_fault_modes {label}"
        );
        for algorithm in [
            AraimAlgorithm::Conservative,
            AraimAlgorithm::MaastAutomatic,
            AraimAlgorithm::AddFirstPass,
        ] {
            assert_eq!(
                araim_with_algorithm(&geometry, bad_ism, &base_alloc, algorithm),
                Err(AraimError::InvalidIsm),
                "{algorithm:?} {label}"
            );
        }
    }

    // 2. Geometry-wide sigma ratios above 1e15 (integrity and accuracy) -> InvalidIsm.
    let bad_ratio_isms = [
        (
            "int_ratio_1e16",
            Ism::new(
                vec![
                    ConstellationIsm::new(
                        GnssSystem::Gps,
                        0.0,
                        SatelliteIsmModel::new_with_effective_sigmas(1.0, 1.0, 0.0, 0.0, 1.0, 1.0),
                    ),
                    ConstellationIsm::new(
                        GnssSystem::Galileo,
                        0.0,
                        SatelliteIsmModel::new_with_effective_sigmas(
                            1.0e16, 1.0e16, 0.0, 0.0, 1.0e16, 1.0e16,
                        ),
                    ),
                ],
                vec![],
            ),
        ),
        (
            "acc_ratio_1e16",
            Ism::new(
                vec![
                    ConstellationIsm::new(
                        GnssSystem::Gps,
                        0.0,
                        SatelliteIsmModel::new_with_effective_sigmas(
                            1.0e16, 1.0, 0.0, 0.0, 1.0e16, 1.0,
                        ),
                    ),
                    ConstellationIsm::new(
                        GnssSystem::Galileo,
                        0.0,
                        SatelliteIsmModel::new_with_effective_sigmas(
                            1.0e16, 1.0e16, 0.0, 0.0, 1.0e16, 1.0e16,
                        ),
                    ),
                ],
                vec![],
            ),
        ),
    ];
    for (label, bad_ism) in &bad_ratio_isms {
        for algorithm in [
            AraimAlgorithm::Conservative,
            AraimAlgorithm::MaastAutomatic,
            AraimAlgorithm::AddFirstPass,
        ] {
            assert_eq!(
                araim_with_algorithm(&geometry, bad_ism, &base_alloc, algorithm),
                Err(AraimError::InvalidIsm),
                "{algorithm:?} {label}"
            );
        }
    }

    // 3. Nonzero integrity and continuity budgets below 1e-100 -> InvalidAllocation.
    let invalid_allocs = [
        (
            "phmi_total_1e-101",
            IntegrityAllocation {
                phmi_total: 1.0e-101,
                phmi_vert: 1.0e-101,
                phmi_hor: 0.0,
                pfa_hor: 0.0,
                p_threshold_unmonitored: 0.0,
                ..base_alloc
            },
        ),
        (
            "phmi_vert_1e-101",
            IntegrityAllocation {
                phmi_vert: 1.0e-101,
                ..base_alloc
            },
        ),
        (
            "phmi_hor_1e-320",
            IntegrityAllocation {
                phmi_hor: 1.0e-320,
                ..base_alloc
            },
        ),
        (
            "phmi_subnormal_min",
            IntegrityAllocation {
                phmi_total: 2.0 * f64::from_bits(1),
                phmi_vert: f64::from_bits(1),
                phmi_hor: f64::from_bits(1),
                pfa_vert: 0.0,
                pfa_hor: 0.0,
                p_threshold_unmonitored: 0.0,
                max_fault_order: 0,
                ..base_alloc
            },
        ),
        (
            "pfa_vert_1e-101",
            IntegrityAllocation {
                pfa_vert: 1.0e-101,
                ..base_alloc
            },
        ),
        (
            "pfa_hor_1e-101",
            IntegrityAllocation {
                pfa_hor: 1.0e-101,
                ..base_alloc
            },
        ),
        (
            "p_thres_1e-101",
            IntegrityAllocation {
                p_threshold_unmonitored: 1.0e-101,
                ..base_alloc
            },
        ),
        (
            "p_emt_1e-101",
            IntegrityAllocation {
                p_emt: 1.0e-101,
                ..base_alloc
            },
        ),
    ];
    for (label, bad_alloc) in &invalid_allocs {
        for algorithm in [
            AraimAlgorithm::Conservative,
            AraimAlgorithm::MaastAutomatic,
            AraimAlgorithm::AddFirstPass,
        ] {
            assert_eq!(
                araim_with_algorithm(&geometry, &base_ism, bad_alloc, algorithm),
                Err(AraimError::InvalidAllocation),
                "{algorithm:?} {label}"
            );
        }
    }

    for tiny in [1.0e-101, f64::from_bits(1)] {
        let bad_enum_alloc = IntegrityAllocation {
            p_threshold_unmonitored: tiny,
            ..base_alloc
        };
        assert_eq!(
            enumerate_fault_modes(&geometry, &base_ism, &bad_enum_alloc),
            Err(AraimError::InvalidAllocation)
        );
    }
}

#[test]
fn oracle_fixture_portable_math_shim_intercepts_transcendentals() {
    let fixture: serde_json::Value = serde_json::from_str(FIXTURE).expect("valid fixture");
    let shim = &fixture["provenance"]["portable_math_shim"];
    assert_eq!(shim["crate"].as_str(), Some("geometry-oracle-math"));
    assert_eq!(shim["libm_version"].as_str(), Some("0.2.16"));
    let counts = &shim["intercepted_functions"];
    for name in [
        "exp", "expm1", "log", "log1p", "log2", "pow", "sin", "cos", "asin", "cosh",
    ] {
        assert!(
            counts[name].as_u64().is_some_and(|count| count > 0),
            "{name} not served by the libm 0.2.16 shim in araim_oracles.json"
        );
    }
}

#[test]
fn full_enumeration_bound_holds_for_all_enumerable_matrix_cases() {
    let document: serde_json::Value = serde_json::from_str(ADD_MATRIX).expect("valid matrix");
    let cases = document["cases"].as_array().expect("cases array");
    let mut checked = 0usize;

    for case in cases {
        let n_sat = case["n_sat"].as_u64().unwrap() as usize;
        let n_const = case["n_const"].as_u64().unwrap() as usize;
        if n_sat + n_const > 15 {
            continue;
        }
        checked += 1;
        let name = case["name"].as_str().unwrap();
        let (geometry, ism, allocation) = matrix_case_from_json(case);

        // Collect all positive-probability primary events and their excluded row bitmasks.
        let mut ev_probs = Vec::new();
        let mut ev_masks = Vec::new();
        for (row_idx, row) in geometry.rows.iter().enumerate() {
            let p_sat = ism
                .satellites
                .iter()
                .find(|s| s.id == row.id)
                .map(|s| s.p_sat)
                .unwrap_or_else(|| {
                    ism.constellations
                        .iter()
                        .find(|c| c.system == row.system)
                        .unwrap()
                        .default_sat
                        .p_sat
                });
            if p_sat > 0.0 {
                ev_probs.push(p_sat);
                ev_masks.push(1u32 << row_idx);
            }
        }
        for c in &ism.constellations {
            if c.p_const > 0.0 {
                let mut mask = 0u32;
                for (row_idx, row) in geometry.rows.iter().enumerate() {
                    if row.system == c.system {
                        mask |= 1u32 << row_idx;
                    }
                }
                ev_probs.push(c.p_const);
                ev_masks.push(mask);
            }
        }

        let algorithms: &[AraimAlgorithm] = if case.get("automatic_reference").is_some() {
            &[AraimAlgorithm::Conservative, AraimAlgorithm::MaastAutomatic]
        } else {
            &[AraimAlgorithm::Conservative]
        };

        for &algorithm in algorithms {
            let detailed = araim_detailed(&geometry, &ism, &allocation, algorithm).unwrap();
            let result = &detailed.result;
            assert!(result.available, "{name} {algorithm:?}");

            // Build bitmasks for active monitored modes.
            let mut active_masks = Vec::new();
            let mut active_modes = Vec::new();
            for (mode, &status) in result
                .fault_modes
                .iter()
                .zip(&detailed.mode_statuses)
                .skip(1)
            {
                if status != FaultModeStatus::Monitored {
                    continue;
                }
                let mut mask = 0u32;
                for (row_idx, row) in geometry.rows.iter().enumerate() {
                    if mode.excluded_constellation == Some(row.system)
                        || mode.excluded.contains(&row.id)
                    {
                        mask |= 1u32 << row_idx;
                    }
                }
                active_masks.push(mask);
                active_modes.push(mode);
            }

            // Evaluate the exact full 2^N_events threat model without consolidation shortcuts.
            let n_pos = ev_probs.len();
            let mut prob_sum = 0.0_f64;
            let mut p_uncovered = 0.0_f64;
            let mut risk_v_full = 0.0_f64;
            let mut risk_e_full = 0.0_f64;
            let mut risk_n_full = 0.0_f64;

            let ff = &result.fault_modes[0];
            let p0: f64 = ev_probs.iter().map(|&p| 1.0 - p).product();
            prob_sum += p0;
            if allocation.phmi_vert > 0.0 {
                risk_v_full +=
                    2.0 * normal_q((result.vpl_m - ff.bias_enu_m[2]) / ff.sigma_int_enu_m[2]);
            }
            if allocation.phmi_hor > 0.0 {
                risk_e_full +=
                    2.0 * normal_q((result.hpl_m - ff.bias_enu_m[0]) / ff.sigma_int_enu_m[0]);
                risk_n_full +=
                    2.0 * normal_q((result.hpl_m - ff.bias_enu_m[1]) / ff.sigma_int_enu_m[1]);
            }

            for bits in 1u32..(1u32 << n_pos) {
                let mut prior = 1.0_f64;
                let mut fault_mask = 0u32;
                for bit_i in 0..n_pos {
                    if (bits >> bit_i) & 1 == 1 {
                        prior *= ev_probs[bit_i];
                        fault_mask |= ev_masks[bit_i];
                    } else {
                        prior *= 1.0 - ev_probs[bit_i];
                    }
                }
                prob_sum += prior;

                let mut best_v = 1.0_f64;
                let mut best_e = 1.0_f64;
                let mut best_n = 1.0_f64;
                let mut covered = false;
                for (&mon_mask, mode) in active_masks.iter().zip(&active_modes) {
                    if (fault_mask & mon_mask) == fault_mask {
                        covered = true;
                        if allocation.phmi_vert > 0.0 {
                            let uv = (result.vpl_m - mode.threshold_enu_m[2] - mode.bias_enu_m[2])
                                / mode.sigma_int_enu_m[2];
                            let qv = if uv <= 0.0 { 1.0 } else { normal_q(uv) };
                            best_v = best_v.min(qv);
                        }
                        if allocation.phmi_hor > 0.0 {
                            let ue = (result.hpl_m - mode.threshold_enu_m[0] - mode.bias_enu_m[0])
                                / mode.sigma_int_enu_m[0];
                            let un = (result.hpl_m - mode.threshold_enu_m[1] - mode.bias_enu_m[1])
                                / mode.sigma_int_enu_m[1];
                            let qe = if ue <= 0.0 { 1.0 } else { normal_q(ue) };
                            let qn = if un <= 0.0 { 1.0 } else { normal_q(un) };
                            best_e = best_e.min(qe);
                            best_n = best_n.min(qn);
                        }
                    }
                }
                if covered {
                    if allocation.phmi_vert > 0.0 {
                        risk_v_full += prior * best_v;
                    }
                    if allocation.phmi_hor > 0.0 {
                        risk_e_full += prior * best_e;
                        risk_n_full += prior * best_n;
                    }
                } else {
                    p_uncovered += prior;
                }
            }

            assert_close(prob_sum, 1.0, 1.0e-12);
            assert!(
                result.p_unmonitored + 1.0e-15 >= p_uncovered,
                "{name} {algorithm:?}: reported p_unmonitored ({:.12e}) < exact uncovered mass ({:.12e})",
                result.p_unmonitored,
                p_uncovered
            );
            let phmi_budget = allocation.phmi_vert + allocation.phmi_hor;
            let total_full_risk = risk_v_full + risk_e_full + risk_n_full + p_uncovered;
            assert!(
                total_full_risk <= phmi_budget * (1.0 + 1.0e-9),
                "{name} {algorithm:?}: full 2^N integrity risk {total_full_risk:.12e} exceeded budget {phmi_budget:.12e}"
            );
        }
    }
    assert_eq!(checked, 9, "expected all 9 enumerable matrix cases");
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

fn evaluate_integrity_lhs(
    result: &AraimResult,
    statuses: &[FaultModeStatus],
    axis: usize,
    y_m: f64,
) -> f64 {
    let ff = &result.fault_modes[0];
    let mut total = 2.0 * normal_q((y_m - ff.bias_enu_m[axis]) / ff.sigma_int_enu_m[axis]);
    for (mode, &status) in result.fault_modes.iter().zip(statuses).skip(1) {
        if status != FaultModeStatus::Monitored {
            continue;
        }
        let u =
            (y_m - mode.threshold_enu_m[axis] - mode.bias_enu_m[axis]) / mode.sigma_int_enu_m[axis];
        let tail = if u <= 0.0 { 1.0 } else { normal_q(u) };
        total += mode.prior * tail;
    }
    total
}

fn find_matrix_case<'a>(document: &'a serde_json::Value, name: &str) -> &'a serde_json::Value {
    document["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .find(|case| case["name"].as_str() == Some(name))
        .unwrap_or_else(|| panic!("missing matrix case {name}"))
}

fn matrix_case_from_json(case: &serde_json::Value) -> (AraimGeometry, Ism, IntegrityAllocation) {
    let n = case["n_sat"].as_u64().unwrap() as usize;
    let nc = case["n_const"].as_u64().unwrap() as usize;
    let p_sat = case["p_sat"].as_f64().unwrap();
    let p_const = case["p_const"].as_f64().unwrap();
    let bias = case["bias_m"].as_f64().unwrap();
    let oracle = &case["add_reference"];

    let systems = [GnssSystem::Gps, GnssSystem::Galileo, GnssSystem::BeiDou];
    let sys_idx: Vec<usize> = case
        .get("system_index")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().map(|x| x.as_u64().unwrap() as usize).collect())
        .unwrap_or_else(|| (0..n).map(|i| i % nc).collect());
    let prns: Vec<u8> = case
        .get("prn")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().map(|x| x.as_u64().unwrap() as u8).collect())
        .unwrap_or_else(|| {
            let mut counts = [0_u8; 3];
            sys_idx
                .iter()
                .map(|&s| {
                    counts[s] += 1;
                    counts[s]
                })
                .collect()
        });

    let mut rows = Vec::with_capacity(n);
    let mut satellites = Vec::with_capacity(n);
    for i in 0..n {
        let system = systems[sys_idx[i]];
        let id = sat(system, prns[i]);
        let design = &oracle["design_bits"][i];
        rows.push(AraimRow {
            id,
            line_of_sight: LineOfSight::new(
                -reference_value(&design[2]),
                -reference_value(&design[0]),
                -reference_value(&design[1]),
            ),
            system,
            elevation_rad: reference_value(&oracle["elevation_bits"][i]),
        });
        satellites.push(SatelliteIsm::new_with_effective_sigmas(
            id,
            0.75,
            0.5,
            bias,
            p_sat,
            reference_value(&oracle["sigma_i_bits"][i]),
            reference_value(&oracle["sigma_a_bits"][i]),
        ));
    }

    let clock_systems = systems[..nc].to_vec();
    let defaults = clock_systems
        .iter()
        .map(|&system| {
            ConstellationIsm::new(
                system,
                p_const,
                SatelliteIsmModel::new(0.75, 0.5, bias, p_sat),
            )
        })
        .collect();
    let geometry = AraimGeometry {
        rows,
        receiver: receiver(),
        clock_systems,
        ut1_degraded: None,
    };
    let mut allocation = IntegrityAllocation::lpv_200();
    allocation.max_fault_order = case["max_fault_order"].as_u64().unwrap() as usize;
    allocation.p_threshold_unmonitored = case["p_threshold_unmonitored"].as_f64().unwrap();
    if let Some(v) = case.get("phmi_vert").and_then(|x| x.as_f64()) {
        allocation.phmi_vert = v;
    }
    if let Some(v) = case.get("phmi_hor").and_then(|x| x.as_f64()) {
        allocation.phmi_hor = v;
    }
    if let Some(v) = case.get("pfa_vert").and_then(|x| x.as_f64()) {
        allocation.pfa_vert = v;
    }
    if let Some(v) = case.get("pfa_hor").and_then(|x| x.as_f64()) {
        allocation.pfa_hor = v;
    }
    (geometry, Ism::new(defaults, satellites), allocation)
}

fn assert_add_truth(
    result: &AraimResult,
    oracle: &serde_json::Value,
    statuses: Option<&[FaultModeStatus]>,
) {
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
    let mass_bound = probability_rel * decimal(&oracle["p_fault"]).max(1.0e-30);
    let unmonitored = decimal(&oracle["p_unmonitored"]);
    assert_close(result.p_unmonitored, unmonitored, mass_bound);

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
    if let Some(sig_h) = oracle.get("sigma_acc_h_m") {
        assert_close(
            result.sigma_acc_h_m,
            decimal(sig_h),
            matrix_rel * metric_scale,
        );
    }

    let budget = (9.8e-8 + 2.0e-9 - unmonitored).max(1.0e-12);
    let risk_rel = mass_bound / budget + probability_rel;
    let coordinate_bound = |axis, key| {
        let root = decimal(&oracle[key]);
        let sensitivity = oracle["relative_risk_to_pl_m"][axis].as_f64().unwrap();
        matrix_rel * (2.0 * metric_scale + root)
            + 2.0 * risk_rel * sensitivity
            + 5e-15
            + 16.0 * f64::EPSILON * root.max(1.0)
    };

    if oracle["vpl_root_m"].as_str() == Some("inf") {
        assert_eq!(result.vpl_m, f64::INFINITY);
    } else {
        let vertical_bound = coordinate_bound(2, "vpl_root_m");
        assert_close(result.vpl_m, decimal(&oracle["vpl_root_m"]), vertical_bound);
    }

    if oracle["hpl_root_m"].as_str() == Some("inf") {
        assert_eq!(result.hpl_m, f64::INFINITY);
    } else {
        let horizontal_bound = libm::hypot(
            coordinate_bound(0, "east_pl_root_m"),
            coordinate_bound(1, "north_pl_root_m"),
        );
        assert_close(
            result.hpl_m,
            decimal(&oracle["hpl_root_m"]),
            horizontal_bound,
        );
    }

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
        assert_close(mode.prior, prior, probability_rel * prior.max(1.0e-30));
        assert_eq!(mode.monitorable, expected["monitorable"].as_bool().unwrap());
        if let (Some(actual_statuses), Some(expected_status)) =
            (statuses, expected.get("status").and_then(|s| s.as_str()))
        {
            let expected_enum = match expected_status {
                "Monitored" => FaultModeStatus::Monitored,
                "Unmonitorable" => FaultModeStatus::Unmonitorable,
                "RemovedInAllocation" => FaultModeStatus::RemovedInAllocation,
                other => panic!("unexpected status {other}"),
            };
            assert_eq!(actual_statuses[index], expected_enum, "mode {index}");
        }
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
        } else {
            assert_eq!(mode.sigma_int_enu_m, [f64::INFINITY; 3], "mode {index}");
            assert_eq!(mode.bias_enu_m, [f64::INFINITY; 3], "mode {index}");
            assert_eq!(mode.threshold_enu_m, [f64::INFINITY; 3], "mode {index}");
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

fn reverse_geometry_and_ism(geometry: &AraimGeometry, ism: &Ism) -> (AraimGeometry, Ism) {
    let mut g = geometry.clone();
    g.rows.reverse();
    g.clock_systems.reverse();
    let mut i = ism.clone();
    i.constellations.reverse();
    i.satellites.reverse();
    (g, i)
}

fn rotate_geometry_and_ism(
    geometry: &AraimGeometry,
    ism: &Ism,
    shift: usize,
) -> (AraimGeometry, Ism) {
    let mut g = geometry.clone();
    if !g.rows.is_empty() {
        let k = shift % g.rows.len();
        g.rows.rotate_left(k);
    }
    let mut i = ism.clone();
    if !i.satellites.is_empty() {
        let k = shift % i.satellites.len();
        i.satellites.rotate_left(k);
    }
    (g, i)
}

fn shuffle_geometry_and_ism(
    geometry: &AraimGeometry,
    ism: &Ism,
    mut seed: u64,
) -> (AraimGeometry, Ism) {
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut g = geometry.clone();
    for i in (1..g.rows.len()).rev() {
        let j = (next() as usize) % (i + 1);
        g.rows.swap(i, j);
    }
    let mut i = ism.clone();
    for k in (1..i.satellites.len()).rev() {
        let j = (next() as usize) % (k + 1);
        i.satellites.swap(k, j);
    }
    (g, i)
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
    let rows = APP_D_V3_0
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
    let satellites = APP_D_V3_0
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

fn app_d_v3_1_ism(p_const: f64) -> Ism {
    app_d_v3_1_ism_with_priors(1.0e-5, p_const)
}

fn app_d_v3_1_ism_with_priors(p_sat: f64, p_const: f64) -> Ism {
    let constellations = [GnssSystem::Gps, GnssSystem::Galileo]
        .into_iter()
        .map(|system| {
            ConstellationIsm::new(
                system,
                p_const,
                SatelliteIsmModel::new(0.75, 0.5, 0.5, p_sat),
            )
        })
        .collect();
    let satellites = APP_D_V3_0
        .iter()
        .zip(APP_D_V3_1_CINT)
        .zip(APP_D_V3_1_CACC)
        .map(|((&(system, prn, _, _, _), cint), cacc)| {
            SatelliteIsm::new_with_effective_sigmas(
                sat(system, prn),
                0.75,
                0.5,
                0.5,
                p_sat,
                cint.sqrt(),
                cacc.sqrt(),
            )
        })
        .collect();
    Ism::new(constellations, satellites)
}

fn app_d_one_constellation_ism(p_const: f64) -> Ism {
    let satellites = APP_D_V3_0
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
