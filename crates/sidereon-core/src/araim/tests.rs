//! ARAIM tests from public MHSS equations and published ARAIM references.
//! External anchors are the LPV-200 allocation from Blanch et al. (2015) and
//! EU-US WG-C Milestone 3 Report (Final Version, February 25, 2016), the WG-C
//! Reference Airborne Algorithm Description Document (Version 3.0, November 15,
//! 2017, Appendix D, and Version 3.1, June 20, 2019, Appendix D),
//! hand-worked S-matrix values, closed-form fault-free PL, and analytic fault
//! mass. Appendix D assertions pin ADD Eqs. (31)–(33), (38), (42) (v3.0) /
//! Eqs. (33)–(35), (40), (44) (v3.1), and the published intermediate values
//! in Eq. (77) (v3.0) / Eq. (83) (v3.1). Synthetic geometries below are
//! regression cases for mode handling only.

use super::fault_modes::enumerate_fault_modes;
use super::ism::{ConstellationIsm, Ism, SatelliteIsm, SatelliteIsmModel};
use super::protection::{gain_matrix_enu, metric_bias, metric_sigma};
use super::{
    araim, araim_detailed, araim_with_algorithm, AraimAlgorithm, AraimError, AraimGeometry,
    AraimRow, FaultMode, IntegrityAllocation,
};
use crate::astro::math::least_squares::Status;
use crate::astro::math::special::normal_q_inv;
use crate::dop::{ecef_to_enu_rotation, line_of_sight_from_az_el_deg, LineOfSight};
use crate::frame::{ItrfPositionM, Wgs84Geodetic};
use crate::id::{GnssSatelliteId, GnssSystem};
use crate::quality::{raim_fde_design, RangeFdeOptions, RangeFdeRow};
use crate::spp::{EphemerisSource, ReceiverSolution, SolutionMetadata};

const INV_SQRT_3: f64 = 0.577_350_269_189_625_8;
const WG_C_SIGMA_URA_M: f64 = 0.75;
const WG_C_SIGMA_URE_M: f64 = 0.5;
const WG_C_B_NOM_M: f64 = 0.75;
const WG_C_EXAMPLE_B_NOM_M: f64 = 0.5;
const WG_C_P_SAT: f64 = 1.0e-5;
const WG_C_P_CONST_GPS: f64 = 0.0;
const WG_C_P_CONST_GAL: f64 = 1.0e-4;
const WG_C_EXAMPLE_P_CONST: f64 = 1.0e-4;
const WG_C_LPV_200_PHMI_TOTAL: f64 = 1.0e-7;
const WG_C_LPV_200_PHMI_VERT: f64 = 9.8e-8;
const WG_C_LPV_200_PHMI_HOR: f64 = 2.0e-9;
const WG_C_LPV_200_PFA_VERT: f64 = 3.9e-6;
const WG_C_LPV_200_PFA_HOR: f64 = 9.0e-8;
const WG_C_LPV_200_PTHRES: f64 = 8.0e-8;
const WG_C_LPV_200_PEMT: f64 = 1.0e-5;
const PL_REFERENCE_TOL_M: f64 = 0.05;
const SIGMA_REFERENCE_TOL_M: f64 = 0.02;
const WG_C_INTERMEDIATE_TOL_M: f64 = 5.0e-4;
const WG_C_ADD_V3_ROWS: [(GnssSystem, u8, [f64; 3], f64, f64); 10] = [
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
fn add_fault_free_only_reduces_to_closed_form_pl() {
    let geometry = gps_geometry();
    let ism = Ism::new(
        vec![ConstellationIsm::new(
            GnssSystem::Gps,
            0.0,
            SatelliteIsmModel::new(2.0, 1.0, 0.25, 0.0),
        )],
        Vec::new(),
    );
    let allocation = IntegrityAllocation {
        phmi_total: 1.0e-7,
        phmi_vert: WG_C_LPV_200_PHMI_VERT,
        phmi_hor: WG_C_LPV_200_PHMI_HOR,
        pfa_vert: WG_C_LPV_200_PFA_VERT,
        pfa_hor: WG_C_LPV_200_PFA_HOR,
        p_threshold_unmonitored: 0.0,
        p_emt: WG_C_LPV_200_PEMT,
        max_fault_order: 0,
    };

    let result = araim_with_algorithm(&geometry, &ism, &allocation, AraimAlgorithm::AddFirstPass)
        .expect("fault-free ADD");
    let fault_free = &result.fault_modes[0];
    let k = normal_q_inv(allocation.phmi_vert * 0.5).expect("valid PHMI");
    let expected_vpl = k * fault_free.sigma_int_enu_m[2] + fault_free.bias_enu_m[2];
    assert_abs_diff(result.vpl_m, expected_vpl, 1.0e-9);

    let k_h = normal_q_inv(allocation.phmi_hor * 0.25).expect("valid PHMI");
    let expected_e = k_h * fault_free.sigma_int_enu_m[0] + fault_free.bias_enu_m[0];
    let expected_n = k_h * fault_free.sigma_int_enu_m[1] + fault_free.bias_enu_m[1];
    let expected_hpl = (expected_e * expected_e + expected_n * expected_n).sqrt();
    assert_abs_diff(result.hpl_m, expected_hpl, 1.0e-9);
    assert_eq!(result.emt_m, 0.0);
    assert!(result.available);
    assert!(result.availability);
}

#[test]
fn weight_zeroed_gain_matches_row_deleted_wls() {
    let geometry = gps_geometry_with_extra_row();
    let weights = vec![0.0, 1.0, 1.0, 1.0, 1.0];
    let gain_zeroed = gain_matrix_enu(&geometry, &weights).expect("zeroed gain");

    let deleted_geometry = AraimGeometry {
        rows: geometry.rows[1..].to_vec(),
        receiver: geometry.receiver,
        clock_systems: geometry.clock_systems.clone(),
        ut1_degraded: None,
    };
    let deleted_weights = vec![1.0; deleted_geometry.rows.len()];
    let gain_deleted = gain_matrix_enu(&deleted_geometry, &deleted_weights).expect("deleted gain");

    for coord in 0..3 {
        assert_eq!(gain_zeroed.enu_rows[coord][0], 0.0);
        for idx in 1..geometry.rows.len() {
            assert_abs_diff(
                gain_zeroed.enu_rows[coord][idx],
                gain_deleted.enu_rows[coord][idx - 1],
                2.0e-12,
            );
        }
    }

    let residuals = [0.0, 0.4, -0.2, 0.7, -0.1];
    let enu_from_gain = [
        dot(&gain_zeroed.enu_rows[0], &residuals),
        dot(&gain_zeroed.enu_rows[1], &residuals),
        dot(&gain_zeroed.enu_rows[2], &residuals),
    ];
    let fde_rows: Vec<RangeFdeRow> = geometry.rows[1..]
        .iter()
        .zip(residuals[1..].iter())
        .map(|(row, &residual_m)| RangeFdeRow {
            id: row.id.to_string(),
            residual_m,
            design_row: vec![
                -row.line_of_sight.e_x,
                -row.line_of_sight.e_y,
                -row.line_of_sight.e_z,
                1.0,
            ],
            weight: 1.0,
        })
        .collect();
    let fit = raim_fde_design(
        &fde_rows,
        &RangeFdeOptions {
            max_exclusions: 0,
            ..RangeFdeOptions::default()
        },
    )
    .expect("row-deleted WLS");
    let r = ecef_to_enu_rotation(geometry.receiver.lat_rad, geometry.receiver.lon_rad);
    let dx = &fit.state_correction;
    let enu_from_wls = [
        r[0][0] * dx[0] + r[0][1] * dx[1] + r[0][2] * dx[2],
        r[1][0] * dx[0] + r[1][1] * dx[1] + r[1][2] * dx[2],
        r[2][0] * dx[0] + r[2][1] * dx[1] + r[2][2] * dx[2],
    ];
    for coord in 0..3 {
        assert_abs_diff(enu_from_gain[coord], enu_from_wls[coord], 2.0e-12);
    }
}

#[test]
fn fault_modes_are_prior_ordered_and_pinned() {
    let geometry = mixed_geometry_for_enumeration();
    let ism = Ism::new(
        vec![
            ConstellationIsm::new(
                GnssSystem::Gps,
                1.0e-3,
                SatelliteIsmModel::new(2.0, 1.0, 0.0, 0.01),
            ),
            ConstellationIsm::new(
                GnssSystem::Galileo,
                2.0e-3,
                SatelliteIsmModel::new(2.0, 1.0, 0.0, 0.03),
            ),
        ],
        vec![SatelliteIsm::new(
            sat(GnssSystem::Gps, 2),
            2.0,
            1.0,
            0.0,
            0.02,
        )],
    );
    let allocation = IntegrityAllocation {
        phmi_total: 1.0e-7,
        phmi_vert: WG_C_LPV_200_PHMI_VERT,
        phmi_hor: WG_C_LPV_200_PHMI_HOR,
        pfa_vert: WG_C_LPV_200_PFA_VERT,
        pfa_hor: WG_C_LPV_200_PFA_HOR,
        p_threshold_unmonitored: 0.0,
        p_emt: WG_C_LPV_200_PEMT,
        max_fault_order: 2,
    };

    let modes = enumerate_fault_modes(&geometry, &ism, &allocation).expect("fault modes");
    assert_eq!(modes.len(), 16);
    assert_eq!(modes[0].excluded, Vec::<GnssSatelliteId>::new());
    assert_eq!(modes[1].excluded, vec![sat(GnssSystem::Galileo, 1)]);
    assert_eq!(modes[2].excluded, vec![sat(GnssSystem::Gps, 2)]);
    assert_eq!(modes[3].excluded, vec![sat(GnssSystem::Gps, 1)]);
    assert_eq!(modes[4].excluded_constellation, Some(GnssSystem::Galileo));
    assert_eq!(modes[5].excluded_constellation, Some(GnssSystem::Gps));
    assert_eq!(
        modes[6].excluded,
        vec![sat(GnssSystem::Gps, 2), sat(GnssSystem::Galileo, 1)]
    );
    assert_eq!(
        modes[7].excluded,
        vec![sat(GnssSystem::Gps, 1), sat(GnssSystem::Galileo, 1)]
    );
    assert_eq!(
        modes[8].excluded,
        vec![sat(GnssSystem::Gps, 1), sat(GnssSystem::Gps, 2)]
    );
    // ADD v3.0 Eq. (2) includes every unselected primary event's `(1 - p)`.
    assert_abs_diff(modes[6].prior, 0.000_592_219_188, 1.0e-18);
    assert_abs_diff(modes[7].prior, 0.000_293_118_588, 1.0e-18);
    assert_abs_diff(modes[8].prior, 0.000_193_418_388, 1.0e-18);
    assert!(modes[9..]
        .iter()
        .all(|mode| mode.excluded_constellation.is_some()));
    assert_abs_diff(modes[8].prior, 0.000_193_418_388, 1.0e-18);
}

#[test]
fn constellation_fault_modes_drop_excluded_clock_and_stay_monitorable() {
    let geometry = reference_gps_galileo_geometry();
    let ism = reference_gps_galileo_ism();
    let allocation = IntegrityAllocation::lpv_200();

    let result = araim(&geometry, &ism, &allocation).expect("GPS plus Galileo ARAIM");

    assert!(result.availability);
    assert!(result.hpl_m.is_finite());
    assert!(result.vpl_m.is_finite());
    assert!(result.p_unmonitored <= allocation.p_threshold_unmonitored);
    let galileo_constellation = result
        .fault_modes
        .iter()
        .find(|mode| mode.excluded_constellation == Some(GnssSystem::Galileo))
        .expect("Galileo constellation mode");
    assert!(galileo_constellation.monitorable);
}

#[test]
fn araim_availability_distinguishes_budget_support_from_bad_input() {
    let allocation = IntegrityAllocation::lpv_200();

    let sparse_result =
        araim(&gps_geometry(), &reference_gps_ism(), &allocation).expect("sparse ARAIM result");
    assert!(!sparse_result.available);
    assert!(!sparse_result.availability);
    assert!(sparse_result.hpl_m.is_infinite());
    assert!(sparse_result.vpl_m.is_infinite());
    assert!(sparse_result.p_unmonitored > allocation.p_threshold_unmonitored);

    let full_result = araim(&reference_gps_geometry(), &reference_gps_ism(), &allocation)
        .expect("full ARAIM result");
    assert!(full_result.available);
    assert!(full_result.availability);

    let mut bad_geometry = reference_gps_geometry();
    bad_geometry.rows[0].line_of_sight.e_x = f64::NAN;
    let error = araim(&bad_geometry, &reference_gps_ism(), &allocation)
        .expect_err("NaN LOS remains invalid input");
    assert_eq!(error, AraimError::InsufficientGeometry);
}

#[test]
fn lpv_200_allocation_matches_wg_c_baseline() {
    let allocation = IntegrityAllocation::lpv_200();
    assert_abs_diff(allocation.phmi_total, WG_C_LPV_200_PHMI_TOTAL, 0.0);
    assert_abs_diff(allocation.phmi_vert, WG_C_LPV_200_PHMI_VERT, 0.0);
    assert_abs_diff(allocation.phmi_hor, WG_C_LPV_200_PHMI_HOR, 0.0);
    assert_abs_diff(allocation.pfa_vert, WG_C_LPV_200_PFA_VERT, 0.0);
    assert_abs_diff(allocation.pfa_hor, WG_C_LPV_200_PFA_HOR, 0.0);
    assert_abs_diff(allocation.p_threshold_unmonitored, WG_C_LPV_200_PTHRES, 0.0);
    assert_abs_diff(allocation.p_emt, WG_C_LPV_200_PEMT, 0.0);
    assert!(phmi_split_fits_total(
        allocation.phmi_vert,
        allocation.phmi_hor,
        allocation.phmi_total
    ));
}

#[test]
fn allocation_rejects_phmi_split_above_total() {
    let mut allocation = IntegrityAllocation::lpv_200();
    allocation.phmi_vert = 1.0e-7;
    allocation.phmi_hor = 1.0e-7;
    let error = araim(&reference_gps_geometry(), &reference_gps_ism(), &allocation)
        .expect_err("invalid PHMI split");
    assert_eq!(error, AraimError::InvalidAllocation);
}

#[test]
fn wg_c_add_v3_numerical_example_matches_published_pls() {
    let allocation = IntegrityAllocation::lpv_200();
    let result = araim(
        &wg_c_add_v3_numerical_example_geometry(),
        &wg_c_add_v3_numerical_example_ism(),
        &allocation,
    )
    .expect("WG-C ADD v3.0 Appendix D ARAIM");

    assert!(result.availability);
    let n_fault_modes = result.fault_modes.len() - 1;
    assert_eq!(n_fault_modes, 12);
    let k_fa_3 =
        normal_q_inv(allocation.pfa_vert / (2.0 * n_fault_modes as f64)).expect("valid PFA");
    assert_abs_diff(k_fa_3, 5.1083, WG_C_INTERMEDIATE_TOL_M);
    assert_constellation_intermediates(&result, GnssSystem::Gps, k_fa_3, 2.5760, 1.5307, 2.8935);
    assert_constellation_intermediates(
        &result,
        GnssSystem::Galileo,
        k_fa_3,
        2.5577,
        1.5292,
        2.0875,
    );
    assert_abs_diff(result.vpl_m, 19.2, PL_REFERENCE_TOL_M);
    // ADD v3.0 Appendix D prints HPL rounded to 0.1 m from a 0.05 m per-axis
    // upper-endpoint search (up to sqrt(2)*0.05 + 0.05 ≈ 0.12 m above the exact root).
    assert_abs_diff(result.hpl_m, 14.5, 0.10);
    assert_abs_diff(result.emt_m, 7.8, PL_REFERENCE_TOL_M);
    assert_abs_diff(result.sigma_acc_v_m, 1.47, SIGMA_REFERENCE_TOL_M);
}

#[test]
fn wg_c_add_v3_1_numerical_example_matches_published_pls() {
    // WG-C Reference ADD v3.1 (June 20, 2019), Appendix D Eqs. (79)-(84), pp. 30-31.
    const V3_1_CINT: [f64; 10] = [
        3.2899, 1.2792, 0.7901, 1.4430, 1.1847, 0.7737, 0.8233, 0.7962, 0.7871, 1.2166,
    ];
    const V3_1_CACC: [f64; 10] = [
        2.9774, 0.9667, 0.4776, 1.1305, 0.8722, 0.4612, 0.5108, 0.4837, 0.4746, 0.9041,
    ];
    let model = SatelliteIsmModel::new(
        WG_C_SIGMA_URA_M,
        WG_C_SIGMA_URE_M,
        WG_C_EXAMPLE_B_NOM_M,
        WG_C_P_SAT,
    );
    let satellites = WG_C_ADD_V3_ROWS
        .into_iter()
        .zip(V3_1_CINT)
        .zip(V3_1_CACC)
        .map(|(((system, prn, _, _, _), cint), cacc)| {
            SatelliteIsm::new_with_effective_sigmas(
                sat(system, prn),
                WG_C_SIGMA_URA_M,
                WG_C_SIGMA_URE_M,
                WG_C_EXAMPLE_B_NOM_M,
                WG_C_P_SAT,
                cint.sqrt(),
                cacc.sqrt(),
            )
        })
        .collect();
    let ism = Ism::new(
        vec![
            ConstellationIsm::new(GnssSystem::Gps, WG_C_EXAMPLE_P_CONST, model),
            ConstellationIsm::new(GnssSystem::Galileo, WG_C_EXAMPLE_P_CONST, model),
        ],
        satellites,
    );
    let allocation = IntegrityAllocation::lpv_200();
    let result = araim(&wg_c_add_v3_numerical_example_geometry(), &ism, &allocation)
        .expect("WG-C ADD v3.1 Appendix D ARAIM");

    assert!(result.availability);
    let n_fault_modes = result.fault_modes.len() - 1;
    assert_eq!(n_fault_modes, 12);
    let k_fa_3 =
        normal_q_inv(allocation.pfa_vert / (2.0 * n_fault_modes as f64)).expect("valid PFA");
    assert_abs_diff(k_fa_3, 5.1083, WG_C_INTERMEDIATE_TOL_M);
    assert_constellation_intermediates(&result, GnssSystem::Gps, k_fa_3, 2.4600, 1.4290, 2.8915);
    assert_constellation_intermediates(
        &result,
        GnssSystem::Galileo,
        k_fa_3,
        2.4359,
        1.4217,
        2.0875,
    );
    assert_abs_diff(result.vpl_m, 18.3, PL_REFERENCE_TOL_M);
    assert_abs_diff(result.hpl_m, 13.45, PL_REFERENCE_TOL_M);
    assert_abs_diff(result.emt_m, 7.2998, WG_C_INTERMEDIATE_TOL_M);
    assert_abs_diff(result.sigma_acc_v_m, 1.3694, WG_C_INTERMEDIATE_TOL_M);
}

#[test]
fn synthetic_lpv_200_modes_are_regression_pinned() {
    let allocation = IntegrityAllocation::lpv_200();

    let gps_result = araim(&reference_gps_geometry(), &reference_gps_ism(), &allocation)
        .expect("GPS-only LPV-200 ARAIM");
    assert!(gps_result.availability);
    assert_eq!(
        monitored_mode_keys(&gps_result),
        (1..=6)
            .map(|prn| sat(GnssSystem::Gps, prn).to_string())
            .collect::<Vec<_>>()
    );

    let mixed_result = araim(
        &reference_gps_galileo_geometry(),
        &reference_gps_galileo_ism(),
        &allocation,
    )
    .expect("GPS plus Galileo LPV-200 ARAIM");
    assert!(mixed_result.availability);
    let mut expected_mixed = vec!["Galileo*".to_string()];
    expected_mixed.extend(
        (1..=6)
            .map(|prn| sat(GnssSystem::Gps, prn).to_string())
            .collect::<Vec<_>>(),
    );
    expected_mixed.extend((1..=5).map(|prn| sat(GnssSystem::Galileo, prn).to_string()));
    assert_eq!(monitored_mode_keys(&mixed_result), expected_mixed);
}

#[test]
fn hand_worked_s_matrix_and_fault_free_pl_are_pinned() {
    let geometry = gps_geometry();
    let weights = vec![1.0; geometry.rows.len()];
    let gain = gain_matrix_enu(&geometry, &weights).expect("gain matrix");
    let s = 0.75 * INV_SQRT_3;
    let expected = [vec![-s, s, -s, s], vec![-s, s, s, -s], vec![-s, -s, s, s]];
    for (coord, expected_row) in expected.iter().enumerate() {
        for (idx, &expected_value) in expected_row.iter().enumerate() {
            assert_abs_diff(gain.enu_rows[coord][idx], expected_value, 2.0e-15);
        }
    }

    let sigmas = vec![1.0; geometry.rows.len()];
    let biases = vec![0.25; geometry.rows.len()];
    let expected_sigma = 2.0 * s;
    let expected_bias = s;
    let target = IntegrityAllocation::lpv_200().phmi_vert * 0.5;
    let expected_pl = normal_q_inv(target).expect("valid PHMI") * expected_sigma + expected_bias;
    let sigma = metric_sigma(&gain.enu_rows[2], &sigmas);
    let bias = metric_bias(&gain.enu_rows[2], &biases);
    assert_abs_diff(sigma, expected_sigma, 2.0e-15);
    assert_abs_diff(bias, expected_bias, 2.0e-15);
    assert_abs_diff(
        normal_q_inv(target).expect("valid PHMI") * sigma + bias,
        expected_pl,
        2.0e-12,
    );
}

#[test]
fn max_fault_order_one_counts_pair_and_higher_mass_unmonitored() {
    let geometry = gps_geometry_with_extra_row();
    let p_sat = 1.0 / 64.0;
    let ism = Ism::new(
        vec![ConstellationIsm::new(
            GnssSystem::Gps,
            0.0,
            SatelliteIsmModel::new(2.0, 1.0, 0.25, p_sat),
        )],
        Vec::new(),
    );
    let allocation = IntegrityAllocation {
        phmi_total: 1.0e-2,
        phmi_vert: 9.8e-3,
        phmi_hor: 2.0e-4,
        pfa_vert: WG_C_LPV_200_PFA_VERT,
        pfa_hor: WG_C_LPV_200_PFA_HOR,
        p_threshold_unmonitored: 0.0005,
        p_emt: WG_C_LPV_200_PEMT,
        max_fault_order: 1,
    };

    let result = araim(&geometry, &ism, &allocation).expect("ARAIM with unmonitored tail");
    #[allow(clippy::disallowed_methods)] // literal exponent
    let fault_free = (1.0 - p_sat).powi(5);
    #[allow(clippy::disallowed_methods)] // literal exponent
    let expected_pair_plus = 1.0 - fault_free - 5.0 * p_sat * (1.0 - p_sat).powi(4);
    assert_eq!(result.p_unmonitored.to_bits(), expected_pair_plus.to_bits());
    assert_eq!(result.fault_modes.len(), 6);

    let no_faults = araim(
        &geometry,
        &ism,
        &IntegrityAllocation {
            max_fault_order: 0,
            ..allocation
        },
    )
    .unwrap();
    assert_eq!(no_faults.fault_modes.len(), 1);
    assert_eq!(
        no_faults.p_unmonitored.to_bits(),
        (1.0 - fault_free).to_bits()
    );

    let automatic =
        araim_with_algorithm(&geometry, &ism, &allocation, AraimAlgorithm::MaastAutomatic).unwrap();
    assert!(automatic
        .fault_modes
        .iter()
        .any(|mode| mode.excluded.len() > 1));
}

#[test]
fn receiver_solution_adapter_rebuilds_geometry() {
    let source_geometry = gps_geometry();
    let receiver_ecef = [6_378_137.0, 0.0, 0.0];
    let positions = source_geometry
        .rows
        .iter()
        .map(|row| {
            (
                row.id,
                [
                    receiver_ecef[0] + 20_200_000.0 * row.line_of_sight.e_x,
                    receiver_ecef[1] + 20_200_000.0 * row.line_of_sight.e_y,
                    receiver_ecef[2] + 20_200_000.0 * row.line_of_sight.e_z,
                ],
            )
        })
        .collect();
    let eph = StaticEphemeris { positions };
    let solution = receiver_solution(
        source_geometry.rows.iter().map(|row| row.id).collect(),
        vec![GnssSystem::Gps],
    );

    let rebuilt = AraimGeometry::from_receiver_solution(&solution, &eph, 12_345.0)
        .expect("rebuilt ARAIM geometry");

    assert_eq!(rebuilt.clock_systems, vec![GnssSystem::Gps]);
    assert_eq!(rebuilt.rows.len(), source_geometry.rows.len());
    for (rebuilt, source) in rebuilt.rows.iter().zip(source_geometry.rows.iter()) {
        assert_eq!(rebuilt.id, source.id);
        assert_eq!(rebuilt.system, source.system);
        assert_abs_diff(rebuilt.line_of_sight.e_x, source.line_of_sight.e_x, 2.0e-16);
        assert_abs_diff(rebuilt.line_of_sight.e_y, source.line_of_sight.e_y, 2.0e-16);
        assert_abs_diff(rebuilt.line_of_sight.e_z, source.line_of_sight.e_z, 2.0e-16);
        assert!(rebuilt.elevation_rad.is_finite());
    }
}

/// Like an SSR source outside the UT1 table: one satellite's state is refused
/// under `Strict` and accepted with a reported departure under `Permissive`.
struct Ut1PolicyEphemeris {
    inner: StaticEphemeris,
    satellite: GnssSatelliteId,
    mode: crate::astro::time::ValidityMode,
}

impl EphemerisSource for Ut1PolicyEphemeris {
    fn position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        self.try_position_clock_at_j2000_s(sat, t_j2000_s)
            .ok()
            .flatten()
            .map(|state| state.value)
    }

    fn try_position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<Option<crate::astro::time::Validated<crate::spp::PositionClock>>, crate::Error>
    {
        use crate::astro::time::{DegradeReason, Validated, ValidityMode};
        let state = self.inner.position_clock_at_j2000_s(sat, t_j2000_s);
        if sat != self.satellite {
            return Ok(state.map(Validated::ok));
        }
        match self.mode {
            ValidityMode::Strict => Err(crate::Error::Ut1OutsideCoverage(
                DegradeReason::AfterCoverage,
            )),
            ValidityMode::Permissive => {
                Ok(state.map(|state| Validated::degraded(state, DegradeReason::AfterCoverage)))
            }
        }
    }
}

#[test]
fn araim_geometry_keeps_a_ut1_refusal_typed_and_reports_a_departure() {
    use crate::astro::time::{DegradeReason, ValidityMode};
    let source_geometry = gps_geometry_with_extra_row();
    let receiver_ecef = [6_378_137.0, 0.0, 0.0];
    let positions: Vec<_> = source_geometry
        .rows
        .iter()
        .map(|row| {
            (
                row.id,
                [
                    receiver_ecef[0] + 20_200_000.0 * row.line_of_sight.e_x,
                    receiver_ecef[1] + 20_200_000.0 * row.line_of_sight.e_y,
                    receiver_ecef[2] + 20_200_000.0 * row.line_of_sight.e_z,
                ],
            )
        })
        .collect();
    let solution = receiver_solution(
        source_geometry.rows.iter().map(|row| row.id).collect(),
        vec![GnssSystem::Gps],
    );
    let refused = source_geometry.rows[0].id;
    let source = |mode| Ut1PolicyEphemeris {
        inner: StaticEphemeris {
            positions: positions.clone(),
        },
        satellite: refused,
        mode,
    };

    // Strict: the refusal is its own error, not insufficient geometry.
    assert_eq!(
        AraimGeometry::from_receiver_solution(&solution, &source(ValidityMode::Strict), 12_345.0),
        Err(AraimError::Ut1OutsideCoverage(DegradeReason::AfterCoverage))
    );

    // Permissive: every row is built, and the departure is reported.
    let permissive = AraimGeometry::from_receiver_solution(
        &solution,
        &source(ValidityMode::Permissive),
        12_345.0,
    )
    .expect("permissive geometry");
    assert_eq!(permissive.rows.len(), source_geometry.rows.len());
    assert_eq!(permissive.ut1_degraded, Some(DegradeReason::AfterCoverage));

    // In coverage nothing changes.
    let plain = AraimGeometry::from_receiver_solution(
        &solution,
        &StaticEphemeris {
            positions: positions.clone(),
        },
        12_345.0,
    )
    .expect("in-table geometry");
    assert_eq!(plain.ut1_degraded, None);
    assert_eq!(plain.rows, permissive.rows);
}

fn gps_geometry() -> AraimGeometry {
    AraimGeometry {
        rows: vec![
            row(GnssSystem::Gps, 1, [INV_SQRT_3, INV_SQRT_3, INV_SQRT_3]),
            row(GnssSystem::Gps, 2, [INV_SQRT_3, -INV_SQRT_3, -INV_SQRT_3]),
            row(GnssSystem::Gps, 3, [-INV_SQRT_3, INV_SQRT_3, -INV_SQRT_3]),
            row(GnssSystem::Gps, 4, [-INV_SQRT_3, -INV_SQRT_3, INV_SQRT_3]),
        ],
        receiver: receiver(),
        clock_systems: vec![GnssSystem::Gps],
        ut1_degraded: None,
    }
}

fn gps_geometry_with_extra_row() -> AraimGeometry {
    let mut geometry = gps_geometry();
    geometry
        .rows
        .push(row(GnssSystem::Gps, 5, [0.2, 0.6, 0.774_596_669_241_483_4]));
    geometry
}

fn mixed_geometry_for_enumeration() -> AraimGeometry {
    AraimGeometry {
        rows: vec![
            row(GnssSystem::Gps, 1, [INV_SQRT_3, INV_SQRT_3, INV_SQRT_3]),
            row(GnssSystem::Gps, 2, [INV_SQRT_3, -INV_SQRT_3, -INV_SQRT_3]),
            row(
                GnssSystem::Galileo,
                1,
                [-INV_SQRT_3, INV_SQRT_3, -INV_SQRT_3],
            ),
        ],
        receiver: receiver(),
        clock_systems: vec![GnssSystem::Gps, GnssSystem::Galileo],
        ut1_degraded: None,
    }
}

fn reference_gps_geometry() -> AraimGeometry {
    AraimGeometry {
        rows: vec![
            row_az_el(GnssSystem::Gps, 1, 0.0, 65.0),
            row_az_el(GnssSystem::Gps, 2, 60.0, 35.0),
            row_az_el(GnssSystem::Gps, 3, 120.0, 55.0),
            row_az_el(GnssSystem::Gps, 4, 190.0, 30.0),
            row_az_el(GnssSystem::Gps, 5, 250.0, 50.0),
            row_az_el(GnssSystem::Gps, 6, 310.0, 40.0),
        ],
        receiver: receiver(),
        clock_systems: vec![GnssSystem::Gps],
        ut1_degraded: None,
    }
}

fn reference_gps_galileo_geometry() -> AraimGeometry {
    let mut geometry = reference_gps_geometry();
    geometry.rows.extend([
        row_az_el(GnssSystem::Galileo, 1, 20.0, 55.0),
        row_az_el(GnssSystem::Galileo, 2, 95.0, 35.0),
        row_az_el(GnssSystem::Galileo, 3, 170.0, 60.0),
        row_az_el(GnssSystem::Galileo, 4, 245.0, 40.0),
        row_az_el(GnssSystem::Galileo, 5, 320.0, 50.0),
    ]);
    geometry.clock_systems = vec![GnssSystem::Gps, GnssSystem::Galileo];
    geometry
}

fn wg_c_add_v3_numerical_example_geometry() -> AraimGeometry {
    AraimGeometry {
        rows: WG_C_ADD_V3_ROWS
            .into_iter()
            .map(|(system, prn, design_enu, _, _)| row_from_wg_c_design(system, prn, design_enu))
            .collect(),
        receiver: receiver(),
        clock_systems: vec![GnssSystem::Gps, GnssSystem::Galileo],
        ut1_degraded: None,
    }
}

fn wg_c_add_v3_numerical_example_ism() -> Ism {
    let model = SatelliteIsmModel::new(
        WG_C_SIGMA_URA_M,
        WG_C_SIGMA_URE_M,
        WG_C_EXAMPLE_B_NOM_M,
        WG_C_P_SAT,
    );
    let satellites = WG_C_ADD_V3_ROWS
        .into_iter()
        .map(|(system, prn, _, c_int_m2, c_acc_m2)| {
            SatelliteIsm::new_with_effective_sigmas(
                sat(system, prn),
                WG_C_SIGMA_URA_M,
                WG_C_SIGMA_URE_M,
                WG_C_EXAMPLE_B_NOM_M,
                WG_C_P_SAT,
                c_int_m2.sqrt(),
                c_acc_m2.sqrt(),
            )
        })
        .collect();
    Ism::new(
        vec![
            ConstellationIsm::new(GnssSystem::Gps, WG_C_EXAMPLE_P_CONST, model),
            ConstellationIsm::new(GnssSystem::Galileo, WG_C_EXAMPLE_P_CONST, model),
        ],
        satellites,
    )
}

fn reference_gps_ism() -> Ism {
    Ism::new(
        vec![ConstellationIsm::new(
            GnssSystem::Gps,
            WG_C_P_CONST_GPS,
            reference_sat_model(),
        )],
        Vec::new(),
    )
}

fn reference_gps_galileo_ism() -> Ism {
    Ism::new(
        vec![
            ConstellationIsm::new(GnssSystem::Gps, WG_C_P_CONST_GPS, reference_sat_model()),
            ConstellationIsm::new(GnssSystem::Galileo, WG_C_P_CONST_GAL, reference_sat_model()),
        ],
        Vec::new(),
    )
}

const fn reference_sat_model() -> SatelliteIsmModel {
    SatelliteIsmModel::new(WG_C_SIGMA_URA_M, WG_C_SIGMA_URE_M, WG_C_B_NOM_M, WG_C_P_SAT)
}

fn row(system: GnssSystem, prn: u8, los: [f64; 3]) -> AraimRow {
    AraimRow {
        id: sat(system, prn),
        line_of_sight: LineOfSight::new(los[0], los[1], los[2]),
        system,
        elevation_rad: core::f64::consts::FRAC_PI_2,
    }
}

fn row_az_el(system: GnssSystem, prn: u8, az_deg: f64, el_deg: f64) -> AraimRow {
    AraimRow {
        id: sat(system, prn),
        line_of_sight: line_of_sight_from_az_el_deg(az_deg, el_deg, receiver())
            .expect("valid az/el"),
        system,
        elevation_rad: el_deg.to_radians(),
    }
}

fn sat(system: GnssSystem, prn: u8) -> GnssSatelliteId {
    GnssSatelliteId::new(system, prn).expect("valid satellite")
}

fn receiver() -> Wgs84Geodetic {
    Wgs84Geodetic::new(0.0, 0.0, 0.0).expect("valid receiver")
}

/// Dot product of two slices of any length; `vec3` has only 3-vector forms.
fn dot(row: &[f64], residuals: &[f64]) -> f64 {
    row.iter().zip(residuals).map(|(a, b)| a * b).sum()
}

fn monitored_mode_keys(result: &super::AraimResult) -> Vec<String> {
    result
        .fault_modes
        .iter()
        .skip(1)
        .filter(|mode| mode.monitorable)
        .map(|mode| {
            if let Some(system) = mode.excluded_constellation {
                format!("{system:?}*")
            } else {
                mode.excluded
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join("+")
            }
        })
        .collect()
}

fn assert_constellation_intermediates(
    result: &super::AraimResult,
    system: GnssSystem,
    k_fa_3: f64,
    sigma_3_m: f64,
    sigma_ss_3_m: f64,
    b_3_m: f64,
) {
    let mode = result
        .fault_modes
        .iter()
        .find(|mode| mode.excluded_constellation == Some(system))
        .expect("constellation mode");
    assert_abs_diff(mode.sigma_int_enu_m[2], sigma_3_m, WG_C_INTERMEDIATE_TOL_M);
    assert_abs_diff(
        mode.threshold_enu_m[2] / k_fa_3,
        sigma_ss_3_m,
        WG_C_INTERMEDIATE_TOL_M,
    );
    assert_abs_diff(mode.bias_enu_m[2], b_3_m, WG_C_INTERMEDIATE_TOL_M);
}

fn row_from_wg_c_design(system: GnssSystem, prn: u8, design_enu: [f64; 3]) -> AraimRow {
    let receiver = receiver();
    let r = ecef_to_enu_rotation(receiver.lat_rad, receiver.lon_rad);
    let east = -design_enu[0];
    let north = -design_enu[1];
    let up = -design_enu[2];
    AraimRow {
        id: sat(system, prn),
        line_of_sight: LineOfSight::new(
            r[0][0] * east + r[1][0] * north + r[2][0] * up,
            r[0][1] * east + r[1][1] * north + r[2][1] * up,
            r[0][2] * east + r[1][2] * north + r[2][2] * up,
        ),
        system,
        elevation_rad: core::f64::consts::FRAC_PI_2,
    }
}

fn phmi_split_fits_total(phmi_vert: f64, phmi_hor: f64, phmi_total: f64) -> bool {
    phmi_vert + phmi_hor <= phmi_total + phmi_total * 16.0 * f64::EPSILON
}

fn receiver_solution(
    used_sats: Vec<GnssSatelliteId>,
    systems: Vec<GnssSystem>,
) -> ReceiverSolution {
    let used_count = used_sats.len();
    let redundancy = used_count as isize - (3 + systems.len()) as isize;
    let n_params = 3 + systems.len();
    let rank = used_count.min(n_params);
    ReceiverSolution {
        position: ItrfPositionM::new(6_378_137.0, 0.0, 0.0).expect("valid receiver"),
        geodetic: Some(receiver()),
        rx_clock_s: 0.0,
        rx_clock_drift_s_s: None,
        system_clocks_s: systems.iter().map(|&system| (system, 0.0)).collect(),
        dop: None,
        rtklib_single_clock_dop: None,
        system_tdops: Vec::new(),
        position_covariance: crate::dop::PositionCovariance {
            ecef_m2: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            enu_m2: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        },
        residuals_m: vec![0.0; used_count],
        pseudorange_variances_m2: vec![1.0; used_count],
        weights: vec![1.0; used_count],
        used_sats,
        rejected_sats: Vec::new(),
        extrapolated_sats: Vec::new(),
        geometry_quality: crate::geometry_quality::classify(
            rank,
            n_params,
            redundancy as i32,
            1.0,
            1.0,
            false,
            crate::geometry_quality::GeometryQualityThresholds::default(),
        ),
        ionosphere_models: Vec::new(),
        metadata: SolutionMetadata {
            iterations: 1,
            converged: true,
            status: Status::StepTolerance,
            ionosphere_applied: false,
            troposphere_applied: false,
            outer_iterations: 0,
            final_robust_scale_m: None,
            used_count,
            systems,
            redundancy,
            raim_checkable: redundancy >= 1,
            ut1_degraded: None,
        },
        estpos_diagnostics: None,
    }
}

struct StaticEphemeris {
    positions: Vec<(GnssSatelliteId, [f64; 3])>,
}

impl EphemerisSource for StaticEphemeris {
    fn position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        _t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        self.positions
            .iter()
            .find(|(id, _)| *id == sat)
            .map(|&(_, position)| (position, 0.0))
    }
}

fn assert_abs_diff(left: f64, right: f64, tol: f64) {
    let diff = (left - right).abs();
    assert!(
        diff <= tol,
        "left={left} right={right} diff={diff} tol={tol}"
    );
}

/// Offsets given as doubles: two jumps are the same if the doubles are.
struct GivenOffsets<'a>(&'a [[f64; 3]]);

impl<T> super::integrity_solver::Identities<T> for GivenOffsets<'_> {
    fn is_same_jump(&self, a: usize, b: usize) -> Result<bool, super::exact::Undecided> {
        Ok(self.0[a - 1][2] == self.0[b - 1][2])
    }

    fn known_tail(
        &self,
        _: &super::integrity_solver::RiskTerm<T>,
        _: usize,
        _: &T,
    ) -> Option<&super::integrity_solver::Target<T>> {
        None
    }
}

/// One axis with the fault-free term `2 Q(y / sigma)` and fault modes
/// `[weight, sigma, offset]`, whose classes count from 1.
fn axis_level<T: super::exact::Real>(
    context: T::Context,
    fault_free_sigma: f64,
    faults: &[[f64; 3]],
    target: f64,
) -> super::integrity_solver::AxisLevel<T> {
    use super::integrity_solver::{solve_axis, RiskTerm, Target};

    let all_digits = T::all_digits(context);
    let term = |[weight, sigma, offset]: [f64; 3], class| RiskTerm {
        weight: T::from_f64(context, weight),
        exact_weight: T::from_f64(all_digits, weight),
        sigma: T::from_f64(context, sigma),
        offset: T::from_f64(context, offset),
        class,
    };
    let mut terms = vec![term([2.0, fault_free_sigma, 0.0], None)];
    for (index, &fault) in faults.iter().enumerate() {
        terms.push(term(fault, Some(index + 1)));
    }
    let target = Target {
        dividend: T::from_f64(all_digits, target),
        divisor: T::from_f64(all_digits, 1.0),
    };
    let identities = GivenOffsets(faults);
    solve_axis(context, &terms, &target, f64::INFINITY, &identities).expect("axis level")
}

/// The levels of one axis with one fault mode, in both number types: rounded up
/// and to the nearest double.
fn axis_levels(fault_free_sigma: f64, fault: [f64; 3], target: f64) -> [(f64, f64); 2] {
    use super::exact::{Digits, Enclosure, Interval, Real};
    use super::integrity_solver::AxisLevel;

    fn rounded<T: Real>(level: AxisLevel<T>) -> (f64, f64) {
        (
            level.value.round_up(!level.at_jump.is_empty()).unwrap(),
            level.value.nearest().unwrap(),
        )
    }
    let last = Digits::WIDER[1];
    [
        rounded(axis_level::<Enclosure>(
            (),
            fault_free_sigma,
            &[fault],
            target,
        )),
        rounded(axis_level::<Interval>(
            last,
            fault_free_sigma,
            &[fault],
            target,
        )),
    ]
}

#[test]
fn axis_level_with_a_wide_or_far_fault_term() {
    use super::exact::{Digits, Enclosure, Interval, Real};

    // A fault term with a large sigma stays at 0.5 * prior = 9.25e-8, which
    // leaves 5.5e-9 for the fault-free term: Q^-1(2.75e-9).
    let expected = normal_q_inv(2.75e-9).unwrap();
    for sigma in [1.0e15_f64, 1.0e30_f64] {
        for (up, nearest) in axis_levels(1.0, [1.85e-7, sigma, 0.0], 9.8e-8) {
            assert_abs_diff(up, expected, 1.0e-12);
            assert!(nearest == up || nearest.next_up() == up);
        }
    }
    // Half the prior leaves 2^-52 of the target, and with a sigma of 1e15 the
    // tail loses another part of 4e-16 per unit. The doubles only see that the
    // risk is close to the target from about 7 on. With 60 digits the root of
    // 2 Q(y) + (target - rest) 2 Q(y / 1e15) = target is this.
    let target = libm::scalbn(1.0, -24);
    let prior = 2.0 * (target - libm::scalbn(target, -52));
    // Double-double numbers find the level, but not its last bits.
    let faults = [[prior, 1.0e15, 0.0]];
    let level = axis_level::<Enclosure>((), 1.0, &faults, target).value;
    assert_abs_diff(level.approx(), 9.654_084_328_479_845, 1.0e-6);
    let level = axis_level::<Interval>(Digits::WIDER[1], 1.0, &faults, target).value;
    assert_eq!(level.nearest(), Ok(9.654_084_328_479_845));
    // A fault term 60 orders of magnitude away.
    let expected = normal_q_inv(4.0e-9).unwrap() * 1.0e-30;
    for (up, _) in axis_levels(1.0e-30, [9.0e-8, 1.0e-15, 1.0e30], 9.8e-8) {
        assert_abs_diff(up, expected, 1.0e-12 * expected);
    }
}

#[test]
fn axis_level_at_a_jump_of_the_modified_tail() {
    // At 62 the risk of the fault mode drops from 1e-6 to 5e-7, and the target
    // lies between. The equation holds above 62 only.
    let levels = axis_levels(1.0, [1.0e-6, 1.0, 62.0], 7.5e-7);
    assert_eq!(levels, [(62.0_f64.next_up(), 62.0); 2]);
    #[cfg(sidereon_repo_tests)]
    {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/araim_oracles.json")).unwrap();
        let root = fixture["modified_q_jump_root_bits"].as_str().unwrap();
        assert_eq!(u64::from_str_radix(root, 16), Ok(levels[0].1.to_bits()));
    }
}

#[test]
fn axis_level_with_jumps_between_the_start_and_the_level() {
    use super::exact::{Enclosure, Real};

    // One mode takes all but 2^-52 of the target. In doubles the risk agrees
    // with the target from about 9.5 on, and the level is about 10.0, where the
    // fault-free term is the rest. The jumps of weak modes lie in between.
    let target = libm::scalbn(1.0, -24);
    let rest = libm::scalbn(1.0, -76);
    let expected = normal_q_inv(0.5 * rest).unwrap();
    let mut faults = vec![[target - rest, 1.0, 1.0e6]];
    for offset in [7.0, 9.6, 9.7, 9.7, 9.8, 9.9, 9.95, 10.5, 12.0] {
        faults.push([1.0e-60, 1.0e-3, offset]);
    }
    let level = axis_level::<Enclosure>((), 1.0, &faults, target);
    assert!(level.at_jump.is_empty());
    assert_abs_diff(level.value.nearest().unwrap(), expected, 1.0e-12);

    // A jump whose weight takes the risk across the target is the level.
    faults[6][0] = 1.5 * rest;
    faults[6][2] = 10.2;
    let level = axis_level::<Enclosure>((), 1.0, &faults, target);
    assert_eq!(level.at_jump[..], [7]);
    assert_eq!(level.value.nearest(), Ok(10.2));
}

#[test]
fn axis_level_where_full_weights_leave_next_to_nothing() {
    use super::exact::{Digits, Enclosure, Interval, Real};
    use super::integrity_solver::AxisLevel;

    fn check<T: Real>(context: T::Context) {
        let target = libm::scalbn(1.0, -24);
        let least = libm::scalbn(target, -53);
        let level = |faults: &[[f64; 3]]| axis_level::<T>(context, 1.0, faults, target);
        let is_jump = |level: AxisLevel<T>, value: f64, classes: &[usize]| {
            assert_eq!(level.value.nearest(), Ok(value));
            assert_eq!(level.at_jump[..], *classes);
            assert!(level.just_above.is_none());
        };
        // The fault-free tail at 100 is below 1e-2170. It takes the risk above
        // the target where the modes take all of it, or more.
        is_jump(level(&[[target, 1.0, 100.0]]), 100.0, &[1]);
        is_jump(level(&[[target + 2.0 * least, 1.0, 100.0]]), 100.0, &[1]);
        // The lowest of the jumps of the modes that take it, whether one mode or
        // several jump there.
        let half = 0.5 * target;
        is_jump(
            level(&[[half, 1.0, 200.0], [half, 1.0, 100.0]]),
            100.0,
            &[2],
        );
        is_jump(
            level(&[
                [half, 1.0, 100.0],
                [0.25 * target, 2.0, 100.0],
                [0.25 * target, 1.0, 3000.0],
            ]),
            100.0,
            &[1, 2],
        );
        // What is left is small but not zero: the fault-free tail takes it.
        let below = level(&[[target - least, 1.0, 100.0]]);
        let expected = normal_q_inv(0.5 * least).unwrap();
        assert!(below.at_jump.is_empty());
        assert_abs_diff(below.value.nearest().unwrap(), expected, 1.0e-12);
        // Just above 60 the second mode counts 1/2, and that takes the rest.
        is_jump(
            level(&[[target - least, 1.0, 100.0], [1.5 * least, 1.0, 60.0]]),
            60.0,
            &[2],
        );
    }
    check::<Enclosure>(());
    // With all digits of the widest precision this would take minutes.
    let (_, precisions) = Digits::WIDER.split_last().unwrap();
    for &digits in precisions {
        check::<Interval>(digits);
    }

    // Half the weight is the target, so the level is above the jump by about
    // the fault-free tail there.
    let target = libm::scalbn(1.0, -24);
    let level = axis_level::<Interval>(Digits::WIDER[1], 1.0, &[[2.0 * target, 1.0, 60.0]], target);
    assert_eq!(level.value.nearest(), Ok(60.0));
    assert!(level.at_jump.is_empty());
    let above = level.just_above.expect("a jump next to the level");
    assert_eq!(above.classes[..], [1]);
    assert!(above.is_at_limit());
}

#[test]
fn double_double_numbers_settle_a_satellite_alone_on_its_clock() {
    use super::mhss::solve;
    use super::subset_solutions::collect_effective_ism;

    let mut geometry = wg_c_add_v3_numerical_example_geometry();
    let mut ism = wg_c_add_v3_numerical_example_ism();
    let lone = sat(GnssSystem::Glonass, 1);
    geometry.clock_systems.push(GnssSystem::Glonass);
    geometry
        .rows
        .push(row_az_el(GnssSystem::Glonass, 1, 40.0, 35.0));
    ism.constellations.push(ConstellationIsm::new(
        GnssSystem::Glonass,
        WG_C_EXAMPLE_P_CONST,
        SatelliteIsmModel::new(0.75, 0.5, 0.5, WG_C_P_SAT),
    ));
    ism.satellites
        .push(SatelliteIsm::new(lone, 0.75, 0.5, 0.5, WG_C_P_SAT));
    let effective = collect_effective_ism(&geometry, &ism).unwrap();
    let mut allocation = IntegrityAllocation::lpv_200();
    allocation.p_threshold_unmonitored = 1.0e-9;
    for algorithm in [
        AraimAlgorithm::Conservative,
        AraimAlgorithm::MaastAutomatic,
        AraimAlgorithm::AddFirstPass,
    ] {
        let detailed = solve(&geometry, &ism, &effective, &allocation, algorithm, &[]).unwrap();
        let modes = &detailed.result.fault_modes;
        let mut found = 0;
        for mode in &modes[1..] {
            let only_lone = mode.excluded.iter().all(|&id| id == lone)
                && mode
                    .excluded_constellation
                    .is_none_or(|system| system == GnssSystem::Glonass);
            if only_lone {
                assert_eq!(mode.sigma_int_enu_m, modes[0].sigma_int_enu_m);
                assert_eq!(mode.bias_enu_m, modes[0].bias_enu_m);
                assert_eq!(mode.threshold_enu_m, [0.0; 3]);
                found += 1;
            } else {
                assert!(mode
                    .threshold_enu_m
                    .iter()
                    .all(|&threshold| threshold > 0.0));
            }
        }
        assert!(found > 0);
    }
}

#[test]
fn axis_level_for_very_small_targets() {
    use super::exact::{Digits, Interval, Real};

    // Both terms are the same tail: (2 + 1) Q(y) = target.
    for target in [1.0e-100_f64, 1.0e-250_f64] {
        let expected = normal_q_inv(target / 3.0).unwrap();
        let [double_double, wide] = axis_levels(1.0, [1.0, 1.0, 0.0], target);
        assert_eq!(double_double, wide);
        assert_abs_diff(wide.0, expected, 1.0e-12 * expected);
    }
    // Targets next to the end of the range of doubles, with and without the
    // second term.
    for target in [1.0e-280_f64, 1.0e-300_f64] {
        for (faults, weight) in [(&[][..], 2.0), (&[[1.0, 1.0, 0.0]][..], 3.0)] {
            let level = axis_level::<Interval>(Digits::WIDER[1], 1.0, faults, target);
            let expected = normal_q_inv(target / weight).unwrap();
            assert_abs_diff(level.value.nearest().unwrap(), expected, 1.0e-12 * expected);
        }
    }
}

#[test]
fn double_double_numbers_settle_modes_with_one_position_solution() {
    use super::mhss::solve;
    use super::subset_solutions::collect_effective_ism;

    // GLONASS has two satellites, so that the loss of either one or of both
    // leaves the same position solution, for a second pair on one line of sight
    // that of all satellites.
    let mut geometry = wg_c_add_v3_numerical_example_geometry();
    let mut ism = wg_c_add_v3_numerical_example_ism();
    for (system, places) in [
        (GnssSystem::Glonass, [(40.0, 35.0), (200.0, 60.0)]),
        (GnssSystem::BeiDou, [(120.0, 50.0), (120.0, 50.0)]),
    ] {
        geometry.clock_systems.push(system);
        ism.constellations.push(ConstellationIsm::new(
            system,
            WG_C_EXAMPLE_P_CONST,
            SatelliteIsmModel::new(0.75, 0.5, 0.5, WG_C_P_SAT),
        ));
        for (prn, (azimuth, elevation)) in (1..).zip(places) {
            geometry
                .rows
                .push(row_az_el(system, prn, azimuth, elevation));
            ism.satellites.push(SatelliteIsm::new(
                sat(system, prn),
                0.75,
                0.5,
                0.5,
                WG_C_P_SAT,
            ));
        }
    }
    let effective = collect_effective_ism(&geometry, &ism).unwrap();
    let mut allocation = IntegrityAllocation::lpv_200();
    allocation.p_threshold_unmonitored = 1.0e-9;
    for algorithm in [
        AraimAlgorithm::Conservative,
        AraimAlgorithm::MaastAutomatic,
        AraimAlgorithm::AddFirstPass,
    ] {
        let detailed = solve(&geometry, &ism, &effective, &allocation, algorithm, &[]).unwrap();
        let modes = &detailed.result.fault_modes;
        let of_system = |system: GnssSystem| {
            modes[1..].iter().filter(move |mode| {
                mode.excluded.iter().all(|id| id.system == system)
                    && mode
                        .excluded_constellation
                        .is_none_or(|other| other == system)
            })
        };
        let numbers =
            |mode: &FaultMode| (mode.sigma_int_enu_m, mode.bias_enu_m, mode.threshold_enu_m);
        let glonass: Vec<_> = of_system(GnssSystem::Glonass).map(numbers).collect();
        assert!(glonass.len() > 1);
        assert!(glonass.iter().all(|mode| *mode == glonass[0]));
        assert!(glonass[0].2.iter().all(|&threshold| threshold > 0.0));
        let beidou: Vec<_> = of_system(GnssSystem::BeiDou).map(numbers).collect();
        assert!(beidou.len() > 1);
        assert!(beidou.iter().all(|mode| *mode == numbers(&modes[0])));
    }
}

#[test]
fn double_double_numbers_settle_a_satellite_with_little_weight() {
    use super::mhss::solve;
    use super::subset_solutions::collect_effective_ism;

    // The removal of the satellite changes the gains by a part in 1e10 to 1e24,
    // so their difference has to come from its residual.
    let geometry = wg_c_add_v3_numerical_example_geometry();
    let allocation = IntegrityAllocation::lpv_200();
    for sigma in [1.0e5, 1.0e6, 1.0e8, 1.0e12] {
        let mut ism = wg_c_add_v3_numerical_example_ism();
        ism.satellites[0].effective_sigma_int_m = Some(sigma);
        let effective = collect_effective_ism(&geometry, &ism).unwrap();
        let algorithm = AraimAlgorithm::Conservative;
        let detailed = solve(&geometry, &ism, &effective, &allocation, algorithm, &[]).unwrap();
        let exact = araim_detailed(&geometry, &ism, &allocation, algorithm).unwrap();
        assert_eq!(detailed, exact);
    }
}

#[test]
fn double_double_bounds_hold_for_uneven_sigmas_and_subsets_near_a_cone() {
    use std::cmp::Ordering;

    use super::exact::{Digits, Enclosure, Interval, Real, Undecided};
    use super::fault_modes::enumerate;
    use super::mhss::views_for_tests;

    // GPS satellites next to one cone around the zenith, and Galileo ones that
    // give the position its up component.
    let mut geometry = wg_c_add_v3_numerical_example_geometry();
    let geometry_near_a_cone = {
        let mut geometry = geometry.clone();
        for (index, row) in geometry.rows.iter_mut().enumerate() {
            let azimuth = 37.0 * index as f64;
            let elevation = if row.system == GnssSystem::Gps {
                40.0 + 1.0e-8 * (index * index) as f64
            } else {
                25.0 + 11.0 * index as f64 % 60.0
            };
            row.line_of_sight = row_az_el(row.system, row.id.prn, azimuth, elevation).line_of_sight;
        }
        geometry
    };
    geometry.receiver.lat_rad = 0.7;
    let mut allocation = IntegrityAllocation::lpv_200();
    allocation.max_fault_order = 2;
    allocation.p_threshold_unmonitored = 1.0e-12;
    for (geometry, sigmas) in [
        (&geometry, [1.0, 1.0e5, 1.0e-7]),
        (&geometry, [1.0e6, 1.0, 1.0e-6]),
        (&geometry_near_a_cone, [1.0, 1.0, 1.0]),
        (&geometry_near_a_cone, [1.0, 300.0, 1.0e6]),
    ] {
        let mut ism = wg_c_add_v3_numerical_example_ism();
        for (index, satellite) in ism.satellites.iter_mut().enumerate() {
            satellite.effective_sigma_int_m = Some(sigmas[index % 3]);
            satellite.effective_sigma_acc_m = Some(0.7 * sigmas[index % 3]);
        }
        let enumeration = enumerate::<Enclosure>((), geometry, &ism, &allocation, false).unwrap();
        views_for_tests(geometry, &ism, &enumeration, |views, class| {
            let digits = Digits::WIDER[2];
            let narrow = views.narrow.metric(views.classes, class);
            let wide = views.wide(2).metric(views.classes, class);
            let Some((narrow, wide)) = narrow.zip(wide) else {
                return;
            };
            for (narrow, wide) in [
                (&narrow.sigma_int, &wide.sigma_int),
                (&narrow.bias, &wide.bias),
                (&narrow.sigma_ss, &wide.sigma_ss),
            ] {
                for (narrow, wide) in narrow.iter().zip(wide) {
                    let set = Interval::from_enclosure(digits, *narrow);
                    // Two exact zeros are equal.
                    assert!(matches!(
                        set.compare(wide),
                        Err(Undecided) | Ok(Ordering::Equal)
                    ));
                    assert!(narrow.radius() <= 1.0e-15 * narrow.approx() || class == 0);
                }
            }
        });
    }
}

#[test]
fn numbers_of_modes_without_memory_are_an_error() {
    use super::Stop;

    let failure = Stop::Failed(AraimError::NumericalFailure);
    let none = || (0..usize::MAX).map(|_| 0.0_f64);
    assert_eq!(super::listed(none()), Err(failure));
    assert_eq!(super::listed_inline::<[f64; 4]>(none()), Err(failure));
    assert_eq!(
        super::listed((0..9).filter(|n| n % 2 == 0)).unwrap().len(),
        5
    );
    let few = super::listed_inline::<[i32; 4]>((0..9).filter(|n| n % 2 == 0));
    assert_eq!(few.unwrap()[..], [0, 2, 4, 6, 8]);
}

#[test]
fn fault_modes_are_listed_as_long_as_there_is_memory() {
    let list = |satellites: u8, order: usize| {
        let mut geometry = gps_geometry();
        let row = geometry.rows[0];
        geometry.rows = (0..satellites)
            .map(|k| {
                let system = [GnssSystem::Gps, GnssSystem::Galileo][usize::from(k % 2)];
                AraimRow {
                    id: GnssSatelliteId::new(system, k / 2 + 1).unwrap(),
                    system,
                    ..row
                }
            })
            .collect();
        geometry.clock_systems = vec![GnssSystem::Gps, GnssSystem::Galileo];
        let mut ism = reference_gps_galileo_ism();
        ism.satellites.clear();
        for constellation in &mut ism.constellations {
            constellation.p_const = 0.0;
            constellation.default_sat.p_sat = 1.0e-3;
        }
        let allocation = IntegrityAllocation {
            p_threshold_unmonitored: 0.0,
            max_fault_order: order,
            ..IntegrityAllocation::lpv_200()
        };
        enumerate_fault_modes(&geometry, &ism, &allocation)
    };
    // One mode without a fault, then 40, 780, 9,880 and 91,390.
    let modes = list(40, 4).expect("fault modes");
    assert_eq!(modes.len(), 102_091);
    assert!(modes
        .iter()
        .rev()
        .take(91_390)
        .all(|m| m.excluded.len() == 4));
    // More modes than any machine can address.
    assert_eq!(list(140, 70).unwrap_err(), AraimError::NumericalFailure);
}

#[test]
fn add_v3_0_refuses_values_outside_the_input_range_of_araim() {
    let model = |ura, ure, bias, prior| {
        SatelliteIsmModel::add_v3_0(GnssSystem::Gps, 0.7, ura, ure, bias, prior)
    };
    let largest = model(1.0e30, 1.0e30, 1.0e30, 1.0e-5).expect("largest range errors");
    assert_eq!(largest.effective_sigma_int_m, Some(1.0e30));
    assert!(model(0.0, 0.0, 0.0, 0.0).is_ok());
    for (ura, ure, bias, prior) in [
        (1.0e200, 0.5, 0.75, 1.0e-5),
        (1.0, 1.0e200, 0.75, 1.0e-5),
        (f64::NAN, 0.5, 0.75, 1.0e-5),
        (-1.0, 0.5, 0.75, 1.0e-5),
        (1.0, 0.5, f64::INFINITY, 1.0e-5),
        (1.0, 0.5, f64::NAN, 1.0e-5),
        (1.0, 0.5, -1.0, 1.0e-5),
        (1.0, 0.5, 0.75, 1.5),
        (1.0, 0.5, 0.75, 1.0e-150),
    ] {
        assert_eq!(
            model(ura, ure, bias, prior),
            Err(AraimError::InvalidIsm),
            "{ura} {ure} {bias} {prior}"
        );
    }
}
