#![no_main]

mod compute_common;

use arbitrary::Arbitrary;
use compute_common::assert_all_finite;
use libfuzzer_sys::fuzz_target;
use sidereon_core::araim::{
    araim, araim_detailed, araim_with_algorithm, enumerate_fault_modes, reliability_araim,
    reliability_design, wtest_noncentrality, wtest_noncentrality_components, AraimAlgorithm,
    AraimDetailedResult, AraimError, AraimGeometry, AraimRow, ConstellationIsm, FaultModeStatus,
    IntegrityAllocation, Ism, RangeReliabilityRow, ReliabilityOptions, ReliabilityReport,
    SatelliteIsm, SatelliteIsmModel,
};
use sidereon_core::geometry::{line_of_sight_from_az_el_deg, LineOfSight};
use sidereon_core::quality::{
    chi2_inv, chi2_inv_accurate, chi2_inv_cephes, chi2_isf, chi2_isf_accurate, chi2_isf_cephes,
    raim_fde_design, QualityError, RangeFdeOptions, RangeFdeRow,
};
use sidereon_core::{GnssSatelliteId, GnssSystem, Wgs84Geodetic};

#[derive(Debug, Arbitrary)]
struct Input {
    prob: f64,
    dof: u16,
    controls: u8,
    sky: [[i8; 2]; 8],
    los: [f64; 3],
    ism: [f64; 4],
    allocation: f64,
    more_controls: u8,
    max_fault_order: u8,
    budgets: [f64; 6],
    effective_sigmas_m: [f64; 2],
    p_const: f64,
    reliability: [f64; 4],
    residuals_m: [f64; 8],
    weights: [f64; 8],
}

fn check_chi_square(input: &Input) {
    let k = usize::from(input.dof);
    for (quantile, upper) in [
        (
            chi2_inv as fn(f64, usize) -> Result<f64, QualityError>,
            false,
        ),
        (chi2_inv_cephes, false),
        (chi2_inv_accurate, false),
        (chi2_isf, true),
        (chi2_isf_cephes, true),
        (chi2_isf_accurate, true),
    ] {
        let endpoint = if upper { 1.0 } else { 0.0 };
        for k in [k, 1 + k % 513] {
            for p in [input.prob, input.prob.abs().fract(), endpoint] {
                let result = quantile(p, k);
                if p != endpoint && !(p > 0.0 && p < 1.0) {
                    assert!(matches!(result, Err(QualityError::InvalidProbability)));
                } else if k == 0 {
                    assert!(matches!(result, Err(QualityError::InvalidDof)));
                } else if p == endpoint {
                    assert_eq!(result.expect("zero quantile endpoint").to_bits(), 0);
                } else if let Ok(value) = result {
                    assert!(value.is_finite() && value >= 0.0);
                }
            }
        }
    }
}

fn check_araim(detailed: &AraimDetailedResult, allocation: &IntegrityAllocation) {
    let result = &detailed.result;
    assert_eq!(result.available, result.availability);
    assert_eq!(result.fault_modes.len(), detailed.mode_statuses.len());
    let fault_free = &result.fault_modes[0];
    assert!(fault_free.excluded.is_empty() && fault_free.excluded_constellation.is_none());
    assert_all_finite(
        "ARAIM diagnostics",
        [
            result.sigma_acc_h_m,
            result.sigma_acc_v_m,
            result.emt_m,
            result.p_unmonitored,
        ],
    );
    // The conservative allocation can assign an unavailable solution
    // more than the full risk budget when it rejects the fault-free mode.
    assert!(result.p_unmonitored >= 0.0);
    if result.available {
        assert!(result.p_unmonitored <= 1.0);
    }
    for (level, phmi) in [
        (result.hpl_m, allocation.phmi_hor),
        (result.vpl_m, allocation.phmi_vert),
    ] {
        assert!(level >= 0.0);
        if phmi == 0.0 {
            assert_eq!(level, f64::INFINITY);
        } else {
            assert!(!result.available || level.is_finite());
        }
    }
    for (mode, status) in result.fault_modes.iter().zip(&detailed.mode_statuses) {
        assert!((0.0..=1.0).contains(&mode.prior));
        assert_eq!(mode.monitorable, *status != FaultModeStatus::Unmonitorable);
        for value in mode
            .sigma_int_enu_m
            .into_iter()
            .chain(mode.bias_enu_m)
            .chain(mode.threshold_enu_m)
        {
            assert!(value >= 0.0 && (!mode.monitorable || value.is_finite()));
        }
    }
}

fn check_reliability(report: &ReliabilityReport) {
    let summary = &report.summary;
    assert_eq!(summary.n_obs, report.per_observation.len());
    assert_eq!(summary.dof, summary.n_obs - summary.n_params);
    assert_all_finite(
        "reliability summary",
        [
            summary.sum_redundancy,
            summary.lambda0,
            summary.min_redundancy.1,
        ],
    );
    assert_eq!(
        summary.n_uncheckable,
        report
            .per_observation
            .iter()
            .filter(|row| row.uncheckable)
            .count()
    );
    for row in &report.per_observation {
        assert!((0.0..=1.0).contains(&row.redundancy), "{row:?}");
        assert!(summary.min_redundancy.1 <= row.redundancy);
        assert_eq!(row.mdb_m.is_none(), row.uncheckable);
        assert_eq!(row.bias_to_noise.is_none(), row.uncheckable);
        for value in row.mdb_m.into_iter().chain(row.bias_to_noise) {
            assert!(value.is_finite() && value >= 0.0, "{row:?}");
        }
        assert_all_finite(
            "external reliability",
            row.external_enu_m.into_iter().flatten(),
        );
    }
}

/// The value itself, or a probability between 1e-12 and 1 made from it.
fn probability(value: f64, raw: bool) -> f64 {
    if raw || value == 0.0 || !value.is_finite() {
        value
    } else {
        10_f64.powf(-(value.abs() % 12.0))
    }
}

fn check_ranges(input: &Input, geometry: &AraimGeometry, ism: &Ism) {
    let [alpha, beta, lambda0, min_redundancy] = input.reliability;
    if let Ok(both) = wtest_noncentrality_components(alpha, beta) {
        assert_all_finite("w-test noncentrality", [both.delta0, both.lambda0]);
        assert!(both.delta0 > 0.0 && both.lambda0 >= 0.0);
        assert_eq!(
            wtest_noncentrality(alpha, beta).map(f64::to_bits),
            Ok(both.lambda0.to_bits())
        );
    }
    let mut stated = ReliabilityOptions::default();
    stated.alpha = alpha;
    stated.beta = beta;
    stated.lambda0_override = (input.more_controls & 16 != 0).then_some(lambda0);
    stated.min_redundancy = min_redundancy;
    let raw_weights = input.more_controls & 32 != 0;
    let weight = |i: usize| {
        if raw_weights {
            input.weights[i]
        } else {
            0.01 + input.weights[i].abs() % 100.0
        }
    };
    let design: Vec<_> = geometry
        .rows
        .iter()
        .map(|row| {
            let los = row.line_of_sight;
            vec![-los.e_x, -los.e_y, -los.e_z, 1.0]
        })
        .collect();
    let rows: Vec<_> = design
        .iter()
        .enumerate()
        .map(|(i, design_row)| RangeReliabilityRow {
            id: format!("{i}"),
            design_row: design_row.clone(),
            sigma_m: weight(i),
        })
        .collect();
    for options in [ReliabilityOptions::default(), stated] {
        if let Ok(report) = reliability_design(&rows, &options) {
            check_reliability(&report);
        }
        if let Ok(report) = reliability_araim(geometry, ism, &options) {
            check_reliability(&report);
        }
    }

    let rows: Vec<_> = design
        .into_iter()
        .enumerate()
        .map(|(i, design_row)| RangeFdeRow {
            id: format!("{i}"),
            residual_m: input.residuals_m[i],
            design_row,
            weight: weight(i),
        })
        .collect();
    let mut options = RangeFdeOptions::default();
    options.max_exclusions = usize::from(input.max_fault_order >> 4);
    if input.more_controls & 64 != 0 {
        options.p_fa = alpha;
    }
    if let Ok(result) = raim_fde_design(&rows, &options) {
        assert_eq!(result.excluded.len(), result.iterations);
        assert!(result.iterations <= options.max_exclusions);
        assert_eq!(result.diagnostics.len(), rows.len());
        assert_all_finite("range FDE state", result.state_correction.iter().copied());
        assert_all_finite(
            "range FDE covariance",
            result.state_covariance.iter().flatten().copied(),
        );
        let test = result.global_test;
        assert!(test.weighted_sum_squares.is_finite() && test.weighted_sum_squares >= 0.0);
        assert_eq!(test.dof, (rows.len() - result.excluded.len()) as isize - 4);
        assert_eq!(test.testable, test.dof > 0);
        assert_eq!(test.threshold.is_some(), test.testable);
        assert_eq!(
            test.fault_detected,
            test.threshold
                .is_some_and(|threshold| test.weighted_sum_squares > threshold)
        );
        for (row, diagnostic) in rows.iter().zip(&result.diagnostics) {
            assert_eq!(row.id, diagnostic.id);
            assert_eq!(diagnostic.excluded, result.excluded.contains(&row.id));
            assert_all_finite(
                "range FDE residuals",
                [
                    diagnostic.post_fit_residual_m,
                    diagnostic.normalized_residual,
                ],
            );
        }
    }
}

fuzz_target!(|input: Input| {
    check_chi_square(&input);

    let receiver = Wgs84Geodetic::new(0.97, 0.19, 0.0).expect("station coordinates");
    let systems = [GnssSystem::Gps, GnssSystem::Galileo];
    let n = 4 + usize::from(input.controls % 5);
    let dual = input.controls & 8 != 0;
    let mut rows: Vec<_> = input.sky[..n]
        .iter()
        .enumerate()
        .map(|(i, &[az, el])| {
            let system = systems[usize::from(dual && i % 2 == 1)];
            let az = 53.0 * i as f64 + f64::from(az);
            let el = (5.0 + 11.0 * i as f64 + f64::from(el)).rem_euclid(85.0);
            AraimRow {
                id: GnssSatelliteId::new(system, i as u8 + 1).expect("satellite ID"),
                line_of_sight: line_of_sight_from_az_el_deg(az.rem_euclid(360.0), el, receiver)
                    .expect("sky angles"),
                system,
                elevation_rad: el.to_radians(),
            }
        })
        .collect();
    if input.controls & 16 != 0 {
        rows[0].line_of_sight = LineOfSight::new(input.los[0], input.los[1], input.los[2]);
    }
    if input.more_controls & 1 != 0 {
        rows[1].id = rows[0].id;
    }
    let clock_systems = systems[..1 + usize::from(dual)].to_vec();
    let [integrity, accuracy, bias, prior] = input.ism;
    let model = if input.controls & 32 == 0 {
        SatelliteIsmModel::new(1.0, 0.8, 0.1, 1.0e-5)
    } else {
        SatelliteIsmModel::new(integrity, accuracy, bias, prior)
    };
    let mut satellites = Vec::new();
    if input.more_controls & 2 != 0 {
        let row = &rows[2];
        let [int, acc] = input.effective_sigmas_m;
        satellites.push(SatelliteIsm::new_with_effective_sigmas(
            row.id,
            model.sigma_ura_m,
            model.sigma_ure_m,
            model.b_nom_m,
            model.p_sat,
            int,
            acc,
        ));
    }
    for row in &rows {
        if let Ok(model) = SatelliteIsmModel::add_v3_0(
            row.system,
            row.elevation_rad,
            integrity,
            accuracy,
            bias,
            prior,
        ) {
            assert_all_finite(
                "ADD v3.0 effective sigmas",
                [model.effective_sigma_int_m, model.effective_sigma_acc_m]
                    .into_iter()
                    .flatten(),
            );
        }
    }
    let raw = input.more_controls & 8 != 0;
    let p_const = if input.more_controls & 4 == 0 {
        1.0e-5
    } else {
        probability(input.p_const, raw)
    };
    let ism = Ism::new(
        clock_systems
            .iter()
            .map(|&system| ConstellationIsm::new(system, p_const, model))
            .collect(),
        satellites,
    );
    let geometry = AraimGeometry {
        rows,
        receiver,
        clock_systems,
        ut1_degraded: None,
    };
    check_ranges(&input, &geometry, &ism);

    let mut allocation = IntegrityAllocation::lpv_200();
    if input.controls & 64 != 0 {
        allocation.p_threshold_unmonitored = input.allocation;
    }
    if input.controls & 128 != 0 {
        let [vert, hor, pfa_vert, pfa_hor, p_emt, total] =
            input.budgets.map(|value| probability(value, raw));
        allocation.phmi_vert = vert;
        allocation.phmi_hor = hor;
        allocation.pfa_vert = pfa_vert;
        allocation.pfa_hor = pfa_hor;
        allocation.p_emt = p_emt;
        allocation.phmi_total = if raw { total } else { vert + hor };
    }
    if input.more_controls & 128 != 0 {
        allocation.max_fault_order = usize::from(input.max_fault_order % 5);
    }
    let mut reversed = geometry.clone();
    reversed.rows.reverse();
    let modes = enumerate_fault_modes(&geometry, &ism, &allocation);
    for algorithm in [
        AraimAlgorithm::Conservative,
        AraimAlgorithm::MaastAutomatic,
        AraimAlgorithm::AddFirstPass,
    ] {
        let detailed = araim_detailed(&geometry, &ism, &allocation, algorithm);
        assert_ne!(
            detailed.as_ref().err(),
            Some(&AraimError::NumericalFailure),
            "a few modes need little memory"
        );
        assert_eq!(
            araim_with_algorithm(&geometry, &ism, &allocation, algorithm),
            detailed.clone().map(|detailed| detailed.result)
        );
        // The levels are the exact ones of the geometry, rounded once.
        let other = araim_detailed(&reversed, &ism, &allocation, algorithm);
        assert_eq!(other, detailed);
        if algorithm == AraimAlgorithm::default() {
            assert_eq!(
                araim(&geometry, &ism, &allocation),
                detailed.clone().map(|detailed| detailed.result)
            );
        }
        let Ok(detailed) = detailed else {
            continue;
        };
        check_araim(&detailed, &allocation);
        if algorithm != AraimAlgorithm::MaastAutomatic {
            let modes = modes.as_ref().expect("the solve enumerates the same modes");
            assert!(modes
                .iter()
                .map(|m| (&m.excluded, m.excluded_constellation, m.prior.to_bits()))
                .eq(detailed.result.fault_modes.iter().map(|m| (
                    &m.excluded,
                    m.excluded_constellation,
                    m.prior.to_bits()
                ))));
        }
    }
});
