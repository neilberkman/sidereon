//! Every default is accepted by the function that reads it.

use sidereon_core::araim::{reliability_design, RangeReliabilityRow, ReliabilityOptions};
use sidereon_core::carrier_phase::{self, CycleSlipOptions};
use sidereon_core::precise_positioning::{
    self as ppp, thin_shell_mapping_function, CycleSlipConfig, TecConfig,
};
use sidereon_core::quality::{
    pseudorange_variance, raim, raim_fde_design, PseudorangeVarianceOptions, RaimInput,
    RaimOptions, RangeFdeOptions, RangeFdeRow,
};

/// A design of full rank with nine rows and four states.
fn design() -> Vec<Vec<f64>> {
    (0..9_i32)
        .map(|i| {
            vec![
                f64::from(i % 3 - 1),
                f64::from(i / 3 - 1),
                f64::from(i * i) / 64.0,
                1.0,
            ]
        })
        .collect()
}

#[test]
fn integrity_functions_accept_their_defaults() {
    pseudorange_variance(30.0, PseudorangeVarianceOptions::default()).expect("variance");

    let ids = || (1..=9).map(|prn| format!("G{prn:02}"));
    let input = RaimInput {
        used_sats: ids().collect(),
        residuals_m: vec![0.1; 9],
        variances_m2: Some(vec![1.0; 9]),
    };
    raim(&input, &RaimOptions::default()).expect("RAIM");

    let rows: Vec<_> = ids()
        .zip(design())
        .map(|(id, design_row)| RangeFdeRow {
            id,
            residual_m: 0.1,
            design_row,
            weight: 1.0,
        })
        .collect();
    raim_fde_design(&rows, &RangeFdeOptions::default()).expect("range FDE");

    let rows: Vec<_> = ids()
        .zip(design())
        .map(|(id, design_row)| RangeReliabilityRow {
            id,
            design_row,
            sigma_m: 1.0,
        })
        .collect();
    reliability_design(&rows, &ReliabilityOptions::default()).expect("reliability");
}

#[test]
fn carrier_phase_functions_accept_their_defaults() {
    carrier_phase::detect_cycle_slips(&[], CycleSlipOptions::default()).expect("arc");
    ppp::detect_cycle_slips(&[], CycleSlipConfig::default()).expect("epochs");
    thin_shell_mapping_function(0.5, TecConfig::default()).expect("mapping");
}
