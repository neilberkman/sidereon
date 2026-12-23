use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use nalgebra::{Matrix3, Vector3};
use sidereon_core::astro::math::vec3::norm3;
use sidereon_core::dgnss::{solve_position, CodeObservation};
use sidereon_core::ephemeris::EphemerisSource;
use sidereon_core::ephemeris::Sp3;
use sidereon_core::fusion::GnssFixStatus;
use sidereon_core::observables::ObservableEphemerisSource;
use sidereon_core::positioning::{
    solve_static_reference_station_rinex, spp_inputs_from_rinex_obs, RinexSppAssemblySource,
    RinexSppOptions, SolvePolicy, StaticReferenceCarrierRinexOptions,
    StaticReferenceCarrierSolution, StaticReferenceCodeSolution, StaticReferenceFixStatus,
    StaticReferenceModeError, StaticReferenceModeReport, StaticReferenceModeStatus,
    StaticReferenceStationError, StaticReferenceStationMode, StaticReferenceStationRinexOptions,
    StaticReferenceStationSolution,
};
use sidereon_core::rinex::observations::{observation_values, ObservationFilter, RinexObs};
use sidereon_core::rtk::BaselineReferenceSelection;
use sidereon_core::rtk_filter::{CycleSlipPolicy, FloatResidual, IntegerStatus};
use sidereon_core::rtk_filter::{
    DynamicsModel, FixedSolveOpts, FloatSolveOpts, MeasModel, ResidualValidationOpts, RtkArcConfig,
    RtkArcPreprocessing, RtkRinexArcOptions, RtkRinexReceiver, RtkRinexSignalPair,
    RtkRinexUnresolvedCarrier, RtkStaticArcConfig, SearchOpts, StochasticModel, UpdateOpts,
    ValidatedFixedSolveOpts,
};
use sidereon_core::GnssSystem;

const WTZR_MARKER_M: [f64; 3] = [4075580.3111, 931854.0543, 4801568.2808];
const WTZZ_MARKER_M: [f64; 3] = [4075579.1913, 931853.3696, 4801569.1897];

fn fixture_path(parts: &[&str]) -> PathBuf {
    parts.iter().fold(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures"),
        |path, part| path.join(part),
    )
}

fn load_text(parts: &[&str]) -> String {
    std::fs::read_to_string(fixture_path(parts)).expect("read fixture")
}

fn load_sp3() -> Sp3 {
    let text = load_text(&["sp3", "GBM0MGXRAP_20201770000_01D_05M_ORB_120epoch.sp3"]);
    Sp3::parse(text.as_bytes()).expect("parse SP3")
}

fn load_wettzell_obs() -> (RinexObs, RinexObs) {
    let reference_obs = RinexObs::parse(&load_text(&[
        "obs",
        "WTZR00DEU_R_20201770000_01D_30S_MO_120epoch.rnx",
    ]))
    .expect("parse WTZR OBS");
    let rover_obs = RinexObs::parse(&load_text(&[
        "obs",
        "WTZZ00DEU_R_20201770000_01D_30S_MO_120epoch.rnx",
    ]))
    .expect("parse WTZZ OBS");
    (reference_obs, rover_obs)
}

fn arp_position(marker_m: [f64; 3], obs: &RinexObs) -> [f64; 3] {
    let [height_m, east_m, north_m] = obs
        .header()
        .antenna_delta_hen_m
        .expect("RINEX antenna delta H/E/N");
    assert_eq!(east_m, 0.0);
    assert_eq!(north_m, 0.0);
    let inv_norm = 1.0
        / (marker_m[0] * marker_m[0] + marker_m[1] * marker_m[1] + marker_m[2] * marker_m[2])
            .sqrt();
    [
        marker_m[0] + marker_m[0] * inv_norm * height_m,
        marker_m[1] + marker_m[1] * inv_norm * height_m,
        marker_m[2] + marker_m[2] * inv_norm * height_m,
    ]
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn bits3(v: [f64; 3]) -> [u64; 3] {
    v.map(f64::to_bits)
}

fn bits33(m: [[f64; 3]; 3]) -> [[u64; 3]; 3] {
    m.map(bits3)
}

/// The fixed or float solve inside a carrier detail: its baseline, ECEF
/// covariance, residual rows and measurement count.
struct CarrierBranch<'a> {
    baseline_m: [f64; 3],
    covariance_ecef_m2: [[f64; 3]; 3],
    residuals: &'a [FloatResidual],
    n_observations: usize,
}

fn carrier_branch(carrier: &StaticReferenceCarrierSolution, fixed: bool) -> CarrierBranch<'_> {
    if fixed {
        let fixed = &carrier.rtk_solution.fixed_solution.fixed_solution;
        CarrierBranch {
            baseline_m: fixed.baseline_m,
            covariance_ecef_m2: fixed.baseline_covariance_m2,
            residuals: &fixed.residuals,
            n_observations: fixed.n_observations,
        }
    } else {
        let float = &carrier.rtk_solution.float_solution;
        CarrierBranch {
            baseline_m: float.baseline_m,
            covariance_ecef_m2: float.baseline_covariance_m2,
            residuals: &float.residuals,
            n_observations: float.n_observations,
        }
    }
}

fn relative_match(actual: Option<f64>, expected: f64) -> bool {
    actual.is_some_and(|actual| (actual - expected).abs() <= 1.0e-12 * expected)
}

/// Every way a carrier detail departs from the branch its integer status
/// selects: the fixed solve when the integer search fixed, the float solve
/// otherwise. Each field is named.
///
/// The bits of the assembly are pinned to NumPy, Skyfield and RTKLIB by the
/// crate's `carrier_assembly_matches_numpy_skyfield_and_rtklib_for_each_branch`.
/// Here the detail is tied to the selected solve: the baseline, the ECEF
/// covariance and the position as the reference plus that baseline exactly;
/// the length as the in-order NETLIB `DDOT` norm; and the ENU trace and each
/// epoch's code, phase and combined residual RMS over that solve's rows within
/// a relative 1e-12.
fn carrier_mismatches(
    carrier: &StaticReferenceCarrierSolution,
    reference_m: [f64; 3],
    with_geodetic: bool,
) -> Vec<String> {
    let fixed = carrier.integer_status == IntegerStatus::Fixed;
    let branch = carrier_branch(carrier, fixed);
    let mode = if fixed {
        StaticReferenceStationMode::CarrierFixed
    } else {
        StaticReferenceStationMode::CarrierFloat
    };
    let mut found = Vec::new();
    let mut check = |field: String, same: bool| {
        if !same {
            found.push(field);
        }
    };
    check(
        "baseline".into(),
        bits3(carrier.baseline_vector_m) == bits3(branch.baseline_m),
    );
    let position_m = [
        reference_m[0] + branch.baseline_m[0],
        reference_m[1] + branch.baseline_m[1],
        reference_m[2] + branch.baseline_m[2],
    ];
    check(
        "position".into(),
        bits3(carrier.position.as_array()) == bits3(position_m),
    );
    check(
        "baseline length".into(),
        carrier.baseline_m.to_bits() == norm3(branch.baseline_m).to_bits(),
    );
    check(
        "ECEF covariance".into(),
        bits33(carrier.covariance.position_ecef_m2) == bits33(branch.covariance_ecef_m2),
    );
    let trace = |m: [[f64; 3]; 3]| m[0][0] + m[1][1] + m[2][2];
    check(
        "ENU covariance trace".into(),
        relative_match(
            Some(trace(carrier.covariance.position_enu_m2)),
            trace(branch.covariance_ecef_m2),
        ),
    );
    check(
        "geodetic presence".into(),
        carrier.geodetic.is_some() == with_geodetic,
    );

    #[derive(Default)]
    struct Rows {
        satellites: BTreeSet<String>,
        code_m: Vec<f64>,
        phase_m: Vec<f64>,
    }
    let mut epochs = BTreeMap::<usize, Rows>::new();
    for row in branch.residuals {
        let epoch = epochs.entry(row.epoch_index).or_default();
        epoch.satellites.insert(row.satellite_id.clone());
        epoch.code_m.push(row.code_m);
        epoch.phase_m.push(row.phase_m);
    }
    let rms = |values: &[f64]| {
        (values.iter().map(|value| value * value).sum::<f64>() / values.len() as f64).sqrt()
    };
    check(
        "diagnostic count".into(),
        carrier.diagnostics.len() == epochs.len(),
    );
    for (row, (&at, rows)) in carrier.diagnostics.iter().zip(&epochs) {
        let combined = [rows.code_m.as_slice(), rows.phase_m.as_slice()].concat();
        check(format!("epoch {at} mode"), row.mode == mode);
        check(format!("epoch {at} index"), row.epoch_index == at);
        check(
            format!("epoch {at} satellites"),
            row.used_satellites.iter().eq(rows.satellites.iter()),
        );
        check(
            format!("epoch {at} rejected"),
            row.rejected_satellite_count == 0,
        );
        check(
            format!("epoch {at} code RMS"),
            relative_match(row.code_residual_rms_m, rms(&rows.code_m)),
        );
        check(
            format!("epoch {at} phase RMS"),
            relative_match(row.phase_residual_rms_m, rms(&rows.phase_m)),
        );
        check(
            format!("epoch {at} RMS"),
            relative_match(row.residual_rms_m, rms(&combined)),
        );
    }
    found
}

/// The checks of [`carrier_mismatches`] tell the branches apart: the other
/// branch's covariance, or diagnostics formed without the phase rows, fail
/// them.
fn assert_carrier_checks_reject_other_branch_and_missing_phase(
    carrier: &StaticReferenceCarrierSolution,
    reference_m: [f64; 3],
    with_geodetic: bool,
) {
    let fixed = carrier.integer_status == IntegerStatus::Fixed;
    let other = carrier_branch(carrier, !fixed);
    assert_ne!(
        bits33(other.covariance_ecef_m2),
        bits33(carrier_branch(carrier, fixed).covariance_ecef_m2)
    );
    let mut wrong = carrier.clone();
    wrong.covariance.position_ecef_m2 = other.covariance_ecef_m2;
    assert_eq!(
        carrier_mismatches(&wrong, reference_m, with_geodetic),
        ["ECEF covariance"]
    );
    // A rotation keeps the trace, so the other branch's matrix stands in for
    // its ENU covariance here.
    let mut wrong = carrier.clone();
    wrong.covariance.position_enu_m2 = other.covariance_ecef_m2;
    assert_eq!(
        carrier_mismatches(&wrong, reference_m, with_geodetic),
        ["ENU covariance trace"]
    );

    let mut wrong = carrier.clone();
    for row in &mut wrong.diagnostics {
        row.phase_residual_rms_m = None;
        row.residual_rms_m = row.code_residual_rms_m;
    }
    let omitted: Vec<String> = carrier
        .diagnostics
        .iter()
        .flat_map(|row| {
            let at = row.epoch_index;
            [format!("epoch {at} phase RMS"), format!("epoch {at} RMS")]
        })
        .collect();
    assert_eq!(
        carrier_mismatches(&wrong, reference_m, with_geodetic),
        omitted
    );
}

/// The station's selected coordinate, covariance, baseline, diagnostics and
/// UT1 report are the carrier detail's.
fn assert_selects_carrier(solution: &StaticReferenceStationSolution) {
    let carrier = solution.carrier_solution.as_ref().expect("carrier detail");
    assert_eq!(
        bits3(solution.position.as_array()),
        bits3(carrier.position.as_array())
    );
    assert_eq!(
        solution
            .geodetic
            .map(|g| bits3([g.lat_rad, g.lon_rad, g.height_m])),
        carrier
            .geodetic
            .map(|g| bits3([g.lat_rad, g.lon_rad, g.height_m]))
    );
    assert_eq!(
        bits33(solution.covariance.position_ecef_m2),
        bits33(carrier.covariance.position_ecef_m2)
    );
    assert_eq!(
        bits33(solution.covariance.position_enu_m2),
        bits33(carrier.covariance.position_enu_m2)
    );
    assert_eq!(
        bits3(solution.baseline_vector_m),
        bits3(carrier.baseline_vector_m)
    );
    assert_eq!(solution.baseline_m.to_bits(), carrier.baseline_m.to_bits());
    assert_eq!(solution.diagnostics, carrier.diagnostics);
    assert_eq!(solution.ut1_degraded, carrier.ut1_degraded);
}

/// As [`assert_selects_carrier`], for the code-DGNSS detail.
fn assert_selects_code(solution: &StaticReferenceStationSolution) {
    let code: &StaticReferenceCodeSolution = solution.code_solution.as_ref().expect("code detail");
    assert_eq!(
        bits3(solution.position.as_array()),
        bits3(code.position.as_array())
    );
    assert_eq!(
        solution
            .geodetic
            .map(|g| bits3([g.lat_rad, g.lon_rad, g.height_m])),
        code.geodetic
            .map(|g| bits3([g.lat_rad, g.lon_rad, g.height_m]))
    );
    assert_eq!(
        bits33(solution.covariance.position_ecef_m2),
        bits33(code.covariance.position_ecef_m2)
    );
    assert_eq!(
        bits33(solution.covariance.position_enu_m2),
        bits33(code.covariance.position_enu_m2)
    );
    assert_eq!(
        bits3(solution.baseline_vector_m),
        bits3(code.baseline_vector_m)
    );
    assert_eq!(solution.baseline_m.to_bits(), code.baseline_m.to_bits());
    assert_eq!(solution.diagnostics, code.diagnostics);
    assert_eq!(solution.ut1_degraded, code.ut1_degraded);
}

/// The solved carrier report: its mode, epoch count, measurement count from
/// the selected solve, and nothing skipped or unresolved on these arcs.
fn assert_carrier_report(
    report: &StaticReferenceModeReport,
    carrier: &StaticReferenceCarrierSolution,
) {
    let fixed = carrier.integer_status == IntegerStatus::Fixed;
    let mode = if fixed {
        StaticReferenceStationMode::CarrierFixed
    } else {
        StaticReferenceStationMode::CarrierFloat
    };
    assert_eq!(report.mode, mode);
    assert_eq!(report.status, StaticReferenceModeStatus::Solved);
    assert_eq!(report.error, None);
    assert_eq!(report.used_epochs, carrier.diagnostics.len());
    assert_eq!(
        report.used_measurements,
        carrier_branch(carrier, fixed).n_observations
    );
    assert_eq!(report.skipped_epochs, 0);
    assert!(report.unresolved_carriers.is_empty());
}

/// The carrier solve's satellite identifiers: one GPS reference, G30, and
/// residual rows whose satellites are the diagnostics' satellites.
fn assert_carrier_ids(carrier: &StaticReferenceCarrierSolution) {
    assert_eq!(
        carrier.rtk_solution.references,
        BTreeMap::from([("G".to_string(), "G30".to_string())])
    );
    for fixed in [true, false] {
        let residuals = carrier_branch(carrier, fixed).residuals;
        assert!(residuals
            .iter()
            .all(|row| row.reference_satellite_id == "G30" && row.satellite_id != "G30"));
    }
    let reported: BTreeSet<&str> = carrier
        .diagnostics
        .iter()
        .flat_map(|row| row.used_satellites.iter().map(String::as_str))
        .collect();
    let fixed = carrier.integer_status == IntegerStatus::Fixed;
    let rows: BTreeSet<&str> = carrier_branch(carrier, fixed)
        .residuals
        .iter()
        .map(|row| row.satellite_id.as_str())
        .collect();
    assert_eq!(reported, rows);
    assert!(reported.iter().all(|sat| sat.starts_with('G')));
}

fn simple_model() -> MeasModel {
    MeasModel {
        code_sigma_m: 2.0,
        phase_sigma_m: 0.01,
        sagnac: true,
        stochastic: StochasticModel::Simple {
            elevation_weighting: true,
        },
    }
}

fn carrier_options(
    reference_position_m: [f64; 3],
    max_epochs: usize,
) -> StaticReferenceCarrierRinexOptions {
    let mut arc_options = RtkRinexArcOptions::gps_l1_c();
    arc_options.max_epochs = Some(max_epochs);
    arc_options.include_prediction_time = false;
    let update_opts = UpdateOpts {
        hold_sigma_m: 1.0e-4,
        position_tol_m: 1.0e-4,
        ambiguity_tol_m: 1.0e-4,
        max_iterations: 10,
        process_noise_baseline_sigma_m: 0.0,
        dynamics_model: DynamicsModel::ConstantPosition,
        float_only_systems: Vec::new(),
        report_residuals: true,
        receiver_antenna_corrections: None,
        ar_arming_sigma_m: None,
        search: SearchOpts {
            ratio_threshold: 3.0,
        },
    };
    let preprocessing = RtkArcPreprocessing {
        cycle_slip: Some(CycleSlipPolicy::SplitArc),
        hatch_window_cap: None,
        elevation_mask_deg: None,
    };
    let arc = RtkArcConfig::new(
        reference_position_m,
        BaselineReferenceSelection::Auto,
        simple_model(),
        30.0,
        30.0,
        [0.0, 0.0, 0.0],
        BTreeMap::new(),
        BTreeMap::new(),
        update_opts,
        preprocessing,
    );
    let opts = ValidatedFixedSolveOpts {
        float: FloatSolveOpts {
            position_tol_m: 1.0e-4,
            ambiguity_tol_m: 1.0e-4,
            max_iterations: 10,
        },
        fixed: FixedSolveOpts {
            position_tol_m: 1.0e-4,
            ambiguity_tol_m: 1.0e-4,
            max_iterations: 10,
            ratio_threshold: 3.0,
            partial_ambiguity_resolution: true,
            partial_min_ambiguities: 4,
        },
        residual: ResidualValidationOpts {
            threshold_sigma: None,
            max_exclusions: 0,
        },
    };
    StaticReferenceCarrierRinexOptions::new(arc_options, RtkStaticArcConfig::new(arc, opts))
}

fn assert_covariance_psd(covariance: [[f64; 3]; 3]) {
    let matrix = Matrix3::from_row_slice(&[
        covariance[0][0],
        covariance[0][1],
        covariance[0][2],
        covariance[1][0],
        covariance[1][1],
        covariance[1][2],
        covariance[2][0],
        covariance[2][1],
        covariance[2][2],
    ]);
    let eigen = matrix.symmetric_eigen();
    let scale = covariance
        .iter()
        .flatten()
        .fold(1.0_f64, |acc, value| acc.max(value.abs()));
    for value in eigen.eigenvalues.iter() {
        assert!(
            *value >= -1.0e-12 * scale,
            "negative covariance eigenvalue {value}"
        );
    }
}

/// The error lies within three standard deviations along its own direction,
/// and that bound is below `max_three_sigma_m`.
fn assert_error_inside_three_sigma(
    error_m: [f64; 3],
    covariance_m2: [[f64; 3]; 3],
    max_three_sigma_m: f64,
) {
    let error_norm_m = norm3(error_m);
    assert!(error_norm_m > 0.0);
    let matrix = Matrix3::from_row_slice(&[
        covariance_m2[0][0],
        covariance_m2[0][1],
        covariance_m2[0][2],
        covariance_m2[1][0],
        covariance_m2[1][1],
        covariance_m2[1][2],
        covariance_m2[2][0],
        covariance_m2[2][1],
        covariance_m2[2][2],
    ]);
    let unit = Vector3::new(error_m[0], error_m[1], error_m[2]) / error_norm_m;
    let variance_along_error_m2 = unit.dot(&(matrix * unit));
    assert!(variance_along_error_m2 > 0.0);
    let three_sigma_m = 3.0 * variance_along_error_m2.sqrt();
    assert!(
        error_norm_m <= three_sigma_m,
        "error {error_norm_m:.6} m exceeds 3-sigma bound {three_sigma_m:.6} m"
    );
    assert!(
        three_sigma_m < max_three_sigma_m,
        "covariance is too loose for the WTZR/WTZZ fast-static oracle: {three_sigma_m:.6} m"
    );
}

#[test]
fn wettzell_reference_station_static_returns_coordinate_and_covariance() {
    let sp3 = load_sp3();
    let (mut reference_obs, mut rover_obs) = load_wettzell_obs();
    reference_obs.epochs.truncate(24);
    rover_obs.epochs.truncate(24);
    let reference_arp_m = arp_position(WTZR_MARKER_M, &reference_obs);
    let rover_arp_truth_m = arp_position(WTZZ_MARKER_M, &rover_obs);
    let code_options = RinexSppOptions::default_for(&rover_obs).expect("default signal policy");
    let options = StaticReferenceStationRinexOptions::code_and_carrier(
        code_options,
        carrier_options(reference_arp_m, 24),
        true,
    );

    let solution = solve_static_reference_station_rinex(
        &sp3,
        &reference_obs,
        &rover_obs,
        reference_arp_m,
        &options,
    )
    .expect("static reference-station solve");

    let position_m = solution.position.as_array();
    let error_m = sub3(position_m, rover_arp_truth_m);
    let error_norm_m = norm3(error_m);
    assert_eq!(solution.mode, StaticReferenceStationMode::CarrierFixed);
    assert_eq!(solution.fix_status, StaticReferenceFixStatus::CarrierFixed);
    assert!(error_norm_m < 0.08, "WTZZ ARP error {error_norm_m:.6} m");
    assert_covariance_psd(solution.covariance.position_ecef_m2);
    assert_error_inside_three_sigma(error_m, solution.covariance.position_ecef_m2, 0.30);

    let carrier = solution.carrier_solution.as_ref().expect("carrier detail");
    assert_eq!(carrier.integer_status, IntegerStatus::Fixed);
    assert!(carrier.integer_ratio.expect("integer ratio") > 3.0);
    assert_selects_carrier(&solution);
    assert_eq!(
        carrier_mismatches(carrier, reference_arp_m, true),
        Vec::<String>::new()
    );
    assert_carrier_checks_reject_other_branch_and_missing_phase(carrier, reference_arp_m, true);
    assert_carrier_ids(carrier);
    assert_eq!(carrier.diagnostics.len(), 24);
    assert!(solution.geodetic.is_some());

    let code = solution.code_solution.as_ref().expect("code detail");
    assert!(code.static_solution.is_some());
    assert!(code.geodetic.is_some());
    assert_eq!(code.diagnostics.len(), 24);
    assert_eq!(
        solution
            .mode_reports
            .iter()
            .map(|report| (report.mode, report.status))
            .collect::<Vec<_>>(),
        [
            (
                StaticReferenceStationMode::CodeDgnss,
                StaticReferenceModeStatus::Solved
            ),
            (
                StaticReferenceStationMode::CarrierFixed,
                StaticReferenceModeStatus::Solved
            ),
        ]
    );
    assert_eq!(solution.mode_reports[0].used_epochs, 24);
    assert_carrier_report(&solution.mode_reports[1], carrier);

    eprintln!(
        "WTZR/WTZZ static reference station: mode={:?} pos={:?} error={:.6} m 3sigma_along={:.6} m",
        solution.mode,
        position_m,
        error_norm_m,
        three_sigma_along(error_m, solution.covariance.position_ecef_m2)
    );
}

/// One matched epoch goes through the DGNSS solve and several through the static solve.
#[test]
fn the_code_policy_applies_to_one_and_to_several_epochs() {
    let sp3 = load_sp3();
    let (mut reference_obs, mut rover_obs) = load_wettzell_obs();
    let reference_arp_m = arp_position(WTZR_MARKER_M, &reference_obs);
    for epochs in [4, 1] {
        reference_obs.epochs.truncate(epochs);
        rover_obs.epochs.truncate(epochs);
        let code = RinexSppOptions::default_for(&rover_obs).expect("default signal policy");
        let far = code.clone().with_initial_guess([1.0e30, 0.0, 0.0, 0.0]);
        let solve = |code: &RinexSppOptions, policy| {
            let options = StaticReferenceStationRinexOptions::code_only(code.clone(), false)
                .with_code_policy(policy);
            solve_static_reference_station_rinex(
                &sp3,
                &reference_obs,
                &rover_obs,
                reference_arp_m,
                &options,
            )
            .map(|solution| solution.position.as_array())
        };
        let plain = SolvePolicy::default();
        let expected = solve(&code, plain).expect("code solution");
        let limit = plain.validation.with_max_pdop(Some(1e-3));
        assert!(solve(&code, plain.with_validation(limit)).is_err());
        assert!(solve(&far, plain).is_err());
        let found = solve(&far, plain.with_coarse_search_seeds(Some(24))).expect("coarse search");
        assert!(norm3(sub3(found, expected)) < 1e-3);
    }
}

#[test]
fn code_solution_outprioritizes_unfixed_carrier_float() {
    let sp3 = load_sp3();
    let (mut reference_obs, mut rover_obs) = load_wettzell_obs();
    reference_obs.epochs.truncate(24);
    rover_obs.epochs.truncate(24);
    let reference_arp_m = arp_position(WTZR_MARKER_M, &reference_obs);
    let code_options = RinexSppOptions::default_for(&rover_obs).expect("default signal policy");
    let mut carrier = carrier_options(reference_arp_m, 24);
    carrier.static_config.opts.fixed.ratio_threshold = 1.0e12;
    carrier.static_config.arc.update_opts.search.ratio_threshold = 1.0e12;
    let options = StaticReferenceStationRinexOptions::code_and_carrier(code_options, carrier, true);

    let solution = solve_static_reference_station_rinex(
        &sp3,
        &reference_obs,
        &rover_obs,
        reference_arp_m,
        &options,
    )
    .expect("static reference-station solve");

    assert_eq!(solution.mode, StaticReferenceStationMode::CodeDgnss);
    assert_eq!(solution.fix_status, StaticReferenceFixStatus::CodeDgnss);
    assert_selects_code(&solution);
    let code = solution.code_solution.as_ref().expect("code detail");
    assert!(code.static_solution.is_some());
    assert!(solution.geodetic.is_some());

    // The carrier detail still reports its float baseline.
    let carrier = solution.carrier_solution.as_ref().expect("carrier detail");
    assert_eq!(carrier.integer_status, IntegerStatus::NotFixed);
    assert_eq!(
        carrier_mismatches(carrier, reference_arp_m, true),
        Vec::<String>::new()
    );
    assert_carrier_checks_reject_other_branch_and_missing_phase(carrier, reference_arp_m, true);
    assert_carrier_ids(carrier);
    assert_eq!(
        solution
            .mode_reports
            .iter()
            .map(|report| (report.mode, report.status))
            .collect::<Vec<_>>(),
        [
            (
                StaticReferenceStationMode::CodeDgnss,
                StaticReferenceModeStatus::Solved
            ),
            (
                StaticReferenceStationMode::CarrierFloat,
                StaticReferenceModeStatus::Solved
            ),
        ]
    );
    assert_carrier_report(&solution.mode_reports[1], carrier);
}

/// With code-DGNSS disabled, a carrier solve that does not fix reports its
/// float baseline as the station coordinate, without geodetic coordinates when
/// none are requested.
#[test]
fn carrier_only_station_falls_back_to_the_float_baseline() {
    let sp3 = load_sp3();
    let (mut reference_obs, mut rover_obs) = load_wettzell_obs();
    reference_obs.epochs.truncate(24);
    rover_obs.epochs.truncate(24);
    let reference_arp_m = arp_position(WTZR_MARKER_M, &reference_obs);
    let rover_arp_truth_m = arp_position(WTZZ_MARKER_M, &rover_obs);
    let mut carrier = carrier_options(reference_arp_m, 24);
    carrier.static_config.opts.fixed.ratio_threshold = 1.0e12;
    carrier.static_config.arc.update_opts.search.ratio_threshold = 1.0e12;
    let options = StaticReferenceStationRinexOptions::carrier_only(carrier, false);

    let solution = solve_static_reference_station_rinex(
        &sp3,
        &reference_obs,
        &rover_obs,
        reference_arp_m,
        &options,
    )
    .expect("static reference-station solve");

    assert_eq!(solution.mode, StaticReferenceStationMode::CarrierFloat);
    assert_eq!(solution.fix_status, StaticReferenceFixStatus::CarrierFloat);
    assert!(solution.code_solution.is_none());
    assert!(solution.geodetic.is_none());
    assert_selects_carrier(&solution);
    let carrier = solution.carrier_solution.as_ref().expect("carrier detail");
    assert_eq!(carrier.integer_status, IntegerStatus::NotFixed);
    assert!(carrier.geodetic.is_none());
    assert_eq!(
        carrier_mismatches(carrier, reference_arp_m, false),
        Vec::<String>::new()
    );
    assert_carrier_checks_reject_other_branch_and_missing_phase(carrier, reference_arp_m, false);
    assert_carrier_ids(carrier);
    assert_eq!(carrier.diagnostics.len(), 24);
    assert_eq!(solution.mode_reports.len(), 1);
    assert_carrier_report(&solution.mode_reports[0], carrier);

    let error_m = sub3(solution.position.as_array(), rover_arp_truth_m);
    let error_norm_m = norm3(error_m);
    eprintln!(
        "WTZR/WTZZ float station: error={error_norm_m:.6} m 3sigma_along={:.6} m",
        three_sigma_along(error_m, solution.covariance.position_ecef_m2)
    );
    // Twelve minutes of L1 float carrier: decimetre error, metre-level bound.
    assert!(
        error_norm_m < 0.15,
        "WTZZ ARP float error {error_norm_m:.6} m"
    );
    assert_covariance_psd(solution.covariance.position_ecef_m2);
    assert_error_inside_three_sigma(error_m, solution.covariance.position_ecef_m2, 1.0);
}

/// A carrier measurement the RINEX arc leaves out for want of a carrier
/// frequency reaches the carrier mode's report, as the arc builder reports it.
/// The rover file here states R10 on channel 7, outside the `-7..=6` FDMA
/// allocation, as real IGS headers state R28.
#[test]
fn carrier_mode_reports_the_measurements_its_arc_leaves_out_for_an_unresolved_carrier() {
    let sp3 = load_sp3();
    let (mut reference_obs, mut rover_obs) = load_wettzell_obs();
    reference_obs.epochs.truncate(24);
    rover_obs.epochs.truncate(24);
    assert_eq!(rover_obs.header.glonass_slots.insert(10, 7), Some(-7));
    let reference_arp_m = arp_position(WTZR_MARKER_M, &reference_obs);
    let mut carrier = carrier_options(reference_arp_m, 24);
    carrier.arc_options.signal_pairs.push(RtkRinexSignalPair {
        system: GnssSystem::Glonass,
        code_observable: "C1C".to_string(),
        phase_observable: "L1C".to_string(),
    });
    let options = StaticReferenceStationRinexOptions::carrier_only(carrier, false);

    // Every rover epoch holding both R10 L1 values reports R10's L1C once.
    let filter = ObservationFilter::from_entries([(
        GnssSystem::Glonass,
        vec!["C1C".to_string(), "L1C".to_string()],
    )]);
    let expected: Vec<RtkRinexUnresolvedCarrier> = rover_obs
        .epochs()
        .iter()
        .enumerate()
        .filter(|(_, epoch)| {
            observation_values(&rover_obs, epoch, &filter)
                .expect("observation values")
                .into_iter()
                .any(|(sat, rows)| {
                    sat.to_string() == "R10"
                        && ["C1C", "L1C"].iter().all(|code| {
                            rows.iter()
                                .any(|row| row.code == *code && row.value.is_some())
                        })
                })
        })
        .map(|(epoch_index, _)| RtkRinexUnresolvedCarrier {
            receiver: RtkRinexReceiver::Rover,
            epoch_index,
            satellite_id: "R10".to_string(),
            observable_code: "L1C".to_string(),
        })
        .collect();
    assert!(!expected.is_empty(), "R10 is observed in the fixture");

    // The report carries them whether the carrier solve then succeeds or fails.
    let mode_reports = match solve_static_reference_station_rinex(
        &sp3,
        &reference_obs,
        &rover_obs,
        reference_arp_m,
        &options,
    ) {
        Ok(solution) => solution.mode_reports,
        Err(StaticReferenceStationError::AllModesFailed { mode_reports }) => mode_reports,
        Err(error) => panic!("unexpected station error {error}"),
    };
    assert_eq!(mode_reports.len(), 1);
    assert_eq!(mode_reports[0].unresolved_carriers, expected);
}

#[test]
fn all_modes_failed_display_lists_mode_errors_without_debug_dump() {
    let error = StaticReferenceStationError::AllModesFailed {
        mode_reports: vec![
            StaticReferenceModeReport {
                mode: StaticReferenceStationMode::CodeDgnss,
                status: StaticReferenceModeStatus::Failed,
                used_epochs: 0,
                skipped_epochs: 0,
                used_measurements: 0,
                error: Some(StaticReferenceModeError::NoMatchedCodeEpochs),
                unresolved_carriers: Vec::new(),
            },
            StaticReferenceModeReport {
                mode: StaticReferenceStationMode::CarrierFixed,
                status: StaticReferenceModeStatus::Failed,
                used_epochs: 0,
                skipped_epochs: 0,
                used_measurements: 0,
                error: Some(StaticReferenceModeError::CarrierSolve {
                    reason: "singular geometry".to_string(),
                }),
                unresolved_carriers: Vec::new(),
            },
        ],
    };
    let display = error.to_string();
    assert!(display.contains("code-DGNSS: no matched epochs"));
    assert!(display.contains("carrier-fixed: carrier RTK solve failed: singular geometry"));
    assert!(!display.contains("StaticReferenceModeReport"));
}

#[test]
fn static_reference_fix_status_converts_to_loose_gnss_fix_status() {
    assert_eq!(
        GnssFixStatus::from(StaticReferenceFixStatus::CodeDgnss),
        GnssFixStatus::Single
    );
    assert_eq!(
        GnssFixStatus::from(StaticReferenceFixStatus::CarrierFloat),
        GnssFixStatus::Float
    );
    assert_eq!(
        GnssFixStatus::from(StaticReferenceFixStatus::CarrierFixed),
        GnssFixStatus::Fixed
    );
}

#[test]
fn static_code_diagnostics_match_numpy_at_raw_rover_placements() {
    let sp3 = load_sp3();
    let (mut reference_obs, mut rover_obs) = load_wettzell_obs();
    reference_obs.epochs.truncate(4);
    rover_obs.epochs.truncate(4);
    let reference_arp_m = arp_position(WTZR_MARKER_M, &reference_obs);
    let code_options = RinexSppOptions::default_for(&rover_obs).expect("default signal policy");
    let options = StaticReferenceStationRinexOptions::code_only(code_options, true);
    let solution = solve_static_reference_station_rinex(
        &sp3,
        &reference_obs,
        &rover_obs,
        reference_arp_m,
        &options,
    )
    .expect("multi-epoch code-DGNSS solution");

    // NumPy 2.5.5 `sqrt(mean(square(r)))` over each epoch's 27 post-fit residuals
    // from the stacked solve with satellites placed from the raw rover codes.
    let expected = [
        0x3fe1_e396_d96f_53b2,
        0x3fe4_eeb6_e18f_ed2c,
        0x3fe4_f196_754e_1da8,
        0x3fe0_8ca1_7a19_faae,
    ];
    assert_eq!(solution.mode, StaticReferenceStationMode::CodeDgnss);
    assert_eq!(solution.diagnostics.len(), expected.len());
    for (epoch_index, rms_bits) in expected.into_iter().enumerate() {
        let diagnostic = &solution.diagnostics[epoch_index];
        assert_eq!(diagnostic.epoch_index, epoch_index);
        assert_eq!(diagnostic.used_satellites.len(), 27);
        assert_eq!(
            (
                diagnostic.code_residual_rms_m.map(f64::to_bits),
                diagnostic.phase_residual_rms_m,
                diagnostic.residual_rms_m.map(f64::to_bits),
            ),
            (Some(rms_bits), None, Some(rms_bits)),
            "epoch {epoch_index}"
        );
    }
}

#[test]
fn single_epoch_code_dgnss_matches_per_epoch_solver_bits() {
    let sp3 = load_sp3();
    let (mut reference_obs, mut rover_obs) = load_wettzell_obs();
    reference_obs.epochs.truncate(1);
    rover_obs.epochs.truncate(1);
    let reference_arp_m = arp_position(WTZR_MARKER_M, &reference_obs);
    let code_options = RinexSppOptions::default_for(&rover_obs).expect("default signal policy");

    let options = StaticReferenceStationRinexOptions::code_only(code_options.clone(), true);
    let wrapped = solve_static_reference_station_rinex(
        &sp3,
        &reference_obs,
        &rover_obs,
        reference_arp_m,
        &options,
    )
    .expect("single-epoch code wrapper");

    let reference_epoch = &spp_inputs_from_rinex_obs(&reference_obs, &sp3, &code_options)
        .expect("reference SPP inputs")[0];
    let rover_epoch =
        &spp_inputs_from_rinex_obs(&rover_obs, &sp3, &code_options).expect("rover SPP inputs")[0];
    let base_observations = reference_epoch
        .inputs
        .observations
        .iter()
        .map(|obs| CodeObservation::new(obs.satellite_id.to_string(), obs.pseudorange_m))
        .collect::<Vec<_>>();
    let rover_observations = rover_epoch
        .inputs
        .observations
        .iter()
        .map(|obs| CodeObservation::new(obs.satellite_id.to_string(), obs.pseudorange_m))
        .collect::<Vec<_>>();
    let direct = solve_position(
        &sp3,
        reference_arp_m,
        &base_observations,
        &rover_observations,
        rover_epoch.inputs.clone(),
        true,
    )
    .expect("direct DGNSS");

    assert_eq!(
        wrapped.position.as_array().map(f64::to_bits),
        direct.solution.position.as_array().map(f64::to_bits)
    );
    assert_eq!(
        wrapped
            .covariance
            .position_ecef_m2
            .map(|row| row.map(f64::to_bits)),
        direct
            .solution
            .position_covariance
            .ecef_m2
            .map(|row| row.map(f64::to_bits))
    );
    assert_eq!(wrapped.mode, StaticReferenceStationMode::CodeDgnss);
    assert!(wrapped
        .code_solution
        .as_ref()
        .expect("code detail")
        .static_solution
        .is_none());
}

fn three_sigma_along(error_m: [f64; 3], covariance_m2: [[f64; 3]; 3]) -> f64 {
    let error_norm_m = norm3(error_m);
    let matrix = Matrix3::from_row_slice(&[
        covariance_m2[0][0],
        covariance_m2[0][1],
        covariance_m2[0][2],
        covariance_m2[1][0],
        covariance_m2[1][1],
        covariance_m2[1][2],
        covariance_m2[2][0],
        covariance_m2[2][1],
        covariance_m2[2][2],
    ]);
    let unit = Vector3::new(error_m[0], error_m[1], error_m[2]) / error_norm_m;
    3.0 * unit.dot(&(matrix * unit)).sqrt()
}

/// Like an SSR source outside the UT1 table: every GPS state is refused under
/// `Strict` and accepted with a reported departure under `Permissive`.
struct Ut1PolicySource<'a> {
    inner: &'a Sp3,
    mode: sidereon_core::astro::time::ValidityMode,
}

impl Ut1PolicySource<'_> {
    fn gate<T>(
        &self,
        sat: sidereon_core::GnssSatelliteId,
        value: T,
    ) -> Result<sidereon_core::astro::time::Validated<T>, sidereon_core::Error> {
        use sidereon_core::astro::time::{DegradeReason, Validated, ValidityMode};
        if sat.system != sidereon_core::GnssSystem::Gps {
            return Ok(Validated::ok(value));
        }
        match self.mode {
            ValidityMode::Strict => Err(sidereon_core::Error::Ut1OutsideCoverage(
                DegradeReason::AfterCoverage,
            )),
            ValidityMode::Permissive => {
                Ok(Validated::degraded(value, DegradeReason::AfterCoverage))
            }
        }
    }
}

impl EphemerisSource for Ut1PolicySource<'_> {
    fn position_clock_at_j2000_s(
        &self,
        sat: sidereon_core::GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        self.try_position_clock_at_j2000_s(sat, t_j2000_s)
            .ok()
            .flatten()
            .map(|state| state.value)
    }

    fn try_position_clock_at_j2000_s(
        &self,
        sat: sidereon_core::GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<
        Option<sidereon_core::astro::time::Validated<sidereon_core::ephemeris::PositionClock>>,
        sidereon_core::Error,
    > {
        match self.inner.position_clock_at_j2000_s(sat, t_j2000_s) {
            Some(state) => self.gate(sat, state).map(Some),
            None => Ok(None),
        }
    }
}

impl ObservableEphemerisSource for Ut1PolicySource<'_> {
    fn observable_state_at_j2000_s(
        &self,
        sat: sidereon_core::GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<
        sidereon_core::observables::ObservableState,
        sidereon_core::observables::ObservablesError,
    > {
        self.try_observable_state_at_j2000_s(sat, t_j2000_s)
            .map(|state| state.value)
    }

    fn try_observable_state_at_j2000_s(
        &self,
        sat: sidereon_core::GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<
        sidereon_core::astro::time::Validated<sidereon_core::observables::ObservableState>,
        sidereon_core::observables::ObservablesError,
    > {
        let state = self.inner.observable_state_at_j2000_s(sat, t_j2000_s)?;
        self.gate(sat, state)
            .map_err(sidereon_core::observables::ObservablesError::Ephemeris)
    }
}

impl RinexSppAssemblySource for Ut1PolicySource<'_> {
    fn rinex_spp_broadcast_corrections(
        &self,
    ) -> sidereon_core::positioning::RinexSppBroadcastCorrections {
        self.inner.rinex_spp_broadcast_corrections()
    }
}

#[test]
fn reference_station_modes_keep_a_ut1_refusal_typed_and_report_a_departure() {
    use sidereon_core::astro::time::{DegradeReason, ValidityMode};

    let sp3 = load_sp3();
    let (mut reference_obs, mut rover_obs) = load_wettzell_obs();
    reference_obs.epochs.truncate(24);
    rover_obs.epochs.truncate(24);
    let reference_arp_m = arp_position(WTZR_MARKER_M, &reference_obs);
    let code_options = RinexSppOptions::default_for(&rover_obs).expect("default signal policy");
    let options = StaticReferenceStationRinexOptions::code_and_carrier(
        code_options,
        carrier_options(reference_arp_m, 24),
        true,
    );
    let solve = |mode| {
        solve_static_reference_station_rinex(
            &Ut1PolicySource { inner: &sp3, mode },
            &reference_obs,
            &rover_obs,
            reference_arp_m,
            &options,
        )
    };

    // Strict: every mode fails with the typed refusal, not a string reason
    // and not a solution without the refused satellites.
    match solve(ValidityMode::Strict) {
        Err(StaticReferenceStationError::AllModesFailed { mode_reports }) => {
            assert_eq!(mode_reports.len(), 2);
            for report in mode_reports {
                assert_eq!(
                    report.error,
                    Some(StaticReferenceModeError::Ut1OutsideCoverage(
                        DegradeReason::AfterCoverage
                    ))
                );
            }
        }
        other => panic!("expected every mode to be refused, got {other:?}"),
    }

    // In coverage: no departure.
    let plain = solve_static_reference_station_rinex(
        &sp3,
        &reference_obs,
        &rover_obs,
        reference_arp_m,
        &options,
    )
    .expect("in-table station solve");
    assert_eq!(plain.ut1_degraded, None);

    // Permissive: the same coordinate, with the departure on the result and
    // on each solved mode.
    let permissive = solve(ValidityMode::Permissive).expect("permissive station solve");
    assert_eq!(permissive.ut1_degraded, Some(DegradeReason::AfterCoverage));
    assert_eq!(permissive.mode, plain.mode);
    assert_eq!(
        permissive.position.as_array().map(f64::to_bits),
        plain.position.as_array().map(f64::to_bits)
    );
    if let Some(code) = &permissive.code_solution {
        assert_eq!(code.ut1_degraded, Some(DegradeReason::AfterCoverage));
    }
    if let Some(carrier) = &permissive.carrier_solution {
        assert_eq!(carrier.ut1_degraded, Some(DegradeReason::AfterCoverage));
    }
}

/// Code-only reference-station solves of a designed two-epoch GPS arc. Each base and
/// rover code is placed by RTKLIB demo5 `satposs` from the code itself, each base
/// correction is RTKLIB `rescode`'s residual at the surveyed base, and the stacked rover
/// fit is SciPy `least_squares` over the corrected codes at their raw-code placements
/// (`fixtures-generators/generate_reference_station_placement.sh`). The base codes carry
/// a common 1 µs receiver clock, so every correction is about +299.792458 m and a rover
/// satellite placed from its corrected code would be queried about 1 µs late.
#[cfg(sidereon_repo_tests)]
mod raw_code_placement {
    use std::cell::RefCell;
    use std::collections::{BTreeMap, BTreeSet};

    use serde_json::Value;
    use sidereon_core::astro::time::{
        DegradeReason, ExactEpoch, ExactEpochQuery, Validated, ValidityMode,
    };
    use sidereon_core::dgnss::{solve_position, CodeObservation};
    use sidereon_core::ephemeris::{EphemerisSource, PositionClockGroupDelay};
    use sidereon_core::observables::{
        ObservableEphemerisSource, ObservableState, ObservablesError,
    };
    use sidereon_core::positioning::{
        solve_static_reference_station_rinex, spp_inputs_from_rinex_obs, RinexSppAssemblySource,
        RinexSppBroadcastCorrections, RinexSppOptions, RobustConfig, StaticReferenceModeError,
        StaticReferenceModeStatus, StaticReferenceStationError, StaticReferenceStationMode,
        StaticReferenceStationRinexOptions, StaticReferenceStationSolution,
    };
    use sidereon_core::rinex::observations::RinexObs;
    use sidereon_core::{GnssSatelliteId, GnssSystem};

    use super::load_text;

    /// Whole J2000 seconds and the bits of the binary64 fraction, as RTKLIB holds an
    /// epoch in `gtime_t`.
    type Split = (i64, u64);

    fn fixture() -> Value {
        serde_json::from_str(&load_text(&[
            "rtk",
            "rtklib_reference_station_placement.json",
        ]))
        .expect("parse the reference-station placement fixture")
    }

    fn bits(value: &Value) -> u64 {
        let text = value.as_str().expect("hex bits");
        u64::from_str_radix(text.trim_start_matches("0x"), 16).expect("hex bits")
    }

    fn number(value: &Value) -> f64 {
        f64::from_bits(bits(value))
    }

    fn numbers<const N: usize>(value: &Value) -> [f64; N] {
        let values = value.as_array().expect("array");
        assert_eq!(values.len(), N);
        std::array::from_fn(|i| number(&values[i]))
    }

    fn split(value: &Value) -> Split {
        (value[0].as_i64().expect("whole seconds"), bits(&value[1]))
    }

    /// The whole second at or before `query` and the binary64 nearest the rest.
    fn split_query(query: &ExactEpochQuery) -> Split {
        let at = |whole: i64| query.seconds_since(ExactEpoch::new(whole, 0).expect("whole second"));
        let mut whole = query.j2000_seconds().floor() as i64;
        let mut fraction = at(whole);
        if fraction < 0.0 {
            whole -= 1;
            fraction = at(whole);
        } else if fraction >= 1.0 {
            whole += 1;
            fraction = at(whole);
        }
        (whole, fraction.to_bits())
    }

    /// The instant `whole + fraction`, exactly.
    fn split_epoch((whole, fraction): Split) -> ExactEpochQuery {
        ExactEpoch::new(whole, 0)
            .expect("whole second")
            .query()
            .checked_add_binary_seconds(f64::from_bits(fraction))
            .expect("finite fraction")
    }

    fn seconds_between(later: Split, earlier: Split) -> f64 {
        (later.0 - earlier.0) as f64 + (f64::from_bits(later.1) - f64::from_bits(earlier.1))
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    enum Side {
        Base,
        Rover,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    enum Query {
        PlacementClock,
        SelectedState,
    }

    /// RTKLIB's placement of one base or rover code: the clock and transmission epochs
    /// the solve must query, and the `ephclk` clock and `satposs` state there.
    ///
    /// Both receivers' epochs are RTKLIB's own, as its two `timeadd` steps form them:
    /// the base corrections and the rover rows place each code as `satposs` does.
    #[derive(Debug, Clone)]
    struct Placement {
        side: Side,
        epoch: usize,
        sat: GnssSatelliteId,
        receive: Split,
        clock_epoch: Split,
        transmit_epoch: Split,
        placement_clock_s: f64,
        state: [f64; 6],
        clock_s: [f64; 2],
        variance_m2: f64,
    }

    impl Placement {
        fn expected(&self, query: Query) -> Split {
            match query {
                Query::PlacementClock => self.clock_epoch,
                Query::SelectedState => self.transmit_epoch,
            }
        }
    }

    fn placements(fixture: &Value) -> Vec<Placement> {
        let mut out = Vec::new();
        for (epoch, row) in fixture["epochs"].as_array().unwrap().iter().enumerate() {
            let receive = split(&row["receive"]);
            for (side, key) in [(Side::Base, "base"), (Side::Rover, "rover")] {
                for obs in row[key].as_array().unwrap() {
                    // The code a RINEX reader takes from the written text.
                    let text = obs["code"].as_str().unwrap();
                    assert_eq!(
                        text.parse::<f64>().unwrap().to_bits(),
                        bits(&obs["code_bits"])
                    );
                    let satposs = &obs["satposs"];
                    out.push(Placement {
                        side,
                        epoch,
                        sat: obs["sat"].as_str().unwrap().parse().unwrap(),
                        receive,
                        clock_epoch: split(&satposs["clock_epoch"]),
                        transmit_epoch: split(&satposs["transmit_epoch"]),
                        placement_clock_s: number(&satposs["placement_clock_s"]),
                        state: numbers(&satposs["state"]),
                        clock_s: numbers(&satposs["clock_s"]),
                        variance_m2: number(&satposs["variance_m2"]),
                    });
                }
            }
        }
        out
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct Recorded {
        side: Side,
        epoch: usize,
        sat: GnssSatelliteId,
        query: Query,
        at: Split,
        /// Whether the queried instant is `at` exactly, not only nearest it.
        exact: bool,
    }

    /// A moving satellite source keyed to RTKLIB's placements. At an epoch a placement
    /// names it returns RTKLIB's clock or state there bit for bit; elsewhere it moves
    /// the nearest placement's state along its velocity and clock drift. Each placement
    /// clock and selected-state query is attributed to the base or rover code whose
    /// placement is nearest it and recorded at its exact epoch. A UT1 policy refuses or
    /// degrades one side's states.
    struct MovingSource {
        placements: Vec<Placement>,
        ut1: Option<(Side, ValidityMode)>,
        recorded: RefCell<Vec<Recorded>>,
        scalar_queries: RefCell<Vec<(GnssSatelliteId, f64)>>,
    }

    impl MovingSource {
        fn new(fixture: &Value) -> Self {
            Self {
                placements: placements(fixture),
                ut1: None,
                recorded: RefCell::new(Vec::new()),
                scalar_queries: RefCell::new(Vec::new()),
            }
        }

        fn with_ut1(fixture: &Value, side: Side, mode: ValidityMode) -> Self {
            Self {
                ut1: Some((side, mode)),
                ..Self::new(fixture)
            }
        }

        fn nearest(
            &self,
            sat: GnssSatelliteId,
            selection: &ExactEpochQuery,
            query: Query,
            at: Split,
        ) -> Option<&Placement> {
            let selection = split_query(selection);
            self.placements
                .iter()
                .filter(|p| p.sat == sat && p.receive == selection)
                .min_by(|a, b| {
                    seconds_between(at, a.expected(query))
                        .abs()
                        .total_cmp(&seconds_between(at, b.expected(query)).abs())
                })
        }

        fn record(&self, placement: &Placement, query: Query, epoch: &ExactEpochQuery, at: Split) {
            self.recorded.borrow_mut().push(Recorded {
                side: placement.side,
                epoch: placement.epoch,
                sat: placement.sat,
                query,
                at,
                exact: split_epoch(at) == *epoch,
            });
        }

        fn policy<T>(
            &self,
            side: Side,
            value: T,
        ) -> Result<Option<Validated<T>>, sidereon_core::Error> {
            match self.ut1 {
                Some((refused, ValidityMode::Strict)) if refused == side => Err(
                    sidereon_core::Error::Ut1OutsideCoverage(DegradeReason::AfterCoverage),
                ),
                Some((degraded, ValidityMode::Permissive)) if degraded == side => Ok(Some(
                    Validated::degraded(value, DegradeReason::AfterCoverage),
                )),
                _ => Ok(Some(Validated::ok(value))),
            }
        }

        /// The state of the placement nearest `t_j2000_s`, moved there.
        fn moved_scalar(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> Option<([f64; 3], f64)> {
            self.scalar_queries.borrow_mut().push((sat, t_j2000_s));
            let offset = |p: &Placement| {
                t_j2000_s - (p.transmit_epoch.0 as f64 + f64::from_bits(p.transmit_epoch.1))
            };
            let placement = self
                .placements
                .iter()
                .filter(|p| p.sat == sat)
                .min_by(|a, b| offset(a).abs().total_cmp(&offset(b).abs()))?;
            Some(moved(placement, offset(placement)))
        }

        /// Each side's recorded queries by epoch, satellite and kind, in order.
        fn queries(&self, side: Side) -> BTreeMap<(usize, GnssSatelliteId, Query), Vec<Split>> {
            let mut out = BTreeMap::<_, Vec<Split>>::new();
            for r in self.recorded.borrow().iter().filter(|r| r.side == side) {
                let seen = out.entry((r.epoch, r.sat, r.query)).or_default();
                if !seen.contains(&r.at) {
                    seen.push(r.at);
                }
            }
            out
        }
    }

    fn moved(placement: &Placement, dt_s: f64) -> ([f64; 3], f64) {
        let s = placement.state;
        let c = placement.clock_s;
        if dt_s == 0.0 {
            return ([s[0], s[1], s[2]], c[0]);
        }
        (
            [s[0] + s[3] * dt_s, s[1] + s[4] * dt_s, s[2] + s[5] * dt_s],
            c[0] + c[1] * dt_s,
        )
    }

    impl EphemerisSource for MovingSource {
        fn position_clock_at_j2000_s(
            &self,
            sat: GnssSatelliteId,
            t_j2000_s: f64,
        ) -> Option<([f64; 3], f64)> {
            self.moved_scalar(sat, t_j2000_s)
        }

        fn try_transmit_epoch_clock_at_epoch_query(
            &self,
            sat: GnssSatelliteId,
            epoch: &ExactEpochQuery,
            selection_epoch: &ExactEpochQuery,
        ) -> Result<Option<Validated<f64>>, sidereon_core::Error> {
            let at = split_query(epoch);
            let Some(p) = self.nearest(sat, selection_epoch, Query::PlacementClock, at) else {
                return Ok(None);
            };
            self.record(p, Query::PlacementClock, epoch, at);
            let clock = if at == p.clock_epoch {
                p.placement_clock_s
            } else {
                p.placement_clock_s + p.clock_s[1] * seconds_between(at, p.clock_epoch)
            };
            self.policy(p.side, clock)
        }

        fn try_position_clock_group_delay_selected_at_epoch_query(
            &self,
            sat: GnssSatelliteId,
            epoch: &ExactEpochQuery,
            selection_epoch: &ExactEpochQuery,
        ) -> Result<Option<Validated<PositionClockGroupDelay>>, sidereon_core::Error> {
            let at = split_query(epoch);
            let Some(p) = self.nearest(sat, selection_epoch, Query::SelectedState, at) else {
                return Ok(None);
            };
            self.record(p, Query::SelectedState, epoch, at);
            let dt_s = if at == p.transmit_epoch {
                0.0
            } else {
                seconds_between(at, p.transmit_epoch)
            };
            let (position, clock) = moved(p, dt_s);
            self.policy(p.side, (position, clock, None))
        }

        fn ephemeris_variance_at_epoch_query(
            &self,
            sat: GnssSatelliteId,
            state_epoch: &ExactEpochQuery,
            selection_epoch: &ExactEpochQuery,
        ) -> f64 {
            let at = split_query(state_epoch);
            self.nearest(sat, selection_epoch, Query::SelectedState, at)
                .map_or(0.0, |p| p.variance_m2)
        }
    }

    impl ObservableEphemerisSource for MovingSource {
        fn observable_state_at_j2000_s(
            &self,
            sat: GnssSatelliteId,
            t_j2000_s: f64,
        ) -> Result<ObservableState, ObservablesError> {
            let (position, clock) = self
                .moved_scalar(sat, t_j2000_s)
                .ok_or(ObservablesError::NoEphemeris)?;
            Ok(ObservableState {
                position_ecef_m: position,
                clock_s: Some(clock),
            })
        }
    }

    impl RinexSppAssemblySource for MovingSource {
        fn rinex_spp_broadcast_corrections(&self) -> RinexSppBroadcastCorrections {
            RinexSppBroadcastCorrections::default()
        }
    }

    /// Each satellite's token and code text, as one epoch of a RINEX file lists them.
    type SatelliteCodes = [(String, String)];

    /// One epoch of the designed arc: its civil GPS time and each receiver's codes as
    /// the generator wrote them.
    #[derive(Debug, Clone)]
    struct ArcEpoch {
        civil: [i64; 6],
        base: Vec<(String, String)>,
        rover: Vec<(String, String)>,
    }

    fn arc(fixture: &Value) -> Vec<ArcEpoch> {
        let codes = |rows: &Value| {
            rows.as_array()
                .unwrap()
                .iter()
                .map(|row| {
                    (
                        row["sat"].as_str().unwrap().to_string(),
                        row["code"].as_str().unwrap().to_string(),
                    )
                })
                .collect::<Vec<_>>()
        };
        fixture["epochs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|epoch| ArcEpoch {
                civil: std::array::from_fn(|i| epoch["civil"][i].as_i64().unwrap()),
                base: codes(&epoch["base"]),
                rover: codes(&epoch["rover"]),
            })
            .collect()
    }

    fn header_line(body: &str, label: &str) -> String {
        format!("{body:<60}{label}")
    }

    /// A GPS C1C RINEX 3.04 observation file of `epochs`.
    fn rinex(approx_m: [f64; 3], epochs: &[([i64; 6], &SatelliteCodes)]) -> RinexObs {
        let mut lines = vec![
            header_line(
                "     3.04           OBSERVATION DATA    G",
                "RINEX VERSION / TYPE",
            ),
            header_line(
                &format!(
                    "{:14.4}{:14.4}{:14.4}",
                    approx_m[0], approx_m[1], approx_m[2]
                ),
                "APPROX POSITION XYZ",
            ),
            header_line("G    1 C1C", "SYS / # / OBS TYPES"),
            header_line("", "END OF HEADER"),
        ];
        for (civil, rows) in epochs {
            lines.push(format!(
                "> {:04} {:02} {:02} {:02} {:02}{:11.7}  0{:3}",
                civil[0],
                civil[1],
                civil[2],
                civil[3],
                civil[4],
                civil[5] as f64,
                rows.len()
            ));
            lines.extend(rows.iter().map(|(sat, code)| format!("{sat}{code:>14}")));
        }
        RinexObs::parse(&(lines.join("\n") + "\n")).expect("parse the designed RINEX")
    }

    fn base_position(fixture: &Value) -> [f64; 3] {
        numbers(&fixture["base_position_m"])
    }

    /// The base and rover RINEX files of `epochs`; an epoch with no codes for a receiver
    /// is left out of its file.
    fn files(fixture: &Value, epochs: &[ArcEpoch]) -> (RinexObs, RinexObs) {
        let side = |pick: fn(&ArcEpoch) -> &SatelliteCodes| {
            epochs
                .iter()
                .filter(|epoch| !pick(epoch).is_empty())
                .map(|epoch| (epoch.civil, pick(epoch)))
                .collect::<Vec<_>>()
        };
        (
            rinex(base_position(fixture), &side(|epoch| &epoch.base)),
            rinex(
                numbers(&fixture["rover_approx_position_m"]),
                &side(|epoch| &epoch.rover),
            ),
        )
    }

    fn solve(
        source: &MovingSource,
        fixture: &Value,
        epochs: &[ArcEpoch],
    ) -> Result<StaticReferenceStationSolution, StaticReferenceStationError> {
        solve_with(source, fixture, epochs, None)
    }

    fn solve_with(
        source: &MovingSource,
        fixture: &Value,
        epochs: &[ArcEpoch],
        robust: Option<RobustConfig>,
    ) -> Result<StaticReferenceStationSolution, StaticReferenceStationError> {
        let (base, rover) = files(fixture, epochs);
        let options = StaticReferenceStationRinexOptions::code_only(
            RinexSppOptions::default_for(&rover)
                .expect("default signal policy")
                .with_robust(robust),
            false,
        );
        solve_static_reference_station_rinex(
            source,
            &base,
            &rover,
            base_position(fixture),
            &options,
        )
    }

    /// Every query `source` attributes to `side` is at RTKLIB's placement of that
    /// receiver's own code for its epoch and satellite, and each of `expected`, and only
    /// those, is queried for both its clock and its state.
    fn assert_placed_from_own_codes(
        source: &MovingSource,
        side: Side,
        expected: &[(usize, GnssSatelliteId)],
    ) {
        let placements: BTreeMap<_, _> = source
            .placements
            .iter()
            .filter(|p| p.side == side)
            .map(|p| ((p.epoch, p.sat), p))
            .collect();
        for r in source.recorded.borrow().iter().filter(|r| r.side == side) {
            let placement = placements[&(r.epoch, r.sat)];
            let want = placement.expected(r.query);
            assert!(
                r.at == want && r.exact,
                "{side:?} {} epoch {} {:?} query at ({}, {:#018x}, exactly: {}) is {:e} s after \
                 RTKLIB's placement of its own code at ({}, {:#018x})",
                r.sat,
                r.epoch,
                r.query,
                r.at.0,
                r.at.1,
                r.exact,
                seconds_between(r.at, want),
                want.0,
                want.1
            );
        }
        let queried: BTreeSet<(usize, GnssSatelliteId)> = source
            .queries(side)
            .keys()
            .map(|&(epoch, sat, _)| (epoch, sat))
            .collect();
        let expected_set: BTreeSet<(usize, GnssSatelliteId)> = expected.iter().copied().collect();
        assert_eq!(queried, expected_set, "{side:?} satellites placed");
        for &(epoch, sat) in expected {
            for query in [Query::PlacementClock, Query::SelectedState] {
                assert_eq!(
                    source.queries(side).get(&(epoch, sat, query)).map(Vec::len),
                    Some(1),
                    "{side:?} {sat} epoch {epoch} {query:?}"
                );
            }
        }
    }

    fn all_rows(fixture: &Value) -> Vec<(usize, GnssSatelliteId)> {
        arc(fixture)
            .iter()
            .enumerate()
            .flat_map(|(epoch, rows)| {
                rows.rover
                    .iter()
                    .map(move |(sat, _)| (epoch, sat.parse().unwrap()))
            })
            .collect()
    }

    fn to_bits3(values: [f64; 3]) -> [u64; 3] {
        values.map(f64::to_bits)
    }

    fn to_bits33(values: [[f64; 3]; 3]) -> [[u64; 3]; 3] {
        values.map(to_bits3)
    }

    /// The station solution is the SciPy fit `fit` of the corrected rover codes over
    /// `rows`, in solve order: the coordinate, each epoch's clock, the residuals and
    /// weights, the full covariance with its ECEF and ENU position blocks, and the
    /// baseline from the base.
    fn assert_matches_fit(
        solution: &StaticReferenceStationSolution,
        fit: &Value,
        rows: &[(usize, GnssSatelliteId)],
    ) {
        assert_eq!(solution.mode, StaticReferenceStationMode::CodeDgnss);
        let code = solution.code_solution.as_ref().expect("code solution");
        let stacked = code.static_solution.as_ref().expect("stacked code solve");
        let position = to_bits3(numbers(&fit["position_m"]));
        assert_eq!(to_bits3(solution.position.as_array()), position, "position");
        assert_eq!(
            to_bits3(code.position.as_array()),
            position,
            "code position"
        );

        let clocks: Vec<u64> = fit["clock_s"]
            .as_array()
            .unwrap()
            .iter()
            .map(bits)
            .collect();
        assert_eq!(
            stacked
                .per_epoch_clock
                .iter()
                .map(|clock| (clock.epoch_index, clock.system, clock.clock_s.to_bits()))
                .collect::<Vec<_>>(),
            clocks
                .iter()
                .enumerate()
                .map(|(epoch, &clock)| (epoch, GnssSystem::Gps, clock))
                .collect::<Vec<_>>(),
            "per-epoch clocks"
        );

        let residuals: Vec<u64> = fit["residual_m"]
            .as_array()
            .unwrap()
            .iter()
            .map(bits)
            .collect();
        let weights: Vec<u64> = fit["weights"]
            .as_array()
            .unwrap()
            .iter()
            .map(bits)
            .collect();
        assert_eq!(
            stacked
                .residuals_m
                .iter()
                .map(|r| (
                    r.epoch_index,
                    r.satellite_id,
                    r.residual_m.to_bits(),
                    r.base_weight.to_bits(),
                    r.effective_weight.to_bits()
                ))
                .collect::<Vec<_>>(),
            rows.iter()
                .zip(residuals.iter().zip(&weights))
                .map(|(&(epoch, sat), (&residual, &weight))| (epoch, sat, residual, weight, weight))
                .collect::<Vec<_>>(),
            "residuals and weights"
        );

        let state: Vec<Vec<u64>> = fit["state_m2"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row.as_array().unwrap().iter().map(bits).collect())
            .collect();
        assert_eq!(
            stacked
                .covariance
                .state_m2
                .iter()
                .map(|row| row.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
                .collect::<Vec<_>>(),
            state,
            "state covariance"
        );
        let ecef: [[u64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| state[i][j]));
        let enu: [[u64; 3]; 3] =
            std::array::from_fn(|i| std::array::from_fn(|j| bits(&fit["position_enu_m2"][i][j])));
        for covariance in [&solution.covariance, &code.covariance] {
            assert_eq!(
                to_bits33(covariance.position_ecef_m2),
                ecef,
                "ECEF covariance"
            );
            assert_eq!(to_bits33(covariance.position_enu_m2), enu, "ENU covariance");
        }
        assert_eq!(to_bits33(stacked.covariance.position_ecef_m2), ecef);
        assert_eq!(to_bits33(stacked.covariance.position_enu_m2), enu);

        let baseline = to_bits3(numbers(&fit["baseline_vector_m"]));
        for (vector, length) in [
            (solution.baseline_vector_m, solution.baseline_m),
            (code.baseline_vector_m, code.baseline_m),
        ] {
            assert_eq!(to_bits3(vector), baseline, "baseline vector");
            assert_eq!(
                length.to_bits(),
                bits(&fit["baseline_m"]),
                "baseline length"
            );
        }

        let mut by_epoch = BTreeMap::<usize, Vec<String>>::new();
        for &(epoch, sat) in rows {
            by_epoch.entry(epoch).or_default().push(sat.to_string());
        }
        assert_eq!(
            code.diagnostics
                .iter()
                .map(|d| (
                    d.epoch_index,
                    d.used_satellites.clone(),
                    d.rejected_satellite_count
                ))
                .collect::<Vec<_>>(),
            by_epoch
                .into_iter()
                .map(|(epoch, sats)| (epoch, sats, 0))
                .collect::<Vec<_>>(),
            "diagnostics"
        );
    }

    #[test]
    fn two_epoch_code_solve_places_each_rover_satellite_from_its_raw_code() {
        let fixture = fixture();
        // The fixture's corrected codes would be placed about 1 µs after the raw codes.
        for epoch in fixture["epochs"].as_array().unwrap() {
            for rover in epoch["rover"].as_array().unwrap() {
                let late = seconds_between(
                    split(&rover["corrected_code_satposs"]["clock_epoch"]),
                    split(&rover["satposs"]["clock_epoch"]),
                );
                assert!((late - 1.0e-6).abs() < 2.0e-12, "{late:e} s");
            }
        }
        let source = MovingSource::new(&fixture);
        let solution = solve(&source, &fixture, &arc(&fixture)).expect("two-epoch code solve");

        let rows = all_rows(&fixture);
        assert_placed_from_own_codes(&source, Side::Rover, &rows);
        assert_placed_from_own_codes(&source, Side::Base, &rows);
        assert_eq!(
            source.scalar_queries.borrow().len(),
            0,
            "binary64 epoch queries"
        );
        // A satellite of both epochs is placed in each from that epoch's own code.
        let rover = source.queries(Side::Rover);
        for sat in rows.iter().filter(|row| row.0 == 0).map(|row| row.1) {
            assert_ne!(
                rover[&(0, sat, Query::PlacementClock)],
                rover[&(1, sat, Query::PlacementClock)]
            );
        }

        assert_matches_fit(&solution, &fixture["fits"]["stacked"], &rows);
        assert_eq!(solution.ut1_degraded, None);
    }

    /// One matched epoch is solved as the direct code-DGNSS solve of it, and each rover
    /// satellite is placed there as the two-epoch solve places it in that epoch. The
    /// second epoch moves the coordinate as additional data; the SciPy fits of the same
    /// two epochs placed from the raw and from the corrected codes differ by the
    /// placement alone, by under 2 mm.
    #[test]
    fn one_epoch_matches_direct_dgnss_and_shares_raw_placement_with_the_longer_solve() {
        let fixture = fixture();
        let epochs = arc(&fixture);
        let single_source = MovingSource::new(&fixture);
        let single = solve(&single_source, &fixture, &epochs[..1]).expect("one-epoch code solve");
        let code = single.code_solution.as_ref().expect("code solution");
        assert!(code.static_solution.is_none());

        let direct_source = MovingSource::new(&fixture);
        let (_, rover) = files(&fixture, &epochs[..1]);
        let options = RinexSppOptions::default_for(&rover).expect("default signal policy");
        let rover_inputs = spp_inputs_from_rinex_obs(&rover, &direct_source, &options)
            .expect("rover inputs")
            .remove(0)
            .inputs;
        let codes = |rows: &SatelliteCodes| {
            rows.iter()
                .map(|(sat, code)| CodeObservation::new(sat.clone(), code.parse::<f64>().unwrap()))
                .collect::<Vec<_>>()
        };
        let direct = solve_position(
            &direct_source,
            base_position(&fixture),
            &codes(&epochs[0].base),
            &codes(&epochs[0].rover),
            rover_inputs,
            false,
        )
        .expect("direct DGNSS");
        assert_eq!(
            to_bits3(single.position.as_array()),
            to_bits3(direct.solution.position.as_array())
        );
        assert_eq!(
            to_bits33(single.covariance.position_ecef_m2),
            to_bits33(direct.solution.position_covariance.ecef_m2)
        );
        assert_eq!(
            to_bits33(single.covariance.position_enu_m2),
            to_bits33(direct.solution.position_covariance.enu_m2)
        );
        assert_eq!(
            to_bits3(single.baseline_vector_m),
            to_bits3(direct.baseline_vector_m)
        );
        assert_eq!(single.baseline_m.to_bits(), direct.baseline_m.to_bits());
        assert_eq!(
            code.diagnostics[0].code_residual_rms_m.map(f64::to_bits),
            Some(direct.solution.residual_rms_m().to_bits())
        );
        for side in [Side::Base, Side::Rover] {
            assert_eq!(
                single_source.queries(side),
                direct_source.queries(side),
                "{side:?}"
            );
        }
        let first: Vec<_> = all_rows(&fixture)
            .into_iter()
            .filter(|row| row.0 == 0)
            .collect();
        assert_placed_from_own_codes(&single_source, Side::Rover, &first);
        assert_placed_from_own_codes(&single_source, Side::Base, &first);

        let longer_source = MovingSource::new(&fixture);
        let longer = solve(&longer_source, &fixture, &epochs).expect("two-epoch code solve");
        for side in [Side::Base, Side::Rover] {
            let shared: BTreeMap<_, _> = longer_source
                .queries(side)
                .into_iter()
                .filter(|((epoch, _, _), _)| *epoch == 0)
                .collect();
            assert_eq!(shared, single_source.queries(side), "{side:?}");
        }

        let fits = &fixture["fits"];
        let raw = numbers::<3>(&fits["stacked"]["position_m"]);
        let corrected = numbers::<3>(&fits["corrected_code_placement"]["position_m"]);
        assert_eq!(to_bits3(longer.position.as_array()), to_bits3(raw));
        let placement_shift_m = super::norm3(super::sub3(corrected, raw));
        let data_shift_m = super::norm3(super::sub3(single.position.as_array(), raw));
        assert!(
            placement_shift_m > 0.0 && placement_shift_m < 2.0e-3,
            "placement moves the coordinate {placement_shift_m} m"
        );
        assert!(
            data_shift_m > 100.0 * placement_shift_m,
            "the second epoch moves the coordinate {data_shift_m} m"
        );
    }

    /// The order of each epoch's observations in either file changes nothing.
    #[test]
    fn reordered_observations_solve_to_the_same_bits() {
        let fixture = fixture();
        let mut epochs = arc(&fixture);
        for epoch in &mut epochs {
            epoch.rover.reverse();
            epoch.base.rotate_left(3);
        }
        let source = MovingSource::new(&fixture);
        let solution = solve(&source, &fixture, &epochs).expect("reordered code solve");
        let rows = all_rows(&fixture);
        assert_placed_from_own_codes(&source, Side::Rover, &rows);
        assert_placed_from_own_codes(&source, Side::Base, &rows);
        assert_matches_fit(&solution, &fixture["fits"]["stacked"], &rows);
    }

    /// Huber reweighting selects, solves and evaluates the stacked rows again at each
    /// outer iteration, and keeps every rover satellite at its raw-code placement.
    #[test]
    fn robust_reweighting_keeps_the_raw_code_placement() {
        let fixture = fixture();
        let source = MovingSource::new(&fixture);
        let mut robust = RobustConfig::default();
        robust.huber_k = 0.5;
        robust.scale_floor_m = 0.01;
        let solution =
            solve_with(&source, &fixture, &arc(&fixture), Some(robust)).expect("robust code solve");
        let rows = all_rows(&fixture);
        assert_placed_from_own_codes(&source, Side::Rover, &rows);
        assert_placed_from_own_codes(&source, Side::Base, &rows);
        let stacked = solution
            .code_solution
            .as_ref()
            .and_then(|code| code.static_solution.as_ref())
            .expect("stacked code solve");
        assert!(stacked.metadata.outer_iterations > 0);
        assert!(stacked
            .residuals_m
            .iter()
            .any(|row| row.robust_weight_ratio < 1.0));
    }

    /// A rover satellite the base does not observe in one epoch has no correction there:
    /// it is left out of that epoch and never placed in it, and the other epoch keeps it.
    #[test]
    fn a_missing_correction_drops_the_rover_satellite_from_its_epoch_only() {
        let fixture = fixture();
        let fit = &fixture["fits"]["missing_correction"];
        let omitted_epoch = fit["base_omits"][0].as_u64().unwrap() as usize;
        let omitted: GnssSatelliteId = fit["base_omits"][1].as_str().unwrap().parse().unwrap();
        let mut epochs = arc(&fixture);
        epochs[omitted_epoch]
            .base
            .retain(|(sat, _)| sat.parse::<GnssSatelliteId>().unwrap() != omitted);
        let source = MovingSource::new(&fixture);
        let solution = solve(&source, &fixture, &epochs).expect("code solve");
        let rows: Vec<_> = all_rows(&fixture)
            .into_iter()
            .filter(|&row| row != (omitted_epoch, omitted))
            .collect();
        assert!(rows.contains(&(1 - omitted_epoch, omitted)));
        assert_placed_from_own_codes(&source, Side::Rover, &rows);
        assert_placed_from_own_codes(&source, Side::Base, &rows);
        assert_matches_fit(&solution, fit, &rows);
        let report = &solution.mode_reports[0];
        assert_eq!(
            (report.used_epochs, report.used_measurements),
            (2, rows.len())
        );
    }

    /// A UT1 refusal of either receiver's states fails the code mode with the typed
    /// refusal, over one epoch or two; a departure accepted under a permissive policy
    /// keeps every bit of the solution and is reported.
    #[test]
    fn ut1_refusal_and_departure_on_either_receiver() {
        let fixture = fixture();
        let epochs = arc(&fixture);
        for count in [1, 2] {
            let plain = solve(&MovingSource::new(&fixture), &fixture, &epochs[..count])
                .expect("in-coverage solve");
            let rows: Vec<_> = all_rows(&fixture)
                .into_iter()
                .filter(|row| row.0 < count)
                .collect();
            for side in [Side::Base, Side::Rover] {
                let strict = MovingSource::with_ut1(&fixture, side, ValidityMode::Strict);
                match solve(&strict, &fixture, &epochs[..count]) {
                    Err(StaticReferenceStationError::AllModesFailed { mode_reports }) => {
                        assert_eq!(mode_reports.len(), 1);
                        assert_eq!(mode_reports[0].status, StaticReferenceModeStatus::Failed);
                        assert_eq!(
                            mode_reports[0].error,
                            Some(StaticReferenceModeError::Ut1OutsideCoverage(
                                DegradeReason::AfterCoverage
                            ))
                        );
                    }
                    other => {
                        panic!("{count} epochs, {side:?}: expected the refusal, got {other:?}")
                    }
                }
                let permissive = MovingSource::with_ut1(&fixture, side, ValidityMode::Permissive);
                let solution =
                    solve(&permissive, &fixture, &epochs[..count]).expect("permissive solve");
                assert_placed_from_own_codes(&permissive, Side::Rover, &rows);
                assert_placed_from_own_codes(&permissive, Side::Base, &rows);
                assert_eq!(solution.ut1_degraded, Some(DegradeReason::AfterCoverage));
                let code = solution.code_solution.as_ref().expect("code solution");
                assert_eq!(code.ut1_degraded, Some(DegradeReason::AfterCoverage));
                assert_eq!(
                    to_bits3(solution.position.as_array()),
                    to_bits3(plain.position.as_array())
                );
                assert_eq!(
                    to_bits33(solution.covariance.position_ecef_m2),
                    to_bits33(plain.covariance.position_ecef_m2)
                );
                assert_eq!(
                    to_bits33(solution.covariance.position_enu_m2),
                    to_bits33(plain.covariance.position_enu_m2)
                );
                assert_eq!(solution.diagnostics, plain.diagnostics);
                if count == 2 {
                    assert_matches_fit(&solution, &fixture["fits"]["stacked"], &rows);
                }
            }
        }
    }

    /// An epoch only one receiver observes is matched with nothing, so the code solve is
    /// that of the matched epochs, and files with no epoch in common have no code solve.
    #[test]
    fn epochs_observed_by_one_receiver_are_left_out() {
        let fixture = fixture();
        let mut epochs = arc(&fixture);
        let mut base_only = epochs[0].clone();
        base_only.civil[5] = 15;
        base_only.rover.clear();
        let mut rover_only = epochs[1].clone();
        rover_only.civil[5] = 45;
        rover_only.base.clear();
        epochs.insert(1, base_only);
        epochs.push(rover_only);
        let source = MovingSource::new(&fixture);
        let solution = solve(&source, &fixture, &epochs).expect("code solve");
        let rows = all_rows(&fixture);
        assert_placed_from_own_codes(&source, Side::Rover, &rows);
        assert_placed_from_own_codes(&source, Side::Base, &rows);
        assert_matches_fit(&solution, &fixture["fits"]["stacked"], &rows);

        // Regression lock: the code mode counts only matched epochs, and an epoch
        // observed by one receiver is not counted as skipped.
        let report = &solution.mode_reports[0];
        assert_eq!(
            (
                report.used_epochs,
                report.skipped_epochs,
                report.used_measurements
            ),
            (2, 0, rows.len())
        );
        // Regression lock: each matched epoch's residual RMS, which no reference forms.
        assert_eq!(
            solution
                .diagnostics
                .iter()
                .map(|d| (
                    d.code_residual_rms_m.map(f64::to_bits),
                    d.residual_rms_m.map(f64::to_bits)
                ))
                .collect::<Vec<_>>(),
            [
                (Some(0x3fd1_c7b4_fa45_1a20), Some(0x3fd1_c7b4_fa45_1a20)),
                (Some(0x3fce_4cc1_b347_0a3f), Some(0x3fce_4cc1_b347_0a3f)),
            ]
        );

        // Regression lock: files with no epoch in common fail the code mode.
        let disjoint = [epochs[1].clone(), epochs[3].clone()];
        match solve(&MovingSource::new(&fixture), &fixture, &disjoint) {
            Err(StaticReferenceStationError::AllModesFailed { mode_reports }) => {
                assert_eq!(
                    mode_reports[0].error,
                    Some(StaticReferenceModeError::NoMatchedCodeEpochs)
                );
            }
            other => panic!("expected no matched epochs, got {other:?}"),
        }
    }
}
