#![cfg(sidereon_repo_tests)]

#[path = "common/rtklib_provenance.rs"]
mod rtklib_provenance;
#[path = "common/spp_broadcast_oracle.rs"]
mod spp_broadcast_oracle;

use spp_broadcast_oracle::{
    assert_solution_bits, assert_value_bits, broadcast_oracle, fixture_float,
};

use serde_json::Value;
use sidereon_core::astro::time::RtklibEpoch;
use sidereon_core::ephemeris::BroadcastEphemeris;
use sidereon_core::positioning::{
    solve_rtklib, spp_inputs_from_rinex_obs, Corrections, Observation, RinexSppOptions,
    RtklibFaultExclusion, RtklibSppError, RtklibSppOptions, RtklibSppSolution, SolveInputs,
    SppError,
};
use sidereon_core::quality::{
    fde, fde_spp, raim, FdeError, FdeOptions, FdeSolveFailure, FdeSppError, FdeSppOptions,
    FdeUnresolvedReason, RaimInput, RaimOptions, RaimResult, RaimSolution, SolutionValidationError,
};
use sidereon_core::rinex::observations::{ObservationFile, SignalPolicy};
use sidereon_core::{GnssSatelliteId, GnssSystem};
use std::collections::BTreeMap;

const ORACLE: &str = include_str!("fixtures/rtk/rtklib_quality_fde_100m.json");
const MULTI_ORACLE: &str = include_str!("fixtures/rtk/rtklib_multiconstellation_fde_100m.json");
const EDGE_ORACLE: &str = include_str!("fixtures/rtk/rtklib_spp_edge_cases.json");

#[derive(Clone, Debug)]
struct Candidate {
    satellites: Vec<String>,
    residuals_m: Vec<f64>,
    variances_m2: Vec<f64>,
    position_m: [f64; 3],
}

impl RaimSolution for Candidate {
    fn raim_used_sats(&self) -> Vec<String> {
        self.satellites.clone()
    }

    fn raim_residuals_m(&self) -> &[f64] {
        &self.residuals_m
    }

    fn raim_variances_m2(&self) -> Option<&[f64]> {
        Some(&self.variances_m2)
    }
}

#[derive(Clone, Copy, Debug)]
struct Failed;

impl FdeSolveFailure for Failed {
    fn admits_exclusion_search(&self) -> bool {
        true
    }
}

fn assert_retained_rtklib_provenance(document: &Value, flags_key: &str) {
    let provenance = &document["provenance"];
    assert_eq!(
        provenance["commit"],
        "75a2e56275485b21a67bd35bc94bbeb8936e1a74"
    );
    assert_eq!(provenance["portable_libm_version"], "0.2.16");
    let flags = provenance[flags_key].as_str().unwrap();
    assert!(flags.contains("-ffp-contract=off"));
    assert!(flags.contains("-fno-fast-math"));
    assert!(flags.contains("-include portable-math/math.h"));
}

/// Bitwise comparison against the pinned SciPy TRF and Cephes oracle.
/// Multi-constellation cases containing Galileo satellites depend on the
/// compact Galileo binary64 regression lock (enclosed against mpmath in
/// `galileo_variance_uses_nequick_while_rtklib_uses_gps_klobuchar`).
fn assert_scipy_fde_bits(
    result: &sidereon_core::quality::FdeResult<sidereon_core::positioning::ReceiverSolution>,
    expected: &Value,
) {
    assert_eq!(expected["status"], "accepted");
    assert_eq!(serde_json::json!(result.excluded), expected["excluded"]);
    assert_eq!(result.iterations, result.excluded.len());
    assert_solution_bits(&result.solution, &expected["solution"]);
    let used: Vec<_> = result
        .solution
        .used_sats
        .iter()
        .map(ToString::to_string)
        .collect();
    assert_raim_bits(&result.raim, &used, &expected["raim"]);
}

fn assert_raim_bits(actual: &RaimResult, used: &[String], raim: &Value) {
    assert_eq!(actual.dof as i64, raim["dof"].as_i64().unwrap());
    assert_eq!(actual.fault_detected, raim["fault"].as_bool().unwrap());
    assert_eq!(actual.testable, !raim["threshold"].is_null());
    assert_eq!(actual.worst_sat.as_deref(), raim["worst"].as_str());
    assert_value_bits(actual.test_statistic, &raim["statistic"], "RAIM statistic");
    if let Some(threshold) = actual.threshold {
        assert_value_bits(threshold, &raim["threshold"], "RAIM threshold");
    } else {
        assert!(raim["threshold"].is_null());
    }
    let normalized = raim["normalized"].as_array().unwrap();
    assert_eq!(normalized.len(), actual.normalized_residuals.len());
    for (sat, expected) in used.iter().zip(normalized) {
        assert_value_bits(actual.normalized_residuals[sat], expected, sat);
    }
}

fn position(value: &Value) -> [f64; 3] {
    std::array::from_fn(|index| value[index].as_f64().unwrap())
}

fn edge_context() -> (BroadcastEphemeris, SolveInputs, Value) {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let obs = ObservationFile::parse(
        &std::fs::read_to_string(
            manifest.join("tests/fixtures/obs/ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx"),
        )
        .unwrap(),
    )
    .unwrap();
    let store = BroadcastEphemeris::from_nav(
        &std::fs::read_to_string(
            manifest.join("tests/fixtures/nav/ESBC00DNK_R_20201770000_01D_MN.rnx"),
        )
        .unwrap(),
    )
    .unwrap();
    let oracle: Value = serde_json::from_str(EDGE_ORACLE).unwrap();
    assert_retained_rtklib_provenance(&oracle, "compiler_flags");
    let guess = position(&oracle["guess"]);
    let policy = SignalPolicy {
        codes: [
            (GnssSystem::Gps, vec!["C1C".to_owned()]),
            (GnssSystem::Glonass, vec!["C1C".to_owned()]),
            (GnssSystem::Galileo, vec!["C1C".to_owned()]),
            (GnssSystem::BeiDou, vec!["C2I".to_owned()]),
        ]
        .into(),
    };
    let options = RinexSppOptions::new(policy)
        .with_corrections(Corrections::IONO_TROPO)
        .with_initial_guess([guess[0], guess[1], guess[2], 0.0]);
    let inputs = spp_inputs_from_rinex_obs(&obs, &store, &options).unwrap()[0]
        .inputs
        .clone();
    (store, inputs, oracle)
}

fn faulted_context() -> (BroadcastEphemeris, SolveInputs, Value) {
    let (store, mut inputs, _) = edge_context();
    inputs.observations.retain(|obs| {
        matches!(
            obs.satellite_id.system,
            GnssSystem::Gps | GnssSystem::Galileo | GnssSystem::BeiDou
        )
    });
    let oracle: Value = serde_json::from_str(MULTI_ORACLE).unwrap();
    assert_retained_rtklib_provenance(&oracle, "cflags");
    let case = oracle["cases"][0].clone();
    for fault in case["faults"].as_array().unwrap() {
        let sat: GnssSatelliteId = fault["sat"].as_str().unwrap().parse().unwrap();
        let observation = inputs
            .observations
            .iter_mut()
            .find(|observation| observation.satellite_id == sat)
            .unwrap();
        observation.pseudorange_m += fault["bias_m"].as_f64().unwrap();
    }
    (store, inputs, case)
}

fn edge_inputs(all: &SolveInputs, case: &Value) -> SolveInputs {
    let mode = case["mode"].as_str().unwrap();
    let selected: std::collections::BTreeSet<GnssSatelliteId> = case["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|candidate| {
            let sat: GnssSatelliteId = candidate["sat"].as_str().unwrap().parse().unwrap();
            (mode != "clean_tie" || sat.system == GnssSystem::Gps).then_some(sat)
        })
        .collect();
    let mut inputs = all.clone();
    inputs
        .observations
        .retain(|observation| selected.contains(&observation.satellite_id));
    let invalid = match mode {
        "nan_pseudorange" => Some(f64::NAN),
        "infinite_pseudorange" => Some(f64::INFINITY),
        "zero_pseudorange" | "two_zero_pseudoranges" => Some(0.0),
        "negative_pseudorange" => Some(-10.0),
        _ => None,
    };
    if let Some(value) = invalid {
        for invalid_observation in case["invalid_observations"].as_array().unwrap() {
            inputs
                .observations
                .iter_mut()
                .find(|observation| {
                    observation.satellite_id.to_string()
                        == invalid_observation["sat"].as_str().unwrap()
                })
                .unwrap()
                .pseudorange_m = value;
        }
    }
    inputs
}

#[test]
fn fde_candidate_order_rms_cap_exclusion_and_position_match_rtklib() {
    let document: Value = serde_json::from_str(ORACLE).unwrap();
    assert_retained_rtklib_provenance(&document, "cflags");
    for case in document["cases"].as_array().unwrap() {
        let candidates = case["candidates"].as_array().unwrap();
        let observations: Vec<_> = candidates
            .iter()
            .map(|candidate| Observation {
                satellite_id: candidate["sat"]
                    .as_str()
                    .unwrap()
                    .parse::<GnssSatelliteId>()
                    .unwrap(),
                pseudorange_m: 20_000_000.0,
            })
            .collect();
        let all_tokens: Vec<_> = observations
            .iter()
            .map(|observation| observation.satellite_id.to_string())
            .collect();
        let solve = |remaining: &[Observation]| -> Result<Candidate, Failed> {
            if remaining.len() == observations.len() {
                return Err(Failed);
            }
            let omitted = observations
                .iter()
                .find(|observation| {
                    !remaining
                        .iter()
                        .any(|kept| kept.satellite_id == observation.satellite_id)
                })
                .unwrap()
                .satellite_id
                .to_string();
            let record = candidates
                .iter()
                .find(|candidate| candidate["sat"] == omitted)
                .unwrap();
            if record["status"] != "solved" {
                return Err(Failed);
            }
            let used = record["nvsat"].as_u64().unwrap() as usize;
            let rms = record["rms_m"].as_f64().unwrap();
            let satellites: Vec<_> = all_tokens
                .iter()
                .filter(|token| **token != omitted)
                .take(used)
                .cloned()
                .collect();
            Ok(Candidate {
                residuals_m: vec![rms; used],
                variances_m2: vec![1.0; used],
                satellites,
                position_m: position(&record["position_m"]),
            })
        };
        let result = fde(&observations, &FdeOptions::default(), solve);
        let unresolved = match result {
            Err(FdeError::FaultUnresolved(unresolved)) => unresolved,
            Ok(result) => {
                assert_eq!(result.excluded, vec![case["excluded"].as_str().unwrap()]);
                assert_eq!(
                    result.solution.position_m.map(f64::to_bits),
                    position(&case["position_m"]).map(f64::to_bits)
                );
                continue;
            }
            other => panic!("unexpected FDE result: {other:?}"),
        };
        assert_eq!(
            unresolved.excluded,
            vec![case["excluded"].as_str().unwrap()]
        );
        assert_eq!(
            unresolved.solution.position_m.map(f64::to_bits),
            position(&case["position_m"]).map(f64::to_bits)
        );
    }
}

#[test]
fn rtklib_wrapper_contains_an_exact_candidate_rms_tie() {
    let document: Value = serde_json::from_str(MULTI_ORACLE).unwrap();
    let tie = document["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find_map(|case| {
            let mut by_bits: BTreeMap<u64, Vec<&str>> = BTreeMap::new();
            for candidate in case["candidates"].as_array().unwrap() {
                if candidate["status"] == "solved" {
                    by_bits
                        .entry(candidate["rms_m"].as_f64().unwrap().to_bits())
                        .or_default()
                        .push(candidate["sat"].as_str().unwrap());
                }
            }
            by_bits
                .into_values()
                .find(|satellites| satellites.len() >= 2)
        });
    assert!(
        tie.is_some(),
        "RTKLIB corpus must exercise an exact RMS tie"
    );
}

fn exact_cases() -> Value {
    let document =
        serde_json::from_str(include_str!("fixtures/rtk/rtklib_spp_quality_bits.json")).unwrap();
    rtklib_provenance::assert_provenance(
        &document,
        "75a2e56275485b21a67bd35bc94bbeb8936e1a74",
        "fixtures-generators/rtklib_spp_oracle/generate_quality_bits.sh",
        false,
    );
    document
}

#[test]
fn rtklib_epoch_fixture_provenance() {
    let document = serde_json::from_str(include_str!(
        "fixtures/rtk/rtklib_epoch_selection_bits.json"
    ))
    .unwrap();
    rtklib_provenance::assert_provenance(
        &document,
        "75a2e56275485b21a67bd35bc94bbeb8936e1a74",
        "fixtures-generators/rtklib_spp_oracle/generate_quality_bits.sh",
        false,
    );
}

fn hex_bits(field: &Value) -> u64 {
    u64::from_str_radix(field.as_str().unwrap(), 16).unwrap()
}

fn exact_case_solve(
    source: &BroadcastEphemeris,
    template: &SolveInputs,
    case: &Value,
    fault_exclusion: RtklibFaultExclusion,
) -> Result<RtklibSppSolution, RtklibSppError> {
    let mut inputs = template.clone();
    inputs.observations = case["observations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| Observation {
            satellite_id: row["id"].as_str().unwrap().parse().unwrap(),
            pseudorange_m: f64::from_bits(hex_bits(&row["pseudorange_m_bits"])),
        })
        .collect();
    let mut options = RtklibSppOptions::default();
    options.fault_exclusion = fault_exclusion;
    let civil = &case["epoch"];
    let epoch = RtklibEpoch::from_civil(
        civil[0].as_i64().unwrap() as i32,
        civil[1].as_i64().unwrap() as i32,
        civil[2].as_i64().unwrap() as i32,
        civil[3].as_i64().unwrap() as i32,
        civil[4].as_i64().unwrap() as i32,
        f64::from_bits(hex_bits(&case["epoch_second_bits"])),
    )
    .unwrap();
    solve_rtklib(source, &inputs, epoch, options)
}

fn assert_exact_solution(solution: &RtklibSppSolution, case: &Value, full: bool) {
    let excluded = solution.excluded.map(|id| id.to_string());
    assert_eq!(
        excluded.as_deref(),
        if full {
            None
        } else {
            case["excluded"].as_str()
        }
    );
    let prefix = if full { "full_" } else { "" };
    let field = |name: &str| &case[format!("{prefix}{name}")];
    let mode = &case["mode"];
    let expected = core::array::from_fn(|i| hex_bits(&field("position_m_bits")[i]));
    assert_eq!(solution.position_m.map(f64::to_bits), expected, "{mode}");
    assert_eq!(
        solution.iterations as u64,
        field("iterations").as_u64().unwrap(),
        "{mode}"
    );
    assert_eq!(
        solution.chi_square.to_bits(),
        hex_bits(field("chi_square_bits")),
        "{mode}"
    );
    let variances = field("pre_update_variances_bits").as_array().unwrap();
    assert_eq!(solution.variances_m2.len(), variances.len());
    for (i, variance) in variances.iter().enumerate() {
        let satellite = solution.used_satellites[i].to_string();
        assert_eq!(satellite, field("used")[i].as_str().unwrap());
        assert_eq!(
            solution.variances_m2[i].to_bits(),
            hex_bits(variance),
            "{mode}: {satellite}"
        );
    }
}

#[test]
fn raim_postfit_statistic_accounts_for_rtklib_pre_update_reverse_dot() {
    let document: Value = serde_json::from_str(ORACLE).unwrap();
    for case in document["cases"].as_array().unwrap() {
        let states = case["satellite_states"].as_array().unwrap();
        let residuals: Vec<_> = states
            .iter()
            .map(|state| state["residual_m"].as_f64().unwrap())
            .collect();
        let variances: Vec<_> = states
            .iter()
            .map(|state| state["reference_variance_m2"].as_f64().unwrap())
            .collect();
        let used_sats = states
            .iter()
            .map(|state| state["sat"].as_str().unwrap().to_owned())
            .collect();
        let result = raim(
            &RaimInput {
                used_sats,
                residuals_m: residuals.clone(),
                variances_m2: Some(variances.clone()),
            },
            &RaimOptions::default(),
        )
        .unwrap();
        let postfit_reverse = residuals
            .iter()
            .zip(&variances)
            .rev()
            .fold(0.0, |sum, (&residual, &variance)| {
                sum + residual * residual / variance
            });
        assert!(
            (result.test_statistic - postfit_reverse).abs()
                <= 8.0 * f64::EPSILON * postfit_reverse.max(1.0)
        );

        // RTKLIB validates the residual vector just before its final update. Bound the
        // resulting statistic change by ||W^.5 H dx|| and Cauchy--Schwarz; this is an
        // arithmetic bound. rtklib_pre_update_chi_square_and_variances_match
        // pins the RTKLIB pre-update statistic.
        let step = case["lsq_step"].as_array().unwrap();
        let delta_sq = states
            .iter()
            .zip(&variances)
            .fold(0.0, |sum, (state, variance)| {
                let row = state["design_row"].as_array().unwrap();
                let delta = (0..4)
                    .map(|index| row[index].as_f64().unwrap() * step[index].as_f64().unwrap())
                    .sum::<f64>();
                sum + delta * delta / variance
            });
        let bound = 2.0 * libm::sqrt(postfit_reverse * delta_sq)
            + delta_sq
            + 32.0 * f64::EPSILON * postfit_reverse.max(1.0);
        let rtklib_pre_update = case["pre_update_chi_square"].as_f64().unwrap();
        assert!((rtklib_pre_update - result.test_statistic).abs() <= bound);
    }
}

#[test]
fn galileo_variance_uses_nequick_while_rtklib_uses_gps_klobuchar() {
    use sidereon_core::atmosphere::{
        galileo_nequick_g_native, klobuchar_native, GalileoNequickEval, KlobucharParams,
    };
    use sidereon_core::constants::F_L1_HZ;
    let (store, inputs, case) = faulted_context();
    let result = fde_spp(&store, &inputs, true, &FdeSppOptions::default()).unwrap();
    let broadcast = broadcast_oracle();
    let reference = &broadcast["fde"]["single_fault"];
    assert_scipy_fde_bits(&result, reference);

    assert_eq!(result.excluded, vec![case["excluded"].as_str().unwrap()]);
    let expected: BTreeMap<_, _> = case["satellite_states"]
        .as_array()
        .unwrap()
        .iter()
        .map(|state| (state["sat"].as_str().unwrap(), state))
        .collect();
    let receiver = case["geodetic_rad_m"].as_array().unwrap();
    let lat_deg = receiver[0].as_f64().unwrap().to_degrees();
    let lon_deg = receiver[1].as_f64().unwrap().to_degrees();
    let nequick = inputs.galileo_nequick.expect("Galileo coefficients");
    for row in reference["compact_galileo"].as_array().unwrap() {
        let [lat_deg, lon_deg, el_deg] =
            std::array::from_fn(|i| fixture_float(&row["angles_deg"][i]));
        let actual = galileo_nequick_g_native(
            &nequick,
            GalileoNequickEval {
                lat_deg,
                lon_deg,
                el_deg,
                t_gal_s: inputs.t_rx_second_of_day_s,
                day_of_year: inputs.day_of_year,
                frequency_hz: F_L1_HZ,
            },
        )
        .unwrap();
        // The dependent binary64 evaluation is a regression lock. The
        // high-precision enclosure propagates roundoff through the delay.
        assert_value_bits(actual, &row["regression_delay_m"], "compact Galileo delay");
        let expected = fixture_float(&row["mpmath_delay_m"]);
        let bound = fixture_float(&row["absolute_bound_m"]);
        assert!((actual - expected).abs() <= bound, "{}", row["sat"]);
    }
    let klobuchar = KlobucharParams {
        alpha: inputs.klobuchar.alpha,
        beta: inputs.klobuchar.beta,
    };
    for (sat, &variance) in result
        .solution
        .used_sats
        .iter()
        .zip(&result.solution.pseudorange_variances_m2)
    {
        let state = expected[sat.to_string().as_str()];
        let rtklib_variance = state["reference_variance_m2"].as_f64().unwrap();

        // rtklib_pre_update_chi_square_and_variances_match pins broadcast
        // Klobuchar variances. The default uses NeQuick-G for Galileo.
        if sat.system == GnssSystem::Galileo {
            let az_deg = state["az_rad"].as_f64().unwrap().to_degrees();
            let el_deg = state["el_rad"].as_f64().unwrap().to_degrees();
            let nequick_delay = galileo_nequick_g_native(
                &nequick,
                GalileoNequickEval {
                    lat_deg,
                    lon_deg,
                    el_deg,
                    t_gal_s: inputs.t_rx_second_of_day_s,
                    day_of_year: inputs.day_of_year,
                    frequency_hz: F_L1_HZ,
                },
            )
            .unwrap();
            let klobuchar_delay = klobuchar_native(
                &klobuchar,
                lat_deg,
                lon_deg,
                az_deg,
                el_deg,
                inputs.t_rx_second_of_day_s,
                F_L1_HZ,
            )
            .unwrap();
            let ionosphere_variance_delta =
                0.25 * (nequick_delay * nequick_delay - klobuchar_delay * klobuchar_delay);
            let independent_nequick_variance = rtklib_variance + ionosphere_variance_delta;
            // RTKLIB uses Klobuchar for Galileo. Its geometry differs by less
            // than 0.1 m, which bounds the variance adjustment to 2e-5 m².
            // assert_scipy_fde_bits pins the default variance.
            assert!(
                (variance - independent_nequick_variance).abs() <= 2.0e-5,
                "{sat}: Sidereon {variance}, independent NeQuick-G {independent_nequick_variance}"
            );
            assert!(
                (variance - rtklib_variance).abs() > 0.1,
                "{sat}: the NeQuick-G and RTKLIB Klobuchar terms must differ"
            );
        }
    }
    let systems: std::collections::BTreeSet<_> = result
        .solution
        .used_sats
        .iter()
        .map(|sat| sat.system)
        .collect();
    assert_eq!(
        systems,
        [GnssSystem::Gps, GnssSystem::Galileo, GnssSystem::BeiDou].into()
    );
}

#[test]
fn rtklib_pre_update_chi_square_and_variances_match() {
    let (store, template, _) = edge_context();
    let cases = exact_cases();
    for group in ["gps", "multi"] {
        for case in cases[group].as_array().unwrap() {
            let result = exact_case_solve(&store, &template, case, RtklibFaultExclusion::Always);
            if case["stat"] == 0 {
                assert_eq!(group, "multi");
                assert_eq!(case["mode"], "two_fault");
                assert_eq!(result.unwrap_err(), RtklibSppError::Singular);
            } else {
                assert_exact_solution(&result.unwrap(), case, false);
            }
        }
    }
}

fn edge_navigation(store: &BroadcastEphemeris, mode: &str) -> Option<BroadcastEphemeris> {
    let g09 = "G09".parse::<GnssSatelliteId>().unwrap();
    let g28 = "G28".parse::<GnssSatelliteId>().unwrap();
    let g30 = "G30".parse::<GnssSatelliteId>().unwrap();
    let mut records = store.records().to_vec();
    match mode {
        "clean_tie" => {
            records.retain(|record| record.satellite_id != g30);
            records.extend(
                store
                    .records()
                    .iter()
                    .filter(|record| record.satellite_id == g28)
                    .map(|record| {
                        let mut copy = *record;
                        copy.satellite_id = g30;
                        copy
                    }),
            );
        }
        "nan_missing_ephemeris" => records.retain(|record| record.satellite_id != g09),
        "infinite_unhealthy" => {
            for record in records
                .iter_mut()
                .filter(|record| record.satellite_id == g09)
            {
                record.sv_health = 1.0;
            }
        }
        "nan_excessive_variance" => {
            for record in records
                .iter_mut()
                .filter(|record| record.satellite_id == g09)
            {
                record.sv_accuracy_m = Some(384.0);
            }
        }
        _ => return None,
    }
    Some(BroadcastEphemeris::new(records).unwrap())
}

#[test]
fn rtklib_invalid_pseudoranges_match_position_and_exclusion() {
    let (store, template, _) = edge_context();
    let cases = exact_cases();
    for case in cases["edges"].as_array().unwrap() {
        let mode = case["mode"].as_str().unwrap();
        let altered = edge_navigation(&store, mode);
        let source = altered.as_ref().unwrap_or(&store);
        let result = exact_case_solve(source, &template, case, RtklibFaultExclusion::OnFailure);
        if case["full_estpos_stat"] == 1 || case["stat"] == 1 {
            assert_exact_solution(
                &result.unwrap_or_else(|error| panic!("{mode}: {error}")),
                case,
                case["full_estpos_stat"] == 1,
            );
        } else {
            let err = match mode {
                "gdop_failure" => {
                    assert!(case["full_message"].as_str().unwrap().contains("gdop"));
                    RtklibSppError::Gdop
                }
                "two_non_finite" => {
                    assert!(case["full_message"].as_str().unwrap().contains("lsq error"));
                    RtklibSppError::Singular
                }
                _ => panic!("unexpected RTKLIB failure for {mode}"),
            };
            assert_eq!(result.unwrap_err(), err, "{mode}");
        }
        if mode == "clean_tie" {
            let forced =
                exact_case_solve(source, &template, case, RtklibFaultExclusion::Always).unwrap();
            assert_exact_solution(&forced, case, false);
        }
    }
}

#[test]
fn public_spp_fde_and_validation_cover_rtklib_edge_cases() {
    use sidereon_core::quality::validate_receiver_solution;
    let (store, all, oracle) = edge_context();
    let broadcast = broadcast_oracle();

    for case in oracle["cases"].as_array().unwrap() {
        let mode = case["mode"].as_str().unwrap();
        let expected_count = match mode {
            "gps_minimum" => 4,
            "gps_minimum_plus_one" => 5,
            "multi_minimum" => 6,
            "multi_minimum_plus_one" => 7,
            "clean_tie" => 8,
            _ => continue,
        };
        let inputs = edge_inputs(&all, case);
        assert_eq!(inputs.observations.len(), expected_count, "{mode}");
        let result = fde_spp(&store, &inputs, false, &FdeSppOptions::default());
        let result = result.unwrap_or_else(|error| panic!("{mode}: {error:?}"));
        assert_scipy_fde_bits(&result, &broadcast["fde"][mode]);
        validate_receiver_solution(&result.solution, Default::default()).unwrap();
        assert_eq!(case["full_estpos_stat"], 1, "{mode}: RTKLIB valsol");
        assert!(result.excluded.is_empty(), "{mode}: public FDE exclusion");
    }
}

#[test]
fn public_spp_fde_recovers_when_full_fit_fails_validation() {
    let (store, inputs, _) = faulted_context();
    let broadcast = broadcast_oracle();
    let expected = &broadcast["fde"]["failed_full_fit"];
    assert_eq!(expected["initial"]["status"], "residual_rms");
    let mut options = FdeSppOptions::default();
    options.validation.max_converged_residual_rms_m = expected["max_rms_m"].as_f64().unwrap();
    options.fde.max_exclusions = 0;
    let Err(FdeError::Solve(FdeSppError::Validation(SolutionValidationError::NoConvergence(rms)))) =
        fde_spp(&store, &inputs, false, &options)
    else {
        panic!("expected full-fit RMS rejection");
    };
    assert_value_bits(rms, &expected["initial"]["rms_m"], "full-fit RMS");
    options.fde.max_exclusions = 1;
    let result = fde_spp(&store, &inputs, false, &options).unwrap();
    assert_scipy_fde_bits(&result, expected);
}

#[test]
fn public_spp_fde_screens_the_lowest_rms_candidate() {
    let (store, inputs, _) = faulted_context();
    let broadcast = broadcast_oracle();
    let expected = &broadcast["fde"]["screened_candidate"];
    assert_eq!(expected["initial"]["fault"], true);
    assert_eq!(expected["searches"][0]["G05"]["status"], "pdop");
    assert_eq!(broadcast["fde"]["single_fault"]["excluded"][0], "G05");
    let mut options = FdeSppOptions::default();
    options.validation.max_pdop = expected["max_pdop"].as_f64();
    let Err(FdeError::FaultUnresolved(result)) = fde_spp(&store, &inputs, false, &options) else {
        panic!("expected the remaining fault to exhaust the exclusion budget");
    };
    assert_eq!(expected["status"], "budget_exhausted");
    assert_eq!(result.reason, FdeUnresolvedReason::ExclusionBudgetExhausted);
    assert_eq!(serde_json::json!(result.excluded), expected["excluded"]);
    assert_solution_bits(&result.solution, &expected["solution"]);
    let used: Vec<_> = result
        .solution
        .used_sats
        .iter()
        .map(ToString::to_string)
        .collect();
    assert_raim_bits(&result.raim, &used, &expected["raim"]);
}

#[test]
fn fde_breaks_an_exact_rms_tie_after_fault_detection() {
    let broadcast = broadcast_oracle();
    let expected = &broadcast["fault_triggered_tie"];
    let fits = &expected["fits"];
    assert_eq!(expected["initial"]["fault"], true);
    let candidates = &expected["searches"][0];
    assert_eq!(fixture_float(&candidates["G06"]["rms_m"]).to_bits(), 0);
    assert_eq!(candidates["G06"], candidates["G07"]);
    // Reverse input order so encounter order cannot decide the exclusion.
    let observations: Vec<_> = fits["full"]["used"]
        .as_array()
        .unwrap()
        .iter()
        .rev()
        .map(|sat| Observation {
            satellite_id: sat.as_str().unwrap().parse().unwrap(),
            pseudorange_m: 20_000_000.0,
        })
        .collect();
    let mut attempted = Vec::new();
    let solve = |kept: &[Observation]| -> Result<Candidate, Failed> {
        let omitted = observations
            .iter()
            .find(|obs| !kept.iter().any(|sat| sat.satellite_id == obs.satellite_id))
            .map_or_else(|| "full".to_owned(), |obs| obs.satellite_id.to_string());
        attempted.push(omitted.clone());
        let fit = fits.get(&omitted).ok_or(Failed)?;
        let measurements = |field: &str| {
            fit[field]
                .as_array()
                .unwrap()
                .iter()
                .map(fixture_float)
                .collect()
        };
        Ok(Candidate {
            satellites: serde_json::from_value(fit["used"].clone()).unwrap(),
            residuals_m: measurements("residuals_m"),
            variances_m2: measurements("variances_m2"),
            position_m: [0.0; 3],
        })
    };
    let result = fde(&observations, &FdeOptions::default(), solve).unwrap();
    assert_eq!(
        attempted,
        ["full", "G01", "G02", "G03", "G04", "G05", "G06", "G07"]
    );
    assert_eq!(result.iterations, 1);
    assert_eq!(serde_json::json!(result.excluded), expected["excluded"]);
    assert_eq!(
        serde_json::json!(result.solution.satellites),
        expected["solution"]["used"]
    );
    assert_raim_bits(&result.raim, &result.solution.satellites, &expected["raim"]);
}

#[test]
fn public_spp_fde_rejects_empty_and_all_invalid_observations() {
    let (store, mut inputs, _) = edge_context();
    let broadcast = broadcast_oracle();
    let invalid = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -1.0, -0.0];
    inputs.observations.truncate(invalid.len());
    assert_eq!(inputs.observations.len(), invalid.len());
    for (observation, code) in inputs.observations.iter_mut().zip(invalid) {
        observation.pseudorange_m = code;
    }
    for mode in ["all_invalid", "empty"] {
        let expected = &broadcast["fde"][mode];
        assert_eq!(expected["status"], "solve_failed");
        assert_eq!(expected["initial"]["status"], "too_few_satellites");
        assert!(expected["searches"].as_array().unwrap().is_empty());
        let Err(FdeError::Solve(FdeSppError::Spp(SppError::TooFewSatellites { used, required }))) =
            fde_spp(&store, &inputs, false, &FdeSppOptions::default())
        else {
            panic!("{mode}: expected too few satellites");
        };
        assert_eq!(used as u64, expected["initial"]["used"].as_u64().unwrap());
        assert_eq!(
            required as u64,
            expected["initial"]["required"].as_u64().unwrap()
        );
        inputs.observations.clear();
    }
}

#[test]
fn public_spp_validation_matches_rtklib_gdop_failure() {
    use sidereon_core::quality::validate_receiver_solution;
    let (store, all, oracle) = edge_context();
    let case = oracle["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["mode"] == "gdop_failure")
        .unwrap();
    assert_eq!(case["full_estpos_stat"], 0);
    let mut result = fde_spp(
        &store,
        &edge_inputs(&all, case),
        false,
        &FdeSppOptions::default(),
    )
    .unwrap();
    assert_scipy_fde_bits(&result, &broadcast_oracle()["fde"]["gdop_failure"]);
    let mut validation = sidereon_core::quality::SolutionValidationOptions::default();
    assert!(validate_receiver_solution(&result.solution, validation).is_ok());
    validation.max_gdop = Some(30.0);
    assert!(matches!(
        validate_receiver_solution(&result.solution, validation),
        Err(sidereon_core::quality::SolutionValidationError::DegenerateGeometryGdop(value))
            if value > 30.0
    ));
    result.solution.rtklib_single_clock_dop = None;
    assert!(matches!(
        validate_receiver_solution(&result.solution, validation),
        Err(sidereon_core::quality::SolutionValidationError::DegenerateGeometryGdop(value))
            if value == 0.0
    ));
}

#[test]
fn public_spp_pre_rejection_documents_rtklib_nan_fde_difference() {
    let (store, all, oracle) = edge_context();
    let case = oracle["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["mode"] == "nan_pseudorange")
        .unwrap();
    assert_eq!(case["pntpos_stat"], 1);
    let result = fde_spp(
        &store,
        &edge_inputs(&all, case),
        false,
        &FdeSppOptions::default(),
    )
    .expect("RTKLIB invalid-pseudorange exclusion solves");
    assert_scipy_fde_bits(&result, &broadcast_oracle()["fde"]["nan_pseudorange"]);
    let rtklib_excluded = case["excluded"].as_str().unwrap();
    assert!(result.excluded.is_empty());
    // The NaN reaches RTKLIB's residuals and prevents the full solve.
    // assert_scipy_fde_bits pins the default after pre-rejection.
    // rtklib_invalid_pseudoranges_match_position_and_exclusion pins RTKLIB.
    let expected_position = position(&case["position_m"]);
    let step = position(&case["lsq_step"]);
    let final_step_norm = step.iter().map(|value| value * value).sum::<f64>().sqrt();
    for (actual, expected) in result
        .solution
        .position
        .as_array()
        .into_iter()
        .zip(expected_position)
    {
        assert!((actual - expected).abs() <= final_step_norm);
    }
    let rejected = result
        .solution
        .rejected_sats
        .iter()
        .find(|rejected| {
            !edge_inputs(&all, case)
                .observations
                .iter()
                .find(|observation| observation.satellite_id == rejected.satellite_id)
                .expect("rejected input")
                .pseudorange_m
                .is_finite()
        })
        .expect("non-finite observation is reported");
    assert_eq!(
        rejected.reason,
        sidereon_core::RejectionReason::NonFinitePseudorange
    );
    assert_eq!(rejected.satellite_id.to_string(), rtklib_excluded);
}

#[test]
fn public_spp_invalid_pseudoranges_match_corresponding_rtklib_solve_stage() {
    let (store, all, oracle) = edge_context();
    let broadcast = broadcast_oracle();
    for (mode, expected_reason) in [
        (
            "infinite_pseudorange",
            sidereon_core::RejectionReason::NonFinitePseudorange,
        ),
        (
            "zero_pseudorange",
            sidereon_core::RejectionReason::NonPositivePseudorange,
        ),
        (
            "negative_pseudorange",
            sidereon_core::RejectionReason::NonPositivePseudorange,
        ),
        (
            "two_zero_pseudoranges",
            sidereon_core::RejectionReason::NonPositivePseudorange,
        ),
    ] {
        let case = oracle["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| case["mode"] == mode)
            .expect("generated edge case");
        assert!(case["excluded"].as_str().is_some());
        let result = fde_spp(
            &store,
            &edge_inputs(&all, case),
            false,
            &FdeSppOptions::default(),
        );
        let full_succeeded = case["full_estpos_stat"].as_u64().unwrap() == 1;
        let fde_succeeded = case["stat"].as_u64().unwrap() == 1;
        assert_eq!(result.is_ok(), full_succeeded || fde_succeeded, "{mode}");
        let result = result.unwrap_or_else(|error| panic!("{mode}: {error:?}"));
        if full_succeeded {
            // A status of -1 means estpos succeeded and pntpos was skipped.
            assert_eq!(case["pntpos_stat"].as_i64().unwrap(), -1);
            let plain =
                sidereon_core::positioning::solve(&store, &edge_inputs(&all, case), false).unwrap();
            assert_eq!(plain.used_sats, result.solution.used_sats);
            assert_eq!(
                plain.position.as_array().map(f64::to_bits),
                result.solution.position.as_array().map(f64::to_bits)
            );
        }
        assert_scipy_fde_bits(&result, &broadcast["fde"][mode]);
        assert!(result.excluded.is_empty(), "{mode}");
        let rejected: Vec<_> = result
            .solution
            .rejected_sats
            .iter()
            .filter(|rejection| rejection.reason == expected_reason)
            .collect();
        assert_eq!(
            rejected.len(),
            case["invalid_observations"].as_array().unwrap().len(),
            "{mode}"
        );
        // RTKLIB skips zero in rescode; the other classes enter residuals and
        // require raim_fde to remove the observation. The engine reports its
        // stricter pre-rejection without spending that exclusion budget.
        let reference_used = if full_succeeded {
            &case["full_used"]
        } else {
            &case["used"]
        };
        let expected_used: Vec<_> = reference_used
            .as_array()
            .unwrap()
            .iter()
            .map(|id| id.as_str().unwrap().to_string())
            .collect();
        let actual_used: Vec<_> = result
            .solution
            .used_sats
            .iter()
            .map(ToString::to_string)
            .collect();
        assert_eq!(actual_used, expected_used, "{mode}");
        if mode == "infinite_pseudorange" {
            // The infinite code prevents RTKLIB's full solve. Compare the
            // recovered position within its final step. assert_scipy_fde_bits
            // pins the default, and rtklib_invalid_pseudoranges_match_position_and_exclusion
            // pins RTKLIB.
            assert!(!full_succeeded);
            let reference_position = position(&case["position_m"]);
            let step = position(&case["lsq_step"]);
            let step_norm = step.iter().map(|x| x * x).sum::<f64>().sqrt();
            for (actual, expected) in result
                .solution
                .position
                .as_array()
                .into_iter()
                .zip(reference_position)
            {
                assert!(
                    (actual - expected).abs() <= step_norm,
                    "{mode}: {actual} != {expected}"
                );
            }
        }
    }
}
