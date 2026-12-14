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
    solve_rtklib, spp_inputs_from_rinex_obs, Corrections, GalileoIonosphereModel, Observation,
    RinexSppOptions, RobustConfig, RtklibFaultExclusion, RtklibSppError, RtklibSppOptions,
    RtklibSppSolution, SolveInputs, SppError,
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

    let (store, mut inputs, _) = faulted_context();
    let exact = exact_cases();
    let case = &exact["multi"][0];
    inputs.observations = oracle_observations(case);
    inputs.observations.reverse();
    let winner = case["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .find(|candidate| candidate["sat"] == case["excluded"])
        .unwrap();
    let mut options = FdeSppOptions::default();
    options.fde.max_exclusion_rms_m = f64::from_bits(hex_bits(&winner["rms_m_bits"]));
    let result = fde_spp(&store, &inputs, false, &options).unwrap();
    assert_eq!(result.excluded, [case["excluded"].as_str().unwrap()]);
    assert_eq!(
        result.solution.position.as_array().map(f64::to_bits),
        core::array::from_fn(|i| hex_bits(&case["position_m_bits"][i]))
    );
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

fn oracle_observations(case: &Value) -> Vec<Observation> {
    case["observations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| Observation {
            satellite_id: row["id"].as_str().unwrap().parse().unwrap(),
            pseudorange_m: f64::from_bits(hex_bits(&row["pseudorange_m_bits"])),
        })
        .collect()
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
fn raim_uses_validated_residuals_even_with_a_nan_statistic() {
    struct SixGps;
    impl RaimSolution for SixGps {
        fn raim_used_sats(&self) -> Vec<String> {
            (1..=6).map(|prn| format!("G{prn:02}")).collect()
        }

        fn raim_residuals_m(&self) -> &[f64] {
            &[0.0; 6]
        }

        fn raim_variances_m2(&self) -> Option<&[f64]> {
            Some(&[1.0; 6])
        }

        fn raim_estpos_residuals(&self) -> Option<(std::borrow::Cow<'_, [f64]>, f64)> {
            Some((
                std::borrow::Cow::Borrowed(&[100.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
                f64::NAN,
            ))
        }
    }
    let test = sidereon_core::quality::raim_for_solution(&SixGps, &RaimOptions::default()).unwrap();
    assert_eq!(test.test_statistic.to_bits(), 10_000.0_f64.to_bits());
    assert!(test.testable && test.fault_detected);
}

#[test]
fn raim_uses_the_current_solution_variances() {
    let (store, inputs, _) = faulted_context();
    let mut solution = sidereon_core::positioning::solve(&store, &inputs, false).unwrap();
    let test = |solution: &sidereon_core::positioning::ReceiverSolution| {
        sidereon_core::quality::raim_for_solution(solution, &RaimOptions::default()).unwrap()
    };
    let original = test(&solution);
    assert_eq!(
        original.test_statistic.to_bits(),
        hex_bits(&exact_cases()["multi"][0]["full_chi_square_bits"])
    );
    assert!(original.fault_detected);
    // Scaling each variance by 2^14 divides every whitened residual by 2^7
    // and every partial sum of squares by 2^14, all exactly for these values.
    for variance in &mut solution.pseudorange_variances_m2 {
        *variance *= 16384.0;
    }
    let scaled = test(&solution);
    assert_eq!(
        scaled.test_statistic.to_bits(),
        (original.test_statistic / 16384.0).to_bits()
    );
    assert!(!scaled.fault_detected);
}

#[test]
fn broadcast_spp_respects_retained_galileo_records() {
    let (mut store, mut inputs, _) = edge_context();
    store.retain(|record| record.satellite_id.system != GnssSystem::Galileo);
    inputs
        .observations
        .retain(|obs| obs.satellite_id.system == GnssSystem::Galileo);
    // With Galileo removed, only the GPS rows of the RTKLIB case can contribute.
    let document: Value = serde_json::from_str(ORACLE).unwrap();
    let case = &document["cases"][0];
    inputs
        .observations
        .extend(
            case["observations"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| Observation {
                    satellite_id: row["id"].as_str().unwrap().parse().unwrap(),
                    pseudorange_m: f64::from_bits(hex_bits(&row["pseudorange_m_bits"])),
                }),
        );
    inputs.initial_guess[..3].copy_from_slice(&position(&document["guess"]));
    let solution = sidereon_core::positioning::solve(&store, &inputs, false).unwrap();
    assert!(solution
        .used_sats
        .iter()
        .all(|sat| sat.system == GnssSystem::Gps));
    assert_eq!(
        solution.position.as_array().map(f64::to_bits),
        core::array::from_fn(|i| hex_bits(&case["full_position_m_bits"][i]))
    );
}

#[test]
fn broadcast_spp_respects_navigation_message_preference() {
    use sidereon_core::ephemeris::NavMessagePreference;
    let parsed = BroadcastEphemeris::from_nav(include_str!(
        "fixtures/nav/BRD400DLR_S_20261800000_01H_MN_trim.rnx"
    ))
    .unwrap();
    let (_, mut inputs, _) = edge_context();
    inputs.observations = vec![Observation {
        satellite_id: "G01".parse().unwrap(),
        pseudorange_m: 23_000_000.0,
    }];
    inputs.initial_guess = [0.0; 4];
    inputs.t_rx_j2000_s = RtklibEpoch::from_civil(2026, 6, 29, 1, 30, 0.0)
        .unwrap()
        .parts()
        .0 as f64;
    inputs.t_rx_second_of_day_s = 5400.0;
    // At the CNAV reference epoch only the legacy record is healthy.
    // The SPP health screen also applies to a store built from records.
    let from_records = BroadcastEphemeris::new(parsed.records().to_vec()).unwrap();
    for mut store in [parsed, from_records] {
        for (preference, expected) in [
            (NavMessagePreference::PreferLegacy, 1),
            (NavMessagePreference::PreferModern, 0),
        ] {
            store.set_message_preference(preference);
            let result = sidereon_core::positioning::solve(&store, &inputs, false);
            assert!(
                matches!(result, Err(SppError::TooFewSatellites { used, .. }) if used == expected),
                "{preference:?} {result:?}"
            );
        }
    }
}

fn faulted_gps_context() -> (BroadcastEphemeris, SolveInputs, Value) {
    let (store, mut inputs, _) = edge_context();
    let document: Value = serde_json::from_str(ORACLE).unwrap();
    let case = &document["cases"][0];
    inputs.observations = case["observations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| Observation {
            satellite_id: row["id"].as_str().unwrap().parse().unwrap(),
            pseudorange_m: f64::from_bits(hex_bits(&row["pseudorange_m_bits"])),
        })
        .collect();
    inputs.initial_guess[..3].copy_from_slice(&position(&document["guess"]));
    (store, inputs, document)
}

#[test]
fn broadcast_spp_position_variances_and_raim_match_rtklib() {
    let (store, inputs, document) = faulted_gps_context();
    let case = &document["cases"][0];
    let solution = sidereon_core::positioning::solve(&store, &inputs, false).unwrap();
    assert_eq!(
        solution.position.as_array().map(f64::to_bits),
        core::array::from_fn(|i| hex_bits(&case["full_position_m_bits"][i]))
    );
    assert_eq!(
        solution
            .pseudorange_variances_m2
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        case["full_pre_update_variances_bits"]
            .as_array()
            .unwrap()
            .iter()
            .map(hex_bits)
            .collect::<Vec<_>>()
    );
    let raim =
        sidereon_core::quality::raim_for_solution(&solution, &RaimOptions::default()).unwrap();
    assert_eq!(
        raim.test_statistic.to_bits(),
        hex_bits(&case["full_chi_square_bits"])
    );

    let options = sidereon_core::positioning::StaticSolveOptions::from_solve_inputs(&inputs, false);
    let epoch = sidereon_core::positioning::StaticEpoch::from_solve_inputs(inputs.clone());
    let static_solution =
        sidereon_core::positioning::solve_static(&store, &[epoch], options).unwrap();
    assert_eq!(
        static_solution.position.as_array().map(f64::to_bits),
        solution.position.as_array().map(f64::to_bits)
    );
}

#[test]
fn broadcast_raim_residuals_follow_reordered_satellites() {
    use sidereon_core::quality::raim_for_solution;

    let (store, inputs, document) = faulted_gps_context();
    let mut solution = sidereon_core::positioning::solve(&store, &inputs, false).unwrap();
    let options = RaimOptions::default();
    let original = raim_for_solution(&solution, &options).unwrap();

    solution.used_sats.reverse();
    solution.residuals_m.reverse();
    solution.pseudorange_variances_m2.reverse();
    let reordered = raim_for_solution(&solution, &options).unwrap();

    assert_eq!(
        reordered.test_statistic.to_bits(),
        hex_bits(&document["cases"][0]["full_chi_square_bits"])
    );
    assert_eq!(reordered.worst_sat.as_deref(), Some("G05"));
    assert_eq!(
        reordered.normalized_residuals,
        original.normalized_residuals
    );
}

#[test]
fn broadcast_raim_residuals_follow_retained_satellites() {
    use sidereon_core::quality::raim_for_solution;

    let (store, inputs, _) = faulted_gps_context();
    let mut solution = sidereon_core::positioning::solve(&store, &inputs, false).unwrap();
    let options = RaimOptions::default();
    let original = raim_for_solution(&solution, &options).unwrap();

    let removed = solution.used_sats.remove(1).to_string();
    solution.residuals_m.remove(1);
    solution.pseudorange_variances_m2.remove(1);
    let subset = raim_for_solution(&solution, &options).unwrap();

    let mut expected = original.normalized_residuals;
    expected.remove(&removed).unwrap();
    // The GPS tokens are in PRN order, so valsol sums this subset in reverse.
    let expected_statistic = expected
        .values()
        .rev()
        .fold(0.0, |sum, residual| sum + residual * residual);
    assert_eq!(
        subset.test_statistic.to_bits(),
        expected_statistic.to_bits()
    );
    assert_eq!(subset.normalized_residuals, expected);
    assert_eq!(subset.dof, original.dof - 1);
}

#[test]
fn declared_broadcast_source_keeps_trust_region_solves() {
    use sidereon_core::estimation::recipe::SolverRecipe;
    use sidereon_core::positioning::{
        solve, solve_static, solve_with_solver, StaticEpoch, StaticSolveOptions,
    };
    use sidereon_core::scenario::{
        DeclaredScenarioSource, ScenarioExternalProduct, ScenarioExternalProductKind,
    };

    let (store, all, oracle) = edge_context();
    let case = oracle["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["mode"] == "gps_minimum_plus_one")
        .unwrap();
    let inputs = edge_inputs(&all, case);
    let source = DeclaredScenarioSource::new(
        &store,
        ScenarioExternalProduct {
            kind: ScenarioExternalProductKind::Broadcast,
            product_id: "ESBC".to_owned(),
            content_digest: "ESBC".to_owned(),
        },
    );
    let trust_region = solve_with_solver(
        &source,
        &inputs,
        false,
        SolverRecipe::ScipyHostLapackReference,
    )
    .unwrap();
    let expected_position = trust_region.position.as_array().map(f64::to_bits);
    let solution = solve(&source, &inputs, false).unwrap();
    let options = StaticSolveOptions::from_solve_inputs(&inputs, false);
    let epoch = StaticEpoch::from_solve_inputs(inputs);
    let static_solution = solve_static(&source, &[epoch], options).unwrap();

    assert_eq!(
        (
            solution.position.as_array().map(f64::to_bits),
            static_solution.position.as_array().map(f64::to_bits),
        ),
        (expected_position, expected_position)
    );
}

#[test]
fn broadcast_spp_retain_all_preserves_galileo_placement() {
    let (mut store, mut inputs, _) = edge_context();
    inputs.observations.retain(|obs| {
        matches!(
            obs.satellite_id.system,
            GnssSystem::Gps | GnssSystem::Galileo
        )
    });
    let before = sidereon_core::positioning::solve(&store, &inputs, false).unwrap();
    store.retain(|_| true);
    let after = sidereon_core::positioning::solve(&store, &inputs, false).unwrap();
    // Regression lock for the all-message Galileo selection.
    assert_eq!(before.position.as_array()[0].to_bits(), 0x414b544bead89c50);
    assert_eq!(
        after.position.as_array().map(f64::to_bits),
        before.position.as_array().map(f64::to_bits)
    );
    assert_eq!(after.used_sats, before.used_sats);
}

/// `ionocorr` with `IONOOPT_BRDC` gives Galileo the GPS Klobuchar model.
#[test]
fn galileo_variance_uses_gps_klobuchar_as_rtklib_does() {
    let (store, mut inputs, _) = faulted_context();
    assert_eq!(inputs.galileo_nequick, None);
    let exact = exact_cases();
    let case = &exact["multi"][0];
    inputs.observations = case["observations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| Observation {
            satellite_id: row["id"].as_str().unwrap().parse().unwrap(),
            pseudorange_m: f64::from_bits(hex_bits(&row["pseudorange_m_bits"])),
        })
        .collect();
    let solution = sidereon_core::positioning::solve(&store, &inputs, false).unwrap();
    let expected: BTreeMap<_, _> = case["full_used"]
        .as_array()
        .unwrap()
        .iter()
        .map(|satellite| satellite.as_str().unwrap())
        .zip(
            case["full_pre_update_variances_bits"]
                .as_array()
                .unwrap()
                .iter()
                .map(hex_bits),
        )
        .collect();
    let mut galileo = 0;
    for (sat, &variance) in solution
        .used_sats
        .iter()
        .zip(&solution.pseudorange_variances_m2)
    {
        if sat.system == GnssSystem::Galileo {
            assert_eq!(
                variance.to_bits(),
                expected[sat.to_string().as_str()],
                "{sat}"
            );
            galileo += 1;
        }
    }
    assert_eq!(
        galileo,
        expected.keys().filter(|sat| sat.starts_with('E')).count()
    );
    assert!(galileo > 0);
}

/// Galileo FDE weights use the GPS Klobuchar delay, as RTKLIB `ionocorr` does.
#[test]
fn galileo_fde_variance_uses_gps_klobuchar() {
    let (store, mut inputs, _) = faulted_context();
    let exact = exact_cases();
    let case = &exact["multi"][0];
    inputs.observations = oracle_observations(case);
    assert_eq!(inputs.galileo_nequick, None);
    let result = fde_spp(&store, &inputs, true, &FdeSppOptions::default()).unwrap();
    assert_eq!(result.excluded, vec![case["excluded"].as_str().unwrap()]);
    let expected: BTreeMap<_, _> = case["used"]
        .as_array()
        .unwrap()
        .iter()
        .map(|sat| sat.as_str().unwrap())
        .zip(
            case["pre_update_variances_bits"]
                .as_array()
                .unwrap()
                .iter()
                .map(hex_bits),
        )
        .collect();
    assert_eq!(result.solution.used_sats.len(), expected.len());
    for (sat, &variance) in result
        .solution
        .used_sats
        .iter()
        .zip(&result.solution.pseudorange_variances_m2)
    {
        assert_eq!(
            variance.to_bits(),
            expected[sat.to_string().as_str()],
            "{sat}"
        );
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
fn spp_fde_uses_rtklib_and_netlib_with_their_respective_placement() {
    use sidereon_core::positioning::RinexSppSource;

    let (store, inputs, rtklib) = faulted_context();
    let options = FdeSppOptions::default();
    let native = fde_spp(&store, &inputs, true, &options).unwrap();
    assert_eq!(native.excluded, [rtklib["excluded"].as_str().unwrap()]);
    assert_eq!(
        native.solution.position.as_array().map(f64::to_bits),
        position(&rtklib["position_m"]).map(f64::to_bits)
    );

    let delegated = RinexSppSource::new(&store);
    let fit = fde_spp(&delegated, &inputs, true, &options).unwrap();
    let fixture = broadcast_oracle();
    let expected = &fixture["fde"]["multiconstellation_g05_fault"];
    assert_eq!(expected["status"], "accepted");
    assert_eq!(serde_json::json!(fit.excluded), expected["excluded"]);
    assert_eq!(fit.iterations, fit.excluded.len());
    assert_solution_bits(&fit.solution, &expected["solution"]);
    let used: Vec<_> = fit
        .solution
        .used_sats
        .iter()
        .map(ToString::to_string)
        .collect();
    assert_raim_bits(&fit.raim, &used, &expected["raim"]);
}

/// Galileo NeQuick-G is an explicit assembly option: the assembled inputs carry the
/// navigation header's `GAL` coefficients only when it is selected.
#[test]
fn rinex_assembly_carries_galileo_coefficients_only_for_nequick_g() {
    let (store, inputs, _) = edge_context();
    assert_eq!(inputs.galileo_nequick, None);
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let obs = ObservationFile::parse(
        &std::fs::read_to_string(
            manifest.join("tests/fixtures/obs/ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx"),
        )
        .unwrap(),
    )
    .unwrap();
    let options = RinexSppOptions::default_for(&obs)
        .unwrap()
        .with_galileo_ionosphere(GalileoIonosphereModel::NequickG);
    let nequick = spp_inputs_from_rinex_obs(&obs, &store, &options).unwrap()[0]
        .inputs
        .galileo_nequick
        .expect("NeQuick-G coefficients");
    let header = store.iono_corrections().galileo.expect("GAL coefficients");
    assert_eq!(nequick, header);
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
        // RTKLIB's `clean_tie` epoch gives G30 the observation and ephemerides of
        // G28, which carries 30 m, so it is solved as RTKLIB read it. The chi-square
        // test detects that fault, and the search excludes the candidate `raim_fde`
        // excludes.
        let altered = edge_navigation(&store, mode);
        let source = altered.as_ref().unwrap_or(&store);
        let inputs = if mode == "clean_tie" {
            let mut inputs = all.clone();
            inputs.observations = oracle_observations(case);
            inputs
        } else {
            edge_inputs(&all, case)
        };
        assert_eq!(inputs.observations.len(), expected_count, "{mode}");
        let result = fde_spp(source, &inputs, false, &FdeSppOptions::default());
        let result = result.unwrap_or_else(|error| panic!("{mode}: {error:?}"));
        validate_receiver_solution(&result.solution, Default::default()).unwrap();
        assert_eq!(case["full_estpos_stat"], 1, "{mode}: RTKLIB valsol");
        if mode == "clean_tie" {
            assert_eq!(result.excluded, [case["excluded"].as_str().unwrap()]);
            assert_eq!(
                result.solution.position.as_array().map(f64::to_bits),
                core::array::from_fn(|i| hex_bits(&case["position_m_bits"][i]))
            );
            assert_eq!(
                result.raim.test_statistic.to_bits(),
                hex_bits(&case["chi_square_bits"])
            );
        } else {
            assert_eq!(
                result.solution.position.as_array().map(f64::to_bits),
                position(&case["full_position_m"]).map(f64::to_bits),
                "{mode}"
            );
            assert!(result.excluded.is_empty(), "{mode}: public FDE exclusion");
        }
    }
}

#[test]
fn public_spp_fde_recovers_when_full_fit_fails_validation() {
    let (store, inputs, case) = faulted_context();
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
    assert!(rms > options.validation.max_converged_residual_rms_m);
    options.fde.max_exclusions = 1;
    let result = fde_spp(&store, &inputs, false, &options).unwrap();
    assert_eq!(result.excluded, [case["excluded"].as_str().unwrap()]);
    assert_eq!(
        result.solution.position.as_array().map(f64::to_bits),
        position(&case["position_m"]).map(f64::to_bits)
    );
}

#[test]
fn public_spp_fde_recovers_when_estpos_loses_satellites_after_an_update() {
    let (store, mut inputs, oracle) = edge_context();
    let case = oracle["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["mode"] == "iteration_row_loss")
        .unwrap();
    assert_eq!(
        case["faults"][0],
        serde_json::json!({"sat": "G05", "bias_m": 18000000})
    );
    assert_eq!(case["full_estpos_stat"], 0);
    assert!(case["full_message"]
        .as_str()
        .unwrap()
        .starts_with("lack of valid sats"));
    assert_eq!(case["pntpos_stat"], 1);
    inputs.observations = oracle_observations(case);
    assert_eq!(inputs.observations.len(), 12);

    let reference =
        exact_case_solve(&store, &inputs, case, RtklibFaultExclusion::OnFailure).unwrap();
    assert_exact_solution(&reference, case, false);
    assert_eq!(reference.used_satellites.len(), 8);

    let mut options = FdeSppOptions::default();
    options.fde.max_exclusions = 0;
    for (initial_guess, expected_used) in [
        (inputs.initial_guess, 3),
        ([40_000_000.0, 0.0, 0.0, 0.0], 0),
    ] {
        inputs.initial_guess = initial_guess;
        assert!(matches!(
            fde_spp(&store, &inputs, false, &options),
            Err(FdeError::Solve(FdeSppError::Spp(
                SppError::TooFewSatellites { used, required: 4 }
            ))) if used == expected_used
        ));
        let result = fde_spp(&store, &inputs, false, &FdeSppOptions::default())
            .unwrap_or_else(|error| panic!("initial guess {initial_guess:?}: {error:?}"));
        assert_eq!(result.excluded, ["G05"]);
        assert_eq!(result.solution.used_sats, reference.used_satellites);
        assert_eq!(
            result.solution.position.as_array().map(f64::to_bits),
            reference.position_m.map(f64::to_bits)
        );
        assert_eq!(
            result.raim.test_statistic.to_bits(),
            hex_bits(&case["chi_square_bits"])
        );
    }
}

fn assert_fractional_broadcast_fde(faulted: bool) {
    use sidereon_core::astro::time::{day_of_year, j2000_seconds, second_of_day};

    let (store, mut inputs, oracle) = edge_context();
    let case = &oracle["fractional_gps"][usize::from(faulted)];
    assert_eq!(case["epoch"], serde_json::json!([2020, 6, 25, 0, 0, 30.1]));
    inputs.t_rx_j2000_s = j2000_seconds(2020, 6, 25, 0, 0, 30.1);
    inputs.t_rx_second_of_day_s = second_of_day(0, 0, 30.1);
    inputs.day_of_year = day_of_year(2020, 6, 25, 0, 0, 30.1);
    inputs.observations = oracle_observations(case);

    // The edited epoch label raises residuals even with the original codes.
    // Detect the added 1,000 m fault and accept the unmodified codes.
    let mut options = FdeSppOptions::default();
    options.fde.raim.p_fa = 1.0e-150;
    let result = fde_spp(&store, &inputs, false, &options).unwrap();
    let prefix = if faulted { "" } else { "full_" };
    let field = |name: &str| &case[format!("{prefix}{name}")];
    let expected_position = std::array::from_fn(|i| hex_bits(&field("position_m_bits")[i]));
    let expected_clock = hex_bits(field("clock_s_bits"));
    assert_eq!(
        (
            result.solution.position.as_array().map(f64::to_bits),
            result.solution.rx_clock_s.to_bits(),
        ),
        (expected_position, expected_clock)
    );
    let used: Vec<_> = field("used")
        .as_array()
        .unwrap()
        .iter()
        .map(|sat| sat.as_str().unwrap().parse().unwrap())
        .collect();
    assert_eq!(result.solution.used_sats, used);
    if faulted {
        assert_eq!(case["excluded"], "G09");
        assert_eq!(result.excluded, ["G09"]);
    } else {
        assert!(result.excluded.is_empty());
    }
}

#[test]
fn public_spp_fde_full_fit_uses_fractional_gpst() {
    assert_fractional_broadcast_fde(false);
}

#[test]
fn public_spp_fde_exclusion_uses_fractional_gpst() {
    assert_fractional_broadcast_fde(true);
}

#[test]
fn public_spp_fde_screens_the_lowest_rms_candidate() {
    use sidereon_core::quality::validate_receiver_solution;
    let (store, template, _) = edge_context();
    let exact = exact_cases();
    let case = &exact["multi"][0];
    let mut inputs = template.clone();
    inputs.observations = oracle_observations(case);
    // RTKLIB's candidates by RMS, an equal RMS going to the later candidate.
    let mut ranked: Vec<(usize, &Value)> = case["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .filter(|(_, candidate)| {
            candidate["status"] == "solved" && candidate["nvsat"].as_u64().unwrap() >= 5
        })
        .collect();
    let rms = |candidate: &Value| f64::from_bits(hex_bits(&candidate["rms_m_bits"]));
    ranked.sort_by(|(i, a), (j, b)| rms(a).total_cmp(&rms(b)).then(j.cmp(i)));
    assert_eq!(ranked[0].1["sat"], case["excluded"]);

    let mut options = FdeSppOptions::default();
    options.validation.max_pdop = Some(1.03);
    let Err(FdeError::FaultUnresolved(result)) = fde_spp(&store, &inputs, false, &options) else {
        panic!("expected the remaining fault to exhaust the exclusion budget");
    };
    assert_eq!(result.reason, FdeUnresolvedReason::ExclusionBudgetExhausted);
    assert_eq!(result.excluded.len(), 1);
    let rank = ranked
        .iter()
        .position(|(_, candidate)| candidate["sat"] == result.excluded[0].as_str())
        .unwrap();
    assert!(rank > 0);
    let chosen = ranked[rank].1;
    assert_eq!(
        result.solution.position.as_array().map(f64::to_bits),
        core::array::from_fn(|i| hex_bits(&chosen["position_m_bits"][i]))
    );
    assert_eq!(
        result.raim.test_statistic.to_bits(),
        hex_bits(&chosen["chi_square_bits"])
    );
    assert!(result.raim.fault_detected);
    // Each candidate RTKLIB ranks ahead of it fails the screen.
    for (_, candidate) in &ranked[..rank] {
        let left_out: GnssSatelliteId = candidate["sat"].as_str().unwrap().parse().unwrap();
        let mut subset = inputs.clone();
        subset.observations.retain(|ob| ob.satellite_id != left_out);
        let start: [f64; 3] =
            core::array::from_fn(|i| f64::from_bits(hex_bits(&candidate["position_m_bits"][i])));
        subset.initial_guess[..3].copy_from_slice(&start);
        let solution = sidereon_core::positioning::solve(&store, &subset, false).unwrap();
        assert!(
            matches!(
                validate_receiver_solution(&solution, options.validation),
                Err(SolutionValidationError::DegenerateGeometryPdop(_))
            ),
            "{left_out}"
        );
    }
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
fn default_broadcast_solves_reject_rtklib_gdop_failure() {
    use sidereon_core::positioning::{
        solve, solve_static, StaticEpoch, StaticSolveError, StaticSolveOptions,
    };

    let (store, all, oracle) = edge_context();
    let case = oracle["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["mode"] == "gdop_failure")
        .unwrap();
    assert_eq!(case["pntpos_stat"], 0);
    assert!(case["full_message"]
        .as_str()
        .unwrap()
        .starts_with("gdop error"));
    let inputs = edge_inputs(&all, case);
    let single_point = solve(&store, &inputs, false);
    let options = StaticSolveOptions::from_solve_inputs(&inputs, false);
    let epoch = StaticEpoch::from_solve_inputs(inputs);
    let single_epoch = solve_static(&store, &[epoch], options);

    assert!(
        matches!(single_point, Err(SppError::Singular(_)))
            && matches!(single_epoch, Err(StaticSolveError::Singular(_))),
        "single-point GDOP: {:?}, single-epoch GDOP: {:?}",
        single_point.map(|solution| solution.rtklib_single_clock_dop.unwrap().gdop),
        single_epoch.map(|solution| solution.geometry_quality.gdop),
    );
}

#[test]
fn public_spp_validation_matches_rtklib_gdop_failure() {
    use sidereon_core::estimation::recipe::SolverRecipe;
    use sidereon_core::positioning::solve_with_solver;
    use sidereon_core::quality::validate_receiver_solution;
    let (store, all, oracle) = edge_context();
    let case = oracle["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["mode"] == "gdop_failure")
        .unwrap();
    assert_eq!(case["full_estpos_stat"], 0);
    let inputs = edge_inputs(&all, case);
    assert!(matches!(
        fde_spp(&store, &inputs, false, &FdeSppOptions::default()),
        Err(FdeError::Solve(FdeSppError::Spp(SppError::Singular(_))))
    ));
    let mut solution = solve_with_solver(
        &store,
        &inputs,
        false,
        SolverRecipe::ScipyHostLapackReference,
    )
    .unwrap();
    assert_solution_bits(
        &solution,
        &broadcast_oracle()["fde"]["gdop_failure"]["solution"],
    );
    let mut validation = sidereon_core::quality::SolutionValidationOptions::default();
    assert!(validate_receiver_solution(&solution, validation).is_ok());
    validation.max_gdop = Some(30.0);
    assert!(matches!(
        validate_receiver_solution(&solution, validation),
        Err(sidereon_core::quality::SolutionValidationError::DegenerateGeometryGdop(value))
            if value > 30.0
    ));
    solution.rtklib_single_clock_dop = None;
    assert!(matches!(
        validate_receiver_solution(&solution, validation),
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
    let rtklib_excluded = case["excluded"].as_str().unwrap();
    assert!(result.excluded.is_empty());
    // The NaN prevents RTKLIB's full solve and `raim_fde` removes it, starting from
    // the geocentre; the default rejects it first and solves the rest from the
    // approximate position, as RTKLIB `estpos` does over the valid observations.
    assert_eq!(case["valid_estpos_stat"], 1);
    assert_eq!(
        result.solution.position.as_array().map(f64::to_bits),
        core::array::from_fn(|i| hex_bits(&case["valid_position_m_bits"][i]))
    );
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
        assert_eq!(case["valid_estpos_stat"], 1, "{mode}");
        assert_eq!(
            result.solution.position.as_array().map(f64::to_bits),
            core::array::from_fn(|i| hex_bits(&case["valid_position_m_bits"][i])),
            "{mode}: RTKLIB estpos over the valid observations"
        );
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
    }
}

#[test]
fn generic_fde_applies_the_cap_to_postfit_residuals() {
    let (store, inputs, _) = faulted_context();
    // The G05 exclusion gives 0.5843328444 m after the update and
    // 0.5843332892 m before it. Only the post-fit RMS meets the cap.
    let mut options = FdeOptions::default();
    options.max_exclusion_rms_m = 0.5843330668;
    let result = fde(&inputs.observations, &options, |subset| {
        let mut next = inputs.clone();
        next.observations = subset.to_vec();
        sidereon_core::positioning::solve(&store, &next, false).map_err(|_| Failed)
    })
    .unwrap();
    assert_eq!(result.excluded, ["G05"]);

    let spp_options = FdeSppOptions::new(options, Default::default());
    let Err(FdeError::FaultUnresolved(result)) = fde_spp(&store, &inputs, false, &spp_options)
    else {
        panic!("the broadcast pre-update RMS exceeds the cap");
    };
    assert_eq!(result.reason, FdeUnresolvedReason::NoAdmissibleExclusion);
}

#[test]
fn public_spp_fde_keeps_raim_fde_candidates_without_redundancy() {
    let (store, template, oracle) = edge_context();
    let case = oracle["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["mode"] == "single_fault")
        .unwrap();
    assert_eq!(case["faults"][0]["sat"], "G13");
    let candidates = case["candidates"].as_array().unwrap();
    assert_eq!(candidates.len(), 6);
    assert!(candidates
        .iter()
        .all(|candidate| candidate["status"] == "solved" && candidate["nvsat"] == 5));
    let mut inputs = template.clone();
    inputs.observations = oracle_observations(case);

    let full = sidereon_core::positioning::solve(&store, &inputs, false).unwrap();
    assert_eq!(
        full.position.as_array().map(f64::to_bits),
        core::array::from_fn(|i| hex_bits(&case["full_position_m_bits"][i]))
    );
    let raim = sidereon_core::quality::raim_for_solution(&full, &RaimOptions::default()).unwrap();
    assert_eq!(raim.dof, 1);
    assert_eq!(
        raim.test_statistic.to_bits(),
        hex_bits(&case["full_chi_square_bits"])
    );
    assert!(raim.fault_detected);

    assert_eq!(case["excluded"], "G09");
    let mut one_solve = RobustConfig::default();
    one_solve.max_outer = 1;
    for robust in [None, Some(one_solve)] {
        inputs.robust = robust;
        let result = fde_spp(&store, &inputs, false, &FdeSppOptions::default())
            .unwrap_or_else(|error| panic!("robust config {robust:?}: {error:?}"));
        assert_eq!(result.excluded, ["G09"]);
        assert_eq!(
            result.solution.position.as_array().map(f64::to_bits),
            core::array::from_fn(|i| hex_bits(&case["position_m_bits"][i]))
        );
        assert_eq!(result.solution.used_sats.len(), 5);
        assert!(!result.raim.testable);
    }
}

#[test]
fn public_spp_fde_zero_code_cannot_spend_the_exclusion() {
    let (store, mut inputs, oracle) = edge_context();
    let case = oracle["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["mode"] == "single_fault")
        .unwrap();
    inputs.observations = oracle_observations(case);
    let g09 = "G09".parse().unwrap();
    inputs
        .observations
        .iter_mut()
        .find(|row| row.satellite_id == g09)
        .unwrap()
        .pseudorange_m = 0.0;
    inputs.initial_guess = [40_000_000.0, 0.0, 0.0, 0.0];
    assert!(matches!(
        fde_spp(&store, &inputs, false, &FdeSppOptions::default()),
        Err(FdeError::Solve(FdeSppError::Spp(
            SppError::TooFewSatellites {
                used: 0,
                required: 4
            }
        )))
    ));
}

#[test]
fn public_spp_fde_caps_broadcast_rows_in_input_order() {
    let (mut store, mut inputs, oracle) = edge_context();
    let case = oracle["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["mode"] == "iteration_row_loss")
        .unwrap();
    store.retain(|record| record.satellite_id.system == GnssSystem::Gps);
    let mut rows = oracle_observations(case);
    let g05 = "G05".parse().unwrap();
    let fault = rows.remove(rows.iter().position(|row| row.satellite_id == g05).unwrap());
    let options = FdeSppOptions::default();
    inputs.observations = rows;
    let clean = fde_spp(&store, &inputs, false, &options).unwrap();
    assert!(clean.excluded.is_empty());

    let padding_count = (96 - inputs.observations.len()) as u8;
    inputs
        .observations
        .extend((1..=padding_count).map(|prn| Observation {
            satellite_id: GnssSatelliteId::new(GnssSystem::Navic, prn).unwrap(),
            pseudorange_m: 23_000_000.0,
        }));
    inputs.observations.push(fault);
    let overflow = fde_spp(&store, &inputs, false, &options).unwrap();
    assert!(overflow.excluded.is_empty());
    assert_eq!(overflow.solution.used_sats, clean.solution.used_sats);
    assert_eq!(
        overflow.solution.position.as_array().map(f64::to_bits),
        clean.solution.position.as_array().map(f64::to_bits)
    );
    assert_eq!(
        overflow.raim.test_statistic.to_bits(),
        clean.raim.test_statistic.to_bits()
    );

    inputs.observations.swap(95, 96);
    let at_limit = fde_spp(&store, &inputs, false, &options).unwrap();
    assert_eq!(at_limit.excluded, ["G05"]);
    assert_eq!(
        at_limit.solution.position.as_array().map(f64::to_bits),
        core::array::from_fn(|i| hex_bits(&case["position_m_bits"][i]))
    );
}
