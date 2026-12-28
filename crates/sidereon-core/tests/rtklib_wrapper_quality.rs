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
use sidereon_core::ephemeris::{BroadcastEphemeris, BroadcastSelectionPolicy};
use sidereon_core::positioning::{
    solve_rtklib, spp_inputs_from_rinex_obs, Corrections, GalileoIonosphereModel,
    GalileoNequickCoeffs, Observation, RinexSppOptions, RobustConfig, RtklibFaultExclusion,
    RtklibSppError, RtklibSppOptions, RtklibSppSolution, SolveInputs, SppError, TroposphereModel,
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
    use sha2::{Digest, Sha256};

    let provenance = &document["provenance"];
    assert_eq!(
        provenance["commit"],
        "75a2e56275485b21a67bd35bc94bbeb8936e1a74"
    );
    assert_eq!(provenance["portable_libm_version"], "0.2.16");
    let flags = provenance[flags_key].as_str().unwrap();
    assert_eq!(
        flags,
        "-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -w -I$RTKLIB_SRC \
         -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3 \
         -D_DARWIN_C_SOURCE -include portable-math/math.h"
    );
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let oracle_bytes =
        std::fs::read(manifest.join("fixtures-generators/rtklib_spp_oracle/rtklib_spp_oracle.c"))
            .unwrap();
    assert_eq!(
        provenance["generator_sha256"].as_str(),
        Some(format!("{:x}", Sha256::digest(&oracle_bytes)).as_str())
    );
    if let Some(selector_sha) = provenance["selector_sha256"].as_str() {
        let selector_bytes = std::fs::read(
            manifest.join("fixtures-generators/rtklib_spp_oracle/select_quality_cases.py"),
        )
        .unwrap();
        assert_eq!(
            selector_sha,
            format!("{:x}", Sha256::digest(&selector_bytes))
        );
    }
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
    let mut store = BroadcastEphemeris::from_nav(
        &std::fs::read_to_string(
            manifest.join("tests/fixtures/nav/ESBC00DNK_R_20201770000_01D_MN.rnx"),
        )
        .unwrap(),
    )
    .unwrap();
    store.set_selection_policy(BroadcastSelectionPolicy::RtklibNearestReference);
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
        .with_galileo_ionosphere(GalileoIonosphereModel::GpsKlobuchar)
        .with_troposphere_model(TroposphereModel::Rtklib)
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
    let nearest = BroadcastSelectionPolicy::RtklibNearestReference;
    let latest = BroadcastSelectionPolicy::LatestUsable;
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
        // The latest usable record is the healthy one whichever message is preferred.
        for (policy, preference, expected) in [
            (nearest, NavMessagePreference::PreferLegacy, 1),
            (nearest, NavMessagePreference::PreferModern, 0),
            (latest, NavMessagePreference::PreferLegacy, 1),
            (latest, NavMessagePreference::PreferModern, 1),
        ] {
            store.set_selection_policy(policy);
            store.set_message_preference(preference);
            let result = sidereon_core::positioning::solve(&store, &inputs, false);
            assert!(
                matches!(result, Err(SppError::TooFewSatellites { used, .. }) if used == expected),
                "{policy:?} {preference:?} {result:?}"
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
fn declared_broadcast_source_spp_and_static_regression() {
    use sidereon_core::astro::math::least_squares::TrustRegionSubproblem;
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
    let mut options = StaticSolveOptions::from_solve_inputs(&inputs, false);
    options.subproblem = TrustRegionSubproblem::SciPy;
    let epoch = StaticEpoch::from_solve_inputs(inputs);
    let static_solution = solve_static(&source, &[epoch], options).unwrap();

    // Regression lock for placement through the declared source's clock queries.
    assert_eq!(
        solution.position.as_array().map(f64::to_bits),
        [0x414b544b806f7b81, 0x412040dbce457b3c, 0x4153f61d01784904]
    );
    assert_eq!(
        static_solution.position.as_array().map(f64::to_bits),
        expected_position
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
    assert_eq!(
        inputs.galileo_nequick,
        Some(GalileoNequickCoeffs::USE_GPS_KLOBUCHAR)
    );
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
    assert_eq!(
        inputs.galileo_nequick,
        Some(GalileoNequickCoeffs::USE_GPS_KLOBUCHAR)
    );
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

/// The assembled inputs carry the navigation header's `GAL` coefficients by default and
/// with NeQuick-G selected, and the statement of the GPS set when that is selected.
#[test]
fn rinex_assembly_carries_the_galileo_model_of_its_options() {
    let (store, inputs, _) = edge_context();
    assert_eq!(
        inputs.galileo_nequick,
        Some(GalileoNequickCoeffs::USE_GPS_KLOBUCHAR)
    );
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let obs = ObservationFile::parse(
        &std::fs::read_to_string(
            manifest.join("tests/fixtures/obs/ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx"),
        )
        .unwrap(),
    )
    .unwrap();
    let header = store.iono_corrections().galileo.expect("GAL coefficients");
    let default = RinexSppOptions::default_for(&obs).unwrap();
    let nequick = default
        .clone()
        .with_galileo_ionosphere(GalileoIonosphereModel::NequickG);
    for options in [default, nequick] {
        let epochs = spp_inputs_from_rinex_obs(&obs, &store, &options).unwrap();
        assert_eq!(epochs[0].inputs.galileo_nequick, Some(header));
    }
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
    let mut store = BroadcastEphemeris::new(records).unwrap();
    store.set_selection_policy(BroadcastSelectionPolicy::RtklibNearestReference);
    Some(store)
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
const PRECISE_ORACLE: &str = include_str!("fixtures/rtk/rtklib_spp_precise_bits.json");
const PRECISE_PRODUCT: &[u8] = include_bytes!("fixtures/sp3/made_up_day_20201770000_01D_05M.sp3");

/// The committed product with `text` written from column `start` (counted from zero)
/// of the `record` line in the block whose epoch line starts with `epoch`, as
/// `generate_quality_bits.sh precise` edits its copies.
fn edited_precise_product(epoch: &str, record: &str, start: usize, text: &str) -> Vec<u8> {
    edit_precise_product(PRECISE_PRODUCT, epoch, record, start, text)
}

fn edit_precise_product(
    source: &[u8],
    epoch: &str,
    record: &str,
    start: usize,
    text: &str,
) -> Vec<u8> {
    let source = std::str::from_utf8(source).unwrap();
    let mut block = false;
    let mut edited = 0;
    let lines: Vec<String> = source
        .split('\n')
        .map(|line| {
            if line.starts_with('*') {
                block = line.starts_with(epoch);
                line.to_owned()
            } else if block && line.starts_with(record) {
                edited += 1;
                let tail = line.get(start + text.len()..).unwrap_or_default();
                format!("{}{text}{tail}", &line[..start])
            } else {
                line.to_owned()
            }
        })
        .collect();
    assert_eq!(edited, 1);
    lines.join("\n").into_bytes()
}

/// The first four ESBC epochs as `generate_quality_bits.sh precise` solves them,
/// assembled through `assembly`, after checking the oracle's provenance. `first_row`
/// is how the oracle treated the epoch's first GPS row: `keep`, `zero` (a zero
/// pseudorange in its place) or `drop`.
fn precise_epochs(
    assembly: &sidereon_core::positioning::RinexSppSource<'_, sidereon_core::ephemeris::Sp3>,
    first_row: &str,
) -> Vec<sidereon_core::positioning::ExactSolveInputs> {
    precise_epochs_from_rinex(assembly, first_row, PRECISE_OBSERVATIONS)
}

const PRECISE_OBSERVATIONS: &str =
    include_str!("fixtures/obs/ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx");

fn precise_epochs_from_rinex(
    assembly: &sidereon_core::positioning::RinexSppSource<'_, sidereon_core::ephemeris::Sp3>,
    first_row: &str,
    rinex: &str,
) -> Vec<sidereon_core::positioning::ExactSolveInputs> {
    let oracle: Value = serde_json::from_str(PRECISE_ORACLE).unwrap();
    let provenance = &oracle["provenance"];
    assert_eq!(
        provenance["rtklib"],
        "75a2e56275485b21a67bd35bc94bbeb8936e1a74"
    );
    assert_eq!(provenance["portable_libm_version"], "0.2.16");
    let flags = provenance["compiler_flags"].as_str().unwrap();
    assert!(flags.contains("-ffp-contract=off"));
    assert!(flags.contains("-include portable-math/math.h"));
    let obs = ObservationFile::parse(rinex).unwrap();
    let seed = core::array::from_fn(|i| {
        if i == 3 {
            0.0
        } else {
            f64::from_bits(hex_bits(&oracle["position_seed_m"][i]))
        }
    });
    let options = RinexSppOptions::new(SignalPolicy {
        codes: [(GnssSystem::Gps, vec!["C1C".to_owned()])].into(),
    })
    .with_corrections(Corrections {
        ionosphere: false,
        troposphere: true,
    })
    .with_troposphere_model(TroposphereModel::Rtklib)
    .with_initial_guess(seed);
    let assembled = spp_inputs_from_rinex_obs(&obs, assembly, &options).unwrap();
    assembled
        .into_iter()
        .take(4)
        .map(|assembled| {
            let mut exact = assembled.exact_solve_inputs().unwrap();
            let observations = &mut exact.inputs.observations;
            let first = (0..observations.len())
                .min_by_key(|&i| observations[i].satellite_id)
                .unwrap();
            match first_row {
                "keep" => {}
                "zero" => observations[first].pseudorange_m = 0.0,
                "drop" => {
                    observations.remove(first);
                }
                other => panic!("unknown first-row treatment {other}"),
            }
            exact
        })
        .collect()
}

/// Each epoch reproduces `pntpos` with `EPHOPT_PREC` through both entry points.
fn assert_precise_cases<E: sidereon_core::positioning::EphemerisSource>(
    assembly: &sidereon_core::positioning::RinexSppSource<'_, sidereon_core::ephemeris::Sp3>,
    source: &E,
    cases: &Value,
    first_row: &str,
) {
    use sidereon_core::positioning::{solve, solve_with_exact_epoch};
    let epochs = precise_epochs(assembly, first_row);
    let cases = cases.as_array().unwrap();
    assert_eq!(cases.len(), 4);
    assert_eq!(epochs.len(), 4);
    for (exact, case) in epochs.iter().zip(cases) {
        let result = fde_spp(source, &exact.inputs, false, &FdeSppOptions::default()).unwrap();
        assert!(result.excluded.is_empty());
        for (solution, path) in [
            (solve(source, &exact.inputs, false).unwrap(), "solve"),
            (
                solve_with_exact_epoch(source, exact, false).unwrap(),
                "solve_with_exact_epoch",
            ),
            (result.solution, "fde_spp"),
        ] {
            let label = format!("{path} {first_row} {}", case["epoch"]);
            assert_precise_solution(&solution, case, &label);
        }
    }
}

fn assert_precise_solution(
    solution: &sidereon_core::positioning::ReceiverSolution,
    case: &Value,
    label: &str,
) {
    assert_eq!(
        solution.position.as_array().map(f64::to_bits),
        core::array::from_fn(|i| hex_bits(&case["position_m_bits"][i])),
        "{label}"
    );
    if let Some(variances) = case["variance_m2_bits"].as_array() {
        assert_eq!(
            solution
                .pseudorange_variances_m2
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            variances.iter().map(hex_bits).collect::<Vec<_>>(),
            "{label}"
        );
    }
    assert_eq!(
        solution.rx_clock_s.to_bits(),
        hex_bits(&case["clock_s_bits"]),
        "{label}"
    );
    assert_eq!(
        serde_json::json!(solution
            .used_sats
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()),
        case["used"],
        "{label}"
    );
}
#[test]
fn cached_sp3_spp_matches_rtklib_with_and_without_product_clocks() {
    use sidereon_core::ephemeris::{
        MmapPreciseEphemerisInterpolant, PreciseEphemerisInterpolant, Sp3,
    };
    use sidereon_core::positioning::RinexSppSource;
    let (broadcast, _, _) = edge_context();
    let oracle: Value = serde_json::from_str(PRECISE_ORACLE).unwrap();
    for (bytes, cases) in [
        (PRECISE_PRODUCT, &oracle["cases"]),
        (
            &clock_missing_product(),
            &oracle["product_clock_missing"]["first_row"]["keep"],
        ),
    ] {
        let product = Sp3::parse(bytes).unwrap();
        let assembly = RinexSppSource::with_broadcast_context(&product, &broadcast);
        let memory = PreciseEphemerisInterpolant::from_sp3(&product);
        let mapped =
            MmapPreciseEphemerisInterpolant::from_vec(memory.to_mmap_store_bytes().unwrap())
                .unwrap();
        assert_precise_cases(
            &assembly,
            &RinexSppSource::with_broadcast_context(&memory, &broadcast),
            cases,
            "keep",
        );
        assert_precise_cases(
            &assembly,
            &RinexSppSource::with_broadcast_context(&mapped, &broadcast),
            cases,
            "keep",
        );
    }
}

#[test]
fn invalid_codes_cannot_move_the_fallback_variance() {
    use sidereon_core::ephemeris::Sp3;
    use sidereon_core::positioning::{solve, RinexSppSource};
    let (broadcast, _, _) = edge_context();
    let product = Sp3::parse(&clock_missing_product()).unwrap();
    let source = RinexSppSource::with_broadcast_context(&product, &broadcast);
    let oracle: Value = serde_json::from_str(PRECISE_ORACLE).unwrap();
    let case = &oracle["product_clock_missing"]["first_row"]["drop"][1];
    let expected = core::array::from_fn(|i| hex_bits(&case["position_m_bits"][i]));
    let base = precise_epochs(&source, "drop").remove(1).inputs;
    for (token, code) in [
        ("G05", 0.0),
        ("G05", f64::NAN),
        ("G01", -1.0),
        ("G01", f64::INFINITY),
    ] {
        let mut inputs = base.clone();
        inputs.observations.push(Observation {
            satellite_id: token.parse().unwrap(),
            pseudorange_m: code,
        });
        for _ in 0..2 {
            inputs.observations.reverse();
            for solution in [
                solve(&source, &inputs, false).unwrap(),
                fde_spp(&source, &inputs, false, &FdeSppOptions::default())
                    .unwrap()
                    .solution,
            ] {
                assert_eq!(
                    solution.position.as_array().map(f64::to_bits),
                    expected,
                    "{token} {code}"
                );
                assert_eq!(
                    solution.rx_clock_s.to_bits(),
                    hex_bits(&case["clock_s_bits"])
                );
            }
        }
    }
}

#[test]
fn precise_spp_matches_rtklib_pntpos() {
    use sidereon_core::ephemeris::Sp3;
    use sidereon_core::positioning::RinexSppSource;
    let (broadcast, _, _) = edge_context();
    let product = Sp3::parse(PRECISE_PRODUCT).unwrap();
    let source = RinexSppSource::with_broadcast_context(&product, &broadcast);
    let oracle: Value = serde_json::from_str(PRECISE_ORACLE).unwrap();
    assert_precise_cases(&source, &source, &oracle["cases"], "keep");
}

/// Where the product states no clock at either end of the interval, `pephpos` gives
/// `dts = 0` and `satposs` takes the broadcast clock, with the orbit variance twice
/// over and 900 m² on the epoch's first row. G07's clock at 00:05:00 is stated as not
/// known, so the epochs from 00:00:30 interpolate towards it; the 00:00:00 epoch
/// transmits before the product's first epoch and holds its clock.
#[test]
fn precise_spp_takes_the_broadcast_clock_where_the_product_has_none() {
    use sidereon_core::ephemeris::Sp3;
    use sidereon_core::positioning::RinexSppSource;
    let (broadcast, _, _) = edge_context();
    let oracle: Value = serde_json::from_str(PRECISE_ORACLE).unwrap();
    let missing = &oracle["product_clock_missing"];
    assert_eq!(missing["edit"]["satellite"], "G07");
    let product = Sp3::parse(PRECISE_PRODUCT).unwrap();
    let edited = Sp3::parse(&clock_missing_product()).unwrap();
    let assembly = RinexSppSource::with_broadcast_context(&product, &broadcast);
    let source = RinexSppSource::with_broadcast_context(&edited, &broadcast);
    for first_row in ["keep", "zero", "drop"] {
        assert_precise_cases(
            &assembly,
            &source,
            &missing["first_row"][first_row],
            first_row,
        );
    }
}

/// The committed product with G07's clock at 00:05:00 stated as not known
/// (`999999.999999`, columns 47-60).
fn clock_missing_product() -> Vec<u8> {
    edited_precise_product(
        "*  2020  6 25  0  5  0.00000000",
        "PG07",
        46,
        " 999999.999999",
    )
}

/// Epochs of the made-up day expressed in the labelled time system at the same instants.
fn shifted_product(bytes: &[u8], label: &str, offset_s: i32) -> Vec<u8> {
    let mut product = time_system_header(bytes, label);
    let mut index = 0;
    for line in product.split_mut(|&byte| byte == b'\n') {
        if line.starts_with(b"#dP") || line.starts_with(b"*  ") {
            let elapsed: i32 = index * 300 + offset_s;
            let day = 25 + elapsed.div_euclid(86_400);
            let sod = elapsed.rem_euclid(86_400);
            let stamp = format!(
                "2020  6 {day:2} {:2} {:2} {:2}",
                sod / 3_600,
                sod / 60 % 60,
                sod % 60,
            );
            line[3..3 + stamp.len()].copy_from_slice(stamp.as_bytes());
            if line.starts_with(b"*  ") {
                index += 1;
            }
        }
    }
    assert_eq!(index, 289);
    product
}

#[test]
fn precise_spp_uses_the_same_instant_across_time_scales() {
    use sidereon_core::astro::time::ExactEpoch;
    use sidereon_core::ephemeris::Sp3;
    use sidereon_core::positioning::{solve, solve_with_exact_epoch, RinexSppSource};

    let (broadcast, _, _) = edge_context();
    let oracle: Value = serde_json::from_str(PRECISE_ORACLE).unwrap();
    for (bytes, gps_cases, edited) in [
        (PRECISE_PRODUCT, &oracle["cases"], false),
        (
            &clock_missing_product(),
            &oracle["product_clock_missing"]["first_row"]["keep"],
            true,
        ),
    ] {
        for (label, offset) in [
            ("UTC", -18),
            ("GAL", 0),
            ("QZS", 0),
            ("IRN", 0),
            ("BDT", -14),
            ("TAI", 19),
            ("GLO", 10_800 - 18),
        ] {
            // For BDT, TAI and GLO the reference is the same product in GPST.
            let field = format!("{}_product", label.to_ascii_lowercase());
            let cases = oracle.get(&field).map_or(gps_cases, |product| {
                &product[if edited { "clock_missing" } else { "cases" }]
            });
            let product = Sp3::parse(&shifted_product(bytes, label, offset)).unwrap();
            let source = RinexSppSource::with_broadcast_context(&product, &broadcast);
            assert_precise_cases(&source, &source, cases, "keep");
            if offset != 0 {
                for (mut exact, case) in precise_epochs(&source, "keep")
                    .into_iter()
                    .zip(cases.as_array().unwrap())
                {
                    exact.inputs.t_rx_j2000_s -= f64::from(offset);
                    exact.receive_epoch =
                        ExactEpoch::new(exact.inputs.t_rx_j2000_s as i64, 0).unwrap();
                    let label = format!("GPST receive label for {label}, missing clock {edited}");
                    assert_precise_solution(
                        &solve(&source, &exact.inputs, false).unwrap(),
                        case,
                        &label,
                    );
                    assert_precise_solution(
                        &solve_with_exact_epoch(&source, &exact, false).unwrap(),
                        case,
                        &label,
                    );
                }
            }
        }
    }
}

#[test]
fn precise_spp_preserves_binary_receive_fraction_for_utc_product() {
    use sidereon_core::ephemeris::Sp3;
    use sidereon_core::positioning::{solve, RinexSppSource};

    let (broadcast, _, _) = edge_context();
    let oracle: Value = serde_json::from_str(PRECISE_ORACLE).unwrap();
    let gps = Sp3::parse(PRECISE_PRODUCT).unwrap();
    let utc = Sp3::parse(&shifted_product(PRECISE_PRODUCT, "UTC", -18)).unwrap();
    let rinex = PRECISE_OBSERVATIONS.replacen(
        "> 2020 06 25 00 00 30.0000000 ",
        "> 2020 06 25 00 00 30.1000000 ",
        1,
    );
    let case = &oracle["binary_receive_epoch"]["case"];
    for (product, label, offset) in [(&gps, "GPS", 0.0), (&utc, "UTC", 18.0)] {
        let source = RinexSppSource::with_broadcast_context(product, &broadcast);
        let inputs = precise_epochs_from_rinex(&source, "keep", &rinex)
            .remove(1)
            .inputs;
        assert_precise_solution(&solve(&source, &inputs, false).unwrap(), case, label);
        let mut gpst_label = inputs.clone();
        gpst_label.t_rx_j2000_s += offset;
        assert_precise_solution(&solve(&source, &gpst_label, false).unwrap(), case, label);
    }
}

#[test]
fn precise_spp_places_tt_and_gpst_rinex_at_the_same_instant() {
    use sidereon_core::astro::time::TimeScale;
    use sidereon_core::ephemeris::Sp3;
    use sidereon_core::positioning::{
        solve_spp_from_rinex_obs, solve_spp_from_rinex_obs_exact, RinexSppSource, SolvePolicy,
    };

    let (broadcast, _, _) = edge_context();
    let product = Sp3::parse(PRECISE_PRODUCT).unwrap();
    let source = RinexSppSource::with_broadcast_context(&product, &broadcast);
    let mut gps = ObservationFile::parse(PRECISE_OBSERVATIONS).unwrap();
    gps.epochs = vec![gps.epochs[1].clone()];
    let gps_label = gps.epochs[0].epoch.as_mut().unwrap();
    // 00:00:51.25 TT is 00:00:00.066 GPST.
    gps_label.second = 0.066;
    let mut tt = gps.clone();
    tt.header.time_of_first_obs.as_mut().unwrap().1 = TimeScale::Tt;
    let tt_label = tt.epochs[0].epoch.as_mut().unwrap();
    tt_label.second = 51.25;

    let options = RinexSppOptions::new(SignalPolicy {
        codes: [(GnssSystem::Gps, vec!["C1C".to_owned()])].into(),
    })
    .with_corrections(Corrections::IONO_TROPO)
    .with_troposphere_model(TroposphereModel::Rtklib);
    let solve_exact = |obs| {
        solve_spp_from_rinex_obs_exact(&source, obs, &options, false)
            .unwrap()
            .remove(0)
            .solution
            .unwrap()
    };
    let expected = solve_exact(&gps);
    let gps_inputs = spp_inputs_from_rinex_obs(&gps, &source, &options)
        .unwrap()
        .remove(0);
    let expected_binary =
        sidereon_core::positioning::solve(&source, &gps_inputs.inputs, false).unwrap();
    let tt_with_policy =
        solve_spp_from_rinex_obs(&source, &tt, &options, false, SolvePolicy::default())
            .unwrap()
            .remove(0)
            .solution
            .unwrap();
    let tt_inputs = spp_inputs_from_rinex_obs(&tt, &source, &options)
        .unwrap()
        .remove(0);
    let tt_with_binary_epoch =
        sidereon_core::positioning::solve(&source, &tt_inputs.inputs, false).unwrap();
    for (entry_point, actual, reference) in [
        ("exact", solve_exact(&tt), &expected),
        ("with policy", tt_with_policy, &expected),
        ("binary", tt_with_binary_epoch, &expected_binary),
    ] {
        assert_eq!(
            actual.position.as_array().map(f64::to_bits),
            reference.position.as_array().map(f64::to_bits),
            "{entry_point}"
        );
        assert_eq!(
            actual.rx_clock_s.to_bits(),
            reference.rx_clock_s.to_bits(),
            "{entry_point}"
        );
    }
}

#[test]
fn precise_spp_rejects_an_invalid_tt_rinex_date() {
    use sidereon_core::astro::time::TimeScale;
    use sidereon_core::ephemeris::Sp3;
    use sidereon_core::positioning::{
        solve_spp_from_rinex_obs, solve_spp_from_rinex_obs_exact, RinexSppError, RinexSppSource,
        SolvePolicy,
    };

    let (broadcast, _, _) = edge_context();
    let product = Sp3::parse(PRECISE_PRODUCT).unwrap();
    let source = RinexSppSource::with_broadcast_context(&product, &broadcast);
    let mut obs = ObservationFile::parse(PRECISE_OBSERVATIONS).unwrap();
    obs.epochs = vec![obs.epochs[1].clone()];
    obs.header.time_of_first_obs.as_mut().unwrap().1 = TimeScale::Tt;
    let label = obs.epochs[0].epoch.as_mut().unwrap();
    label.second = 51.25;
    // An unchecked Julian day conversion maps May 56 to June 25.
    label.month = 5;
    label.day = 56;
    let options = RinexSppOptions::new(SignalPolicy {
        codes: [(GnssSystem::Gps, vec!["C1C".to_owned()])].into(),
    });

    for result in [
        solve_spp_from_rinex_obs_exact(&source, &obs, &options, false),
        solve_spp_from_rinex_obs(&source, &obs, &options, false, SolvePolicy::default()),
    ] {
        assert_eq!(
            result.unwrap_err(),
            RinexSppError::UndefinedReceiveTime {
                epoch_index: 0,
                observation_scale: TimeScale::Tt,
                target_scale: TimeScale::Gpst,
            }
        );
    }
}

#[test]
fn precise_spp_ages_sbas_grid_at_the_gpst_instant() {
    use sidereon_core::astro::time::ExactEpoch;
    use sidereon_core::ephemeris::Sp3;
    use sidereon_core::positioning::{solve, solve_with_exact_epoch, RinexSppSource};
    use sidereon_core::sbas::{SbasIgp, SbasIonoGrid};

    let (broadcast, _, _) = edge_context();
    let gps = Sp3::parse(PRECISE_PRODUCT).unwrap();
    let utc = Sp3::parse(&shifted_product(PRECISE_PRODUCT, "UTC", -18)).unwrap();
    let gps_source = RinexSppSource::with_broadcast_context(&gps, &broadcast);
    let utc_source = RinexSppSource::with_broadcast_context(&utc, &broadcast);
    let mut gps_epoch = precise_epochs(&gps_source, "keep").remove(1);
    let grid_epoch_s = gps_epoch.inputs.t_rx_j2000_s - 60.0;
    let mut points = Vec::new();
    for lat in (30..=85).step_by(5) {
        for lon in (-45..=75).step_by(5) {
            points.push(SbasIgp {
                lat_deg: f64::from(lat),
                lon_deg: f64::from(lon),
                vertical_delay_m: 2.0,
                give_variance_m2: Some(15.0),
                t0_j2000_s: grid_epoch_s,
            });
        }
    }
    gps_epoch.inputs.corrections.ionosphere = true;
    gps_epoch.inputs.sbas_iono = Some(SbasIonoGrid::new(points, 0));
    let mut utc_epoch = gps_epoch.clone();
    utc_epoch.inputs.t_rx_j2000_s -= 18.0;
    utc_epoch.receive_epoch = ExactEpoch::new(utc_epoch.inputs.t_rx_j2000_s as i64, 0).unwrap();
    let reference = solve(&gps_source, &gps_epoch.inputs, false).unwrap();
    assert!(reference.metadata.ionosphere_applied);
    let variance_bits = |solution: &sidereon_core::positioning::ReceiverSolution| {
        solution
            .pseudorange_variances_m2
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    };
    for solution in [
        solve(&utc_source, &utc_epoch.inputs, false).unwrap(),
        solve_with_exact_epoch(&utc_source, &utc_epoch, false).unwrap(),
        fde_spp(
            &utc_source,
            &utc_epoch.inputs,
            false,
            &FdeSppOptions::default(),
        )
        .unwrap()
        .solution,
    ] {
        assert_eq!(solution.used_sats, reference.used_sats);
        assert_eq!(variance_bits(&solution), variance_bits(&reference));
        assert_eq!(
            solution.position.as_array().map(f64::to_bits),
            reference.position.as_array().map(f64::to_bits)
        );
        assert_eq!(
            solution.rx_clock_s.to_bits(),
            reference.rx_clock_s.to_bits()
        );
    }
}

#[test]
fn precise_rinex_spp_places_bdt_observations_at_the_gpst_instant() {
    use sidereon_core::ephemeris::Sp3;
    use sidereon_core::positioning::{
        solve_spp_from_rinex_obs, solve_spp_from_rinex_obs_exact, RinexSppSource, SolvePolicy,
    };

    let (broadcast, _, _) = edge_context();
    let oracle: Value = serde_json::from_str(PRECISE_ORACLE).unwrap();
    let (header, body) = PRECISE_OBSERVATIONS.split_once("\n> ").unwrap();
    let epoch = body.split("\n> ").nth(1).unwrap();
    let bdt_header = header
        .replace(
            "25     0     0    0.0000000     GPS",
            "25     0     0   16.0000000     BDT",
        )
        .replace(
            "25     0    59   30.0000000     GPS",
            "25     0     0   16.0000000     BDT",
        );
    let bdt_epoch = epoch.replacen("00 00 30.0000000", "00 00 16.0000000", 1);
    let obs = ObservationFile::parse(&format!("{bdt_header}\n> {bdt_epoch}\n")).unwrap();
    let options = RinexSppOptions::new(SignalPolicy {
        codes: [(GnssSystem::Gps, vec!["C1C".to_owned()])].into(),
    })
    .with_corrections(Corrections {
        ionosphere: false,
        troposphere: true,
    })
    .with_troposphere_model(TroposphereModel::Rtklib)
    .with_initial_guess(core::array::from_fn(|i| {
        if i == 3 {
            0.0
        } else {
            f64::from_bits(hex_bits(&oracle["position_seed_m"][i]))
        }
    }));
    let gps = Sp3::parse(PRECISE_PRODUCT).unwrap();
    let bdt = Sp3::parse(&shifted_product(PRECISE_PRODUCT, "BDT", -14)).unwrap();
    for product in [&bdt, &gps] {
        let source = RinexSppSource::with_broadcast_context(product, &broadcast);
        for result in [
            solve_spp_from_rinex_obs(&source, &obs, &options, false, SolvePolicy::default())
                .unwrap(),
            solve_spp_from_rinex_obs_exact(&source, &obs, &options, false).unwrap(),
        ] {
            assert_eq!(result.len(), 1);
            assert_eq!(result[0].epoch.second, 16.0);
            assert_precise_solution(
                result[0].solution.as_ref().unwrap(),
                &oracle["cases"][1],
                "BDT observations",
            );
        }
    }
}

#[test]
fn robust_precise_spp_keeps_placed_states_and_broadcast_clock() {
    use sidereon_core::ephemeris::Sp3;
    use sidereon_core::positioning::{solve, solve_with_exact_epoch, RinexSppSource};

    let (broadcast, _, _) = edge_context();
    let edited = clock_missing_product();
    let gps = Sp3::parse(&edited).unwrap();
    let utc = Sp3::parse(&shifted_product(&edited, "UTC", -18)).unwrap();
    let gps_source = RinexSppSource::with_broadcast_context(&gps, &broadcast);
    let utc_source = RinexSppSource::with_broadcast_context(&utc, &broadcast);
    let mut exact = precise_epochs(&gps_source, "keep").remove(1);
    exact.inputs.robust = Some(RobustConfig::default());
    let reference = solve(&gps_source, &exact.inputs, false).unwrap();
    assert!(reference.metadata.outer_iterations > 0);
    let g07 = GnssSatelliteId::new(GnssSystem::Gps, 7).unwrap();
    assert!(reference.used_sats.contains(&g07));
    for solution in [
        solve(&utc_source, &exact.inputs, false).unwrap(),
        solve_with_exact_epoch(&utc_source, &exact, false).unwrap(),
    ] {
        assert_eq!(solution.used_sats, reference.used_sats);
        assert_eq!(
            solution.position.as_array().map(f64::to_bits),
            reference.position.as_array().map(f64::to_bits)
        );
        assert_eq!(
            solution.rx_clock_s.to_bits(),
            reference.rx_clock_s.to_bits()
        );
        assert_eq!(
            solution.pseudorange_variances_m2,
            reference.pseudorange_variances_m2
        );
    }
}

/// `product` with `label` in columns 10-12 of its first `%c` line, as in the oracle.
fn time_system_header(product: &[u8], label: &str) -> Vec<u8> {
    let source = std::str::from_utf8(product).unwrap();
    let mut edited = 0;
    let lines: Vec<String> = source
        .split('\n')
        .map(|line| {
            if edited == 0 && line.starts_with("%c") {
                edited += 1;
                assert!(line.starts_with("%c M  cc GPS "));
                format!("{}{label}{}", &line[..9], &line[12..])
            } else {
                line.to_owned()
            }
        })
        .collect();
    assert_eq!(edited, 1);
    lines.join("\n").into_bytes()
}

/// `raim_fde` takes the states `satposs` placed once for the whole epoch, so every
/// candidate keeps each satellite's variance, and the fallback clock's 900 m² stays
/// on the epoch's first row whichever satellite is left out; a row with a zero code is
/// a candidate too, whose solve moves the start of the next. With G07 on the
/// broadcast clock and 300 m on G07 or G13, `fde_spp` excludes the satellite
/// `raim_fde` excludes, and protects its solution and `valsol` statistic bit for bit.
#[test]
fn fde_spp_places_a_precise_epoch_once_as_raim_fde_does() {
    use sidereon_core::ephemeris::Sp3;
    use sidereon_core::positioning::RinexSppSource;
    let (broadcast, _, _) = edge_context();
    let oracle: Value = serde_json::from_str(PRECISE_ORACLE).unwrap();
    let fde_cases = &oracle["product_clock_missing"]["fde"];
    let bias_m = fde_cases["bias_m"].as_f64().unwrap();
    assert_eq!(bias_m, 300.0);
    let product = Sp3::parse(PRECISE_PRODUCT).unwrap();
    let edited = Sp3::parse(&clock_missing_product()).unwrap();
    let assembly = RinexSppSource::with_broadcast_context(&product, &broadcast);
    let source = RinexSppSource::with_broadcast_context(&edited, &broadcast);
    let mut checked = 0;
    for first_row in ["keep", "zero"] {
        let epochs = precise_epochs(&assembly, first_row);
        for faulted in ["G07", "G13"] {
            let cases = fde_cases["first_row"][first_row][faulted]
                .as_array()
                .unwrap();
            assert_eq!(cases.len(), epochs.len());
            for (exact, case) in epochs.iter().zip(cases) {
                let label = format!("{first_row} {faulted} {}", case["epoch"]);
                let mut inputs = exact.inputs.clone();
                for observation in &mut inputs.observations {
                    if observation.satellite_id.to_string() == faulted {
                        observation.pseudorange_m += bias_m;
                    }
                }
                let mut rows: Vec<_> = inputs
                    .observations
                    .iter()
                    .map(|ob| (ob.satellite_id.to_string(), ob.pseudorange_m.to_bits()))
                    .collect();
                rows.sort();
                let mut reference: Vec<_> = case["observations"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|row| {
                        (
                            row["id"].as_str().unwrap().to_owned(),
                            hex_bits(&row["pseudorange_m_bits"]),
                        )
                    })
                    .collect();
                reference.sort();
                assert_eq!(rows, reference, "{label}");
                assert_eq!(case["stat"], 1, "{label}");
                let protected = fde_spp(&source, &inputs, false, &FdeSppOptions::default())
                    .unwrap_or_else(|error| panic!("{label}: {error:?}"));
                assert_eq!(
                    protected.excluded,
                    [case["excluded"].as_str().unwrap()],
                    "{label}"
                );
                assert_eq!(
                    protected.solution.position.as_array().map(f64::to_bits),
                    core::array::from_fn(|i| hex_bits(&case["position_m_bits"][i])),
                    "{label}"
                );
                assert_eq!(
                    protected.raim.test_statistic.to_bits(),
                    hex_bits(&case["chi_square_bits"]),
                    "{label}"
                );
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 16);
}
/// `pephpos` places no satellite when a node of the eleven it interpolates has a zero
/// position, and `satposs` then leaves it unplaced. G09's position at 00:20:00 is
/// zero, inside the window of each of the first four epochs, so G09 drops out though
/// its other nodes would place it.
#[test]
fn precise_spp_drops_a_satellite_with_a_zero_orbit_node() {
    use sidereon_core::ephemeris::Sp3;
    use sidereon_core::positioning::RinexSppSource;
    let (broadcast, _, _) = edge_context();
    let oracle: Value = serde_json::from_str(PRECISE_ORACLE).unwrap();
    let missing = &oracle["product_orbit_missing"];
    assert_eq!(missing["edit"]["satellite"], "G09");
    let product = Sp3::parse(PRECISE_PRODUCT).unwrap();
    let edited = Sp3::parse(&edited_precise_product(
        "*  2020  6 25  0 20  0.00000000",
        "PG09",
        4,
        "      0.000000      0.000000      0.000000",
    ))
    .unwrap();
    let assembly = RinexSppSource::with_broadcast_context(&product, &broadcast);
    let source = RinexSppSource::with_broadcast_context(&edited, &broadcast);
    assert_precise_cases(&assembly, &source, &missing["cases"], "keep");
}

/// `satposs` takes the transmission epoch from the broadcast clock, so a satellite the
/// broadcast navigation does not cover stays at the origin, where `rescode` drops it,
/// though the product places it.
#[test]
fn precise_spp_drops_a_satellite_without_a_broadcast_record() {
    use sidereon_core::ephemeris::Sp3;
    use sidereon_core::positioning::RinexSppSource;
    let (broadcast, _, _) = edge_context();
    let oracle: Value = serde_json::from_str(PRECISE_ORACLE).unwrap();
    let missing = &oracle["broadcast_missing"];
    let unlisted: GnssSatelliteId = missing["satellite"].as_str().unwrap().parse().unwrap();
    let mut records = broadcast.records().to_vec();
    records.retain(|record| record.satellite_id != unlisted);
    let mut reduced = BroadcastEphemeris::new(records).unwrap();
    reduced.set_selection_policy(BroadcastSelectionPolicy::RtklibNearestReference);
    let product = Sp3::parse(PRECISE_PRODUCT).unwrap();
    let assembly = RinexSppSource::with_broadcast_context(&product, &broadcast);
    let source = RinexSppSource::with_broadcast_context(&product, &reduced);
    assert_precise_cases(&assembly, &source, &missing["cases"], "keep");
}

#[test]
fn precise_spp_preserves_native_ut1_refusal() {
    use sidereon_core::astro::time::DegradeReason;
    use sidereon_core::ephemeris::Sp3;
    use sidereon_core::positioning::{solve, EphemerisSource, RinexSppSource, RtklibPreciseState};
    use std::cell::Cell;

    struct StrictCod<'a> {
        product: &'a Sp3,
        limit: f64,
        g07: GnssSatelliteId,
        refused_reads: Cell<usize>,
        fallback_reads: Cell<usize>,
    }

    impl EphemerisSource for StrictCod<'_> {
        fn query_time_scale(&self) -> Option<sidereon_core::astro::time::TimeScale> {
            self.product.query_time_scale()
        }

        fn position_clock_at_j2000_s(
            &self,
            sat: GnssSatelliteId,
            time: f64,
        ) -> Option<([f64; 3], f64)> {
            self.fallback_reads.set(self.fallback_reads.get() + 1);
            self.product.position_clock_at_j2000_s(sat, time)
        }

        fn try_transmit_epoch_clock_at_epoch_query(
            &self,
            _: GnssSatelliteId,
            _: &sidereon_core::astro::time::ExactEpochQuery,
            _: &sidereon_core::astro::time::ExactEpochQuery,
        ) -> Result<Option<sidereon_core::astro::time::Validated<f64>>, sidereon_core::Error>
        {
            self.fallback_reads.set(self.fallback_reads.get() + 1);
            Ok(Some(sidereon_core::astro::time::Validated::ok(0.0)))
        }

        fn supports_rtklib_precise_state(&self) -> bool {
            true
        }

        fn rtklib_precise_state(
            &self,
            sat: GnssSatelliteId,
            epoch: RtklibEpoch,
        ) -> Result<Option<RtklibPreciseState>, SppError> {
            let (whole, fractional) = epoch.parts();
            if sat == self.g07 && whole as f64 + fractional > self.limit {
                self.refused_reads.set(self.refused_reads.get() + 1);
                return Err(SppError::Ut1OutsideCoverage(DegradeReason::AfterCoverage));
            }
            self.product.rtklib_precise_state(sat, epoch)
        }
    }

    let (broadcast, _, _) = edge_context();
    let product = Sp3::parse(PRECISE_PRODUCT).unwrap();
    let assembly = RinexSppSource::with_broadcast_context(&product, &broadcast);
    let inputs = precise_epochs(&assembly, "keep").remove(1).inputs;
    let g07 = "G07".parse().unwrap();
    let code = inputs
        .observations
        .iter()
        .find(|row| row.satellite_id == g07)
        .unwrap()
        .pseudorange_m;
    let strict = StrictCod {
        product: &product,
        limit: inputs.t_rx_j2000_s - code / sidereon_core::constants::C_M_S + 0.0001,
        g07,
        refused_reads: Cell::new(0),
        fallback_reads: Cell::new(0),
    };
    let context = RinexSppSource::with_broadcast_context(&strict, &broadcast);
    assert!(matches!(
        solve(&context, &inputs, false),
        Err(SppError::Ut1OutsideCoverage(DegradeReason::AfterCoverage))
    ));
    assert_eq!(strict.refused_reads.get(), 1);
    assert_eq!(strict.fallback_reads.get(), 0);
    strict.refused_reads.set(0);
    assert!(matches!(
        fde_spp(&context, &inputs, false, &FdeSppOptions::default()),
        Err(FdeError::Solve(FdeSppError::Spp(
            SppError::Ut1OutsideCoverage(DegradeReason::AfterCoverage)
        )))
    ));
    assert_eq!(strict.refused_reads.get(), 1);
    assert_eq!(strict.fallback_reads.get(), 0);
}

#[test]
fn irn_caches_and_legacy_gpst_stores_use_product_clock_placement() {
    use sidereon_core::ephemeris::{
        precise_interpolant_store_checksum64, MmapPreciseEphemerisInterpolant,
        PreciseEphemerisInterpolant, Sp3,
    };
    use sidereon_core::positioning::{solve_with_exact_epoch, EphemerisSource, RinexSppSource};

    let (broadcast, _, _) = edge_context();
    let gps = Sp3::parse(PRECISE_PRODUCT).unwrap();
    let mut legacy_bytes = gps.precise_interpolant_store_bytes().unwrap();
    legacy_bytes[10] = 7; // Version 3's GPST axis tag.
    let checksum = precise_interpolant_store_checksum64(&legacy_bytes);
    legacy_bytes[40..48].copy_from_slice(&checksum.to_le_bytes());
    let legacy = MmapPreciseEphemerisInterpolant::from_vec(legacy_bytes).unwrap();
    let irn = Sp3::parse(&time_system_header(PRECISE_PRODUCT, "IRN")).unwrap();
    let irn_memory = PreciseEphemerisInterpolant::from_sp3(&irn);
    let irn_mapped =
        MmapPreciseEphemerisInterpolant::from_vec(irn_memory.to_mmap_store_bytes().unwrap())
            .unwrap();
    let assembly = RinexSppSource::with_broadcast_context(&gps, &broadcast);
    let exact = precise_epochs(&assembly, "keep").remove(1);
    for product in [&irn_memory as &dyn EphemerisSource, &irn_mapped, &legacy] {
        let context = RinexSppSource::with_broadcast_context(product, &broadcast);
        assert!(!context.supports_rtklib_precise_spp());
        let bare = solve_with_exact_epoch(product, &exact, false).unwrap();
        let wrapped = solve_with_exact_epoch(&context, &exact, false).unwrap();
        assert_eq!(
            wrapped.position.as_array().map(f64::to_bits),
            bare.position.as_array().map(f64::to_bits)
        );
        assert_eq!(wrapped.rx_clock_s.to_bits(), bare.rx_clock_s.to_bits());
        assert_eq!(wrapped.used_sats, bare.used_sats);
    }
}

#[test]
fn selected_sp3_spp_matches_rtklib_with_and_without_product_clocks() {
    use sidereon_core::ephemeris::Sp3;
    use sidereon_core::positioning::RinexSppSource;
    use sidereon_core::staleness::{select_sp3, StalenessPolicy};

    let (broadcast, _, _) = edge_context();
    let oracle: Value = serde_json::from_str(PRECISE_ORACLE).unwrap();
    for (bytes, cases, x_bits) in [
        (PRECISE_PRODUCT, &oracle["cases"], "414b544ca703a5e7"),
        (
            &clock_missing_product(),
            &oracle["product_clock_missing"]["first_row"]["keep"],
            "414b544cd5d2bec5",
        ),
    ] {
        let products = [Sp3::parse(bytes).unwrap()];
        let assembly = RinexSppSource::with_broadcast_context(&products[0], &broadcast);
        let inputs = precise_epochs(&assembly, "keep").remove(1).inputs;
        let selection =
            select_sp3(&products, inputs.t_rx_j2000_s, StalenessPolicy::default()).unwrap();
        let selected = RinexSppSource::with_broadcast_context(&selection, &broadcast);
        assert_eq!(cases[1]["position_m_bits"][0], x_bits);
        let used = cases[1]["used"].as_array().unwrap();
        assert_eq!(used.len(), 9);
        assert!(used.iter().any(|sat| sat == "G07"));
        assert_precise_cases(&assembly, &selected, cases, "keep");
    }
}

#[test]
fn precise_spp_reads_raw_accuracy_exponents_in_all_representations() {
    use sidereon_core::ephemeris::{
        MmapPreciseEphemerisInterpolant, PreciseEphemerisInterpolant, Sp3,
    };
    use sidereon_core::positioning::RinexSppSource;

    let (broadcast, _, _) = edge_context();
    let oracle: Value = serde_json::from_str(PRECISE_ORACLE).unwrap();
    for (exponent, g07_used) in [("99", false), ("-1", true)] {
        let bytes = edited_precise_product(
            "*  2020  6 25  0  0  0.00000000",
            "PG07",
            60,
            &format!(" {exponent}"),
        );
        let product = Sp3::parse(&bytes).unwrap();
        let memory = PreciseEphemerisInterpolant::from_sp3(&product);
        let mapped =
            MmapPreciseEphemerisInterpolant::from_vec(memory.to_mmap_store_bytes().unwrap())
                .unwrap();
        let source = RinexSppSource::with_broadcast_context(&product, &broadcast);
        let cases = &oracle["product_accuracy"]["exponents"][exponent]["cases"];
        let used = cases[1]["used"].as_array().unwrap();
        assert_eq!(used.iter().any(|token| token == "G07"), g07_used);
        assert_precise_cases(&source, &source, cases, "keep");
        assert_precise_cases(
            &source,
            &RinexSppSource::with_broadcast_context(&memory, &broadcast),
            cases,
            "keep",
        );
        assert_precise_cases(
            &source,
            &RinexSppSource::with_broadcast_context(&mapped, &broadcast),
            cases,
            "keep",
        );
    }
}

#[test]
fn precise_fde_validates_receiver_seed_and_all_positive_codes() {
    use sidereon_core::ephemeris::Sp3;
    use sidereon_core::positioning::RinexSppSource;

    let (broadcast, _, _) = edge_context();
    let product = Sp3::parse(PRECISE_PRODUCT).unwrap();
    let source = RinexSppSource::with_broadcast_context(&product, &broadcast);
    let mut inputs = precise_epochs(&source, "keep").remove(1).inputs;
    let mut invalid_seed = inputs.clone();
    invalid_seed.initial_guess[3] = f64::NAN;
    let fde = |inputs: &SolveInputs| fde_spp(&source, inputs, false, &FdeSppOptions::default());
    assert!(matches!(
        fde(&invalid_seed),
        Err(FdeError::Solve(FdeSppError::Spp(SppError::InvalidInput {
            field: "initial_guess",
            ..
        })))
    ));
    let duplicate = inputs.observations[0];
    inputs.observations.push(duplicate);
    for len in [inputs.observations.len(), 97] {
        inputs.observations.pop();
        inputs.observations.resize(
            len - 1,
            Observation {
                pseudorange_m: -1.0,
                ..duplicate
            },
        );
        inputs.observations.push(duplicate);
        assert!(matches!(
            fde(&inputs),
            Err(FdeError::Solve(FdeSppError::Spp(SppError::DuplicateObservation { satellite })))
                if satellite == duplicate.satellite_id
        ));
    }
}

#[test]
fn outer_precise_rinex_context_supplies_navigation() {
    use sidereon_core::ephemeris::Sp3;
    use sidereon_core::positioning::RinexSppSource;

    let (broadcast, _, _) = edge_context();
    let product = Sp3::parse(PRECISE_PRODUCT).unwrap();
    let inner = RinexSppSource::with_broadcast_context(&product, &broadcast);
    let inner_wrapper = RinexSppSource::new(&inner);
    let g13 = "G13".parse().unwrap();
    let records = broadcast
        .records()
        .iter()
        .filter(|record| record.satellite_id != g13);
    let mut reduced = BroadcastEphemeris::new(records.cloned().collect()).unwrap();
    reduced.set_selection_policy(BroadcastSelectionPolicy::RtklibNearestReference);
    let nested = RinexSppSource::with_broadcast_context(&inner_wrapper, &reduced);
    let oracle: Value = serde_json::from_str(PRECISE_ORACLE).unwrap();
    assert_precise_cases(
        &inner,
        &nested,
        &oracle["broadcast_missing"]["cases"],
        "keep",
    );
}

#[test]
fn precise_solve_and_fde_place_the_same_fractional_epoch() {
    use sidereon_core::ephemeris::Sp3;
    use sidereon_core::positioning::{solve, EphemerisSource, RinexSppSource, RtklibPreciseState};
    use std::cell::RefCell;

    struct RecordedSp3<'a> {
        product: &'a Sp3,
        reads: RefCell<Vec<(GnssSatelliteId, RtklibEpoch)>>,
    }

    impl EphemerisSource for RecordedSp3<'_> {
        fn query_time_scale(&self) -> Option<sidereon_core::astro::time::TimeScale> {
            self.product.query_time_scale()
        }

        fn position_clock_at_j2000_s(
            &self,
            sat: GnssSatelliteId,
            time: f64,
        ) -> Option<([f64; 3], f64)> {
            self.product.position_clock_at_j2000_s(sat, time)
        }

        fn supports_rtklib_precise_state(&self) -> bool {
            self.product.supports_rtklib_precise_state()
        }

        fn rtklib_precise_state(
            &self,
            sat: GnssSatelliteId,
            time: RtklibEpoch,
        ) -> Result<Option<RtklibPreciseState>, SppError> {
            self.reads.borrow_mut().push((sat, time));
            self.product.rtklib_precise_state(sat, time)
        }
    }

    let (broadcast, _, _) = edge_context();
    let product = Sp3::parse(PRECISE_PRODUCT).unwrap();
    let assembly = RinexSppSource::with_broadcast_context(&product, &broadcast);
    let mut inputs = precise_epochs(&assembly, "keep").remove(1).inputs;
    inputs.t_rx_j2000_s += 0.1;
    inputs.t_rx_second_of_day_s += 0.1;
    let recorded = RecordedSp3 {
        product: &product,
        reads: RefCell::new(Vec::new()),
    };
    let source = RinexSppSource::with_broadcast_context(&recorded, &broadcast);
    let full = solve(&source, &inputs, false).unwrap();
    let reads = recorded.reads.take();
    assert!(!reads.is_empty());
    // The codes were measured before the shifted receive epoch. Keep the full fit.
    let mut options = FdeSppOptions::default();
    options.fde.max_exclusions = 0;
    let Err(FdeError::FaultUnresolved(protected)) = fde_spp(&source, &inputs, false, &options)
    else {
        panic!("the shifted receive epoch should leave a fault in the full fit");
    };
    assert_eq!(recorded.reads.take(), reads);
    assert!(protected.excluded.is_empty());
    assert_eq!(
        protected.solution.position.as_array().map(f64::to_bits),
        full.position.as_array().map(f64::to_bits)
    );
    assert_eq!(
        protected.solution.rx_clock_s.to_bits(),
        full.rx_clock_s.to_bits()
    );
}

#[test]
fn precise_placement_honors_edited_product_epochs() {
    use sidereon_core::astro::time::Instant;
    use sidereon_core::ephemeris::{
        MmapPreciseEphemerisInterpolant, PreciseEphemerisInterpolant, Sp3,
    };
    use sidereon_core::positioning::{solve, EphemerisSource, RinexSppSource};

    let (broadcast, _, _) = edge_context();
    let mut product = Sp3::parse(PRECISE_PRODUCT).unwrap();
    let context = RinexSppSource::with_broadcast_context(&product, &broadcast);
    let inputs = precise_epochs(&context, "keep").remove(1).inputs;
    assert!(solve(&context, &inputs, false).is_ok());
    let original_epochs = product.epochs_j2000_seconds();
    for (epoch, seconds) in product.epochs.iter_mut().zip(original_epochs) {
        assert_eq!(seconds.fract(), 0.0);
        *epoch = Instant::from_nanos(epoch.scale, (seconds as i128 + 3600) * 1_000_000_000);
    }
    let memory = PreciseEphemerisInterpolant::from_sp3(&product);
    let mapped =
        MmapPreciseEphemerisInterpolant::from_vec(memory.to_mmap_store_bytes().unwrap()).unwrap();
    for representation in [&product as &dyn EphemerisSource, &memory, &mapped] {
        let context = RinexSppSource::with_broadcast_context(representation, &broadcast);
        assert!(matches!(
            solve(&context, &inputs, false),
            Err(SppError::TooFewSatellites { used: 0, .. })
        ));
        assert!(matches!(
            fde_spp(&context, &inputs, false, &FdeSppOptions::default()),
            Err(FdeError::Solve(FdeSppError::Spp(
                SppError::TooFewSatellites { used: 0, .. }
            )))
        ));
    }
}

#[test]
fn precise_placement_uses_repaired_product_epochs() {
    use sidereon_core::ephemeris::{
        MmapPreciseEphemerisInterpolant, PreciseEphemerisInterpolant, Sp3,
    };
    use sidereon_core::positioning::{EphemerisSource, RinexSppSource};

    let (broadcast, _, _) = edge_context();
    let original = Sp3::parse(PRECISE_PRODUCT).unwrap();
    let bytes = std::str::from_utf8(PRECISE_PRODUCT).unwrap().replacen(
        "*  2020  6 25  0  5  0.00000000",
        "*  2020  6 25  0  0  0.00000000",
        1,
    );
    let mut repaired = Sp3::parse(bytes.as_bytes()).unwrap();
    assert_eq!(repaired.epochs[0], repaired.epochs[1]);
    repaired.epochs[1] = original.epochs[1];

    let memory = PreciseEphemerisInterpolant::from_sp3(&repaired);
    let mapped =
        MmapPreciseEphemerisInterpolant::from_vec(memory.to_mmap_store_bytes().unwrap()).unwrap();
    let assembly = RinexSppSource::with_broadcast_context(&original, &broadcast);
    let oracle: Value = serde_json::from_str(PRECISE_ORACLE).unwrap();
    for representation in [&memory as &dyn EphemerisSource, &mapped, &repaired] {
        let context = RinexSppSource::with_broadcast_context(representation, &broadcast);
        assert_precise_cases(&assembly, &context, &oracle["cases"], "keep");
    }
}

#[test]
fn precise_placement_uses_the_remaining_orbit_coordinates() {
    use sidereon_core::ephemeris::{
        MmapPreciseEphemerisInterpolant, PreciseEphemerisInterpolant, Sp3,
    };
    use sidereon_core::positioning::{solve, EphemerisSource, RinexSppSource};

    let (broadcast, _, _) = edge_context();
    let bytes = edited_precise_product(
        "*  2020  6 25  0 50  0.00000000",
        "PG09",
        4,
        " 999999.999999",
    );
    let product = Sp3::parse(&bytes).unwrap();
    let memory = PreciseEphemerisInterpolant::from_sp3(&product);
    let mapped =
        MmapPreciseEphemerisInterpolant::from_vec(memory.to_mmap_store_bytes().unwrap()).unwrap();
    let assembly = RinexSppSource::with_broadcast_context(&product, &broadcast);
    let inputs = precise_epochs(&assembly, "keep").remove(1).inputs;
    let oracle: Value = serde_json::from_str(PRECISE_ORACLE).unwrap();
    let case = &oracle["product_partial_orbit"]["cases"][1];
    assert!(case["used"]
        .as_array()
        .unwrap()
        .iter()
        .any(|sat| sat == "G09"));
    let expected = fde_spp(&assembly, &inputs, false, &FdeSppOptions::default()).unwrap();
    for representation in [&memory as &dyn EphemerisSource, &mapped, &product] {
        let context = RinexSppSource::with_broadcast_context(representation, &broadcast);
        assert_precise_solution(
            &solve(&context, &inputs, false).unwrap(),
            case,
            "G09 partial orbit",
        );
        let protected = fde_spp(&context, &inputs, false, &FdeSppOptions::default()).unwrap();
        assert_eq!(protected.excluded, expected.excluded);
        assert_eq!(
            protected.solution.position.as_array().map(f64::to_bits),
            expected.solution.position.as_array().map(f64::to_bits)
        );
        assert_eq!(
            protected.raim.test_statistic.to_bits(),
            expected.raim.test_statistic.to_bits()
        );
    }
}

#[test]
fn rejected_precise_variance_can_still_set_the_first_row_fallback_weight() {
    use sidereon_core::ephemeris::{
        MmapPreciseEphemerisInterpolant, PreciseEphemerisInterpolant, Sp3,
    };
    use sidereon_core::positioning::{EphemerisSource, RinexSppSource};

    let (broadcast, _, _) = edge_context();
    let bytes = edit_precise_product(
        &clock_missing_product(),
        "*  2020  6 25  0  0  0.00000000",
        "PG07",
        60,
        " 99",
    );
    let bytes =
        std::str::from_utf8(&bytes)
            .unwrap()
            .replacen("%f  1.2500000 ", "%f  3.0000000 ", 1);
    let product = Sp3::parse(bytes.as_bytes()).unwrap();
    let memory = PreciseEphemerisInterpolant::from_sp3(&product);
    let mapped =
        MmapPreciseEphemerisInterpolant::from_vec(memory.to_mmap_store_bytes().unwrap()).unwrap();
    let assembly = RinexSppSource::with_broadcast_context(&product, &broadcast);
    let oracle: Value = serde_json::from_str(PRECISE_ORACLE).unwrap();
    let cases = &oracle["product_accuracy"]["overflow_with_missing_clock"]["cases"];
    assert_eq!(cases[1]["used"][0], "G05");
    assert!(!cases[1]["used"]
        .as_array()
        .unwrap()
        .iter()
        .any(|sat| sat == "G07"));
    assert!(f64::from_bits(hex_bits(&cases[1]["variance_m2_bits"][0])) > 900.0);
    for representation in [&product as &dyn EphemerisSource, &memory, &mapped] {
        let context = RinexSppSource::with_broadcast_context(representation, &broadcast);
        assert_precise_cases(&assembly, &context, cases, "drop");
    }
}

#[test]
fn precise_solve_uses_only_the_first_96_input_rows() {
    use sidereon_core::ephemeris::Sp3;
    use sidereon_core::positioning::{solve, RinexSppSource};

    let (broadcast, _, _) = edge_context();
    let product = Sp3::parse(PRECISE_PRODUCT).unwrap();
    let source = RinexSppSource::with_broadcast_context(&product, &broadcast);
    let mut inputs = precise_epochs(&source, "keep").remove(1).inputs;
    let g07 = "G07".parse().unwrap();
    let index = inputs
        .observations
        .iter()
        .position(|row| row.satellite_id == g07)
        .unwrap();
    let g07 = inputs.observations.remove(index);
    let expected = solve(&source, &inputs, false).unwrap();
    inputs.observations.resize(
        96,
        Observation {
            pseudorange_m: -1.0,
            ..g07
        },
    );
    inputs.observations.push(g07);
    for solution in [
        solve(&source, &inputs, false).unwrap(),
        fde_spp(&source, &inputs, false, &FdeSppOptions::default())
            .unwrap()
            .solution,
    ] {
        assert_eq!(solution.used_sats, expected.used_sats);
        assert_eq!(
            solution.position.as_array().map(f64::to_bits),
            expected.position.as_array().map(f64::to_bits)
        );
        assert_eq!(solution.rx_clock_s.to_bits(), expected.rx_clock_s.to_bits());
    }
}

#[test]
fn precise_placement_uses_the_broadcast_clock_without_a_broadcast_orbit() {
    use sidereon_core::ephemeris::{
        BroadcastGroupDelays, CnavParameters, NavMessage, Sp3, StatedNavFields,
    };
    use sidereon_core::positioning::RinexSppSource;

    let (broadcast, _, _) = edge_context();
    let mut records = broadcast.records().to_vec();
    let g07 = "G07".parse().unwrap();
    for record in records
        .iter_mut()
        .filter(|record| record.satellite_id == g07)
    {
        // The transmit time is just before 345630 GPST seconds of week.
        // Either side of it, the signed ADOT gives a negative propagated axis.
        let adot_m_s = if record.toe.tow_s >= 345_630.0 {
            1e12
        } else {
            -1e12
        };
        record.message = NavMessage::GpsCnav;
        record.issue_of_data = None;
        record.stated = StatedNavFields::default();
        record.group_delays = BroadcastGroupDelays::cnav(
            record.group_delays.gps_tgd_s,
            Some(0.0),
            None,
            None,
            None,
            None,
            None,
        );
        record.cnav = Some(CnavParameters {
            adot_m_s,
            delta_n0_dot_rad_s2: 0.0,
            top: record.toe,
            ura_ed_index: 0,
            ura_ned0_index: 0,
            ura_ned1_index: 0,
            ura_ned2_index: 0,
            transmission_time_sow: record.elements.toe_sow,
            flags: None,
        });
        record.sv_accuracy_m = Some(2.4);
        record.fit_interval_s = None;
    }
    let mut clocks = BroadcastEphemeris::new(records).unwrap();
    clocks.set_selection_policy(BroadcastSelectionPolicy::RtklibNearestReference);
    let product = Sp3::parse(&clock_missing_product()).unwrap();
    let assembly = RinexSppSource::with_broadcast_context(&product, &broadcast);
    let source = RinexSppSource::with_broadcast_context(&product, &clocks);
    let inputs = precise_epochs(&assembly, "keep").remove(1).inputs;
    let oracle: Value = serde_json::from_str(PRECISE_ORACLE).unwrap();
    let case = &oracle["product_clock_missing"]["first_row"]["keep"][1];
    let solved = sidereon_core::positioning::solve(&source, &inputs, false).unwrap();
    assert_precise_solution(&solved, case, "G07 clock-only CNAV");
    let protected = fde_spp(&source, &inputs, false, &FdeSppOptions::default()).unwrap();
    assert!(protected.excluded.is_empty());
    assert_precise_solution(&protected.solution, case, "G07 clock-only CNAV FDE");
}
/// Regression lock for bare SP3. RTKLIB `satposs` requires a broadcast clock
/// (`ephclk`) for every transmission epoch. A bare product supplies its own
/// clock for placement, and `estpos` then solves the first four ESBC epochs.
#[test]
fn bare_sp3_spp_is_locked() {
    use sidereon_core::ephemeris::Sp3;
    use sidereon_core::positioning::solve_with_exact_epoch;
    const LOCK: [([u64; 3], u64); 4] = [
        (
            [0x414b544d06556f3f, 0x412040d9587bf84c, 0x4153f61d0a985b94],
            0x3f3f84ab1327cbc2,
        ),
        (
            [0x414b544d2d219a83, 0x412040d919570e15, 0x4153f61d102a7052],
            0x3f3f84ad3863ffb0,
        ),
        (
            [0x414b544cf6d5bba4, 0x412040d9591ac0ae, 0x4153f61cd683172b],
            0x3f3f84a67f3edf15,
        ),
        (
            [0x414b544cc8313eaf, 0x412040d93f589063, 0x4153f61cc0387ac2],
            0x3f3f84a109dea30f,
        ),
    ];
    let product = Sp3::parse(PRECISE_PRODUCT).unwrap();
    let oracle: Value = serde_json::from_str(PRECISE_ORACLE).unwrap();
    let obs = ObservationFile::parse(PRECISE_OBSERVATIONS).unwrap();
    let seed = core::array::from_fn(|i| {
        if i == 3 {
            0.0
        } else {
            f64::from_bits(hex_bits(&oracle["position_seed_m"][i]))
        }
    });
    let options = RinexSppOptions::new(SignalPolicy {
        codes: [(GnssSystem::Gps, vec!["C1C".to_owned()])].into(),
    })
    .with_corrections(Corrections {
        ionosphere: false,
        troposphere: true,
    })
    .with_troposphere_model(TroposphereModel::Rtklib)
    .with_initial_guess(seed);
    let assembled = spp_inputs_from_rinex_obs(&obs, &product, &options).unwrap();
    let actual: Vec<_> = assembled
        .iter()
        .take(LOCK.len())
        .map(|assembled| {
            let exact = assembled.exact_solve_inputs().unwrap();
            let solution = solve_with_exact_epoch(&product, &exact, false).unwrap();
            (
                solution.position.as_array().map(f64::to_bits),
                solution.rx_clock_s.to_bits(),
            )
        })
        .collect();
    assert_eq!(actual, LOCK);
}

#[test]
fn precise_rinex_spp_combines_observation_and_product_time_scales_through_wrappers() {
    use sidereon_core::astro::time::TimeScale;
    use sidereon_core::ephemeris::Sp3;
    use sidereon_core::positioning::{
        solve, solve_spp_from_rinex_obs, solve_spp_from_rinex_obs_exact,
        solve_spp_from_rinex_obs_exact_with_policy, EphemerisSource, ReceiverSolution,
        RinexSppSource, SolvePolicy,
    };
    use sidereon_core::scenario::{
        DeclaredScenarioSource, ScenarioExternalProduct, ScenarioExternalProductKind,
    };
    use sidereon_core::staleness::{select_sp3, StalenessPolicy};

    let (broadcast, _, _) = edge_context();
    let base_obs = ObservationFile::parse(PRECISE_OBSERVATIONS).unwrap();
    let mut single_epoch = base_obs;
    single_epoch.epochs = vec![single_epoch.epochs[1].clone()];

    let obs_at = |scale: TimeScale, hour: u8, minute: u8, second: f64| {
        let mut obs = single_epoch.clone();
        obs.header.time_of_first_obs.as_mut().unwrap().1 = scale;
        let epoch = obs.epochs[0].epoch.as_mut().unwrap();
        epoch.hour = hour;
        epoch.minute = minute;
        epoch.second = second;
        obs
    };
    let options = RinexSppOptions::new(SignalPolicy {
        codes: [(GnssSystem::Gps, vec!["C1C".to_owned()])].into(),
    })
    .with_corrections(Corrections::IONO_TROPO)
    .with_troposphere_model(TroposphereModel::Rtklib);
    let policy = SolvePolicy::default();

    let solution_bits = |solution: &ReceiverSolution| {
        (
            solution.position.as_array().map(f64::to_bits),
            solution.rx_clock_s.to_bits(),
            solution.used_sats.clone(),
            solution
                .residuals_m
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            solution
                .dop
                .as_ref()
                .map(|dop| [dop.gdop, dop.pdop, dop.hdop, dop.vdop].map(f64::to_bits)),
        )
    };

    let gps_obs = obs_at(TimeScale::Gpst, 0, 0, 30.0);
    let gps_sp3 = Sp3::parse(PRECISE_PRODUCT).unwrap();
    let gps_source = RinexSppSource::with_broadcast_context(&gps_sp3, &broadcast);
    let reference_exact = solve_spp_from_rinex_obs_exact(&gps_source, &gps_obs, &options, false)
        .unwrap()
        .remove(0)
        .solution
        .unwrap();
    let reference_bits = solution_bits(&reference_exact);
    let reference_inputs = spp_inputs_from_rinex_obs(&gps_obs, &gps_source, &options)
        .unwrap()
        .remove(0)
        .inputs;
    let reference_fde_bits = solution_bits(
        &fde_spp(
            &gps_source,
            &reference_inputs,
            false,
            &FdeSppOptions::default(),
        )
        .unwrap()
        .solution,
    );

    let noon = sidereon_core::astro::time::j2000_seconds(2020, 6, 25, 12, 0, 0.0);
    let product_scales = [
        ("GPS", TimeScale::Gpst, 0),
        ("UTC", TimeScale::Utc, -18),
        ("BDT", TimeScale::Bdt, -14),
        ("TAI", TimeScale::Tai, 19),
        ("GLO", TimeScale::Glonasst, 10_800 - 18),
    ];
    let obs_scales = [
        (TimeScale::Gpst, 0, 0, 30.0),
        (TimeScale::Utc, 0, 0, 12.0),
        (TimeScale::Glonasst, 3, 0, 12.0),
        (TimeScale::Bdt, 0, 0, 16.0),
        (TimeScale::Tai, 0, 0, 49.0),
        (TimeScale::Tt, 0, 1, 21.184),
    ];

    for (product_label, expected_scale, offset) in product_scales {
        let products =
            [Sp3::parse(&shifted_product(PRECISE_PRODUCT, product_label, offset)).unwrap()];
        let sp3 = &products[0];
        let selection = select_sp3(&products, noon, StalenessPolicy::default()).unwrap();
        let declared = DeclaredScenarioSource::new(
            sp3,
            ScenarioExternalProduct {
                kind: ScenarioExternalProductKind::Sp3,
                product_id: format!("COD_{product_label}"),
                content_digest: "precise".to_string(),
            },
        );
        let bare_source = RinexSppSource::with_broadcast_context(sp3, &broadcast);
        let selected_source = RinexSppSource::with_broadcast_context(&selection, &broadcast);
        let declared_source = RinexSppSource::with_broadcast_context(&declared, &broadcast);

        assert_eq!(sp3.query_time_scale(), Some(expected_scale));
        assert_eq!(selection.query_time_scale(), Some(expected_scale));
        assert_eq!(declared.query_time_scale(), Some(expected_scale));
        assert_eq!(bare_source.query_time_scale(), Some(expected_scale));
        assert_eq!(selected_source.query_time_scale(), Some(expected_scale));
        assert_eq!(declared_source.query_time_scale(), Some(expected_scale));

        for (obs_scale, hour, minute, second) in obs_scales {
            let obs = obs_at(obs_scale, hour, minute, second);
            let expected_epoch = obs.epochs[0].epoch.unwrap();
            let check = |tag: &str,
                         ordinary: Vec<sidereon_core::positioning::RinexSppEpochSolution>,
                         exact: Vec<sidereon_core::positioning::RinexSppEpochSolution>,
                         exact_policy: Vec<sidereon_core::positioning::RinexSppEpochSolution>,
                         assembled: sidereon_core::positioning::RinexSppEpochInputs,
                         binary_sol: ReceiverSolution,
                         fde_sol: ReceiverSolution| {
                for (name, mut results) in [
                    ("ordinary", ordinary),
                    ("exact", exact),
                    ("exact_with_policy", exact_policy),
                ] {
                    assert_eq!(results.len(), 1, "{tag} {name}");
                    let entry = results.remove(0);
                    assert_eq!(entry.epoch, expected_epoch, "{tag} {name}");
                    assert_eq!(
                        solution_bits(entry.solution.as_ref().unwrap()),
                        reference_bits,
                        "{tag} {name}"
                    );
                }
                assert_eq!(assembled.epoch, expected_epoch, "{tag} assembled");
                assert_eq!(solution_bits(&binary_sol), reference_bits, "{tag} binary");
                assert_eq!(solution_bits(&fde_sol), reference_fde_bits, "{tag} fde");
            };

            let tag = format!("{product_label} bare {obs_scale:?}");
            let assembled = spp_inputs_from_rinex_obs(&obs, &bare_source, &options)
                .unwrap()
                .remove(0);
            let binary_sol = solve(&bare_source, &assembled.inputs, false).unwrap();
            let fde_sol = fde_spp(
                &bare_source,
                &assembled.inputs,
                false,
                &FdeSppOptions::default(),
            )
            .unwrap()
            .solution;
            check(
                &tag,
                solve_spp_from_rinex_obs(&bare_source, &obs, &options, false, policy).unwrap(),
                solve_spp_from_rinex_obs_exact(&bare_source, &obs, &options, false).unwrap(),
                solve_spp_from_rinex_obs_exact_with_policy(
                    &bare_source,
                    &obs,
                    &options,
                    false,
                    policy,
                )
                .unwrap(),
                assembled,
                binary_sol,
                fde_sol,
            );

            let tag = format!("{product_label} selection {obs_scale:?}");
            let assembled = spp_inputs_from_rinex_obs(&obs, &selected_source, &options)
                .unwrap()
                .remove(0);
            let binary_sol = solve(&selected_source, &assembled.inputs, false).unwrap();
            let fde_sol = fde_spp(
                &selected_source,
                &assembled.inputs,
                false,
                &FdeSppOptions::default(),
            )
            .unwrap()
            .solution;
            check(
                &tag,
                solve_spp_from_rinex_obs(&selected_source, &obs, &options, false, policy).unwrap(),
                solve_spp_from_rinex_obs_exact(&selected_source, &obs, &options, false).unwrap(),
                solve_spp_from_rinex_obs_exact_with_policy(
                    &selected_source,
                    &obs,
                    &options,
                    false,
                    policy,
                )
                .unwrap(),
                assembled,
                binary_sol,
                fde_sol,
            );

            let tag = format!("{product_label} declared {obs_scale:?}");
            let assembled = spp_inputs_from_rinex_obs(&obs, &declared_source, &options)
                .unwrap()
                .remove(0);
            let binary_sol = solve(&declared_source, &assembled.inputs, false).unwrap();
            let fde_sol = fde_spp(
                &declared_source,
                &assembled.inputs,
                false,
                &FdeSppOptions::default(),
            )
            .unwrap()
            .solution;
            check(
                &tag,
                solve_spp_from_rinex_obs(&declared_source, &obs, &options, false, policy).unwrap(),
                solve_spp_from_rinex_obs_exact(&declared_source, &obs, &options, false).unwrap(),
                solve_spp_from_rinex_obs_exact_with_policy(
                    &declared_source,
                    &obs,
                    &options,
                    false,
                    policy,
                )
                .unwrap(),
                assembled,
                binary_sol,
                fde_sol,
            );
        }

        // Coordinate-time observations solve identically on every SP3 time scale.
        for (obs_scale, minute, second) in [
            (TimeScale::Tdb, 1, 21.1843),
            (TimeScale::Tcg, 1, 22.1403),
            (TimeScale::Tcb, 1, 42.4593),
        ] {
            let obs = obs_at(obs_scale, 0, minute, second);
            let gps_exact = solve_spp_from_rinex_obs_exact(&gps_source, &obs, &options, false)
                .unwrap()
                .remove(0)
                .solution
                .unwrap();
            let product_exact = solve_spp_from_rinex_obs_exact(&bare_source, &obs, &options, false)
                .unwrap()
                .remove(0)
                .solution
                .unwrap();
            let product_ordinary =
                solve_spp_from_rinex_obs(&bare_source, &obs, &options, false, policy)
                    .unwrap()
                    .remove(0)
                    .solution
                    .unwrap();
            assert_eq!(
                solution_bits(&product_exact),
                solution_bits(&gps_exact),
                "{product_label} {obs_scale:?} exact"
            );
            assert_eq!(
                solution_bits(&product_ordinary),
                solution_bits(&gps_exact),
                "{product_label} {obs_scale:?} ordinary"
            );
        }
    }
}

#[test]
fn coordinate_time_interpolant_solves_with_estpos_across_observation_scales() {
    use sidereon_core::astro::time::{Instant, InstantRepr, TimeScale};
    use sidereon_core::ephemeris::{PreciseEphemerisInterpolant, Sp3};
    use sidereon_core::positioning::{
        solve_spp_from_rinex_obs, solve_spp_from_rinex_obs_exact,
        solve_spp_from_rinex_obs_exact_with_policy, EphemerisSource, ReceiverSolution,
        RinexSppSource, SolvePolicy,
    };
    use sidereon_core::scenario::{
        DeclaredScenarioSource, ScenarioExternalProduct, ScenarioExternalProductKind,
    };

    let (broadcast, _, _) = edge_context();
    let gps_sp3 = Sp3::parse(PRECISE_PRODUCT).unwrap();
    let tt_samples: Vec<_> = gps_sp3
        .precise_ephemeris_samples()
        .into_iter()
        .map(|mut sample| {
            let nanos = match sample.epoch.repr {
                InstantRepr::Nanos(nanos) => nanos,
                InstantRepr::JulianDate(jd) => {
                    let j2000_s = ((jd.jd_whole - 2_451_545.0) + jd.fraction) * 86_400.0;
                    (j2000_s.round() as i128) * 1_000_000_000
                }
            };
            sample.epoch = Instant::from_nanos(TimeScale::Tt, nanos + 51_184_000_000);
            sample
        })
        .collect();
    let interpolant = PreciseEphemerisInterpolant::from_samples(tt_samples).unwrap();
    let declared = DeclaredScenarioSource::new(
        &interpolant,
        ScenarioExternalProduct {
            kind: ScenarioExternalProductKind::Sp3,
            product_id: "COD_TT".to_string(),
            content_digest: "tt".to_string(),
        },
    );
    let direct = RinexSppSource::with_broadcast_context(&interpolant, &broadcast);
    let wrapped = RinexSppSource::with_broadcast_context(&declared, &broadcast);
    assert_eq!(interpolant.query_time_scale(), Some(TimeScale::Tt));
    assert_eq!(declared.query_time_scale(), Some(TimeScale::Tt));
    assert_eq!(direct.query_time_scale(), Some(TimeScale::Tt));
    assert_eq!(wrapped.query_time_scale(), Some(TimeScale::Tt));

    let mut single_epoch = ObservationFile::parse(PRECISE_OBSERVATIONS).unwrap();
    single_epoch.epochs = vec![single_epoch.epochs[1].clone()];
    let obs_at = |scale: TimeScale, minute: u8, second: f64| {
        let mut obs = single_epoch.clone();
        obs.header.time_of_first_obs.as_mut().unwrap().1 = scale;
        let epoch = obs.epochs[0].epoch.as_mut().unwrap();
        epoch.minute = minute;
        epoch.second = second;
        obs
    };
    let options = RinexSppOptions::new(SignalPolicy {
        codes: [(GnssSystem::Gps, vec!["C1C".to_owned()])].into(),
    })
    .with_corrections(Corrections::IONO_TROPO)
    .with_troposphere_model(TroposphereModel::Rtklib);
    let policy = SolvePolicy::default();
    let solution_bits = |solution: &ReceiverSolution| {
        (
            solution.position.as_array().map(f64::to_bits),
            solution.rx_clock_s.to_bits(),
            solution.used_sats.clone(),
            solution
                .residuals_m
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
        )
    };

    let gps_obs = obs_at(TimeScale::Gpst, 0, 30.0);
    let reference_exact = solve_spp_from_rinex_obs_exact(&direct, &gps_obs, &options, false)
        .unwrap()
        .remove(0)
        .solution
        .unwrap();
    let reference_ordinary = solve_spp_from_rinex_obs(&direct, &gps_obs, &options, false, policy)
        .unwrap()
        .remove(0)
        .solution
        .unwrap();
    assert!(reference_exact.metadata.ionosphere_applied);
    assert!(reference_exact.metadata.troposphere_applied);
    let expected_exact = solution_bits(&reference_exact);
    let expected_ordinary = solution_bits(&reference_ordinary);

    for (obs_scale, minute, second) in [
        (TimeScale::Gpst, 0, 30.0),
        (TimeScale::Utc, 0, 12.0),
        (TimeScale::Bdt, 0, 16.0),
        (TimeScale::Tt, 1, 21.184),
    ] {
        let obs = obs_at(obs_scale, minute, second);
        let expected_epoch = obs.epochs[0].epoch.unwrap();
        for (tag, ordinary, exact, exact_policy) in [
            (
                format!("direct {obs_scale:?}"),
                solve_spp_from_rinex_obs(&direct, &obs, &options, false, policy).unwrap(),
                solve_spp_from_rinex_obs_exact(&direct, &obs, &options, false).unwrap(),
                solve_spp_from_rinex_obs_exact_with_policy(&direct, &obs, &options, false, policy)
                    .unwrap(),
            ),
            (
                format!("declared {obs_scale:?}"),
                solve_spp_from_rinex_obs(&wrapped, &obs, &options, false, policy).unwrap(),
                solve_spp_from_rinex_obs_exact(&wrapped, &obs, &options, false).unwrap(),
                solve_spp_from_rinex_obs_exact_with_policy(&wrapped, &obs, &options, false, policy)
                    .unwrap(),
            ),
        ] {
            assert_eq!(ordinary[0].epoch, expected_epoch, "{tag} ordinary");
            assert_eq!(exact[0].epoch, expected_epoch, "{tag} exact");
            assert_eq!(exact_policy[0].epoch, expected_epoch, "{tag} exact_policy");
            assert_eq!(
                solution_bits(ordinary[0].solution.as_ref().unwrap()),
                expected_ordinary,
                "{tag} ordinary"
            );
            assert_eq!(
                solution_bits(exact[0].solution.as_ref().unwrap()),
                expected_exact,
                "{tag} exact"
            );
            assert_eq!(
                solution_bits(exact_policy[0].solution.as_ref().unwrap()),
                expected_exact,
                "{tag} exact_policy"
            );
        }
    }
}

#[test]
fn broadcast_solve_and_solve_rtklib_reject_overflowing_klobuchar_variance() {
    use sidereon_core::positioning::{solve, KlobucharCoeffs};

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
    rows.retain(|row| row.satellite_id != g05);
    inputs.observations = rows;
    // Find a Klobuchar period where exactly one eastern ESBC satellite pierces
    // the daytime side (|x| < 1.57, overflowing variance under alpha = 1e155)
    // while the remaining GPS satellites stay on the nighttime side with finite
    // variances.
    let epoch = RtklibEpoch::from_civil(2020, 6, 25, 0, 0, 0.0).unwrap();
    let baseline = solve_rtklib(&store, &inputs, epoch, RtklibSppOptions::default()).unwrap();
    let mut period = None;
    for candidate in (160_000..=220_000).step_by(500) {
        let mut trial = inputs.clone();
        trial.klobuchar = KlobucharCoeffs {
            alpha: [2.0e-6, 0.0, 0.0, 0.0],
            beta: [candidate as f64, 0.0, 0.0, 0.0],
        };
        let Ok(sol) = solve_rtklib(&store, &trial, epoch, RtklibSppOptions::default()) else {
            continue;
        };
        let daytime = sol
            .variances_m2
            .iter()
            .zip(&baseline.variances_m2)
            .filter(|(a, b)| (*a - *b).abs() > 1.0)
            .count();
        if daytime >= 1 && sol.used_satellites.len() - daytime >= 5 {
            period = Some(candidate as f64);
            break;
        }
    }
    let period = period.expect("found Klobuchar period straddling the terminator");
    inputs.klobuchar = KlobucharCoeffs {
        alpha: [1.0e155, 0.0, 0.0, 0.0],
        beta: [period, 0.0, 0.0, 0.0],
    };

    assert_eq!(
        solve_rtklib(&store, &inputs, epoch, RtklibSppOptions::default()).unwrap_err(),
        RtklibSppError::Singular
    );
    assert!(matches!(
        solve(&store, &inputs, false),
        Err(SppError::Singular(_))
    ));
}

#[test]
fn broadcast_fde_validates_duplicates_past_96_and_matches_solve_cap() {
    use sidereon_core::ephemeris::Sp3;
    use sidereon_core::positioning::{solve, RinexSppSource};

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
    rows.retain(|row| row.satellite_id != g05);
    inputs.observations = rows;

    // Duplicate positive observation at index 96 must be rejected by broadcast
    // fde_spp just as it is by spp::solve and precise fde_spp.
    let mut with_dup = inputs.clone();
    let duplicate = with_dup.observations[0];
    with_dup.observations.resize(
        96,
        Observation {
            pseudorange_m: -1.0,
            ..duplicate
        },
    );
    with_dup.observations.push(duplicate);
    let options = FdeSppOptions::default();
    assert!(matches!(
        fde_spp(&store, &with_dup, false, &options),
        Err(FdeError::Solve(FdeSppError::Spp(
            SppError::DuplicateObservation { satellite }
        ))) if satellite == duplicate.satellite_id
    ));
    assert!(matches!(
        solve(&store, &with_dup, false),
        Err(SppError::DuplicateObservation { satellite }) if satellite == duplicate.satellite_id
    ));

    // Without duplicates, moving a valid satellite past index 95 and adding an
    // invalid row at index 97 must make broadcast spp::solve and fde_spp agree
    // with solving only the first 96 rows (including rejected_sats).
    let g07 = "G07".parse().unwrap();
    let g07_index = inputs
        .observations
        .iter()
        .position(|row| row.satellite_id == g07)
        .unwrap();
    let g07_row = inputs.observations.remove(g07_index);
    inputs.observations.resize(
        96,
        Observation {
            pseudorange_m: -1.0,
            ..g07_row
        },
    );
    let first_96_solve = solve(&store, &inputs, false).unwrap();
    let first_96_fde = fde_spp(&store, &inputs, false, &options).unwrap().solution;
    assert_eq!(
        first_96_fde.position.as_array().map(f64::to_bits),
        first_96_solve.position.as_array().map(f64::to_bits)
    );
    assert_eq!(
        first_96_fde.rx_clock_s.to_bits(),
        first_96_solve.rx_clock_s.to_bits()
    );
    assert_eq!(first_96_fde.rejected_sats, first_96_solve.rejected_sats);

    inputs.observations.push(g07_row);
    let g32 = "G32".parse().unwrap();
    inputs.observations.push(Observation {
        satellite_id: g32,
        pseudorange_m: -1.0,
    });
    let overflow_solve = solve(&store, &inputs, false).unwrap();
    let overflow_fde = fde_spp(&store, &inputs, false, &options).unwrap().solution;
    for solution in [&overflow_solve, &overflow_fde] {
        assert_eq!(
            solution.position.as_array().map(f64::to_bits),
            first_96_solve.position.as_array().map(f64::to_bits)
        );
        assert_eq!(
            solution.rx_clock_s.to_bits(),
            first_96_solve.rx_clock_s.to_bits()
        );
        assert_eq!(solution.used_sats, first_96_solve.used_sats);
        assert_eq!(solution.rejected_sats, first_96_solve.rejected_sats);
    }

    // Precise solve and fde_spp also restrict rejected_sats to the first 96 rows.
    let (broadcast, _, _) = edge_context();
    let product = Sp3::parse(PRECISE_PRODUCT).unwrap();
    let source = RinexSppSource::with_broadcast_context(&product, &broadcast);
    let mut precise = precise_epochs(&source, "keep").remove(1).inputs;
    let p_g07_index = precise
        .observations
        .iter()
        .position(|row| row.satellite_id == g07)
        .unwrap();
    let p_g07 = precise.observations.remove(p_g07_index);
    precise.observations.resize(
        96,
        Observation {
            pseudorange_m: -1.0,
            ..p_g07
        },
    );
    let precise_96 = solve(&source, &precise, false).unwrap();
    precise.observations.push(p_g07);
    precise.observations.push(Observation {
        satellite_id: g32,
        pseudorange_m: -1.0,
    });
    for solution in [
        solve(&source, &precise, false).unwrap(),
        fde_spp(&source, &precise, false, &options)
            .unwrap()
            .solution,
    ] {
        assert_eq!(solution.used_sats, precise_96.used_sats);
        assert_eq!(solution.rejected_sats, precise_96.rejected_sats);
        assert_eq!(
            solution.position.as_array().map(f64::to_bits),
            precise_96.position.as_array().map(f64::to_bits)
        );
        assert_eq!(
            solution.rx_clock_s.to_bits(),
            precise_96.rx_clock_s.to_bits()
        );
    }
}

#[test]
fn single_epoch_broadcast_static_rejects_overflowing_state_covariance() {
    use sidereon_core::positioning::{
        solve, solve_static, StaticEpoch, StaticSolveError, StaticSolveOptions,
    };
    use sidereon_core::sbas::{SbasIgp, SbasIonoGrid};

    let (store, mut inputs, _) = edge_context();
    let keep: std::collections::BTreeSet<GnssSatelliteId> = ["G07", "G09", "G28", "G30", "E09"]
        .into_iter()
        .map(|id| id.parse().unwrap())
        .collect();
    inputs
        .observations
        .retain(|obs| keep.contains(&obs.satellite_id));
    inputs.corrections = Corrections::IONO;

    // Cover ESBC pierce points (5-degree grid up to 55 N, 10-degree grid at 65 N and 75 N)
    // with a zero-delay SBAS grid whose GIVE variance keeps SPP's 9x9 covariance and ENU
    // rotation finite while overflowing the transformed Galileo absolute-clock variance.
    let t0_j2000_s = inputs.t_rx_j2000_s - 1.0 / 9.0e-8;
    let mut points = Vec::new();
    for lat in (30..=55).step_by(5) {
        for lon in (-20..=40).step_by(5) {
            points.push(SbasIgp {
                lat_deg: lat as f64,
                lon_deg: lon as f64,
                vertical_delay_m: 0.0,
                give_variance_m2: Some(1.712e304),
                t0_j2000_s,
            });
        }
    }
    for lat in [65, 75] {
        for lon in (-20..=40).step_by(10) {
            points.push(SbasIgp {
                lat_deg: lat as f64,
                lon_deg: lon as f64,
                vertical_delay_m: 0.0,
                give_variance_m2: Some(1.712e304),
                t0_j2000_s,
            });
        }
    }
    inputs.sbas_iono = Some(SbasIonoGrid::new(points, 0));

    let spp = solve(&store, &inputs, false).expect("SPP solve remains finite");
    assert_eq!(spp.used_sats.len(), 5);
    assert!(spp.rtklib_single_clock_dop.as_ref().unwrap().gdop <= 30.0);
    assert!(spp
        .position_covariance
        .ecef_m2
        .iter()
        .flatten()
        .all(|v| v.is_finite()));
    assert!(spp
        .position_covariance
        .enu_m2
        .iter()
        .flatten()
        .all(|v| v.is_finite()));

    let mut options = StaticSolveOptions::default();
    options.initial_position_m = [
        inputs.initial_guess[0],
        inputs.initial_guess[1],
        inputs.initial_guess[2],
    ];
    let epoch = StaticEpoch::from_solve_inputs(inputs);
    let result = solve_static(&store, &[epoch], options);
    assert!(
        matches!(result, Err(StaticSolveError::Singular(_))),
        "overflowing transformed state_m2 must be rejected, got {result:?}"
    );
}

#[test]
fn robust_broadcast_solve_caps_solving_and_reporting_at_96_rows() {
    use sidereon_core::positioning::solve;

    let mut robust = RobustConfig::default();
    robust.max_outer = 5;
    let robust = Some(robust);
    let g07: GnssSatelliteId = "G07".parse().unwrap();
    let g32: GnssSatelliteId = "G32".parse().unwrap();

    // Broadcast robust solve with max_outer > 1: duplicates past index 95 fail,
    // while valid and invalid rows past index 95 are excluded from both solving
    // and rejected_sats.
    let (mut store, mut broadcast_inputs, oracle) = edge_context();
    let case = oracle["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["mode"] == "iteration_row_loss")
        .unwrap();
    store.retain(|record| record.satellite_id.system == GnssSystem::Gps);
    let mut rows = oracle_observations(case);
    let g05: GnssSatelliteId = "G05".parse().unwrap();
    rows.retain(|row| row.satellite_id != g05);
    broadcast_inputs.observations = rows;
    broadcast_inputs.robust = robust;

    let mut broadcast_dup = broadcast_inputs.clone();
    let duplicate = broadcast_dup.observations[0];
    broadcast_dup.observations.resize(
        96,
        Observation {
            pseudorange_m: -1.0,
            ..duplicate
        },
    );
    broadcast_dup.observations.push(duplicate);
    assert!(matches!(
        solve(&store, &broadcast_dup, false),
        Err(SppError::DuplicateObservation { satellite }) if satellite == duplicate.satellite_id
    ));

    let g07_index = broadcast_inputs
        .observations
        .iter()
        .position(|row| row.satellite_id == g07)
        .unwrap();
    let g07_row = broadcast_inputs.observations.remove(g07_index);
    broadcast_inputs.observations.resize(
        96,
        Observation {
            pseudorange_m: -1.0,
            ..g07_row
        },
    );
    let broadcast_96 = solve(&store, &broadcast_inputs, false).unwrap();
    assert!(
        broadcast_96.metadata.outer_iterations > 0,
        "robust broadcast solve must execute the reweighting loop"
    );
    broadcast_inputs.observations.push(g07_row);
    broadcast_inputs.observations.push(Observation {
        satellite_id: g32,
        pseudorange_m: -1.0,
    });
    let broadcast_overflow = solve(&store, &broadcast_inputs, false).unwrap();
    assert_eq!(broadcast_overflow.used_sats, broadcast_96.used_sats);
    assert_eq!(broadcast_overflow.rejected_sats, broadcast_96.rejected_sats);
    assert_eq!(
        broadcast_overflow.position.as_array().map(f64::to_bits),
        broadcast_96.position.as_array().map(f64::to_bits)
    );
    assert_eq!(
        broadcast_overflow.rx_clock_s.to_bits(),
        broadcast_96.rx_clock_s.to_bits()
    );
    assert_eq!(
        broadcast_overflow.metadata.outer_iterations,
        broadcast_96.metadata.outer_iterations
    );
}

#[test]
fn robust_precise_solve_caps_solving_and_reporting_at_96_rows() {
    use sidereon_core::ephemeris::Sp3;
    use sidereon_core::positioning::{solve, RejectionReason, RinexSppSource};

    let mut robust = RobustConfig::default();
    robust.max_outer = 5;
    let robust = Some(robust);
    let g07: GnssSatelliteId = "G07".parse().unwrap();
    let g32: GnssSatelliteId = "G32".parse().unwrap();

    // Precise robust solve with max_outer > 1: duplicates past index 95 fail,
    // valid satellites past index 95 are not fabricated as NoEphemeris, and
    // invalid rows past index 95 are not reported.
    let (broadcast, _, _) = edge_context();
    let product = Sp3::parse(PRECISE_PRODUCT).unwrap();
    let source = RinexSppSource::with_broadcast_context(&product, &broadcast);
    let mut precise = precise_epochs(&source, "keep").remove(1).inputs;
    precise.robust = robust;

    let mut precise_dup = precise.clone();
    let p_dup = precise_dup.observations[0];
    precise_dup.observations.resize(
        96,
        Observation {
            pseudorange_m: -1.0,
            ..p_dup
        },
    );
    precise_dup.observations.push(p_dup);
    assert!(matches!(
        solve(&source, &precise_dup, false),
        Err(SppError::DuplicateObservation { satellite }) if satellite == p_dup.satellite_id
    ));

    let p_g07_index = precise
        .observations
        .iter()
        .position(|row| row.satellite_id == g07)
        .unwrap();
    let p_g07 = precise.observations.remove(p_g07_index);
    precise.observations.resize(
        96,
        Observation {
            pseudorange_m: -1.0,
            ..p_g07
        },
    );
    let precise_96 = solve(&source, &precise, false).unwrap();
    assert!(
        precise_96.metadata.outer_iterations > 0,
        "robust precise solve must execute the reweighting loop"
    );
    precise.observations.push(p_g07);
    precise.observations.push(Observation {
        satellite_id: g32,
        pseudorange_m: -1.0,
    });
    let precise_overflow = solve(&source, &precise, false).unwrap();
    assert!(
        !precise_overflow
            .rejected_sats
            .iter()
            .any(|row| row.satellite_id == g07 && row.reason == RejectionReason::NoEphemeris),
        "valid satellite past index 95 must not be reported as NoEphemeris"
    );
    assert_eq!(precise_overflow.used_sats, precise_96.used_sats);
    assert_eq!(precise_overflow.rejected_sats, precise_96.rejected_sats);
    assert_eq!(
        precise_overflow.position.as_array().map(f64::to_bits),
        precise_96.position.as_array().map(f64::to_bits)
    );
    assert_eq!(
        precise_overflow.rx_clock_s.to_bits(),
        precise_96.rx_clock_s.to_bits()
    );
    assert_eq!(
        precise_overflow.metadata.outer_iterations,
        precise_96.metadata.outer_iterations
    );
}
