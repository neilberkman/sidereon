#![cfg(sidereon_repo_tests)]

use serde_json::Value;
use sidereon_core::ils::{bounded_ils_search, lambda_ils_search, IlsError};

const GOLDEN: &str = include_str!("fixtures/lambda_golden.json");
const EXACT_RATIONAL: &str = include_str!("fixtures/lambda_exact_rational.json");
const RADIUS_CYCLES: i64 = 1;
const CANDIDATE_LIMIT: usize = 200_000;
const RATIO_THRESHOLD: f64 = 3.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SearchBits {
    best: u64,
    second: u64,
    ratio: u64,
    status: bool,
    candidates: usize,
}

#[derive(Debug, Clone, Copy)]
struct CoreBits {
    name: &'static str,
    bounded: SearchBits,
}

const CORE_BITS: &[CoreBits] = &[
    CoreBits {
        name: "rtklib_utest1",
        bounded: SearchBits {
            best: 4_615_081_697_568_339_738,
            second: 4_615_533_119_754_070_617,
            ratio: 4_607_439_787_206_307_510,
            status: false,
            candidates: 729,
        },
    },
    CoreBits {
        name: "rtklib_utest2",
        bounded: SearchBits {
            best: 4_671_550_238_517_840_040,
            second: 4_673_228_389_141_085_448,
            ratio: 4_608_480_767_302_246_517,
            status: false,
            candidates: 59_049,
        },
    },
    CoreBits {
        name: "synthetic_diag3",
        bounded: SearchBits {
            best: 4_611_926_210_407_514_330,
            second: 4_631_122_803_819_181_068,
            ratio: 4_626_319_154_241_953_272,
            status: true,
            candidates: 27,
        },
    },
    CoreBits {
        name: "synthetic_corr3",
        bounded: SearchBits {
            best: 4_605_004_207_215_537_561,
            second: 4_605_357_430_715_723_482,
            ratio: 4_607_415_363_608_329_675,
            status: false,
            candidates: 27,
        },
    },
    CoreBits {
        name: "synthetic_corr4",
        bounded: SearchBits {
            best: 4_607_217_402_530_968_994,
            second: 4_609_316_772_818_804_779,
            ratio: 4_609_265_606_988_832_640,
            status: false,
            candidates: 81,
        },
    },
    // Near-tie / low-ratio case (RTKLIB ratio ~2.0): exercises the ratio test.
    // The ±1 box reaches the same optimum and runner-up here.
    CoreBits {
        name: "near_tie5",
        bounded: SearchBits {
            best: 4_607_660_474_530_029_357,
            second: 4_612_164_099_115_450_853,
            ratio: 4_611_686_040_990_383_760,
            status: false,
            candidates: 243,
        },
    },
    // Well-conditioned near-diagonal sanity anchor (RTKLIB ratio ~249).
    CoreBits {
        name: "easy_diag4",
        bounded: SearchBits {
            best: 4_593_816_240_120_848_181,
            second: 4_629_723_294_799_908_436,
            ratio: 4_642_975_306_685_316_894,
            status: true,
            candidates: 81,
        },
    },
];

fn golden() -> Value {
    serde_json::from_str(GOLDEN).expect("parse lambda golden")
}

fn cases(doc: &Value) -> &[Value] {
    doc["cases"].as_array().expect("golden cases array")
}

fn case_name(case: &Value) -> &str {
    case["name"].as_str().expect("case name")
}

fn floats(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .expect("float array")
        .iter()
        .map(|v| v.as_f64().expect("float value"))
        .collect()
}

fn matrix(value: &Value) -> Vec<Vec<f64>> {
    value
        .as_array()
        .expect("matrix rows")
        .iter()
        .map(floats)
        .collect()
}

fn fixed_vectors(value: &Value) -> Vec<Vec<i64>> {
    value
        .as_array()
        .expect("fixed vector array")
        .iter()
        .map(|row| {
            row.as_array()
                .expect("fixed row")
                .iter()
                .map(|v| v.as_i64().expect("fixed integer"))
                .collect()
        })
        .collect()
}

fn bits(value: &Value) -> u64 {
    u64::from_str_radix(value.as_str().expect("binary64 hex bits"), 16).unwrap()
}

fn residuals(case: &Value) -> [u64; 2] {
    core::array::from_fn(|i| bits(&case["lambda_residual_bits"][i]))
}

fn core_bits_for(name: &str) -> CoreBits {
    CORE_BITS
        .iter()
        .copied()
        .find(|bits| bits.name == name)
        .unwrap_or_else(|| panic!("missing frozen core bits for {name}"))
}

fn search_bits(result: &sidereon_core::ils::IlsResult) -> SearchBits {
    SearchBits {
        best: result.best_score.to_bits(),
        second: result.second_best_score.expect("runner-up score").to_bits(),
        ratio: result.ratio.to_bits(),
        status: result.fixed_status,
        candidates: result.candidates_evaluated,
    }
}

#[test]
fn lambda_search_matches_rtklib_golden_cases() {
    let doc = golden();

    for case in cases(&doc) {
        let name = case_name(case);
        let a = floats(&case["a"]);
        let q = matrix(&case["Q"]);
        let expected_fixed = fixed_vectors(&case["lambda_fixed"]);
        let expected_residuals = residuals(case);
        let expected_ratio = bits(&case["lambda_ratio_bits"]);

        let result = lambda_ils_search(&a, &q, RATIO_THRESHOLD)
            .unwrap_or_else(|err| panic!("{name}: LAMBDA search failed: {err:?}"));

        assert_eq!(
            result.fixed, expected_fixed[0],
            "{name}: LAMBDA selected a different integer vector than RTKLIB lambda()"
        );
        assert_eq!(
            result.best_score.to_bits(),
            expected_residuals[0],
            "{name} best score"
        );
        assert_eq!(
            result.second_best_score.unwrap().to_bits(),
            expected_residuals[1],
            "{name} runner-up score"
        );
        assert_eq!(result.ratio.to_bits(), expected_ratio, "{name} ratio");
        assert_eq!(
            result.fixed_status,
            f64::from_bits(expected_ratio) >= RATIO_THRESHOLD,
            "{name}: ratio-test status"
        );
    }
}

#[test]
fn bounded_search_regression_lock_in_regime() {
    let doc = golden();

    for case in cases(&doc).iter().filter(|case| case["in_regime"] == true) {
        let name = case_name(case);
        let a = floats(&case["a"]);
        let q = matrix(&case["Q"]);
        let expected_fixed = fixed_vectors(&case["lambda_fixed"]);

        let result = bounded_ils_search(&a, &q, RADIUS_CYCLES, CANDIDATE_LIMIT, RATIO_THRESHOLD)
            .unwrap_or_else(|err| panic!("{name}: bounded search failed: {err:?}"));

        assert_eq!(result.fixed, expected_fixed[0], "{name}: fixed vector");
        assert_eq!(search_bits(&result), core_bits_for(name).bounded, "{name}");
    }
}

fn exact_rational_fixture() -> Value {
    serde_json::from_str(EXACT_RATIONAL).expect("parse lambda exact-rational fixture")
}

fn floats_from_bits(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .expect("hex-bit array")
        .iter()
        .map(|v| f64::from_bits(bits(v)))
        .collect()
}

fn matrix_from_bits(value: &Value) -> Vec<Vec<f64>> {
    value
        .as_array()
        .expect("hex-bit matrix rows")
        .iter()
        .map(floats_from_bits)
        .collect()
}

fn fixed_vector(value: &Value) -> Vec<i64> {
    value
        .as_array()
        .expect("fixed integer vector")
        .iter()
        .map(|v| v.as_i64().expect("fixed integer"))
        .collect()
}

#[test]
fn lambda_exact_recovery_matches_exact_rational_fixture() {
    let doc = exact_rational_fixture();

    for case in cases(&doc) {
        let name = case_name(case);
        let a = floats_from_bits(&case["a_bits"]);
        let q = matrix_from_bits(&case["Q_bits"]);
        let expected_fixed = fixed_vector(&case["expected_fixed"]);
        let expected_best = bits(&case["best_score_bits"]);
        let expected_second = bits(&case["second_best_score_bits"]);
        let expected_ratio = bits(&case["ratio_bits"]);

        let result = lambda_ils_search(&a, &q, RATIO_THRESHOLD)
            .unwrap_or_else(|err| panic!("{name}: LAMBDA search failed: {err:?}"));

        assert_eq!(
            result.fixed, expected_fixed,
            "{name}: LAMBDA selected a different integer vector than exact rational optimum"
        );
        if let Some(suboptimal) = case.get("suboptimal_branch") {
            assert_ne!(
                result.fixed,
                fixed_vector(suboptimal),
                "{name}: LAMBDA returned the truncated suboptimal branch"
            );
        }
        assert_eq!(
            result.best_score.to_bits(),
            expected_best,
            "{name} best score"
        );
        assert_eq!(
            result.second_best_score.unwrap().to_bits(),
            expected_second,
            "{name} runner-up score"
        );
        assert_eq!(result.ratio.to_bits(), expected_ratio, "{name} ratio");
        assert_eq!(
            result.fixed_status,
            f64::from_bits(expected_ratio) >= RATIO_THRESHOLD,
            "{name}: ratio-test status"
        );
    }
}

#[test]
fn bounded_search_cannot_reach_the_strongly_correlated_rtklib_optimum() {
    let doc = golden();
    let case = cases(&doc)
        .iter()
        .find(|case| case_name(case) == "rtklib_utest2")
        .expect("rtklib_utest2 case");
    let a = floats(&case["a"]);
    let q = matrix(&case["Q"]);
    let expected_fixed = fixed_vectors(&case["lambda_fixed"]);
    let expected_residuals = residuals(case);

    let result = bounded_ils_search(&a, &q, RADIUS_CYCLES, CANDIDATE_LIMIT, RATIO_THRESHOLD)
        .expect("bounded search returns an in-box candidate");
    assert_ne!(
        result.fixed, expected_fixed[0],
        "the ±1 box must not claim the RTKLIB optimum"
    );
    assert!(result.best_score > f64::from_bits(expected_residuals[0]));
    assert_eq!(search_bits(&result), core_bits_for("rtklib_utest2").bounded);

    let wide = bounded_ils_search(&a, &q, 14, CANDIDATE_LIMIT, RATIO_THRESHOLD);
    assert!(matches!(
        wide,
        Err(IlsError::TooManyCandidates {
            evaluated: _,
            limit: CANDIDATE_LIMIT
        })
    ));
}

#[test]
fn lambda_matches_each_rtklib_relpos_search() {
    for (profile, epochs, searches) in [
        ("wtzz_static", 120, 115),
        ("wtzz_kinematic", 120, 108),
        ("wtzz_precise", 120, 115),
        ("wtzz_grec", 120, 117),
        // Demo5 applies the RINEX 3.05 missing dtaun sentinel as a GLONASS delay.
        // On the original navigation input, 94 epochs fail before relative positioning.
        ("wtzz_grec_sentinel", 120, 27),
        ("pasa_l1", 240, 254),
        ("pasa_l1l2", 240, 291),
    ] {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(format!("tests/fixtures/rtk/relpos/{profile}.json"));
        let doc: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let records = doc["epochs"].as_array().unwrap();
        assert_eq!(records.len(), epochs, "{profile}");
        let mut attempts = 0;
        let mut ratio = 0.0_f32;
        for epoch in records {
            let time = epoch["time"].as_str().unwrap();
            // A failed initial position leaves the previous ratio in sol_t.
            if epoch["result"] == 1 {
                ratio = 0.0;
            }
            for search in epoch["lambda"].as_array().unwrap() {
                let cycles = floats_from_bits(&search["cycles"]);
                let lower = floats_from_bits(&search["lower"]);
                let n = cycles.len();
                assert_eq!(lower.len(), n * (n + 1) / 2);
                // RTKLIB's LD reads only Q[i,j] for j <= i.
                let mut covariance = vec![vec![0.0; n]; n];
                for i in 0..n {
                    for j in 0..=i {
                        let entry = lower[i * (i + 1) / 2 + j];
                        covariance[i][j] = entry;
                        covariance[j][i] = entry;
                    }
                }
                assert_eq!(search["info"], 0, "{profile} {time}");
                let result = lambda_ils_search(&cycles, &covariance, RATIO_THRESHOLD)
                    .unwrap_or_else(|e| panic!("{profile} {time}: {e}"));
                assert_eq!(
                    result.fixed,
                    fixed_vector(&search["best_integers"]),
                    "{profile} {time}"
                );
                assert_eq!(
                    result.best_score.to_bits(),
                    bits(&search["scores"][0]),
                    "{profile} {time}"
                );
                assert_eq!(
                    result.second_best_score.unwrap().to_bits(),
                    bits(&search["scores"][1]),
                    "{profile} {time}"
                );
                ratio = if result.best_score > 0.0 {
                    (result.ratio as f32).min(999.9)
                } else {
                    0.0
                };
                attempts += 1;
            }
            let expected_ratio = u32::from_str_radix(epoch["ratio"].as_str().unwrap(), 16).unwrap();
            assert_eq!(ratio.to_bits(), expected_ratio, "{profile} {time}");
        }
        assert_eq!(attempts, searches, "{profile}");
    }
}
