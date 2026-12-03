#![cfg(sidereon_repo_tests)]

use serde_json::Value;
use sidereon_core::ephemeris::BroadcastEphemeris;
use sidereon_core::positioning::{
    solve_spp_from_rinex_obs, Corrections, Observation, RinexSppOptions, SolvePolicy,
};
use sidereon_core::quality::{
    chi2_inv, chi2_inv_accurate, chi2_inv_cephes, chi2_isf, chi2_isf_accurate, chi2_isf_cephes,
    fde, raim, residual_diagnostics, validate_receiver_solution, FdeError, FdeOptions,
    FdeSolveFailure, QualityError, RaimInput, RaimOptions, RaimSolution, RaimWeights,
    SolutionValidationError, SolutionValidationOptions,
};
use sidereon_core::rinex::observations::{ObservationFile, SignalPolicy};
use sidereon_core::{GnssSatelliteId, GnssSystem};
use std::path::PathBuf;

const SCIPY: &str = include_str!("fixtures/integrity_quality_scipy_skyfield.json");

fn reference_value(value: &Value) -> f64 {
    f64::from_bits(u64::from_str_radix(value.as_str().expect("binary64"), 16).unwrap())
}

fn fixture(parts: &[&str]) -> PathBuf {
    parts.iter().fold(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures"),
        |mut path, part| {
            path.push(part);
            path
        },
    )
}

fn real_solution() -> sidereon_core::positioning::ReceiverSolution {
    let obs = ObservationFile::parse(
        &std::fs::read_to_string(fixture(&[
            "obs",
            "ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx",
        ]))
        .unwrap(),
    )
    .unwrap();
    let nav = BroadcastEphemeris::from_nav(
        &std::fs::read_to_string(fixture(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"])).unwrap(),
    )
    .unwrap();
    let options = RinexSppOptions::new(SignalPolicy {
        codes: [(GnssSystem::Gps, vec!["C1C".to_string()])].into(),
    })
    .with_corrections(Corrections {
        ionosphere: true,
        troposphere: true,
    });
    solve_spp_from_rinex_obs(&nav, &obs, &options, false, SolvePolicy::default())
        .unwrap()
        .into_iter()
        .find_map(|epoch| epoch.solution.ok())
        .expect("real SPP solution")
}

#[test]
fn validation_rejects_nan_position() {
    let mut solution = real_solution();
    solution.position.x_m = f64::NAN;
    assert!(
        matches!(validate_receiver_solution(&solution,SolutionValidationOptions::default()),Err(SolutionValidationError::ImplausiblePosition(value)) if value.is_nan())
    );
}

#[test]
fn validation_rejects_nan_pdop() {
    let mut solution = real_solution();
    solution.dop.as_mut().unwrap().pdop = f64::NAN;
    let mut options = SolutionValidationOptions::default();
    options.max_pdop = Some(6.0);
    assert!(
        matches!(validate_receiver_solution(&solution,options),Err(SolutionValidationError::DegenerateGeometryPdop(value)) if value.is_nan())
    );
}

#[test]
fn overflowing_finite_residual_is_non_convergence() {
    let mut solution = real_solution();
    solution.residuals_m[0] = 1e200;
    assert!(
        matches!(validate_receiver_solution(&solution, SolutionValidationOptions::default()), Err(SolutionValidationError::NoConvergence(value)) if value.is_infinite())
    );
}

#[test]
fn all_zero_raim_residuals_have_no_worst_satellite() {
    let input = RaimInput {
        used_sats: (1..=6).map(|i| format!("G{i:02}")).collect(),
        residuals_m: vec![0.0; 6],
        variances_m2: Some(vec![1.0; 6]),
    };
    assert_eq!(
        raim(&input, &RaimOptions::default()).unwrap().worst_sat,
        None
    );
}

#[test]
fn raim_rejects_repeated_satellite_tokens_like_rtklib_rescode() {
    let input = RaimInput {
        used_sats: ["G01", "G01", "G02", "G03", "G04", "G05"]
            .map(str::to_string)
            .into(),
        residuals_m: vec![0.0; 6],
        variances_m2: Some(vec![1.0; 6]),
    };
    assert_eq!(
        raim(&input, &RaimOptions::default()),
        Err(QualityError::InvalidResiduals)
    );
}

#[test]
fn raim_refuses_overflowing_clock_count() {
    let input = RaimInput {
        used_sats: (1..=6).map(|i| format!("G{i:02}")).collect(),
        residuals_m: vec![0.0; 6],
        variances_m2: None,
    };
    let mut options = RaimOptions::default();
    options.weights = RaimWeights::Unit;
    options.n_systems = Some(isize::MAX);
    let result = std::panic::catch_unwind(|| raim(&input, &options));
    assert_eq!(
        result.expect("must not panic"),
        Err(QualityError::InvalidSystemCount)
    );
}

#[test]
fn residual_diagnostics_refuses_overflowing_parameter_count() {
    let result = residual_diagnostics(&[], None, usize::MAX, Some(1e-3)).unwrap();
    assert!(result.degrees_of_freedom < 0);
    assert_eq!(result.chi_square_threshold, None);
}

#[test]
fn raim_supports_integrity_probability_below_one_minus_rounding() {
    let fixture: Value = serde_json::from_str(SCIPY).expect("SciPy fixture");
    let oracle = &fixture["quality_edge_chi2"]["raim_tiny_tail"];
    let input = RaimInput {
        used_sats: (1..=6).map(|i| format!("G{i:02}")).collect(),
        residuals_m: vec![0.0; 6],
        variances_m2: Some(vec![1.0; 6]),
    };
    let mut options = RaimOptions::default();
    options.p_fa = reference_value(&oracle["p_fa_bits"]);
    let result = raim(&input, &options).expect("SciPy isf is finite");
    assert_eq!(result.dof, oracle["dof"].as_i64().unwrap() as isize);
    assert_eq!(
        result.threshold.unwrap().to_bits(),
        reference_value(&oracle["isf_bits"]).to_bits()
    );
}

#[test]
fn chi2_lower_tail_matches_scipy() {
    let fixture: Value = serde_json::from_str(SCIPY).expect("SciPy fixture");
    let cases = fixture["quality_edge_chi2"]["lower_tail"]
        .as_array()
        .unwrap();
    for case in cases {
        let p = reference_value(&case["p_bits"]);
        let dof = case["dof"].as_u64().unwrap() as usize;
        let scipy_expected = reference_value(&case["ppf_bits"]);
        let cephes_actual = chi2_inv_cephes(p, dof).unwrap();
        assert_eq!(
            cephes_actual.to_bits(),
            scipy_expected.to_bits(),
            "cephes {case}, actual={cephes_actual}"
        );
        let actual = chi2_inv(p, dof).unwrap();
        assert_eq!(actual.to_bits(), scipy_expected.to_bits(), "{case}");
        if case["underflowed"].as_bool().unwrap_or(false) {
            let accurate = chi2_inv_accurate(p, dof).unwrap();
            let mpmath = reference_value(&case["accurate_ppf_bits"]);
            // The compensated inverse has an eight-ULP error budget in this tail.
            assert!(
                accurate.to_bits().abs_diff(mpmath.to_bits()) <= 8,
                "{case}: actual={accurate:.17e} mpmath={mpmath:.17e}"
            );
        }
    }
}

#[test]
fn chi2_upper_tail_matches_scipy() {
    let fixture: Value = serde_json::from_str(SCIPY).unwrap();
    for case in fixture["quality_edge_chi2"]["upper_tail"]
        .as_array()
        .unwrap()
    {
        let p = reference_value(&case["p_bits"]);
        let dof = case["dof"].as_u64().unwrap() as usize;
        let expected = reference_value(&case["isf_bits"]);
        let cephes_actual = chi2_isf_cephes(p, dof).unwrap();
        assert_eq!(
            cephes_actual.to_bits(),
            expected.to_bits(),
            "cephes {case}, actual={cephes_actual}"
        );
        let actual = chi2_isf(p, dof).unwrap();
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "{case}, actual={actual}"
        );
        if case["underflowed"].as_bool().unwrap_or(false) {
            let accurate = chi2_isf_accurate(p, dof).unwrap();
            let mpmath = reference_value(&case["accurate_isf_bits"]);
            // The compensated inverse has an eight-ULP error budget in this tail.
            assert!(
                accurate.to_bits().abs_diff(mpmath.to_bits()) <= 8,
                "{case}: actual={accurate:.17e} mpmath={mpmath:.17e}"
            );
        }
    }
}

#[test]
fn chi2_smallest_positive_survival_probability_has_finite_quantile() {
    assert!(chi2_isf(f64::from_bits(1), 1).unwrap().is_finite());
}

#[test]
fn chi2_recovers_a_subnormal_quantile_after_log_of_zero_seed() {
    let p = 1.4e-162;
    // The leading term of 2 erf⁻¹(p)² is πp²/2. The next term is O(p⁴).
    assert_eq!(chi2_inv_cephes(p, 1).unwrap().to_bits(), 0);
    assert_eq!(chi2_inv(p, 1).unwrap().to_bits(), 1);
}

#[test]
fn chi2_quantiles_accept_only_the_finite_probability_endpoints() {
    for (quantile, zero, infinite) in [
        (chi2_inv as fn(_, _) -> _, 0.0, 1.0),
        (chi2_inv_accurate, 0.0, 1.0),
        (chi2_inv_cephes, 0.0, 1.0),
        (chi2_isf, 1.0, 0.0),
        (chi2_isf_accurate, 1.0, 0.0),
        (chi2_isf_cephes, 1.0, 0.0),
    ] {
        assert_eq!(quantile(zero, 1).unwrap().to_bits(), 0);
        for p in [infinite, f64::NAN, -0.1, 1.1] {
            assert_eq!(quantile(p, 1), Err(QualityError::InvalidProbability));
        }
        assert_eq!(quantile(zero, 0), Err(QualityError::InvalidDof));
        assert_eq!(quantile(0.5, 0), Err(QualityError::InvalidDof));
    }
}

#[test]
fn chi2_continued_fraction_corrections_match_scipy() {
    let doc: Value = serde_json::from_str(SCIPY).unwrap();
    let cases = &doc["quality_edge_chi2"]["continued_fraction_correction"];
    let upper = &cases["isf"];
    let lower = &cases["ppf"];
    for (actual, expected) in [
        (
            chi2_isf(
                reference_value(&upper["p_bits"]),
                upper["dof"].as_u64().unwrap() as usize,
            ),
            &upper["quantile_bits"],
        ),
        (
            chi2_inv(
                reference_value(&lower["p_bits"]),
                lower["dof"].as_u64().unwrap() as usize,
            ),
            &lower["quantile_bits"],
        ),
    ] {
        assert_eq!(
            actual.unwrap().to_bits(),
            reference_value(expected).to_bits()
        );
    }
}

#[test]
fn chi2_million_dof_matches_scipy() {
    let fixture: Value = serde_json::from_str(SCIPY).expect("SciPy fixture");
    for case in fixture["quality_edge_chi2"]["million_dof"]
        .as_array()
        .unwrap()
    {
        let expected = reference_value(&case["ppf_bits"]);
        let actual = chi2_inv(
            reference_value(&case["p_bits"]),
            case["dof"].as_u64().unwrap() as usize,
        )
        .unwrap();
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
}

#[derive(Clone, Debug)]
struct ThreeClockSolution {
    sats: Vec<String>,
    residuals: Vec<f64>,
    variances: Vec<f64>,
}
impl RaimSolution for ThreeClockSolution {
    fn raim_used_sats(&self) -> Vec<String> {
        self.sats.clone()
    }
    fn raim_residuals_m(&self) -> &[f64] {
        &self.residuals
    }
    fn raim_variances_m2(&self) -> Option<&[f64]> {
        Some(&self.variances)
    }
    fn raim_clock_count(&self) -> Option<usize> {
        Some(3)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Never;
impl FdeSolveFailure for Never {
    fn admits_exclusion_search(&self) -> bool {
        false
    }
}

#[test]
fn multi_clock_fde_requires_redundancy_after_exclusion() {
    let ids = [
        ("G", 1),
        ("G", 2),
        ("G", 3),
        ("E", 1),
        ("E", 2),
        ("C", 1),
        ("C", 2),
    ];
    let observations: Vec<_> = ids
        .iter()
        .map(|(s, p)| Observation {
            satellite_id: GnssSatelliteId::new(
                GnssSystem::from_letter(s.chars().next().unwrap()).unwrap(),
                *p,
            )
            .unwrap(),
            pseudorange_m: 0.0,
        })
        .collect();
    let solve = |remaining: &[Observation]| -> Result<ThreeClockSolution, Never> {
        let sats: Vec<_> = remaining
            .iter()
            .map(|o| o.satellite_id.to_string())
            .collect();
        let residuals = if remaining.len() == 7 {
            vec![100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        } else {
            vec![1e-9; remaining.len()]
        };
        Ok(ThreeClockSolution {
            sats,
            variances: vec![1.0; remaining.len()],
            residuals,
        })
    };
    assert!(matches!(
        fde(&observations, &FdeOptions::default(), solve),
        Err(FdeError::FaultUnresolved(_))
    ));
}
