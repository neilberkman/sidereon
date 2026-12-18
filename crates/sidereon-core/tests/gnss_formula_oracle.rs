#![cfg(sidereon_repo_tests)]

use serde_json::Value;
use sidereon_core::quality::{
    chi2_inv, pseudorange_variance, sigmas, weight_vector, PseudorangeVarianceModel,
    PseudorangeVarianceOptions, WeightEntry,
};

const GOLDEN: &str = include_str!("fixtures/sidereon_gnss_formula_golden.json");

fn parse_hex_float(s: &str) -> f64 {
    let (sign, body) = if let Some(rest) = s.strip_prefix('-') {
        (-1.0, rest)
    } else {
        (1.0, s)
    };
    let body = body
        .strip_prefix("0x")
        .unwrap_or_else(|| panic!("not a hex float (missing 0x): {s:?}"));
    let (mantissa, exponent) = body
        .split_once('p')
        .unwrap_or_else(|| panic!("not a hex float (missing p exponent): {s:?}"));
    let exponent: i32 = exponent
        .parse()
        .unwrap_or_else(|_| panic!("bad hex exponent in {s:?}"));
    let (whole, frac) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let mut value = u64::from_str_radix(whole, 16)
        .unwrap_or_else(|_| panic!("bad integer hex digits in {s:?}")) as f64;
    let mut scale = 1.0 / 16.0;
    for c in frac.chars() {
        let digit = c
            .to_digit(16)
            .unwrap_or_else(|| panic!("bad hex frac digit {c:?} in {s:?}"));
        value += digit as f64 * scale;
        scale /= 16.0;
    }
    sign * value
        * simba::scalar::ComplexField::powi(
            sidereon_core::astro::math::portable::Portable(2.0),
            exponent,
        )
        .0
}

fn hexf(v: &Value) -> f64 {
    parse_hex_float(v.as_str().expect("hex float string"))
}

fn assert_bits(actual: f64, expected: f64, label: &str) {
    assert_eq!(
        actual.to_bits(),
        expected.to_bits(),
        "{label}: actual={actual:?} expected={expected:?}"
    );
}

fn golden() -> Value {
    serde_json::from_str(GOLDEN).expect("parse GNSS formula golden")
}

#[test]
fn ionosphere_free_formula_regression_bits() {
    let doc = golden();
    let cases = doc["ionosphere_free"]["cases"]
        .as_array()
        .expect("ionosphere-free cases");
    assert_eq!(cases.len(), 3, "ionosphere-free cases must be complete");
    let phase_bits = [
        (0x4175_e837_d93b_3cba, 0x4175_e837_d93b_3cba),
        (0x4177_5803_d8d3_88ae, 0x4177_5803_d8d3_88aa),
        (0x4175_2edc_aa26_2836, 0x4175_2edc_aa26_2836),
    ];

    for (index, case) in cases.iter().enumerate() {
        let f1_hz = hexf(&case["f1_hz"]);
        let f2_hz = hexf(&case["f2_hz"]);
        let pr1_m = hexf(&case["pr1_m"]);
        let pr2_m = hexf(&case["pr2_m"]);
        let phase1_m = hexf(&case["phase1_m"]);
        let phase2_m = hexf(&case["phase2_m"]);
        let phi1_cycles = hexf(&case["phi1_cycles"]);
        let phi2_cycles = hexf(&case["phi2_cycles"]);

        assert_bits(
            sidereon_core::combinations::gamma(f1_hz, f2_hz).unwrap(),
            hexf(&case["gamma"]),
            &format!("case {index} gamma"),
        );
        assert_bits(
            sidereon_core::combinations::noise_amplification(f1_hz, f2_hz).unwrap(),
            hexf(&case["noise_amplification"]),
            &format!("case {index} noise_amplification"),
        );
        assert_bits(
            sidereon_core::combinations::ionosphere_free(pr1_m, pr2_m, f1_hz, f2_hz).unwrap(),
            hexf(&case["iono_free_m"]),
            &format!("case {index} iono_free_m"),
        );
        assert_bits(
            sidereon_core::combinations::ionosphere_free_phase_m(phase1_m, phase2_m, f1_hz, f2_hz)
                .unwrap(),
            f64::from_bits(phase_bits[index].0),
            &format!("case {index} iono_free_phase_m"),
        );
        assert_bits(
            sidereon_core::combinations::ionosphere_free_phase_cycles(
                phi1_cycles,
                phi2_cycles,
                f1_hz,
                f2_hz,
            )
            .unwrap(),
            f64::from_bits(phase_bits[index].1),
            &format!("case {index} iono_free_phase_from_cycles_m"),
        );
    }
}

#[test]
fn quality_formula_cases_match_golden() {
    let doc = golden();

    let variance_cases = doc["qc"]["variance_cases"]
        .as_array()
        .expect("variance cases");
    assert_eq!(variance_cases.len(), 5, "variance cases must be complete");
    for (index, case) in variance_cases.iter().enumerate() {
        let elevation_deg = hexf(&case["elevation_deg"]);
        let a_m = hexf(&case["a_m"]);
        let b_m = hexf(&case["b_m"]);
        let options = PseudorangeVarianceOptions::default();
        assert_eq!(
            a_m.to_bits(),
            options.a_m.to_bits(),
            "variance case {index} fixture a_m must match default"
        );
        assert_eq!(
            b_m.to_bits(),
            options.b_m.to_bits(),
            "variance case {index} fixture b_m must match default"
        );

        assert_bits(
            pseudorange_variance(elevation_deg, options).unwrap(),
            hexf(&case["variance_m2"]),
            &format!("variance case {index} variance_m2"),
        );

        let entries = vec![WeightEntry {
            satellite_id: "G01".to_string(),
            elevation_deg,
            cn0_dbhz: None,
        }];
        let sigma_by_sat = sigmas(&entries, options);
        let weights_by_sat = weight_vector(&entries, options);
        assert_bits(
            *sigma_by_sat.get("G01").expect("sigma for G01"),
            hexf(&case["sigma_m"]),
            &format!("variance case {index} sigma_m"),
        );
        assert_bits(
            *weights_by_sat.get("G01").expect("weight for G01"),
            hexf(&case["weight"]),
            &format!("variance case {index} weight"),
        );
    }

    let cn0_cases = doc["qc"]["cn0_cases"].as_array().expect("C/N0 cases");
    assert_eq!(cn0_cases.len(), 3, "C/N0 cases must be complete");
    for (index, case) in cn0_cases.iter().enumerate() {
        let elevation_deg = hexf(&case["elevation_deg"]);
        let cn0_dbhz = hexf(&case["cn0_dbhz"]);
        let cn0_scale = hexf(&case["cn0_scale"]);
        #[allow(clippy::field_reassign_with_default)]
        let options = {
            let mut options = PseudorangeVarianceOptions::default();
            options.model = PseudorangeVarianceModel::ElevationCn0;
            options.cn0_dbhz = Some(cn0_dbhz);
            options
        };
        assert_eq!(
            cn0_scale.to_bits(),
            options.cn0_scale_m2.to_bits(),
            "C/N0 case {index} fixture cn0_scale must match default"
        );

        assert_bits(
            pseudorange_variance(elevation_deg, options).unwrap(),
            hexf(&case["variance_m2"]),
            &format!("C/N0 case {index} variance_m2"),
        );
    }

    let chi2_cases = doc["qc"]["chi2_cases"]
        .as_array()
        .expect("chi-square cases");
    assert_eq!(chi2_cases.len(), 21, "chi-square cases must execute");
    for (index, case) in chi2_cases.iter().enumerate() {
        let p = hexf(&case["p"]);
        let dof = case["dof"].as_u64().expect("dof integer") as usize;
        assert_bits(
            chi2_inv(p, dof).unwrap(),
            hexf(&case["critical"]),
            &format!("chi-square case {index}"),
        );
    }
}
