//! Klobuchar broadcast-delay regression locks and IS-GPS-200 interval checks.

use std::path::PathBuf;

use serde_json::Value;

use super::klobuchar_l1_components;

/// Parse a hexadecimal floating-point string into the exact `f64`.
///
/// Every hex frac digit is 4 mantissa bits and f64 has 52, so the reconstruction
/// of a 13-digit fraction is exact (no rounding).
fn parse_hex_float(s: &str) -> f64 {
    let s = s.trim();
    let (neg, rest) = match s.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, s),
    };
    let rest = rest
        .strip_prefix("0x")
        .or_else(|| rest.strip_prefix("0X"))
        .unwrap_or_else(|| panic!("not a hex float (missing 0x): {s:?}"));

    let (mantissa, exp_str) = rest
        .split_once(['p', 'P'])
        .unwrap_or_else(|| panic!("not a hex float (missing p exponent): {s:?}"));
    let exp2: i32 = exp_str
        .parse()
        .unwrap_or_else(|_| panic!("bad binary exponent in {s:?}"));

    let (int_part, frac_part) = match mantissa.split_once('.') {
        Some((i, f)) => (i, f),
        None => (mantissa, ""),
    };

    let int_val: f64 = i64::from_str_radix(int_part, 16)
        .unwrap_or_else(|_| panic!("bad integer hex digits in {s:?}"))
        as f64;

    let mut frac_val = 0.0f64;
    let mut scale = 1.0f64 / 16.0;
    for c in frac_part.chars() {
        let d = c
            .to_digit(16)
            .unwrap_or_else(|| panic!("bad hex frac digit {c:?} in {s:?}"));
        frac_val += (d as f64) * scale;
        scale /= 16.0;
    }

    let significand = int_val + frac_val;
    let val = significand * 2.0f64.powi(exp2);
    if neg {
        -val
    } else {
        val
    }
}

/// ULP distance between two `f64`, using the monotone signed-integer mapping of
/// the IEEE-754 bit pattern. Returns `u64::MAX` for any NaN so a NaN never
/// silently reads as 0 ULP.
fn ulp_distance(a: f64, b: f64) -> u64 {
    if a.is_nan() || b.is_nan() {
        return u64::MAX;
    }
    ordered_i64(a).abs_diff(ordered_i64(b))
}

/// Map an `f64` to a sign-magnitude-ordered `i64` so adjacent floats differ by 1.
fn ordered_i64(x: f64) -> i64 {
    let bits = x.to_bits() as i64;
    if bits < 0 {
        i64::MIN - bits - 1
    } else {
        bits
    }
}

/// Render an `f64` as hexadecimal floating point for diagnostics.
fn float_hex(x: f64) -> String {
    if x == 0.0 {
        return if x.is_sign_negative() {
            "-0x0.0p+0".into()
        } else {
            "0x0.0p+0".into()
        };
    }
    let bits = x.to_bits();
    let sign = if (bits >> 63) & 1 == 1 { "-" } else { "" };
    let exp = ((bits >> 52) & 0x7ff) as i64;
    let mantissa = bits & 0x000f_ffff_ffff_ffff;
    let unbiased = exp - 1023;
    if unbiased >= 0 {
        format!("{sign}0x1.{mantissa:013x}p+{unbiased}")
    } else {
        format!("{sign}0x1.{mantissa:013x}p{unbiased}")
    }
}

fn fixture_path() -> PathBuf {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    crate_dir
        .join("tests/fixtures/klobuchar_golden.json")
        .canonicalize()
        .unwrap_or_else(|e| {
            panic!(
                "cannot locate tests/fixtures/klobuchar_golden.json from {}: {e}",
                crate_dir.display()
            )
        })
}

fn hexf(v: &Value, key: &str) -> f64 {
    parse_hex_float(
        v[key]
            .as_str()
            .unwrap_or_else(|| panic!("missing/non-string {key}")),
    )
}

fn hexf_array4(v: &Value, key: &str) -> [f64; 4] {
    let arr = v[key]
        .as_array()
        .unwrap_or_else(|| panic!("{key} not an array"));
    assert_eq!(arr.len(), 4, "{key} must have 4 elements");
    [
        parse_hex_float(arr[0].as_str().unwrap()),
        parse_hex_float(arr[1].as_str().unwrap()),
        parse_hex_float(arr[2].as_str().unwrap()),
        parse_hex_float(arr[3].as_str().unwrap()),
    ]
}

#[test]
fn klobuchar_native_regression_lock() {
    let raw = std::fs::read_to_string(fixture_path()).expect("read klobuchar_golden.json");
    let doc: Value = serde_json::from_str(&raw).expect("parse klobuchar_golden.json");

    // Self-check the hex-float parser/serialiser round-trips a known bit pattern,
    // including every significand digit.
    let probe = "0x1.921fb54442d18p+1"; // math.pi
    assert_eq!(
        float_hex(parse_hex_float(probe)),
        probe,
        "hex-float parser/serialiser round-trip is broken"
    );

    let cases = doc["cases"].as_array().expect("cases array");
    assert!(
        cases.len() >= 11,
        "expected the full branch matrix (>= 11 cases), found {}",
        cases.len()
    );

    // Each intermediate is checked, so a divergence is localised to one step.
    let components: &[&str] = &[
        "psi",
        "phi_i",
        "lambda_i",
        "phi_m",
        "t",
        "F",
        "AMP",
        "PER",
        "x",
        "t_iono",
        "delay_l1_m",
    ];

    let mut failures: Vec<String> = Vec::new();
    let mut checks = 0usize;

    for case in cases {
        let name = case["name"].as_str().unwrap_or("<unnamed>");
        let inp = &case["inputs"];
        let exp = &case["expect"];

        let got = klobuchar_l1_components(
            hexf(inp, "lat_deg"),
            hexf(inp, "lon_deg"),
            hexf(inp, "az_deg"),
            hexf(inp, "el_deg"),
            hexf(inp, "t_gps_s"),
            hexf_array4(inp, "alpha"),
            hexf_array4(inp, "beta"),
        );

        let actual = |c: &str| -> f64 {
            match c {
                "psi" => got.psi,
                "phi_i" => got.phi_i,
                "lambda_i" => got.lambda_i,
                "phi_m" => got.phi_m,
                "t" => got.t,
                "F" => got.f,
                "AMP" => got.amp,
                "PER" => got.per,
                "x" => got.x,
                "t_iono" => got.t_iono,
                "delay_l1_m" => got.delay_l1_m,
                other => panic!("unknown component {other}"),
            }
        };

        for &c in components {
            let want = parse_hex_float(
                exp[c]
                    .as_str()
                    .unwrap_or_else(|| panic!("case {name}: missing expected component {c}")),
            );
            let a = actual(c);
            let ulp = ulp_distance(a, want);
            checks += 1;
            if a.to_bits() != want.to_bits() {
                failures.push(format!(
                    "{name}.{c}: {ulp} ULP (rust={} ref={})",
                    float_hex(a),
                    exp[c].as_str().unwrap()
                ));
            }
        }

        assert_inside_mpmath_interval(case, "native_mpmath_delay_bounds", got.delay_l1_m);

        // Dispersive scaling to BeiDou B1I: `klobuchar_native` applies the
        // `(f_L1 / f)^2` factor to the L1 delay, so it must reproduce the golden's
        // `delay_b1i_m` bit-for-bit (the frequency is taken from the golden so the
        // test and recipe share the exact carrier f64).
        let f_b1i = parse_hex_float(doc["constants"]["f_b1i"].as_str().expect("constants.f_b1i"));
        let params = super::super::KlobucharParams {
            alpha: hexf_array4(inp, "alpha"),
            beta: hexf_array4(inp, "beta"),
        };
        let got_b1i = super::super::klobuchar_native(
            &params,
            hexf(inp, "lat_deg"),
            hexf(inp, "lon_deg"),
            hexf(inp, "az_deg"),
            hexf(inp, "el_deg"),
            hexf(inp, "t_gps_s"),
            f_b1i,
        )
        .expect("valid Klobuchar golden inputs");
        let want_b1i = parse_hex_float(
            exp["delay_b1i_m"]
                .as_str()
                .unwrap_or_else(|| panic!("case {name}: missing delay_b1i_m")),
        );
        let ulp = ulp_distance(got_b1i, want_b1i);
        checks += 1;
        if got_b1i.to_bits() != want_b1i.to_bits() {
            failures.push(format!(
                "{name}.delay_b1i_m: {ulp} ULP (rust={} ref={})",
                float_hex(got_b1i),
                exp["delay_b1i_m"].as_str().unwrap()
            ));
        }
    }

    assert!(checks > 0, "no components were checked - fixture empty?");
    assert!(
        failures.is_empty(),
        "Klobuchar Rust port diverged from the reference recipe on {} of {checks} components:\n  {}",
        failures.len(),
        failures.join("\n  ")
    );
}

fn assert_inside_mpmath_interval(case: &Value, field: &str, delay: f64) {
    let interval = &case[field];
    let lower = parse_hex_float(interval[0].as_str().unwrap());
    let upper = parse_hex_float(interval[1].as_str().unwrap());
    assert!(
        (lower..=upper).contains(&delay),
        "{} {field}: {delay} outside [{lower}, {upper}]",
        case["name"],
    );
}

#[test]
fn klobuchar_radian_instant_regression_lock() {
    use crate::astro::time::model::{Instant, JulianDateSplit, TimeScale};
    use crate::frame::Wgs84Geodetic;

    const REGRESSION_LOCKS: &[(&str, u64)] = &[
        ("zenith_midlat_day", 0x4001_f0ac_a5af_4b35),
        ("low_el_midlat_day", 0x4020_53b4_7600_845e),
        ("low_el_mask_5deg", 0x402d_66ee_a426_da8b),
        ("clamp_lat_pos", 0x400c_ba73_de8c_38a8),
        ("clamp_lat_neg", 0x400a_181f_b3d4_8687),
        ("night_floor", 0x4005_31c5_ac93_35d6),
        ("time_wrap_high", 0x4017_afbf_c41c_4135),
        ("time_wrap_low", 0x401c_4fe9_b0ec_cc6b),
        ("amp_clamp", 0x3ffe_23fb_c6e1_b8b7),
        ("equator_noon", 0x4015_1ab8_b5f0_3005),
        ("antimeridian_lon", 0x4007_787a_a1ec_c629),
        ("before_gps_midnight", 0x4006_f325_3de8_b55e),
        ("after_gps_midnight", 0x4005_31c5_ac93_35d6),
    ];

    let raw = std::fs::read_to_string(fixture_path()).unwrap();
    let doc: Value = serde_json::from_str(&raw).unwrap();
    let cases = doc["cases"].as_array().unwrap();
    let midnight_cases = doc["wrapper_cases"].as_array().unwrap();
    assert_eq!(cases.len() + midnight_cases.len(), REGRESSION_LOCKS.len());

    let bits = |value: &Value| u64::from_str_radix(value.as_str().unwrap(), 16).unwrap();
    for (case, &(name, expected)) in cases.iter().chain(midnight_cases).zip(REGRESSION_LOCKS) {
        assert_eq!(case["name"], name);
        let input = &case["wrapper_inputs"];
        let f = |key| f64::from_bits(bits(&input[key]));
        let receiver = Wgs84Geodetic::new(f("lat_rad"), f("lon_rad"), 0.0).unwrap();
        let epoch = Instant::from_julian_date(
            TimeScale::Gpst,
            JulianDateSplit::new(f("jd_whole"), f("jd_fraction")).unwrap(),
        );
        let params = super::super::KlobucharParams {
            alpha: hexf_array4(&case["inputs"], "alpha"),
            beta: hexf_array4(&case["inputs"], "beta"),
        };
        let delay = super::super::klobuchar(
            &params,
            receiver,
            f("el_rad"),
            f("az_rad"),
            epoch,
            hexf(&doc["constants"], "f_l1"),
        )
        .unwrap();

        assert_inside_mpmath_interval(case, "wrapper_mpmath_delay_bounds", delay);
        assert_eq!(delay.to_bits(), expected, "{name}");
    }
}
