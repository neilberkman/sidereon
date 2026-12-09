//! Klobuchar broadcast delay against RTKLIB `ionmodel` and IS-GPS-200 interval checks.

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

fn rtklib_fixture() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/rtklib_media.json");
    let raw = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    serde_json::from_str(&raw).expect("parse rtklib_media.json")
}

fn bits(value: &Value) -> f64 {
    let text = value.as_str().expect("hex-bit string");
    f64::from_bits(u64::from_str_radix(text.trim_start_matches("0x"), 16).expect("f64 bits"))
}

fn bits4(value: &Value) -> [f64; 4] {
    let values: Vec<f64> = value.as_array().expect("array").iter().map(bits).collect();
    values.try_into().expect("four coefficients")
}

fn assert_rtklib_bits(name: &str, what: &str, got: f64, want: f64) {
    assert_eq!(
        got.to_bits(),
        want.to_bits(),
        "{name} {what}: {} ({} ULP from RTKLIB {})",
        float_hex(got),
        ulp_distance(got, want),
        float_hex(want),
    );
}

#[test]
fn klobuchar_native_matches_rtklib_ionmodel() {
    let raw = std::fs::read_to_string(fixture_path()).expect("read klobuchar_golden.json");
    let golden: Value = serde_json::from_str(&raw).expect("parse klobuchar_golden.json");

    // The hexadecimal text of pi converts to binary64 and back unchanged.
    let probe = "0x1.921fb54442d18p+1";
    assert_eq!(float_hex(parse_hex_float(probe)), probe);

    let doc = rtklib_fixture();
    let cases = doc["klobuchar_native"]
        .as_array()
        .expect("klobuchar_native");
    let golden_cases = golden["cases"].as_array().expect("golden cases");
    assert_eq!(cases.len(), golden_cases.len());
    let f_l1 = bits(&doc["constants"]["f_l1_hz_bits"]);
    let f_b1i = hexf(&golden["constants"], "f_b1i");
    for (case, golden_case) in cases.iter().zip(golden_cases) {
        let name = case["name"].as_str().expect("name");
        assert_eq!(golden_case["name"], name);
        let params = super::super::KlobucharParams {
            alpha: bits4(&case["alpha_bits"]),
            beta: bits4(&case["beta_bits"]),
        };
        let delay = |frequency_hz| {
            super::super::klobuchar_native(
                &params,
                bits(&case["lat_deg_bits"]),
                bits(&case["lon_deg_bits"]),
                bits(&case["az_deg_bits"]),
                bits(&case["el_deg_bits"]),
                bits(&case["t_gps_s_bits"]),
                frequency_hz,
            )
            .expect("valid Klobuchar inputs")
        };
        let rtklib = bits(&case["rtklib_delay_l1_m_bits"]);
        assert_rtklib_bits(name, "L1 delay", delay(f_l1), rtklib);
        assert_inside_mpmath_interval(golden_case, "native_mpmath_delay_bounds", delay(f_l1));
        // RTKLIB `pntpos` scales the L1 delay by `SQR(FREQL1 / freq)`.
        let ratio = f_l1 / f_b1i;
        assert_rtklib_bits(name, "B1I delay", delay(f_b1i), rtklib * (ratio * ratio));
    }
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

fn fixture_instant(case: &Value) -> crate::astro::time::model::Instant {
    use crate::astro::time::model::{Instant, JulianDateSplit, TimeScale};
    if let Some(nanos) = case.get("nanos") {
        return Instant::from_nanos(TimeScale::Gpst, i128::from(nanos.as_i64().expect("nanos")));
    }
    Instant::from_julian_date(
        TimeScale::Gpst,
        JulianDateSplit::new(
            bits(&case["jd_whole_bits"]),
            bits(&case["jd_fraction_bits"]),
        )
        .expect("valid split Julian date"),
    )
}

#[test]
fn klobuchar_instant_matches_rtklib_ionmodel_and_time_of_week() {
    let raw = std::fs::read_to_string(fixture_path()).expect("read klobuchar_golden.json");
    let golden: Value = serde_json::from_str(&raw).expect("parse klobuchar_golden.json");
    let golden_cases: Vec<&Value> = golden["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .chain(golden["wrapper_cases"].as_array().expect("wrapper_cases"))
        .collect();

    let doc = rtklib_fixture();
    let cases = doc["klobuchar_instant"]
        .as_array()
        .expect("klobuchar_instant");
    assert!(cases.len() > golden_cases.len());
    let f_l1 = bits(&doc["constants"]["f_l1_hz_bits"]);
    let mut bounded = 0;
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let epoch = fixture_instant(case);
        let tow = crate::astro::time::RtklibEpoch::from_instant(epoch)
            .expect("epoch in whole seconds")
            .gps_time_of_week();
        assert_rtklib_bits(
            name,
            "time of week",
            tow,
            bits(&case["rtklib_gps_tow_s_bits"]),
        );

        let receiver = crate::frame::Wgs84Geodetic::new(
            bits(&case["lat_rad_bits"]),
            bits(&case["lon_rad_bits"]),
            bits(&case["height_m_bits"]),
        )
        .expect("valid receiver");
        let params = super::super::KlobucharParams {
            alpha: bits4(&case["alpha_bits"]),
            beta: bits4(&case["beta_bits"]),
        };
        let delay = super::super::klobuchar(
            &params,
            receiver,
            bits(&case["el_rad_bits"]),
            bits(&case["az_rad_bits"]),
            epoch,
            f_l1,
        )
        .expect("valid Klobuchar inputs");
        assert_rtklib_bits(
            name,
            "L1 delay",
            delay,
            bits(&case["rtklib_delay_l1_m_bits"]),
        );

        let model = super::super::IonoModel::Klobuchar(params);
        let dispatched = super::super::ionosphere_delay(
            receiver,
            bits(&case["el_rad_bits"]),
            bits(&case["az_rad_bits"]),
            epoch,
            f_l1,
            &model,
        )
        .expect("valid ionosphere inputs");
        assert_eq!(dispatched.to_bits(), delay.to_bits(), "{name}");

        if let Some(golden_case) = golden_cases.iter().find(|c| c["name"] == name) {
            assert_inside_mpmath_interval(golden_case, "wrapper_mpmath_delay_bounds", delay);
            bounded += 1;
        }
    }
    assert_eq!(bounded, golden_cases.len());
}

#[test]
fn klobuchar_components_carry_the_rtklib_delay() {
    let doc = rtklib_fixture();
    for case in doc["klobuchar_instant"]
        .as_array()
        .expect("klobuchar_instant")
    {
        let el = bits(&case["el_rad_bits"]);
        if el <= 0.0 || bits(&case["height_m_bits"]) < -1.0e3 {
            continue;
        }
        let tow = bits(&case["rtklib_gps_tow_s_bits"]);
        let components = klobuchar_l1_components(
            bits(&case["lat_rad_bits"]),
            bits(&case["lon_rad_bits"]),
            bits(&case["az_rad_bits"]),
            el,
            tow,
            bits4(&case["alpha_bits"]),
            bits4(&case["beta_bits"]),
        );
        let name = case["name"].as_str().expect("name");
        assert_rtklib_bits(
            name,
            "component delay",
            components.delay_l1_m,
            bits(&case["rtklib_delay_l1_m_bits"]),
        );
        assert!((0.0..86_400.0).contains(&components.t), "{name}");
    }
}
