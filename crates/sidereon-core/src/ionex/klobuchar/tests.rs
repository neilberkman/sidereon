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
    let val = significand * crate::astro::math::powi(2.0, exp2);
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
fn klobuchar_native_matches_rtklib_at_the_zero_norm_boundary() {
    let doc = rtklib_fixture();
    let cases = doc["klobuchar_instant"].as_array().expect("instant cases");
    let f_l1 = bits(&doc["constants"]["f_l1_hz_bits"]);
    for name in ["zero_coefficients", "zero_norm", "subnormal_squared_norm"] {
        let case = cases.iter().find(|c| c["name"] == name).expect(name);
        let params = super::super::KlobucharParams {
            alpha: bits4(&case["alpha_bits"]),
            beta: bits4(&case["beta_bits"]),
        };
        // Sunday noon gives the same GPS second of day and second of week.
        let delay = super::super::klobuchar_native(&params, 45.0, 0.0, 135.0, 30.0, 43_200.0, f_l1)
            .expect("valid Klobuchar inputs");
        assert_rtklib_bits(
            name,
            "L1 delay",
            delay,
            bits(&case["rtklib_delay_l1_m_bits"]),
        );
    }
}

#[test]
fn klobuchar_cutoffs_stay_zero_when_frequency_scaling_overflows() {
    use super::super::{ionosphere_delay, klobuchar_native, IonoModel, KlobucharParams};
    use crate::astro::time::model::{Instant, TimeScale};
    use crate::frame::Wgs84Geodetic;

    let params = KlobucharParams {
        alpha: [0.0; 4],
        beta: [0.0; 4],
    };
    // Both cutoffs give exactly zero metres at L1 and hence at any positive frequency.
    let hz = 1e-146;
    let horizon = klobuchar_native(&params, 0.0, 0.0, 0.0, 0.0, 43_200.0, hz).unwrap();
    assert_eq!(horizon.to_bits(), 0.0_f64.to_bits());
    let receiver = Wgs84Geodetic::new(0.0, 0.0, -1001.0).unwrap();
    let epoch = Instant::from_nanos(TimeScale::Gpst, 0);
    let model = IonoModel::Klobuchar(params);
    let below = ionosphere_delay(receiver, 0.5, 0.0, epoch, hz, &model).unwrap();
    assert_eq!(below.to_bits(), 0.0_f64.to_bits());
    assert!(ionosphere_delay(receiver, 0.5, 0.0, epoch, 0.0, &model).is_err());
}

#[test]
fn klobuchar_scaling_limit_regression_lock() {
    use super::super::{klobuchar_native, KlobucharParams};
    use crate::constants::F_L1_HZ;

    let params = KlobucharParams {
        alpha: [0.0; 4],
        beta: [0.0; 4],
    };
    let delay = |hz| klobuchar_native(&params, 80.0, 0.0, 0.0, 25.0, 50_400.0, hz);
    // RTKLIB zero_coefficients_scaling_limit gives 0x1.b0135391bd90bp+2 m
    // at L1. At `hz` RTKLIB's ratio and its square are finite and its product
    // rounds past MAX, so the delay is refused, although the exact product
    // with (1575420000 / hz)^2 is 0.45924 ULP below MAX. At the next lower
    // frequency that product is 1.63924 ULP above MAX. At the next higher
    // frequency RTKLIB's product is finite; these bits are a regression lock.
    let hz = 3.053_011_253_560_688e-145;
    let ratio = F_L1_HZ / hz;
    let l1 = f64::from_bits(0x401b_0135_391b_d90b);
    assert!((ratio * ratio).is_finite() && (l1 * (ratio * ratio)).is_infinite());
    assert!(matches!(delay(hz), Err(crate::Error::InvalidInput(_))));
    assert!(matches!(
        delay(hz.next_down()),
        Err(crate::Error::InvalidInput(_))
    ));
    assert_eq!(
        delay(hz.next_up()).unwrap().to_bits(),
        0x7fef_ffff_ffff_fffc
    );
}

#[test]
fn klobuchar_horizon_stays_zero_where_rtklib_carrier_scaling_overflows() {
    use super::super::{ionosphere_delay, klobuchar, klobuchar_native, IonoModel, KlobucharParams};
    use crate::astro::time::model::{Instant, TimeScale};
    use crate::constants::F_L1_HZ;
    use crate::frame::Wgs84Geodetic;

    // At 1e-145 Hz RTKLIB's SQR(FREQL1/freq) is infinite, and `rescode`
    // multiplies the zero `ionmodel` gives at the horizon by it.
    let hz = 1.0e-145;
    let ratio = F_L1_HZ / hz;
    assert!((ratio * ratio).is_infinite() && (0.0 * (ratio * ratio)).is_nan());
    let params = KlobucharParams {
        alpha: [0.1118e-7, -0.7451e-8, -0.5961e-7, 0.1192e-6],
        beta: [0.1167e6, -0.2294e6, -0.1311e6, 0.1049e7],
    };
    let model = IonoModel::Klobuchar(params);
    let receiver = Wgs84Geodetic::new(0.7, -1.2, 250.0).unwrap();
    let epoch = Instant::from_nanos(TimeScale::Gpst, 86_400_000_000_123);
    for (api, delay) in [
        (
            "klobuchar",
            klobuchar(&params, receiver, 0.0, 0.3, epoch, hz),
        ),
        (
            "klobuchar_native",
            klobuchar_native(&params, 40.0, -69.0, 17.0, 0.0, 43_200.0, hz),
        ),
        (
            "ionosphere_delay",
            ionosphere_delay(receiver, 0.0, 0.3, epoch, hz, &model),
        ),
    ] {
        let delay = delay.unwrap_or_else(|error| panic!("{api}: {error:?}"));
        assert_eq!(delay.to_bits(), 0.0_f64.to_bits(), "{api}: {delay:e}");
    }
    // Above the horizon the L1 delay is at least c * 5e-9 m, and on this
    // carrier more than MAX.
    for delay in [
        klobuchar(&params, receiver, 0.1, 0.3, epoch, hz),
        klobuchar_native(&params, 40.0, -69.0, 17.0, 0.1, 43_200.0, hz),
        ionosphere_delay(receiver, 0.1, 0.3, epoch, hz, &model),
    ] {
        assert!(
            matches!(delay, Err(crate::Error::InvalidInput(ref message))
                if message == "ionosphere_delay_m not finite"),
            "{delay:?}"
        );
    }
}

#[test]
fn klobuchar_l1_overflow_regression_lock() {
    use super::super::{klobuchar_native, KlobucharParams};

    let params = KlobucharParams {
        alpha: [1e300, 0.0, 0.0, 0.0],
        beta: [0.0; 4],
    };
    let delay = |hz| klobuchar_native(&params, 0.0, 0.0, 0.0, 90.0, 50_400.0, hz);
    // At zero phase and twice L1, the delay in metres is
    // 299792458 * (1 + 16 * 0.03^3) * (5e-9 + alpha[0]) / 4.
    assert_eq!(
        delay(3_150_840_000.0).unwrap().to_bits(),
        0x7fda_b1a6_224f_2ff4
    );
    assert!(delay(1_575_420_000.0).is_err());
    // At MAX Hz the squared ratio alone vanishes, but the product is normal.
    assert_eq!(delay(f64::MAX).unwrap().to_bits(), 0x03cc_bb8e_e9ae_2d44);
}

#[test]
fn klobuchar_amplitude_overflow_regression_lock() {
    use super::super::{klobuchar_native, KlobucharParams};

    // The amplitude MAX * (1 + phi_m) exceeds MAX at the northern clamp.
    // The carrier is 2^16 times L1, so the scale is exactly 2^-32.
    let params = KlobucharParams {
        alpha: [f64::MAX, f64::MAX, 0.0, 0.0],
        beta: [0.0; 4],
    };
    let hz = 1_575_420_000.0 * 65_536.0;
    let delay = klobuchar_native(&params, 80.0, 0.0, 0.0, 90.0, 50_400.0, hz).unwrap();
    assert_eq!(delay.to_bits(), 0x7fb9_b97f_4831_f138);
}

#[test]
fn klobuchar_period_cancellation_regression_lock() {
    use super::super::{klobuchar_native, KlobucharParams};
    use crate::constants::F_L1_HZ;

    // The period MAX * (-1 + phi_m + phi_m^2) is negative and clamps to
    // 72000 s. The midnight phase is -1.4 pi, so the zenith delay is
    // c * F * 5e-9. Twice L1 gives exactly a quarter of that delay.
    let params = KlobucharParams {
        alpha: [1e300, 0.0, 0.0, 0.0],
        beta: [-f64::MAX, f64::MAX, f64::MAX, 0.0],
    };
    for (hz, expected) in [
        (F_L1_HZ, 0x3ff7_fe66_e3ae_6ae2),
        (2.0 * F_L1_HZ, 0x3fd7_fe66_e3ae_6ae2),
    ] {
        let delay = klobuchar_native(&params, 80.0, 0.0, 0.0, 90.0, 0.0, hz).unwrap();
        assert_eq!(delay.to_bits(), expected);
    }
}

#[test]
fn klobuchar_amplitude_cancellation_regression_lock() {
    use super::super::{klobuchar_native, KlobucharParams};
    use crate::constants::F_L1_HZ;

    // At the northern clamp phi_m = 0.416 + 0.064 * cos(-1.617 * pi).
    // At zero phase the positive amplitude MAX * (1 - phi_m - phi_m^2)
    // contributes in full. With binary64 phi_m and c * F, the exact
    // product (c * F) * (5e-9 + amplitude) * 2^-32 gives the carrier delay.
    let params = KlobucharParams {
        alpha: [f64::MAX, -f64::MAX, -f64::MAX, 0.0],
        beta: [0.0; 4],
    };
    let hz = F_L1_HZ * 65_536.0;
    let delay = klobuchar_native(&params, 80.0, 0.0, 0.0, 90.0, 50_400.0, hz).unwrap();
    assert_eq!(delay.to_bits(), 0x7f9a_55b3_76ff_3425);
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

/// The fixture epoch moved by `weeks` whole GPS weeks, in its own representation.
fn moved_by_weeks(case: &Value, weeks: i64) -> crate::astro::time::model::Instant {
    use crate::astro::time::model::{Instant, JulianDateSplit, TimeScale};
    if let Some(nanos) = case.get("nanos").and_then(Value::as_i64) {
        let week_ns = 604_800 * 1_000_000_000_i128;
        return Instant::from_nanos(
            TimeScale::Gpst,
            i128::from(nanos) + i128::from(weeks) * week_ns,
        );
    }
    let jd_whole = bits(&case["jd_whole_bits"]);
    let days = (7 * weeks) as f64;
    let moved = jd_whole + days;
    assert_eq!(moved - days, jd_whole, "whole weeks move the split exactly");
    Instant::from_julian_date(
        TimeScale::Gpst,
        JulianDateSplit::new(moved, bits(&case["jd_fraction_bits"])).expect("valid split"),
    )
}

/// An epoch whole weeks after a fixture epoch, beyond the whole seconds RTKLIB's
/// `gtime_t` holds (about 2.9e11 years from J2000), has the fixture epoch's
/// remainder of whole seconds by one week and its fraction, so `klobuchar` and
/// `ionosphere_delay` give RTKLIB's delay at the fixture epoch.
#[test]
fn klobuchar_beyond_whole_seconds_keeps_the_rtklib_time_of_week() {
    let doc = rtklib_fixture();
    let f_l1 = bits(&doc["constants"]["f_l1_hz_bits"]);
    // 2e13 weeks is 1.2e19 s, past i64::MAX (9.2e18) whole seconds.
    let weeks = 20_000_000_000_000_i64;
    for case in doc["klobuchar_instant"]
        .as_array()
        .expect("klobuchar_instant")
    {
        let name = case["name"].as_str().expect("name");
        let epoch = moved_by_weeks(case, weeks);
        assert!(
            crate::astro::time::RtklibEpoch::from_instant(epoch).is_none(),
            "{name}: beyond gtime_t"
        );
        let tow = crate::astro::time::gps_time_of_week_of_instant(epoch).expect("finite epoch");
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
        let (el, az) = (bits(&case["el_rad_bits"]), bits(&case["az_rad_bits"]));
        let want = bits(&case["rtklib_delay_l1_m_bits"]);
        let delay = super::super::klobuchar(&params, receiver, el, az, epoch, f_l1)
            .expect("epoch beyond gtime_t is evaluated");
        assert_rtklib_bits(name, "L1 delay", delay, want);
        let dispatched = super::super::ionosphere_delay(
            receiver,
            el,
            az,
            epoch,
            f_l1,
            &super::super::IonoModel::Klobuchar(params),
        )
        .expect("epoch beyond gtime_t is evaluated");
        assert_rtklib_bits(name, "dispatched L1 delay", dispatched, want);
    }
}

/// Before the GPS origin RTKLIB `time2gpst` truncates the week toward zero, so
/// the seconds of week are negative. An epoch whole weeks before a pre-1980 epoch
/// that `gtime_t` holds, but beyond the whole seconds it holds, keeps that
/// epoch's seconds of week and delay. So do the epochs 10^28 ns and Julian date
/// 2e14 + 0.75 days, against the epochs whole weeks before them.
#[test]
fn klobuchar_far_epochs_keep_the_time_of_week_of_a_held_epoch() {
    use crate::astro::time::model::{Instant, JulianDateSplit, TimeScale};
    let doc = rtklib_fixture();
    let f_l1 = bits(&doc["constants"]["f_l1_hz_bits"]);
    let case = &doc["klobuchar_instant"][0];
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
    let (el, az) = (bits(&case["el_rad_bits"]), bits(&case["az_rad_bits"]));
    let delay = |epoch| super::super::klobuchar(&params, receiver, el, az, epoch, f_l1);

    let week_ns = 604_800 * 1_000_000_000_i128;
    let split = |jd_whole: f64, fraction: f64| {
        Instant::from_julian_date(
            TimeScale::Gpst,
            JulianDateSplit::new(jd_whole, fraction).expect("valid split"),
        )
    };
    // 1979-12-29 06:00:00.25 GPST, one week and 18 hours before the GPS origin
    // (seconds of week -64799.75), and a split Julian date in 1975.
    let held_nanos = -631_432_800_000_000_000_i128 + 250_000_000;
    let held = Instant::from_nanos(TimeScale::Gpst, held_nanos);
    assert_eq!(
        crate::astro::time::RtklibEpoch::from_instant(held)
            .expect("held epoch")
            .gps_time_of_week(),
        -64_799.75
    );
    let held_jd = (2_442_485.5, 1.0 / 3.0);
    let far_weeks = 20_000_000_000_000_i64;
    let pairs = [
        (
            Instant::from_nanos(TimeScale::Gpst, held_nanos),
            Instant::from_nanos(
                TimeScale::Gpst,
                held_nanos - i128::from(far_weeks) * week_ns,
            ),
        ),
        (
            split(held_jd.0, held_jd.1),
            split(held_jd.0 - (7 * far_weeks) as f64, held_jd.1),
        ),
        (
            Instant::from_nanos(
                TimeScale::Gpst,
                10_i128.pow(28) - 16_534_391_534_391 * week_ns,
            ),
            Instant::from_nanos(TimeScale::Gpst, 10_i128.pow(28)),
        ),
        (
            split(2.0e14 + 0.5 - (7 * 28_571_428_220_000_i64) as f64, 0.25),
            split(2.0e14 + 0.5, 0.25),
        ),
    ];
    for (held, far) in pairs {
        let held_epoch = crate::astro::time::RtklibEpoch::from_instant(held).expect("held epoch");
        assert!(crate::astro::time::RtklibEpoch::from_instant(far).is_none());
        let held_tow = held_epoch.gps_time_of_week();
        let far_tow = crate::astro::time::gps_time_of_week_of_instant(far).expect("finite epoch");
        assert_eq!(far_tow.to_bits(), held_tow.to_bits(), "{far:?}");
        let far_delay = delay(far).expect("far epoch is evaluated");
        assert_eq!(
            far_delay.to_bits(),
            delay(held).expect("held epoch").to_bits(),
            "{far:?}"
        );
        assert!(far_delay.is_finite() && far_delay > 0.0);
    }
}

/// The BeiDou model against the formulas of BDS-SIS-ICD-B1I-3.0, 5.2.4.7 evaluated with
/// 50 digits (`fixtures-generators/generate_beidou_klobuchar.py`): day and night, both
/// hemispheres, and sets that reach the limits of the amplitude and the period.
#[test]
fn beidou_delay_follows_the_interface_document() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/beidou_klobuchar_mpmath.json"
    );
    let text = std::fs::read_to_string(path).expect("fixture");
    let doc: Value = serde_json::from_str(&text).expect("JSON");
    let four = |value: &Value| -> [f64; 4] {
        core::array::from_fn(|i| value[i].as_f64().expect("coefficient"))
    };
    let rows = doc["rows"].as_array().expect("rows");
    assert_eq!(rows.len(), 480);
    let mut from_gps_form: f64 = 0.0;
    for row in rows {
        let number = |column: usize| row[column].as_f64().expect("number");
        let set = &doc["sets"][row[0].as_str().expect("set")];
        let params = super::super::KlobucharParams {
            alpha: four(&set["alpha"]),
            beta: four(&set["beta"]),
        };
        let receiver =
            crate::frame::Wgs84Geodetic::new(number(1), number(2), 0.0).expect("receiver");
        let (az, el, gps_tow_s) = (number(3), number(4), number(5) + 14.0);
        let expected = number(6);
        let found = super::beidou_klobuchar_b1i_m(&params, receiver, az, el, gps_tow_s);
        assert!(
            (found - expected).abs() <= 1.0e-13 * expected,
            "{row}: {found}"
        );
        let l1 = crate::constants::F_L1_HZ;
        let gps_form = super::klobuchar_unchecked(&params, receiver, az, el, gps_tow_s, l1);
        from_gps_form = from_gps_form.max((gps_form - expected).abs());

        // No delay at the horizon and far below the ellipsoid.
        let below =
            crate::frame::Wgs84Geodetic::new(number(1), number(2), -1_001.0).expect("receiver");
        for (receiver, el) in [(receiver, 0.0), (below, el)] {
            let none = super::beidou_klobuchar_b1i_m(&params, receiver, az, el, gps_tow_s);
            assert_eq!(none, 0.0);
        }
    }
    // The GPS form of the model is metres away for the same sets.
    assert!(from_gps_form > 2.0, "{from_gps_form}");
}

/// One instant has one delay, whatever time scale states it: the model takes GPS time.
#[test]
fn the_delay_does_not_depend_on_the_time_scale() {
    use crate::astro::time::model::{Instant, JulianDateSplit, TimeScale};
    let receiver = crate::frame::Wgs84Geodetic::new(0.4, 1.0, 0.0).expect("receiver");
    let params = super::super::KlobucharParams {
        alpha: [2.0e-8, 0.0, 0.0, 0.0],
        beta: [9.0e4, 0.0, 0.0, 0.0],
    };
    let l1 = crate::constants::F_L1_HZ;
    let delay = |scale, second_of_day: f64| {
        let split = JulianDateSplit::new(2_459_215.5, second_of_day / 86_400.0).expect("date");
        let epoch = Instant::from_julian_date(scale, split);
        let direct = super::super::klobuchar(&params, receiver, 0.7, 0.5, epoch, l1);
        let model = super::super::IonoModel::Klobuchar(params);
        let dispatched = super::super::ionosphere_delay(receiver, 0.7, 0.5, epoch, l1, &model);
        assert_eq!(direct, dispatched);
        direct.expect("a delay")
    };
    // 2021-01-01 07:00:05 GPST is 06:59:47 UTC.
    let of = |hour: f64, minute: f64, second: f64| hour * 3600.0 + minute * 60.0 + second;
    let expected = delay(TimeScale::Gpst, of(7.0, 0.0, 5.0));
    for (scale, second_of_day) in [
        (TimeScale::Gst, of(7.0, 0.0, 5.0)),
        (TimeScale::Qzsst, of(7.0, 0.0, 5.0)),
        (TimeScale::Utc, of(6.0, 59.0, 47.0)),
        (TimeScale::Glonasst, of(9.0, 59.0, 47.0)),
        (TimeScale::Bdt, of(6.0, 59.0, 51.0)),
        (TimeScale::Tai, of(7.0, 0.0, 24.0)),
        (TimeScale::Tt, of(7.0, 0.0, 56.184)),
    ] {
        let found = delay(scale, second_of_day);
        assert!((found - expected).abs() < 1.0e-9, "{scale:?}: {found}");
    }
    // The same label in UTC is another instant.
    let label = delay(TimeScale::Utc, of(7.0, 0.0, 5.0));
    assert!((label - expected).abs() > 1.0e-4, "{label}");
}
