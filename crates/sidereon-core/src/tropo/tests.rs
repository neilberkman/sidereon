//! Saastamoinen and Niell tropospheric delay against RTKLIB, plus regression locks.
//!
//! RTKLIB `tropmodel` pins the standard-atmosphere zenith delay and the slant
//! model `tropcorr` uses, and RTKLIB `tropmapf` (Niell, `IERS_MODEL` undefined)
//! pins the mapping factors and the day of year, all from
//! `tests/fixtures/rtklib_media.json`. RTKLIB takes no supplied meteorology, so
//! the zenith terms from supplied pressure, temperature and humidity, and the
//! slant delay composed from them, are regression locks in
//! `tests/fixtures/troposphere_golden.json`, checked per intermediate across the
//! branch matrix: elevations from zenith down past the Niell low range and the
//! at/below-horizon gate; equator / mid / high / polar / southern latitudes
//! exercising the latitude-interpolation nodes, clamps, and the southern
//! seasonal-phase offset; day-of-year at the cosine-phase extremes and a
//! fractional mid-year value; sea level, high altitude, below sea level, the
//! Met-path height-gate edges; and humidity, temperature, and pressure extremes.

use std::path::PathBuf;

use crate::astro::time::model::{Instant, JulianDateSplit, TimeScale};
use serde_json::Value;

use super::saastamoinen::{slant_components, standard_atmosphere};

/// Parse a hexadecimal float into the exact `f64`.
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
        i64::MIN - bits
    } else {
        bits
    }
}

/// Render an `f64` as a hexadecimal float for diagnostics.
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
        .join("tests/fixtures/troposphere_golden.json")
        .canonicalize()
        .unwrap_or_else(|e| {
            panic!(
                "cannot locate tests/fixtures/troposphere_golden.json from {}: {e}",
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

#[test]
fn troposphere_branch_matrix_regression_locks() {
    let raw = std::fs::read_to_string(fixture_path()).expect("read troposphere_golden.json");
    let doc: Value = serde_json::from_str(&raw).expect("parse troposphere_golden.json");

    // The hexadecimal text of pi converts to binary64 and back unchanged.
    let probe = "0x1.921fb54442d18p+1";
    assert_eq!(
        float_hex(parse_hex_float(probe)),
        probe,
        "hex-float parser/serialiser round-trip is broken"
    );

    let mut failures: Vec<String> = Vec::new();
    let mut checks = 0usize;

    // --- Slant cases (zenith + mapping + composed delay). ---
    let slant_cases = doc["slant_cases"].as_array().expect("slant_cases array");
    assert!(
        slant_cases.len() >= 22,
        "expected the full slant branch matrix (>= 22 cases), found {}",
        slant_cases.len()
    );

    let slant_components_keys: &[&str] = &[
        "e", "zhd_m", "zwd_m", "mh", "mw", "dm", "cosy", "y", "slant_m",
    ];

    for case in slant_cases {
        let name = case["name"].as_str().unwrap_or("<unnamed>");
        let inp = &case["inputs"];
        let exp = &case["expect"];

        // Radian angles and the fractional day-of-year are taken straight from
        // the fixture, as the kernel consumes them.
        let got = slant_components(
            hexf(inp, "el_rad"),
            crate::frame::Wgs84Geodetic::new(
                hexf(inp, "lat_rad"),
                hexf(inp, "lon_rad"),
                hexf(inp, "height_m"),
            )
            .expect("valid WGS84 geodetic position"),
            hexf(inp, "pressure_hpa"),
            hexf(inp, "temperature_k"),
            hexf(inp, "relative_humidity"),
            hexf(inp, "doy"),
        );

        let actual = |c: &str| -> f64 {
            match c {
                "e" => got.e,
                "zhd_m" => got.zhd_m,
                "zwd_m" => got.zwd_m,
                "mh" => got.mh,
                "mw" => got.mw,
                "dm" => got.dm,
                "cosy" => got.cosy,
                "y" => got.y,
                "slant_m" => got.slant_m,
                other => panic!("unknown component {other}"),
            }
        };

        for &c in slant_components_keys {
            let want = parse_hex_float(
                exp[c]
                    .as_str()
                    .unwrap_or_else(|| panic!("case {name}: missing expected component {c}")),
            );
            let a = actual(c);
            let ulp = ulp_distance(a, want);
            checks += 1;
            if ulp != 0 {
                failures.push(format!(
                    "slant {name}.{c}: {ulp} ULP (rust={} ref={})",
                    float_hex(a),
                    exp[c].as_str().unwrap()
                ));
            }
        }
    }

    // --- Standard-atmosphere helper family (P/T synthesis + height clamp). ---
    let std_cases = doc["standard_atmosphere_cases"]
        .as_array()
        .expect("standard_atmosphere_cases array");
    assert!(
        std_cases.len() >= 4,
        "expected the standard-atmosphere family (>= 4 cases), found {}",
        std_cases.len()
    );

    let std_keys: &[&str] = &["pressure_hpa", "temperature_k", "relative_humidity"];

    for case in std_cases {
        let name = case["name"].as_str().unwrap_or("<unnamed>");
        let inp = &case["inputs"];
        let exp = &case["expect"];

        let got = standard_atmosphere(hexf(inp, "height_m"), hexf(inp, "relative_humidity"));

        let actual = |c: &str| -> f64 {
            match c {
                "pressure_hpa" => got.pressure_hpa,
                "temperature_k" => got.temperature_k,
                "relative_humidity" => got.relative_humidity,
                other => panic!("unknown component {other}"),
            }
        };

        for &c in std_keys {
            let want = parse_hex_float(
                exp[c]
                    .as_str()
                    .unwrap_or_else(|| panic!("case {name}: missing expected component {c}")),
            );
            let a = actual(c);
            let ulp = ulp_distance(a, want);
            checks += 1;
            if ulp != 0 {
                failures.push(format!(
                    "std {name}.{c}: {ulp} ULP (rust={} ref={})",
                    float_hex(a),
                    exp[c].as_str().unwrap()
                ));
            }
        }
    }

    assert!(checks > 0, "no components were checked - fixture empty?");
    assert!(
        failures.is_empty(),
        "troposphere diverged on {} of {checks} components:\n  {}",
        failures.len(),
        failures.join("\n  ")
    );
}

/// Coverage for the PUBLIC `tropo_slant(epoch, ...)` wrapper, which the kernel
/// test above does not exercise (it feeds `doy` straight into
/// `slant_components`). The wrapper derives the day-of-year from `epoch`. Unlike
/// the ionosphere path there is no angle conversion (latitude stays in radians),
/// so when the epoch reconstructs the day-of-year exactly the public path is
/// bit-for-bit identical to the kernel/golden. This drives the `zenith_midlat`
/// case (day-of-year 28 -> 2000-01-28 00:00, reconstructed exactly) through the
/// public API and asserts 0 ULP against the golden, closing the coverage gap.
#[test]
fn tropo_public_wrapper_is_0_ulp_when_epoch_reconstructs_doy() {
    use crate::astro::time::model::{Instant, JulianDateSplit, TimeScale};

    let raw = std::fs::read_to_string(fixture_path()).expect("read troposphere_golden.json");
    let doc: Value = serde_json::from_str(&raw).expect("parse troposphere_golden.json");
    let cases = doc["slant_cases"].as_array().expect("slant_cases array");

    let case = cases
        .iter()
        .find(|c| c["name"].as_str() == Some("zenith_midlat"))
        .expect("zenith_midlat case present");
    let inp = &case["inputs"];

    // This reconstruction is only exact for an integer day-of-year at midnight;
    // assert that precondition so a fixture change can't silently invalidate it.
    assert_eq!(
        hexf(inp, "doy"),
        28.0,
        "test assumes zenith_midlat is day-of-year 28"
    );

    // 2000-01-28 00:00:00: JDN(noon) = 2451572, midnight boundary = 2451571.5.
    // fractional_day_of_year() maps this to exactly 28.0.
    let epoch = Instant::from_julian_date(
        TimeScale::Gpst,
        JulianDateSplit::new(2_451_571.5, 0.0).expect("valid split Julian date"),
    );

    let receiver = crate::frame::Wgs84Geodetic::new(
        hexf(inp, "lat_rad"),
        hexf(inp, "lon_rad"),
        hexf(inp, "height_m"),
    )
    .expect("valid WGS84 geodetic position");
    let met = super::Met::new(
        hexf(inp, "pressure_hpa"),
        hexf(inp, "temperature_k"),
        hexf(inp, "relative_humidity"),
    )
    .expect("valid troposphere met");

    let got = super::tropo_slant(hexf(inp, "el_rad"), receiver, met, epoch)
        .expect("valid public troposphere inputs");
    let want = parse_hex_float(case["expect"]["slant_m"].as_str().unwrap());

    assert_eq!(
        got.to_bits(),
        want.to_bits(),
        "public tropo_slant not 0-ULP: got={} want={}",
        float_hex(got),
        case["expect"]["slant_m"].as_str().unwrap()
    );
}

fn valid_tropo_receiver() -> crate::frame::Wgs84Geodetic {
    crate::frame::Wgs84Geodetic::new(45.0_f64.to_radians(), 8.0_f64.to_radians(), 400.0)
        .expect("valid WGS84 geodetic position")
}

fn valid_tropo_epoch() -> Instant {
    Instant::from_julian_date(
        TimeScale::Gpst,
        JulianDateSplit::new(2_451_571.5, 0.0).expect("valid split Julian date"),
    )
}

fn valid_tropo_met() -> super::Met {
    super::Met::new(1013.25, 288.15, 0.5).expect("valid troposphere met")
}

fn assert_invalid_input<T: core::fmt::Debug>(result: crate::Result<T>) {
    let err = result.expect_err("invalid troposphere input must be rejected");
    assert!(
        matches!(err, crate::error::Error::InvalidInput(_)),
        "expected InvalidInput, got {err:?}"
    );
}

#[test]
fn tropo_public_helpers_reject_invalid_domains() {
    let receiver = valid_tropo_receiver();
    let met = valid_tropo_met();
    let epoch = valid_tropo_epoch();
    let elevation = 30.0_f64.to_radians();

    assert_invalid_input(super::Met::new(f64::NAN, 288.15, 0.5));
    assert_invalid_input(super::Met::new(1013.25, 0.0, 0.5));
    assert_invalid_input(super::Met::new(1013.25, 288.15, 1.5));
    assert_invalid_input(super::Met::standard(f64::INFINITY, 0.5));
    assert_invalid_input(super::Met::standard(100.0, f64::NAN));
    assert_invalid_input(super::Met::standard(100_000.0, 0.5));

    assert_invalid_input(super::tropo_slant(f64::NAN, receiver, met, epoch));

    let bad_receiver = crate::frame::Wgs84Geodetic {
        lat_rad: f64::NAN,
        lon_rad: receiver.lon_rad,
        height_m: receiver.height_m,
    };
    assert_invalid_input(super::tropo_slant(elevation, bad_receiver, met, epoch));

    let west_antimeridian = crate::frame::Wgs84Geodetic {
        lat_rad: receiver.lat_rad,
        lon_rad: -core::f64::consts::PI,
        height_m: receiver.height_m,
    };
    super::tropo_slant(elevation, west_antimeridian, met, epoch)
        .expect("west antimeridian receiver is valid");

    let bad_lon_receiver = crate::frame::Wgs84Geodetic {
        lat_rad: receiver.lat_rad,
        lon_rad: -core::f64::consts::PI - 1.0e-12,
        height_m: receiver.height_m,
    };
    assert_invalid_input(super::tropo_slant(elevation, bad_lon_receiver, met, epoch));

    let bad_met = super::Met::new_unchecked(1013.25, f64::INFINITY, 0.5);
    assert_invalid_input(super::tropo_zenith(
        super::TropoModel::Saastamoinen,
        receiver,
        bad_met,
    ));

    let bad_epoch = Instant {
        scale: TimeScale::Gpst,
        repr: crate::astro::time::model::InstantRepr::JulianDate(JulianDateSplit {
            jd_whole: f64::NAN,
            fraction: 0.0,
        }),
    };
    assert_invalid_input(super::tropo_mapping(
        super::MappingModel::Niell,
        elevation,
        receiver,
        bad_epoch,
    ));

    let huge_epoch = Instant {
        scale: TimeScale::Gpst,
        repr: crate::astro::time::model::InstantRepr::JulianDate(JulianDateSplit {
            jd_whole: 1.0e20,
            fraction: 0.0,
        }),
    };
    assert_invalid_input(super::tropo_mapping(
        super::MappingModel::Niell,
        elevation,
        receiver,
        huge_epoch,
    ));

    let ancient_epoch = Instant {
        scale: TimeScale::Gpst,
        repr: crate::astro::time::model::InstantRepr::JulianDate(JulianDateSplit {
            jd_whole: 213.0,
            fraction: 0.0,
        }),
    };
    assert_invalid_input(super::tropo_mapping(
        super::MappingModel::Niell,
        elevation,
        receiver,
        ancient_epoch,
    ));
}

/// A solver probing an infeasible mid-iteration state must still get the legacy
/// zeroed delay for at-or-below-horizon slant calls, while the checked mapping
/// boundary rejects invalid mapping-factor domains instead of flooring or
/// clamping them.
#[test]
fn tropo_low_elevation_validity_is_checked() {
    use core::f64::consts::FRAC_PI_2;

    let receiver = valid_tropo_receiver();
    let met = valid_tropo_met();
    let epoch = valid_tropo_epoch();

    // --- tropo_slant: sub-horizon elevation and out-of-range height -> 0.0 ---
    for el in [(-5.0_f64).to_radians(), 0.0] {
        let got = super::tropo_slant(el, receiver, met, epoch)
            .expect("sub-horizon elevation must not error");
        assert_eq!(got, 0.0, "tropo_slant below the horizon must be exactly 0");
    }
    for height_m in [-200.0, 12_000.0] {
        let rx = crate::frame::Wgs84Geodetic {
            height_m,
            ..receiver
        };
        let got = super::tropo_slant(30.0_f64.to_radians(), rx, met, epoch)
            .expect("out-of-range height must not error");
        assert_eq!(
            got, 0.0,
            "tropo_slant outside the height range must be exactly 0"
        );
    }
    // Over-zenith elevation clamps to the zenith (bit-identical to el == pi/2).
    let over = super::tropo_slant(FRAC_PI_2 + 0.1, receiver, met, epoch).expect("over-zenith ok");
    let at_zenith = super::tropo_slant(FRAC_PI_2, receiver, met, epoch).expect("zenith ok");
    assert!(over.is_finite() && over > 0.0);
    assert_eq!(over.to_bits(), at_zenith.to_bits());

    // Niell's published NMF lower validity bound is 3 degrees. The checked API
    // pins the exact Rust f64 conversion and keeps the historical alias equal.
    assert_eq!(
        super::NIELL_MIN_MAPPING_ELEVATION_RAD.to_bits(),
        0x3faa_cee9_f37b_ebd6
    );
    assert_eq!(
        super::TROPO_MIN_MAPPING_ELEVATION_RAD.to_bits(),
        super::NIELL_MIN_MAPPING_ELEVATION_RAD.to_bits()
    );

    assert_invalid_input(super::tropo_mapping(
        super::MappingModel::Niell,
        0.0004_f64.to_radians(),
        receiver,
        epoch,
    ));
    assert_invalid_input(super::tropo_mapping(
        super::MappingModel::Vmf1 {
            ah: 0.0012,
            aw: 0.0006,
        },
        0.0004_f64.to_radians(),
        receiver,
        epoch,
    ));
    for el in [(-5.0_f64).to_radians(), 0.0] {
        assert_invalid_input(super::tropo_mapping(
            super::MappingModel::Niell,
            el,
            receiver,
            epoch,
        ));
    }

    // --- tropo_mapping: over-zenith elevation and invalid height are rejected ---
    assert_invalid_input(super::tropo_mapping(
        super::MappingModel::Niell,
        FRAC_PI_2 + 0.1,
        receiver,
        epoch,
    ));

    for height_m in [20_000.0, -200.0] {
        let rx = crate::frame::Wgs84Geodetic {
            height_m,
            ..receiver
        };
        assert_invalid_input(super::tropo_mapping(
            super::MappingModel::Niell,
            30.0_f64.to_radians(),
            rx,
            epoch,
        ));
    }

    // --- tropo_zenith: out-of-range height clamps to the nearest boundary ---
    for (height_m, boundary) in [
        (20_000.0, super::saastamoinen::MET_GATE_HI_M),
        (-200.0, super::saastamoinen::MET_GATE_LOW_M),
    ] {
        let rx = crate::frame::Wgs84Geodetic {
            height_m,
            ..receiver
        };
        let bnd = crate::frame::Wgs84Geodetic {
            height_m: boundary,
            ..receiver
        };
        let got = super::tropo_zenith(super::TropoModel::Saastamoinen, rx, met)
            .expect("out-of-range height zenith must not error");
        let want = super::tropo_zenith(super::TropoModel::Saastamoinen, bnd, met)
            .expect("boundary zenith ok");
        assert_eq!(got.dry_m.to_bits(), want.dry_m.to_bits());
        assert_eq!(got.wet_m.to_bits(), want.wet_m.to_bits());
    }
}

#[test]
fn tropo_mapping_keeps_the_civil_date_of_a_leap_label() {
    let leap = crate::bias::civil_datetime_instant(
        crate::ppp_corrections::CivilDateTime {
            year: 2016,
            month: 12,
            day: 31,
            hour: 23,
            minute: 59,
            second: 60.0,
        },
        TimeScale::Utc,
    )
    .unwrap();
    let calendar = Instant::from_utc_civil(2016, 12, 31, 23, 59, 60.0).unwrap();
    let mapping = |epoch| {
        super::tropo_mapping(
            super::MappingModel::Niell,
            30.0_f64.to_radians(),
            valid_tropo_receiver(),
            epoch,
        )
        .unwrap()
    };
    let expected = mapping(calendar);
    let actual = mapping(leap);
    assert_eq!(actual.dry.to_bits(), expected.dry.to_bits());
    assert_eq!(actual.wet.to_bits(), expected.wet.to_bits());
}

/// In-domain inputs (elevation in `[3 deg, pi/2]`, height in `[-100, 1e4]`) take the
/// identical public code path: the checked entries are bit-for-bit equal to the
/// underlying kernel, so validation only changes out-of-domain inputs.
#[test]
fn tropo_in_range_values_are_bit_unchanged() {
    let receiver = valid_tropo_receiver();
    let met = valid_tropo_met();
    let epoch = valid_tropo_epoch();
    let el = 30.0_f64.to_radians();
    let doy = super::fractional_day_of_year(epoch);

    // Mapping: public entry == direct Niell kernel at the same in-range inputs.
    let map = super::tropo_mapping(super::MappingModel::Niell, el, receiver, epoch)
        .expect("in-range mapping ok");
    let kernel_map =
        super::saastamoinen::niell_mapping(el, receiver.lat_rad, receiver.height_m, doy);
    assert_eq!(map.dry.to_bits(), kernel_map.mh.to_bits());
    assert_eq!(map.wet.to_bits(), kernel_map.mw.to_bits());

    // Zenith: public entry == direct Saastamoinen zenith kernel.
    let zen = super::tropo_zenith(super::TropoModel::Saastamoinen, receiver, met)
        .expect("in-range zenith ok");
    let kernel_zen = super::saastamoinen::zenith_delays(
        met.pressure_hpa,
        met.temperature_k,
        met.relative_humidity,
        receiver.lat_rad,
        receiver.height_m,
    );
    assert_eq!(zen.dry_m.to_bits(), kernel_zen.zhd_m.to_bits());
    assert_eq!(zen.wet_m.to_bits(), kernel_zen.zwd_m.to_bits());

    // Slant: public entry == direct composed slant kernel.
    let slant = super::tropo_slant(el, receiver, met, epoch).expect("in-range slant ok");
    let kernel_slant = slant_components(
        el,
        receiver,
        met.pressure_hpa,
        met.temperature_k,
        met.relative_humidity,
        doy,
    );
    assert_eq!(slant.to_bits(), kernel_slant.slant_m.to_bits());
}

fn fixture_path_named(parts: &[&str]) -> PathBuf {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.push("tests");
    path.push("fixtures");
    for part in parts {
        path.push(part);
    }
    path
}

fn bits_value(v: &Value) -> f64 {
    let bits = v.as_str().expect("hex-bit string");
    let hex = bits
        .strip_prefix("0x")
        .or_else(|| bits.strip_prefix("0X"))
        .unwrap_or(bits);
    f64::from_bits(u64::from_str_radix(hex, 16).expect("valid f64 bits"))
}

fn bits_array3(v: &Value) -> [f64; 3] {
    let values: Vec<f64> = v
        .as_array()
        .expect("hex-bit array")
        .iter()
        .map(bits_value)
        .collect();
    [values[0], values[1], values[2]]
}

struct ZwdXyzCase<'a> {
    case: &'a Value,
    satellite: [f64; 3],
    receiver: [f64; 3],
    lonlatalt: [f64; 3],
    options: super::ZwdSlantOptions,
    rtklib_elevation: f64,
}

fn zwd_xyz_cases(doc: &Value) -> Vec<ZwdXyzCase<'_>> {
    assert_eq!(doc["schema"], "gnss-tropo-zwd-v2");
    let cases = doc["cases"].as_array().expect("cases");
    assert!(!cases.is_empty());
    cases
        .iter()
        .map(|case| {
            let day = case["day_of_year"].as_u64().expect("day") as u16;
            ZwdXyzCase {
                case,
                satellite: bits_array3(&case["sat_xyz_bits"]),
                receiver: bits_array3(&case["receiver_xyz_bits"]),
                lonlatalt: bits_array3(&case["receiver_lonlatalt_bits"]),
                options: super::ZwdSlantOptions::new(
                    super::ZwdEpoch::new(0, day).expect("valid ZWD epoch"),
                    super::ZwdProfile::default(),
                )
                .expect("valid ZWD options"),
                rtklib_elevation: bits_value(&case["rtklib_elevation_bits"]),
            }
        })
        .collect()
}

fn read_zwd_xyz_fixture() -> Value {
    let raw = std::fs::read_to_string(fixture_path_named(&["tropo_zwd", "tropo_zwd.json"]))
        .expect("read tropo_zwd fixture");
    serde_json::from_str(&raw).expect("parse tropo_zwd fixture")
}

#[test]
fn zwd_xyz_uses_rtklib_elevation_and_the_exponential_profile() {
    // The elevation is RTKLIB's satazel to the bit. The delay is the
    // standard-atmosphere Saastamoinen hydrostatic delay plus the exponential
    // wet profile, both mapped by Niell. It must lie inside the generator's
    // mpmath interval for that model, and the exact bits are a regression lock.
    let doc = read_zwd_xyz_fixture();
    let cases = zwd_xyz_cases(&doc);
    assert_eq!(cases.len(), ZWD_XYZ_REGRESSION_LOCKS.len());
    for (case, &(name, lock)) in cases.iter().zip(ZWD_XYZ_REGRESSION_LOCKS) {
        assert_eq!(case.case["name"], name);
        let delta = core::array::from_fn(|i| case.satellite[i] - case.receiver[i]);
        let elevation = super::zwd::satazel_elevation(delta, case.lonlatalt);
        assert_eq!(
            elevation.to_bits(),
            case.rtklib_elevation.to_bits(),
            "{name}"
        );

        let delay =
            super::tropo_zwd_delay_xyz(case.options, &case.satellite, &case.receiver, |_| {
                case.lonlatalt
            })
            .expect("valid ZWD XYZ inputs");
        let bound = &case.case["exponential_delay_bounds"];
        let lower = bits_value(&bound[0]);
        let upper = bits_value(&bound[1]);
        assert!(
            (lower..=upper).contains(&delay),
            "{name}: delay {delay} outside [{lower}, {upper}]",
        );
        assert_eq!(delay.to_bits(), lock, "{name}: {:#018x}", delay.to_bits());
    }
}

#[test]
fn zwd_xyz_recovers_zenith_for_extreme_nonzero_rays() {
    let receiver = [6_378_137.0, 0.0, 0.0];
    let options = super::ZwdSlantOptions::new(
        super::ZwdEpoch::new(0, 100).unwrap(),
        super::ZwdProfile::default(),
    )
    .unwrap();
    let at = |satellite: &[f64; 3], receiver: &[f64; 3]| {
        super::tropo_zwd_delay_xyz(options, satellite, receiver, |_| [0.0; 3])
    };
    // Regression lock for collinear zenith rays. Their ZWD delay equals the
    // ordinary control's delay, and their elevation is π/2.
    let expected = at(&[20_200_000.0, 0.0, 0.0], &receiver).unwrap();
    assert_eq!(
        at(&[1e200, 0.0, 0.0], &receiver).unwrap().to_bits(),
        expected.to_bits()
    );
    assert_eq!(
        at(&[f64::MAX, 0.0, 0.0], &[-f64::MAX, 0.0, 0.0])
            .unwrap()
            .to_bits(),
        expected.to_bits(),
    );
    assert_eq!(
        super::zwd::satazel_elevation([f64::from_bits(1), 0.0, 0.0], [0.0; 3]).to_bits(),
        core::f64::consts::FRAC_PI_2.to_bits(),
    );
    assert_invalid_input(at(&receiver, &receiver));
    assert_invalid_input(at(&[0.0; 3], &receiver));
}

#[test]
fn rtklib_tropmodel_matches_rtklib_on_xyz_geometry() {
    // RTKLIB tropmodel at 70% relative humidity, as the single-point solver
    // evaluates it, from RTKLIB's own satazel elevation for each case. RTKLIB
    // returns zero at or below the horizon and outside [-100, 10000] m.
    let doc = read_zwd_xyz_fixture();
    for case in zwd_xyz_cases(&doc) {
        let [lon, lat, height] = case.lonlatalt;
        let receiver = crate::frame::Wgs84Geodetic {
            lat_rad: lat * core::f64::consts::PI / 180.0,
            lon_rad: lon * core::f64::consts::PI / 180.0,
            height_m: height,
        };
        let delay = super::rtklib_tropmodel_m(
            case.rtklib_elevation,
            receiver,
            crate::spp::RTKLIB_TROPOSPHERE_RELATIVE_HUMIDITY,
        );
        let expected = bits_value(&case.case["rtklib_delay_bits"]);
        assert_eq!(delay.to_bits(), expected.to_bits(), "{}", case.case["name"]);
    }
}

fn read_rtklib_media() -> Value {
    let raw = std::fs::read_to_string(fixture_path_named(&["rtklib_media.json"]))
        .expect("read rtklib_media fixture");
    serde_json::from_str(&raw).expect("parse rtklib_media fixture")
}

fn rtklib_receiver(case: &Value) -> crate::frame::Wgs84Geodetic {
    crate::frame::Wgs84Geodetic {
        lat_rad: bits_value(&case["lat_rad_bits"]),
        lon_rad: bits_value(&case["lon_rad_bits"]),
        height_m: bits_value(&case["height_m_bits"]),
    }
}

fn rtklib_instant(case: &Value) -> Instant {
    if let Some(nanos) = case.get("nanos") {
        return Instant::from_nanos(TimeScale::Gpst, i128::from(nanos.as_i64().expect("nanos")));
    }
    Instant::from_julian_date(
        TimeScale::Gpst,
        JulianDateSplit::new(
            bits_value(&case["jd_whole_bits"]),
            bits_value(&case["jd_fraction_bits"]),
        )
        .expect("valid split Julian date"),
    )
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
fn saastamoinen_zenith_matches_rtklib_tropmodel_at_the_zenith() {
    // RTKLIB tropmodel at an elevation of pi/2 maps each zenith term by
    // 1 / cos(0) = 1 and returns their sum; with no humidity the wet term is
    // zero and the sum is the hydrostatic term alone.
    let doc = read_rtklib_media();
    let cases = doc["tropmodel_zenith"]
        .as_array()
        .expect("tropmodel_zenith");
    assert!(cases.len() >= 200);
    let mut dry_cases = 0;
    for case in cases {
        let receiver = rtklib_receiver(case);
        let humidity = bits_value(&case["relative_humidity_bits"]);
        let name = format!(
            "lat {} height {} humidity {humidity}",
            receiver.lat_rad, receiver.height_m
        );
        let met = super::Met::standard(receiver.height_m, humidity).expect("standard atmosphere");
        let zenith = super::tropo_zenith(super::TropoModel::Saastamoinen, receiver, met)
            .expect("in-range zenith delay");
        let want = bits_value(&case["rtklib_delay_m_bits"]);
        assert_rtklib_bits(&name, "dry + wet", zenith.dry_m + zenith.wet_m, want);
        if humidity == 0.0 {
            assert_eq!(zenith.wet_m.to_bits(), 0, "{name}");
            assert_rtklib_bits(&name, "dry", zenith.dry_m, want);
            dry_cases += 1;
        }
    }
    assert!(dry_cases >= 40);
}

#[test]
fn rtklib_tropmodel_matches_rtklib_on_slant_cases() {
    let doc = read_rtklib_media();
    for case in doc["tropmodel_slant"].as_array().expect("tropmodel_slant") {
        let name = case["name"].as_str().expect("name");
        let delay = super::rtklib_tropmodel_m(
            bits_value(&case["el_rad_bits"]),
            rtklib_receiver(case),
            bits_value(&case["relative_humidity_bits"]),
        );
        assert_rtklib_bits(
            name,
            "delay",
            delay,
            bits_value(&case["rtklib_delay_m_bits"]),
        );
    }
}

#[test]
fn niell_mapping_and_day_of_year_match_rtklib_tropmapf() {
    let doc = read_rtklib_media();
    let cases = doc["niell"].as_array().expect("niell");
    assert!(cases.len() >= 30);
    let mut public = 0;
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let receiver = rtklib_receiver(case);
        let elevation = bits_value(&case["el_rad_bits"]);
        let epoch = rtklib_instant(case);
        assert_rtklib_bits(
            name,
            "day of year",
            super::fractional_day_of_year(epoch),
            bits_value(&case["rtklib_day_of_year_bits"]),
        );
        let dry = bits_value(&case["rtklib_dry_bits"]);
        let wet = bits_value(&case["rtklib_wet_bits"]);
        let mapping =
            super::tropo_mapping_unchecked(super::MappingModel::Niell, elevation, receiver, epoch);
        assert_rtklib_bits(name, "dry", mapping.dry, dry);
        assert_rtklib_bits(name, "wet", mapping.wet, wet);

        // The checked entry gives the same bits wherever it accepts the inputs.
        if (super::NIELL_MIN_MAPPING_ELEVATION_RAD..=core::f64::consts::FRAC_PI_2)
            .contains(&elevation)
            && (-100.0..=10_000.0).contains(&receiver.height_m)
        {
            let checked =
                super::tropo_mapping(super::MappingModel::Niell, elevation, receiver, epoch)
                    .expect("in-domain Niell mapping");
            assert_rtklib_bits(name, "checked dry", checked.dry, dry);
            assert_rtklib_bits(name, "checked wet", checked.wet, wet);
            public += 1;
        }
    }
    assert!(public >= 20);
}

/// Nanoseconds in one Gregorian 400-year cycle of 146,097 days.
const GREGORIAN_CYCLE_NS: i128 = 146_097 * 86_400 * 1_000_000_000;

/// The fixture epoch moved by whole Gregorian 400-year cycles, which move no
/// calendar date or time of day: a split Julian date by whole days in
/// `jd_whole`, nanoseconds by whole seconds.
fn rtklib_instant_moved_by_gregorian_cycles(case: &Value, cycles: i64) -> Instant {
    if let Some(nanos) = case.get("nanos") {
        let nanos = i128::from(nanos.as_i64().expect("nanos"));
        return Instant::from_nanos(
            TimeScale::Gpst,
            nanos + i128::from(cycles) * GREGORIAN_CYCLE_NS,
        );
    }
    let days = cycles * 146_097;
    let jd_whole = bits_value(&case["jd_whole_bits"]);
    let moved = jd_whole + days as f64;
    assert_eq!(moved - days as f64, jd_whole, "whole-day move is exact");
    Instant::from_julian_date(
        TimeScale::Gpst,
        JulianDateSplit::new(moved, bits_value(&case["jd_fraction_bits"]))
            .expect("valid split Julian date"),
    )
}

#[test]
fn niell_mapping_keeps_the_rtklib_day_of_year_for_years_beyond_i32() {
    // RTKLIB `time2doy` and `tropmapf` cover only 1970 to 2099, so no RTKLIB
    // value exists for these years. A 400-year cycle moves no calendar date, so
    // `time2doy`'s definition, the seconds since January 1 of the epoch's year,
    // gives each moved epoch the fixture epoch's day of year, and the mapping
    // its factors. The fixture years 2000 to 2020 move to 2,147,484,000 through
    // 2,147,484,020 (past `i32::MAX`), -2,147,484,400 through -2,147,484,380
    // (before `i32::MIN`), about +-4.0e9, and about +-2.8e11, where the whole
    // seconds near the end of `i64`.
    let doc = read_rtklib_media();
    let cases = doc["niell"].as_array().expect("niell");
    let mut public = 0;
    for cycles in [
        5_368_705,
        -5_368_716,
        10_000_000,
        -10_000_000,
        700_000_000,
        -700_000_000,
    ] {
        for case in cases {
            let name = format!("{} + {cycles} cycles", case["name"].as_str().expect("name"));
            let receiver = rtklib_receiver(case);
            let elevation = bits_value(&case["el_rad_bits"]);
            let epoch = rtklib_instant_moved_by_gregorian_cycles(case, cycles);
            assert_rtklib_bits(
                &name,
                "day of year",
                super::fractional_day_of_year(epoch),
                bits_value(&case["rtklib_day_of_year_bits"]),
            );
            let dry = bits_value(&case["rtklib_dry_bits"]);
            let wet = bits_value(&case["rtklib_wet_bits"]);
            let mapping = super::tropo_mapping_unchecked(
                super::MappingModel::Niell,
                elevation,
                receiver,
                epoch,
            );
            assert_rtklib_bits(&name, "dry", mapping.dry, dry);
            assert_rtklib_bits(&name, "wet", mapping.wet, wet);

            // The checked entry takes these years as nanoseconds, for every
            // fixture epoch held as a whole number of nanoseconds.
            let (whole, fraction) =
                crate::astro::time::RtklibEpoch::from_instant(rtklib_instant(case))
                    .expect("fixture epoch is held")
                    .parts();
            let nanos = match case.get("nanos") {
                Some(nanos) => Some(i128::from(nanos.as_i64().expect("nanos"))),
                None => (fraction == 0.0).then(|| i128::from(whole) * 1_000_000_000),
            };
            if let Some(nanos) = nanos.filter(|_| {
                (super::NIELL_MIN_MAPPING_ELEVATION_RAD..=core::f64::consts::FRAC_PI_2)
                    .contains(&elevation)
                    && (-100.0..=10_000.0).contains(&receiver.height_m)
            }) {
                let epoch = Instant::from_nanos(
                    TimeScale::Gpst,
                    nanos + i128::from(cycles) * GREGORIAN_CYCLE_NS,
                );
                let checked =
                    super::tropo_mapping(super::MappingModel::Niell, elevation, receiver, epoch)
                        .expect("in-domain Niell mapping");
                assert_rtklib_bits(&name, "checked dry", checked.dry, dry);
                assert_rtklib_bits(&name, "checked wet", checked.wet, wet);
                public += 1;
            }
        }
    }
    assert_eq!(public, 6 * 25);
}

#[test]
fn niell_checked_mapping_domain_boundaries_match_rtklib() {
    // The 3-degree lower bound, a mid elevation and the zenith, at 45 degrees
    // latitude, 400 m and day of year 28.
    let doc = read_rtklib_media();
    let cases = doc["niell"].as_array().expect("niell");
    for name in ["minimum_mapping_elevation", "mid_latitude", "zenith"] {
        let case = cases
            .iter()
            .find(|case| case["name"] == name)
            .unwrap_or_else(|| panic!("{name} case"));
        let elevation = bits_value(&case["el_rad_bits"]);
        if name == "minimum_mapping_elevation" {
            assert_eq!(
                elevation.to_bits(),
                super::NIELL_MIN_MAPPING_ELEVATION_RAD.to_bits()
            );
        }
        let epoch = rtklib_instant(case);
        assert_eq!(epoch, valid_tropo_epoch());
        let mapping = super::tropo_mapping(
            super::MappingModel::Niell,
            elevation,
            rtklib_receiver(case),
            epoch,
        )
        .expect("in-domain Niell mapping");
        assert_eq!(
            rtklib_receiver(case).height_m,
            valid_tropo_receiver().height_m
        );
        assert_rtklib_bits(
            name,
            "dry",
            mapping.dry,
            bits_value(&case["rtklib_dry_bits"]),
        );
        assert_rtklib_bits(
            name,
            "wet",
            mapping.wet,
            bits_value(&case["rtklib_wet_bits"]),
        );
    }
}

#[test]
fn zwd_xyz_rejects_missing_satellite_position() {
    let options = super::ZwdSlantOptions::new(
        super::ZwdEpoch::new(0, 120).unwrap(),
        super::ZwdProfile::default(),
    )
    .unwrap();
    let satellite = [0.0, -0.0, 0.0];
    let receiver = [6_378_137.0, 0.0, 0.0];
    let geodetic = |_: &[f64; 3]| [0.0; 3];
    let result = super::tropo_zwd_delay_xyz(options, &satellite, &receiver, geodetic);
    assert!(
        matches!(result, Err(crate::Error::InvalidInput(message)) if message == "sat_xyz degenerate")
    );
}

#[test]
fn zenith_wet_delay_recovers_when_the_exponential_alone_is_out_of_range() {
    // mpmath 1.4.1 at 50 digits, for the binary64 sea-level delays given:
    // 1e-300 * exp(800) and 1e300 * exp(-1000).
    const OVERFLOW_REFERENCE: f64 = 2.726_374_572_112_566_8e47;
    const UNDERFLOW_REFERENCE: f64 = 5.075_958_897_549_457e-135;
    // The recovery evaluates exp(log(base) + exponent). log is within one ULP
    // of |log(base)| < 1024, so within 2^-43 absolute; the sum adds at most
    // half an ULP of a value below 512, 2^-45; exp adds 2^-52 relative and
    // the stored reference 2^-53. The relative error is below 2^-42.
    #[allow(clippy::disallowed_methods)] // literal exponent
    let bound = 2.0_f64.powi(-42);
    let profile = |sea_level, scale_height| super::ZwdProfile {
        altitude_clamp: super::AltitudeClamp {
            min_m: -1000.0,
            max_m: 1000.0,
        },
        sea_level_zenith_wet_delay_m: sea_level,
        wet_scale_height_m: scale_height,
    };
    let receiver = |height_m| crate::frame::Wgs84Geodetic {
        lat_rad: 0.5,
        lon_rad: 0.25,
        height_m,
    };
    let met = super::Met {
        pressure_hpa: 1013.25,
        temperature_k: 288.15,
        relative_humidity: 0.5,
    };
    let zenith_wet = |sea_level: f64, scale_height: f64, height_m: f64| {
        super::tropo_zenith(
            super::TropoModel::ZwdAltitudeScaled(profile(sea_level, scale_height)),
            receiver(height_m),
            met,
        )
        .map(|delay| delay.wet_m)
    };

    for (sea_level, scale_height, height_m, reference) in [
        (1e-300, 1.0, -800.0, OVERFLOW_REFERENCE),
        (1e300, 1.0, 1000.0, UNDERFLOW_REFERENCE),
    ] {
        let delay = super::zwd_zenith_wet_delay(profile(sea_level, scale_height), height_m)
            .expect("representable wet delay");
        assert!(
            ((delay - reference) / reference).abs() <= bound,
            "{sea_level:e} m at {height_m} m: {delay:e}, reference {reference:e}"
        );
    }
    // `tropo_zenith` evaluates at most 100 m below the ellipsoid, so a
    // 0.125 m scale height produces the same exponent of 800.
    let delay = zenith_wet(1e-300, 0.125, -100.0).expect("representable wet delay");
    assert!(((delay - OVERFLOW_REFERENCE) / OVERFLOW_REFERENCE).abs() <= bound);

    for sea_level in [0.0, -0.0] {
        let delay = super::zwd_zenith_wet_delay(profile(sea_level, 1.0), -800.0).unwrap();
        assert_eq!(delay.to_bits(), sea_level.to_bits());
        let delay = zenith_wet(sea_level, 0.125, -100.0).unwrap();
        assert_eq!(delay.to_bits(), sea_level.to_bits());
    }

    assert_invalid_input(super::zwd_zenith_wet_delay(profile(1e300, 1.0), -800.0));
    assert_invalid_input(zenith_wet(1e300, 0.125, -100.0));
}

#[test]
fn zwd_public_helpers_reject_invalid_inputs() {
    assert_invalid_input(super::ZwdEpoch::new(0, 0));
    assert_invalid_input(super::ZwdEpoch::new(0, 367));

    let profile = super::ZwdProfile::default();
    assert_invalid_input(super::ZwdSlantOptions::new(
        super::ZwdEpoch {
            unix_nanos: 0,
            day_of_year: 120,
        },
        super::ZwdProfile {
            wet_scale_height_m: f64::NAN,
            ..profile
        },
    ));
    assert_invalid_input(super::zwd_zenith_wet_delay(
        super::ZwdProfile {
            altitude_clamp: super::AltitudeClamp {
                min_m: 10.0,
                max_m: -10.0,
            },
            ..profile
        },
        100.0,
    ));
    assert_invalid_input(super::zwd_zenith_wet_delay(profile, f64::INFINITY));

    assert_invalid_input(super::zwd::niell_mapping_function(
        30.0_f64.to_radians(),
        91.0,
        120,
        100.0,
    ));

    let options = super::ZwdSlantOptions::new(
        super::ZwdEpoch::new(0, 120).expect("valid ZWD epoch"),
        profile,
    )
    .expect("valid ZWD options");
    let sat = [20_000_000.0, 1_000_000.0, 2_000_000.0];
    let rx = [6_300_000.0, 0.0, 0.0];
    assert_invalid_input(super::tropo_zwd_delay_xyz(
        options,
        &[f64::NAN, sat[1], sat[2]],
        &rx,
        |_| [0.0, 0.0, 0.0],
    ));
    assert_invalid_input(super::tropo_zwd_delay_xyz(options, &rx, &rx, |_| {
        [0.0, 0.0, 0.0]
    }));
    assert_invalid_input(super::tropo_zwd_delay_xyz(options, &sat, &rx, |_| {
        [0.0, f64::NAN, 0.0]
    }));
}

/// Verifies site-wise VMF1 against 100-digit arithmetic from the published
/// VMF1 mapping-function equations (Böhm, Werl, and Schuh 2006; Petit and
/// Luzum, eds., *IERS Conventions (2010)*) with the continuous
/// 1980-referenced seasonal day count `d = MJD - 44238` across both
/// hemispheres, equator, poles, leap and non-leap years, seasonal extrema,
/// years far from 1980, elevations from 3 deg to 90 deg, and extreme `a`
/// coefficients.
#[test]
fn vmf1_matches_published_equations_at_high_precision() {
    #[allow(clippy::type_complexity)]
    const CASES: &[(
        &str,
        (i32, i32, i32, f64),
        f64,
        f64,
        f64,
        f64,
        f64,
        f64,
        f64,
    )] = &[
        (
            "north_zim2_3deg",
            (2026, 5, 13, 0.0),
            46.8771,
            3.0,
            0.001_217_38,
            0.000_587_96,
            1.471_411_537_944_962_3e1,
            1.639_076_811_383_276_3e1,
            6.291_635_959_879_74e-2,
        ),
        (
            "north_zim2_5deg",
            (2026, 5, 13, 0.25),
            46.8771,
            5.0,
            0.001_217_38,
            0.000_587_96,
            1.015_546_834_352_741_9e1,
            1.074_313_893_699_111e1,
            6.291_306_004_960_157e-2,
        ),
        (
            "north_zim2_15deg",
            (2026, 5, 13, 0.5),
            46.8771,
            15.0,
            0.001_217_38,
            0.000_587_96,
            3.801_631_068_639_841,
            3.832_944_785_681_912_3,
            6.290_976_409_698_873e-2,
        ),
        (
            "north_zim2_45deg",
            (2026, 5, 13, 0.75),
            46.8771,
            45.0,
            0.001_217_38,
            0.000_587_96,
            1.412_509_611_597_955_8,
            1.413_386_429_553_919,
            6.290_647_180_191_81e-2,
        ),
        (
            "north_zim2_90deg",
            (2026, 5, 13, 0.0),
            46.8771,
            90.0,
            0.001_217_38,
            0.000_587_96,
            1.0,
            1.0,
            6.291_635_959_879_74e-2,
        ),
        (
            "north_1980_jan28_3deg",
            (1980, 1, 28, 0.0),
            60.0,
            3.0,
            0.001_25,
            0.000_6,
            1.460_417_885_448_720_9e1,
            1.634_321_547_056_634_2e1,
            0.065,
        ),
        (
            "south_1980_jan28_3deg",
            (1980, 1, 28, 0.0),
            -60.0,
            3.0,
            0.001_25,
            0.000_6,
            1.462_331_934_467_493_4e1,
            1.634_321_547_056_634_2e1,
            0.063,
        ),
        (
            "north_1980_jul29_5deg",
            (1980, 7, 29, 0.625),
            60.0,
            5.0,
            0.001_19,
            0.000_52,
            1.018_232_632_865_526_1e1,
            1.082_275_087_489_192_3e1,
            6.250_018_494_755_528e-2,
        ),
        (
            "south_1980_jul29_5deg",
            (1980, 7, 29, 0.625),
            -60.0,
            5.0,
            0.001_19,
            0.000_52,
            1.017_682_664_363_160_3e1,
            1.082_275_087_489_192_3e1,
            6.649_974_107_342_26e-2,
        ),
        (
            "equator_pos_3deg",
            (2024, 2, 29, 0.5),
            0.0,
            3.0,
            0.001_22,
            0.000_55,
            1.471_567_862_916_749_7e1,
            1.654_252_921_011_493e1,
            0.062,
        ),
        (
            "equator_neg_3deg",
            (2024, 2, 29, 0.5),
            -1e-12,
            3.0,
            0.001_22,
            0.000_55,
            1.471_567_862_916_749_7e1,
            1.654_252_921_011_493e1,
            0.062,
        ),
        (
            "north_pole_leap_end_3deg",
            (2024, 12, 31, 0.5),
            90.0,
            3.0,
            0.001_15,
            0.000_4,
            1.486_017_809_347_608_3e1,
            1.717_087_709_821_571_6e1,
            6.773_994_826_492_737e-2,
        ),
        (
            "south_pole_leap_end_3deg",
            (2024, 12, 31, 0.5),
            -90.0,
            3.0,
            0.001_15,
            0.000_4,
            1.489_025_641_958_941_3e1,
            1.717_087_709_821_571_6e1,
            6.436_407_242_910_169e-2,
        ),
        (
            "south_post_leap_equinox_3deg",
            (2025, 4, 28, 0.0),
            -89.5,
            3.0,
            0.001_217_38,
            0.000_587_96,
            1.467_226_023_549_627_5e1,
            1.639_076_811_383_276_3e1,
            6.741_843_285_067_235e-2,
        ),
        (
            "south_mid_10deg",
            (2025, 1, 1, 0.0),
            -35.28,
            10.0,
            0.001_23,
            0.000_58,
            5.554_239_684_067_006_5,
            5.657_337_112_290_842_5,
            6.243_175_325_703_94e-2,
        ),
        (
            "south_mid_30deg",
            (2025, 12, 31, 0.75),
            -35.28,
            30.0,
            0.001_23,
            0.000_58,
            1.992_749_051_505_618_5,
            1.996_551_115_576_509_4,
            6.243_418_731_368_766e-2,
        ),
        (
            "far_future_2250_3deg",
            (2250, 4, 15, 0.0),
            -60.0,
            3.0,
            0.001_22,
            0.000_55,
            1.469_389_917_456_062e1,
            1.654_252_921_011_493e1,
            6.427_982_525_876_658e-2,
        ),
        (
            "far_past_1850_3deg",
            (1850, 10, 15, 0.0),
            60.0,
            3.0,
            0.001_22,
            0.000_55,
            1.470_142_297_609_558_4e1,
            1.654_252_921_011_493e1,
            6.348_459_185_647_37e-2,
        ),
        (
            "tiny_a_3deg",
            (2026, 6, 15, 0.0),
            45.0,
            3.0,
            1e-12,
            1e-12,
            1.910_732_260_461_112_4e1,
            1.910_732_260_390_817_3e1,
            6.249_390_189_957_486_4e-2,
        ),
        (
            "huge_a_3deg",
            (2026, 6, 15, 0.0),
            45.0,
            3.0,
            1e308,
            1e308,
            7.737_951_005_978_891e-2,
            6.741_114_431_001_187e-2,
            6.249_390_189_957_486_4e-2,
        ),
        (
            "huge_a_45deg",
            (2026, 6, 15, 0.0),
            -45.0,
            45.0,
            1e308,
            1e308,
            7.089_342_785_471_94e-1,
            7.080_605_273_567_199e-1,
            6.435_462_681_625_509e-2,
        ),
        (
            "near_thresh_14e307_3deg",
            (2000, 1, 1, 0.5),
            0.0,
            3.0,
            1.4e307,
            1.4e307,
            7.748_820_905_588_699e-2,
            6.741_114_431_001_187e-2,
            0.062,
        ),
        (
            "max_a_8696deg",
            (1980, 7, 29, 0.625),
            -90.0,
            86.96,
            f64::MAX,
            f64::MAX,
            9.986_001_071_151_979e-1,
            9.985_966_046_950_204e-1,
            7.099_948_214_684_52e-2,
        ),
    ];

    // Eight binary64 ULPs cover the transcendental evaluations and the six
    // elementary operations of the continued fraction.
    let rel_bound = 8.0 * f64::EPSILON;
    for &(name, (year, month, day, frac_day), lat_deg, el_deg, ah, aw, exp_mh, exp_mw, exp_ch) in
        CASES
    {
        let hour = (frac_day * 24.0) as i32;
        let epoch_rtk =
            crate::astro::time::RtklibEpoch::from_civil(year, month, day, hour, 0, 0.0).unwrap();
        let (whole_s, _) = epoch_rtk.parts();
        let epoch = Instant::from_nanos(TimeScale::Utc, i128::from(whole_s) * 1_000_000_000);
        let jdn = crate::astro::time::scales::julian_day_number(year, month, day);
        let epoch_jd = Instant::from_julian_date(
            TimeScale::Utc,
            JulianDateSplit::new(jdn as f64 - 0.5, frac_day).unwrap(),
        );
        let lat_rad = if lat_deg.abs() == 90.0 {
            core::f64::consts::FRAC_PI_2.copysign(lat_deg)
        } else {
            lat_deg.to_radians()
        };
        let el_rad = if el_deg == 90.0 {
            core::f64::consts::FRAC_PI_2
        } else {
            core::f64::consts::PI / 180.0 * el_deg
        };
        let receiver = crate::frame::Wgs84Geodetic::new(lat_rad, 0.0, 0.0).expect("valid station");
        let model = super::MappingModel::Vmf1 { ah, aw };

        let got = super::tropo_mapping(model, el_rad, receiver, epoch).expect("site-wise VMF1");
        let got_jd = super::tropo_mapping(model, el_rad, receiver, epoch_jd)
            .expect("site-wise VMF1 at JulianDate");
        let got_rtk = super::tropo_mapping_at_rtklib_epoch(model, el_rad, receiver, epoch_rtk)
            .expect("site-wise VMF1 at RtklibEpoch");
        assert_eq!(got.dry.to_bits(), got_rtk.dry.to_bits(), "{name} dry rtk");
        assert_eq!(got.wet.to_bits(), got_rtk.wet.to_bits(), "{name} wet rtk");
        assert_eq!(got.dry.to_bits(), got_jd.dry.to_bits(), "{name} dry jd");
        assert_eq!(got.wet.to_bits(), got_jd.wet.to_bits(), "{name} wet jd");

        let ch = super::vmf::vmf1_hydrostatic_c(
            lat_rad,
            super::vmf::vmf1_phase_days_from_rtklib_epoch(epoch_rtk),
        );
        assert!(
            (ch - exp_ch).abs() <= rel_bound * exp_ch,
            "{name} ch: got={ch:.17e} exp={exp_ch:.17e}"
        );
        assert!(
            (got.dry - exp_mh).abs() <= rel_bound * exp_mh,
            "{name} dry: got={:.17e} exp={exp_mh:.17e}",
            got.dry
        );
        assert!(
            (got.wet - exp_mw).abs() <= rel_bound * exp_mw,
            "{name} wet: got={:.17e} exp={exp_mw:.17e}",
            got.wet
        );
    }
}

/// Distinguishes continuous 1980-referenced seasonal counting (`d = MJD - 44238`
/// over a 365.25-day Julian year) from per-year calendar day-of-year resets:
/// across the end of a leap year (`2024-12-31` into `2025-01-01`), near the end
/// of a leap year after a non-leap century (`2104-12-31`), and in years far from
/// 1980 (`2500`, `9999`).
#[test]
fn vmf1_seasonal_phase_counts_continuously_from_1980() {
    let el_rad = core::f64::consts::PI / 180.0 * 3.0;
    let rel_bound = 8.0 * f64::EPSILON;

    // Crossing the end of leap year 2024: continuous `d = MJD - 44238` advances
    // smoothly in 6-hour steps, whereas calendar day-of-year jumps back by 0.75
    // days at midnight after day 366 (shifting `mh` by ~1.86e-4).
    let south_rx = crate::frame::Wgs84Geodetic::new((-89.5_f64).to_radians(), 0.0, 0.0).unwrap();
    let zim2_model = super::MappingModel::Vmf1 {
        ah: 0.001_217_38,
        aw: 0.000_587_96,
    };
    let mut prev_mh = 0.0;
    for &(label, y, m, d, hour, exp_mh) in &[
        ("2024-12-31T18", 2024, 12, 31, 18, 1.470_064_683_241_445_6e1),
        ("2025-01-01T00", 2025, 1, 1, 0, 1.470_070_827_561_059_3e1),
        ("2025-01-01T06", 2025, 1, 1, 6, 1.470_076_918_147_900_5e1),
    ] {
        let epoch = crate::astro::time::RtklibEpoch::from_civil(y, m, d, hour, 0, 0.0).unwrap();
        let got =
            super::tropo_mapping_at_rtklib_epoch(zim2_model, el_rad, south_rx, epoch).unwrap();
        assert!(
            (got.dry - exp_mh).abs() <= rel_bound * exp_mh,
            "{label}: got={:.17e} exp={exp_mh:.17e}",
            got.dry
        );
        assert!(
            got.dry > prev_mh,
            "{label}: continuous seasonal phase must increase smoothly across leap year end"
        );
        prev_mh = got.dry;
    }

    // Near the end of leap year 2104 (after non-leap century 2100) and in years
    // far from 1980 (2500 and 9999), continuous counting diverges from calendar
    // day-of-year by 9.08e-5, 8.19e-4, and 9.67e-3 in `mh`, respectively.
    let model = super::MappingModel::Vmf1 {
        ah: 0.001_22,
        aw: 0.000_55,
    };
    for &(label, y, m, d, frac_day, lat_deg, exp_mh) in &[
        (
            "2104-12-31T12",
            2104,
            12,
            31,
            0.5,
            60.0,
            1.468_845_618_704_759_4e1,
        ),
        (
            "2500-04-15T00",
            2500,
            4,
            15,
            0.0,
            -60.0,
            1.469_430_717_950_541_2e1,
        ),
        (
            "9999-12-31T12",
            9999,
            12,
            31,
            0.5,
            60.0,
            1.469_812_732_052_745_7e1,
        ),
    ] {
        let jdn = crate::astro::time::scales::julian_day_number(y, m, d);
        let epoch = Instant::from_julian_date(
            TimeScale::Utc,
            JulianDateSplit::new(jdn as f64 - 0.5, frac_day).unwrap(),
        );
        let rx = crate::frame::Wgs84Geodetic::new(f64::to_radians(lat_deg), 0.0, 0.0).unwrap();
        let got = super::tropo_mapping(model, el_rad, rx, epoch).unwrap();
        assert!(
            (got.dry - exp_mh).abs() <= rel_bound * exp_mh,
            "{label}: got={:.17e} exp={exp_mh:.17e}",
            got.dry
        );
    }
}

/// The VMF1 continued fraction is exactly 1 at the zenith and decreases
/// monotonically toward the horizon, independent of the data coefficients.
#[test]
fn vmf1_zenith_is_unity_and_monotone() {
    let epoch = Instant::from_julian_date(
        TimeScale::Gpst,
        JulianDateSplit::new(2_461_173.5, 0.0).expect("valid VMF epoch split"),
    );
    let receiver =
        crate::frame::Wgs84Geodetic::new(46.8771_f64.to_radians(), 7.4650_f64.to_radians(), 956.40)
            .expect("valid receiver");
    let model = super::MappingModel::Vmf1 {
        ah: 0.00121738,
        aw: 0.00058796,
    };

    let zenith = super::tropo_mapping(model, core::f64::consts::FRAC_PI_2, receiver, epoch)
        .expect("zenith mapping");
    assert_eq!(zenith.dry, 1.0);
    assert_eq!(zenith.wet, 1.0);

    let mut prev_dry = f64::INFINITY;
    let mut prev_wet = f64::INFINITY;
    for el_deg in (5..=90).step_by(5) {
        let m = super::tropo_mapping(model, (el_deg as f64).to_radians(), receiver, epoch)
            .expect("mapping resolves");
        assert!(m.dry >= 1.0 && m.wet >= 1.0);
        assert!(
            m.dry <= prev_dry && m.wet <= prev_wet,
            "mapping not monotone at {el_deg} deg"
        );
        prev_dry = m.dry;
        prev_wet = m.wet;
    }
}

/// VMF1 with invalid (`<= 0` / non-finite) `a` coefficients or out-of-range
/// elevation is rejected by the checked public entry.
#[test]
fn vmf1_rejects_invalid_a_coefficients() {
    let receiver = valid_tropo_receiver();
    let epoch = valid_tropo_epoch();
    for (ah, aw) in [
        (0.0, 0.0006),
        (-0.0, 0.0006),
        (-0.0012, 0.0006),
        (f64::INFINITY, 0.0006),
        (f64::NAN, 0.0006),
        (0.0012, 0.0),
        (0.0012, -0.0006),
        (0.0012, f64::INFINITY),
        (0.0012, f64::NAN),
    ] {
        assert_invalid_input(super::tropo_mapping(
            super::MappingModel::Vmf1 { ah, aw },
            45.0_f64.to_radians(),
            receiver,
            epoch,
        ));
    }
    let valid = super::MappingModel::Vmf1 {
        ah: 0.0012,
        aw: 0.0006,
    };
    assert_invalid_input(super::tropo_mapping(
        valid,
        2.9_f64.to_radians(),
        receiver,
        epoch,
    ));
    assert_invalid_input(super::tropo_mapping(
        valid,
        core::f64::consts::FRAC_PI_2 + 1e-6,
        receiver,
        epoch,
    ));
    assert_invalid_input(super::tropo_mapping(valid, f64::NAN, receiver, epoch));
}

/// Exponential-profile XYZ delays for `tropo_zwd.json`, in fixture order.
const ZWD_XYZ_REGRESSION_LOCKS: &[(&str, u64)] = &[
    ("zwd_00", 0x4030_d985_6794_d479),
    ("zwd_01", 0x4018_aad8_fcd1_deda),
    ("zwd_02", 0x400b_200b_f3a1_ca4a),
    ("zwd_03", 0x4005_f817_6b44_f5f9),
    ("zwd_04", 0x3ffe_76fd_0885_521e),
    ("zwd_05", 0x4005_dfb5_922b_98dc),
    ("zwd_06", 0x3ff9_acd7_d707_4e4b),
    ("zwd_07", 0x3fff_5c11_7ddb_6e7e),
    ("zwd_08", 0x4024_05c2_8d9f_424e),
    ("zwd_09", 0x4015_3d30_df06_3384),
    ("zwd_10", 0x4005_6b78_c61c_e1fc),
    ("zwd_11", 0x400c_885d_3b7b_2f7a),
    ("zwd_12", 0x4003_a586_18cc_96c5),
    ("zwd_13", 0x3ffb_30a4_ecc5_f49c),
    ("zwd_14", 0x4000_813d_e901_dfeb),
    ("zwd_15", 0x4029_2a2e_0cbd_5f39),
    ("zwd_16", 0x4018_c82f_fa56_0e16),
    ("zwd_17", 0x4010_deca_c865_6d70),
    ("zwd_18", 0x4001_dc4a_ece7_2660),
    ("zwd_19", 0x4009_19bb_42c1_161d),
    ("zwd_20", 0x4003_e433_3f29_de01),
    ("zwd_21", 0x4003_2611_20b5_c4bd),
    ("zwd_22", 0x4025_489a_e4c4_b10b),
    ("zwd_23", 0x4014_0d15_fb0a_683f),
    ("zwd_24", 0x4007_d3c7_97a5_6242),
    ("zwd_25", 0x4008_1e6e_4a20_d531),
    ("zwd_26", 0x400a_4ce4_cac3_a8f6),
    ("zwd_27", 0x3ffa_5924_87bc_4ea6),
    ("zwd_28", 0x3ffa_f62c_3863_7094),
    ("zwd_29", 0x4002_14b7_957f_90f3),
    ("zwd_30", 0x4023_c214_9a50_f807),
    ("zwd_31", 0x400b_bb70_3bbb_2261),
    ("zwd_32", 0x4007_2903_6060_70ff),
    ("zwd_33", 0x4003_3719_6322_9f5f),
    ("zwd_34", 0x4004_c380_d6eb_987f),
    ("zwd_35", 0x3ff9_de22_7acf_c03b),
    ("zwd_36", 0x3ffa_e3f7_ac35_2a73),
    ("zwd_37", 0x4021_7112_b721_7fa3),
    ("zwd_38", 0x400b_fedd_7471_389f),
    ("zwd_39", 0x4005_e284_ca95_5b5b),
    ("zwd_40", 0x4004_3943_77ff_1f17),
    ("zwd_41", 0x4005_793a_a13e_3494),
    ("zwd_42", 0x4000_e78b_4094_cd9e),
    ("zwd_43", 0x4001_a4ca_0847_2f39),
    ("zwd_44", 0x402a_2a44_c765_9f43),
    ("zwd_45", 0x4016_4c4e_1d1d_cdc9),
    ("zwd_46", 0x4009_d655_b102_93fe),
    ("zwd_47", 0x4003_b2a1_96c2_1d6a),
    ("zwd_48", 0x4003_dc8c_0904_4055),
    ("zwd_49", 0x3ff8_f748_54af_76d3),
    ("zwd_50", 0x3ffa_efe0_e51b_a579),
    ("zwd_51", 0x4030_6797_2240_e291),
    ("zwd_52", 0x4019_2d3f_536c_e4b4),
    ("zwd_53", 0x4008_9f40_cc9c_a780),
    ("zwd_54", 0x4002_dd91_a6c6_2044),
    ("zwd_55", 0x400b_5695_e4b5_9a0d),
    ("zwd_56", 0x4004_14c2_558c_2362),
    ("zwd_57", 0x4003_b4d4_0aba_6a60),
    ("zwd_58", 0x3ff9_9153_ce24_c892),
    ("zwd_59", 0x401a_f113_84f5_5b96),
    ("zwd_60", 0x4015_057b_8da9_f6f5),
    ("zwd_61", 0x4007_a498_9340_43ea),
    ("zwd_62", 0x4000_50df_728a_30f4),
    ("zwd_63", 0x3fff_baaf_1bf8_d568),
    ("zwd_64", 0x4001_2965_0b09_db8a),
    ("zwd_65", 0x4000_854e_0908_f94e),
    ("zwd_66", 0x401a_d8de_d905_aaec),
    ("zwd_67", 0x400e_384c_718a_3f74),
    ("zwd_68", 0x4010_0041_7560_5a53),
    ("zwd_69", 0x4004_401d_a549_be02),
    ("zwd_70", 0x4008_d5b1_973b_cf4e),
    ("zwd_71", 0x4004_f7f3_a71a_b57f),
    ("zwd_72", 0x3ff6_ddd6_aec7_43af),
    ("zwd_73", 0x402f_a6ba_7e17_35da),
    ("zwd_74", 0x4012_692c_9e50_2045),
    ("zwd_75", 0x4012_96d0_324d_caaa),
    ("zwd_76", 0x400d_db16_665f_155c),
    ("zwd_77", 0x4008_2fb6_501b_36d5),
    ("zwd_78", 0x3ffb_dc1c_3002_857a),
    ("zwd_79", 0x3ff8_2c9c_8e0e_11d8),
    ("below_horizon", 0x4040_6842_a156_09ee),
    ("at_horizon", 0x4040_6842_a156_09ee),
    ("above_horizon", 0x4040_6842_a156_09ee),
    ("below_minimum_height", 0x400d_5ac5_125e_38e7),
    ("at_minimum_height", 0x400d_5ac5_125e_38e7),
    ("above_minimum_height", 0x400d_5ac5_125e_38e7),
    ("below_maximum_height", 0x3fef_f096_68a5_fc45),
    ("at_maximum_height", 0x3fef_f096_68a5_fc45),
    ("above_maximum_height", 0x3fef_f096_68a5_fc45),
    ("zenith_equator", 0x4004_8145_522b_eaa4),
    ("zenith_north_pole", 0x4004_6822_a743_4f99),
    ("zenith_south_pole", 0x4004_6822_a743_4f99),
    ("low_elevation_north_pole", 0x4038_b878_53a8_95f7),
];

#[test]
fn rtklib_epoch_tropo_entries_match_rtklib_and_preserve_subnanosecond_fraction() {
    use crate::astro::time::RtklibEpoch;

    let doc = read_rtklib_media();
    let cases = doc["niell"].as_array().expect("niell");
    let mut checked = 0usize;
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let receiver = rtklib_receiver(case);
        let elevation = bits_value(&case["el_rad_bits"]);
        let epoch = rtklib_instant(case);
        let rtk = RtklibEpoch::from_instant(epoch).expect("valid RtklibEpoch");

        let dry = bits_value(&case["rtklib_dry_bits"]);
        let wet = bits_value(&case["rtklib_wet_bits"]);
        if (super::NIELL_MIN_MAPPING_ELEVATION_RAD..=core::f64::consts::FRAC_PI_2)
            .contains(&elevation)
            && (-100.0..=10_000.0).contains(&receiver.height_m)
        {
            let mapping = super::tropo_mapping_at_rtklib_epoch(
                super::MappingModel::Niell,
                elevation,
                receiver,
                rtk,
            )
            .expect("in-domain Niell mapping at RtklibEpoch");
            assert_rtklib_bits(name, "rtklib_epoch dry", mapping.dry, dry);
            assert_rtklib_bits(name, "rtklib_epoch wet", mapping.wet, wet);

            let met = super::Met::standard(receiver.height_m, 0.7).expect("standard met");
            let from_instant = super::tropo_slant(elevation, receiver, met, epoch).unwrap();
            let from_rtk =
                super::tropo_slant_at_rtklib_epoch(elevation, receiver, met, rtk).unwrap();
            assert_eq!(
                from_rtk.to_bits(),
                from_instant.to_bits(),
                "{name}: tropo_slant_at_rtklib_epoch matches tropo_slant"
            );
            checked += 1;
        }
    }
    assert!(checked >= 20);

    // Sub-nanosecond binary64 second fraction: RTKLIB's gtime_t keeps the full
    // binary64 fraction, whereas InstantRepr::Nanos quantizes to 1 ns.
    // Pinned against RTKLIB demo5 75a2e56275485b21a67bd35bc94bbeb8936e1a74
    // (`tropmapf` without IERS_MODEL and `tropmodel`, compiled with
    // `-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -include portable-math/math.h`
    // and portable libm 0.2.16) at 2020-01-01 00:00:03 + 550.45 ns UTC, 3 deg
    // elevation, where `sec_of_year = 3` resolves sub-nanosecond bits and
    // straddles a half-ULP transition of `tropmapf` dry mapping between 550 ns
    // (both floor and nearest integer nanosecond) and 550.45 ns.
    let receiver =
        crate::frame::Wgs84Geodetic::new(49.1442_f64.to_radians(), 12.8789_f64.to_radians(), 666.0)
            .unwrap();
    let elevation = 3.0_f64.to_radians();
    let met = super::Met::standard(receiver.height_m, 0.7).unwrap();
    let met_dry = super::Met::standard(receiver.height_m, 0.0).unwrap();
    let base = RtklibEpoch::from_civil(2020, 1, 1, 0, 0, 3.0).unwrap();
    let (whole_s, _) = base.parts();
    assert_eq!(whole_s, 631_108_803);
    let frac_exact = f64::from_bits(0x3ea2_7854_59dc_5ad9); // 550.45e-9 s
    let rtk = RtklibEpoch::new(whole_s, frac_exact).unwrap();
    // Both floor and nearest-nanosecond quantization collapse 550.45 ns to 550 ns.
    let nanos_quantized =
        Instant::from_nanos(TimeScale::Utc, i128::from(whole_s) * 1_000_000_000 + 550);

    const RTKLIB_EXACT_DRY_BITS: u64 = 0x402d_812f_bb33_3512;
    const RTKLIB_EXACT_WET_BITS: u64 = 0x4030_66fa_ea0c_a272;
    const RTKLIB_NANOS_DRY_BITS: u64 = 0x402d_812f_bb33_3510;
    const RTKLIB_ZHD_BITS: u64 = 0x4001_0a6d_8d7c_ee47;
    const RTKLIB_ZTD_BITS: u64 = 0x4001_c6ea_d710_e6e0;

    let got_map =
        super::tropo_mapping_at_rtklib_epoch(super::MappingModel::Niell, elevation, receiver, rtk)
            .unwrap();
    assert_eq!(got_map.dry.to_bits(), RTKLIB_EXACT_DRY_BITS);
    assert_eq!(got_map.wet.to_bits(), RTKLIB_EXACT_WET_BITS);

    let nanos_map = super::tropo_mapping(
        super::MappingModel::Niell,
        elevation,
        receiver,
        nanos_quantized,
    )
    .unwrap();
    assert_eq!(nanos_map.dry.to_bits(), RTKLIB_NANOS_DRY_BITS);
    assert_ne!(
        got_map.dry.to_bits(),
        nanos_map.dry.to_bits(),
        "RtklibEpoch Niell dry mapping must preserve sub-nanosecond bits lost by 1 ns quantization"
    );

    // Pin zenith delays to RTKLIB tropmodel(humi=0.0) and tropmodel(humi=0.7)
    // and confirm slant delay preserves the sub-nanosecond bit transition.
    let zenith = super::tropo_zenith(super::TropoModel::Saastamoinen, receiver, met).unwrap();
    assert_eq!(zenith.dry_m.to_bits(), RTKLIB_ZHD_BITS);
    assert_eq!((zenith.dry_m + zenith.wet_m).to_bits(), RTKLIB_ZTD_BITS);

    let got_slant_dry =
        super::tropo_slant_at_rtklib_epoch(elevation, receiver, met_dry, rtk).unwrap();
    let nanos_slant_dry =
        super::tropo_slant(elevation, receiver, met_dry, nanos_quantized).unwrap();
    let expected_slant_dry =
        f64::from_bits(RTKLIB_ZHD_BITS) * f64::from_bits(RTKLIB_EXACT_DRY_BITS);
    assert_eq!(got_slant_dry.to_bits(), expected_slant_dry.to_bits());
    assert_ne!(
        got_slant_dry.to_bits(),
        nanos_slant_dry.to_bits(),
        "dry slant delay must distinguish 550.45 ns from 550 ns"
    );

    let got_slant = super::tropo_slant_at_rtklib_epoch(elevation, receiver, met, rtk).unwrap();
    let nanos_slant = super::tropo_slant(elevation, receiver, met, nanos_quantized).unwrap();
    assert_ne!(
        got_slant.to_bits(),
        nanos_slant.to_bits(),
        "total slant delay must distinguish 550.45 ns from 550 ns"
    );
    const RTKLIB_SLANT_BITS: u64 = 0x4040_7779_3110_9732;
    assert_eq!(
        got_slant.to_bits(),
        RTKLIB_SLANT_BITS,
        "total slant delay must match RTKLIB tropmodel/tropmapf bits"
    );

    // Confirm VMF1 (at an exact integer MJD where JD-to-MJD has no rounding)
    // and permissive zero gate on RtklibEpoch entries.
    let vmf = super::MappingModel::Vmf1 {
        ah: 0.001_23,
        aw: 0.000_58,
    };
    let midnight = RtklibEpoch::from_civil(2020, 1, 1, 0, 0, 0.0).unwrap();
    let (midnight_s, _) = midnight.parts();
    let vmf_whole =
        super::tropo_mapping_at_rtklib_epoch(vmf, elevation, receiver, midnight).unwrap();
    let vmf_instant = super::tropo_mapping(
        vmf,
        elevation,
        receiver,
        Instant::from_nanos(TimeScale::Utc, i128::from(midnight_s) * 1_000_000_000),
    )
    .unwrap();
    assert_eq!(vmf_whole.dry.to_bits(), vmf_instant.dry.to_bits());
    assert_eq!(vmf_whole.wet.to_bits(), vmf_instant.wet.to_bits());
    assert_eq!(
        super::tropo_slant_at_rtklib_epoch(0.0, receiver, met, rtk)
            .unwrap()
            .to_bits(),
        0.0_f64.to_bits()
    );
    assert_invalid_input(super::tropo_mapping_at_rtklib_epoch(
        super::MappingModel::Niell,
        0.0,
        receiver,
        rtk,
    ));
}

#[test]
fn tropo_handles_large_cancelling_julian_date_split_without_hanging() {
    use crate::astro::time::JulianDateSplit;

    let receiver = crate::frame::Wgs84Geodetic::new(0.75, 0.25, 120.0).unwrap();
    let met = super::Met::standard(receiver.height_m, 0.7).unwrap();
    let elevation = 0.5;

    let canonical = Instant::from_nanos(TimeScale::Utc, 0);
    let cancelling_j2000 = Instant::from_julian_date(
        TimeScale::Utc,
        JulianDateSplit {
            jd_whole: 1.0e14,
            fraction: -99_999_997_548_455.0,
        },
    );
    let cancelling_zero_jd = Instant::from_julian_date(
        TimeScale::Utc,
        JulianDateSplit {
            jd_whole: 1.0e24,
            fraction: -1.0e24,
        },
    );

    // Direct troposphere day-of-year helper (which calls `RtklibEpoch::from_instant`
    // -> `whole_and_fraction`) resolves cancelling splits immediately.
    assert_eq!(
        super::fractional_day_of_year(cancelling_j2000).to_bits(),
        super::fractional_day_of_year(canonical).to_bits()
    );
    assert!(super::fractional_day_of_year(cancelling_zero_jd).is_finite());

    // Public troposphere entry points reject out-of-range split fractions cleanly.
    assert_invalid_input(super::tropo_mapping(
        super::MappingModel::Niell,
        elevation,
        receiver,
        cancelling_j2000,
    ));
    assert_invalid_input(super::tropo_slant(
        elevation,
        receiver,
        met,
        cancelling_zero_jd,
    ));
}
