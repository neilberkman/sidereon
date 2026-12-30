//! Exact reference checks for the DOP scalars, normal matrix, cofactor matrix,
//! and rotated position block. A singular family checks rank rejection.

use std::path::PathBuf;

use num_bigint::BigInt;
use serde_json::Value;

use super::{
    design_rows_have_full_rank, design_rows_have_full_rank_exact,
    design_rows_have_full_rank_modulo_prime, dop, dop_from_design_rows, dop_multi,
    ecef_to_enu_rotation, error_ellipse_from_geometry, exact_integer, geometry_cofactor,
    geometry_cofactor_from_design_rows, horizontal_error_ellipse, line_of_sight_from_az_el_deg,
    position_covariance_from_geometry_m2, rank_cross, rank_residue, test_support, Dop, DopError,
    LineOfSight, RANK_PRIME,
};
use crate::astro::math::dyadic::round_binary64;
use crate::frame::Wgs84Geodetic;
use crate::id::GnssSystem;

/// A fixed, distinct GNSS for each clock column so the geometry-only multi-system
/// tests can supply the `systems` mapping `dop_multi` tags its TDOPs with. The
/// geometry is independent of which constellations these are; only the tag
/// identity is exercised.
fn systems_for(n_clocks: usize) -> Vec<GnssSystem> {
    const ORDER: [GnssSystem; 7] = [
        GnssSystem::Gps,
        GnssSystem::Galileo,
        GnssSystem::Glonass,
        GnssSystem::BeiDou,
        GnssSystem::Qzss,
        GnssSystem::Navic,
        GnssSystem::Sbas,
    ];
    ORDER[..n_clocks].to_vec()
}

#[test]
fn generalized_dop_matches_gnss_rows() {
    let receiver =
        Wgs84Geodetic::new(45.0_f64.to_radians(), -75.0_f64.to_radians(), 100.0).expect("receiver");
    let los = vec![
        LineOfSight::new(0.6509445549041194, -0.3229151081253906, 0.6870132099084238),
        LineOfSight::new(-0.1936430033175727, 0.7473746634879952, 0.6356771337896102),
        LineOfSight::new(
            -0.730_360_483_841_695,
            -0.506583142388898,
            0.4579016226872558,
        ),
        LineOfSight::new(0.189511839684945, -0.9347210311772362, 0.300573550871319),
    ];
    let rows = los
        .iter()
        .map(|line| vec![-line.e_x, -line.e_y, -line.e_z, 1.0])
        .collect::<Vec<_>>();
    let rotation = ecef_to_enu_rotation(receiver.lat_rad, receiver.lon_rad);

    // Ordinary weights evaluate at unit scale; the extreme weights are
    // divided by the power of four at the largest weight.
    for weights in [
        [1.0, 0.9, 1.2, 0.8],
        [1.0e-310, 0.9e-310, 1.2e-310, 0.8e-310],
        [1.0e308; 4],
    ] {
        let gnss = dop(&los, &weights, receiver).expect("gnss dop");
        let general = dop_from_design_rows(&rows, &weights, 3, rotation).expect("general dop");
        assert_eq!(dop_bits(&general), dop_bits(&gnss), "{weights:?}");
    }
}

/// Parse a hexadecimal floating-point fixture value into the exact `f64`.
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

/// ULP distance between two `f64`, NaN -> `u64::MAX` so it never reads as 0 ULP.
fn ulp_distance(a: f64, b: f64) -> u64 {
    if a.is_nan() || b.is_nan() {
        return u64::MAX;
    }
    ordered_i64(a).abs_diff(ordered_i64(b))
}

fn ordered_i64(x: f64) -> i64 {
    let bits = x.to_bits() as i64;
    if bits < 0 {
        i64::MIN - bits
    } else {
        bits
    }
}

/// Render an `f64` as a hexadecimal floating-point string for diagnostics.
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
        .join("tests/fixtures/dop_golden.json")
        .canonicalize()
        .unwrap_or_else(|e| {
            panic!(
                "cannot locate tests/fixtures/dop_golden.json from {}: {e}",
                crate_dir.display()
            )
        })
}

fn multi_fixture_path() -> PathBuf {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    crate_dir
        .join("tests/fixtures/dop_multi_golden.json")
        .canonicalize()
        .unwrap_or_else(|e| {
            panic!(
                "cannot locate tests/fixtures/dop_multi_golden.json from {}: {e}",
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

/// Reconstruct the line-of-sight directions and weights from a fixture case.
///
/// The fixture stores ECEF unit vectors. Constructing design rows from those
/// vectors is part of the test.
fn los_and_weights(inp: &Value) -> (Vec<LineOfSight>, Vec<f64>) {
    let los_arr = inp["los_ecef"].as_array().expect("los_ecef array");
    let w_arr = inp["weights"].as_array().expect("weights array");
    assert_eq!(los_arr.len(), w_arr.len(), "los/weight length mismatch");
    let los = los_arr
        .iter()
        .map(|e| {
            let c = e.as_array().expect("los entry array");
            LineOfSight::new(
                parse_hex_float(c[0].as_str().unwrap()),
                parse_hex_float(c[1].as_str().unwrap()),
                parse_hex_float(c[2].as_str().unwrap()),
            )
        })
        .collect();
    let weights = w_arr
        .iter()
        .map(|w| parse_hex_float(w.as_str().unwrap()))
        .collect();
    (los, weights)
}

/// `dop`, `geometry_cofactor` and single-clock `dop_multi` against NumPy's
/// `linalg.inv` with netlib LAPACK 3.12.1 (`generate_dop.py`): the normal
/// matrix, cofactor matrix, ENU position block and every DOP scalar.
#[test]
fn dop_matches_numpy_netlib_bits() {
    let raw = std::fs::read_to_string(fixture_path()).expect("read dop_golden.json");
    let doc: Value = serde_json::from_str(&raw).expect("parse dop_golden.json");

    // Check the fixture encoding against a known bit pattern.
    let probe = "0x1.921fb54442d18p+1"; // math.pi
    assert_eq!(
        float_hex(parse_hex_float(probe)),
        probe,
        "hex-float parser/serialiser round-trip is broken"
    );

    let mut failures: Vec<String> = Vec::new();
    let mut checks = 0usize;

    let cases = doc["cases"].as_array().expect("cases array");
    assert!(
        cases.len() >= 8,
        "expected the full DOP branch matrix (>= 8 cases), found {}",
        cases.len()
    );

    for case in cases {
        let name = case["name"].as_str().unwrap_or("<unnamed>");
        let inp = &case["inputs"];
        let exp = &case["expect"];

        let (los, weights) = los_and_weights(inp);
        let receiver = Wgs84Geodetic::new(hexf(inp, "lat_rad"), hexf(inp, "lon_rad"), 0.0)
            .expect("valid WGS84 geodetic position");

        let mut check = |label: String, a: f64, want_hex: &str| {
            let want = parse_hex_float(want_hex);
            checks += 1;
            if a.to_bits() != want.to_bits() {
                failures.push(format!(
                    "{label}: {} ULP (actual={} ref={})",
                    ulp_distance(a, want),
                    float_hex(a),
                    want_hex
                ));
            }
        };
        let mut check_matrix = |label: &str, actual: &[&[f64]], want: &Value| {
            let want = want.as_array().expect("matrix");
            assert_eq!(want.len(), actual.len(), "{name}.{label} rows");
            for (i, (row, want)) in actual.iter().zip(want).enumerate() {
                let want = want.as_array().expect("matrix row");
                assert_eq!(want.len(), row.len(), "{name}.{label} columns");
                for (j, (&a, w)) in row.iter().zip(want).enumerate() {
                    check(format!("{name}.{label}[{i}][{j}]"), a, w.as_str().unwrap());
                }
            }
        };

        let a = test_support::normal_matrix_for(&los, &weights);
        check_matrix(
            "A",
            &a.iter().map(|row| row.as_slice()).collect::<Vec<_>>(),
            &exp["normal_matrix"],
        );
        let cofactor = geometry_cofactor(&los, &weights, receiver).expect("nominal cofactor");
        check_matrix(
            "Q",
            &cofactor
                .state
                .iter()
                .map(|row| row.as_slice())
                .collect::<Vec<_>>(),
            &exp["cofactor_matrix"],
        );
        check_matrix(
            "ENU",
            &cofactor
                .position_enu
                .iter()
                .map(|row| row.as_slice())
                .collect::<Vec<_>>(),
            &exp["enu_pos_block"],
        );

        let single = dop(&los, &weights, receiver).expect("nominal geometry yields DOP");
        let multi = dop_multi(
            &los,
            &vec![0; los.len()],
            &systems_for(1),
            1,
            &weights,
            receiver,
        )
        .expect("nominal geometry yields DOP");
        assert_eq!(multi.system_tdops[0].1.to_bits(), multi.tdop.to_bits());
        for (label, got) in [("dop", &single), ("dop_multi", &multi)] {
            for (k, value) in [
                ("gdop", got.gdop),
                ("pdop", got.pdop),
                ("hdop", got.hdop),
                ("vdop", got.vdop),
                ("tdop", got.tdop),
            ] {
                check(
                    format!("{name}.{label}.{k}"),
                    value,
                    exp[k].as_str().unwrap(),
                );
            }
        }
    }

    assert!(checks > 0, "no components were checked - fixture empty?");
    assert!(
        failures.is_empty(),
        "DOP differed from the reference on {} of {checks} components:\n  {}",
        failures.len(),
        failures.join("\n  ")
    );
}

#[test]
fn dop_singular_geometries_are_rejected() {
    let raw = std::fs::read_to_string(fixture_path()).expect("read dop_golden.json");
    let doc: Value = serde_json::from_str(&raw).expect("parse dop_golden.json");

    let cases = doc["singular_cases"]
        .as_array()
        .expect("singular_cases array");
    assert!(
        cases.len() >= 2,
        "expected the singular family (>= 2 cases), found {}",
        cases.len()
    );

    for case in cases {
        let name = case["name"].as_str().unwrap_or("<unnamed>");
        let inp = &case["inputs"];
        let (los, weights) = los_and_weights(inp);
        let receiver = Wgs84Geodetic::new(hexf(inp, "lat_rad"), hexf(inp, "lon_rad"), 0.0)
            .expect("valid WGS84 geodetic position");

        // The normal matrix is still computed bit for bit. NumPy inverts the
        // rank-3 three-satellite matrix to finite values and raises on the
        // rank-1 duplicate rows; neither geometry has a defined DOP.
        let a = test_support::normal_matrix_for(&los, &weights);
        let nm = case["expect"]["normal_matrix"]
            .as_array()
            .expect("normal_matrix");
        for i in 0..4 {
            let row = nm[i].as_array().unwrap();
            for j in 0..4 {
                let want = parse_hex_float(row[j].as_str().unwrap());
                assert_eq!(
                    a[i][j].to_bits(),
                    want.to_bits(),
                    "singular {name}.A[{i}][{j}] differs: actual={} ref={}",
                    float_hex(a[i][j]),
                    row[j].as_str().unwrap()
                );
            }
        }

        let clocks = vec![0; los.len()];
        for res in [
            dop(&los, &weights, receiver),
            dop_multi(&los, &clocks, &systems_for(1), 1, &weights, receiver),
        ] {
            match res {
                Err(DopError::Singular) | Err(DopError::TooFewSatellites) => {}
                other => panic!("singular case {name} expected a DopError, got {other:?}"),
            }
        }
    }
}

/// A geometry with fewer than four satellites is rejected before any inverse.
#[test]
fn dop_too_few_satellites() {
    let los = [
        LineOfSight::new(0.1, 0.2, 0.9746794344808963),
        LineOfSight::new(-0.3, 0.4, 0.8660254037844387),
        LineOfSight::new(0.5, -0.1, 0.8602325267042627),
    ];
    let weights = [1.0, 1.0, 1.0];
    let receiver = Wgs84Geodetic::new(0.5, 0.2, 0.0).expect("valid WGS84 geodetic position");
    assert_eq!(
        dop(&los, &weights, receiver),
        Err(DopError::TooFewSatellites)
    );
}

#[test]
fn dop_rejects_non_unit_los_and_out_of_range_receiver() {
    let los = [
        LineOfSight::new(0.5773502691896258, 0.5773502691896258, 0.5773502691896258),
        LineOfSight::new(0.5773502691896258, -0.5773502691896258, -0.5773502691896258),
        LineOfSight::new(-0.5773502691896258, 0.5773502691896258, -0.5773502691896258),
        LineOfSight::new(-0.5773502691896258, -0.5773502691896258, 0.5773502691896258),
    ];
    let weights = [1.0, 1.0, 1.0, 1.0];
    let receiver = Wgs84Geodetic::new(0.5, 0.2, 0.0).expect("valid WGS84 geodetic position");

    let mut bad_los = los;
    bad_los[0] = LineOfSight::new(2.0, 0.0, 0.0);
    assert_eq!(
        dop(&bad_los, &weights, receiver),
        Err(DopError::InvalidInput {
            field: "los",
            reason: "not unit length"
        })
    );
    assert_eq!(
        dop_multi(
            &bad_los,
            &[0usize; 4],
            &systems_for(1),
            1,
            &weights,
            receiver
        ),
        Err(DopError::InvalidInput {
            field: "los",
            reason: "not unit length"
        })
    );

    let bad_lat = Wgs84Geodetic {
        lat_rad: std::f64::consts::FRAC_PI_2 + 0.1,
        lon_rad: 0.2,
        height_m: 0.0,
    };
    assert_eq!(
        dop(&los, &weights, bad_lat),
        Err(DopError::InvalidInput {
            field: "receiver.lat_rad",
            reason: "out of range"
        })
    );

    let west_antimeridian = Wgs84Geodetic {
        lat_rad: 0.5,
        lon_rad: -std::f64::consts::PI,
        height_m: 0.0,
    };
    dop(&los, &weights, west_antimeridian).expect("west antimeridian receiver is valid");
    dop_multi(
        &los,
        &[0usize; 4],
        &systems_for(1),
        1,
        &weights,
        west_antimeridian,
    )
    .expect("west antimeridian receiver is valid");

    let bad_lon = Wgs84Geodetic {
        lat_rad: 0.5,
        lon_rad: -std::f64::consts::PI - 0.1,
        height_m: 0.0,
    };
    assert_eq!(
        dop(&los, &weights, bad_lon),
        Err(DopError::InvalidInput {
            field: "receiver.lon_rad",
            reason: "out of range"
        })
    );
}

#[test]
fn dop_mismatched_los_and_weight_lengths_return_invalid_input() {
    let los = [
        LineOfSight::new(0.0, 0.34202014332566877, 0.9396926207859084),
        LineOfSight::new(0.5, -0.25, 0.8290375725550417),
        LineOfSight::new(-0.5, -0.25, 0.8290375725550417),
        LineOfSight::new(0.8137976813493737, 0.46984631039295416, 0.3420201433256687),
    ];
    let weights = [1.0, 1.0, 1.0];
    let receiver = Wgs84Geodetic::new(0.5, 0.2, 0.0).expect("valid WGS84 geodetic position");

    assert_eq!(
        dop(&los, &weights, receiver),
        Err(DopError::InvalidInput {
            field: "weights",
            reason: "length must match los"
        })
    );
}

#[test]
fn dop_non_finite_inputs_return_invalid_input() {
    let los = [
        LineOfSight::new(0.0, 0.34202014332566877, 0.9396926207859084),
        LineOfSight::new(0.5, -0.25, 0.8290375725550417),
        LineOfSight::new(-0.5, -0.25, 0.8290375725550417),
        LineOfSight::new(0.8137976813493737, 0.46984631039295416, 0.3420201433256687),
    ];
    let weights = [1.0, 1.0, 1.0, 1.0];
    let receiver = Wgs84Geodetic::new(0.5, 0.2, 0.0).expect("valid WGS84 geodetic position");

    let mut bad_los = los;
    bad_los[0].e_x = f64::NAN;
    assert_eq!(
        dop(&bad_los, &weights, receiver),
        Err(DopError::InvalidInput {
            field: "los",
            reason: "not finite"
        })
    );

    let mut bad_weights = weights;
    bad_weights[1] = f64::INFINITY;
    assert_eq!(
        dop(&los, &bad_weights, receiver),
        Err(DopError::InvalidInput {
            field: "weights",
            reason: "not finite"
        })
    );

    let bad_receiver = Wgs84Geodetic {
        lat_rad: f64::NAN,
        lon_rad: 0.2,
        height_m: 0.0,
    };
    assert_eq!(
        dop(&los, &weights, bad_receiver),
        Err(DopError::InvalidInput {
            field: "receiver",
            reason: "not finite"
        })
    );
}

#[test]
fn dop_negative_weight_returns_invalid_input() {
    let los = [
        LineOfSight::new(0.5773502691896258, 0.5773502691896258, 0.5773502691896258),
        LineOfSight::new(0.5773502691896258, -0.5773502691896258, -0.5773502691896258),
        LineOfSight::new(-0.5773502691896258, 0.5773502691896258, -0.5773502691896258),
        LineOfSight::new(-0.5773502691896258, -0.5773502691896258, 0.5773502691896258),
    ];
    let weights = [1.0, 1.0, 1.0, -1.0];
    let receiver = Wgs84Geodetic::new(0.5, 0.2, 0.0).expect("valid WGS84 geodetic position");

    assert_eq!(
        dop(&los, &weights, receiver),
        Err(DopError::InvalidInput {
            field: "weights",
            reason: "negative"
        })
    );
}

#[test]
fn az_el_constructor_matches_symmetric_geometry() {
    let receiver = Wgs84Geodetic::new(0.0, 0.0, 0.0).expect("valid WGS84 geodetic position");
    let az_el = [
        (45.0, 35.264389682754654),
        (225.0, 35.264389682754654),
        (135.0, -35.264389682754654),
        (315.0, -35.264389682754654),
    ];
    let los: Vec<LineOfSight> = az_el
        .iter()
        .map(|&(az, el)| {
            line_of_sight_from_az_el_deg(az, el, receiver).expect("valid az/el line of sight")
        })
        .collect();
    let weights = [1.0, 1.0, 1.0, 1.0];
    let d = dop(&los, &weights, receiver).expect("symmetric DOP");

    assert_eq!(d.gdop.to_bits(), 0x3ff94c583ada5b53);
    assert_eq!(d.pdop.to_bits(), 0x3ff8000000000000);
    assert_eq!(d.hdop.to_bits(), 0x3ff3988e1409212e);
    assert_eq!(d.vdop.to_bits(), 0x3febb67ae8584caa);
    assert_eq!(d.tdop.to_bits(), 0x3fe0000000000000);
}

/// GDOP^2 = PDOP^2 + TDOP^2 and PDOP^2 = HDOP^2 + VDOP^2 are identities of the
/// definition (the ENU rotation is orthogonal and preserves the position
/// trace). The tolerance covers the roundoff in the computed identity.
#[test]
fn dop_consistency_relations() {
    let los = [
        LineOfSight::new(0.0, 0.34202014332566877, 0.9396926207859084),
        LineOfSight::new(0.5, -0.25, 0.8290375725550417),
        LineOfSight::new(-0.5, -0.25, 0.8290375725550417),
        LineOfSight::new(0.8137976813493737, 0.46984631039295416, 0.3420201433256687),
    ];
    let weights = [1.0, 1.0, 1.0, 1.0];
    let receiver = Wgs84Geodetic::new(std::f64::consts::FRAC_PI_4, 0.17453292519943295, 0.0)
        .expect("valid WGS84 geodetic position");
    let d = dop(&los, &weights, receiver).expect("DOP");

    let lhs = d.gdop * d.gdop;
    let rhs = d.pdop * d.pdop + d.tdop * d.tdop;
    assert!(
        (lhs - rhs).abs() <= 1e-9 * lhs.max(1.0),
        "GDOP^2 != PDOP^2 + TDOP^2"
    );

    let plhs = d.pdop * d.pdop;
    let prhs = d.hdop * d.hdop + d.vdop * d.vdop;
    assert!(
        (plhs - prhs).abs() <= 1e-9 * plhs.max(1.0),
        "PDOP^2 != HDOP^2 + VDOP^2"
    );
}

// With a single clock column, `dop` is the multi-system DOP bit for bit.
#[test]
fn dop_multi_matches_single_for_one_clock() {
    let los = [
        LineOfSight::new(0.0, 0.34202014332566877, 0.9396926207859084),
        LineOfSight::new(0.5, -0.25, 0.8290375725550417),
        LineOfSight::new(-0.5, -0.25, 0.8290375725550417),
        LineOfSight::new(0.8137976813493737, 0.46984631039295416, 0.3420201433256687),
    ];
    let receiver = Wgs84Geodetic::new(std::f64::consts::FRAC_PI_4, 0.17453292519943295, 0.0)
        .expect("valid WGS84 geodetic position");

    // Ordinary weights evaluate at unit scale; the extreme uniform weights
    // are divided by the power of four at the largest weight.
    for weights in [[1.0, 0.8, 1.2, 0.5], [1.0e-310; 4], [1.0e308; 4]] {
        let single = dop(&los, &weights, receiver).expect("single-system DOP");
        let clock_index = [0usize; 4];
        let multi = dop_multi(&los, &clock_index, &systems_for(1), 1, &weights, receiver)
            .expect("multi-system DOP");

        for (a, b, name) in [
            (single.gdop, multi.gdop, "GDOP"),
            (single.pdop, multi.pdop, "PDOP"),
            (single.hdop, multi.hdop, "HDOP"),
            (single.vdop, multi.vdop, "VDOP"),
            (single.tdop, multi.tdop, "TDOP"),
        ] {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{name} at {weights:?}: single {a} != multi {b}"
            );
        }
    }
}

// A two-system geometry (one extra clock column) must produce a finite,
// positive DOP, satisfy PDOP^2 = HDOP^2 + VDOP^2 (a pure position-block
// relation, unaffected by the clock split), and have GDOP^2 >= PDOP^2 + TDOP^2
// because the trace now carries a second clock variance on top of the reference.
#[test]
fn dop_multi_two_systems_is_finite_and_consistent() {
    // Six lines of sight; the first three carry clock 0, the last three clock 1
    // (e.g. GPS and Galileo). Six satellites >= 3 position + 2 clock parameters.
    let los = [
        LineOfSight::new(0.0, 0.34202014332566877, 0.9396926207859084),
        LineOfSight::new(0.5, -0.25, 0.8290375725550417),
        LineOfSight::new(-0.5, -0.25, 0.8290375725550417),
        LineOfSight::new(0.8137976813493737, 0.46984631039295416, 0.3420201433256687),
        LineOfSight::new(-0.6427876096865393, 0.0, 0.766044443118978),
        LineOfSight::new(
            -0.49240387650610395,
            -0.6040227735550537,
            0.6269790924435587,
        ),
    ];
    let weights = [1.0, 0.9, 1.1, 0.7, 1.3, 0.8];
    let clock_index = [0usize, 0, 0, 1, 1, 1];
    let receiver = Wgs84Geodetic::new(std::f64::consts::FRAC_PI_4, 0.17453292519943295, 0.0)
        .expect("valid WGS84 geodetic position");

    let d = dop_multi(&los, &clock_index, &systems_for(2), 2, &weights, receiver)
        .expect("multi-system DOP");

    // The per-system TDOPs are tagged with the supplied clock-column systems,
    // in clock-column order, and entry 0 (reference clock) equals the scalar
    // TDOP bit-for-bit.
    assert_eq!(
        d.system_tdops.iter().map(|(s, _)| *s).collect::<Vec<_>>(),
        systems_for(2),
        "system_tdops must be tagged in clock-column order"
    );
    assert_eq!(
        d.system_tdops[0].1.to_bits(),
        d.tdop.to_bits(),
        "system_tdops[0] must equal the scalar TDOP bit-for-bit"
    );

    for (v, name) in [
        (d.gdop, "GDOP"),
        (d.pdop, "PDOP"),
        (d.hdop, "HDOP"),
        (d.vdop, "VDOP"),
        (d.tdop, "TDOP"),
    ] {
        assert!(v.is_finite() && v > 0.0, "{name} not finite/positive: {v}");
    }

    let plhs = d.pdop * d.pdop;
    let prhs = d.hdop * d.hdop + d.vdop * d.vdop;
    assert!(
        (plhs - prhs).abs() <= 1e-9 * plhs.max(1.0),
        "PDOP^2 != HDOP^2 + VDOP^2"
    );

    // GDOP^2 is the full trace: position block + both clock variances. TDOP^2 is
    // only the reference clock, so GDOP^2 must exceed PDOP^2 + TDOP^2 by the
    // second system's clock variance.
    let gsq = d.gdop * d.gdop;
    assert!(
        gsq > plhs + d.tdop * d.tdop,
        "GDOP^2 ({gsq}) should exceed PDOP^2 + TDOP^2 with a second clock"
    );
}

// Fewer satellites than parameters (3 position + n_clocks) is rejected before
// any factorisation.
#[test]
fn dop_multi_too_few_satellites() {
    let los = [
        LineOfSight::new(0.1, 0.2, 0.9746794344808963),
        LineOfSight::new(-0.3, 0.4, 0.8660254037844387),
        LineOfSight::new(0.5, -0.1, 0.8602325267042627),
        LineOfSight::new(0.0, 0.0, 1.0),
    ];
    let weights = [1.0, 1.0, 1.0, 1.0];
    let clock_index = [0usize, 0, 1, 1];
    let receiver = Wgs84Geodetic::new(0.5, 0.2, 0.0).expect("valid WGS84 geodetic position");
    // 4 satellites but 3 + 2 = 5 parameters.
    let err = dop_multi(&los, &clock_index, &systems_for(2), 2, &weights, receiver).unwrap_err();
    assert!(matches!(err, DopError::TooFewSatellites));
}

#[test]
fn dop_multi_rejects_coplanar_geometry_with_nonzero_rounded_pivots() {
    let los = [
        [-19_473_687, 186_733_586],
        [-101_727_042, -141_438_116],
        [-200_866_229, 62_871_800],
        [202_782_814, -46_571_941],
        [-202_082_434, 54_353_391],
        [-166_326_156, -76_359_627],
        [78_497_661, 155_987_470],
    ]
    .map(|[a, b]| {
        let q = 1.0 / f64::from(1 << 30);
        LineOfSight::new(
            5.0 * f64::from(a) * q,
            5.0 * f64::from(b) * q,
            -f64::from(2 * a + 3 * b) * q,
        )
    });
    let weights = [
        1.1388820173184697,
        1.789139935561195,
        1.1748429011460555,
        1.315868388050406,
        0.9638696335803894,
        1.431006557791592,
        0.7189422360603914,
    ];
    let clocks = [0, 0, 0, 0, 1, 1, 1];
    let receiver = Wgs84Geodetic::new(0.5, 0.2, 0.0).unwrap();
    assert_eq!(
        dop_multi(&los, &clocks, &systems_for(2), 2, &weights, receiver),
        Err(DopError::Singular)
    );
}

#[test]
fn dop_multi_recovers_a_column_lost_in_the_normal_matrix() {
    let t = libm::scalbn(1.0, -600);
    let los = [
        LineOfSight::new(1.0, 0.0, t),
        LineOfSight::new(-1.0, 0.0, t),
        LineOfSight::new(0.0, 1.0, -t),
        LineOfSight::new(0.0, -1.0, -t),
    ];
    let receiver = Wgs84Geodetic::new(0.0, 0.0, 0.0).unwrap();
    let dop = dop_multi(&los, &[0; 4], &systems_for(1), 1, &[1.0; 4], receiver).unwrap();

    // The scaled design has orthogonal columns and condition number sqrt(2).
    // Its normal matrix before scaling has a zero Z diagonal in binary64.
    // The exact Z standard deviation is 2^599, which dominates all three
    // norms involving Z. At the equator and prime meridian, up is ECEF X.
    let z = libm::scalbn(1.0, 599);
    let up = f64::from_bits(0x3fe6_a09e_667f_3bcd);
    for (actual, expected) in [
        (dop.gdop, z),
        (dop.pdop, z),
        (dop.hdop, z),
        (dop.vdop, up),
        (dop.tdop, 0.5),
        (dop.system_tdops[0].1, 0.5),
    ] {
        // Four small Householder steps, back substitution, and norm reductions
        // on this well-conditioned design contribute a few roundings each.
        let u = f64::EPSILON / 2.0;
        assert!((actual - expected).abs() <= (32.0 * u / (1.0 - 32.0 * u)) * expected);
    }
}

#[test]
fn dop_multi_matches_numpy_inverse_bits() {
    let raw = std::fs::read_to_string(multi_fixture_path()).expect("DOP reference");
    let doc: Value = serde_json::from_str(&raw).expect("DOP reference");
    let cases = doc["cases"].as_array().expect("cases");
    assert!(!cases.is_empty());

    let check = |label: String, got: f64, want: f64| {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{label}: {got:?} != {want:?}"
        );
    };

    for case in cases {
        let name = case["name"].as_str().unwrap_or("<unnamed>");
        let inp = &case["inputs"];
        let exp = &case["expect"];

        let (los, weights) = los_and_weights(inp);
        let n_clocks = inp["n_clocks"].as_u64().expect("n_clocks") as usize;
        let clock_index: Vec<usize> = inp["clock_index"]
            .as_array()
            .expect("clock_index array")
            .iter()
            .map(|c| c.as_u64().expect("clock index") as usize)
            .collect();
        let receiver = Wgs84Geodetic::new(hexf(inp, "lat_rad"), hexf(inp, "lon_rad"), 0.0)
            .expect("valid WGS84 geodetic position");

        let systems = systems_for(n_clocks);
        let d = dop_multi(&los, &clock_index, &systems, n_clocks, &weights, receiver)
            .expect("nominal multi-system geometry yields DOP");

        // The per-system TDOP vector is GNSS-tagged in clock-column order and one
        // entry per clock; entry 0 is the reference clock and must equal the
        // scalar TDOP exactly (same diagonal, same sqrt) - a 0-ULP
        // internal-consistency bar. The tags must be the supplied systems.
        assert_eq!(
            d.system_tdops.len(),
            n_clocks,
            "{name}: system_tdops length must equal n_clocks"
        );
        assert_eq!(
            d.system_tdops.iter().map(|(s, _)| *s).collect::<Vec<_>>(),
            systems,
            "{name}: system_tdops must be tagged in clock-column order"
        );
        assert_eq!(
            d.system_tdops[0].1.to_bits(),
            d.tdop.to_bits(),
            "{name}: system_tdops[0] must equal the scalar TDOP bit-for-bit"
        );

        let per = exp["per_system_tdop"].as_array().expect("per_system_tdop");
        assert_eq!(
            per.len(),
            n_clocks,
            "{name}: reference per_system_tdop count"
        );
        for (i, want) in per.iter().enumerate() {
            check(
                format!("{name}.system_tdop[{i}]"),
                d.system_tdops[i].1,
                parse_hex_float(want.as_str().unwrap()),
            );
        }
        for (k, got) in [
            ("gdop", d.gdop),
            ("pdop", d.pdop),
            ("hdop", d.hdop),
            ("vdop", d.vdop),
            ("tdop", d.tdop),
        ] {
            check(format!("{name}.{k}"), got, hexf(exp, k));
        }
    }
}

/// The fixture case `name` in the `list` array of `dop_golden.json`.
fn golden_case(list: &str, name: &str) -> Value {
    let raw = std::fs::read_to_string(fixture_path()).expect("read dop_golden.json");
    let doc: Value = serde_json::from_str(&raw).expect("parse dop_golden.json");
    doc[list]
        .as_array()
        .unwrap_or_else(|| panic!("{list} array"))
        .iter()
        .find(|case| case["name"] == name)
        .unwrap_or_else(|| panic!("{list} case {name}"))
        .clone()
}

fn case_geometry(case: &Value) -> (Vec<LineOfSight>, Vec<f64>, Wgs84Geodetic) {
    let inp = &case["inputs"];
    let (los, weights) = los_and_weights(inp);
    let receiver = Wgs84Geodetic::new(hexf(inp, "lat_rad"), hexf(inp, "lon_rad"), 0.0)
        .expect("valid WGS84 geodetic position");
    (los, weights, receiver)
}

fn dop_bits(dop: &Dop) -> [u64; 5] {
    [dop.gdop, dop.pdop, dop.hdop, dop.vdop, dop.tdop].map(f64::to_bits)
}

fn single_clock_dop_multi(
    los: &[LineOfSight],
    weights: &[f64],
    receiver: Wgs84Geodetic,
) -> Result<Dop, DopError> {
    dop_multi(
        los,
        &vec![0; los.len()],
        &systems_for(1),
        1,
        weights,
        receiver,
    )
}

/// The smallest pivot of partially pivoted Gaussian elimination of the normal
/// matrix divided by its largest diagonal entry.
fn smallest_normalized_pivot(normal: [[f64; 4]; 4]) -> f64 {
    let scale = (0..4).map(|i| normal[i][i]).fold(0.0_f64, f64::max);
    let mut a = normal.map(|row| row.map(|value| value / scale));
    let mut smallest = f64::INFINITY;
    for column in 0..4 {
        let pivot_row = (column..4)
            .max_by(|&l, &r| a[l][column].abs().total_cmp(&a[r][column].abs()))
            .expect("rows remain");
        a.swap(column, pivot_row);
        smallest = smallest.min(a[column][column].abs());
        for row in column + 1..4 {
            let factor = a[row][column] / a[column][column];
            for next in column + 1..4 {
                a[row][next] -= factor * a[column][next];
            }
        }
    }
    smallest
}

// The normal matrix of these lines of sight has a zero Z diagonal in binary64,
// but the design has exact rank 4. `dop` returns the single-clock multi-system
// DOP bit for bit, which `dop_multi_recovers_a_column_lost_in_the_normal_matrix`
// checks against the exact values.
#[test]
fn dop_matches_dop_multi_where_the_normal_matrix_loses_a_column() {
    let t = libm::scalbn(1.0, -600);
    let los = [
        LineOfSight::new(1.0, 0.0, t),
        LineOfSight::new(-1.0, 0.0, t),
        LineOfSight::new(0.0, 1.0, -t),
        LineOfSight::new(0.0, -1.0, -t),
    ];
    let receiver = Wgs84Geodetic::new(0.0, 0.0, 0.0).unwrap();
    let single = dop(&los, &[1.0; 4], receiver).expect("full-rank geometry has a DOP");
    let multi = single_clock_dop_multi(&los, &[1.0; 4], receiver).expect("multi-system DOP");
    assert_eq!(dop_bits(&single), dop_bits(&multi));
    // The Z variance 2^1198 overflows, so the cofactor matrix has no binary64
    // value even though every DOP scalar does.
    assert_eq!(
        geometry_cofactor(&los, &[1.0; 4], receiver).map(|_| ()),
        Err(DopError::Singular)
    );
}

/// A full-rank geometry whose normalized elimination pivot is about 25 eps:
/// NumPy's `linalg.inv` still returns a finite inverse with positive
/// variances, and every DOP entry point returns NumPy's bits
/// (`small_pivot_near_cone` in `dop_golden.json`, generated by
/// `generate_dop.py`).
#[test]
fn full_rank_geometry_with_a_tiny_pivot_has_numpy_dop() {
    let case = golden_case("cases", "small_pivot_near_cone");
    let (los, weights, receiver) = case_geometry(&case);
    let exp = &case["expect"];
    let pivot = smallest_normalized_pivot(test_support::normal_matrix_for(&los, &weights));
    assert!(
        pivot > 0.0 && pivot <= 64.0 * f64::EPSILON,
        "pivot {pivot:e}"
    );

    let want: [u64; 5] = ["gdop", "pdop", "hdop", "vdop", "tdop"].map(|k| hexf(exp, k).to_bits());
    let single = dop(&los, &weights, receiver).expect("full-rank geometry has a DOP");
    let multi = single_clock_dop_multi(&los, &weights, receiver).expect("multi-system DOP");
    assert_eq!(dop_bits(&single), want);
    assert_eq!(dop_bits(&multi), want);

    // Caller-supplied design rows take the same inverse.
    let rows: Vec<Vec<f64>> = los
        .iter()
        .map(|l| vec![-l.e_x, -l.e_y, -l.e_z, 1.0])
        .collect();
    let rotation = ecef_to_enu_rotation(receiver.lat_rad, receiver.lon_rad);
    let general = geometry_cofactor_from_design_rows(&rows, &weights, 3, rotation)
        .expect("full-rank design rows have a cofactor");
    let want_q = exp["cofactor_matrix"].as_array().expect("cofactor_matrix");
    for (i, row) in general.state.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            let want = parse_hex_float(want_q[i][j].as_str().unwrap());
            assert_eq!(value.to_bits(), want.to_bits(), "Q[{i}][{j}]");
        }
    }
    let want_enu = exp["enu_pos_block"].as_array().expect("enu_pos_block");
    for (i, row) in general.position_rotated.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            let want = parse_hex_float(want_enu[i][j].as_str().unwrap());
            assert_eq!(value.to_bits(), want.to_bits(), "ENU[{i}][{j}]");
        }
    }
    let general_dop =
        dop_from_design_rows(&rows, &weights, 3, rotation).expect("full-rank design rows");
    assert_eq!(dop_bits(&general_dop), want);
}

/// RTKLIB's `near_singular` geometry: four satellites at one elevation within
/// 3e-6 degrees of azimuth. The rounded ECEF rows have exact rank 4, so the
/// DOP is defined, but NumPy's `DGESV` inverse of the normal matrix has
/// negative variances (`rtklib_near_singular` in `dop_golden.json`), so the
/// reference has no DOP. `dop` returns the column-scaled QR solve of the
/// weighted design, the same as single-clock `dop_multi`. Its bits are a
/// regression lock: the design's condition number is far beyond `1/eps`, so
/// no rounding bound applies, and the values are about 8% below the exact
/// DOPs mpmath gives for these inputs (`exact_dops_decimal`).
#[test]
fn dop_recovers_where_the_numpy_inverse_has_negative_variances() {
    let case = golden_case("recovery_cases", "rtklib_near_singular");
    let (los, weights, receiver) = case_geometry(&case);
    let exp = &case["expect"];
    let normal = test_support::normal_matrix_for(&los, &weights);
    let want_normal = exp["normal_matrix"].as_array().expect("normal_matrix");
    for (i, row) in normal.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            let want = parse_hex_float(want_normal[i][j].as_str().unwrap());
            assert_eq!(value.to_bits(), want.to_bits(), "A[{i}][{j}]");
        }
    }
    let numpy_variances: Vec<f64> = exp["numpy_dop_variances"]
        .as_array()
        .expect("numpy_dop_variances")
        .iter()
        .map(|v| parse_hex_float(v.as_str().unwrap()))
        .collect();
    assert!(numpy_variances.iter().any(|&v| v < 0.0));

    let single = dop(&los, &weights, receiver).expect("full-rank geometry has a DOP");
    let multi = single_clock_dop_multi(&los, &weights, receiver).expect("multi-system DOP");
    assert_eq!(dop_bits(&single), dop_bits(&multi));
    assert_eq!(
        dop_bits(&single),
        [
            5.254275541580351e16,
            4.56734233310305e16,
            9152832354250762.0,
            4.474692457220386e16,
            2.5974594278052316e16,
        ]
        .map(f64::to_bits)
    );
}

/// Four satellites near one elevation, with weights about 1.00, 1.39, 0.87
/// and 0.47 (`weighted_cone_no_numpy_dop` in `dop_golden.json`). The rounded
/// ECEF rows have exact rank 4, so the DOP is defined, but NumPy's `DGESV`
/// inverse at these weights has negative variances (`numpy_dop_variances`),
/// so the reference has no DOP. With the weights divided by the largest
/// weight, which is not a power of two, NumPy's inverse is a second rounding
/// of the same ill-conditioned normal matrix, and its variances are positive
/// (`numpy_dop_variances_largest_weight_scaled`); its GDOP is about `5e8`
/// times below the exact one. That inverse is not taken: `dop` returns the
/// column-scaled QR solve of the weighted design, the same as single-clock
/// `dop_multi` and design-row DOP. Its bits are a regression lock: the
/// design's condition number is far beyond `1/eps`, so no rounding bound
/// applies. Against mpmath's exact DOPs for these inputs
/// (`exact_dops_decimal`), GDOP, PDOP, VDOP and TDOP are about 0.39 times the
/// exact values, and HDOP is 21.2 where the exact HDOP is 6.08: the
/// near-null direction of the normal matrix lies close to vertical and the
/// clock, and the rounding that moves its length also moves its horizontal
/// projection.
#[test]
fn weighted_dop_takes_the_qr_solve_where_the_numpy_inverse_has_no_dop() {
    let case = golden_case("recovery_cases", "weighted_cone_no_numpy_dop");
    let (los, weights, receiver) = case_geometry(&case);
    let exp = &case["expect"];
    let normal = test_support::normal_matrix_for(&los, &weights);
    let want_normal = exp["normal_matrix"].as_array().expect("normal_matrix");
    for (i, row) in normal.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            let want = parse_hex_float(want_normal[i][j].as_str().unwrap());
            assert_eq!(value.to_bits(), want.to_bits(), "A[{i}][{j}]");
        }
    }
    let variances = |key: &str| -> Vec<f64> {
        exp[key]
            .as_array()
            .unwrap_or_else(|| panic!("{key}"))
            .iter()
            .map(|v| parse_hex_float(v.as_str().unwrap()))
            .collect()
    };
    assert!(variances("numpy_dop_variances").iter().any(|&v| v < 0.0));
    let scaled = variances("numpy_dop_variances_largest_weight_scaled");
    assert!(scaled.iter().all(|&v| v >= 0.0));
    let largest = weights.iter().copied().fold(0.0, f64::max);
    assert_ne!(
        libm::frexp(largest).0,
        0.5,
        "largest weight is a power of two"
    );

    let single = dop(&los, &weights, receiver).expect("full-rank geometry has a DOP");
    let rescaled_gdop = scaled[0].sqrt() / largest.sqrt();
    assert_ne!(
        single.gdop.to_bits(),
        rescaled_gdop.to_bits(),
        "GDOP of the rescaled inverse"
    );
    let multi = single_clock_dop_multi(&los, &weights, receiver).expect("multi-system DOP");
    assert_eq!(dop_bits(&single), dop_bits(&multi));
    let rotation = ecef_to_enu_rotation(receiver.lat_rad, receiver.lon_rad);
    let general = dop_from_design_rows(&gnss_design_rows(&los), &weights, 3, rotation)
        .expect("full-rank design rows have a DOP");
    assert_eq!(dop_bits(&general), dop_bits(&single));
    assert_eq!(
        dop_bits(&single),
        [
            2.0293320078566644e16,
            1.5737029308650618e16,
            21.160950881188352,
            1.5737029308650618e16,
            1.28126792026425e16,
        ]
        .map(f64::to_bits)
    );
}

/// The weights of `weighted_cone_no_numpy_dop` times `4^-j`. No product in
/// the normal matrix is subnormal at these scales, so the caller's normal
/// matrix is the unscaled one times `4^-j` exactly, every `DGESV` operation
/// on it is the unscaled one scaled by a power of two, and NumPy's inverse
/// is the unscaled inverse times `4^j`: its variances are negative, and the
/// reference has no DOP. Every exact DOP scales by `2^j`. At `j = 480` that inverse is finite and the QR solve is
/// taken directly. At `j = 500` it overflows, so the inverse is formed again
/// at weights divided by `2^-1000`, the power of four at the largest weight.
/// That matrix is the unscaled normal matrix exactly, its inverse has the
/// same negative variances, and the DOP again comes from the QR solve at the
/// same rescaled weights. The DOPs of every single-clock entry point are
/// therefore the unscaled DOPs times `2^j`, bit for bit.
#[test]
fn power_of_four_weights_scale_the_dop_exactly_where_numpy_has_no_dop() {
    let case = golden_case("recovery_cases", "weighted_cone_no_numpy_dop");
    let (los, weights, receiver) = case_geometry(&case);
    let numpy_trace = parse_hex_float(
        case["expect"]["numpy_dop_variances"][0]
            .as_str()
            .expect("numpy_dop_variances"),
    );
    assert!(numpy_trace < 0.0);
    let rotation = ecef_to_enu_rotation(receiver.lat_rad, receiver.lon_rad);
    let rows = gnss_design_rows(&los);
    let unscaled = dop(&los, &weights, receiver).expect("full-rank geometry has a DOP");
    let normal = test_support::normal_matrix_for(&los, &weights);

    for (j, numpy_inverse_overflows) in [(480, false), (500, true)] {
        let scaled: Vec<f64> = weights.iter().map(|&w| libm::scalbn(w, -2 * j)).collect();
        let scaled_normal = test_support::normal_matrix_for(&los, &scaled);
        for (row, scaled_row) in normal.iter().zip(&scaled_normal) {
            for (value, scaled_value) in row.iter().zip(scaled_row) {
                assert_eq!(
                    scaled_value.to_bits(),
                    libm::scalbn(*value, -2 * j).to_bits()
                );
            }
        }
        assert_eq!(
            libm::scalbn(numpy_trace, 2 * j).is_finite(),
            !numpy_inverse_overflows,
            "j = {j}"
        );

        let want = [
            unscaled.gdop,
            unscaled.pdop,
            unscaled.hdop,
            unscaled.vdop,
            unscaled.tdop,
        ]
        .map(|value| libm::scalbn(value, j).to_bits());
        let single = dop(&los, &scaled, receiver).expect("full-rank geometry has a DOP");
        assert_eq!(dop_bits(&single), want, "dop, j = {j}");
        let multi = single_clock_dop_multi(&los, &scaled, receiver).expect("multi-system DOP");
        assert_eq!(dop_bits(&multi), want, "dop_multi, j = {j}");
        let general = dop_from_design_rows(&rows, &scaled, 3, rotation)
            .expect("full-rank design rows have a DOP");
        assert_eq!(dop_bits(&general), want, "dop_from_design_rows, j = {j}");
    }
}

/// Lines of sight along the three axes and `(0.6, 0.8, 0)` give design rows of
/// exact rank 4: `a r1 + b r2 + c r3 = r4` forces `a = 0.6`, `b = 0.8`,
/// `c = 0` and so `a + b + c = 1.4`, not 1. With `H` invertible,
/// `GDOP^2 = sum_i |H^-1 e_i|^2 / w_i`. Rational arithmetic on the binary64
/// inputs gives `|H^-1 e_4| = 4.99999999999999972244...`, so the GDOP is
/// `4.99999999999999972244... * 2^537`, which rounds to `0x61a4000000000000`,
/// at weights `[1, 1, 1, 2^-1074]` and at `[4, 4, 4, 2^-1074]`, and
/// 49999999999.99999859561065... at `[1e300, 1e300, 1e300, 1e-20]`. The
/// heavy rows' normal matrix absorbs the light row, so NumPy's inverse is
/// singular and the DOP comes from the QR solve. That solve scales each
/// weight's square root by the root of the weight scale rather than the
/// weight itself, so the light row keeps its value instead of underflowing.
#[test]
fn qr_solve_keeps_a_light_row_beside_rescaled_heavy_weights() {
    let los = [
        LineOfSight::new(1.0, 0.0, 0.0),
        LineOfSight::new(0.0, 1.0, 0.0),
        LineOfSight::new(0.0, 0.0, 1.0),
        LineOfSight::new(0.6, 0.8, 0.0),
    ];
    let receiver = Wgs84Geodetic {
        lat_rad: 0.3,
        lon_rad: -0.5,
        height_m: 0.0,
    };
    let rows = gnss_design_rows(&los);
    let rotation = ecef_to_enu_rotation(receiver.lat_rad, receiver.lon_rad);
    for light in [libm::scalbn(1.0, -1074), libm::scalbn(1.0, -1073)] {
        let unit = dop(&los, &[1.0, 1.0, 1.0, light], receiver).expect("rank-4 rows have a DOP");
        // Heavy weights 4^k scale to roots of exactly 1, so only the light
        // row's root and the final division by 2^k differ from unit weights.
        for heavy in [4.0, 16.0] {
            let weights = [heavy, heavy, heavy, light];
            let scaled = dop(&los, &weights, receiver).expect("rank-4 rows have a DOP");
            assert_eq!(scaled.gdop.to_bits(), unit.gdop.to_bits(), "heavy {heavy}");
            let general =
                dop_from_design_rows(&rows, &weights, 3, rotation).expect("rank-4 rows have a DOP");
            assert_eq!(general.gdop.to_bits(), unit.gdop.to_bits(), "heavy {heavy}");
            let multi = single_clock_dop_multi(&los, &weights, receiver).expect("multi-system DOP");
            assert_eq!(multi.gdop.to_bits(), unit.gdop.to_bits(), "heavy {heavy}");
        }
    }
    let exact = dop(&los, &[4.0, 4.0, 4.0, libm::scalbn(1.0, -1074)], receiver)
        .expect("rank-4 rows have a DOP");
    assert_eq!(exact.gdop.to_bits(), 0x61a4_0000_0000_0000);

    // Regression lock: the exact GDOP rounds to 5e10 (`0x42274876e8000000`);
    // the QR solve returns the next binary64 value above it.
    let far = dop(&los, &[1e300, 1e300, 1e300, 1e-20], receiver).expect("rank-4 rows have a DOP");
    assert_eq!(far.gdop.to_bits(), 0x4227_4876_e800_0001);
}

/// The geometry of `qr_solve_keeps_a_light_row_beside_rescaled_heavy_weights`
/// with heavy weights so far above the light weight that the light row's
/// root is subnormal once the largest root is scaled into `[1, 2)`. The QR
/// solve then scales the roots so the light root is in `[2^-969, 2^-968)`, and
/// divides `R^-1` by `2^r` before rounding it to binary64.
///
/// Exact values: `GDOP^2 = sum_i |H^-1 e_i|^2 / w_i` in rational arithmetic
/// on the binary64 inputs, with the square root taken by mpmath at 3000 bits,
/// gives `4.99999999999999972244... * 2^537` (`0x61a4000000000000`) beside
/// `2^-1074` and 5.000027832275681155e160 (`0x614c73938fdaa1f5`) at
/// `[1e300 x3, 1e-320]`; the heavy rows' terms are below `2^-2000` of the
/// sum.
///
/// Bound: with `a` and `b` the scaled heavy and light roots, and `p`, `q` the
/// binary64 values of 0.6 and 0.8, `DGEQR2` reduces the heavy rows exactly.
/// The first two reflectors each have `tau = 2` and store the light row's
/// entry divided by `-2a`, `p b / (2a)` and then `q b / (2a)`, and the light
/// row's last entry becomes `b - 2a (p b / (2a)) - 2a (q b / (2a))`, the last
/// diagonal of `R`, exactly `(1 - p - q) b`. Where `b / a < 2^-1022` the two
/// stored entries are subnormal, each with an absolute error up to `2^-1075`,
/// which moves that diagonal by up to `2^-1073 a`: relative to
/// `|1 - p - q| b = 0.4 b`, at most `5 * 2^-1074 * sqrt(w_heavy / w_light)`.
/// The GDOP is twice the inverse of that diagonal, times `2^-r`, up to the
/// rounding of the roots and design entries, of `1 / (2a)`, of the two
/// updates, of the back-substitution and of the norms: fewer than 32
/// roundings, each at most `2^-52` relative.
#[test]
fn qr_solve_keeps_a_light_row_past_the_normal_range_of_the_heavy_roots() {
    let los = [
        LineOfSight::new(1.0, 0.0, 0.0),
        LineOfSight::new(0.0, 1.0, 0.0),
        LineOfSight::new(0.0, 0.0, 1.0),
        LineOfSight::new(0.6, 0.8, 0.0),
    ];
    let receiver = Wgs84Geodetic {
        lat_rad: 0.3,
        lon_rad: -0.5,
        height_m: 0.0,
    };
    let rows = gnss_design_rows(&los);
    let rotation = ecef_to_enu_rotation(receiver.lat_rad, receiver.lon_rad);
    let lightest = libm::scalbn(1.0, -1074);
    // (heavy, light, exact GDOP, regression lock of the returned GDOP)
    let cases = [
        (
            libm::scalbn(1.0, 972),
            lightest,
            0x61a4_0000_0000_0000_u64,
            0x61a4_0000_0000_0008_u64,
        ),
        (
            libm::scalbn(1.0, 1022),
            lightest,
            0x61a4_0000_0000_0000,
            0x61a3_ffff_fb00_0001,
        ),
        (
            f64::MAX,
            lightest,
            0x61a4_0000_0000_0000,
            0x61a3_ffff_e200_002f,
        ),
        (1e300, 1e-320, 0x614c_7393_8fda_a1f5, 0x614c_7393_8fda_9d1a),
    ];
    for (heavy, light, exact_bits, lock_bits) in cases {
        let weights = [heavy, heavy, heavy, light];
        // The root of the power of four at the heavy weight, 2^k.
        let root = libm::scalbn(1.0, (libm::frexp(heavy).1 - 1).div_euclid(2));
        assert!(light.sqrt() / root < f64::MIN_POSITIVE, "heavy {heavy:e}");

        let exact = f64::from_bits(exact_bits);
        let bound = 5.0 * (libm::scalbn(heavy.sqrt(), -1074) / light.sqrt()) + 32.0 * f64::EPSILON;
        let single = dop(&los, &weights, receiver).expect("rank-4 rows have a DOP");
        let error = ((single.gdop - exact) / exact).abs();
        assert!(
            error <= bound,
            "heavy {heavy:e}: GDOP {:e}, relative error {error:e} above {bound:e}",
            single.gdop
        );
        // Regression lock for the bits within that bound.
        assert_eq!(single.gdop.to_bits(), lock_bits, "heavy {heavy:e}");

        let general =
            dop_from_design_rows(&rows, &weights, 3, rotation).expect("rank-4 rows have a DOP");
        assert_eq!(dop_bits(&general), dop_bits(&single), "heavy {heavy:e}");
        let multi = single_clock_dop_multi(&los, &weights, receiver).expect("multi-system DOP");
        assert_eq!(dop_bits(&multi), dop_bits(&single), "heavy {heavy:e}");
    }
}

/// Lines of sight `(1, 0, 0)`, `(0, 1, 0)`, `(0, 0, 1)` and `(0.6, 0.8, 0)`.
fn axis_lines_of_sight() -> [LineOfSight; 4] {
    [
        LineOfSight::new(1.0, 0.0, 0.0),
        LineOfSight::new(0.0, 1.0, 0.0),
        LineOfSight::new(0.0, 0.0, 1.0),
        LineOfSight::new(0.6, 0.8, 0.0),
    ]
}

/// The exact GDOP of [`axis_lines_of_sight`] at weight `2^-k` for the rows
/// marked `light` and 1 for the others, rounded to binary64.
///
/// With `p` and `q` the binary64 values of 0.6 and 0.8 and `D = 1 - p - q`,
/// the columns of `H^-1` for the rows `[-e_x, -e_y, -e_z, 1]` are
/// `(q - 1, -p, -p, -p) / D`, `(-q, p - 1, -q, -q) / D`, `(0, 0, -1, 0)` and
/// `(1, 1, 1, 1) / D`. `GDOP^2 = sum_i |H^-1 e_i|^2 / w_i`, with
/// `|H^-1 e_i|^2` equal to `((1 - q)^2 + 3 p^2) / D^2`,
/// `(3 q^2 + (1 - p)^2) / D^2`, `D^2 / D^2` and `4 / D^2`. With `p = P 2^-53`
/// and `q = Q 2^-53`, that is `N / Dn^2` for the integers `Dn = 2^53 - P - Q`
/// and `N`, the sum of those four numerators times `2^106`, each times `2^k`
/// for a light row. The integer square root of `floor(4^t N / Dn^2)` is
/// `floor(2^t GDOP)`, with at least 64 bits; a sticky bit below it marks an
/// inexact root, and `round_binary64` rounds the result to nearest even.
fn axis_rows_exact_gdop(k: u32, light: [bool; 4]) -> f64 {
    let integer = |value: f64| BigInt::from(libm::scalbn(value, 53) as i64);
    let square = |value: &BigInt| value * value;
    let one = BigInt::from(1_u8) << 53_u32;
    let (p, q) = (integer(0.6), integer(0.8));
    let d = &one - &p - &q;
    let numerators = [
        square(&(&one - &q)) + square(&p) * 3_u32,
        square(&q) * 3_u32 + square(&(&one - &p)),
        square(&d),
        BigInt::from(1_u8) << 108_u32,
    ];
    let n: BigInt = numerators
        .into_iter()
        .zip(light)
        .map(|(numerator, light)| if light { numerator << k } else { numerator })
        .sum();
    // sqrt(N) >= 1 and |Dn| < 2^bits(Dn), so 2^t GDOP > 2^64.
    let t = 64 + d.bits();
    let scaled = n << (2 * t);
    let d_squared = square(&d);
    let root = (&scaled / &d_squared).sqrt();
    let inexact = square(&root) * &d_squared != scaled;
    let with_sticky = (root << 1_u32) + BigInt::from(u8::from(inexact));
    round_binary64(&with_sticky, usize::try_from(t + 1).expect("shift fits"))
}

/// The 24 orders of four rows.
fn orders_of_four() -> Vec<[usize; 4]> {
    let mut orders = Vec::with_capacity(24);
    for first in 0..4 {
        for second in (0..4).filter(|&i| i != first) {
            for third in (0..4).filter(|&i| i != first && i != second) {
                orders.push([first, second, third, 6 - first - second - third]);
            }
        }
    }
    orders
}

/// The DOP bits of [`axis_lines_of_sight`] at weight `2^-k` for the rows
/// marked `light` and 1 for the others, at latitude 0.3 rad, longitude
/// -0.5 rad and height 0. Every one of the 24 orders of the rows must give
/// the same bits on `dop`, `dop_from_design_rows` and single-clock
/// `dop_multi`.
fn axis_rows_dop_in_every_order(k: i32, light: [bool; 4]) -> [u64; 5] {
    let lines = axis_lines_of_sight();
    let receiver = Wgs84Geodetic {
        lat_rad: 0.3,
        lon_rad: -0.5,
        height_m: 0.0,
    };
    let rotation = ecef_to_enu_rotation(receiver.lat_rad, receiver.lon_rad);
    let light_weight = libm::scalbn(1.0, -k);
    let mut first = None;
    for order in orders_of_four() {
        let los: Vec<_> = order.iter().map(|&row| lines[row]).collect();
        let weights: Vec<_> = order
            .iter()
            .map(|&row| if light[row] { light_weight } else { 1.0 })
            .collect();
        let at = format!("k = {k}, rows in order {order:?}");
        let single = dop(&los, &weights, receiver)
            .unwrap_or_else(|err| panic!("{at}: rank-4 rows have a DOP: {err}"));
        let want = *first.get_or_insert(dop_bits(&single));
        assert_eq!(dop_bits(&single), want, "dop, {at}");
        let general = dop_from_design_rows(&gnss_design_rows(&los), &weights, 3, rotation)
            .unwrap_or_else(|err| panic!("{at}: rank-4 rows have a DOP: {err}"));
        assert_eq!(dop_bits(&general), want, "dop_from_design_rows, {at}");
        let multi = single_clock_dop_multi(&los, &weights, receiver)
            .unwrap_or_else(|err| panic!("{at}: multi-system DOP: {err}"));
        assert_eq!(dop_bits(&multi), want, "dop_multi, {at}");
    }
    first.expect("24 orders")
}

/// [`axis_lines_of_sight`] at weights `[1, 1, 1, 2^-k]`. NumPy's inverse of
/// the normal matrix has no DOP at these weights, so the DOP comes from the
/// QR solve. Reduced in a heavy row's reflector, the light row would keep its
/// entries only to about `2^(k/2 - 53)` relative. The rows span `2^(k/2)`,
/// more than 2, so the QR solve pivots, every order of the rows gives
/// the same bits on every single-clock entry point, and the GDOP is the exact
/// value rounded to binary64 ([`axis_rows_exact_gdop`]).
#[test]
fn qr_solve_keeps_a_light_row_in_every_order_of_the_rows() {
    let light = [false, false, false, true];
    // The value `qr_solve_keeps_a_light_row_beside_rescaled_heavy_weights`
    // states at k = 1074.
    assert_eq!(
        axis_rows_exact_gdop(1074, light).to_bits(),
        0x61a4_0000_0000_0000
    );
    for k in [60_i32, 80, 100, 106, 1074] {
        let bits = axis_rows_dop_in_every_order(k, light);
        let exact = axis_rows_exact_gdop(k.unsigned_abs(), light);
        assert_eq!(bits[0], exact.to_bits(), "k = {k}: exact GDOP {exact:e}");
    }
}

/// [`axis_lines_of_sight`] at weights `[2^-k, 1, 1, 2^-k]`: the heavy rows
/// `(0, 1, 0)` and `(0, 0, 1)` have no entry in the first column. A heavy
/// row reduced in the first reflector would be mixed into both light rows
/// with coefficients near 1, and their entries would come out as differences
/// of unit values, lost once `k` passes about 106. Every order of the rows
/// gives the same bits on every single-clock entry point, within a derived
/// bound of the exact GDOP ([`axis_rows_exact_gdop`]).
///
/// Pivots: `k` is even and at least 54, so the light root `b = 2^(-k/2)` is
/// exact with `b^2 <= 2^-54`, every column scale is 1, and the scaled rows
/// are `Y = (0, -1, 0, 1)`, `Z = (0, 0, -1, 1)`, `X = b (-1, 0, 0, 1)` and
/// `L = b (-p, -q, 0, 1)`, with `p` and `q` the binary64 values of 0.6 and
/// 0.8. The rows span `1 / b`, more than 2, so the QR solve pivots: on
/// `Y` in the second column, on `Z` in the third, on `X` in the first, then
/// on `L` in the clock column. At each step the first column holding the
/// largest remaining magnitude has it in one row only, so every order gives
/// the same pivots, and rows outside a reflector enter it only as exact zero
/// terms, so every order gives the same bits.
///
/// Bound, to first order in `u = 2^-53`: the first reflector rounds
/// `1 + q^2 b^2 / 2` and `1 + q b^2 / 2` to 1 and leaves `X` and `L` at their
/// scaled entries. That moves the light rows by at most `2 b^2` relative,
/// and `B` by at most `8 b^2 <= 4u` after the cancellation in the light
/// block's determinant `(p + q - 1) b^2`. The second reflector is the
/// identity. The third reduces the light block `[[-b, b], [-p b, (1 - q) b]]`:
/// `s = sqrt(1 + p^2)` is within `1.5u`, `tau = (1 + s) / s` within `2.7u`,
/// `v = p / (1 + s)` within `3.9u` and `w = b (1 + (1 - q) v)` within
/// `1.3u`. `R_23 = b - tau w`, near `-0.96 b`, subtracts `1.96 b` within
/// `4u`, so it is within `9.1u`; `R_33 = (1 - q) b - tau v w`, near
/// `-0.343 b`, subtracts `0.543 b` within `8.8u`, so it is within `14.9u`.
/// The back-substitution gives the light entries of `B`, `1 / R_33`,
/// `1 / (b s)` and `-R_23 / (R_33 b s)`, within `15.9u`, `2.5u` and `28.4u`;
/// the others are `1 / R_33` within `16.9u`, or 0, or 1, or near `b` or `b^2`
/// beside `1 / b`. The GDOP is the norm of the entries of `B`, so it is
/// within the largest of their errors, `28.4u`, plus `2u` for each of the
/// eight `hypot` calls on any path to it, and `4u` from the first reflector:
/// below `64u = 32 * 2^-52`.
#[test]
fn qr_solve_keeps_two_light_rows_where_the_heavy_rows_miss_a_column() {
    let light = [true, false, false, true];
    let bound = 32.0 * f64::EPSILON;
    for k in [56_i32, 80, 104, 200, 1074] {
        let bits = axis_rows_dop_in_every_order(k, light);
        let exact = axis_rows_exact_gdop(k.unsigned_abs(), light);
        let gdop = f64::from_bits(bits[0]);
        let error = ((gdop - exact) / exact).abs();
        assert!(
            error <= bound,
            "k = {k}: GDOP {gdop:e}, relative error {error:e} above {bound:e}"
        );
        // Regression lock for the bits within that bound: three binary64
        // steps below the exact value.
        assert_eq!(bits[0], exact.to_bits() - 3, "k = {k}");
    }
}

/// Caller rows `s [[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1], [0, 0, 0, d]]` at
/// equal weights `w`, a power of four. The rows have exact rank 4; the
/// normal matrix loses `(s d)^2 w` beside `s^2 w`, or overflows both at the
/// caller's weights and with the weights divided by `w`, so the DOP comes
/// from the QR solve. Every column's largest magnitude is `s`
/// and the root scale is `2^r = w^(1/2)`, so every scaled root is 1 and the
/// scaled design is the upper triangular
/// `[[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1], [0, 0, 0, d]]`, exact even
/// where `d` is subnormal, which `DGEQR2` and the pivoting leave unchanged.
/// `R^-1` has entries 1 and `±1/d`, and `B` is `R^-1 / (s w^(1/2))`. In each
/// case `R^-1` or `2^-r R^-1` passes the binary64 range though `B` does not.
/// In the first two, `2^-r` is above 1; in the next three, `R^-1` itself
/// overflows; in the last, `R^-1` overflows and `B` is far below 1.
///
/// Exact value: `GDOP^2 = (3 + 4 / d^2) / (s^2 w)`, so the GDOP is the power
/// of two `2 / (d s w^(1/2))` times `sqrt(1 + 3 d^2 / 4)`, which is within
/// `2^-2000` relative of 1. That power of two is the exact GDOP rounded to
/// binary64.
///
/// Bound: the entries of `B` are exact powers of two or zero, except that in
/// the last case the entries `1 / (s w^(1/2)) = 2^-1130` underflow to zero,
/// which moves the GDOP by less than `2^-2000` relative. Each row norm folds
/// four `hypot` calls over its row and GDOP folds four more over the row
/// norms. Each call is within one ulp, at most `2^-52` relative, and `hypot`
/// adds no relative error to that of its arguments, so GDOP is within
/// `(1 + 2^-52)^8 - 1 < 9 * 2^-52` relative of the exact value.
#[test]
fn qr_solve_keeps_a_finite_inverse_factor_where_r_inverse_overflows() {
    let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    // (log2 s, log2 d, log2 w, regression lock of the returned GDOP)
    let cases = [
        (100, -1000, -60, 0x7a1f_ffff_ffff_ffff_u64),
        (20, -1010, -40, 0x7f1f_ffff_ffff_ffff),
        (100, -1030, 0, 0x7a1f_ffff_ffff_ffff),
        (100, -1030, -60, 0x7bff_ffff_ffff_ffff),
        (60, -1040, 0, 0x7d3f_ffff_ffff_ffff),
        (1000, -1030, 260, 0x39bf_ffff_ffff_ffff),
    ];
    for (s_exponent, d_exponent, w_exponent, lock_bits) in cases {
        let s = libm::scalbn(1.0, s_exponent);
        let d = libm::scalbn(1.0, d_exponent);
        let w = libm::scalbn(1.0, w_exponent);
        let rows = vec![
            vec![s, 0.0, 0.0, s],
            vec![0.0, s, 0.0, s],
            vec![0.0, 0.0, s, s],
            vec![0.0, 0.0, 0.0, s * d],
        ];
        // The largest entries of R^-1 and of 2^-r R^-1 are 2^-log2(d) and
        // 2^(-log2(d) - log2(w) / 2).
        assert!(
            (-d_exponent).max(-d_exponent - w_exponent / 2) > 1023,
            "log2 s = {s_exponent}: R^-1 and 2^-r R^-1 are finite"
        );

        let exact = libm::scalbn(1.0, 1 - d_exponent - s_exponent - w_exponent / 2);
        let bound = 9.0 * f64::EPSILON;
        let at = format!("log2 s = {s_exponent}, log2 d = {d_exponent}, log2 w = {w_exponent}");
        let general = dop_from_design_rows(&rows, &[w; 4], 3, identity)
            .unwrap_or_else(|err| panic!("{at}: rank-4 rows have a DOP: {err}"));
        let error = ((general.gdop - exact) / exact).abs();
        assert!(
            error <= bound,
            "{at}: GDOP {:e}, relative error {error:e} above {bound:e}",
            general.gdop
        );
        // Regression lock for the bits within that bound: one binary64 step
        // below the exact value.
        assert_eq!(general.gdop.to_bits(), lock_bits, "{at}");
    }
}

/// Coplanar lines of sight (`5 z = -(2 x + 3 y)` exactly) give design rows of
/// rank 3. The exact rank test refuses them on every single-clock path,
/// including caller-supplied design rows.
#[test]
fn rank_deficient_single_clock_rows_are_singular() {
    let los = [
        [-19_473_687, 186_733_586],
        [-101_727_042, -141_438_116],
        [-200_866_229, 62_871_800],
        [202_782_814, -46_571_941],
        [-202_082_434, 54_353_391],
        [-166_326_156, -76_359_627],
        [78_497_661, 155_987_470],
    ]
    .map(|[a, b]| {
        let q = 1.0 / f64::from(1 << 30);
        LineOfSight::new(
            5.0 * f64::from(a) * q,
            5.0 * f64::from(b) * q,
            -f64::from(2 * a + 3 * b) * q,
        )
    });
    let weights = [
        1.1388820173184697,
        1.789139935561195,
        1.1748429011460555,
        1.315868388050406,
        0.9638696335803894,
        1.431006557791592,
        0.7189422360603914,
    ];
    let receiver = Wgs84Geodetic::new(0.5, 0.2, 0.0).unwrap();
    let rows: Vec<Vec<f64>> = los
        .iter()
        .map(|l| vec![-l.e_x, -l.e_y, -l.e_z, 1.0])
        .collect();
    let rotation = ecef_to_enu_rotation(receiver.lat_rad, receiver.lon_rad);
    assert_eq!(dop(&los, &weights, receiver), Err(DopError::Singular));
    assert_eq!(
        single_clock_dop_multi(&los, &weights, receiver),
        Err(DopError::Singular)
    );
    assert_eq!(
        geometry_cofactor(&los, &weights, receiver).map(|_| ()),
        Err(DopError::Singular)
    );
    assert_eq!(
        geometry_cofactor_from_design_rows(&rows, &weights, 3, rotation).map(|_| ()),
        Err(DopError::Singular)
    );
    assert_eq!(
        dop_from_design_rows(&rows, &weights, 3, rotation),
        Err(DopError::Singular)
    );
}

/// Lines of sight whose normal matrix has a zero Z diagonal in binary64
/// although the design has exact rank 4 (see
/// `dop_matches_dop_multi_where_the_normal_matrix_loses_a_column`).
fn lost_column_geometry() -> (Vec<LineOfSight>, Vec<f64>, Wgs84Geodetic) {
    let t = libm::scalbn(1.0, -600);
    let los = vec![
        LineOfSight::new(1.0, 0.0, t),
        LineOfSight::new(-1.0, 0.0, t),
        LineOfSight::new(0.0, 1.0, -t),
        LineOfSight::new(0.0, -1.0, -t),
    ];
    (
        los,
        vec![1.0; 4],
        Wgs84Geodetic::new(0.0, 0.0, 0.0).unwrap(),
    )
}

fn gnss_design_rows(los: &[LineOfSight]) -> Vec<Vec<f64>> {
    los.iter()
        .map(|l| vec![-l.e_x, -l.e_y, -l.e_z, 1.0])
        .collect()
}

/// Caller-supplied rows `[-e_x, -e_y, -e_z, 1]` with the ECEF-to-ENU rotation
/// give `dop`'s scalars bit for bit where the `DGESV` inverse has no finite
/// non-negative variances and the DOP comes from the column-scaled QR solve:
/// RTKLIB's `near_singular` geometry, whose NumPy inverse has negative
/// variances, and the geometry whose normal matrix loses the Z column, whose
/// cofactor overflows although every DOP is finite.
#[test]
fn design_rows_match_dop_where_the_numpy_inverse_has_no_dop() {
    let near_singular = case_geometry(&golden_case("recovery_cases", "rtklib_near_singular"));
    for (name, (los, weights, receiver)) in [
        ("near_singular", near_singular),
        ("lost_column", lost_column_geometry()),
    ] {
        let rotation = ecef_to_enu_rotation(receiver.lat_rad, receiver.lon_rad);
        let single = dop(&los, &weights, receiver).expect("full-rank geometry has a DOP");
        let general = dop_from_design_rows(&gnss_design_rows(&los), &weights, 3, rotation)
            .unwrap_or_else(|err| panic!("{name}: full-rank design rows have a DOP: {err}"));
        assert_eq!(dop_bits(&general), dop_bits(&single), "{name}");
    }
}

/// RTKLIB's `near_singular` geometry has no NumPy cofactor: the `DGESV`
/// inverse has negative variances (`numpy_dop_variances` in
/// `dop_golden.json`). The rows have exact rank 4 and the exact cofactor is
/// finite, so `geometry_cofactor` returns `B B^T` for the inverse triangular
/// factor `B` of the column-scaled QR solve whose row norms give `dop`'s
/// scalars. No reference forms this matrix, and the design's condition number
/// is far beyond `1/eps`, so no rounding bound ties it to the exact cofactor
/// (the DOPs from `B` are about 8% below mpmath's `exact_dops_decimal`). Its
/// bits are a regression lock.
///
/// The trace sums the squares of the entries of `B`: 16 products and 15
/// additions of non-negative terms, a relative error of about `16 * 2^-53`,
/// so its square root is within about `9 * 2^-53` of the exact norm of `B`.
/// GDOP is the `hypot` chain over the same entries, at most 8 calls deep,
/// each within one ulp, so within `16 * 2^-53`. The two differ by less than
/// `25 * 2^-53`, below `16 * f64::EPSILON`.
#[test]
fn geometry_cofactor_recovers_where_the_numpy_inverse_has_negative_variances() {
    let case = golden_case("recovery_cases", "rtklib_near_singular");
    let (los, weights, receiver) = case_geometry(&case);
    let cofactor = geometry_cofactor(&los, &weights, receiver).expect("finite cofactor");
    let lock: [[f64; 4]; 4] = [
        [
            2.0602309466596707e32,
            -5.29922647832454e32,
            3.1985007159363418e32,
            3.671796858256535e32,
        ],
        [
            -5.29922647832454e32,
            1.3630414257249162e33,
            -8.22702896075169e32,
            -9.444418425566008e32,
        ],
        [
            3.1985007159363418e32,
            -8.22702896075169e32,
            5.169970783846378e32,
            5.904016695337151e32,
        ],
        [
            3.671796858256535e32,
            -9.444418425566008e32,
            5.904016695337151e32,
            6.746795479094282e32,
        ],
    ];
    assert_eq!(
        cofactor.state.map(|row| row.map(f64::to_bits)),
        lock.map(|row| row.map(f64::to_bits))
    );

    let gdop = dop(&los, &weights, receiver).expect("dop").gdop;
    let trace = (0..4).map(|i| cofactor.state[i][i]).sum::<f64>();
    assert!(
        (trace.sqrt() - gdop).abs() <= 16.0 * f64::EPSILON * gdop,
        "sqrt(trace) {:e}, gdop {gdop:e}",
        trace.sqrt()
    );

    let rotation = ecef_to_enu_rotation(receiver.lat_rad, receiver.lon_rad);
    let general =
        geometry_cofactor_from_design_rows(&gnss_design_rows(&los), &weights, 3, rotation)
            .expect("full-rank design rows have a cofactor");
    for (general_row, row) in general.state.iter().zip(&cofactor.state) {
        assert_eq!(
            general_row.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            row.map(f64::to_bits)
        );
    }
    let covariance = position_covariance_from_geometry_m2(&los, &weights, receiver, 1.0)
        .expect("finite position covariance");
    assert_eq!(
        covariance.enu_m2.map(|row| row.map(f64::to_bits)),
        cofactor.position_enu.map(|row| row.map(f64::to_bits))
    );
}

/// Lines of sight, weights and receiver.
type Geometry = (Vec<LineOfSight>, Vec<f64>, Wgs84Geodetic);

/// Constant-elevation cones whose rounded lines of sight have exact rank 4,
/// as binary64 bits, at receiver height 0 with unit weights. NumPy's `DGESV`
/// inverse has no DOP on any of them, so `dop` takes the column-scaled QR
/// solve.
fn qr_cone_geometries() -> Vec<(&'static str, Geometry)> {
    let cone = |lat: u64, lon: u64, los: &[[u64; 3]]| {
        let los: Vec<LineOfSight> = los
            .iter()
            .map(|e| {
                let [x, y, z] = e.map(f64::from_bits);
                LineOfSight::new(x, y, z)
            })
            .collect();
        let weights = vec![1.0; los.len()];
        let receiver = Wgs84Geodetic::new(f64::from_bits(lat), f64::from_bits(lon), 0.0)
            .expect("valid receiver");
        (los, weights, receiver)
    };
    vec![
        (
            "cone_a",
            cone(
                0x3fc7_55fe_bced_e3cc,
                0xc007_10a2_ee74_2c86,
                &[
                    [
                        0xbfe7_aeab_9bc4_4319,
                        0x3fe5_7925_97e2_e7b2,
                        0xbfa6_e6d5_4f5a_b7ca,
                    ],
                    [
                        0xbfe6_4806_dd95_e86f,
                        0x3fe5_fd71_ffe8_eb77,
                        0x3fca_86eb_a31d_e468,
                    ],
                    [
                        0xbfd0_258d_9ec9_69a0,
                        0xbfed_4ac3_39a5_032d,
                        0x3fd4_145f_6bbe_d598,
                    ],
                    [
                        0xbfe8_693e_921e_33ff,
                        0x3fdd_dcc6_ee4e_9aba,
                        0xbfdc_a586_e0f5_730c,
                    ],
                ],
            ),
        ),
        (
            "cone_b",
            cone(
                0x3fd0_688c_d180_b436,
                0xc004_30bc_1a3a_c81b,
                &[
                    [
                        0xbfea_d17a_c977_cfdb,
                        0xbfda_b7f2_dcd3_30fa,
                        0xbfd6_7a3e_4618_de14,
                    ],
                    [
                        0xbfd7_2776_0917_feb2,
                        0xbfed_d4d6_c5ce_6fb6,
                        0xbf7f_0c70_a752_3940,
                    ],
                    [
                        0xbfef_baa6_a73f_4d5e,
                        0x3f90_258e_f142_e910,
                        0x3fc0_7f35_d3dd_82f6,
                    ],
                    [
                        0xbfee_09ba_42b3_0f1a,
                        0x3fa3_87b5_36da_1700,
                        0x3fd5_ee05_7690_2e48,
                    ],
                    [
                        0xbfd3_bbbd_0df2_f7ba,
                        0xbfe7_3842_cdda_c38a,
                        0x3fe3_af4e_787b_fbd7,
                    ],
                    [
                        0xbfe5_24a4_d710_c8ec,
                        0xbfc6_cba3_bf24_711c,
                        0x3fe7_5596_0fb7_6ce7,
                    ],
                    [
                        0xbfe6_d091_928a_3bd9,
                        0xbfbf_418b_cdbf_6a70,
                        0x3fe6_1885_8063_cf52,
                    ],
                ],
            ),
        ),
        (
            "cone_c",
            cone(
                0x3ff7_502a_d144_253e,
                0x3fdd_6bba_3543_db6c,
                &[
                    [
                        0xbfd5_f717_c48c_48db,
                        0x3f7e_5e87_9594_38b0,
                        0x3fee_0e2d_ace8_e11e,
                    ],
                    [
                        0x3fdf_0d8b_c390_71a1,
                        0x3fcd_b379_0c7e_f3a2,
                        0x3fea_fa48_6db6_9ef6,
                    ],
                    [
                        0xbfd5_e540_7a0b_dd93,
                        0xbf69_63f7_2897_05e0,
                        0x3fee_11a1_45f6_0ce3,
                    ],
                    [
                        0xbfd5_cccb_e530_3f7d,
                        0xbf8e_0501_94fd_9c10,
                        0x3fee_152d_3dbb_a8f5,
                    ],
                    [
                        0xbf87_6e39_f0e7_8c80,
                        0xbfd8_5257_72d8_3ddd,
                        0x3fed_98d2_b433_6722,
                    ],
                ],
            ),
        ),
    ]
}

/// Where `dop` takes the column-scaled QR solve, every cofactor helper takes
/// the same solve. `Q` is `B B^T` and the ENU block is `T T^T`, where `T`
/// holds the rotated position rows of `B` whose norms give HDOP and VDOP, so
/// every variance is a sum of squares and the square roots of the ENU and
/// clock variance sums agree with `dop`'s scalars to rounding.
///
/// With `u = 2^-53` and each `hypot` call within one ulp (`2u`):
/// - Every variance sums four squares, within `4u` relative. The sums formed
///   here add at most three additions of non-negative terms, so every
///   argument is within `7u`. A square root halves that and adds `u`: within
///   `4.5u` of the norm of the same entries.
/// - Each scalar folds `hypot` over the same entries: VDOP and TDOP four
///   calls deep, HDOP five, PDOP seven and GDOP eight, so within `16u` of
///   that norm.
/// - PDOP is the norm of the unrotated position rows of `B`, while its
///   argument here comes from `T`. Each entry of `T` is the product of a
///   rotation row with a column of `B` divided by its largest entry, three
///   terms and two scalings, with an error of at most `5u` times that
///   column's norm, or `8.7u` times it over the three rotated entries of the
///   column. The rotation rows come from `sin` and `cos` within
///   one ulp and products within `u/2`, so `R` preserves norms to within
///   `3.5u`. The norms of `T` and of `B`'s position rows differ by at most
///   `12.2u`.
///
/// Every pair therefore differs by at most `4.5u + 12.2u + 16u < 64u`,
/// `32 * f64::EPSILON`.
#[test]
fn cofactor_helpers_take_the_solve_dop_takes() {
    let near_singular = case_geometry(&golden_case("recovery_cases", "rtklib_near_singular"));
    let weighted = case_geometry(&golden_case("recovery_cases", "weighted_cone_no_numpy_dop"));
    let mut geometries = qr_cone_geometries();
    geometries.push(("rtklib_near_singular", near_singular));
    geometries.push(("weighted_cone_no_numpy_dop", weighted));
    let bound = 32.0 * f64::EPSILON;
    for (name, (los, weights, receiver)) in geometries {
        let rotation = ecef_to_enu_rotation(receiver.lat_rad, receiver.lon_rad);
        let d = dop(&los, &weights, receiver).expect("full-rank geometry has a DOP");
        let cofactor = geometry_cofactor(&los, &weights, receiver)
            .unwrap_or_else(|err| panic!("{name}: finite cofactor: {err}"));
        let q = cofactor.state;
        let enu = cofactor.position_enu;
        for i in 0..4 {
            assert!(q[i][i] >= 0.0, "{name}: Q[{i}][{i}] = {:e}", q[i][i]);
        }
        for i in 0..3 {
            assert!(enu[i][i] >= 0.0, "{name}: ENU[{i}][{i}] = {:e}", enu[i][i]);
        }

        let trace = q[0][0] + q[1][1] + q[2][2] + q[3][3];
        for (label, variance, scalar) in [
            ("gdop", trace, d.gdop),
            ("pdop", enu[0][0] + enu[1][1] + enu[2][2], d.pdop),
            ("hdop", enu[0][0] + enu[1][1], d.hdop),
            ("vdop", enu[2][2], d.vdop),
            ("tdop", q[3][3], d.tdop),
        ] {
            assert!(
                (variance.sqrt() - scalar).abs() <= bound * scalar,
                "{name}: sqrt of the {label} variance {:e}, {label} {scalar:e}",
                variance.sqrt()
            );
        }

        let rows = gnss_design_rows(&los);
        let general = geometry_cofactor_from_design_rows(&rows, &weights, 3, rotation)
            .unwrap_or_else(|err| panic!("{name}: design-row cofactor: {err}"));
        for (general_row, row) in general.state.iter().zip(&q) {
            assert_eq!(
                general_row.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                row.map(f64::to_bits),
                "{name}"
            );
        }
        assert_eq!(
            general.position_rotated.map(|row| row.map(f64::to_bits)),
            enu.map(|row| row.map(f64::to_bits)),
            "{name}"
        );
        let general_dop =
            dop_from_design_rows(&rows, &weights, 3, rotation).expect("design-row DOP");
        assert_eq!(dop_bits(&general_dop), dop_bits(&d), "{name}");

        let covariance = position_covariance_from_geometry_m2(&los, &weights, receiver, 1.0)
            .expect("finite position covariance");
        assert_eq!(
            covariance.enu_m2.map(|row| row.map(f64::to_bits)),
            enu.map(|row| row.map(f64::to_bits)),
            "{name}"
        );
        // The ENU block is positive semidefinite in exact arithmetic, so the
        // ellipse from the geometry is the ellipse of the returned block.
        let block = horizontal_error_ellipse(enu, 0.95)
            .unwrap_or_else(|err| panic!("{name}: ENU block is not PSD: {err}"));
        let ellipse = error_ellipse_from_geometry(&los, &weights, receiver, 1.0, 0.95)
            .expect("horizontal ellipse");
        assert_eq!(
            [
                ellipse.chi_square_scale,
                ellipse.semi_major_m,
                ellipse.semi_minor_m,
                ellipse.azimuth_rad,
            ]
            .map(f64::to_bits),
            [
                block.chi_square_scale,
                block.semi_major_m,
                block.semi_minor_m,
                block.azimuth_rad,
            ]
            .map(f64::to_bits),
            "{name}"
        );
        assert!(ellipse.semi_major_m > 0.0, "{name}");
    }
}

/// SplitMix64.
fn random_bits(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[test]
fn rank_residues_are_those_of_the_exact_integers() {
    let mut state = 1;
    let prime = BigInt::from(RANK_PRIME);
    let edges = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        f64::MAX,
        f64::MIN,
        f64::from_bits(1),
        5e-324,
        f64::NAN,
    ];
    let random = (0..2000).map(|_| f64::from_bits(random_bits(&mut state)));
    for value in edges.into_iter().chain(random) {
        let exact: BigInt = ((exact_integer(value) % &prime) + &prime) % &prime;
        assert_eq!(
            BigInt::from(rank_residue(value)) % &prime,
            exact,
            "{value:e}"
        );
    }
    for _ in 0..2000 {
        let [a, b, c, d] = std::array::from_fn(|i| match random_bits(&mut state) % 8 {
            0 => RANK_PRIME - 1 - i as u64,
            1 => i as u64,
            _ => random_bits(&mut state) % RANK_PRIME,
        });
        let big = BigInt::from;
        let exact: BigInt = ((big(a) * big(b) - big(c) * big(d)) % &prime + &prime) % &prime;
        assert_eq!(big(rank_cross(a, b, c, d)), exact);
    }
}

#[test]
fn rank_modulo_a_prime_decides_as_the_exact_elimination() {
    let mut state = 2;
    let mut verdicts = [0; 2];
    for case in 0..3000 {
        let mut pick = |n: u64| random_bits(&mut state) % n;
        let p = 1 + pick(6) as usize;
        let count = pick(10) as usize;
        let spread = [0, 4, 900][case % 3];
        let mut rows: Vec<Vec<f64>> = (0..count)
            .map(|_| {
                (0..p)
                    .map(|_| {
                        let value = pick(7) as f64 - 3.0;
                        let fraction = [0.0, pick(1 << 40) as f64 / 3.0][pick(2) as usize];
                        let exponent = pick(2 * spread + 1) as i32 - spread as i32;
                        libm::scalbn(value + fraction, exponent)
                    })
                    .collect()
            })
            .collect();
        // Dependent rows and columns, exactly.
        if count > 1 && pick(2) == 0 {
            let (from, to) = (pick(count as u64) as usize, pick(count as u64) as usize);
            rows[to] = rows[from].iter().map(|x| -2.0 * x).collect();
        }
        if p > 1 && pick(3) == 0 {
            for row in &mut rows {
                row[p - 1] = 0.25 * row[0];
            }
        }
        let weights: Vec<f64> = (0..count)
            .map(|_| [1.0, 1.0, 1.0, 0.0, f64::NAN, 2.5][pick(6) as usize])
            .collect();
        let exact = design_rows_have_full_rank_exact(&rows, &weights);
        verdicts[usize::from(exact)] += 1;
        assert_eq!(
            design_rows_have_full_rank_modulo_prime(&rows, &weights),
            exact
        );
        assert_eq!(design_rows_have_full_rank(&rows, &weights), exact);
    }
    assert!(verdicts.iter().all(|&count| count > 300), "{verdicts:?}");
}

/// The only 3x3 minor of these rows is the prime times 2^-40.
#[test]
fn full_rank_with_a_determinant_divisible_by_the_prime_is_found() {
    let step = libm::scalbn(1.0, -20);
    let rows = [
        vec![0.0, 0.0, 1.0],
        vec![2048.0, step, 1.0],
        vec![step, 1024.0, 1.0],
    ];
    let weights = [1.0; 3];
    assert!(!design_rows_have_full_rank_modulo_prime(&rows, &weights));
    assert!(design_rows_have_full_rank_exact(&rows, &weights));
    assert!(design_rows_have_full_rank(&rows, &weights));
}
