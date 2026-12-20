#![cfg(sidereon_repo_tests)]
//! Lunar Principal-Axis (PA) and Mean-Earth/Polar-Axis (ME) frames for DE421
//! and DE440 verified against CSPICE N0067 bit for bit.
//!
//! Reference matrices and state transforms were evaluated by CSPICE N0067
//! (`pxform`, `sxform`, `xf2rav`) built with `-O2 -ffp-contract=off -fno-fast-math`
//! and linked against `libm 0.2.16`, on the full NAIF kernels
//! `moon_pa_de421_1900-2050.bpc` + `moon_080317.tf` and
//! `moon_pa_de440_200625.bpc` + `moon_de440_250416.tf`.
//! Regenerate with `fixtures-generators/generate_body_frames_moon.py`.

use sha2::{Digest, Sha256};
use sidereon_core::astro::body_frames::{
    moon_me_orientation_from_kernels, moon_me_orientation_from_pck, moon_me_to_pa_matrix,
    moon_me_to_pa_orientation, moon_me_to_pa_position, moon_me_to_pa_state,
    moon_pa_orientation_from_kernels, moon_pa_orientation_from_pck, moon_pa_to_me_matrix,
    moon_pa_to_me_orientation, moon_pa_to_me_position, moon_pa_to_me_state, BinaryPck,
    BinaryPckKernels, BodyFixedPositionKm, BodyFixedStateKm, BodyFrameError, BodyOrientation,
    IauBody, MoonFrameSeries,
};

const ORACLE_JSON: &str = include_str!("fixtures/body_frames/moon_pa_me_cspice.json");
const DE421_BPC: &[u8] = include_bytes!("fixtures/body_frames/moon_pa_de421_excerpt.bpc");
const DE440_BPC: &[u8] = include_bytes!("fixtures/body_frames/moon_pa_de440_excerpt.bpc");

fn bits(value: &serde_json::Value) -> u64 {
    let text = value.as_str().expect("hex bit string");
    u64::from_str_radix(text.trim_start_matches("0x"), 16).expect("valid hex u64")
}

fn assert_mat3_bits(label: &str, actual: [[f64; 3]; 3], expected: &serde_json::Value) {
    let rows = expected.as_array().expect("matrix rows");
    for i in 0..3 {
        let cols = rows[i].as_array().expect("matrix cols");
        for j in 0..3 {
            let exp = bits(&cols[j]);
            let act = actual[i][j].to_bits();
            assert_eq!(act, exp, "{label}[{i}][{j}]: {act:#018x} != {exp:#018x}");
        }
    }
}

fn assert_orient_case(label: &str, orient: &BodyOrientation, case: &serde_json::Value) {
    assert_mat3_bits(
        &format!("{label}.R"),
        orient.rotation_icrf_to_fixed,
        &case["rot_bits"],
    );
    assert_mat3_bits(
        &format!("{label}.dR/dt"),
        orient.rotation_rate_icrf_to_fixed,
        &case["drdt_bits"],
    );
    let av = orient.angular_velocity_icrf_rad_s();
    let av_exp = case["av_bits"].as_array().expect("av_bits");
    for i in 0..3 {
        assert_eq!(
            av[i].to_bits(),
            bits(&av_exp[i]),
            "{label}.av[{i}] bit mismatch"
        );
    }
}

#[test]
fn moon_pa_me_constant_matrices_match_cspice_bit_for_bit() {
    let oracle: serde_json::Value = serde_json::from_str(ORACLE_JSON).expect("oracle JSON");

    assert_mat3_bits(
        "DE421 PA->ME",
        moon_pa_to_me_matrix(MoonFrameSeries::De421),
        &oracle["de421"]["pa_to_me_bits"],
    );
    assert_mat3_bits(
        "DE421 ME->PA",
        moon_me_to_pa_matrix(MoonFrameSeries::De421),
        &oracle["de421"]["me_to_pa_bits"],
    );
    assert_mat3_bits(
        "DE440 PA->ME",
        moon_pa_to_me_matrix(MoonFrameSeries::De440),
        &oracle["de440"]["pa_to_me_bits"],
    );
    assert_mat3_bits(
        "DE440 ME->PA",
        moon_me_to_pa_matrix(MoonFrameSeries::De440),
        &oracle["de440"]["me_to_pa_bits"],
    );
}

#[test]
fn moon_pa_and_me_orientations_match_cspice_for_de421_and_de440_bit_for_bit() {
    let oracle: serde_json::Value = serde_json::from_str(ORACLE_JSON).expect("oracle JSON");
    let pck_421 = BinaryPck::from_bytes(DE421_BPC).expect("parse DE421 excerpt");
    let pck_440 = BinaryPck::from_bytes(DE440_BPC).expect("parse DE440 excerpt");

    let mut pool = BinaryPckKernels::new();
    pool.push(pck_421.clone());
    pool.push(pck_440.clone());

    for (series, pck, section) in [
        (MoonFrameSeries::De421, &pck_421, &oracle["de421"]),
        (MoonFrameSeries::De440, &pck_440, &oracle["de440"]),
    ] {
        for case in section["pa_cases"].as_array().expect("pa_cases") {
            let et = f64::from_bits(bits(&case["et_bits"]));
            let pa = moon_pa_orientation_from_pck(pck, series, et).expect("PA from pck");
            assert_eq!(pa.frame, series.pa_frame());
            assert_orient_case(&format!("{series:?}_PA"), &pa, case);
            assert_eq!(
                pa,
                moon_pa_orientation_from_kernels(&pool, series, et).unwrap()
            );
        }

        for case in section["me_cases"].as_array().expect("me_cases") {
            let et = f64::from_bits(bits(&case["et_bits"]));
            let me = moon_me_orientation_from_pck(pck, series, et).expect("ME from pck");
            assert_eq!(me.frame, series.me_frame());
            assert_orient_case(&format!("{series:?}_ME"), &me, case);
            assert_eq!(
                me,
                moon_me_orientation_from_kernels(&pool, series, et).unwrap()
            );

            // Round-trip orientation composition PA -> ME -> PA.
            let pa = moon_pa_orientation_from_pck(pck, series, et).unwrap();
            let me_from_pa = moon_pa_to_me_orientation(&pa).unwrap();
            assert_eq!(me_from_pa, me);
            let pa_back = moon_me_to_pa_orientation(&me_from_pa).unwrap();
            for i in 0..3 {
                for j in 0..3 {
                    assert!(
                        (pa_back.rotation_icrf_to_fixed[i][j] - pa.rotation_icrf_to_fixed[i][j])
                            .abs()
                            < 1.0e-15
                    );
                }
            }
        }
    }
}

#[test]
fn moon_pa_me_frame_safety_and_de440_example_check() {
    // Check published example in moon_de440_250416.tf (Earth wrt Moon at ET 717768000):
    // In MOON_ME: [374008.654, -23435.970, 10141.334] km, [-0.02638134, 0.04532757, 0.11894164] km/s
    // In MOON_PA: [373997.028, -23558.987, 10284.057] km, [-0.02641181, 0.04533642, 0.11893151] km/s
    let me_state = BodyFixedStateKm::new(
        MoonFrameSeries::De440.me_frame(),
        [374_008.654, -23_435.970, 10_141.334],
        [-0.026_381_34, 0.045_327_57, 0.118_941_64],
    )
    .unwrap();
    let pa_state = moon_me_to_pa_state(me_state).unwrap();
    assert!((pa_state.position_km[0] - 373_997.028).abs() < 0.002);
    assert!((pa_state.position_km[1] - (-23_558.987)).abs() < 0.002);
    assert!((pa_state.position_km[2] - 10_284.057).abs() < 0.002);
    assert!((pa_state.velocity_km_s[0] - (-0.026_411_81)).abs() < 1.0e-7);
    assert!((pa_state.velocity_km_s[1] - 0.045_336_42).abs() < 1.0e-7);
    assert!((pa_state.velocity_km_s[2] - 0.118_931_51).abs() < 1.0e-7);

    let me_back = moon_pa_to_me_state(pa_state).unwrap();
    for i in 0..3 {
        assert!((me_back.position_km[i] - me_state.position_km[i]).abs() < 1.0e-9);
        assert!((me_back.velocity_km_s[i] - me_state.velocity_km_s[i]).abs() < 1.0e-14);
    }

    // Wrong frame variants are rejected.
    let mars_pos = BodyFixedPositionKm::new(IauBody::Mars.frame(), [3396.19, 0.0, 0.0]).unwrap();
    assert!(matches!(
        moon_pa_to_me_position(mars_pos),
        Err(BodyFrameError::FrameMismatch { .. })
    ));
    assert!(matches!(
        moon_me_to_pa_position(mars_pos),
        Err(BodyFrameError::FrameMismatch { .. })
    ));
    let pa_pos =
        BodyFixedPositionKm::new(MoonFrameSeries::De440.pa_frame(), [1737.4, 0.0, 0.0]).unwrap();
    assert!(matches!(
        moon_me_to_pa_position(pa_pos),
        Err(BodyFrameError::FrameMismatch { .. })
    ));
    let me_pos = moon_pa_to_me_position(pa_pos).unwrap();
    assert!(matches!(
        moon_pa_to_me_position(me_pos),
        Err(BodyFrameError::FrameMismatch { .. })
    ));
}

#[test]
fn moon_de421_excerpt_matches_recorded_sha256() {
    let oracle: serde_json::Value = serde_json::from_str(ORACLE_JSON).expect("oracle JSON");
    let mut hasher = Sha256::new();
    hasher.update(DE421_BPC);
    let digest = format!("{:x}", hasher.finalize());
    assert_eq!(
        digest,
        oracle["excerpts"]["moon_pa_de421_excerpt.bpc"]
            .as_str()
            .unwrap()
    );
}

#[test]
fn moon_orientation_helpers_reject_non_finite_inputs_and_overflow() {
    let pck_440 = BinaryPck::from_bytes(DE440_BPC).unwrap();
    let valid_pa =
        moon_pa_orientation_from_pck(&pck_440, MoonFrameSeries::De440, 755_000_000.5).unwrap();
    let valid_me = moon_pa_to_me_orientation(&valid_pa).unwrap();

    // Non-finite et_tdb_s
    let mut bad_et = valid_pa;
    bad_et.et_tdb_s = f64::NAN;
    assert!(matches!(
        moon_pa_to_me_orientation(&bad_et),
        Err(BodyFrameError::InvalidInput {
            field: "et_tdb_s",
            ..
        })
    ));

    let mut bad_me_et = valid_me;
    bad_me_et.et_tdb_s = f64::INFINITY;
    assert!(matches!(
        moon_me_to_pa_orientation(&bad_me_et),
        Err(BodyFrameError::InvalidInput {
            field: "et_tdb_s",
            ..
        })
    ));

    // Non-finite rotation matrix
    let mut bad_rot = valid_pa;
    bad_rot.rotation_icrf_to_fixed[0][0] = f64::NAN;
    assert!(matches!(
        moon_pa_to_me_orientation(&bad_rot),
        Err(BodyFrameError::InvalidInput {
            field: "rotation_icrf_to_fixed",
            ..
        })
    ));

    // Non-finite rotation rate matrix
    let mut bad_rate = valid_me;
    bad_rate.rotation_rate_icrf_to_fixed[2][1] = f64::NEG_INFINITY;
    assert!(matches!(
        moon_me_to_pa_orientation(&bad_rate),
        Err(BodyFrameError::InvalidInput {
            field: "rotation_rate_icrf_to_fixed",
            ..
        })
    ));

    // Finite rate matrix whose composition with PA->ME overflows
    let mut huge_rate = valid_pa;
    huge_rate.rotation_rate_icrf_to_fixed = [[f64::MAX; 3]; 3];
    assert!(matches!(
        moon_pa_to_me_orientation(&huge_rate),
        Err(BodyFrameError::NonFinite)
    ));
    let mut huge_me_rate = valid_me;
    huge_me_rate.rotation_rate_icrf_to_fixed = [[f64::MAX; 3]; 3];
    assert!(matches!(
        moon_me_to_pa_orientation(&huge_me_rate),
        Err(BodyFrameError::NonFinite)
    ));

    // Craft a Type 2 PCK whose PA orientation is finite but PA->ME composition overflows in mxm.
    let c = moon_pa_to_me_matrix(MoonFrameSeries::De440);
    // For phi=delta=w=0, dR/dt = [[0, dw, 0], [-dw, 0, ddelta], [0, -ddelta, 0]],
    // so (C * dR/dt)[0][1] = C[0][0] * dw - C[0][2] * ddelta.
    let dw = 0.99999 * f64::MAX;
    let ddelta = if c[0][2] < 0.0 { dw } else { -dw };
    let mut bytes = vec![0u8; 4 * 1024];
    bytes[0..8].copy_from_slice(b"DAF/PCK ");
    bytes[8..12].copy_from_slice(&2i32.to_le_bytes());
    bytes[12..16].copy_from_slice(&5i32.to_le_bytes());
    bytes[16..76].fill(b' ');
    bytes[76..80].copy_from_slice(&2i32.to_le_bytes());
    bytes[80..84].copy_from_slice(&2i32.to_le_bytes());
    bytes[84..88].copy_from_slice(&397i32.to_le_bytes());
    bytes[88..96].copy_from_slice(b"LTL-IEEE");
    let sum = 1024;
    bytes[sum + 16..sum + 24].copy_from_slice(&1.0f64.to_le_bytes());
    bytes[sum + 24..sum + 32].copy_from_slice(&49.0f64.to_le_bytes());
    bytes[sum + 32..sum + 40].copy_from_slice(&51.0f64.to_le_bytes());
    // frame_id = 31008 (MOON_PA_DE440), base = 1, type = 2, start = 385, end = 396 (8 record + 4 dir)
    for (idx, val) in [31008i32, 1, 2, 385, 396].into_iter().enumerate() {
        bytes[sum + 40 + idx * 4..sum + 44 + idx * 4].copy_from_slice(&val.to_le_bytes());
    }
    // mid=50, radius=1, phi=[0, 0], delta=[0, ddelta], w=[0, dw], init=49, intlen=2, rsize=8, nrec=1
    let words: [f64; 12] = [
        50.0, 1.0, 0.0, 0.0, 0.0, ddelta, 0.0, dw, 49.0, 2.0, 8.0, 1.0,
    ];
    for (idx, word) in words.into_iter().enumerate() {
        let off = (385 - 1 + idx) * 8;
        bytes[off..off + 8].copy_from_slice(&word.to_le_bytes());
    }
    let overflow_pck = BinaryPck::from_bytes(&bytes).unwrap();
    assert!(moon_pa_orientation_from_pck(&overflow_pck, MoonFrameSeries::De440, 50.0).is_ok());
    assert!(matches!(
        moon_me_orientation_from_pck(&overflow_pck, MoonFrameSeries::De440, 50.0),
        Err(sidereon_core::astro::body_frames::PckError::NonFinite)
    ));
    let mut pool = BinaryPckKernels::new();
    pool.push(overflow_pck);
    assert!(matches!(
        moon_me_orientation_from_kernels(&pool, MoonFrameSeries::De440, 50.0),
        Err(sidereon_core::astro::body_frames::PckError::NonFinite)
    ));
}
