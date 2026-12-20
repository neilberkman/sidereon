#![cfg(sidereon_repo_tests)]
//! Binary PCK (Types 2, 3, and 20) verified against CSPICE N0067 bit for bit.
//!
//! Reference matrices and angular velocities were evaluated by CSPICE N0067
//! (`sxform`, `xf2rav`) built with `-O2 -ffp-contract=off -fno-fast-math` and
//! linked against `libm 0.2.16`, on the full NAIF kernels
//! `moon_pa_de440_200625.bpc` and `earth_latest_high_prec.bpc` plus CSPICE-
//! written Type 3 and Type 20 test kernels.
//! Regenerate with `fixtures-generators/generate_body_frames_pck.py`.

use sha2::{Digest, Sha256};
use sidereon_core::astro::body_frames::pck::{BinaryPck, BinaryPckKernels, PckError, PckTransform};
use sidereon_core::astro::body_frames::BodyOrientation;
use sidereon_core::astro::spk::DafByteOrder;

const ORACLE_JSON: &str = include_str!("fixtures/body_frames/pck_binary_cspice.json");
const MOON_PA_BPC: &[u8] = include_bytes!("fixtures/body_frames/moon_pa_de440_excerpt.bpc");
const EARTH_ITRF93_BPC: &[u8] = include_bytes!("fixtures/body_frames/earth_itrf93_excerpt.bpc");
const SYNTH_T3_BPC: &[u8] = include_bytes!("fixtures/body_frames/synthetic_type3.bpc");
const SYNTH_T20_BPC: &[u8] = include_bytes!("fixtures/body_frames/synthetic_type20.bpc");

fn bits(value: &serde_json::Value) -> u64 {
    let text = value.as_str().expect("hex bit string");
    u64::from_str_radix(text.trim_start_matches("0x"), 16).expect("valid hex u64")
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

fn assert_orientation_matches_case(
    label: &str,
    orient: &BodyOrientation,
    case: &serde_json::Value,
) {
    let et = f64::from_bits(bits(&case["et_bits"]));
    let rot_expected = case["rot_bits"].as_array().expect("rot_bits");
    for i in 0..3 {
        let row = rot_expected[i].as_array().expect("rot row");
        for j in 0..3 {
            let expected = bits(&row[j]);
            let actual = orient.rotation_icrf_to_fixed[i][j].to_bits();
            assert_eq!(
                actual, expected,
                "{label} at ET {et}: R[{i}][{j}] {actual:#018x} != {expected:#018x}"
            );
        }
    }

    let drdt_expected = case["drdt_bits"].as_array().expect("drdt_bits");
    for i in 0..3 {
        let row = drdt_expected[i].as_array().expect("drdt row");
        for j in 0..3 {
            let expected = bits(&row[j]);
            let actual = orient.rotation_rate_icrf_to_fixed[i][j].to_bits();
            assert_eq!(
                actual, expected,
                "{label} at ET {et}: dR/dt[{i}][{j}] {actual:#018x} != {expected:#018x}"
            );
        }
    }

    let av = orient.angular_velocity_icrf_rad_s();
    let av_expected = case["av_bits"].as_array().expect("av_bits");
    for i in 0..3 {
        let expected = bits(&av_expected[i]);
        let actual = av[i].to_bits();
        assert_eq!(
            actual, expected,
            "{label} at ET {et}: av[{i}] {actual:#018x} != {expected:#018x}"
        );
    }
}

fn assert_transform_matches_case(label: &str, tf: &PckTransform, case: &serde_json::Value) {
    let et = f64::from_bits(bits(&case["et_bits"]));
    let rot_expected = case["rot_bits"].as_array().expect("rot_bits");
    for i in 0..3 {
        let row = rot_expected[i].as_array().expect("rot row");
        for j in 0..3 {
            let expected = bits(&row[j]);
            let actual = tf.rotation[i][j].to_bits();
            assert_eq!(
                actual, expected,
                "{label} at ET {et}: R[{i}][{j}] {actual:#018x} != {expected:#018x}"
            );
        }
    }

    let drdt_expected = case["drdt_bits"].as_array().expect("drdt_bits");
    for i in 0..3 {
        let row = drdt_expected[i].as_array().expect("drdt row");
        for j in 0..3 {
            let expected = bits(&row[j]);
            let actual = tf.rotation_rate[i][j].to_bits();
            assert_eq!(
                actual, expected,
                "{label} at ET {et}: dR/dt[{i}][{j}] {actual:#018x} != {expected:#018x}"
            );
        }
    }

    let av = tf.angular_velocity_base_rad_s();
    let av_expected = case["av_bits"].as_array().expect("av_bits");
    for i in 0..3 {
        let expected = bits(&av_expected[i]);
        let actual = av[i].to_bits();
        assert_eq!(
            actual, expected,
            "{label} at ET {et}: av[{i}] {actual:#018x} != {expected:#018x}"
        );
    }
}

#[test]
fn moon_pa_de440_type2_matches_cspice_bit_for_bit() {
    let oracle: serde_json::Value = serde_json::from_str(ORACLE_JSON).expect("oracle JSON");
    let pck = BinaryPck::from_bytes(MOON_PA_BPC).expect("parse moon_pa_de440_excerpt.bpc");
    assert_eq!(pck.file_record().id_word, "DAF/PCK");
    assert_eq!(pck.file_record().byte_order, DafByteOrder::LittleEndian);
    assert_eq!(pck.segments().len(), 4);

    let cases = oracle["moon_pa_de440_cases"]
        .as_array()
        .expect("moon_pa_de440_cases");
    assert_eq!(cases.len(), 8);
    for case in cases {
        let et = f64::from_bits(bits(&case["et_bits"]));
        let orient = pck.orientation(31008, 301, et).expect("MOON_PA_DE440 eval");
        assert_orientation_matches_case("MOON_PA_DE440", &orient, case);
    }
}

#[test]
fn earth_itrf93_type2_non_j2000_base_matches_cspice_bit_for_bit() {
    let oracle: serde_json::Value = serde_json::from_str(ORACLE_JSON).expect("oracle JSON");
    let pck = BinaryPck::from_bytes(EARTH_ITRF93_BPC).expect("parse earth_itrf93_excerpt.bpc");
    assert_eq!(pck.segments()[0].base_frame_id, 17); // ECLIPJ2000

    let cases = oracle["earth_itrf93_cases"]
        .as_array()
        .expect("earth_itrf93_cases");
    assert_eq!(cases.len(), 2);
    for case in cases {
        let et = f64::from_bits(bits(&case["et_bits"]));
        let orient = pck.orientation(3000, 399, et).expect("ITRF93 J2000 eval");
        assert_orientation_matches_case("ITRF93_J2000", &orient, case);
    }

    // Native ECLIPJ2000 transform matches CSPICE `pckmat_` bit for bit without
    // CSPICE `sxform`'s extra round-trip through J2000.
    let pckmat_cases = oracle["earth_itrf93_pckmat_cases"]
        .as_array()
        .expect("earth_itrf93_pckmat_cases");
    assert_eq!(pckmat_cases.len(), 2);
    for case in pckmat_cases {
        let et = f64::from_bits(bits(&case["et_bits"]));
        let base_frame_id = case["base_frame_id"].as_i64().unwrap() as i32;
        assert_eq!(base_frame_id, 17);
        let raw = pck.raw_transform(3000, et).expect("ITRF93 raw_transform");
        assert_eq!(raw.base_frame_id, 17);
        let tf = pck
            .transform_from_inertial_frame(3000, base_frame_id, et)
            .expect("ITRF93 ECLIPJ2000 eval");
        assert_eq!(tf.base_frame_id, 17);
        assert_eq!(raw, tf);
        assert_transform_matches_case("ITRF93_PCKMAT", &tf, case);

        // Requesting J2000 (1) via transform_from_inertial_frame matches orientation().
        let tf_j2000 = pck
            .transform_from_inertial_frame(3000, 1, et)
            .expect("ITRF93 J2000 transform");
        let orient = pck.orientation(3000, 399, et).expect("ITRF93 J2000 orient");
        assert_eq!(tf_j2000.base_frame_id, 1);
        assert_eq!(tf_j2000.rotation, orient.rotation_icrf_to_fixed);
        assert_eq!(tf_j2000.rotation_rate, orient.rotation_rate_icrf_to_fixed);
    }
}

#[test]
fn synthetic_type3_and_type20_match_cspice_bit_for_bit() {
    let oracle: serde_json::Value = serde_json::from_str(ORACLE_JSON).expect("oracle JSON");

    let pck3 = BinaryPck::from_bytes(SYNTH_T3_BPC).expect("parse synthetic_type3.bpc");
    assert_eq!(pck3.segments()[0].data_type, 3);
    for case in oracle["type3_cases"].as_array().expect("type3_cases") {
        let et = f64::from_bits(bits(&case["et_bits"]));
        let orient = pck3.orientation(31099, 301, et).expect("type3 eval");
        assert_orientation_matches_case("TYPE3", &orient, case);
    }

    let pck20 = BinaryPck::from_bytes(SYNTH_T20_BPC).expect("parse synthetic_type20.bpc");
    assert_eq!(pck20.segments()[0].data_type, 20);
    for case in oracle["type20_cases"].as_array().expect("type20_cases") {
        let et = f64::from_bits(bits(&case["et_bits"]));
        let orient = pck20.orientation(31098, 301, et).expect("type20 eval");
        assert_orientation_matches_case("TYPE20", &orient, case);
    }
}

#[test]
fn multi_kernel_priority_and_big_endian_decoding() {
    let moon = BinaryPck::from_bytes(MOON_PA_BPC).unwrap();
    let earth = BinaryPck::from_bytes(EARTH_ITRF93_BPC).unwrap();
    let mut pool = BinaryPckKernels::new();
    pool.push(moon.clone());
    pool.push(earth.clone());
    assert_eq!(pool.len(), 2);

    // Pool serves both frames cleanly.
    let m1 = pool.orientation(31008, 301, 755_000_000.5).unwrap();
    let m0 = moon.orientation(31008, 301, 755_000_000.5).unwrap();
    assert_eq!(m1, m0);

    let e1 = pool.orientation(3000, 399, 755_000_000.5).unwrap();
    let e0 = earth.orientation(3000, 399, 755_000_000.5).unwrap();
    assert_eq!(e1, e0);

    // Build a BIG-IEEE copy of a minimal Type 2 kernel and confirm bit-identical output.
    let mut big = vec![0u8; 4 * 1024];
    big[0..8].copy_from_slice(b"DAF/PCK ");
    big[8..12].copy_from_slice(&2i32.to_be_bytes());
    big[12..16].copy_from_slice(&5i32.to_be_bytes());
    big[16..76].fill(b' ');
    big[76..80].copy_from_slice(&2i32.to_be_bytes());
    big[80..84].copy_from_slice(&2i32.to_be_bytes());
    big[84..88].copy_from_slice(&394i32.to_be_bytes());
    big[88..96].copy_from_slice(b"BIG-IEEE");

    let sum = 1024;
    big[sum + 16..sum + 24].copy_from_slice(&1.0f64.to_be_bytes());
    big[sum + 24..sum + 32].copy_from_slice(&0.0f64.to_be_bytes());
    big[sum + 32..sum + 40].copy_from_slice(&100.0f64.to_be_bytes());
    for (idx, val) in [31008i32, 1, 2, 385, 393].into_iter().enumerate() {
        big[sum + 40 + idx * 4..sum + 44 + idx * 4].copy_from_slice(&val.to_be_bytes());
    }
    let words: [f64; 9] = [50.0, 50.0, 0.25, 0.5, 1.0, 0.0, 100.0, 5.0, 1.0];
    for (idx, word) in words.into_iter().enumerate() {
        let off = (385 - 1 + idx) * 8;
        big[off..off + 8].copy_from_slice(&word.to_be_bytes());
    }
    let big_pck = BinaryPck::from_bytes(&big).expect("BIG-IEEE parses");
    assert_eq!(big_pck.file_record().byte_order, DafByteOrder::BigEndian);
    let big_orient = big_pck.orientation(31008, 301, 50.0).unwrap();

    // Later-pushed kernel overrides earlier kernel for overlapping coverage.
    let mut override_pool = BinaryPckKernels::new();
    override_pool.push(moon);
    override_pool.push(big_pck);
    let selected = override_pool.orientation(31008, 301, 50.0).unwrap();
    assert_eq!(selected, big_orient);
}

#[test]
fn binary_pck_errors_on_malformed_and_uncovered_queries() {
    assert!(matches!(
        BinaryPck::from_bytes(b"too short"),
        Err(PckError::Truncated { .. })
    ));

    // SPK kernel rejected with UnsupportedDafId.
    let spk_bytes = include_bytes!("fixtures/bodies/observe_de.bsp");
    assert!(matches!(
        BinaryPck::from_bytes(spk_bytes),
        Err(PckError::UnsupportedDafId { .. })
    ));

    let pck = BinaryPck::from_bytes(MOON_PA_BPC).unwrap();
    assert!(matches!(
        pck.orientation(99999, 301, 755_000_000.5),
        Err(PckError::UnknownFrame { frame_id: 99999 })
    ));
    assert!(matches!(
        pck.orientation(31008, 301, 0.0),
        Err(PckError::CoverageGap {
            frame_id: 31008,
            ..
        })
    ));
    assert!(matches!(
        pck.orientation(31008, 301, f64::NAN),
        Err(PckError::InvalidDoubleField {
            field: "et_tdb_s",
            ..
        })
    ));
}

#[test]
fn binary_pck_excerpts_match_recorded_sha256() {
    let oracle: serde_json::Value = serde_json::from_str(ORACLE_JSON).expect("oracle JSON");
    let excerpts = oracle["excerpts"].as_object().expect("excerpts");
    assert_eq!(
        sha256_hex(MOON_PA_BPC),
        excerpts["moon_pa_de440_excerpt.bpc"].as_str().unwrap()
    );
    assert_eq!(
        sha256_hex(EARTH_ITRF93_BPC),
        excerpts["earth_itrf93_excerpt.bpc"].as_str().unwrap()
    );
    assert_eq!(
        sha256_hex(SYNTH_T3_BPC),
        excerpts["synthetic_type3.bpc"].as_str().unwrap()
    );
    assert_eq!(
        sha256_hex(SYNTH_T20_BPC),
        excerpts["synthetic_type20.bpc"].as_str().unwrap()
    );
}

#[test]
fn malformed_type3_metadata_returns_error_without_oom_or_overflow() {
    let base = BinaryPck::from_bytes(SYNTH_T3_BPC).unwrap();
    let seg = &base.segments()[0];
    let end = seg.end_address as usize;
    let metasz_off = (end - 1) * 8;
    let metasz = f64::from_le_bytes(SYNTH_T3_BPC[metasz_off..metasz_off + 8].try_into().unwrap())
        .round() as usize;
    let begmta = end - metasz + 1;

    let patch_meta = |edits: &[(usize, f64)]| -> Vec<u8> {
        let mut bytes = SYNTH_T3_BPC.to_vec();
        for &(idx, val) in edits {
            let off = (begmta + idx - 1) * 8;
            bytes[off..off + 8].copy_from_slice(&val.to_le_bytes());
        }
        bytes
    };

    // 1. Huge nref in reference table must fail before allocation.
    let huge_nref = patch_meta(&[(6, 1.0e15)]);
    let pck = BinaryPck::from_bytes(&huge_nref).unwrap();
    assert!(matches!(
        pck.orientation(31099, 301, 500.0),
        Err(PckError::InvalidSegmentLayout { .. } | PckError::Truncated { .. })
    ));

    // 2. Huge pktsz in fixed-size packet fetch must fail before allocation.
    let huge_pktsz = patch_meta(&[(14, 1.0e15)]);
    let pck = BinaryPck::from_bytes(&huge_pktsz).unwrap();
    assert!(matches!(
        pck.orientation(31099, 301, 500.0),
        Err(PckError::InvalidSegmentLayout { .. } | PckError::Truncated { .. })
    ));

    // 3. Overflowing pktsz + pktoff must fail cleanly without integer overflow panic.
    let overflow_stride = patch_meta(&[(14, 1.0e19), (15, 1.0e19)]);
    let pck = BinaryPck::from_bytes(&overflow_stride).unwrap();
    assert!(matches!(
        pck.orientation(31099, 301, 1500.0),
        Err(PckError::InvalidSegmentLayout { .. } | PckError::InvalidDoubleField { .. })
    ));

    // 4. Huge conbas outside segment bounds must fail cleanly.
    let huge_conbas = patch_meta(&[(0, 1.8e19)]);
    let pck = BinaryPck::from_bytes(&huge_conbas).unwrap();
    assert!(matches!(
        pck.orientation(31099, 301, 500.0),
        Err(PckError::InvalidSegmentLayout { .. } | PckError::Truncated { .. })
    ));
}

#[test]
fn non_inertial_base_frame_rejected_even_when_matching_query_frame() {
    let mut bytes = vec![0u8; 4 * 1024];
    bytes[0..8].copy_from_slice(b"DAF/PCK ");
    bytes[8..12].copy_from_slice(&2i32.to_le_bytes());
    bytes[12..16].copy_from_slice(&5i32.to_le_bytes());
    bytes[16..76].fill(b' ');
    bytes[76..80].copy_from_slice(&2i32.to_le_bytes());
    bytes[80..84].copy_from_slice(&2i32.to_le_bytes());
    bytes[84..88].copy_from_slice(&394i32.to_le_bytes());
    bytes[88..96].copy_from_slice(b"LTL-IEEE");

    let sum = 1024;
    bytes[sum + 16..sum + 24].copy_from_slice(&1.0f64.to_le_bytes());
    bytes[sum + 24..sum + 32].copy_from_slice(&0.0f64.to_le_bytes());
    bytes[sum + 32..sum + 40].copy_from_slice(&100.0f64.to_le_bytes());
    // base_frame_id = 999 (not a NAIF built-in inertial frame 1..=21)
    for (idx, val) in [31008i32, 999, 2, 385, 393].into_iter().enumerate() {
        bytes[sum + 40 + idx * 4..sum + 44 + idx * 4].copy_from_slice(&val.to_le_bytes());
    }
    let words: [f64; 9] = [50.0, 50.0, 0.0, 0.0, 0.0, 0.0, 100.0, 5.0, 1.0];
    for (idx, word) in words.into_iter().enumerate() {
        let off = (385 - 1 + idx) * 8;
        bytes[off..off + 8].copy_from_slice(&word.to_le_bytes());
    }
    let pck = BinaryPck::from_bytes(&bytes).unwrap();
    assert!(matches!(
        pck.transform_from_inertial_frame(31008, 999, 50.0),
        Err(PckError::NonInertialFrameRotation { from: 999, to: 999 })
    ));
    assert!(matches!(
        pck.orientation(31008, 301, 50.0),
        Err(PckError::NonInertialFrameRotation { from: 1, to: 999 })
    ));
    let mut pool = BinaryPckKernels::new();
    pool.push(pck);
    assert!(matches!(
        pool.transform_from_inertial_frame(31008, 999, 50.0),
        Err(PckError::NonInertialFrameRotation { from: 999, to: 999 })
    ));
}
