#![cfg(sidereon_repo_tests)]
//! IAU WGCCRE 2015 orientation models verified against CSPICE N0067 on
//! `pck00011.tpc`, bit for bit.
//!
//! The reference JSON was evaluated by CSPICE N0067 (`tisbod`, `xf2rav`,
//! `bodeul`) compiled with `-O2 -ffp-contract=off -fno-fast-math` and linked
//! against the portable `libm 0.2.16` shim, over all 61 bodies in
//! `pck00011.tpc` with NAIF IDs `< 1000` at four TDB epochs (`0.0`,
//! `-123456789.25`, `755000000.5`, and `3155760000.0` s past J2000).
//! Regenerate with `fixtures-generators/generate_body_frames_iau.py`.

use sha2::{Digest, Sha256};
use sidereon_core::astro::body_frames::{
    iau_orientation, iau_orientation_angles, iau_orientation_by_naif_id, BodyFixedPositionKm,
    BodyFixedStateKm, BodyFrameError, BodyInertialPositionKm, BodyInertialStateKm, IauBody,
};

const ORACLE_JSON: &str = include_str!("fixtures/body_frames/iau_pck00011_cspice.json");
const EXCERPT_TPC: &[u8] = include_bytes!("fixtures/body_frames/pck00011_excerpt.tpc");
const EXPECTED_EXCERPT_SHA256: &str =
    "5dd28a0bae96b9894acf13b46bbcdbc47f7435a4a096de8b8333d8365b4f53f3";

fn bits(value: &serde_json::Value) -> u64 {
    let text = value.as_str().expect("hex bit string");
    u64::from_str_radix(text.trim_start_matches("0x"), 16).expect("valid hex u64")
}

#[test]
fn iau_orientation_matches_cspice_tisbod_and_xf2rav_bit_for_bit() {
    let oracle: serde_json::Value = serde_json::from_str(ORACLE_JSON).expect("valid oracle JSON");
    let cases = oracle["cases"].as_array().expect("cases array");
    assert_eq!(cases.len(), IauBody::ALL.len() * 4);

    let mut mismatches = Vec::new();
    for case in cases {
        let naif_id = case["naif_id"].as_i64().expect("naif_id") as i32;
        let name = case["name"].as_str().expect("name");
        let et = f64::from_bits(bits(&case["et_bits"]));
        let body = IauBody::from_naif_id(naif_id).expect("known IauBody");
        assert_eq!(body.naif_id(), naif_id);

        let orient = iau_orientation(body, et).expect("orientation succeeds");
        let by_id = iau_orientation_by_naif_id(naif_id, et).expect("by-id succeeds");
        assert_eq!(orient, by_id);

        let rot_expected = case["rot_bits"].as_array().expect("rot_bits");
        for i in 0..3 {
            let row = rot_expected[i].as_array().expect("rot row");
            for j in 0..3 {
                let expected = bits(&row[j]);
                let actual = orient.rotation_icrf_to_fixed[i][j].to_bits();
                if actual != expected {
                    mismatches.push(format!(
                        "{name} ({naif_id}) at {et} R[{i}][{j}]: {actual:#018x} vs {expected:#018x}"
                    ));
                }
            }
        }

        let drdt_expected = case["drdt_bits"].as_array().expect("drdt_bits");
        for i in 0..3 {
            let row = drdt_expected[i].as_array().expect("drdt row");
            for j in 0..3 {
                let expected = bits(&row[j]);
                let actual = orient.rotation_rate_icrf_to_fixed[i][j].to_bits();
                if actual != expected {
                    mismatches.push(format!(
                        "{name} ({naif_id}) at {et} dR/dt[{i}][{j}]: {actual:#018x} vs {expected:#018x}"
                    ));
                }
            }
        }

        let av = orient.angular_velocity_icrf_rad_s();
        let av_expected = case["av_bits"].as_array().expect("av_bits");
        for i in 0..3 {
            let expected = bits(&av_expected[i]);
            let actual = av[i].to_bits();
            if actual != expected {
                mismatches.push(format!(
                    "{name} ({naif_id}) at {et} av[{i}]: {actual:#018x} vs {expected:#018x}"
                ));
            }
        }

        // Compare angles against CSPICE `bodeul`. `bodeul` evaluates
        // `t = (et / 86400) / 36525` whereas `tisbod` evaluates
        // `tc = et / (86400 * 36525)` and wraps `ra`/`dec` through `halfpi`,
        // so `bodeul` can differ from `tisbod` by a few ULPs on large angles.
        let angles = iau_orientation_angles(body, et).expect("angles succeed");
        let bodeul_expected = case["bodeul_bits"].as_array().expect("bodeul_bits");
        let ra_ref = f64::from_bits(bits(&bodeul_expected[0]));
        let dec_ref = f64::from_bits(bits(&bodeul_expected[1]));
        let w_ref = f64::from_bits(bits(&bodeul_expected[2]));
        let ra_diff = (angles.pole_ra_0_2pi_rad() - ra_ref).abs();
        let dec_diff = (angles.pole_dec_rad - dec_ref).abs();
        let w_diff = (angles.prime_meridian_0_2pi_rad() - w_ref).abs();
        let w_wrap_diff = w_diff.min((std::f64::consts::TAU - w_diff).abs());
        assert!(
            ra_diff < 1.0e-12 && dec_diff < 1.0e-12 && w_wrap_diff < 1.0e-11,
            "{name} ({naif_id}) at {et} angles vs bodeul: dra={ra_diff:e} ddec={dec_diff:e} dw={w_wrap_diff:e}"
        );
    }

    assert!(
        mismatches.is_empty(),
        "{} bit mismatches vs CSPICE tisbod/xf2rav:\n{}",
        mismatches.len(),
        mismatches
            .iter()
            .take(20)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
fn iau_rotation_is_orthogonal_and_rate_matches_finite_difference() {
    let dt = 1.0; // seconds
    for &body in &[
        IauBody::Sun,
        IauBody::Mercury,
        IauBody::Venus,
        IauBody::Moon,
        IauBody::Mars,
        IauBody::Phobos,
        IauBody::Jupiter,
        IauBody::Io,
        IauBody::Saturn,
        IauBody::Titan,
        IauBody::Uranus,
        IauBody::Neptune,
        IauBody::Triton,
        IauBody::Pluto,
    ] {
        let et = 755_000_000.5;
        let o0 = iau_orientation(body, et).unwrap();
        let om = iau_orientation(body, et - dt).unwrap();
        let op = iau_orientation(body, et + dt).unwrap();

        // Check R^T * R = I and det(R) = +1.
        let r = o0.rotation_icrf_to_fixed;
        for i in 0..3 {
            for j in 0..3 {
                let dot = r[0][i] * r[0][j] + r[1][i] * r[1][j] + r[2][i] * r[2][j];
                let target = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (dot - target).abs() < 1.0e-15,
                    "{:?} orthogonality ({i},{j}): {dot}",
                    body
                );
            }
        }
        let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
            - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
            + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
        assert!((det - 1.0).abs() < 1.0e-15, "{:?} det={det}", body);

        // Centered finite difference on R matches dR/dt.
        for i in 0..3 {
            for j in 0..3 {
                let fd = (op.rotation_icrf_to_fixed[i][j] - om.rotation_icrf_to_fixed[i][j])
                    / (2.0 * dt);
                let analytic = o0.rotation_rate_icrf_to_fixed[i][j];
                assert!(
                    (fd - analytic).abs() < 1.0e-9,
                    "{:?} dR/dt[{i}][{j}]: analytic={analytic:e} fd={fd:e}",
                    body
                );
            }
        }
    }
}

#[test]
fn body_fixed_state_round_trips_and_enforces_frame_safety() {
    let mars = iau_orientation(IauBody::Mars, 755_000_000.5).unwrap();
    let st_in = BodyInertialStateKm::new(
        IauBody::Mars.naif_id(),
        [3400.0, -1200.0, 800.0],
        [0.5, 2.1, -0.3],
    )
    .unwrap();
    let st_fixed = mars.icrf_to_body_fixed_state(st_in).unwrap();
    let st_back = mars.body_fixed_to_icrf_state(st_fixed).unwrap();
    for i in 0..3 {
        assert!((st_back.position_km[i] - st_in.position_km[i]).abs() < 1.0e-11);
        assert!((st_back.velocity_km_s[i] - st_in.velocity_km_s[i]).abs() < 1.0e-14);
    }

    // Wrong frame and wrong center are rejected with typed errors.
    let moon_pos = BodyFixedPositionKm::new(IauBody::Moon.frame(), [1737.4, 0.0, 0.0]).unwrap();
    assert!(matches!(
        mars.body_fixed_to_icrf_position(moon_pos),
        Err(BodyFrameError::FrameMismatch { .. })
    ));
    let moon_state =
        BodyFixedStateKm::new(IauBody::Moon.frame(), [1737.4, 0.0, 0.0], [0.0; 3]).unwrap();
    assert!(matches!(
        mars.body_fixed_to_icrf_state(moon_state),
        Err(BodyFrameError::FrameMismatch { .. })
    ));
    let moon_icrf =
        BodyInertialPositionKm::new(IauBody::Moon.naif_id(), [1737.4, 0.0, 0.0]).unwrap();
    assert!(matches!(
        mars.icrf_to_body_fixed_position(moon_icrf),
        Err(BodyFrameError::CenterMismatch {
            expected: 499,
            actual: 301
        })
    ));

    // Unknown body ID and non-finite inputs return typed errors.
    assert!(matches!(
        iau_orientation_by_naif_id(999_999, 0.0),
        Err(BodyFrameError::UnknownBody { naif_id: 999_999 })
    ));
    assert!(matches!(
        iau_orientation(IauBody::Mars, f64::NAN),
        Err(BodyFrameError::InvalidInput {
            field: "et_tdb_s",
            ..
        })
    ));
    assert!(matches!(
        iau_orientation(IauBody::Mars, f64::INFINITY),
        Err(BodyFrameError::InvalidInput {
            field: "et_tdb_s",
            ..
        })
    ));
}

#[test]
fn pck00011_excerpt_matches_recorded_sha256() {
    let mut hasher = Sha256::new();
    hasher.update(EXCERPT_TPC);
    let digest = format!("{:x}", hasher.finalize());
    assert_eq!(digest, EXPECTED_EXCERPT_SHA256);
}

#[test]
fn iau_wrapped_angles_stay_strictly_below_two_pi() {
    let twopi = libm::acos(-1.0) * 2.0;

    // Near J2000, Earth's pole right ascension is slightly negative (~-3.545e-21 rad),
    // so adding 2*pi rounds up to 2*pi unless clamped onto [0, 2*pi).
    let earth = iau_orientation_angles(IauBody::Earth, 1.0e-9).unwrap();
    assert!(earth.pole_ra_rad < 0.0);
    let ra_wrapped = earth.pole_ra_0_2pi_rad();
    assert!(
        (0.0..twopi).contains(&ra_wrapped),
        "pole_ra_0_2pi_rad {ra_wrapped:?} outside [0, 2*pi)"
    );
    assert_eq!(ra_wrapped, 0.0);

    // Same guard for prime_meridian_0_2pi_rad just before a prime-meridian zero crossing.
    let mut near_zero = earth;
    near_zero.prime_meridian_rad = -1.0e-20;
    let w_wrapped = near_zero.prime_meridian_0_2pi_rad();
    assert!(
        (0.0..twopi).contains(&w_wrapped),
        "prime_meridian_0_2pi_rad {w_wrapped:?} outside [0, 2*pi)"
    );
    assert_eq!(w_wrapped, 0.0);
}

#[test]
fn iau_wrapped_angles_stay_in_range_for_large_finite_angles() {
    let twopi = libm::acos(-1.0) * 2.0;

    // At a huge TDB epoch, Earth's unwrapped pole RA exceeds 2^52 * 2*pi in magnitude,
    // where `x - twopi * trunc(x / twopi)` leaves residuals far outside [0, 2*pi).
    let far = iau_orientation_angles(IauBody::Earth, 1.1e30).unwrap();
    assert!(far.pole_ra_rad < -1.0e18);
    let ra_far = far.pole_ra_0_2pi_rad();
    let w_far = far.prime_meridian_0_2pi_rad();
    assert!(
        (0.0..twopi).contains(&ra_far),
        "pole_ra_0_2pi_rad {ra_far:?} outside [0, 2*pi)"
    );
    assert!(
        (0.0..twopi).contains(&w_far),
        "prime_meridian_0_2pi_rad {w_far:?} outside [0, 2*pi)"
    );

    // Check both accessors across large negative and positive finite values up to f64::MAX.
    for &angle in &[-3.9e18_f64, 3.9e18, -1.0e100, 1.0e100, -f64::MAX, f64::MAX] {
        let mut sample = far;
        sample.pole_ra_rad = angle;
        sample.prime_meridian_rad = angle;
        let ra = sample.pole_ra_0_2pi_rad();
        let w = sample.prime_meridian_0_2pi_rad();
        assert!(
            (0.0..twopi).contains(&ra),
            "pole_ra_0_2pi_rad({angle:e}) = {ra:?} outside [0, 2*pi)"
        );
        assert!(
            (0.0..twopi).contains(&w),
            "prime_meridian_0_2pi_rad({angle:e}) = {w:?} outside [0, 2*pi)"
        );
        assert_eq!(ra.to_bits(), w.to_bits());
    }
}
