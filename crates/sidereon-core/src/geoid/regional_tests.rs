//! Tests for regional national-agency geoid readers (`.gtx`, NOAA NGS `.bin`,
//! ISG 2.0 `.isg`), nine-point biquadratic and NOAA `INTG` v3.4 interpolation,
//! cell-centred registration, no-data gap/error policies, datum/frame mismatch
//! refusal, and hostile-input bounds.

use sha2::{Digest, Sha256};

use super::*;
use crate::frame_catalog::TerrestrialFrame;

const GEOID18_PRVI_LE_BIN: &[u8] =
    include_bytes!("../../tests/fixtures/geoid/geoid18_prvi_window_le.bin");
const GEOID18_PRVI_BE_BIN: &[u8] =
    include_bytes!("../../tests/fixtures/geoid/geoid18_prvi_window_be.bin");
const GEOID12B_ALASKA_LE_BIN: &[u8] =
    include_bytes!("../../tests/fixtures/geoid/geoid12b_alaska_antimeridian_le.bin");
const GEOID18_PRVI_GTX: &[u8] =
    include_bytes!("../../tests/fixtures/geoid/geoid18_prvi_window.gtx");
const GEOID12B_ALASKA_GTX: &[u8] =
    include_bytes!("../../tests/fixtures/geoid/geoid12b_alaska_antimeridian.gtx");
const RAF18_GREENWICH_GTX: &[u8] =
    include_bytes!("../../tests/fixtures/geoid/raf18_greenwich_window.gtx");
const NRCAN_HT2_NODATA_GTX: &[u8] =
    include_bytes!("../../tests/fixtures/geoid/nrcan_ht2_nodata_window.gtx");
const COLFFTWG2020_DMS_ISG: &[u8] =
    include_bytes!("../../tests/fixtures/geoid/colfftwg2020_dms_window.isg");
const QGEOIDCOL2023_DEG_ISG: &[u8] =
    include_bytes!("../../tests/fixtures/geoid/qgeoidcol2023_deg_window.isg");
const REGIONAL_ORACLES_JSON: &str =
    include_str!("../../tests/fixtures/geoid/regional_geoid_oracles.json");

fn oracles() -> serde_json::Value {
    serde_json::from_str(REGIONAL_ORACLES_JSON).expect("valid regional geoid oracle JSON")
}

fn hex_u64(v: &serde_json::Value) -> u64 {
    u64::from_str_radix(v.as_str().expect("hex u64 string"), 16).expect("valid hex u64")
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn build_gtx_bytes(
    south: f64,
    west: f64,
    dlat: f64,
    dlon: f64,
    n_lat: i32,
    n_lon: i32,
    samples: &[f32],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(40 + samples.len() * 4);
    for f in [south, west, dlat, dlon] {
        out.extend_from_slice(&f.to_be_bytes());
    }
    out.extend_from_slice(&n_lat.to_be_bytes());
    out.extend_from_slice(&n_lon.to_be_bytes());
    for &s in samples {
        out.extend_from_slice(&s.to_be_bytes());
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn build_ngs_bin_bytes(
    glamn: f64,
    glomn: f64,
    dgla: f64,
    dglo: f64,
    nla: i32,
    nlo: i32,
    ikind: i32,
    little_endian: bool,
    samples: &[f32],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(44 + samples.len() * 4);
    for f in [glamn, glomn, dgla, dglo] {
        if little_endian {
            out.extend_from_slice(&f.to_le_bytes());
        } else {
            out.extend_from_slice(&f.to_be_bytes());
        }
    }
    for i in [nla, nlo, ikind] {
        if little_endian {
            out.extend_from_slice(&i.to_le_bytes());
        } else {
            out.extend_from_slice(&i.to_be_bytes());
        }
    }
    for &s in samples {
        if little_endian {
            out.extend_from_slice(&s.to_le_bytes());
        } else {
            out.extend_from_slice(&s.to_be_bytes());
        }
    }
    out
}

#[test]
fn regional_fixture_digests_match_recorded_provenance() {
    let doc = oracles();
    let provenance = &doc["provenance"];

    // Pinned Linux PROJ 9.3.0 -ffp-contract=off provenance (no contracting fallback note).
    let proj = &provenance["proj"];
    assert_eq!(proj["version"].as_str(), Some("9.3.0"));
    assert_eq!(proj["runtime_version"].as_str(), Some("9.3.0"));
    assert_eq!(
        proj["library_sha256"].as_str(),
        Some("a9d08b8b8fc7f728a55efdab2b605133b55dfa58536e33af440f3a2159651a47")
    );
    assert_eq!(proj["proj_env"].as_str(), Some("PROJ_NETWORK=OFF"));
    assert_eq!(proj["fp_contraction"].as_str(), Some("off"));
    let cflags = proj["compiler_flags"]
        .as_str()
        .expect("proj compiler_flags");
    assert!(cflags.contains("-ffp-contract=off"));
    assert!(cflags.contains("-fno-fast-math"));
    let switches = proj["recorded_switches"]
        .as_array()
        .expect("proj recorded_switches");
    assert!(!switches.is_empty());
    for line in switches {
        let s = line.as_str().expect("switch string");
        assert!(s.contains("-ffp-contract=off"), "missing off flag: {s}");
        assert!(s.contains("-fno-fast-math"), "missing no-fast-math: {s}");
    }
    assert!(
        proj.get("note").is_none(),
        "pinned PROJ 9.3.0 provenance must not carry a mismatch note"
    );

    // Biquadratic provenance records mpmath precision and legacy NOS NGS 84 biquad.f build.
    let bq = &provenance["biquadratic"];
    assert_eq!(bq["mpmath_dps"].as_u64(), Some(50));
    assert!(!bq["mpmath_version"].as_str().unwrap().is_empty());
    assert!(!bq["ngs84_f32_compiler"].as_str().unwrap().is_empty());
    assert!(!bq["bound_derivation"].as_str().unwrap().is_empty());

    // NOAA INTG v3.4 provenance pins archive and all 10 compiled C files + headers by SHA-256.
    let intg = &provenance["intg"];
    assert_eq!(
        intg["archive_sha256"].as_str(),
        Some("7593d2355f3cfff96fcb1f618601fcfcaccfae5290e5f0e388cc703a6ec3e29d")
    );
    let intg_hashes = intg["source_sha256"]
        .as_object()
        .expect("INTG v3.4 source_sha256 map");
    for src in [
        "getheaders.c",
        "interg.c",
        "spline6.c",
        "spline4.c",
        "spline.c",
        "initsp.c",
        "bilin.c",
        "flip_endian_d.c",
        "flip_endian_f.c",
        "flip_endian_l.c",
        "grid_header.h",
        "interg.h",
    ] {
        let digest = intg_hashes
            .get(src)
            .and_then(|v| v.as_str())
            .expect("recorded INTG v3.4 digest");
        assert_eq!(digest.len(), 64, "{src} digest length");
    }

    let fixtures = doc["fixtures"].as_object().expect("fixtures map");
    let embedded: &[(&str, &[u8])] = &[
        ("geoid18_prvi_window_le.bin", GEOID18_PRVI_LE_BIN),
        ("geoid18_prvi_window_be.bin", GEOID18_PRVI_BE_BIN),
        (
            "geoid12b_alaska_antimeridian_le.bin",
            GEOID12B_ALASKA_LE_BIN,
        ),
        ("geoid18_prvi_window.gtx", GEOID18_PRVI_GTX),
        ("geoid12b_alaska_antimeridian.gtx", GEOID12B_ALASKA_GTX),
        ("raf18_greenwich_window.gtx", RAF18_GREENWICH_GTX),
        ("nrcan_ht2_nodata_window.gtx", NRCAN_HT2_NODATA_GTX),
        ("colfftwg2020_dms_window.isg", COLFFTWG2020_DMS_ISG),
        ("qgeoidcol2023_deg_window.isg", QGEOIDCOL2023_DEG_ISG),
    ];
    for &(name, bytes) in embedded {
        let meta = &fixtures[name];
        assert_eq!(meta["bytes"].as_u64(), Some(bytes.len() as u64), "{name}");
        assert_eq!(
            meta["sha256"].as_str(),
            Some(sha256_hex(bytes).as_str()),
            "{name} sha256"
        );
        assert!(!meta["source_url"].as_str().unwrap().is_empty());
        assert!(!meta["source_date"].as_str().unwrap().is_empty());
        assert!(!meta["license"].as_str().unwrap().is_empty());
    }
}

#[test]
fn proj_gtx_windows_match_proj_vgridshift_by_bits() {
    let doc = oracles();
    let proj_cases = &doc["proj_vgridshift"];

    let grids: &[(&str, &[u8])] = &[
        ("geoid18_prvi_window.gtx", GEOID18_PRVI_GTX),
        ("geoid12b_alaska_antimeridian.gtx", GEOID12B_ALASKA_GTX),
        ("raf18_greenwich_window.gtx", RAF18_GREENWICH_GTX),
    ];

    for &(name, bytes) in grids {
        let grid = GeoidGrid::from_proj_gtx(bytes).expect(name);
        assert_eq!(
            grid.reference().prescribed_interpolation,
            Some(GeoidInterpolation::Bilinear)
        );
        assert!(!grid.has_nodata(), "{name}");
        for case in proj_cases[name].as_array().expect(name) {
            let lat_deg = f64::from_bits(hex_u64(&case["lat_bits"]));
            let lon_deg = f64::from_bits(hex_u64(&case["lon_bits"]));
            let expected_bits = hex_u64(&case["undulation_bits"]);
            assert_eq!(case["proj_errno"].as_i64(), Some(0));

            let lat_rad = lat_deg * PROJ_DEG_TO_RAD;
            let lon_rad = lon_deg * PROJ_DEG_TO_RAD;
            let got_proj = grid
                .undulation_proj_rad(
                    lat_rad,
                    lon_rad,
                    ProjVgridshiftArithmetic::SeparateMultiplyAdd,
                )
                .expect("point inside GTX window");
            assert_eq!(
                got_proj.to_bits(),
                expected_bits,
                "{name} SeparateMultiplyAdd ({lat_deg}, {lon_deg})"
            );

            let got_checked_deg = grid
                .undulation_checked_deg(lat_deg, lon_deg, GeoidInterpolation::Bilinear)
                .expect("checked bilinear deg matches pinned PROJ 9.3.0");
            assert_eq!(got_checked_deg.to_bits(), expected_bits);

            let got_checked_rad = grid
                .undulation_checked_rad(lat_rad, lon_rad, GeoidInterpolation::Bilinear)
                .expect("checked bilinear rad matches pinned PROJ 9.3.0");
            assert_eq!(got_checked_rad.to_bits(), expected_bits);

            assert_eq!(
                grid.undulation_or_gap_deg(lat_deg, lon_deg, GeoidInterpolation::Bilinear)
                    .map(|opt| opt.map(f64::to_bits)),
                Ok(Some(expected_bits))
            );
            assert_eq!(
                grid.undulation_deg(lat_deg, lon_deg).to_bits(),
                expected_bits
            );

            // Fused checked dispatch matches undulation_proj_rad(.., FusedMultiplyAdd) bit for bit.
            let fused_proj = grid
                .undulation_proj_rad(lat_rad, lon_rad, ProjVgridshiftArithmetic::FusedMultiplyAdd)
                .expect("fused inside GTX window");
            let fused_checked = grid
                .undulation_checked_deg(lat_deg, lon_deg, GeoidInterpolation::BilinearProjFused)
                .expect("checked fused inside GTX window");
            assert_eq!(fused_checked.to_bits(), fused_proj.to_bits());
        }
    }
}

#[test]
fn nrcan_ht2_gtx_valid_cells_match_proj_and_nodata_cells_never_synthesize_values() {
    let doc = oracles();
    let ht2 = &doc["proj_vgridshift"]["nrcan_ht2_nodata_window.gtx"];
    let grid = GeoidGrid::from_proj_gtx(NRCAN_HT2_NODATA_GTX).expect("parse HT2 window");
    assert!(grid.has_nodata());
    assert!(grid.nodata_count() > 0 && grid.nodata_count() < grid.n_lat() * grid.n_lon());

    // Valid cells match the pinned PROJ 9.3.0 -ffp-contract=off build bit for bit.
    let valid_cases = ht2["valid_cells"].as_array().unwrap();
    assert!(!valid_cases.is_empty());
    for case in valid_cases {
        let lat_deg = f64::from_bits(hex_u64(&case["lat_bits"]));
        let lon_deg = f64::from_bits(hex_u64(&case["lon_bits"]));
        let expected_bits = hex_u64(&case["undulation_bits"]);
        let got_proj = grid
            .undulation_proj_rad(
                lat_deg * PROJ_DEG_TO_RAD,
                lon_deg * PROJ_DEG_TO_RAD,
                ProjVgridshiftArithmetic::SeparateMultiplyAdd,
            )
            .expect("valid HT2 cell via undulation_proj_rad");
        assert_eq!(got_proj.to_bits(), expected_bits);
        let got = grid
            .undulation_checked_deg(lat_deg, lon_deg, GeoidInterpolation::Bilinear)
            .expect("valid HT2 cell via checked Bilinear");
        assert_eq!(got.to_bits(), expected_bits);
        assert_eq!(
            grid.undulation_or_gap_deg(lat_deg, lon_deg, GeoidInterpolation::Bilinear)
                .map(|opt| opt.map(f64::to_bits)),
            Ok(Some(expected_bits))
        );
    }

    // Partial-nodata cells (1..3 missing corners) and all-nodata cells both give
    // typed NoData errors or explicit Ok(None) gaps, and NaN on infallible paths.
    let partial_cases = ht2["partial_nodata_cells"].as_array().unwrap();
    let all_nd_cases = ht2["all_nodata_cells"].as_array().unwrap();
    assert!(!partial_cases.is_empty());
    assert!(!all_nd_cases.is_empty());

    for case in partial_cases.iter().chain(all_nd_cases.iter()) {
        let lat_deg = case["lat_deg"].as_f64().unwrap();
        let lon_deg = case["lon_deg"].as_f64().unwrap();
        for method in [
            GeoidInterpolation::Bilinear,
            GeoidInterpolation::BilinearProjFused,
            GeoidInterpolation::NgsBiquadratic,
            GeoidInterpolation::NgsIntgSpline,
        ] {
            assert_eq!(
                grid.undulation_checked_deg(lat_deg, lon_deg, method),
                Err(GeoidLookupError::NoData),
                "({lat_deg}, {lon_deg}) {method}"
            );
            assert_eq!(
                grid.undulation_or_gap_deg(lat_deg, lon_deg, method),
                Ok(None),
                "({lat_deg}, {lon_deg}) {method}"
            );
        }
        assert_eq!(
            grid.undulation_proj_rad(
                lat_deg * PROJ_DEG_TO_RAD,
                lon_deg * PROJ_DEG_TO_RAD,
                ProjVgridshiftArithmetic::SeparateMultiplyAdd,
            ),
            Err(ProjVgridshiftError::CoordinateOutsideGrid { field: "nodata" })
        );
        assert!(grid.undulation_deg(lat_deg, lon_deg).is_nan());
        assert!(grid
            .undulation_rad(lat_deg * PROJ_DEG_TO_RAD, lon_deg * PROJ_DEG_TO_RAD)
            .is_nan());
    }
}

#[test]
fn ngs_bin_reads_both_byte_orders_identically_and_matches_gtx_samples() {
    let le =
        GeoidGrid::from_ngs_bin_with_reference(GEOID18_PRVI_LE_BIN, GeoidReference::geoid18_prvi())
            .expect("parse GEOID18 LE .bin");
    let be =
        GeoidGrid::from_ngs_bin_with_reference(GEOID18_PRVI_BE_BIN, GeoidReference::geoid18_prvi())
            .expect("parse GEOID18 BE .bin");
    assert_eq!(le.n_lat(), 10);
    assert_eq!(le.n_lon(), 10);
    assert_eq!(be.n_lat(), 10);
    assert_eq!(be.n_lon(), 10);
    assert_eq!(
        le.reference().reference_frame,
        GeoidReferenceFrame::Nad83_2011
    );
    assert_eq!(le.reference().vertical_datum, VerticalDatum::Prvd02);

    // NOAA's real Format_pc (LE) and Format_unix (BE) distributions differ by
    // at most 0.05 mm because Format_pc is quantized to 0.1 mm via ASCII export.
    for row in 0..le.n_lat() {
        for col in 0..le.n_lon() {
            let a = le.sample_m(row, col).unwrap();
            let b = be.sample_m(row, col).unwrap();
            assert!(
                (a - b).abs() < 1.0e-4,
                "Format_pc vs Format_unix sample ({row}, {col}): {a} vs {b}"
            );
        }
    }

    // Exact byte-order equivalence: byte-swapping the LE file into BE decodes
    // to the exact same GeoidGrid bit for bit.
    let samples_le: Vec<f32> = GEOID18_PRVI_LE_BIN[44..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let swapped_be = build_ngs_bin_bytes(
        le.lat_min_deg(),
        le.lon_min_deg(),
        le.dlat_deg(),
        le.dlon_deg(),
        le.n_lat() as i32,
        le.n_lon() as i32,
        1,
        false,
        &samples_le,
    );
    let parsed_swapped_be =
        GeoidGrid::from_ngs_bin_with_reference(&swapped_be, GeoidReference::geoid18_prvi())
            .expect("parse swapped BE .bin");
    assert_eq!(le, parsed_swapped_be);

    // Every sample matches the corresponding OSGeo PROJ GEOID18 .gtx window bit for bit.
    let gtx = GeoidGrid::from_proj_gtx(GEOID18_PRVI_GTX).expect("parse GEOID18 .gtx");
    assert_eq!(gtx.n_lat(), le.n_lat());
    assert_eq!(gtx.n_lon(), le.n_lon());
    for row in 0..le.n_lat() {
        for col in 0..le.n_lon() {
            assert_eq!(
                le.sample_m(row, col).unwrap().to_bits(),
                gtx.sample_m(row, col).unwrap().to_bits(),
                "sample ({row}, {col})"
            );
        }
    }
}

#[test]
fn ngs_bin_never_guesses_byte_order_when_ikind_is_invalid() {
    for bad_ikind in [0_i32, 2, -1, 0x0101_0101] {
        for le in [true, false] {
            let bytes =
                build_ngs_bin_bytes(18.0, 293.0, 0.5, 0.5, 2, 2, bad_ikind, le, &[-40.0; 4]);
            assert!(
                matches!(
                    GeoidGrid::from_ngs_bin(&bytes),
                    Err(GeoidError::Parse { .. })
                ),
                "ikind={bad_ikind} le={le} must be rejected"
            );
        }
    }
}

#[test]
fn ngs_bin_biquadratic_and_intg_spline_match_compiled_noaa_oracles_by_bits() {
    let doc = oracles();
    let ngs = &doc["ngs_bin"];

    // Regression lock for binary64 evaluation of NOAA TM NOS NGS 84 Section 2
    // equations (no upstream binary64 reference exists: NOS NGS 84 Section 4
    // publishes legacy real*4 `biquad.f`, and PROJ 9.3.0 has no biquadratic
    // gridshift). Each value below is validated against 50-digit `mpmath`
    // within its derived binary64 rounding bound
    // `5*span*(|dx64| + |dy64|) + 8*u64*M + 50*u64*span`
    // and cross-checked against compiled `biquad.f` (`real*4`) within its
    // derived binary32 rounding bound `8*u32*M + 70*u32*span`.
    const BIQUAD_F64_REGRESSION_LOCK_PRVI: &[u64] = &[
        0xc043_d9dc_db7b_8489,
        0xc043_a370_1949_02fc,
        0xc043_b7f0_5fff_f77a,
        0xc043_97b7_dfff_f8f5,
        0xc043_97c8_942c_8189,
        0xc043_8711_90a9_ffa7,
        0xc043_6048_5440_e67b,
        0xc043_6665_3fcd_7fce,
        0xc043_5bd0_8000_0000,
    ];
    const BIQUAD_F64_REGRESSION_LOCK_ALASKA: &[u64] = &[
        0xbfe0_7713_17a2_ec90,
        0xbfe0_6352_f666_8241,
        0xbfe0_4f81_d8de_514b,
        0xbfdf_b00f_7636_f5ee,
        0xbfe3_550c_b521_cabe,
    ];

    let cases: &[(&str, &[u8], &[u64])] = &[
        (
            "geoid18_prvi_window_le.bin",
            GEOID18_PRVI_LE_BIN,
            BIQUAD_F64_REGRESSION_LOCK_PRVI,
        ),
        (
            "geoid12b_alaska_antimeridian_le.bin",
            GEOID12B_ALASKA_LE_BIN,
            BIQUAD_F64_REGRESSION_LOCK_ALASKA,
        ),
    ];

    for &(name, bytes, biquad_lock) in cases {
        let grid = GeoidGrid::from_ngs_bin(bytes).expect(name);
        let entries = ngs[name].as_array().expect(name);
        assert_eq!(entries.len(), biquad_lock.len());
        for (case, &lock_bits) in entries.iter().zip(biquad_lock.iter()) {
            let lat_deg = f64::from_bits(hex_u64(&case["lat_bits"]));
            let lon_deg = f64::from_bits(hex_u64(&case["lon_bits"]));
            let mpmath_m = case["biquadratic_mpmath_m"].as_f64().unwrap();
            let f64_bound_m = case["biquadratic_f64_bound_m"].as_f64().unwrap();
            let bq32_m = case["biquadratic_ngs84_f32_m"].as_f64().unwrap();
            let f32_bound_m = case["biquadratic_ngs84_f32_bound_m"].as_f64().unwrap();
            let expected_intg = hex_u64(&case["intg_v34_bits"]);

            let got_bq = grid
                .undulation_biquadratic_deg(lat_deg, lon_deg)
                .expect("biquadratic within window");
            assert!(
                (got_bq - mpmath_m).abs() <= f64_bound_m,
                "{name} biquadratic vs 50-digit mpmath ({lat_deg}, {lon_deg}): |{got_bq} - {mpmath_m}| = {} > {f64_bound_m}",
                (got_bq - mpmath_m).abs()
            );
            assert!(
                (got_bq - bq32_m).abs() <= f32_bound_m,
                "{name} biquadratic vs compiled NOS NGS 84 biquad.f ({lat_deg}, {lon_deg}): |{got_bq} - {bq32_m}| = {} > {f32_bound_m}",
                (got_bq - bq32_m).abs()
            );
            assert_eq!(
                got_bq.to_bits(),
                lock_bits,
                "{name} biquadratic binary64 regression lock ({lat_deg}, {lon_deg})"
            );

            let got_intg = grid
                .undulation_ngs_intg_deg(lat_deg, lon_deg)
                .expect("INTG v3.4 within window");
            assert_eq!(
                got_intg.to_bits(),
                expected_intg,
                "{name} INTG v3.4 ({lat_deg}, {lon_deg}): got {got_intg}"
            );

            // Both longitude conventions ([0, 360] and [-180, 180]) produce identical bits.
            let lon_alt = if lon_deg >= 180.0 {
                lon_deg - 360.0
            } else {
                lon_deg + 360.0
            };
            if (lon_alt + 360.0 - lon_deg).abs() == 0.0 || (lon_alt - 360.0 - lon_deg).abs() == 0.0
            {
                assert_eq!(
                    grid.undulation_biquadratic_deg(lat_deg, lon_alt)
                        .unwrap()
                        .to_bits(),
                    lock_bits
                );
                assert_eq!(
                    grid.undulation_ngs_intg_deg(lat_deg, lon_alt)
                        .unwrap()
                        .to_bits(),
                    expected_intg
                );
            }
        }
    }

    // Cross-check the published GGXF PRGEOID18 checkpoint (-39.7021 m biquadratic)
    // and the NOAA live GEOID18 web API / INTG value (-39.704 m) at (18.28887, -66.43780).
    let prvi =
        GeoidGrid::from_ngs_bin_with_reference(GEOID18_PRVI_LE_BIN, GeoidReference::geoid18_prvi())
            .unwrap();
    let bq = prvi
        .undulation_biquadratic_deg(18.28887, -66.43780)
        .unwrap();
    assert!((bq - (-39.7021)).abs() < 5.0e-5, "GGXF biquadratic: {bq}");
    let intg = prvi.undulation_ngs_intg_deg(18.28887, -66.43780).unwrap();
    assert!((intg - (-39.704)).abs() < 5.0e-4, "NOAA INTG: {intg}");
}

#[test]
fn biquadratic_matches_ngs84_worked_example_and_midpoint_tie_break() {
    // NOAA Technical Memorandum NOS NGS 84 Section 2.2-2.3 worked example:
    // Top row Y=30: (50, 88), (75, 106), (100, 93) -> 103.6288 (103.629) at X=87;
    // Column fit at X=87 across Y={10, 20, 30}: (113.912, 98.098, 103.629) -> 100.600975 (100.601) at Y=17.
    let vals = vec![
        113.912, 113.912, 113.912, // Y=10 (constant in X -> 113.912 at X=87)
        98.098, 98.098, 98.098, // Y=20 (constant in X -> 98.098 at X=87)
        88.0, 106.0, 93.0, // Y=30 (exact NOS NGS 84 Figure 4 row -> 103.6288 at X=87)
    ];
    let grid = GeoidGrid::new(10.0, 50.0, 10.0, 25.0, 3, 3, vals).unwrap();
    let top = grid.undulation_biquadratic_deg(30.0, 87.0).unwrap();
    assert!((top - 103.6288).abs() <= 1.0e-12, "top row: {top}");
    let z = grid.undulation_biquadratic_deg(17.0, 87.0).unwrap();
    assert!((z - 100.601).abs() < 5.0e-4, "NOS NGS 84 Z(87, 17): {z}");

    // Half-cell midpoint tie-break (`frct == 0.5`): NOS NGS 84 `biquad.f` sets
    // `ilo = int(3.0) + 1 = 4`, `jlo = 4 / 2 = 2` (1-based), shifting the 3x3
    // stencil east/north to indices [1, 2, 3] on a 4x4 grid.
    let mut cubic = Vec::with_capacity(16);
    for _r in 0..4 {
        for c in 0..4 {
            let x = c as f64;
            cubic.push(x * x * x);
        }
    }
    let g4 = GeoidGrid::new(0.0, 0.0, 1.0, 1.0, 4, 4, cubic).unwrap();
    // At lon = 1.5 (exact midpoint of cell [1, 2]):
    // - Stencil [1, 2, 3] with values [1, 8, 27] at t = 0.5 gives:
    //   1 + 0.5*7 + 0.5*0.5*(-0.5)*(19 - 7) = 1 + 3.5 - 1.5 = 3.0.
    // - Stencil [0, 1, 2] with values [0, 1, 8] at t = 1.5 would give 3.75.
    let mid = g4.undulation_biquadratic_deg(1.5, 1.5).unwrap();
    assert_eq!(mid.to_bits(), 3.0_f64.to_bits());
}

#[test]
fn biquadratic_reproduces_quadratic_surfaces_and_wraps_globally() {
    // Exact 2D biquadratic polynomial f(lat, lon) = 2 + 0.3*lat - 0.5*lon + 0.1*lat^2 - 0.04*lat*lon + 0.02*lon^2
    let f = |lat: f64, lon: f64| {
        2.0 + 0.3 * lat - 0.5 * lon + 0.1 * lat * lat - 0.04 * lat * lon + 0.02 * lon * lon
    };
    let (south, west, dlat, dlon) = (10.0, 20.0, 1.5, 2.0);
    let mut vals = Vec::new();
    for i in 0..5 {
        for j in 0..5 {
            vals.push(f(south + i as f64 * dlat, west + j as f64 * dlon));
        }
    }
    let grid = GeoidGrid::new(south, west, dlat, dlon, 5, 5, vals).unwrap();
    for &(lat, lon) in &[
        (10.0, 20.0),
        (10.2, 20.3),
        (12.75, 24.9),
        (15.9, 27.8),
        (16.0, 28.0),
    ] {
        let got = grid.undulation_biquadratic_deg(lat, lon).unwrap();
        let want = f(lat, lon);
        assert!(
            (got - want).abs() <= 1.0e-11,
            "({lat}, {lon}): got {got}, want {want}"
        );
    }

    // Grids smaller than 3x3 return InsufficientGridSize.
    let small = GeoidGrid::new(0.0, 0.0, 1.0, 1.0, 2, 3, vec![1.0; 6]).unwrap();
    assert_eq!(
        small.undulation_biquadratic_deg(0.5, 0.5),
        Err(GeoidLookupError::InsufficientGridSize {
            min_rows: 3,
            min_cols: 3,
            rows: 2,
            cols: 3,
        })
    );

    // Global 360-degree grid wraps smoothly across the seam for biquadratic and INTG.
    let n_lat = 7;
    let n_lon = 12; // 0, 30, ..., 330 (columns wrap by one turn)
    let mut gvals = Vec::with_capacity(n_lat * n_lon);
    for i in 0..n_lat {
        let lat = -90.0 + i as f64 * 30.0;
        for j in 0..n_lon {
            let lon = j as f64 * 30.0;
            gvals.push(10.0 * libm::cos(lon.to_radians()) + 0.1 * lat);
        }
    }
    let global = GeoidGrid::new(-90.0, 0.0, 30.0, 30.0, n_lat, n_lon, gvals).unwrap();
    let east = global.undulation_biquadratic_deg(15.0, 359.5).unwrap();
    let west_neg = global.undulation_biquadratic_deg(15.0, -0.5).unwrap();
    assert!((east - west_neg).abs() <= 1.0e-12);
    let intg_east = global.undulation_ngs_intg_deg(15.0, 359.5).unwrap();
    let intg_west = global.undulation_ngs_intg_deg(15.0, -0.5).unwrap();
    assert!((intg_east - intg_west).abs() <= 1.0e-12);
}

#[test]
fn isg20_real_windows_parse_dms_and_deg_and_metadata() {
    let dms = GeoidGrid::from_isg(COLFFTWG2020_DMS_ISG).expect("parse real DMS ISG 2.0");
    assert_eq!(dms.n_lat(), 6);
    assert_eq!(dms.n_lon(), 6);
    assert_eq!(dms.reference().model_name.as_deref(), Some("ColFFTWG2020"));
    assert_eq!(dms.reference().model_year.as_deref(), Some("2020"));
    assert_eq!(
        dms.reference().reference_ellipsoid.as_deref(),
        Some("GRS80")
    );
    assert_eq!(dms.reference().tide_system.as_deref(), Some("zero-tide"));
    assert_eq!(
        dms.reference().reference_frame,
        GeoidReferenceFrame::Unspecified
    );
    assert!((dms.dlat_deg() - 2.0 / 60.0).abs() <= 1.0e-12);
    assert!((dms.dlon_deg() - 2.0 / 60.0).abs() <= 1.0e-12);
    // N-to-S flipped to S-to-N: row 5 is the northernmost row of the fixture, row 0 southernmost.
    assert!(dms.sample_m(0, 0).unwrap().is_finite());
    assert!(dms.sample_m(5, 5).unwrap().is_finite());
    assert_ne!(dms.sample_m(0, 0), dms.sample_m(5, 0));

    let deg = GeoidGrid::from_isg(QGEOIDCOL2023_DEG_ISG).expect("parse real deg ISG 2.0");
    assert_eq!(deg.n_lat(), 6);
    assert_eq!(deg.n_lon(), 6);
    assert_eq!(deg.reference().model_name.as_deref(), Some("QGeoidCOL2023"));
    assert_eq!(
        deg.reference().reference_frame,
        GeoidReferenceFrame::Named("MAGNA-SIRGAS".to_string())
    );
    assert_eq!(deg.reference().epsg_code.as_deref(), Some("4997"));
    assert!((deg.dlat_deg() - 0.0833).abs() <= 1.0e-12);
    assert!(deg
        .undulation_checked_deg(
            0.5 * (deg.node_lat_min_deg() + deg.node_lat_max_deg()),
            0.5 * (deg.node_lon_min_deg() + deg.node_lon_max_deg()),
            GeoidInterpolation::Bilinear,
        )
        .unwrap()
        .is_finite());
}

#[test]
fn isg20_supports_both_row_orders_both_units_negative_dms_latin1_and_nodata() {
    // S-to-N, W-to-E in feet with DMS negative zero-degree (-0°30'00") and nodata
    let isg_s2n_feet = "\
begin_of_head ================================================
model name     : TEST_FEET
model year     : 2025
model type     : gravimetric
data type      : geoid
data format    : grid
data units     : feet
data ordering  : S-to-N, W-to-E
ref ellipsoid  : GRS80
ref frame      : NAD83 (2011) epoch 2010.0
height datum   : NAVD88
tide system    : tide-free
coord type     : geodetic
coord units    : dms
map projection : ---
EPSG code      : 6319
lat min        =   -0°30'00\"
lat max        =    0°30'00\"
lon min        =   -0°30'00\"
lon max        =    0°30'00\"
delta lat      =      30'00\"
delta lon      =      30'00\"
nrows          =           3
ncols          =           3
nodata         =  -9999.0000
creation date  =  01/01/2025
ISG format     =         2.0
end_of_head ==================================================
   10.0000    20.0000    30.0000
   40.0000    50.0000    60.0000
   70.0000    80.0000 -9999.0000
";
    let g_feet = GeoidGrid::from_isg(isg_s2n_feet.as_bytes()).expect("parse S-to-N feet DMS ISG");
    assert_eq!(g_feet.node_lat_min_deg(), -0.5);
    assert_eq!(g_feet.node_lat_max_deg(), 0.5);
    assert_eq!(g_feet.node_lon_min_deg(), -0.5);
    assert_eq!(g_feet.node_lon_max_deg(), 0.5);
    assert_eq!(
        g_feet.reference().reference_frame,
        GeoidReferenceFrame::Nad83_2011
    );
    assert_eq!(g_feet.reference().vertical_datum, VerticalDatum::Navd88);
    assert!(g_feet.is_nodata(2, 2));
    assert_eq!(g_feet.sample_m(2, 2), None);
    assert_eq!(g_feet.sample_m(0, 0), Some(10.0 * 0.3048));
    assert_eq!(g_feet.sample_m(1, 1), Some(50.0 * 0.3048));

    // SW cell is fully valid; NE cell touches nodata (2, 2).
    let sw = g_feet
        .undulation_checked_deg(-0.25, -0.25, GeoidInterpolation::Bilinear)
        .unwrap();
    assert!((sw - 30.0 * 0.3048).abs() <= 1.0e-12);
    assert_eq!(
        g_feet.undulation_checked_deg(0.25, 0.25, GeoidInterpolation::Bilinear),
        Err(GeoidLookupError::NoData)
    );
    assert_eq!(
        g_feet.undulation_or_gap_deg(0.25, 0.25, GeoidInterpolation::Bilinear),
        Ok(None)
    );

    // Same grid expressed in N-S, E-W ordering, decimal degrees, and metres must match identically.
    let mut lines = String::from(
        "\
begin_of_head ================================================
model name     : TEST_FEET
model year     : 2025
model type     : gravimetric
data type      : geoid
data format    : grid
data units     : meters
data ordering  : N-S, E-W
ref ellipsoid  : GRS80
ref frame      : NAD83 (2011) epoch 2010.0
height datum   : NAVD88
tide system    : tide-free
coord type     : geodetic
coord units    : deg
map projection : ---
EPSG code      : 6319
lat min        =   -0.500000
lat max        =    0.500000
lon min        =   -0.500000
lon max        =    0.500000
delta lat      =    0.500000
delta lon      =    0.500000
nrows          =           3
ncols          =           3
nodata         =  -9999.0000
creation date  =  01/01/2025
ISG format     =         2.0
end_of_head ==================================================
",
    );
    lines.push_str(&format!(
        " -9999.0000 {:.10} {:.10}\n",
        80.0 * 0.3048,
        70.0 * 0.3048
    ));
    lines.push_str(&format!(
        " {:.10} {:.10} {:.10}\n",
        60.0 * 0.3048,
        50.0 * 0.3048,
        40.0 * 0.3048
    ));
    lines.push_str(&format!(
        " {:.10} {:.10} {:.10}\n",
        30.0 * 0.3048,
        20.0 * 0.3048,
        10.0 * 0.3048
    ));
    let g_meters = GeoidGrid::from_isg(lines.as_bytes()).expect("parse N-S E-W meters deg ISG");
    assert_eq!(g_feet.n_lat(), g_meters.n_lat());
    assert_eq!(g_feet.n_lon(), g_meters.n_lon());
    for r in 0..3 {
        for c in 0..3 {
            assert_eq!(g_feet.is_nodata(r, c), g_meters.is_nodata(r, c));
            if let (Some(a), Some(b)) = (g_feet.sample_m(r, c), g_meters.sample_m(r, c)) {
                assert!((a - b).abs() <= 1.0e-10, "({r},{c}): {a} vs {b}");
            }
        }
    }

    // Latin-1 degree byte (0xB0) and second-only delta (36") are accepted cleanly.
    let mut latin1 = Vec::new();
    latin1.extend_from_slice(b"begin_of_head ====\n");
    latin1.extend_from_slice(
        b"data format : grid\ndata units : meters\ndata ordering : N-to-S, W-to-E\n",
    );
    latin1.extend_from_slice(b"coord type : geodetic\ncoord units : dms\nISG format = 2.0\n");
    latin1.extend_from_slice(b"lat min = 10");
    latin1.push(0xB0);
    latin1.extend_from_slice(b"00'00\"\nlat max = 10");
    latin1.push(0xB0);
    latin1.extend_from_slice(b"00'36\"\nlon min = 20");
    latin1.push(0xB0);
    latin1.extend_from_slice(b"00'00\"\nlon max = 20");
    latin1.push(0xB0);
    latin1.extend_from_slice(b"00'36\"\ndelta lat = 36\"\ndelta lon = 36\"\n");
    latin1.extend_from_slice(
        b"nrows = 2\nncols = 2\nnodata = ---\nend_of_head ====\n1.0 2.0\n3.0 4.0\n",
    );
    let g_l1 = GeoidGrid::from_isg(&latin1).expect("parse Latin-1 degree sign ISG 2.0");
    assert!((g_l1.dlat_deg() - 0.01).abs() <= 1.0e-15);
    assert_eq!(g_l1.sample_m(0, 0), Some(3.0));
    assert_eq!(g_l1.sample_m(1, 0), Some(1.0));
}

#[test]
fn cell_centered_registration_shifts_sample_coordinates_by_half_cell() {
    // 3x3 cell-centred grid covering outer box [40, 43] x [-105, -102] with step 1 deg.
    // Sample centres sit at {40.5, 41.5, 42.5} x {-104.5, -103.5, -102.5}.
    let vals = vec![
        1.0, 2.0, 3.0, // centre lat 40.5
        4.0, 5.0, 6.0, // centre lat 41.5
        7.0, 8.0, 9.0, // centre lat 42.5
    ];
    let grid = GeoidGrid::new_cell_centered(40.0, -105.0, 1.0, 1.0, 3, 3, vals).unwrap();
    assert_eq!(grid.registration(), GridRegistration::CellCentered);
    assert_eq!(grid.lat_min_deg(), 40.0);
    assert_eq!(grid.lon_min_deg(), -105.0);
    assert_eq!(grid.node_lat_min_deg(), 40.5);
    assert_eq!(grid.node_lon_min_deg(), -104.5);
    assert_eq!(grid.node_lat_max_deg(), 42.5);
    assert_eq!(grid.node_lon_max_deg(), -102.5);

    // At centre (41.5, -103.5) every method returns 5.0.
    for method in [
        GeoidInterpolation::Bilinear,
        GeoidInterpolation::NgsBiquadratic,
        GeoidInterpolation::NgsIntgSpline,
    ] {
        let v = grid.undulation_checked_deg(41.5, -103.5, method).unwrap();
        assert!((v - 5.0).abs() <= 1.0e-12, "{method}: {v}");
    }

    // In the outer half-cell margin [40.0, 40.5), checked lookups refuse extrapolation.
    for method in [
        GeoidInterpolation::Bilinear,
        GeoidInterpolation::NgsBiquadratic,
        GeoidInterpolation::NgsIntgSpline,
    ] {
        assert_eq!(
            grid.undulation_checked_deg(40.2, -103.5, method),
            Err(GeoidLookupError::CoordinateOutsideGrid { field: "latitude" })
        );
    }

    // Global cell-centred grid (12 x 30 deg = 360 deg) wraps cleanly across the seam.
    let mut spec = GeoidGridSpec::new(-90.0, -180.0, 30.0, 30.0, 6, 12);
    spec.registration = GridRegistration::CellCentered;
    let g_vals = vec![12.0; 6 * 12];
    let global_cc = GeoidGrid::from_samples(&spec, &g_vals, None).unwrap();
    assert_eq!(
        global_cc
            .undulation_checked_deg(0.0, -179.9, GeoidInterpolation::Bilinear)
            .unwrap(),
        12.0
    );
    assert_eq!(
        global_cc.undulation_biquadratic_deg(0.0, 179.9).unwrap(),
        12.0
    );
}

#[test]
fn frame_checked_height_conversions_refuse_mixed_or_unspecified_datums() {
    let geoid18 =
        GeoidGrid::from_ngs_bin_with_reference(GEOID18_PRVI_LE_BIN, GeoidReference::geoid18_prvi())
            .unwrap();

    let (lat, lon, h_ellip) = (18.28887, -66.43780, 100.0);
    let n = geoid18.undulation_biquadratic_deg(lat, lon).unwrap();

    // Matching NAD 83(2011) converts h -> H -> h identically.
    let h_ortho = geoid18
        .orthometric_height_checked_deg(
            h_ellip,
            lat,
            lon,
            &GeoidReferenceFrame::Nad83_2011,
            GeoidInterpolation::NgsBiquadratic,
        )
        .unwrap();
    assert_eq!(h_ortho.to_bits(), (h_ellip - n).to_bits());
    let h_back = geoid18
        .ellipsoidal_height_checked_deg(
            h_ortho,
            lat,
            lon,
            &GeoidReferenceFrame::Nad83_2011,
            GeoidInterpolation::NgsBiquadratic,
        )
        .unwrap();
    assert_eq!(h_back.to_bits(), (h_ortho + n).to_bits());
    assert!((h_back - h_ellip).abs() <= 1.0e-12);

    // Mixing GEOID18 (NAD 83(2011)) with WGS 84, ITRF2020, ITRF2014, ETRF2020, or PA11 is refused.
    for wrong_frame in [
        GeoidReferenceFrame::Wgs84,
        GeoidReferenceFrame::from(TerrestrialFrame::Itrf2020),
        GeoidReferenceFrame::from(TerrestrialFrame::Itrf2014),
        GeoidReferenceFrame::from(TerrestrialFrame::Etrf2020),
        GeoidReferenceFrame::Nad83Pa11,
    ] {
        assert_eq!(
            geoid18.orthometric_height_checked_deg(
                h_ellip,
                lat,
                lon,
                &wrong_frame,
                GeoidInterpolation::NgsBiquadratic,
            ),
            Err(GeoidLookupError::ReferenceFrameMismatch {
                grid_frame: GeoidReferenceFrame::Nad83_2011,
                coordinate_frame: wrong_frame.clone(),
            })
        );
        assert_eq!(
            geoid18.ellipsoidal_height_or_gap_deg(
                h_ortho,
                lat,
                lon,
                &wrong_frame,
                GeoidInterpolation::NgsIntgSpline,
            ),
            Err(GeoidLookupError::ReferenceFrameMismatch {
                grid_frame: GeoidReferenceFrame::Nad83_2011,
                coordinate_frame: wrong_frame,
            })
        );
    }

    // Raw binary .bin without attached reference metadata refuses concrete coordinate frames.
    let untagged = GeoidGrid::from_ngs_bin(GEOID18_PRVI_LE_BIN).unwrap();
    assert_eq!(
        untagged.orthometric_height_checked_deg(
            h_ellip,
            lat,
            lon,
            &GeoidReferenceFrame::Wgs84,
            GeoidInterpolation::NgsBiquadratic,
        ),
        Err(GeoidLookupError::UnspecifiedGridFrame {
            coordinate_frame: GeoidReferenceFrame::Wgs84,
        })
    );

    // Embedded EGM96 grid carries WGS 84 / EGM96 and refuses NAD 83(2011).
    assert_eq!(
        egm96_grid().reference().reference_frame,
        GeoidReferenceFrame::Wgs84
    );
    assert_eq!(
        egm96_grid().reference().vertical_datum,
        VerticalDatum::Egm96
    );
    assert!(egm96_grid()
        .orthometric_height_checked_deg(
            50.0,
            37.0,
            -122.0,
            &GeoidReferenceFrame::Wgs84,
            GeoidInterpolation::Bilinear,
        )
        .is_ok());
    assert!(matches!(
        egm96_grid().orthometric_height_checked_deg(
            50.0,
            37.0,
            -122.0,
            &GeoidReferenceFrame::Nad83_2011,
            GeoidInterpolation::Bilinear,
        ),
        Err(GeoidLookupError::ReferenceFrameMismatch { .. })
    ));

    // Non-finite heights are refused cleanly.
    assert_eq!(
        geoid18.orthometric_height_checked_deg(
            f64::NAN,
            lat,
            lon,
            &GeoidReferenceFrame::Nad83_2011,
            GeoidInterpolation::Bilinear,
        ),
        Err(GeoidLookupError::NonFiniteCoordinate { field: "height" })
    );
}

#[test]
fn hostile_inputs_return_typed_errors_without_large_allocations() {
    // 1. Huge dimensions in GTX (i32::MAX x i32::MAX) with only 40 bytes.
    let huge_gtx = build_gtx_bytes(0.0, 0.0, 1.0e-7, 1.0e-7, i32::MAX, i32::MAX, &[]);
    assert!(matches!(
        GeoidGrid::from_proj_gtx(&huge_gtx),
        Err(GeoidError::Parse { .. })
    ));

    // 2. Truncated GTX header and truncated payload.
    assert!(matches!(
        GeoidGrid::from_proj_gtx(&[0u8; 39]),
        Err(GeoidError::Parse { .. })
    ));
    let mut trunc_gtx = GEOID18_PRVI_GTX.to_vec();
    trunc_gtx.pop();
    assert!(matches!(
        GeoidGrid::from_proj_gtx(&trunc_gtx),
        Err(GeoidError::Parse { .. })
    ));

    // 3. NaN and Inf samples in GTX.
    let nan_gtx = build_gtx_bytes(0.0, 0.0, 1.0, 1.0, 2, 2, &[1.0, f32::NAN, 2.0, 3.0]);
    assert_eq!(
        GeoidGrid::from_proj_gtx(&nan_gtx),
        Err(GeoidError::NonFiniteValue { index: 1 })
    );
    let inf_gtx = build_gtx_bytes(0.0, 0.0, 1.0, 1.0, 2, 2, &[1.0, 2.0, f32::INFINITY, 3.0]);
    assert_eq!(
        GeoidGrid::from_proj_gtx(&inf_gtx),
        Err(GeoidError::NonFiniteValue { index: 2 })
    );

    // 4. Huge dimensions, truncated payload, and NaN in NOAA NGS .bin.
    let huge_bin = build_ngs_bin_bytes(0.0, 0.0, 1.0e-7, 1.0e-7, i32::MAX, i32::MAX, 1, true, &[]);
    assert!(matches!(
        GeoidGrid::from_ngs_bin(&huge_bin),
        Err(GeoidError::Parse { .. })
    ));
    assert!(matches!(
        GeoidGrid::from_ngs_bin(&[0u8; 43]),
        Err(GeoidError::Parse { .. })
    ));
    let nan_bin = build_ngs_bin_bytes(
        0.0,
        0.0,
        1.0,
        1.0,
        2,
        2,
        1,
        true,
        &[1.0, 2.0, 3.0, f32::NAN],
    );
    assert_eq!(
        GeoidGrid::from_ngs_bin(&nan_bin),
        Err(GeoidError::NonFiniteValue { index: 3 })
    );

    // 5. Huge dimensions, truncated body, NaN, NUL bytes, and unsupported variants in ISG 2.0.
    let huge_isg = "\
begin_of_head ====
data format : grid
data units : meters
coord type : geodetic
coord units : deg
lat min = 0.0
lat max = 10.0
lon min = 0.0
lon max = 10.0
delta lat = 0.0000001
delta lon = 0.0000001
nrows = 100000001
ncols = 100000001
ISG format = 2.0
end_of_head ====
1.0
";
    assert!(matches!(
        GeoidGrid::from_isg(huge_isg.as_bytes()),
        Err(GeoidError::Parse { .. })
    ));

    let nan_isg = "\
begin_of_head ====
data format : grid
data units : meters
data ordering : S-to-N, W-to-E
coord type : geodetic
coord units : deg
lat min = 0.0
lat max = 1.0
lon min = 0.0
lon max = 1.0
delta lat = 1.0
delta lon = 1.0
nrows = 2
ncols = 2
nodata = -9999.0
ISG format = 2.0
end_of_head ====
1.0 NaN
2.0 3.0
";
    assert_eq!(
        GeoidGrid::from_isg(nan_isg.as_bytes()),
        Err(GeoidError::NonFiniteValue { index: 1 })
    );

    // NUL byte in ISG input rejected.
    assert!(matches!(
        GeoidGrid::from_isg(b"begin_of_head\0end_of_head"),
        Err(GeoidError::Parse { .. })
    ));

    // Unsupported ISG version (1.01), sparse format, and projected coords rejected.
    let v1_isg = nan_isg.replace("2.0", "1.01").replace("NaN", "1.5");
    assert!(matches!(
        GeoidGrid::from_isg(v1_isg.as_bytes()),
        Err(GeoidError::Parse { .. })
    ));
    let sparse_isg = nan_isg.replace("grid", "sparse").replace("NaN", "1.5");
    assert!(matches!(
        GeoidGrid::from_isg(sparse_isg.as_bytes()),
        Err(GeoidError::Parse { .. })
    ));

    // Huge dimensions in legacy GeoidGrid::from_text rejected without OOM.
    assert!(matches!(
        GeoidGrid::from_text("0.0 0.0 1.0 1.0 100000000 100000000\n1.0\n"),
        Err(GeoidError::InvalidDimensions { .. })
    ));

    // NGS .bin nodata sentinels (+/-999.0) never turn into finite interpolated values.
    let nd_bin = build_ngs_bin_bytes(
        10.0,
        20.0,
        1.0,
        1.0,
        3,
        3,
        1,
        true,
        &[
            1.0,
            2.0,
            3.0,
            4.0,
            NGS_BIN_NODATA,
            6.0,
            7.0,
            8.0,
            NGS_BIN_NODATA_NEG,
        ],
    );
    let nd_grid = GeoidGrid::from_ngs_bin(&nd_bin).unwrap();
    assert_eq!(nd_grid.nodata_count(), 2);
    assert!(nd_grid.is_nodata(1, 1));
    assert!(nd_grid.is_nodata(2, 2));
    assert_eq!(
        nd_grid.undulation_biquadratic_deg(10.5, 20.5),
        Err(GeoidLookupError::NoData)
    );
    assert_eq!(
        nd_grid.undulation_or_gap_deg(10.5, 20.5, GeoidInterpolation::NgsBiquadratic),
        Ok(None)
    );
    assert!(nd_grid.undulation_deg(10.5, 20.5).is_nan());
}

#[test]
fn checked_bilinear_and_height_converters_read_right_meridian_on_repeated_column_global_grids() {
    // 90-degree repeated-column global grid [0, 360]: columns 0..=4 are [0, 90, 180, 270, 360=0].
    let row = [0.0, 10.0, 20.0, 30.0, 0.0];
    let grid = GeoidGrid::new(0.0, 0.0, 1.0, 90.0, 2, 5, row.repeat(2))
        .unwrap()
        .with_reference(GeoidReference::new(
            GeoidReferenceFrame::Wgs84,
            VerticalDatum::Unspecified,
        ));

    for method in [
        GeoidInterpolation::Bilinear,
        GeoidInterpolation::BilinearProjFused,
    ] {
        // -90 deg is 270 deg E (value 30.0), not column 4 (0.0).
        assert_eq!(
            grid.undulation_checked_deg(0.0, -90.0, method)
                .unwrap()
                .to_bits(),
            30.0_f64.to_bits(),
            "{method}"
        );
        assert_eq!(
            grid.undulation_checked_rad(0.0, -90.0 * PROJ_DEG_TO_RAD, method)
                .unwrap()
                .to_bits(),
            30.0_f64.to_bits(),
            "{method}"
        );
        assert_eq!(
            grid.undulation_or_gap_deg(0.0, -90.0, method),
            Ok(Some(30.0))
        );
        assert_eq!(
            grid.orthometric_height_checked_deg(
                100.0,
                0.0,
                -90.0,
                &GeoidReferenceFrame::Wgs84,
                method
            ),
            Ok(70.0)
        );
        assert_eq!(
            grid.ellipsoidal_height_checked_deg(
                70.0,
                0.0,
                -90.0,
                &GeoidReferenceFrame::Wgs84,
                method
            ),
            Ok(100.0)
        );
    }

    // Raw undulation_proj_rad keeps PROJ's inverse-step modulo-n_lon behavior unchanged.
    assert_eq!(
        grid.undulation_proj_rad(
            0.0,
            -90.0 * PROJ_DEG_TO_RAD,
            ProjVgridshiftArithmetic::SeparateMultiplyAdd,
        )
        .unwrap()
        .to_bits(),
        0.0_f64.to_bits()
    );

    // 1-degree global [0, 360] grid (ncols = 361) queried with [-180, 180] longitude.
    let mut vals_0_360 = Vec::with_capacity(2 * 361);
    for _ in 0..2 {
        for c in 0..361 {
            vals_0_360.push((c % 360) as f64);
        }
    }
    let g_0_360 = GeoidGrid::new(0.0, 0.0, 1.0, 1.0, 2, 361, vals_0_360).unwrap();
    let v_neg90 = g_0_360
        .undulation_checked_deg(0.0, -90.0, GeoidInterpolation::Bilinear)
        .unwrap();
    let v_270 = g_0_360
        .undulation_checked_deg(0.0, 270.0, GeoidInterpolation::Bilinear)
        .unwrap();
    assert!((v_neg90 - 270.0).abs() <= 1.0e-12, "got {v_neg90}");
    assert!((v_neg90 - v_270).abs() <= 1.0e-12);
    let v_450 = g_0_360
        .undulation_checked_deg(0.0, 450.0, GeoidInterpolation::Bilinear)
        .unwrap();
    assert!((v_450 - 90.0).abs() <= 1.0e-12, "got {v_450}");

    // 1-degree global [-180, 180] grid (ncols = 361) queried with [0, 360] longitude.
    let mut vals_pm180 = Vec::with_capacity(2 * 361);
    for _ in 0..2 {
        for c in 0..361 {
            let lon = -180.0 + c as f64;
            vals_pm180.push(if c == 360 { -180.0 } else { lon });
        }
    }
    let g_pm180 = GeoidGrid::new(0.0, -180.0, 1.0, 1.0, 2, 361, vals_pm180).unwrap();
    let v_pos270 = g_pm180
        .undulation_checked_deg(0.0, 270.0, GeoidInterpolation::Bilinear)
        .unwrap();
    let v_neg90_pm = g_pm180
        .undulation_checked_deg(0.0, -90.0, GeoidInterpolation::Bilinear)
        .unwrap();
    assert!((v_pos270 - (-90.0)).abs() <= 1.0e-12, "got {v_pos270}");
    assert!((v_pos270 - v_neg90_pm).abs() <= 1.0e-12);
}

#[test]
fn biquadratic_and_intg_handle_subnormal_spacing_extreme_extents_and_rad_overflow() {
    // Subnormal dlat: delta / 2.0 underflows to 0.0, must not panic or wrap index.
    let min_sub = f64::from_bits(1);
    let sub3 = GeoidGrid::new(0.0, 0.0, min_sub, 1.0, 3, 3, vec![1.0; 9]).unwrap();
    assert_eq!(
        sub3.undulation_biquadratic_deg(min_sub, 1.0)
            .unwrap()
            .to_bits(),
        1.0_f64.to_bits()
    );

    // 5x5 subnormal spacing: querying row 3 must select the upper stencil, not clamp to 0.
    let mut vals5 = Vec::with_capacity(25);
    for r in 0..5 {
        for _ in 0..5 {
            vals5.push((r * r * r) as f64);
        }
    }
    let sub5 = GeoidGrid::new(0.0, 0.0, min_sub, 1.0, 5, 5, vals5).unwrap();
    let at_r3 = sub5.undulation_biquadratic_deg(3.0 * min_sub, 2.0).unwrap();
    assert!((at_r3 - 27.0).abs() <= 1.0e-12, "got {at_r3}");

    // Extreme finite extent where coord - origin overflows f64: [-1e308, 0, +1e308].
    let ext = GeoidGrid::new(
        -1.0e308,
        0.0,
        1.0e308,
        1.0,
        3,
        3,
        vec![1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0],
    )
    .unwrap();
    assert_eq!(ext.node_lat_max_deg(), 1.0e308);
    assert_eq!(
        ext.undulation_biquadratic_deg(1.0e308, 1.0)
            .unwrap()
            .to_bits(),
        3.0_f64.to_bits()
    );
    assert_eq!(
        ext.undulation_ngs_intg_deg(1.0e308, 1.0).unwrap().to_bits(),
        3.0_f64.to_bits()
    );

    // Finite radian coordinates whose `.to_degrees()` overflows f64 (1.0e308 rad):
    // - On a global 360-degree grid, longitude wraps modulo 2*pi and succeeds.
    // - Out-of-range finite latitude returns CoordinateOutsideGrid (not NonFiniteCoordinate).
    let n_lat = 7;
    let n_lon = 12;
    let mut gvals = Vec::with_capacity(n_lat * n_lon);
    for i in 0..n_lat {
        let lat = -90.0 + i as f64 * 30.0;
        for j in 0..n_lon {
            let lon = j as f64 * 30.0;
            gvals.push(10.0 * libm::cos(lon.to_radians()) + 0.1 * lat);
        }
    }
    let global = GeoidGrid::new(-90.0, 0.0, 30.0, 30.0, n_lat, n_lon, gvals).unwrap();
    let expected_lon_rad = libm::atan2(libm::sin(1.0e308), libm::cos(1.0e308));
    assert_eq!(
        global
            .undulation_biquadratic_rad(0.0, 1.0e308)
            .unwrap()
            .to_bits(),
        global
            .undulation_biquadratic_rad(0.0, expected_lon_rad)
            .unwrap()
            .to_bits()
    );
    assert_eq!(
        global
            .undulation_ngs_intg_rad(0.0, 1.0e308)
            .unwrap()
            .to_bits(),
        global
            .undulation_ngs_intg_rad(0.0, expected_lon_rad)
            .unwrap()
            .to_bits()
    );
    assert_eq!(
        global.undulation_biquadratic_rad(1.0e308, 0.0),
        Err(GeoidLookupError::CoordinateOutsideGrid { field: "latitude" })
    );
    assert_eq!(
        global.undulation_ngs_intg_rad(1.0e308, 0.0),
        Err(GeoidLookupError::CoordinateOutsideGrid { field: "latitude" })
    );

    // Regional grid with huge finite longitude returns CoordinateOutsideGrid (not NonFiniteCoordinate).
    let prvi = GeoidGrid::from_ngs_bin(GEOID18_PRVI_LE_BIN).unwrap();
    assert_eq!(
        prvi.undulation_biquadratic_rad(18.25_f64.to_radians(), 1.0e308),
        Err(GeoidLookupError::CoordinateOutsideGrid { field: "longitude" })
    );
    assert_eq!(
        prvi.undulation_ngs_intg_rad(18.25_f64.to_radians(), 1.0e308),
        Err(GeoidLookupError::CoordinateOutsideGrid { field: "longitude" })
    );
}

#[test]
fn intg_seam_snap_and_finite_limit_f64_grids_never_spurious_fail() {
    // Global 360-degree grid with west = 0.0 and a no-data neighbor at (4, 1) while node (4, 0) is valid.
    // Querying lon = -1.0e-16 (where delta.rem_euclid(360.0) rounds to 360.0) must snap to node (4, 0)
    // identically to lon = 0.0 rather than missing the snap and failing with NoData.
    let mut spec = GeoidGridSpec::new(-90.0, 0.0, 22.5, 30.0, 9, 12);
    spec.unit = GeoidLengthUnit::Meters;
    let mut vals = vec![5.0_f64; 9 * 12];
    vals[4 * 12] = 12.5;
    vals[4 * 12 + 1] = -9999.0;
    let seam_grid = GeoidGrid::from_samples(&spec, &vals, Some(-9999.0)).unwrap();
    let lat4 = -90.0 + 4.0 * 22.5; // 0.0 deg
    assert_eq!(seam_grid.undulation_ngs_intg_deg(lat4, 0.0), Ok(12.5));
    assert_eq!(
        seam_grid
            .undulation_ngs_intg_deg(lat4, -1.0e-16)
            .unwrap()
            .to_bits(),
        12.5_f64.to_bits()
    );

    // Finite-value overflow recovery on finite f64 grids accepted by GeoidGrid::new:
    // 1. Outer bilinear path (2x2) with 1e40 (overflows f32) and f64::MAX.
    let g_e40 = GeoidGrid::new(0.0, 0.0, 1.0, 1.0, 2, 2, vec![1.0e40; 4]).unwrap();
    assert_eq!(
        g_e40.undulation_ngs_intg_deg(0.3, 0.4).unwrap().to_bits(),
        1.0e40_f64.to_bits()
    );
    assert_eq!(
        g_e40.undulation_ngs_intg_deg(1.0, 0.4).unwrap().to_bits(),
        1.0e40_f64.to_bits()
    );

    let g_max2 = GeoidGrid::new(0.0, 0.0, 1.0, 1.0, 2, 2, vec![f64::MAX; 4]).unwrap();
    assert_eq!(
        g_max2.undulation_ngs_intg_deg(0.3, 0.4).unwrap().to_bits(),
        f64::MAX.to_bits()
    );

    // 2. 4x4 and 6x6 spline paths with f64::MAX (where 2.0 * yy[k] in initsp overflows f64).
    let g_max4 = GeoidGrid::new(0.0, 0.0, 1.0, 1.0, 5, 5, vec![f64::MAX; 25]).unwrap();
    assert_eq!(
        g_max4.undulation_ngs_intg_deg(2.3, 2.4).unwrap().to_bits(),
        f64::MAX.to_bits()
    );
    let g_max6 = GeoidGrid::new(0.0, 0.0, 1.0, 1.0, 7, 7, vec![f64::MAX; 49]).unwrap();
    assert_eq!(
        g_max6.undulation_ngs_intg_deg(3.3, 3.4).unwrap().to_bits(),
        f64::MAX.to_bits()
    );

    // 3. Biquadratic path on extreme finite values where intermediate differences overflow f64.
    let g_bq_max = GeoidGrid::new(0.0, 0.0, 1.0, 1.0, 3, 3, vec![f64::MAX; 9]).unwrap();
    assert_eq!(
        g_bq_max
            .undulation_biquadratic_deg(1.2, 1.3)
            .unwrap()
            .to_bits(),
        f64::MAX.to_bits()
    );
    let alt_row = [-f64::MAX, f64::MAX, -f64::MAX];
    let g_bq_alt = GeoidGrid::new(0.0, 0.0, 1.0, 1.0, 3, 3, alt_row.repeat(3)).unwrap();
    assert_eq!(
        g_bq_alt
            .undulation_biquadratic_deg(1.0, 1.0)
            .unwrap()
            .to_bits(),
        f64::MAX.to_bits()
    );
}

#[test]
fn isg20_deg_accepts_spec_6_decimal_rounding_across_large_and_global_grids() {
    fn build_deg_isg(lat: (f64, f64, f64, usize), lon: (f64, f64, f64, usize)) -> String {
        let (lat_min, lat_max, dlat, nrows) = lat;
        let (lon_min, lon_max, dlon, ncols) = lon;
        let mut s = format!(
            "begin_of_head ================================================\n\
             model name     : DEG_ROUNDING_TEST\n\
             data format    : grid\n\
             data units     : meters\n\
             data ordering  : S-to-N, W-to-E\n\
             coord type     : geodetic\n\
             coord units    : deg\n\
             lat min        = {lat_min:11.6}\n\
             lat max        = {lat_max:11.6}\n\
             lon min        = {lon_min:11.6}\n\
             lon max        = {lon_max:11.6}\n\
             delta lat      = {dlat:11.6}\n\
             delta lon      = {dlon:11.6}\n\
             nrows          = {nrows:11}\n\
             ncols          = {ncols:11}\n\
             nodata         =  -9999.0000\n\
             ISG format     =         2.0\n\
             end_of_head ==================================================\n"
        );
        let row = vec!["1.0"; ncols].join(" ");
        for _ in 0..nrows {
            s.push_str(&row);
            s.push('\n');
        }
        s
    }

    // 1-arcmin (0.016667) spanning 20 deg (nrows = 1201) and 34 deg (nrows = 2041).
    let g1 = GeoidGrid::from_isg(
        build_deg_isg((30.0, 50.0, 0.016667, 1201), (-100.0, -99.0, 1.0, 2)).as_bytes(),
    )
    .expect("1-arcmin 20 deg grid must parse");
    assert_eq!(g1.n_lat(), 1201);
    assert!((g1.node_lat_max_deg() - 50.0).abs() <= 1.0e-12);
    assert!((g1.dlat_deg() - 1.0 / 60.0).abs() <= 1.0e-15);

    let g2 = GeoidGrid::from_isg(
        build_deg_isg((24.0, 58.0, 0.016667, 2041), (-100.0, -99.0, 1.0, 2)).as_bytes(),
    )
    .expect("1-arcmin 34 deg grid must parse");
    assert_eq!(g2.n_lat(), 2041);
    assert!((g2.node_lat_max_deg() - 58.0).abs() <= 1.0e-12);

    // 30-arcsec (0.008333) spanning 10 deg (nrows = 1201).
    let g3 = GeoidGrid::from_isg(
        build_deg_isg((40.0, 50.0, 0.008333, 1201), (-100.0, -99.0, 1.0, 2)).as_bytes(),
    )
    .expect("30-arcsec 10 deg grid must parse");
    assert_eq!(g3.n_lat(), 1201);
    assert!((g3.node_lat_max_deg() - 50.0).abs() <= 1.0e-12);
    assert!((g3.dlat_deg() - 1.0 / 120.0).abs() <= 1.0e-15);

    // Global [-90, 90] at 1-arcmin (0.016667, nrows = 10801).
    let g_lat_global = GeoidGrid::from_isg(
        build_deg_isg((-90.0, 90.0, 0.016667, 10801), (0.0, 360.0, 90.0, 5)).as_bytes(),
    )
    .expect("global 1-arcmin latitude grid must parse");
    assert_eq!(g_lat_global.n_lat(), 10801);
    assert!((g_lat_global.node_lat_min_deg() - (-90.0)).abs() <= 1.0e-12);
    assert!((g_lat_global.node_lat_max_deg() - 90.0).abs() <= 1.0e-12);

    // Global [0, 360] longitude at 1-arcmin (0.016667, ncols = 21601) wraps across 360 deg.
    let g_lon_global = GeoidGrid::from_isg(
        build_deg_isg((0.0, 1.0, 1.0, 2), (0.0, 360.0, 0.016667, 21601)).as_bytes(),
    )
    .expect("global 1-arcmin longitude grid must parse");
    assert!((g_lon_global.node_lon_max_deg() - 360.0).abs() <= 1.0e-12);
    assert_eq!(
        g_lon_global
            .undulation_checked_deg(0.5, -90.0, GeoidInterpolation::Bilinear)
            .unwrap()
            .to_bits(),
        1.0_f64.to_bits()
    );

    // Genuinely inconsistent nrows (off by 1: 1202 instead of 1201) is still rejected.
    let bad = build_deg_isg((30.0, 50.0, 0.016667, 1202), (-100.0, -99.0, 1.0, 2));
    assert!(matches!(
        GeoidGrid::from_isg(bad.as_bytes()),
        Err(GeoidError::Parse { .. })
    ));
}

#[test]
fn existing_egm_constructors_attach_reference_participating_in_partial_eq() {
    // Embedded egm96_grid() carries GeoidReference::egm96().
    let egm = egm96_grid();
    assert_eq!(egm.reference(), &GeoidReference::egm96());

    // A 2x2 EGM2008 raster window carries GeoidReference::egm2008(), so it
    // compares unequal to an untagged GeoidGrid::new and equal once tagged.
    let window =
        Egm2008RasterWindow::new(Egm2008GridSpacing::TwoPointFiveMinute, 10.0, 20.0, 2, 2).unwrap();
    let mut raster = Vec::new();
    let rec_len = 8_u32.to_be_bytes();
    // Row 0 in file = northmost row (lat 10 + dlat), Row 1 = southmost row (lat 10).
    for row in [[3.0_f32, 4.0], [1.0, 2.0]] {
        raster.extend_from_slice(&rec_len);
        for s in row {
            raster.extend_from_slice(&s.to_be_bytes());
        }
        raster.extend_from_slice(&rec_len);
    }
    let parsed = GeoidGrid::from_egm2008_raster_window(&raster, window).unwrap();
    assert_eq!(parsed.reference(), &GeoidReference::egm2008());
    let d = Egm2008GridSpacing::TwoPointFiveMinute.degrees();
    let untagged = GeoidGrid::new(10.0, 20.0, d, d, 2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    assert_ne!(parsed, untagged);
    assert_eq!(parsed, untagged.with_reference(GeoidReference::egm2008()));
}

#[test]
fn clamped_lookups_are_finite_at_every_finite_longitude() {
    let column = GeoidGrid::new(40.0, 10.0, 1.0, 1.0, 3, 1, vec![7.5; 3]).unwrap();
    let region = GeoidGrid::new(40.0, 10.0, 1.0, 1.0, 2, 3, vec![7.5; 6]).unwrap();
    for grid in [&column, &region] {
        for lon_rad in [3.0e306, 1.0e307, -1.0e308, f64::MAX, -f64::MAX] {
            let point = (41.0_f64.to_radians(), lon_rad);
            assert_eq!(grid.undulation_rad(point.0, point.1), 7.5, "{lon_rad:e}");
            assert_eq!(grid.undulations_rad(&[point]), [7.5], "{lon_rad:e}");
            assert_eq!(
                grid.orthometric_height_rad(100.0, point.0, point.1),
                92.5,
                "{lon_rad:e}"
            );
            assert_eq!(
                grid.ellipsoidal_height_rad(100.0, point.0, point.1),
                107.5,
                "{lon_rad:e}"
            );
        }
    }
}

#[test]
fn longitudes_beyond_a_turn_of_spacing_read_their_own_meridian() {
    // Each binary64 longitude in radians with its exact value modulo a turn, in
    // degrees, from pi to 700 digits.
    let radians = [
        (36_028_797_018_963_968.0, -127.619_828_555_754_7),
        (1.0e17, -152.320_184_518_589_48),
        (-3.0e20, 120.553_555_768_448_9),
        (1.0e300, -125.126_676_336_673_68),
        (3.0e306, -153.731_133_323_066_06),
        (1.0e307, -67.092_925_107_314_94),
        (-1.0e308, -153.038_191_018_134_8),
        (1.0e308, 153.038_191_018_134_8),
        (f64::MAX, 179.715_699_765_811_1),
    ];
    let degrees = [(1.0e19, -80.0), (-1.0e25, -64.0), (1.0e300, 0.0)];
    let node = |lon_deg: f64| 10.0 * libm::sin(lon_deg.to_radians());
    let grid = |west: f64, n_lon: usize| {
        let row: Vec<f64> = (0..n_lon).map(|j| node(west + 10.0 * j as f64)).collect();
        GeoidGrid::new(40.0, west, 10.0, 10.0, 2, n_lon, row.repeat(2)).unwrap()
    };
    let lat_deg = 45.0;
    let lat_rad = lat_deg * PROJ_DEG_TO_RAD;
    // Columns that wrap by a turn, a repeated last column in two layouts, and a
    // regional crop.
    for grid in [
        grid(-180.0, 36),
        grid(0.0, 37),
        grid(-180.0, 37),
        grid(-160.0, 20),
    ] {
        for (lon, reduced_deg) in radians {
            let expected = grid.undulation_deg(lat_deg, reduced_deg);
            for value in [
                grid.undulation_rad(lat_rad, lon),
                grid.undulations_rad(&[(lat_rad, lon)])[0],
                -grid.orthometric_height_rad(0.0, lat_rad, lon),
                grid.ellipsoidal_height_rad(0.0, lat_rad, lon),
                grid.prepare_proj_lookup()
                    .ellipsoidal_height_rad(0.0, lat_rad, lon),
            ] {
                assert!((value - expected).abs() < 1.0e-10, "{lon:e}: {value}");
            }
        }
        for (lon, reduced_deg) in degrees {
            let expected = grid.undulation_deg(lat_deg, reduced_deg);
            for value in [
                grid.undulation_deg(lat_deg, lon),
                -grid.orthometric_height_deg(0.0, lat_deg, lon),
                grid.ellipsoidal_height_deg(0.0, lat_deg, lon),
            ] {
                assert!((value - expected).abs() < 1.0e-10, "{lon:e}: {value}");
            }
        }
    }

    let global = grid(0.0, 37);
    for method in [
        GeoidInterpolation::Bilinear,
        GeoidInterpolation::BilinearProjFused,
        GeoidInterpolation::NgsIntgSpline,
    ] {
        for (lon, reduced_deg) in radians {
            let value = global.undulation_checked_rad(lat_rad, lon, method).unwrap();
            let expected = global
                .undulation_checked_deg(lat_deg, reduced_deg, method)
                .unwrap();
            assert!((value - expected).abs() < 1.0e-9, "{method:?} {lon:e}");
        }
    }
}
