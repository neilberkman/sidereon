use std::fs;
use std::path::PathBuf;

use serde_json::Value;
use sidereon_core::astro::frames::transforms::FrameTransformError;
use sidereon_core::astro::frames::PolarMotionSeriesEarthOrientationProvider;
use sidereon_core::astro::time::eop::MissingFieldPolicy;
use sidereon_core::astro::time::{tdb_minus_tt_seconds, Instant, JulianDateSplit, TimeScale};
use sidereon_core::igs_erp::{
    lunisolar_fundamental_arguments, zonal_tide_ut1r_correction, zonal_tide_ut1s_correction,
    ErpError, ErpEvalOptions, ErpLodConvention, ErpNutationOffset, ErpOutOfRangePolicy,
    ErpUt1Convention, ErpZonalTidePolicy, IgsErpFile, IGS_ERP_ARCSEC_TO_RAD,
};

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/igs_erp")
        .join(name)
}

fn read_fixture(name: &str) -> String {
    fs::read_to_string(fixture_path(name)).unwrap()
}

fn parse_hex_bits(hex: &str) -> u64 {
    u64::from_str_radix(hex, 16).unwrap()
}

fn gpst_from_week_tow(week: u32, tow_s: f64) -> Instant {
    const GPS_ORIGIN_TO_J2000_S: i128 = 630_763_200;
    let whole_tow = tow_s.floor() as i128;
    let frac_tow = tow_s - whole_tow as f64;
    let whole_j2000_s = i128::from(week) * 604_800 - GPS_ORIGIN_TO_J2000_S + whole_tow;
    let nanos = whole_j2000_s * 1_000_000_000 + (frac_tow * 1.0e9).round() as i128;
    Instant::from_nanos(TimeScale::Gpst, nanos)
}

#[test]
fn iers_rg_zont2_and_fundarg_oracle_match_bit_for_bit() {
    let oracle_text = read_fixture("iers_rg_zont2_oracle.json");
    let oracle: Value = serde_json::from_str(&oracle_text).unwrap();
    let cases = oracle["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 12);

    for (idx, case) in cases.iter().enumerate() {
        let t_jc = f64::from_bits(parse_hex_bits(case["t_jc_bits"].as_str().unwrap()));

        let expected_fundarg: Vec<u64> = case["fundarg_rad_bits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| parse_hex_bits(v.as_str().unwrap()))
            .collect();
        let got_fundarg = lunisolar_fundamental_arguments(t_jc).unwrap();
        for (k, (&got, &expected)) in got_fundarg.iter().zip(expected_fundarg.iter()).enumerate() {
            assert_eq!(got.to_bits(), expected, "case {idx}: fundarg[{k}] mismatch");
        }

        let expected_41: Vec<u64> = case["ut1r_41_bits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| parse_hex_bits(v.as_str().unwrap()))
            .collect();
        let got_41 = zonal_tide_ut1r_correction(t_jc).unwrap();
        assert_eq!(
            got_41.dut1_s.to_bits(),
            expected_41[0],
            "case {idx}: ut1r_41 dut1_s mismatch"
        );
        assert_eq!(
            got_41.dlod_s_d.to_bits(),
            expected_41[1],
            "case {idx}: ut1r_41 dlod_s_d mismatch"
        );
        assert_eq!(
            got_41.domega_rad_s.to_bits(),
            expected_41[2],
            "case {idx}: ut1r_41 domega_rad_s mismatch"
        );

        let expected_62: Vec<u64> = case["ut1s_62_bits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| parse_hex_bits(v.as_str().unwrap()))
            .collect();
        let got_62 = zonal_tide_ut1s_correction(t_jc).unwrap();
        assert_eq!(
            got_62.dut1_s.to_bits(),
            expected_62[0],
            "case {idx}: ut1s_62 dut1_s mismatch"
        );
        assert_eq!(
            got_62.dlod_s_d.to_bits(),
            expected_62[1],
            "case {idx}: ut1s_62 dlod_s_d mismatch"
        );
        assert_eq!(
            got_62.domega_rad_s.to_bits(),
            expected_62[2],
            "case {idx}: ut1s_62 domega_rad_s mismatch"
        );
    }
}

#[test]
fn rtklib_readerp_and_geterp_oracle_match_bit_for_bit() {
    let oracle_text = read_fixture("rtklib_erp_oracle.json");
    let oracle: Value = serde_json::from_str(&oracle_text).unwrap();
    let files = oracle["files"].as_array().unwrap();
    assert_eq!(files.len(), 5);

    let rtklib_opts = ErpEvalOptions::rtklib_compatible();

    for file_case in files {
        let fixture = file_case["fixture"].as_str().unwrap();
        let erp = IgsErpFile::parse_bytes(&fs::read(fixture_path(fixture)).unwrap()).unwrap();
        let expected_records = file_case["records"].as_array().unwrap();
        assert_eq!(erp.records.len(), expected_records.len(), "{fixture}");

        for (i, exp) in expected_records.iter().enumerate() {
            let rec = &erp.records[i];
            assert_eq!(
                rec.mjd_utc.to_bits(),
                parse_hex_bits(exp["mjd_bits"].as_str().unwrap()),
                "{fixture} record {i}: mjd"
            );
            assert_eq!(
                rec.xp_rad.to_bits(),
                parse_hex_bits(exp["xp_rad_bits"].as_str().unwrap()),
                "{fixture} record {i}: xp"
            );
            assert_eq!(
                rec.yp_rad.to_bits(),
                parse_hex_bits(exp["yp_rad_bits"].as_str().unwrap()),
                "{fixture} record {i}: yp"
            );
            assert_eq!(
                rec.xpr_rad_d.unwrap().to_bits(),
                parse_hex_bits(exp["xpr_rad_d_bits"].as_str().unwrap()),
                "{fixture} record {i}: xpr"
            );
            assert_eq!(
                rec.ypr_rad_d.unwrap().to_bits(),
                parse_hex_bits(exp["ypr_rad_d_bits"].as_str().unwrap()),
                "{fixture} record {i}: ypr"
            );

            // Evaluate directly at record MJD to check UT1-UTC (converting UT1-TAI on GFZ) and LOD.
            let at_rec = erp.evaluate_at_utc_mjd(rec.mjd_utc, rtklib_opts).unwrap();
            assert_eq!(
                at_rec.ut1_minus_utc_s.to_bits(),
                parse_hex_bits(exp["ut1_utc_s_bits"].as_str().unwrap()),
                "{fixture} record {i}: ut1_utc"
            );
            assert_eq!(
                at_rec.lod_s_d.to_bits(),
                parse_hex_bits(exp["lod_s_d_bits"].as_str().unwrap()),
                "{fixture} record {i}: lod"
            );
        }

        for (q_idx, query) in file_case["queries"].as_array().unwrap().iter().enumerate() {
            let week = query["gpst_week"].as_u64().unwrap() as u32;
            let tow_s = f64::from_bits(parse_hex_bits(query["gpst_tow_s_bits"].as_str().unwrap()));
            let epoch = gpst_from_week_tow(week, tow_s);
            let got = erp.evaluate_with_options(epoch, rtklib_opts).unwrap();
            let exp = query["erpv_bits"].as_array().unwrap();

            assert_eq!(
                got.xp_rad.to_bits(),
                parse_hex_bits(exp[0].as_str().unwrap()),
                "{fixture} query {q_idx}: xp"
            );
            assert_eq!(
                got.yp_rad.to_bits(),
                parse_hex_bits(exp[1].as_str().unwrap()),
                "{fixture} query {q_idx}: yp"
            );
            assert_eq!(
                got.ut1_minus_utc_s.to_bits(),
                parse_hex_bits(exp[2].as_str().unwrap()),
                "{fixture} query {q_idx}: ut1_utc"
            );
            assert_eq!(
                got.lod_s_d.to_bits(),
                parse_hex_bits(exp[3].as_str().unwrap()),
                "{fixture} query {q_idx}: lod"
            );
        }
    }
}

#[test]
fn regularized_ut1r_lodr_is_refused_by_default_and_restores_to_igs_week_1000() {
    let regularized = IgsErpFile::parse(&read_fixture("made_up_ut1r_10007.erp")).unwrap();
    let igs = IgsErpFile::parse(&read_fixture("igs10007.erp")).unwrap();

    assert_eq!(
        regularized.header.ut1_convention,
        ErpUt1Convention::Ut1rMinusUtc
    );
    assert_eq!(regularized.header.lod_convention, ErpLodConvention::LodR);
    assert!(regularized.has_zonal_tides_removed());
    assert!(!igs.has_zonal_tides_removed());

    // Correlations parsed as unscaled floats, YUTCor too, which the header does not name.
    let c0 = regularized.records[0].correlations.unwrap();
    assert!((c0.xy - 0.125).abs() < 1e-12);
    assert!((c0.x_ut1 - (-0.25)).abs() < 1e-12);
    assert!((c0.y_ut1.unwrap() - 0.375).abs() < 1e-12);

    // Default evaluation and provider conversion MUST refuse regularized UT1R/LODR.
    let epoch = Instant::from_utc_civil(1999, 3, 7, 12, 0, 0.0).unwrap();
    assert!(matches!(
        regularized.evaluate(epoch),
        Err(ErpError::ZonalTidesRemoved {
            ut1: ErpUt1Convention::Ut1rMinusUtc,
            lod: ErpLodConvention::LodR,
        })
    ));
    assert!(matches!(
        regularized.to_iers2010_eop_samples(ErpZonalTidePolicy::RefuseRegularized),
        Err(ErpError::ZonalTidesRemoved { .. })
    ));
    assert!(matches!(
        regularized.to_iers2010_provider(ErpZonalTidePolicy::RefuseRegularized),
        Err(ErpError::ZonalTidesRemoved { .. })
    ));

    // Restoring the 41 terms of the IERS 2010 zonal tides gives UT1 and LOD of igs10007.erp,
    // from which the file was made, to the rounding of its last digit (0.1 us); LODR is up
    // to 366 us/d from LOD.
    let raw_max_lod_diff = regularized
        .records
        .iter()
        .zip(igs.records.iter())
        .map(|(regularized, r_igs)| (regularized.lod_s_d - r_igs.lod_s_d).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        raw_max_lod_diff > 3.5e-4,
        "expected unrestored LODR vs IGS LOD max diff > 350 us/d, got {raw_max_lod_diff}"
    );

    let restored = regularized.restore_zonal_tides().unwrap();
    assert_eq!(
        restored.header.ut1_convention,
        ErpUt1Convention::Ut1MinusUtc
    );
    assert_eq!(restored.header.lod_convention, ErpLodConvention::Lod);
    assert!(!restored.has_zonal_tides_removed());

    for (regularized, r_igs) in restored.records.iter().zip(igs.records.iter()) {
        assert_eq!(regularized.mjd_utc.to_bits(), r_igs.mjd_utc.to_bits());
        let lod_diff_s_d = (regularized.lod_s_d - r_igs.lod_s_d).abs();
        assert!(
            lod_diff_s_d < 5.1e-8,
            "MJD {}: restored LOD ({}) vs IGS LOD ({}) diff = {lod_diff_s_d} s/d",
            regularized.mjd_utc,
            regularized.lod_s_d,
            r_igs.lod_s_d
        );
        let ut1_diff_s = (regularized.ut1_s - r_igs.ut1_s).abs();
        assert!(
            ut1_diff_s < 5.1e-8,
            "MJD {}: restored UT1 is off by {ut1_diff_s} s",
            regularized.mjd_utc
        );
    }

    // Inline RestoreIers2010 policy yields identical values to restore_zonal_tides().
    let opts = ErpEvalOptions::new().with_zonal_tide_policy(ErpZonalTidePolicy::RestoreIers2010);
    let eval_inline = regularized.evaluate_with_options(epoch, opts).unwrap();
    let eval_restored = restored.evaluate(epoch).unwrap();
    assert!(eval_inline.zonal_tides_restored);
    assert!(!eval_restored.zonal_tides_restored);
    assert_eq!(
        eval_inline.ut1_minus_utc_s.to_bits(),
        eval_restored.ut1_minus_utc_s.to_bits()
    );
    assert_eq!(
        eval_inline.lod_s_d.to_bits(),
        eval_restored.lod_s_d.to_bits()
    );

    // Restored provider constructs and evaluates GCRF <-> ITRF cleanly.
    let provider = regularized
        .to_iers2010_provider_with_policy(
            ErpZonalTidePolicy::RestoreIers2010,
            MissingFieldPolicy::Zero,
        )
        .unwrap();
    let orient = provider.orientation_at_utc_mjd(51247, 43_200.0).unwrap();
    assert!(orient.gcrf_to_itrf_matrix()[0][0].is_finite());
}

#[test]
fn real_2024_analysis_centers_parse_metadata_and_agree_across_utc_and_tai() {
    let igs = IgsErpFile::parse(&read_fixture("IGS0OPSFIN_20240350000_07D_01D_ERP.ERP")).unwrap();
    let gfz = IgsErpFile::parse(&read_fixture("GFZ0OPSFIN_20240350000_07D_01D_ERP.ERP")).unwrap();
    let cod = IgsErpFile::parse(&read_fixture("COD0OPSFIN_20240350000_01D_01D_ERP.ERP")).unwrap();
    let esa = IgsErpFile::parse(&read_fixture("ESA0OPSFIN_20240350000_07D_01D_ERP.ERP")).unwrap();

    assert_eq!(igs.header.ut1_convention, ErpUt1Convention::Ut1MinusUtc);
    assert_eq!(gfz.header.ut1_convention, ErpUt1Convention::Ut1MinusTai);
    assert_eq!(cod.header.ut1_convention, ErpUt1Convention::Ut1MinusUtc);
    assert_eq!(esa.header.ut1_convention, ErpUt1Convention::Ut1MinusUtc);

    // CODE carries E-2 correlations and DPSI/DEPS with sigmas.
    let cod_corr = cod.records[0].correlations.unwrap();
    assert!((cod_corr.xy - 0.02).abs() < 1e-12);
    assert!((cod_corr.x_ut1 - (-0.12)).abs() < 1e-12);
    assert!((cod_corr.y_ut1.unwrap() - 0.10).abs() < 1e-12);
    assert!(matches!(
        cod.records[0].nutation,
        Some(ErpNutationOffset::DpsiDeps {
            dpsi_sigma_rad: Some(_),
            deps_sigma_rad: Some(_),
            ..
        })
    ));

    // GFZ UT1-TAI converted to UT1-UTC agrees with IGS, CODE, and ESA at MJD 60345.50.
    let query_mjd = 60345.50;
    let opts = ErpEvalOptions::new();
    let v_igs = igs.evaluate_at_utc_mjd(query_mjd, opts).unwrap();
    let v_gfz = gfz.evaluate_at_utc_mjd(query_mjd, opts).unwrap();
    let v_cod = cod.evaluate_at_utc_mjd(query_mjd, opts).unwrap();
    let v_esa = esa.evaluate_at_utc_mjd(query_mjd, opts).unwrap();

    assert!((v_gfz.ut1_minus_utc_s - v_igs.ut1_minus_utc_s).abs() < 5.0e-5);
    assert!((v_cod.ut1_minus_utc_s - v_igs.ut1_minus_utc_s).abs() < 5.0e-5);
    assert!((v_esa.ut1_minus_utc_s - v_igs.ut1_minus_utc_s).abs() < 5.0e-5);
    assert!((v_gfz.ut1_minus_tai_s - (-36.9967491)).abs() < 1e-12);

    // Provider conversion on IGS (noon records -> 6 midnight samples) and CODE (exact midnights).
    let igs_samples = igs
        .to_iers2010_eop_samples(ErpZonalTidePolicy::RefuseRegularized)
        .unwrap();
    assert_eq!(igs_samples.len(), 6);
    assert_eq!(igs_samples[0].mjd_utc, 60345);
    assert_eq!(igs_samples[5].mjd_utc, 60350);
    // The file has no dX/dY columns.
    assert!(igs_samples
        .iter()
        .all(|sample| sample.celestial_pole_offsets().is_none()));

    let cod_samples = cod
        .to_iers2010_eop_samples(ErpZonalTidePolicy::RefuseRegularized)
        .unwrap();
    assert_eq!(cod_samples.len(), 4);
    assert_eq!(cod_samples[0].mjd_utc, 60343);
    assert_eq!(cod_samples[3].mjd_utc, 60346);
    // IAU 1980 dpsi/deps is never silently copied into IAU 2006 dX/dY.
    assert!(cod_samples
        .iter()
        .all(|sample| sample.celestial_pole_offsets().is_none()));

    // The provider needs the offsets, unless zeros are stated for them.
    assert!(matches!(
        igs.to_iers2010_provider(ErpZonalTidePolicy::RefuseRegularized)
            .unwrap()
            .orientation_at_utc_mjd(60347, 21_600.0),
        Err(FrameTransformError::InvalidInput {
            field: "dx_arcsec, dy_arcsec",
            ..
        })
    ));
    let provider = igs
        .to_iers2010_provider_with_policy(
            ErpZonalTidePolicy::RefuseRegularized,
            MissingFieldPolicy::Zero,
        )
        .unwrap();
    let orient = provider.orientation_at_utc_mjd(60347, 21_600.0).unwrap();
    let m = orient.gcrf_to_itrf_matrix();
    let row0_norm = (m[0][0] * m[0][0] + m[0][1] * m[0][1] + m[0][2] * m[0][2]).sqrt();
    assert!((row0_norm - 1.0).abs() < 1e-14);

    // Polar-motion series provider conversion preserves every record epoch.
    let pm_samples = igs.to_polar_motion_samples().unwrap();
    assert_eq!(pm_samples.len(), igs.records.len());
    let pm_provider = PolarMotionSeriesEarthOrientationProvider::new(pm_samples).unwrap();
    let mid_tdb = (60347.5 - 51544.5) * 86_400.0 + 69.184;
    let pm = pm_provider.polar_motion_at_tdb_seconds(mid_tdb).unwrap();
    assert!((pm.xp_rad - igs.records[3].xp_rad).abs() < 1e-10);
}

#[test]
fn leap_second_interpolation_unwraps_cleanly_and_dx_dy_propagates() {
    // Span across the 2017-01-01 00:00:00 UTC leap second (MJD 57754.0, TAI-UTC 36 -> 37).
    // UT1-TAI stays constant at -36.5900000 s across both days (LOD = 0).
    let text = "\
version 2
  MJD       Xpole    Ypole   UT1-UTC    LOD   Xsig   Ysig   UTsig LODsig  Nr Nf Nt     Xrt    Yrt  Xrtsig Yrtsig     dX     dY
               10**-6\"        .1us    .1us/d    10**-6\"     .1us  .1us/d                10**-6\"/d    10**-6\"/d        10**-6\"
57753.50    50000   200000  -5900000      0      5      5      10     10   0  0  0       0      0       5      5    120    -80
57754.50    50000   200000   4100000      0      5      5      10     10   0  0  0       0      0       5      5    140    -60
";
    let erp = IgsErpFile::parse(text).unwrap();
    let opts = ErpEvalOptions::new();

    // Before midnight (MJD 57753.75, TAI-UTC = 36): UT1-UTC must remain -0.59 s, not -0.34 s!
    let before = erp.evaluate_at_utc_mjd(57753.75, opts).unwrap();
    assert!((before.ut1_minus_utc_s - (-0.59)).abs() < 1e-12);
    assert!((before.ut1_minus_tai_s - (-36.59)).abs() < 1e-12);

    // After midnight (MJD 57754.25, TAI-UTC = 37): UT1-UTC must be +0.41 s!
    let after = erp.evaluate_at_utc_mjd(57754.25, opts).unwrap();
    assert!((after.ut1_minus_utc_s - 0.41).abs() < 1e-12);
    assert!((after.ut1_minus_tai_s - (-36.59)).abs() < 1e-12);

    // Explicit dX/dY columns populate Iers2010EopSample.dx_arcsec / dy_arcsec at MJD 57754.
    let samples = erp
        .to_iers2010_eop_samples(ErpZonalTidePolicy::RefuseRegularized)
        .unwrap();
    assert_eq!(samples.len(), 1);
    assert_eq!(samples[0].mjd_utc, 57754);
    assert!((samples[0].dx_arcsec - 130.0e-6).abs() < 1e-12);
    assert!((samples[0].dy_arcsec - (-70.0e-6)).abs() < 1e-12);
}

#[test]
fn days_next_to_a_record_without_dx_dy_follow_the_stated_policy() {
    let text = "\
version 2
  MJD Xpole Ypole UT1-UTC LOD Xsig Ysig UTsig LODsig Nr Nf Nt Xrt Yrt Xrtsig Yrtsig dX dY
51244.00 0 0 0 0 5 5 10 10 0 0 0 0 0 5 5 120 -80
51245.00 0 0 0 0 5 5 10 10 0 0 0 0 0 5 5 140 -60
51246.00 0 0 0 0 5 5 10 10 0 0 0 0 0 5 5 160 -40
51246.50 0 0 0 0 5 5 10 10 0 0 0 0 0 5 5 170 -30
51247.50 0 0 0 0 5 5 10 10 0 0 0 0 0 5 5 190 -10
";
    let mut erp = IgsErpFile::parse(text).unwrap();
    erp.records[2].nutation = None;
    let policy = ErpZonalTidePolicy::RefuseRegularized;
    let days = |missing| {
        erp.to_iers2010_eop_samples_with_policy(policy, missing)
            .unwrap()
    };
    // A midnight on a record depends on that record alone.
    let kept = days(MissingFieldPolicy::Keep);
    let present: Vec<_> = kept
        .iter()
        .map(|day| (day.mjd_utc, day.celestial_pole_offsets().is_some()))
        .collect();
    assert_eq!(
        present,
        [(51244, true), (51245, true), (51246, false), (51247, true)]
    );
    let zeros = days(MissingFieldPolicy::Zero);
    assert_eq!([zeros[2].dx_arcsec, zeros[2].dy_arcsec], [0.0; 2]);
    let skipped = days(MissingFieldPolicy::SkipRow);
    let left: Vec<_> = skipped.iter().map(|day| day.mjd_utc).collect();
    assert_eq!(left, [51244, 51245, 51247]);
    for other in [&zeros, &skipped] {
        assert_eq!(other[1], kept[1]);
        assert_eq!(other.last(), kept.last());
    }
    let by_default = erp.to_iers2010_eop_samples(policy).unwrap();
    assert!(by_default[2].celestial_pole_offsets().is_none());

    // Between two records, both must have the offsets.
    erp.records[2].mjd_utc = 51245.5;
    let days = erp.to_iers2010_eop_samples(policy).unwrap();
    assert!(days[2].celestial_pole_offsets().is_none());
}

#[test]
fn strict_error_handling_for_versions_conventions_and_coverage() {
    // Version 1 rejected.
    assert!(matches!(
        IgsErpFile::parse("version 1\n"),
        Err(ErpError::UnsupportedVersion { .. })
    ));

    // Missing version header rejected.
    assert!(matches!(
        IgsErpFile::parse("MJD Xpole Ypole UT1-UTC LOD\n60344.50 1 2 3 4\n"),
        Err(ErpError::UnsupportedVersion { .. })
    ));

    // Ambiguous UT1 column header rejected.
    let ambiguous = "\
version 2
  MJD Xpole Ypole UT1 LOD
60344.50 56729 225125 31770 -29
";
    assert!(matches!(
        IgsErpFile::parse(ambiguous),
        Err(ErpError::InvalidHeader { .. })
    ));

    // Concatenated file silently mixing UT1-UTC and UT1R-UTC rejected.
    let mixed = "\
version 2
  MJD Xpole Ypole UT1-UTC LOD
60344.50 56729 225125 31770 -29
version 2
  MJD Xpole Ypole UT1R-UTC LODR
60345.50 54781 226968 32637 -1523
";
    assert!(matches!(
        IgsErpFile::parse(mixed),
        Err(ErpError::MixedConventions { .. })
    ));

    // Non-monotonic MJDs rejected.
    let unsorted = "\
version 2
  MJD Xpole Ypole UT1-UTC LOD
60345.50 54781 226968 32637 -1523
60344.50 56729 225125 31770 -29
";
    assert!(matches!(
        IgsErpFile::parse(unsorted),
        Err(ErpError::MalformedLine { .. })
    ));

    // Strict out-of-coverage rejected; ExtrapolateRtklib succeeds with extrapolated=true.
    let igs = IgsErpFile::parse(&read_fixture("IGS0OPSFIN_20240350000_07D_01D_ERP.ERP")).unwrap();
    assert!(matches!(
        igs.evaluate_at_utc_mjd(60344.0, ErpEvalOptions::new()),
        Err(ErpError::OutOfCoverage { .. })
    ));
    let extrap = igs
        .evaluate_at_utc_mjd(
            60344.0,
            ErpEvalOptions::new().with_out_of_range_policy(ErpOutOfRangePolicy::ExtrapolateRtklib),
        )
        .unwrap();
    assert!(extrap.extrapolated);

    // Non-finite inputs rejected.
    assert!(matches!(
        lunisolar_fundamental_arguments(f64::NAN),
        Err(ErpError::InvalidInput { field: "t_jc", .. })
    ));
    assert!(matches!(
        zonal_tide_ut1r_correction(f64::INFINITY),
        Err(ErpError::InvalidInput { field: "t_jc", .. })
    ));
    assert!(matches!(
        igs.evaluate_at_utc_mjd(f64::NAN, ErpEvalOptions::new()),
        Err(ErpError::InvalidInput {
            field: "mjd_utc",
            ..
        })
    ));
    assert!(matches!(
        IgsErpFile::parse_bytes(&[0xFF, 0xFE]),
        Err(ErpError::InvalidUtf8)
    ));
}

#[test]
fn zonal_tides_reject_large_finite_t_jc_and_mjd_overflow() {
    assert!(matches!(
        lunisolar_fundamental_arguments(1.0e78),
        Err(ErpError::InvalidInput { field: "t_jc", .. })
    ));
    assert!(matches!(
        lunisolar_fundamental_arguments(-1.0e78),
        Err(ErpError::InvalidInput { field: "t_jc", .. })
    ));
    assert!(matches!(
        zonal_tide_ut1r_correction(1.0e78),
        Err(ErpError::InvalidInput { field: "t_jc", .. })
    ));
    assert!(matches!(
        zonal_tide_ut1s_correction(1.0e78),
        Err(ErpError::InvalidInput { field: "t_jc", .. })
    ));

    let large_mjd = "\
version 2
  MJD Xpole Ypole UT1R-UTC LODR
1e83 0 0 0 0
";
    let erp = IgsErpFile::parse(large_mjd).unwrap();
    assert!(matches!(
        erp.restore_zonal_tides(),
        Err(ErpError::InvalidInput { .. })
    ));
    let restore_opts =
        ErpEvalOptions::new().with_zonal_tide_policy(ErpZonalTidePolicy::RestoreIers2010);
    assert!(matches!(
        erp.evaluate_at_utc_mjd(1.0e83, restore_opts),
        Err(ErpError::InvalidInput { .. })
    ));
}

#[test]
fn extreme_mjd_interpolation_extrapolation_and_eop_sample_span() {
    let wide = "\
version 2
  MJD Xpole Ypole UT1-UTC LOD Xsig Ysig UTsig LODsig Nr Nf Nt Xrt Yrt Xrtsig Yrtsig
-1e308 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
1e308 100000 200000 1000000 0 0 0 0 0 0 0 0 0 0 0 0
";
    let erp = IgsErpFile::parse(wide).unwrap();
    let strict = ErpEvalOptions::new();

    let mid = erp.evaluate_at_utc_mjd(0.0, strict).unwrap();
    let expected_mid_xp = (50_000.0 * 1.0e-6) * IGS_ERP_ARCSEC_TO_RAD;
    assert!(mid.xp_rad.is_finite());
    assert!(
        (mid.xp_rad - expected_mid_xp).abs() < 1.0e-18,
        "expected midpoint xp {expected_mid_xp}, got {}",
        mid.xp_rad
    );

    let hi = erp.evaluate_at_utc_mjd(0.9e308, strict).unwrap();
    let expected_hi_xp = (95_000.0 * 1.0e-6) * IGS_ERP_ARCSEC_TO_RAD;
    assert!(hi.xp_rad.is_finite());
    assert!(hi.yp_rad.is_finite());
    assert!(hi.ut1_minus_utc_s.is_finite());
    assert!(
        (hi.xp_rad - expected_hi_xp).abs() < 1.0e-18,
        "expected 0.95 xp {expected_hi_xp}, got {}",
        hi.xp_rad
    );

    // Extrapolation across overflowing day span with zero rates stays finite (no 0 * inf = NaN).
    let zero_rate = "\
version 2
  MJD Xpole Ypole UT1-UTC LOD Xsig Ysig UTsig LODsig Nr Nf Nt Xrt Yrt Xrtsig Yrtsig
-1e308 1000 2000 3000 0 0 0 0 0 0 0 0 0 0 0 0
";
    let erp_zero = IgsErpFile::parse(zero_rate).unwrap();
    let extrap = erp_zero
        .evaluate_at_utc_mjd(1.0e308, ErpEvalOptions::rtklib_compatible())
        .unwrap();
    assert!(extrap.xp_rad.is_finite());
    assert!(extrap.yp_rad.is_finite());
    assert!(extrap.ut1_minus_utc_s.is_finite());
    assert_eq!(
        extrap.xp_rad.to_bits(),
        erp_zero.records[0].xp_rad.to_bits()
    );

    // Extrapolation whose rate * day overflows must return Err, never Ok(±inf).
    let big_rate = "\
version 2
  MJD Xpole Ypole UT1-UTC LOD Xsig Ysig UTsig LODsig Nr Nf Nt Xrt Yrt Xrtsig Yrtsig
0.0 0 0 0 1e20 0 0 0 0 0 0 0 1e20 0 0 0
";
    let erp_big = IgsErpFile::parse(big_rate).unwrap();
    assert!(matches!(
        erp_big.evaluate_at_utc_mjd(1.0e308, ErpEvalOptions::rtklib_compatible()),
        Err(ErpError::InvalidInput { .. })
    ));

    // Extreme MJD spans in to_iers2010_eop_samples must fail cleanly without panic or OOM.
    let huge_span_20 = "\
version 2
  MJD Xpole Ypole UT1-UTC LOD
-1e20 0 0 0 0
1e20 0 0 0 0
";
    let erp_20 = IgsErpFile::parse(huge_span_20).unwrap();
    assert!(matches!(
        erp_20.to_iers2010_eop_samples(ErpZonalTidePolicy::RefuseRegularized),
        Err(ErpError::InvalidInput { .. })
    ));

    let huge_span_10 = "\
version 2
  MJD Xpole Ypole UT1-UTC LOD
-1e10 0 0 0 0
1e10 0 0 0 0
";
    let erp_10 = IgsErpFile::parse(huge_span_10).unwrap();
    assert!(matches!(
        erp_10.to_iers2010_eop_samples(ErpZonalTidePolicy::RefuseRegularized),
        Err(ErpError::InvalidInput { .. })
    ));

    let huge_i32_span = "\
version 2
  MJD Xpole Ypole UT1-UTC LOD
0.0 0 0 0 0
2000000000.0 0 0 0 0
";
    let erp_i32 = IgsErpFile::parse(huge_i32_span).unwrap();
    assert!(matches!(
        erp_i32.to_iers2010_eop_samples(ErpZonalTidePolicy::RefuseRegularized),
        Err(ErpError::InvalidInput { .. })
    ));
}

#[test]
fn coordinate_time_scales_just_before_j2000_evaluate_cleanly() {
    let text = "\
version 2
  MJD Xpole Ypole UT1-UTC LOD
51544.00 40000 310000 3550000 10000
51545.00 41000 311000 3540000 10000
";
    let erp = IgsErpFile::parse(text).unwrap();

    // Epochs immediately before J2000 in TDB, TCG, TCB, and before J2000 TT / TAI.
    let epochs = [
        Instant::from_julian_date(
            TimeScale::Tdb,
            JulianDateSplit {
                jd_whole: 2_451_545.0,
                fraction: -1.0e-15 / 86_400.0,
            },
        ),
        Instant::from_julian_date(
            TimeScale::Tcg,
            JulianDateSplit {
                jd_whole: 2_451_545.0,
                fraction: -1.0e-15 / 86_400.0,
            },
        ),
        Instant::from_julian_date(
            TimeScale::Tcb,
            JulianDateSplit {
                jd_whole: 2_451_545.0,
                fraction: -1.0e-15 / 86_400.0,
            },
        ),
        Instant::from_julian_date(
            TimeScale::Tdb,
            JulianDateSplit {
                jd_whole: 2_451_545.0,
                fraction: (tdb_minus_tt_seconds(0.0) - 1.0e-17) / 86_400.0,
            },
        ),
        Instant::from_julian_date(
            TimeScale::Tdb,
            JulianDateSplit {
                jd_whole: 2_451_545.0,
                fraction: (32.184 + tdb_minus_tt_seconds(32.184) - 1.0e-17) / 86_400.0,
            },
        ),
    ];

    for (idx, epoch) in epochs.into_iter().enumerate() {
        let val = erp
            .evaluate(epoch)
            .unwrap_or_else(|err| panic!("epoch {idx} failed: {err}"));
        assert!(val.xp_rad.is_finite(), "epoch {idx}");
        assert!(val.ut1_minus_utc_s.is_finite(), "epoch {idx}");
        assert!((val.mjd_utc - 51_544.5).abs() < 1.0e-2, "epoch {idx}");
    }

    // Verify TDB evaluation just before J2000 TT matches direct TT evaluation.
    let tt_j2000 = Instant::from_nanos(TimeScale::Tt, 0);
    let tdb_near_tt_j2000 = Instant::from_julian_date(
        TimeScale::Tdb,
        JulianDateSplit {
            jd_whole: 2_451_545.0,
            fraction: (tdb_minus_tt_seconds(0.0) - 1.0e-17) / 86_400.0,
        },
    );
    let val_tt = erp.evaluate(tt_j2000).unwrap();
    let val_tdb = erp.evaluate(tdb_near_tt_j2000).unwrap();
    assert!((val_tdb.mjd_utc - val_tt.mjd_utc).abs() < 1.0e-14);
    assert!((val_tdb.xp_rad - val_tt.xp_rad).abs() < 1.0e-18);
}

#[test]
fn version_comment_lines_accepted_and_trailing_nutation_tokens_rejected() {
    let with_version_comment = "\
version 2
Version 1 orbits superseded
Version 3 draft notes
  MJD Xpole Ypole UT1-UTC LOD
60344.50 56729 225125 31770 -29
";
    let erp = IgsErpFile::parse(with_version_comment).unwrap();
    assert_eq!(erp.records.len(), 1);
    assert!(erp
        .header
        .comments
        .iter()
        .any(|c| c == "Version 1 orbits superseded"));

    // Trailing token (malformed or extra numeric) after dpsi/deps must be rejected.
    let trailing_dpsi = "\
version 2
  MJD Xpole Ypole UT1-UTC LOD Xsig Ysig UTsig LODsig Nr Nf Nt Xrt Yrt Xrtsig Yrtsig dpsi deps
60344.50 56729 225125 31770 -29 4 4 0 8 0 0 0 -1952 1911 15 15 0 0 1.2.3
";
    assert!(matches!(
        IgsErpFile::parse(trailing_dpsi),
        Err(ErpError::MalformedLine { .. })
    ));

    let trailing_dpsi_num = "\
version 2
  MJD Xpole Ypole UT1-UTC LOD Xsig Ysig UTsig LODsig Nr Nf Nt Xrt Yrt Xrtsig Yrtsig dpsi deps
60344.50 56729 225125 31770 -29 4 4 0 8 0 0 0 -1952 1911 15 15 0 0 99
";
    assert!(matches!(
        IgsErpFile::parse(trailing_dpsi_num),
        Err(ErpError::MalformedLine { .. })
    ));

    // Trailing token after dX/dY must also be rejected.
    let trailing_dxdy = "\
version 2
  MJD Xpole Ypole UT1-UTC LOD Xsig Ysig UTsig LODsig Nr Nf Nt Xrt Yrt Xrtsig Yrtsig dX dY
60344.50 56729 225125 31770 -29 4 4 0 8 0 0 0 -1952 1911 15 15 120 -80 1.2.3
";
    assert!(matches!(
        IgsErpFile::parse(trailing_dxdy),
        Err(ErpError::MalformedLine { .. })
    ));
}

#[test]
fn daily_export_refuses_gaps_wider_than_37_days() {
    let file = |first: f64| {
        let text = format!(
            "version 2\n  MJD Xpole Ypole UT1-UTC LOD\n{first:.2} 0 0 0 0\n51245.50 1000 0 0 0\n"
        );
        IgsErpFile::parse(&text).unwrap()
    };
    let policy = ErpZonalTidePolicy::RefuseRegularized;

    // 36.5 days apart: one sample for each midnight between the records.
    let samples = file(51_209.0).to_iers2010_eop_samples(policy).unwrap();
    assert_eq!(samples.len(), 37);
    assert_eq!(samples[0].mjd_utc, 51_209);
    assert_eq!(samples[36].mjd_utc, 51_245);

    for first in [51_208.0, 0.5, -948_700.5] {
        let erp = file(first);
        for result in [
            erp.to_iers2010_eop_samples(policy).map(|_| ()),
            erp.to_iers2010_provider(policy).map(|_| ()),
        ] {
            assert!(
                matches!(
                    result,
                    Err(ErpError::InvalidInput {
                        field: "records",
                        ..
                    })
                ),
                "{first}: {result:?}"
            );
        }
        // Interpolation at one epoch does not depend on the gap.
        let middle = erp
            .evaluate_at_utc_mjd(51_245.0, ErpEvalOptions::default())
            .unwrap();
        assert!(middle.xp_rad > 0.0);
    }
}

#[test]
fn daily_export_accepts_records_a_tenth_of_a_julian_year_apart() {
    // The spacing and the dates of EOP C01 from 1900 back to 1846, whose
    // binary64 differences fall on both sides of 36.525, printed with one to
    // three decimals.
    for decimals in 1..=3 {
        let mut text = String::from("version 2\n  MJD Xpole Ypole UT1-UTC LOD\n");
        for k in -540..=0 {
            let mjd = 15_020.0 + f64::from(k) * 36.525;
            text.push_str(&format!("{mjd:.decimals$} 100 200 0 0\n"));
        }
        let samples = IgsErpFile::parse(&text)
            .unwrap()
            .to_iers2010_eop_samples(ErpZonalTidePolicy::RefuseRegularized)
            .unwrap();
        assert_eq!(samples.len(), 19_724, "{decimals} decimals");
        assert_eq!(samples[0].mjd_utc, -4_703);
    }

    let pair = "version 2\n  MJD Xpole Ypole UT1-UTC LOD\n\
                16348.250 0 0 0 0\n16384.775 0 0 0 0\n";
    let samples = IgsErpFile::parse(pair)
        .unwrap()
        .to_iers2010_eop_samples(ErpZonalTidePolicy::RefuseRegularized)
        .unwrap();
    assert_eq!(samples.len(), 36);
}

#[test]
fn a_damaged_epoch_does_not_expand_a_published_file() {
    let text = include_str!("fixtures/igs_erp/made_up_ut1r_10007.erp").replacen(
        "51244.50",
        "-948700.50",
        1,
    );
    let erp = IgsErpFile::parse(&text).unwrap();
    assert!(matches!(
        erp.to_iers2010_eop_samples(ErpZonalTidePolicy::RestoreIers2010),
        Err(ErpError::InvalidInput {
            field: "records",
            ..
        })
    ));
}

#[test]
fn daily_export_refuses_records_out_of_order() {
    let mut erp = IgsErpFile::parse(
        "version 2\n  MJD Xpole Ypole UT1-UTC LOD\n51244.0 0 0 0 0\n51245.0 0 0 0 0\n51246.0 0 0 0 0\n",
    )
    .unwrap();
    erp.records[1].mjd_utc = 9.0e9;
    assert!(matches!(
        erp.to_iers2010_eop_samples(ErpZonalTidePolicy::RefuseRegularized),
        Err(ErpError::InvalidInput {
            field: "records",
            ..
        })
    ));
}
