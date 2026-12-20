//! Reference and edge-case tests for ISO 8601 / RFC 3339 text, scale-dependent
//! GPS coordinate time and day counts, and CCSDS 301.0-B-4 binary time codes.

use serde_json::Value;
use sidereon_core::astro::time::{
    decode_ccsds_cds, decode_ccsds_cuc, encode_ccsds_cds, encode_ccsds_cuc, split_julian_date,
    CcsdsCdsTime, CcsdsCucPField, CcsdsCucTime, CcsdsTimeError, CdsDayWidth, CdsEpoch,
    CdsSubmillis, CdsSubmillisResolution, CucEpoch, GpsCoordSeconds, Instant, Iso8601DateFormat,
    Iso8601DateTime, Iso8601Error, Iso8601FormatOptions, Iso8601Options, Iso8601Separator,
    Iso8601UtcSuffix, JulianDateSplit, TimeScale, TimeScales, CCSDS_AGENCY_1950_EPOCH_MJD,
    CCSDS_EPOCH_MJD, GPS_EPOCH_MJD, ISO8601_GUARANTEED_FRACTIONAL_DIGITS,
    ISO8601_LEAP_SECOND_GUARANTEED_FRACTIONAL_DIGITS,
};

fn reference_fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/time/time_formats_reference.json"))
        .expect("time formats reference fixture")
}

fn hex_f64(value: &Value) -> f64 {
    let hex = value.as_str().expect("binary64 hex string");
    f64::from_bits(u64::from_str_radix(hex, 16).expect("valid hex"))
}

fn parse_scale(name: &str) -> TimeScale {
    match name.to_ascii_uppercase().as_str() {
        "UTC" => TimeScale::Utc,
        "TAI" => TimeScale::Tai,
        "TT" => TimeScale::Tt,
        "TDB" => TimeScale::Tdb,
        "GPST" => TimeScale::Gpst,
        other => panic!("unexpected scale {other}"),
    }
}

fn format_civil_input(scale: TimeScale, civil: &[Value]) -> String {
    let y = civil[0].as_i64().unwrap();
    let m = civil[1].as_i64().unwrap();
    let d = civil[2].as_i64().unwrap();
    let h = civil[3].as_i64().unwrap();
    let mi = civil[4].as_i64().unwrap();
    let sec_str = civil[5].as_str().unwrap();
    let (sec_whole, sec_frac) = sec_str.split_once('.').unwrap_or((sec_str, ""));
    let sec_w: u32 = sec_whole.parse().unwrap();
    let suffix = if scale == TimeScale::Utc { "Z" } else { "" };
    if sec_frac.is_empty() {
        format!("{y:04}-{m:02}-{d:02}T{h:02}:{mi:02}:{sec_w:02}{suffix}")
    } else {
        format!("{y:04}-{m:02}-{d:02}T{h:02}:{mi:02}:{sec_w:02}.{sec_frac}{suffix}")
    }
}

#[test]
fn erfa_dtf2d_and_d2dtf_match_pinned_vectors() {
    let fixture = reference_fixture();
    let rows = fixture["erfa_dtf2d_d2dtf"]
        .as_array()
        .expect("erfa_dtf2d_d2dtf rows");
    assert!(rows.len() >= 45);

    let mut bit_exact_splits = 0usize;
    let mut formatted_checks = 0usize;

    for row in rows {
        let scale = parse_scale(row["scale"].as_str().unwrap());
        let civil = row["civil"].as_array().unwrap();
        let exact_split = row["exact_split"].as_bool().unwrap();
        let d1 = hex_f64(&row["d1_bits"]);
        let d2 = hex_f64(&row["d2_bits"]);
        let mjd_whole = hex_f64(&row["mjd_whole_bits"]);

        let input = format_civil_input(scale, civil);
        let inst = Instant::parse_iso8601(&input, scale, Iso8601Options::default())
            .unwrap_or_else(|e| panic!("failed to parse {input} ({scale:?}): {e}"));

        // Full-precision write must always round-trip bit-for-bit.
        let full = inst.to_iso8601_full_precision().unwrap();
        let back = Instant::parse_iso8601(&full, scale, Iso8601Options::default()).unwrap();
        assert_eq!(back, inst, "full-precision round-trip failed for {input}");

        if exact_split {
            let split = inst.julian_date().unwrap();
            assert_eq!(
                split.jd_whole.to_bits(),
                d1.to_bits(),
                "jd_whole mismatch for {input}"
            );
            // Match the engine's single-rounded split_julian_date bit-for-bit.
            let sec_f64: f64 = civil[5].as_str().unwrap().parse().unwrap();
            let (ref_whole, ref_frac) = split_julian_date(
                civil[0].as_i64().unwrap() as i32,
                civil[1].as_i64().unwrap() as i32,
                civil[2].as_i64().unwrap() as i32,
                civil[3].as_i64().unwrap() as i32,
                civil[4].as_i64().unwrap() as i32,
                sec_f64,
            );
            assert_eq!(split.jd_whole.to_bits(), ref_whole.to_bits(), "{input}");
            assert_eq!(split.fraction.to_bits(), ref_frac.to_bits(), "{input}");
            // ERFA computes `(60*(60*h + m) + sec) / 86400` in float, while
            // Sidereon rounds the decimal second once via ExactSeconds; they
            // match bit-for-bit wherever the float sum is exact and stay within
            // 1 ULP for non-dyadic decimal fractions.
            let ulp_diff = split.fraction.to_bits().abs_diff(d2.to_bits());
            let sec_text = civil[5].as_str().unwrap();
            if !sec_text.contains('.')
                || sec_text.ends_with(".5")
                || sec_text.ends_with(".25")
                || sec_text.ends_with(".75")
                || sec_text.ends_with(".125")
            {
                assert_eq!(
                    split.fraction.to_bits(),
                    d2.to_bits(),
                    "fraction bit mismatch for {input}: got {:x}, erfa {:x}",
                    split.fraction.to_bits(),
                    d2.to_bits()
                );
            } else {
                assert!(
                    ulp_diff <= 1,
                    "fraction ULP diff {ulp_diff} > 1 for {input}"
                );
            }
            bit_exact_splits += 1;

            // Split MJD and GPS coordinate day counts match the split bit-for-bit.
            let mjd = inst.mjd_split().unwrap();
            assert_eq!(mjd.mjd_whole.to_bits(), mjd_whole.to_bits(), "{input}");
            assert_eq!(mjd.fraction.to_bits(), split.fraction.to_bits(), "{input}");
            assert_eq!(Instant::from_mjd_split(mjd).unwrap(), inst, "{input}");

            let gps_days = inst.gps_coord_days().unwrap();
            assert_eq!(
                gps_days.days,
                mjd_whole as i64 - i64::from(GPS_EPOCH_MJD),
                "{input}"
            );
            assert_eq!(
                gps_days.fraction.to_bits(),
                split.fraction.to_bits(),
                "{input}"
            );
            assert_eq!(
                Instant::from_gps_coord_days(gps_days).unwrap(),
                inst,
                "{input}"
            );
        }

        // Compare formatted output against ERFA d2dtf on all days except
        // pre-1972 sub-second step days (where ERFA d2dtf rescales only
        // integer leap seconds) and leap-second exact .5 ties where ERFA's
        // 86401 division loses 1 ULP.
        let y = civil[0].as_i64().unwrap();
        let pre_1972_step = !exact_split && y < 1972;
        let d2dtf = row["d2dtf"].as_object().unwrap();
        if !pre_1972_step {
            for (ndp_str, expected_val) in d2dtf {
                let ndp: u8 = ndp_str.parse().unwrap();
                let expected = expected_val.as_str().unwrap();
                if expected.starts_with("10000-") {
                    assert!(
                        inst.to_iso8601(ndp).is_err(),
                        "carry past 9999 must error for {input} ndp={ndp}"
                    );
                    continue;
                }
                // On 1972-06-30 23:59:60.5 ndp=0, ERFA's 86400.5/86401 rounds
                // 1 ULP below 60.5; skip only that single float-division artifact.
                if ndp == 0 && input.ends_with("60.5Z") {
                    assert_eq!(
                        inst.to_iso8601(0).unwrap(),
                        "1972-07-01T00:00:00Z",
                        "exact half-up carry on 60.5"
                    );
                    continue;
                }
                let got = inst.to_iso8601(ndp).unwrap();
                let got_no_z = if scale == TimeScale::Utc {
                    got.strip_suffix('Z').expect("UTC must have Z suffix")
                } else {
                    assert!(!got.ends_with('Z'), "non-UTC must not have Z suffix");
                    got.as_str()
                };
                assert_eq!(
                    got_no_z, expected,
                    "d2dtf mismatch for {input} ({scale:?}) ndp={ndp}"
                );
                formatted_checks += 1;
            }
        }
    }

    assert!(bit_exact_splits >= 30);
    assert!(formatted_checks >= 150);
}

#[test]
fn astropy_isot_yday_and_gps_match_pinned_vectors() {
    let fixture = reference_fixture();

    // 1. Astropy isot & yday formatting and MJD comparison.
    let text_rows = fixture["astropy_isot_yday"]
        .as_array()
        .expect("astropy_isot_yday rows");
    assert!(text_rows.len() >= 20);
    for row in text_rows {
        let input = row["input"].as_str().unwrap();
        let scale = parse_scale(row["scale"].as_str().unwrap());
        let expected_mjd = hex_f64(&row["mjd_bits"]);

        let inst = Instant::parse_iso8601(input, scale, Iso8601Options::default())
            .unwrap_or_else(|e| panic!("failed to parse {input}: {e}"));

        // Compare calendar isot (with no Z suffix for direct comparison with Astropy isot).
        // Astropy drops leading zeros on year 0 ("0-01-01..."), whereas ISO 8601 and ERFA
        // d2dtf emit 4-digit "0000-01-01..." (pinned verbatim in erfa_dtf2d_d2dtf above).
        for (prec_str, expected_val) in row["isot"].as_object().unwrap() {
            let prec: u8 = prec_str.parse().unwrap();
            let expected_raw = expected_val.as_str().unwrap();
            let expected = if let Some(rest) = expected_raw.strip_prefix("0-") {
                format!("0000-{rest}")
            } else {
                expected_raw.to_string()
            };
            let got = inst
                .to_iso8601_with_options(
                    Iso8601FormatOptions::fixed(prec).with_utc_suffix(Iso8601UtcSuffix::None),
                )
                .unwrap();
            assert_eq!(
                got, expected,
                "isot mismatch for {input} ({scale:?}) prec={prec}"
            );
        }

        // Compare ordinal YYYY-DDDThh:mm:ss against Astropy yday YYYY:DDD:hh:mm:ss.
        for (prec_str, expected_val) in row["yday"].as_object().unwrap() {
            let prec: u8 = prec_str.parse().unwrap();
            let expected_yday = expected_val.as_str().unwrap();
            // Convert Astropy `YYYY:DDD:HH:MM:SS...` to ISO 8601 `YYYY-DDDTHH:MM:SS...`.
            let expected_iso_ord = format!(
                "{}-{}T{}",
                &expected_yday[0..4],
                &expected_yday[5..8],
                &expected_yday[9..]
            );
            let got_ord = inst
                .to_iso8601_with_options(
                    Iso8601FormatOptions::fixed(prec)
                        .with_date_format(Iso8601DateFormat::Ordinal)
                        .with_utc_suffix(Iso8601UtcSuffix::None),
                )
                .unwrap();
            assert_eq!(
                got_ord, expected_iso_ord,
                "ordinal/yday mismatch for {input} ({scale:?}) prec={prec}"
            );
            // Parse the ordinal output back cleanly!
            let reparsed =
                Instant::parse_iso8601(&got_ord, scale, Iso8601Options::default()).unwrap();
            if prec == 9 && !input.contains(".9999") {
                assert_eq!(
                    reparsed
                        .to_iso8601_with_options(
                            Iso8601FormatOptions::fixed(9).with_utc_suffix(Iso8601UtcSuffix::None)
                        )
                        .unwrap(),
                    row["isot"]["9"].as_str().unwrap()
                );
            }
        }

        // Compare MJD on continuous scales and non-leap days.
        if scale != TimeScale::Utc
            || (!input.starts_with("1972-06-30") && !input.starts_with("2016-12-31"))
        {
            let mjd = inst.mjd_split().unwrap();
            let ulp_diff = mjd.to_mjd().to_bits().abs_diff(expected_mjd.to_bits());
            assert!(
                ulp_diff <= 1,
                "mjd mismatch for {input} ({scale:?}): got {}, astropy {}",
                mjd.to_mjd(),
                expected_mjd
            );
        }
    }

    // 2. Astropy GPS time and scale-dependent gps_coord across TAI / TT / TDB / GPST.
    let gps_rows = fixture["astropy_gps"].as_array().expect("astropy_gps rows");
    assert!(gps_rows.len() >= 8);
    for row in gps_rows {
        let g = row["gps_s"].as_f64().unwrap();
        let g_bits = hex_f64(&row["gps_bits"]);
        let utc_isot = row["utc_isot"].as_str().unwrap();
        let tai_isot = row["tai_isot"].as_str().unwrap();
        let tt_isot = row["tt_isot"].as_str().unwrap();
        let tdb_isot = row["tdb_isot"].as_str().unwrap();
        let tdb_minus_tt_ref = hex_f64(&row["tdb_minus_tt_s_bits"]);

        // Exact GPST round-trip (including 1126259462 from astropy#6190).
        let gpst = Instant::from_gps_coord_seconds(TimeScale::Gpst, g).unwrap();
        assert_eq!(gpst.scale, TimeScale::Gpst);
        assert_eq!(
            gpst.gps_coord_seconds().unwrap().to_bits(),
            g_bits.to_bits()
        );
        let gpst_split = gpst.gps_coord_seconds_split().unwrap();
        assert_eq!(gpst_split.whole_s, g as i64);
        assert_eq!(gpst_split.frac_s, 0.0);

        // Scale-dependent coordinates in TAI, TT, TDB.
        let tai =
            Instant::parse_iso8601(tai_isot, TimeScale::Tai, Iso8601Options::default()).unwrap();
        let tt = Instant::parse_iso8601(tt_isot, TimeScale::Tt, Iso8601Options::default()).unwrap();
        let tdb =
            Instant::parse_iso8601(tdb_isot, TimeScale::Tdb, Iso8601Options::default()).unwrap();
        assert_eq!(
            tai.gps_coord_seconds().unwrap().to_bits(),
            (g + 19.0).to_bits()
        );

        let tt_split = tt.gps_coord_seconds_split().unwrap();
        assert_eq!(tt_split.whole_s, g as i64 + 51);
        assert!((tt_split.frac_s - 0.184).abs() < 1e-11);

        let tdb_split = tdb.gps_coord_seconds_split().unwrap();
        let delta_s =
            (tdb_split.whole_s - tt_split.whole_s) as f64 + (tdb_split.frac_s - tt_split.frac_s);
        assert!(
            (delta_s - tdb_minus_tt_ref).abs() < 2e-9,
            "TDB - TT Einstein delay mismatch at gps={g}: got {delta_s}, astropy {tdb_minus_tt_ref}"
        );

        let tai_mjd_ref = hex_f64(&row["tai_mjd_bits"]);
        let tt_mjd_ref = hex_f64(&row["tt_mjd_bits"]);
        let tdb_mjd_ref = hex_f64(&row["tdb_mjd_bits"]);
        assert!(
            tai.mjd_split()
                .unwrap()
                .to_mjd()
                .to_bits()
                .abs_diff(tai_mjd_ref.to_bits())
                <= 1
        );
        assert!(
            tt.mjd_split()
                .unwrap()
                .to_mjd()
                .to_bits()
                .abs_diff(tt_mjd_ref.to_bits())
                <= 1
        );
        assert!(
            tdb.mjd_split()
                .unwrap()
                .to_mjd()
                .to_bits()
                .abs_diff(tdb_mjd_ref.to_bits())
                <= 1
        );

        // Equal numerical gps_coord in TT and TDB retain their distinct scales.
        let at_tt = Instant::from_gps_coord_seconds(TimeScale::Tt, g).unwrap();
        let at_tdb = Instant::from_gps_coord_seconds(TimeScale::Tdb, g).unwrap();
        assert_eq!(at_tt.scale, TimeScale::Tt);
        assert_eq!(at_tdb.scale, TimeScale::Tdb);
        assert_ne!(at_tt, at_tdb);

        // Verify UTC label parses cleanly (including 2016-12-31T23:59:60.000000000 at gps=1167264017).
        let utc =
            Instant::parse_iso8601(utc_isot, TimeScale::Utc, Iso8601Options::default()).unwrap();
        assert_eq!(
            utc.to_iso8601_with_options(
                Iso8601FormatOptions::fixed(9).with_utc_suffix(Iso8601UtcSuffix::None)
            )
            .unwrap(),
            utc_isot
        );
    }
}

#[test]
fn iso8601_precision_bounds_offsets_pre1972_and_extreme_years() {
    let opts = Iso8601Options::default();

    // Guaranteed 11 fractional digits survive across the entire day (even at 23:59:59).
    for prefix in [
        "0000-01-01T00:00:00",
        "2000-01-01T12:00:00",
        "2026-06-17T23:59:59",
        "9999-12-31T23:59:59",
    ] {
        for frac in [
            "00000000001",
            "12345678901",
            "50000000000",
            "99999999998",
            "99999999999",
        ] {
            let text = format!("{prefix}.{frac}");
            let inst = Instant::parse_iso8601(&text, TimeScale::Tai, opts).unwrap();
            assert_eq!(
                inst.to_iso8601(ISO8601_GUARANTEED_FRACTIONAL_DIGITS)
                    .unwrap(),
                text
            );
            let full = inst.to_iso8601_full_precision().unwrap();
            assert_eq!(
                Instant::parse_iso8601(&full, TimeScale::Tai, opts).unwrap(),
                inst
            );
        }
    }

    // Guaranteed 14 fractional digits survive inside a UTC leap second.
    for frac in [
        "00000000000001",
        "12345678901234",
        "50000000000000",
        "99999999999999",
    ] {
        let text = format!("2016-12-31T23:59:60.{frac}Z");
        let inst = Instant::parse_iso8601(&text, TimeScale::Utc, opts).unwrap();
        assert_eq!(
            inst.to_iso8601(ISO8601_LEAP_SECOND_GUARANTEED_FRACTIONAL_DIGITS)
                .unwrap(),
            text
        );
        let full = inst.to_iso8601_full_precision().unwrap();
        assert_eq!(
            Instant::parse_iso8601(&full, TimeScale::Utc, opts).unwrap(),
            inst
        );
    }

    // Fractions of arbitrary length (including > 2000 digits) round to nearest cleanly.
    let long_zeros = format!("2026-06-17T12:00:00.5{}1", "0".repeat(2000));
    let long_half = Instant::parse_iso8601(&long_zeros, TimeScale::Tai, opts).unwrap();
    let exact_half = Instant::parse_iso8601("2026-06-17T12:00:00.5", TimeScale::Tai, opts).unwrap();
    assert_eq!(long_half, exact_half);

    // 12 nines before midnight rounds to nearest split (next midnight on non-leap day,
    // :60 on leap-second day).
    let round_ordinary =
        Instant::parse_iso8601("2026-06-17T23:59:59.999999999999Z", TimeScale::Utc, opts).unwrap();
    assert_eq!(
        round_ordinary.to_iso8601(0).unwrap(),
        "2026-06-18T00:00:00Z"
    );

    let round_leap =
        Instant::parse_iso8601("2016-12-31T23:59:59.999999999999Z", TimeScale::Utc, opts).unwrap();
    assert_eq!(round_leap.to_iso8601(0).unwrap(), "2016-12-31T23:59:60Z");

    let round_past_leap =
        Instant::parse_iso8601("2016-12-31T23:59:60.999999999999999Z", TimeScale::Utc, opts)
            .unwrap();
    assert_eq!(
        round_past_leap.to_iso8601(0).unwrap(),
        "2017-01-01T00:00:00Z"
    );

    // Extreme years 0000 (leap year) and 9999.
    let y0_leap = Instant::parse_iso8601("0000-02-29T00:00:00Z", TimeScale::Utc, opts).unwrap();
    let y0_ord = Instant::parse_iso8601("0000-060T00:00:00Z", TimeScale::Utc, opts).unwrap();
    assert_eq!(y0_leap, y0_ord);
    let y0_end = Instant::parse_iso8601("0000-366T24:00:00Z", TimeScale::Utc, opts).unwrap();
    assert_eq!(y0_end.to_iso8601(0).unwrap(), "0001-01-01T00:00:00Z");
    assert!(Instant::parse_iso8601("0000-01-01T00:00:00+01:00", TimeScale::Utc, opts).is_err());
    assert!(Instant::parse_iso8601("9999-12-31T24:00:00Z", TimeScale::Utc, opts).is_err());
    let y9999_shifted =
        Instant::parse_iso8601("9999-12-31T24:00:00+02:00", TimeScale::Utc, opts).unwrap();
    assert_eq!(y9999_shifted.to_iso8601(0).unwrap(), "9999-12-31T22:00:00Z");

    // GLONASST leap second is at 02:59:60 on the following day (UTC + 3h).
    let glo_leap =
        Instant::parse_iso8601("2017-01-01T02:59:60.25", TimeScale::Glonasst, opts).unwrap();
    assert_eq!(glo_leap.to_iso8601(3).unwrap(), "2017-01-01T02:59:60.250");
    assert!(Instant::parse_iso8601("2016-12-31T23:59:60", TimeScale::Glonasst, opts).is_err());
    let glo_before_leap =
        Instant::parse_iso8601("2017-01-01T02:59:59.9999", TimeScale::Glonasst, opts).unwrap();
    assert_eq!(
        glo_before_leap.to_iso8601(3).unwrap(),
        "2017-01-01T02:59:60.000"
    );

    // Pre-1972 UTC transitions (all 13 days with non-60s last minute).
    for (day, accepted, rejected) in [
        ("1960-12-31", "60.004", "60.005"),
        ("1961-07-31", "59.94", "59.95"),
        ("1963-10-31", "60.09", "60.1"),
        ("1964-03-31", "60.09", "60.1"),
        ("1964-08-31", "60.09", "60.1"),
        ("1964-12-31", "60.09", "60.1"),
        ("1965-02-28", "60.09", "60.1"),
        ("1965-06-30", "60.09", "60.1"),
        ("1965-08-31", "60.09", "60.1"),
        ("1968-01-31", "59.89", "59.9"),
        ("1971-12-31", "60.107", "60.108"),
    ] {
        let ok_str = format!("{day}T23:59:{accepted}Z");
        let bad_str = format!("{day}T23:59:{rejected}Z");
        let inst = Instant::parse_iso8601(&ok_str, TimeScale::Utc, opts)
            .unwrap_or_else(|e| panic!("expected ok for {ok_str}: {e}"));
        let written = inst.to_iso8601_full_precision().unwrap();
        assert_eq!(
            Instant::parse_iso8601(&written, TimeScale::Utc, opts).unwrap(),
            inst
        );
        let err = Instant::parse_iso8601(&bad_str, TimeScale::Utc, opts).unwrap_err();
        assert!(
            matches!(err, Iso8601Error::InvalidTime { position: 17, .. }),
            "expected InvalidTime at pos 17 for {bad_str}, got {err:?}"
        );
    }

    // All 11 scales: only UTC receives a Z suffix.
    for scale in [
        TimeScale::Utc,
        TimeScale::Tai,
        TimeScale::Tt,
        TimeScale::Tcg,
        TimeScale::Tdb,
        TimeScale::Tcb,
        TimeScale::Gpst,
        TimeScale::Gst,
        TimeScale::Bdt,
        TimeScale::Glonasst,
        TimeScale::Qzsst,
    ] {
        let inst = Instant::parse_iso8601("2026-06-17T12:00:00", scale, opts).unwrap();
        let text = inst.to_iso8601(3).unwrap();
        assert_eq!(text.ends_with('Z'), scale == TimeScale::Utc, "{scale:?}");
    }

    // Structured Iso8601DateTime -> TimeScales bridge.
    let dt = Iso8601DateTime::parse("2016-12-31T23:59:60.5Z", TimeScale::Utc, opts).unwrap();
    assert_eq!(dt.day_of_year(), 366);
    let ts = dt.to_time_scales().unwrap();
    let direct = TimeScales::from_utc(2016, 12, 31, 23, 59, 60.5).unwrap();
    assert_eq!(ts, direct);

    // Space separator + RFC 3339 strict options.
    let rfc = Iso8601Options::rfc3339();
    assert!(Instant::parse_iso8601("2026-06-17 12:00:00-00:00", TimeScale::Utc, rfc).is_ok());
    assert!(Instant::parse_iso8601("2026-06-17T12:00:00", TimeScale::Utc, rfc).is_err());
    assert!(Instant::parse_iso8601("2026-06-17T24:00:00Z", TimeScale::Utc, rfc).is_err());
    assert!(Instant::parse_iso8601("2026-168T12:00:00Z", TimeScale::Utc, rfc).is_err());

    let space_fmt = Iso8601FormatOptions::fixed(2)
        .with_separator(Iso8601Separator::Space)
        .with_date_format(Iso8601DateFormat::Calendar);
    let t = Instant::parse_iso8601("2026-06-17T12:00:00.125Z", TimeScale::Utc, opts).unwrap();
    assert_eq!(
        t.to_iso8601_with_options(space_fmt).unwrap(),
        "2026-06-17 12:00:00.13Z"
    );
}

#[test]
fn ccsds_301_0_b_4_book_examples_and_annexes() {
    let opts = Iso8601Options::default();

    // CCSDS 301.0-B-4 §3.5.1.1 (calendar) & §3.5.1.2 (ordinal) worked example:
    // 1988-01-18T17:20:43.123456Z == 1988-018T17:20:43.123456Z.
    let cal = Instant::parse_iso8601("1988-01-18T17:20:43.123456Z", TimeScale::Utc, opts).unwrap();
    let ord = Instant::parse_iso8601("1988-018T17:20:43.123456Z", TimeScale::Utc, opts).unwrap();
    assert_eq!(cal, ord);

    // MJD(1988-01-18) = 47178; days since 1958-01-01 (MJD 36204) = 10974 = 0x2ADE.
    // 17*3600 + 20*60 + 43 = 62443 s -> 62_443_123 ms = 0x03B8CE73.
    // 456 us = 0x01C8; 456_000_000 ps = 0x1B2E0200.
    let cds_ms = cal
        .to_ccsds_cds(
            CdsEpoch::Standard1958,
            CdsDayWidth::Bits16,
            CdsSubmillisResolution::None,
        )
        .unwrap();
    assert_eq!(
        encode_ccsds_cds(cds_ms, true).unwrap(),
        vec![0x40, 0x2A, 0xDE, 0x03, 0xB8, 0xCE, 0x73]
    );

    let cds_us = cal
        .to_ccsds_cds(
            CdsEpoch::Standard1958,
            CdsDayWidth::Bits16,
            CdsSubmillisResolution::Microseconds,
        )
        .unwrap();
    assert_eq!(
        encode_ccsds_cds(cds_us, true).unwrap(),
        vec![0x41, 0x2A, 0xDE, 0x03, 0xB8, 0xCE, 0x73, 0x01, 0xC8]
    );

    // Exact nanosecond instant encodes exact 456_000_000 ps (0x1B2E0200);
    // the JulianDateSplit instant `cal` has exact seconds-of-day 62443.123456000001426 s,
    // so its nearest picosecond is 456_000_001 ps (0x1B2E0201) and converts back to `cal`.
    let cal_nanos = Instant::from_nanos(TimeScale::Utc, -377_203_156_876_544_000);
    let cds_ps_24_exact = cal_nanos
        .to_ccsds_cds(
            CdsEpoch::Standard1958,
            CdsDayWidth::Bits24,
            CdsSubmillisResolution::Picoseconds,
        )
        .unwrap();
    assert_eq!(
        encode_ccsds_cds(cds_ps_24_exact, true).unwrap(),
        vec![0x46, 0x00, 0x2A, 0xDE, 0x03, 0xB8, 0xCE, 0x73, 0x1B, 0x2E, 0x02, 0x00]
    );
    assert_eq!(
        decode_ccsds_cds(
            &encode_ccsds_cds(cds_ps_24_exact, false).unwrap(),
            Some(0x46),
            None
        )
        .unwrap(),
        cds_ps_24_exact
    );
    assert_eq!(Instant::from_ccsds_cds(cds_ps_24_exact).unwrap(), cal);

    let cds_ps_24 = cal
        .to_ccsds_cds(
            CdsEpoch::Standard1958,
            CdsDayWidth::Bits24,
            CdsSubmillisResolution::Picoseconds,
        )
        .unwrap();
    assert_eq!(
        encode_ccsds_cds(cds_ps_24, true).unwrap(),
        vec![0x46, 0x00, 0x2A, 0xDE, 0x03, 0xB8, 0xCE, 0x73, 0x1B, 0x2E, 0x02, 0x01]
    );
    assert_eq!(Instant::from_ccsds_cds(cds_ps_24).unwrap(), cal);

    // Annex B3.2: difference between 1958-01-01 and 1950-01-01 is exactly 2922 days.
    assert_eq!(CCSDS_EPOCH_MJD - CCSDS_AGENCY_1950_EPOCH_MJD, 2_922);
    let cds_1950 = cal
        .to_ccsds_cds(
            CdsEpoch::Agency {
                mjd: CCSDS_AGENCY_1950_EPOCH_MJD,
            },
            CdsDayWidth::Bits16,
            CdsSubmillisResolution::Microseconds,
        )
        .unwrap();
    assert_eq!(cds_1950.days, 10_974 + 2_922);
    let wire_1950 = encode_ccsds_cds(cds_1950, true).unwrap();
    assert_eq!(wire_1950[0], 0x49); // 0b0100_1001
    assert_eq!(
        Instant::from_ccsds_cds(
            decode_ccsds_cds(&wire_1950, None, Some(CCSDS_AGENCY_1950_EPOCH_MJD)).unwrap()
        )
        .unwrap(),
        cal
    );

    // 24-bit CDS spans from year 0000 to year 9999 with an agency epoch at 0000-01-01.
    let mjd_year_0: i32 = -678_941;
    let y9999 = Instant::parse_iso8601("9999-12-31T23:59:59.500Z", TimeScale::Utc, opts).unwrap();
    let cds_y9999 = y9999
        .to_ccsds_cds(
            CdsEpoch::Agency { mjd: mjd_year_0 },
            CdsDayWidth::Bits24,
            CdsSubmillisResolution::None,
        )
        .unwrap();
    assert_eq!(cds_y9999.days, 3_652_424);
    assert_eq!(Instant::from_ccsds_cds(cds_y9999).unwrap(), y9999);

    // Annex A: CDS leap-second counter range and carry behavior.
    // 2016-12-31 (MJD 57753 -> days 21549): 23:59:59.9999 rounds into 86_400_000 ms (23:59:60.000).
    let before_leap =
        Instant::parse_iso8601("2016-12-31T23:59:59.9999Z", TimeScale::Utc, opts).unwrap();
    let cds_into_leap = before_leap
        .to_ccsds_cds(
            CdsEpoch::Standard1958,
            CdsDayWidth::Bits16,
            CdsSubmillisResolution::None,
        )
        .unwrap();
    assert_eq!(cds_into_leap.days, 21_549);
    assert_eq!(cds_into_leap.millis_of_day, 86_400_000);

    // 2016-12-31T23:59:60.9999Z rounds into 2017-01-01T00:00:00.000 (day 21550, 0 ms).
    let end_leap =
        Instant::parse_iso8601("2016-12-31T23:59:60.9999Z", TimeScale::Utc, opts).unwrap();
    let cds_after_leap = end_leap
        .to_ccsds_cds(
            CdsEpoch::Standard1958,
            CdsDayWidth::Bits16,
            CdsSubmillisResolution::None,
        )
        .unwrap();
    assert_eq!(cds_after_leap.days, 21_550);
    assert_eq!(cds_after_leap.millis_of_day, 0);

    // Picosecond CDS inside leap second preserves exact picosecond through Instant!
    let cds_leap_ps = CcsdsCdsTime::new(
        CdsEpoch::Standard1958,
        CdsDayWidth::Bits16,
        21_549,
        86_400_123,
        CdsSubmillis::Picoseconds(456_789_012),
    )
    .unwrap();
    let leap_ps_inst = Instant::from_ccsds_cds(cds_leap_ps).unwrap();
    assert_eq!(
        leap_ps_inst
            .to_ccsds_cds(
                CdsEpoch::Standard1958,
                CdsDayWidth::Bits16,
                CdsSubmillisResolution::Picoseconds,
            )
            .unwrap(),
        cds_leap_ps
    );

    // Annex A counter refusals.
    assert!(matches!(
        CcsdsCdsTime::new(
            CdsEpoch::Standard1958,
            CdsDayWidth::Bits16,
            0,
            86_401_000,
            CdsSubmillis::None
        ),
        Err(CcsdsTimeError::InvalidCounter {
            field: "millis_of_day",
            ..
        })
    ));
    assert!(matches!(
        CcsdsCdsTime::new(
            CdsEpoch::Standard1958,
            CdsDayWidth::Bits16,
            0,
            0,
            CdsSubmillis::Microseconds(1_000)
        ),
        Err(CcsdsTimeError::InvalidCounter {
            field: "microseconds",
            ..
        })
    ));
    assert!(matches!(
        CcsdsCdsTime::new(
            CdsEpoch::Standard1958,
            CdsDayWidth::Bits16,
            0,
            0,
            CdsSubmillis::Picoseconds(1_000_000_000)
        ),
        Err(CcsdsTimeError::InvalidCounter {
            field: "picoseconds",
            ..
        })
    ));
    assert!(matches!(
        decode_ccsds_cds(&[0x40, 0x00, 0x00], None, None),
        Err(CcsdsTimeError::Truncated {
            expected: 7,
            actual: 3
        })
    ));
    assert!(matches!(
        decode_ccsds_cds(&[0x40, 0, 0, 0, 0, 0, 0, 0], None, None),
        Err(CcsdsTimeError::TrailingBytes {
            expected: 7,
            actual: 8
        })
    ));

    // Annex D: CUC Level 1 TAI continuous count across leap-second epochs
    // (Ti = Ui + Li for 1972-01-01 +10s, 1980-01-06 +19s, 2009-01-01 +34s, 2017-01-01 +37s).
    for (utc_date, mjd, tai_minus_utc) in [
        ("1972-01-01", 41_317_u64, 10_u64),
        ("1980-01-06", 44_244, 19),
        ("2009-01-01", 54_832, 34),
        ("2017-01-01", 57_754, 37),
    ] {
        let tai_text = format!("{utc_date}T00:00:{tai_minus_utc:02}");
        let tai_inst = Instant::parse_iso8601(&tai_text, TimeScale::Tai, opts).unwrap();
        let cuc = tai_inst
            .to_ccsds_cuc(CucEpoch::Standard1958Tai, 4, 0)
            .unwrap();
        assert_eq!(
            cuc.coarse_seconds,
            (mjd - CCSDS_EPOCH_MJD as u64) * 86_400 + tai_minus_utc
        );
        let wire = encode_ccsds_cuc(cuc, true).unwrap();
        assert_eq!(wire[0], 0x1C); // 0_001_11_00 (Level 1, 4 coarse, 0 fine)
        assert_eq!(decode_ccsds_cuc(&wire, None, None).unwrap(), cuc);
        assert_eq!(Instant::from_ccsds_cuc(cuc).unwrap(), tai_inst);
    }

    // CUC Level 2 agency epoch with extended 2-octet P-field (5 coarse + 4 fine).
    let gpst_epoch = CucEpoch::Agency {
        scale: TimeScale::Gpst,
        epoch_mjd: GPS_EPOCH_MJD,
    };
    let gpst_inst =
        Instant::parse_iso8601("2026-06-17T12:00:00.25", TimeScale::Gpst, opts).unwrap();
    let cuc_ext = gpst_inst.to_ccsds_cuc(gpst_epoch, 5, 4).unwrap();
    assert_eq!(cuc_ext.fine_fraction, 0x4000_0000);
    let wire_ext = encode_ccsds_cuc(cuc_ext, true).unwrap();
    assert_eq!(&wire_ext[0..2], &[0xAF, 0x24]);
    assert_eq!(wire_ext.len(), 2 + 5 + 4);
    assert_eq!(
        decode_ccsds_cuc(&wire_ext, None, Some((TimeScale::Gpst, GPS_EPOCH_MJD))).unwrap(),
        cuc_ext
    );
    assert_eq!(
        decode_ccsds_cuc(
            &wire_ext[2..],
            Some(CcsdsCucPField::new(true, 5, 4).unwrap()),
            Some((TimeScale::Gpst, GPS_EPOCH_MJD)),
        )
        .unwrap(),
        cuc_ext
    );
    assert_eq!(Instant::from_ccsds_cuc(cuc_ext).unwrap(), gpst_inst);
    assert_eq!(
        decode_ccsds_cuc(&wire_ext, None, None),
        Err(CcsdsTimeError::MissingAgencyEpoch)
    );
    assert!(matches!(
        CcsdsCucTime::new(
            CucEpoch::Agency {
                scale: TimeScale::Utc,
                epoch_mjd: GPS_EPOCH_MJD
            },
            4,
            0,
            0,
            0
        ),
        Err(CcsdsTimeError::UnsupportedScale { .. })
    ));
}

#[test]
fn deterministic_round_trip_sweep_for_text_and_binary_codecs() {
    let mut state = 0x517c_c1b7_2722_0a95_u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    let scales = [
        TimeScale::Utc,
        TimeScale::Tai,
        TimeScale::Tt,
        TimeScale::Tdb,
        TimeScale::Gpst,
        TimeScale::Glonasst,
    ];
    let opts = Iso8601Options::default();

    for _ in 0..2_000 {
        let scale = scales[(next_u64() as usize) % scales.len()];
        let year = (next_u64() % 10_000) as i32;
        let month = (next_u64() % 12 + 1) as u8;
        let day = (next_u64() % 28 + 1) as u8;
        let hour = (next_u64() % 24) as u8;
        let minute = (next_u64() % 60) as u8;
        let second = (next_u64() % 60) as u8;
        let frac = next_u64() % 1_000_000_000_000;
        let suffix = if scale == TimeScale::Utc && (next_u64() & 1 == 0) {
            "Z"
        } else {
            ""
        };
        let text = format!(
            "{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{frac:012}{suffix}"
        );

        if let Ok(inst) = Instant::parse_iso8601(&text, scale, opts) {
            let full = inst.to_iso8601_full_precision().unwrap();
            let back = Instant::parse_iso8601(&full, scale, opts).unwrap();
            assert_eq!(back, inst, "text={text} full={full}");

            let digits = (next_u64() % 19) as u8;
            if let Ok(fixed) = inst.to_iso8601(digits) {
                assert!(
                    Instant::parse_iso8601(&fixed, scale, opts).is_ok(),
                    "written fixed={fixed} failed to parse back"
                );
            }

            // GPS coordinate round-trip.
            let gps_days = inst.gps_coord_days().unwrap();
            assert_eq!(Instant::from_gps_coord_days(gps_days).unwrap(), inst);
            let mjd = inst.mjd_split().unwrap();
            assert_eq!(Instant::from_mjd_split(mjd).unwrap(), inst);
            let gps_s = inst.gps_coord_seconds_split().unwrap();
            let from_s = Instant::from_gps_coord_seconds_split(gps_s).unwrap();
            assert_eq!(
                from_s.julian_date().unwrap().jd_whole.to_bits(),
                inst.julian_date().unwrap().jd_whole.to_bits()
            );

            // CCSDS CDS round-trip for UTC dates from 1958 onward.
            if scale == TimeScale::Utc && (1958..=2130).contains(&year) {
                let cds = inst
                    .to_ccsds_cds(
                        CdsEpoch::Standard1958,
                        CdsDayWidth::Bits16,
                        CdsSubmillisResolution::Microseconds,
                    )
                    .unwrap();
                let wire = encode_ccsds_cds(cds, true).unwrap();
                let decoded = decode_ccsds_cds(&wire, None, None).unwrap();
                assert_eq!(decoded, cds);
                let round_inst = Instant::from_ccsds_cds(decoded).unwrap();
                assert_eq!(
                    round_inst
                        .to_ccsds_cds(
                            CdsEpoch::Standard1958,
                            CdsDayWidth::Bits16,
                            CdsSubmillisResolution::Microseconds,
                        )
                        .unwrap(),
                    cds
                );
            }

            // CCSDS CUC round-trip for TAI dates from 1958 onward.
            if scale == TimeScale::Tai && year >= 1958 {
                let cuc = inst.to_ccsds_cuc(CucEpoch::Standard1958Tai, 5, 3).unwrap();
                let wire = encode_ccsds_cuc(cuc, true).unwrap();
                let decoded = decode_ccsds_cuc(&wire, None, None).unwrap();
                assert_eq!(decoded, cuc);
                assert!(Instant::from_ccsds_cuc(decoded).is_ok());
            }
        }
    }

    // Subnormal and near-midnight JulianDateSplit round-trip checks.
    for frac in [
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        1e-20,
        1e-12,
        0.5_f64.next_down(),
        0.5,
        0.5_f64.next_up(),
        1.0_f64.next_down(),
    ] {
        let inst = Instant::from_julian_date(
            TimeScale::Tt,
            JulianDateSplit::new(2_451_544.5, frac).unwrap(),
        );
        let written = inst.to_iso8601_full_precision().unwrap();
        let back = Instant::parse_iso8601(&written, TimeScale::Tt, opts).unwrap();
        assert_eq!(back, inst, "frac={frac:?} written={written}");
    }

    // Exact Nanos round-trip checks.
    for nanos in [
        0_i128,
        1,
        -1,
        123_456_789,
        -43_200_000_000_000,
        86_399_999_999_999,
    ] {
        let inst = Instant::from_nanos(TimeScale::Gpst, nanos);
        let written = inst.to_iso8601(9).unwrap();
        let parsed = Instant::parse_iso8601(&written, TimeScale::Gpst, opts).unwrap();
        assert_eq!(parsed.to_iso8601(9).unwrap(), written);
        let coord = inst.gps_coord_seconds_split().unwrap();
        let parsed_coord = GpsCoordSeconds::from_instant(parsed).unwrap();
        assert_eq!(parsed_coord.scale, coord.scale);
        assert_eq!(parsed_coord.whole_s, coord.whole_s);
        assert!((parsed_coord.frac_s - coord.frac_s).abs() < 5.0e-12);
        assert_eq!(
            Instant::from_gps_coord_seconds_split(parsed_coord).unwrap(),
            parsed
        );
    }
}
