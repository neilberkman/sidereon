#![cfg(sidereon_repo_tests)]

use serde_json::Value;
use sidereon_core::astro::frames::iau2006::Iau2006Rotation;
use sidereon_core::astro::frames::transforms::{
    gcrs_to_itrs_matrix, greenwich_mean_sidereal_time_radians, FrameTransformError, PolarMotion,
};
use sidereon_core::astro::frames::{
    EarthOrientation, EarthOrientationProvider, Iers2010EarthOrientationProvider,
    Iers2010EopSample, PolarMotionSeriesEarthOrientationProvider,
};
use sidereon_core::astro::time::eop::{
    parse_eop_14_c04, parse_eop_20_c04, parse_finals2000a, parse_finals_iau1980,
    parse_iers_leap_second_dat, parse_leap_seconds_list, parse_tai_utc_dat, C04ConversionOptions,
    C04Series, CelestialPoleConvention, EopFileError, EopFlag, FinalsConversionOptions,
    FinalsValueSource, LeapSecondExpirationStatus, LeapSecondFileFormat, MissingFieldPolicy,
};
use sidereon_core::astro::time::model::TimeScale;
use sidereon_core::astro::time::{
    CoverageError, DegradeReason, LeapSecondEntry, TimeScaleInputErrorKind, TimeScales, TimeTables,
    Ut1Entry, ValidityMode,
};

const ORACLE_JSON: &str = include_str!("fixtures/eop/astropy_eop_oracle.json");
const ERFA_UTC_JSON: &str = include_str!("fixtures/erfa_utc.json");
const SKYFIELD_FINALS_JSON: &str = include_str!("fixtures/eop/skyfield_finals2000a_excerpt.json");
const FINALS2000A_ALL: &[u8] = include_bytes!("fixtures/eop/finals2000A_all_excerpt.txt");
const FINALS2000A_DAILY: &[u8] = include_bytes!("fixtures/eop/finals2000A_daily_excerpt.txt");
const FINALS_IAU1980: &[u8] = include_bytes!("fixtures/eop/finals_iau1980_excerpt.txt");
const EOPC04_20: &[u8] = include_bytes!("fixtures/eop/eopc04_20_excerpt.txt");
const EOPC04_14_IAU2000: &[u8] = include_bytes!("fixtures/eop/eopc04_14_iau2000_excerpt.txt");
const EOPC04_14_IAU1980: &[u8] = include_bytes!("fixtures/eop/eopc04_14_iau1980_excerpt.txt");
const IERS_LEAP_LIST: &[u8] = include_bytes!("fixtures/eop/iers_leap-seconds.list");
const NIST_LEAP_EXPIRED: &[u8] = include_bytes!("fixtures/eop/nist_leap-seconds_expired.list");
const IERS_LEAP_DAT: &[u8] = include_bytes!("fixtures/eop/Leap_Second.dat");
const USNO_TAI_UTC: &[u8] = include_bytes!("fixtures/eop/tai-utc.dat");

fn oracle() -> Value {
    serde_json::from_str(ORACLE_JSON).expect("valid astropy_eop_oracle.json")
}

fn opt_hex_bits(v: &Value) -> Option<u64> {
    v.as_str()
        .map(|hex| u64::from_str_radix(hex, 16).expect("valid u64 hex"))
}

fn req_hex_bits(v: &Value) -> u64 {
    opt_hex_bits(v).expect("expected hex bit string")
}

fn req_f64(v: &Value) -> f64 {
    f64::from_bits(req_hex_bits(v))
}

fn assert_opt_f64_bits(actual: Option<f64>, expected: &Value, context: &str) {
    assert_eq!(
        actual.map(f64::to_bits),
        opt_hex_bits(expected),
        "bit mismatch for {context}: actual={actual:?} expected={expected:?}"
    );
}

fn flag_to_str(flag: Option<EopFlag>) -> Option<&'static str> {
    match flag {
        Some(EopFlag::Final) => Some("I"),
        Some(EopFlag::Predicted) => Some("P"),
        None => None,
        Some(_) => unreachable!(),
    }
}

fn source_to_str(src: FinalsValueSource) -> &'static str {
    match src {
        FinalsValueSource::BulletinB => "B",
        FinalsValueSource::BulletinAFinal => "I",
        FinalsValueSource::BulletinAPredicted => "P",
        _ => unreachable!(),
    }
}

fn assert_finals_matches_oracle(bytes: &[u8], oracle_key: &str, iau2000a: bool) {
    let o = oracle();
    let expected_section = &o[oracle_key];
    let table = if iau2000a {
        parse_finals2000a(bytes).expect("parse finals2000A")
    } else {
        parse_finals_iau1980(bytes).expect("parse finals IAU 1980")
    };
    assert_eq!(
        table.convention,
        if iau2000a {
            CelestialPoleConvention::Iau2000A
        } else {
            CelestialPoleConvention::Iau1980
        }
    );
    assert_eq!(
        table.first_predicted_mjd(),
        Some(expected_section["predictive_mjd"].as_i64().unwrap() as i32)
    );

    let oracle_rows = expected_section["rows"].as_array().unwrap();
    let active_rows: Vec<_> = table
        .rows
        .iter()
        .filter(|r| r.ut1_utc_a_s.is_some() && r.pm_flag_a.is_some())
        .collect();
    assert_eq!(active_rows.len(), oracle_rows.len());

    for (row, exp) in active_rows.iter().zip(oracle_rows) {
        let tag = format!("{oracle_key} MJD {}", row.mjd_utc);
        assert_eq!(
            row.year.rem_euclid(100),
            exp["year_2digit"].as_i64().unwrap() as i32,
            "{tag} year"
        );
        assert_eq!(
            row.month,
            exp["month"].as_u64().unwrap() as u8,
            "{tag} month"
        );
        assert_eq!(row.day, exp["day"].as_u64().unwrap() as u8, "{tag} day");
        assert_eq!(
            row.mjd.to_bits(),
            req_hex_bits(&exp["mjd_bits"]),
            "{tag} mjd"
        );

        assert_eq!(
            flag_to_str(row.pm_flag_a),
            exp["pm_flag_a"].as_str(),
            "{tag} pm_flag_a"
        );
        assert_opt_f64_bits(
            row.pm_x_a_arcsec,
            &exp["pm_x_a_arcsec_bits"],
            &format!("{tag} pm_x_a"),
        );
        assert_opt_f64_bits(
            row.pm_x_a_sigma_arcsec,
            &exp["pm_x_a_sigma_arcsec_bits"],
            &format!("{tag} e_pm_x_a"),
        );
        assert_opt_f64_bits(
            row.pm_y_a_arcsec,
            &exp["pm_y_a_arcsec_bits"],
            &format!("{tag} pm_y_a"),
        );
        assert_opt_f64_bits(
            row.pm_y_a_sigma_arcsec,
            &exp["pm_y_a_sigma_arcsec_bits"],
            &format!("{tag} e_pm_y_a"),
        );

        assert_eq!(
            flag_to_str(row.ut1_flag_a),
            exp["ut1_flag_a"].as_str(),
            "{tag} ut1_flag_a"
        );
        assert_opt_f64_bits(
            row.ut1_utc_a_s,
            &exp["ut1_utc_a_s_bits"],
            &format!("{tag} ut1_utc_a"),
        );
        assert_opt_f64_bits(
            row.ut1_utc_a_sigma_s,
            &exp["ut1_utc_a_sigma_s_bits"],
            &format!("{tag} e_ut1_utc_a"),
        );
        assert_opt_f64_bits(row.lod_a_ms, &exp["lod_a_ms_bits"], &format!("{tag} lod_a"));
        assert_opt_f64_bits(
            row.lod_a_sigma_ms,
            &exp["lod_a_sigma_ms_bits"],
            &format!("{tag} e_lod_a"),
        );

        assert_eq!(
            flag_to_str(row.celestial_flag_a),
            exp["nut_flag_a"].as_str(),
            "{tag} nut_flag_a"
        );
        if iau2000a {
            assert_opt_f64_bits(
                row.dx_a_mas,
                &exp["cel1_a_mas_bits"],
                &format!("{tag} dx_a"),
            );
            assert_opt_f64_bits(
                row.dx_a_sigma_mas,
                &exp["cel1_a_sigma_mas_bits"],
                &format!("{tag} e_dx_a"),
            );
            assert_opt_f64_bits(
                row.dy_a_mas,
                &exp["cel2_a_mas_bits"],
                &format!("{tag} dy_a"),
            );
            assert_opt_f64_bits(
                row.dy_a_sigma_mas,
                &exp["cel2_a_sigma_mas_bits"],
                &format!("{tag} e_dy_a"),
            );
            assert_opt_f64_bits(
                row.dx_b_mas,
                &exp["cel1_b_mas_bits"],
                &format!("{tag} dx_b"),
            );
            assert_opt_f64_bits(
                row.dy_b_mas,
                &exp["cel2_b_mas_bits"],
                &format!("{tag} dy_b"),
            );
            assert!(row.dpsi_a_mas.is_none() && row.deps_a_mas.is_none());
            assert!(row.dpsi_b_mas.is_none() && row.deps_b_mas.is_none());
        } else {
            assert_opt_f64_bits(
                row.dpsi_a_mas,
                &exp["cel1_a_mas_bits"],
                &format!("{tag} dpsi_a"),
            );
            assert_opt_f64_bits(
                row.dpsi_a_sigma_mas,
                &exp["cel1_a_sigma_mas_bits"],
                &format!("{tag} e_dpsi_a"),
            );
            assert_opt_f64_bits(
                row.deps_a_mas,
                &exp["cel2_a_mas_bits"],
                &format!("{tag} deps_a"),
            );
            assert_opt_f64_bits(
                row.deps_a_sigma_mas,
                &exp["cel2_a_sigma_mas_bits"],
                &format!("{tag} e_deps_a"),
            );
            assert_opt_f64_bits(
                row.dpsi_b_mas,
                &exp["cel1_b_mas_bits"],
                &format!("{tag} dpsi_b"),
            );
            assert_opt_f64_bits(
                row.deps_b_mas,
                &exp["cel2_b_mas_bits"],
                &format!("{tag} deps_b"),
            );
            assert!(row.dx_a_mas.is_none() && row.dy_a_mas.is_none());
            assert!(row.dx_b_mas.is_none() && row.dy_b_mas.is_none());
        }

        assert_opt_f64_bits(
            row.pm_x_b_arcsec,
            &exp["pm_x_b_arcsec_bits"],
            &format!("{tag} pm_x_b"),
        );
        assert_opt_f64_bits(
            row.pm_y_b_arcsec,
            &exp["pm_y_b_arcsec_bits"],
            &format!("{tag} pm_y_b"),
        );
        assert_opt_f64_bits(
            row.ut1_utc_b_s,
            &exp["ut1_utc_b_s_bits"],
            &format!("{tag} ut1_utc_b"),
        );

        // Combined Bulletin B over Bulletin A values match Astropy IERS_A._combine_a_b_columns.
        let (comb_ut1, comb_ut1_src) = row.resolved_ut1_utc_s(true).expect("combined UT1");
        assert_eq!(
            comb_ut1.to_bits(),
            req_hex_bits(&exp["combined_ut1_utc_s_bits"]),
            "{tag} combined UT1"
        );
        assert_eq!(
            Some(source_to_str(comb_ut1_src)),
            exp["combined_ut1_flag"].as_str(),
            "{tag} combined UT1 flag"
        );

        let ([comb_px, comb_py], comb_pm_src) =
            row.resolved_polar_motion_arcsec(true).expect("combined PM");
        assert_eq!(
            comb_px.to_bits(),
            req_hex_bits(&exp["combined_pm_x_arcsec_bits"]),
            "{tag} combined PM_x"
        );
        assert_eq!(
            comb_py.to_bits(),
            req_hex_bits(&exp["combined_pm_y_arcsec_bits"]),
            "{tag} combined PM_y"
        );
        assert_eq!(
            Some(source_to_str(comb_pm_src)),
            exp["combined_pm_flag"].as_str(),
            "{tag} combined PM flag"
        );

        let comb_cel = if iau2000a {
            row.resolved_celestial_pole_iau2000a_mas(true)
        } else {
            row.resolved_celestial_pole_iau1980_mas(true)
        };
        assert_opt_f64_bits(
            comb_cel.map(|([c1, _], _)| c1),
            &exp["combined_cel1_mas_bits"],
            &format!("{tag} combined cel1"),
        );
        assert_opt_f64_bits(
            comb_cel.map(|([_, c2], _)| c2),
            &exp["combined_cel2_mas_bits"],
            &format!("{tag} combined cel2"),
        );
        if exp["combined_cel1_mas_bits"].is_null() {
            assert!(comb_cel.is_none(), "{tag} blank nutation must be None");
        } else {
            assert_eq!(
                comb_cel.map(|(_, s)| source_to_str(s)),
                exp["combined_nut_flag"].as_str(),
                "{tag} combined nut flag"
            );
        }
    }
}

#[test]
fn finals2000a_all_daily_and_iau1980_match_astropy_iers_a_bits() {
    assert_finals_matches_oracle(FINALS2000A_ALL, "finals2000A_all", true);
    assert_finals_matches_oracle(FINALS2000A_DAILY, "finals2000A_daily", true);
    assert_finals_matches_oracle(FINALS_IAU1980, "finals_iau1980", false);

    // Trailing blank-EOP placeholder rows in finals2000A.all are retained with None fields.
    let all = parse_finals2000a(FINALS2000A_ALL).unwrap();
    assert_eq!(all.rows.len(), 24);
    assert_eq!(all.last_bulletin_b_mjd(), Some(61345));
    for placeholder in &all.rows[22..] {
        assert!(placeholder.pm_flag_a.is_none());
        assert!(placeholder.pm_x_a_arcsec.is_none());
        assert!(placeholder.ut1_flag_a.is_none());
        assert!(placeholder.ut1_utc_a_s.is_none());
        assert!(placeholder.lod_a_ms.is_none());
        assert!(placeholder.celestial_flag_a.is_none());
        assert!(placeholder.dx_a_mas.is_none());
        assert!(placeholder.pm_x_b_arcsec.is_none());
    }

    // IAU 1980 finals cannot be misprojected into IAU 2000A Iers2010EopSample.
    let iau1980 = parse_finals_iau1980(FINALS_IAU1980).unwrap();
    assert!(matches!(
        iau1980.to_iers2010_samples(&FinalsConversionOptions::default()),
        Err(EopFileError::Conversion { .. })
    ));
    // UT1 entries from IAU 1980 finals still project cleanly and skip trailing placeholders.
    let ut1 = iau1980.to_ut1_entries(&FinalsConversionOptions::default());
    assert_eq!(ut1.len(), 14);
}

#[test]
fn eop_20_c04_matches_astropy_iers_b_bits() {
    let table = parse_eop_20_c04(EOPC04_20).expect("parse EOP 20 C04");
    assert_eq!(table.series, C04Series::Eop20C04);
    assert_eq!(table.convention, CelestialPoleConvention::Iau2000A);

    let o = oracle();
    let oracle_rows = o["eopc04_20"]["rows"].as_array().unwrap();
    assert_eq!(table.rows.len(), oracle_rows.len());

    for (row, exp) in table.rows.iter().zip(oracle_rows) {
        let tag = format!("20 C04 MJD {}", row.mjd_utc);
        assert_eq!(row.year, exp["year"].as_i64().unwrap() as i32);
        assert_eq!(row.month, exp["month"].as_u64().unwrap() as u8);
        assert_eq!(row.day, exp["day"].as_u64().unwrap() as u8);
        assert_eq!(row.hour, exp["hour"].as_u64().unwrap() as u8);
        assert_eq!(row.mjd.to_bits(), req_hex_bits(&exp["mjd_bits"]));

        assert_opt_f64_bits(
            row.pm_x_arcsec,
            &exp["pm_x_arcsec_bits"],
            &format!("{tag} pm_x"),
        );
        assert_opt_f64_bits(
            row.pm_y_arcsec,
            &exp["pm_y_arcsec_bits"],
            &format!("{tag} pm_y"),
        );
        assert_opt_f64_bits(
            row.ut1_utc_s,
            &exp["ut1_utc_s_bits"],
            &format!("{tag} ut1_utc"),
        );
        assert_opt_f64_bits(row.dx_arcsec, &exp["dx_arcsec_bits"], &format!("{tag} dx"));
        assert_opt_f64_bits(row.dy_arcsec, &exp["dy_arcsec_bits"], &format!("{tag} dy"));
        assert_opt_f64_bits(
            row.pm_x_rate_arcsec_per_day,
            &exp["pm_x_rate_arcsec_per_day_bits"],
            &format!("{tag} xrt"),
        );
        assert_opt_f64_bits(
            row.pm_y_rate_arcsec_per_day,
            &exp["pm_y_rate_arcsec_per_day_bits"],
            &format!("{tag} yrt"),
        );
        assert_opt_f64_bits(row.lod_s, &exp["lod_s_bits"], &format!("{tag} lod"));
        assert_opt_f64_bits(
            row.pm_x_sigma_arcsec,
            &exp["pm_x_sigma_arcsec_bits"],
            &format!("{tag} e_pm_x"),
        );
        assert_opt_f64_bits(
            row.pm_y_sigma_arcsec,
            &exp["pm_y_sigma_arcsec_bits"],
            &format!("{tag} e_pm_y"),
        );
        assert_opt_f64_bits(
            row.ut1_utc_sigma_s,
            &exp["ut1_utc_sigma_s_bits"],
            &format!("{tag} e_ut1_utc"),
        );
        assert_opt_f64_bits(
            row.dx_sigma_arcsec,
            &exp["dx_sigma_arcsec_bits"],
            &format!("{tag} e_dx"),
        );
        assert_opt_f64_bits(
            row.dy_sigma_arcsec,
            &exp["dy_sigma_arcsec_bits"],
            &format!("{tag} e_dy"),
        );
        assert_opt_f64_bits(
            row.pm_x_rate_sigma_arcsec_per_day,
            &exp["pm_x_rate_sigma_arcsec_per_day_bits"],
            &format!("{tag} e_xrt"),
        );
        assert_opt_f64_bits(
            row.pm_y_rate_sigma_arcsec_per_day,
            &exp["pm_y_rate_sigma_arcsec_per_day_bits"],
            &format!("{tag} e_yrt"),
        );
        assert_opt_f64_bits(
            row.lod_sigma_s,
            &exp["lod_sigma_s_bits"],
            &format!("{tag} e_lod"),
        );
        assert!(row.dpsi_arcsec.is_none() && row.deps_arcsec.is_none());
    }

    // Cross-format misuse is refused with the line number.
    assert!(matches!(
        parse_eop_14_c04(EOPC04_20),
        Err(EopFileError::MalformedLine { line: 7, .. })
    ));
}

#[test]
fn eop_14_c04_iau2000_and_iau1980_match_astropy_iers_b_bits() {
    for (bytes, key, iau2000a) in [
        (EOPC04_14_IAU2000, "eopc04_14_iau2000", true),
        (EOPC04_14_IAU1980, "eopc04_14_iau1980", false),
    ] {
        let table = parse_eop_14_c04(bytes).expect("parse EOP 14 C04");
        assert_eq!(table.series, C04Series::Eop14C04);
        assert_eq!(
            table.convention,
            if iau2000a {
                CelestialPoleConvention::Iau2000A
            } else {
                CelestialPoleConvention::Iau1980
            }
        );

        let o = oracle();
        let oracle_rows = o[key]["rows"].as_array().unwrap();
        assert_eq!(table.rows.len(), oracle_rows.len());

        for (row, exp) in table.rows.iter().zip(oracle_rows) {
            let tag = format!("{key} MJD {}", row.mjd_utc);
            assert_eq!(row.year, exp["year"].as_i64().unwrap() as i32);
            assert_eq!(row.month, exp["month"].as_u64().unwrap() as u8);
            assert_eq!(row.day, exp["day"].as_u64().unwrap() as u8);
            assert_eq!(row.mjd_utc, exp["mjd"].as_i64().unwrap() as i32);
            assert_eq!(row.hour, 0);

            assert_opt_f64_bits(
                row.pm_x_arcsec,
                &exp["pm_x_arcsec_bits"],
                &format!("{tag} pm_x"),
            );
            assert_opt_f64_bits(
                row.pm_y_arcsec,
                &exp["pm_y_arcsec_bits"],
                &format!("{tag} pm_y"),
            );
            assert_opt_f64_bits(
                row.ut1_utc_s,
                &exp["ut1_utc_s_bits"],
                &format!("{tag} ut1_utc"),
            );
            assert_opt_f64_bits(row.lod_s, &exp["lod_s_bits"], &format!("{tag} lod"));
            assert_opt_f64_bits(
                row.pm_x_sigma_arcsec,
                &exp["pm_x_sigma_arcsec_bits"],
                &format!("{tag} e_pm_x"),
            );
            assert_opt_f64_bits(
                row.pm_y_sigma_arcsec,
                &exp["pm_y_sigma_arcsec_bits"],
                &format!("{tag} e_pm_y"),
            );
            assert_opt_f64_bits(
                row.ut1_utc_sigma_s,
                &exp["ut1_utc_sigma_s_bits"],
                &format!("{tag} e_ut1_utc"),
            );
            assert_opt_f64_bits(
                row.lod_sigma_s,
                &exp["lod_sigma_s_bits"],
                &format!("{tag} e_lod"),
            );

            if iau2000a {
                assert_opt_f64_bits(
                    row.dx_arcsec,
                    &exp["cel1_arcsec_bits"],
                    &format!("{tag} dx"),
                );
                assert_opt_f64_bits(
                    row.dy_arcsec,
                    &exp["cel2_arcsec_bits"],
                    &format!("{tag} dy"),
                );
                assert_opt_f64_bits(
                    row.dx_sigma_arcsec,
                    &exp["cel1_sigma_arcsec_bits"],
                    &format!("{tag} e_dx"),
                );
                assert_opt_f64_bits(
                    row.dy_sigma_arcsec,
                    &exp["cel2_sigma_arcsec_bits"],
                    &format!("{tag} e_dy"),
                );
                assert!(row.dpsi_arcsec.is_none() && row.deps_arcsec.is_none());
            } else {
                assert_opt_f64_bits(
                    row.dpsi_arcsec,
                    &exp["cel1_arcsec_bits"],
                    &format!("{tag} dpsi"),
                );
                assert_opt_f64_bits(
                    row.deps_arcsec,
                    &exp["cel2_arcsec_bits"],
                    &format!("{tag} deps"),
                );
                assert_opt_f64_bits(
                    row.dpsi_sigma_arcsec,
                    &exp["cel1_sigma_arcsec_bits"],
                    &format!("{tag} e_dpsi"),
                );
                assert_opt_f64_bits(
                    row.deps_sigma_arcsec,
                    &exp["cel2_sigma_arcsec_bits"],
                    &format!("{tag} e_deps"),
                );
                assert!(row.dx_arcsec.is_none() && row.dy_arcsec.is_none());
            }
            // Pole rates are absent in 14 C04, never zero.
            assert!(row.pm_x_rate_arcsec_per_day.is_none());
            assert!(row.pm_y_rate_arcsec_per_day.is_none());
        }
    }

    // EOP 14 C04 passed to EOP 20 C04 parser is refused at line 1.
    assert!(matches!(
        parse_eop_20_c04(EOPC04_14_IAU2000),
        Err(EopFileError::MalformedLine { line: 1, .. })
    ));
}

#[test]
fn leap_second_files_match_astropy_and_erfa_bits_and_report_expiration() {
    let o = oracle();

    for (bytes, key, expected_fmt, expected_exp_mjd, expected_exp_date) in [
        (
            IERS_LEAP_LIST,
            "iers_leap_seconds_list",
            LeapSecondFileFormat::LeapSecondsList,
            Some(61584),
            Some((2027, 6, 28)),
        ),
        (
            NIST_LEAP_EXPIRED,
            "nist_leap_seconds_expired",
            LeapSecondFileFormat::LeapSecondsList,
            Some(59028),
            Some((2020, 6, 28)),
        ),
        (
            IERS_LEAP_DAT,
            "iers_leap_second_dat",
            LeapSecondFileFormat::IersLeapSecondDat,
            Some(61584),
            Some((2027, 6, 28)),
        ),
    ] {
        let parsed = match expected_fmt {
            LeapSecondFileFormat::LeapSecondsList => parse_leap_seconds_list(bytes).unwrap(),
            LeapSecondFileFormat::IersLeapSecondDat => parse_iers_leap_second_dat(bytes).unwrap(),
            _ => unreachable!(),
        };
        assert_eq!(parsed.format, expected_fmt);
        assert_eq!(parsed.expires_mjd, expected_exp_mjd);
        assert_eq!(parsed.expires_date, expected_exp_date);

        let exp_rows = o[key]["rows"].as_array().unwrap();
        assert_eq!(parsed.entries.len(), exp_rows.len());
        for (entry, exp) in parsed.entries.iter().zip(exp_rows) {
            assert_eq!(entry.mjd_utc, exp["mjd"].as_i64().unwrap() as i32);
            assert_eq!(entry.year, exp["year"].as_i64().unwrap() as i32);
            assert_eq!(entry.month, exp["month"].as_u64().unwrap() as u8);
            assert_eq!(entry.day, exp["day"].as_u64().unwrap() as u8);
            assert_eq!(
                entry.tai_utc_s.to_bits(),
                req_hex_bits(&exp["tai_utc_s_bits"])
            );
            if let Some(ntp) = exp.get("ntp_seconds").and_then(Value::as_u64) {
                assert_eq!(entry.ntp_seconds, Some(ntp));
            } else {
                assert_eq!(entry.ntp_seconds, None);
            }
        }
    }

    // Expired NIST file is usable and clearly reports its expiration.
    let expired = parse_leap_seconds_list(NIST_LEAP_EXPIRED).unwrap();
    assert_eq!(expired.is_expired_at_mjd(59028), Some(false));
    assert_eq!(expired.is_expired_at_mjd(61390), Some(true));
    assert_eq!(expired.is_expired_at_jd(2_400_000.5 + 61390.5), Some(true));
    assert_eq!(
        expired.expiration_status_at_mjd(61390),
        LeapSecondExpirationStatus::Expired {
            expires_mjd: 59028,
            days_expired: 2362,
        }
    );
    assert_eq!(
        expired.expiration_status_at_mjd(59028),
        LeapSecondExpirationStatus::Valid { expires_mjd: 59028 }
    );
    let expired_entries = expired.to_leap_second_entries();
    assert_eq!(expired_entries.len(), 28);
    let finals = parse_finals2000a(FINALS2000A_ALL).unwrap();
    let ut1 = finals.to_ut1_entries(&FinalsConversionOptions::default());
    let tables = TimeTables::new(&expired_entries, &ut1).expect("expired table still usable");
    let ts = TimeScales::from_utc_with_tables(2026, 12, 16, 12, 0, 0.0, tables)
        .expect("expired leap table resolves UTC");
    assert!(ts.ut1_degraded.is_none());

    // USNO tai-utc.dat matches ERFA eraDat bits across 1961-2026 (including rubber seconds).
    let tai_utc = parse_tai_utc_dat(USNO_TAI_UTC).expect("parse tai-utc.dat");
    assert_eq!(tai_utc.format, LeapSecondFileFormat::UsnoTaiUtcDat);
    assert_eq!(tai_utc.entries.len(), 41);
    assert_eq!(tai_utc.expires_mjd, None);
    assert_eq!(
        tai_utc.expiration_status_at_mjd(61390),
        LeapSecondExpirationStatus::Unspecified
    );
    assert_eq!(
        tai_utc.to_leap_second_entries(),
        TimeTables::embedded().leap_seconds
    );
    let meta = tai_utc.leap_second_table();
    assert_eq!(meta.first_mjd, 41317);
    assert_eq!(meta.last_mjd, 57754);
    assert_eq!(meta.entries, 28);

    let erfa_utc: Value = serde_json::from_str(ERFA_UTC_JSON).expect("valid erfa_utc.json");
    let mut erfa_checked = 0usize;
    for row in erfa_utc["dat"].as_array().unwrap() {
        let year = row[0].as_i64().unwrap();
        let month = row[1].as_i64().unwrap();
        let day = row[2].as_i64().unwrap();
        let fd = req_f64(&row[3]);
        let mjd_day = req_f64(&row[4]);
        let expected_bits = req_hex_bits(&row[5]);
        if year < 1961 || fd >= 1.0 {
            continue;
        }
        let actual = tai_utc
            .tai_minus_utc_at_mjd(mjd_day + fd)
            .expect("covered by tai-utc.dat");
        assert_eq!(
            actual.to_bits(),
            expected_bits,
            "tai-utc.dat mismatch vs ERFA 2.0.1 eraDat at {year}-{month}-{day} +{fd}"
        );
        erfa_checked += 1;
    }
    assert!(
        erfa_checked >= 300,
        "expected full ERFA 1961-1972 grid, checked {erfa_checked}"
    );
}

#[test]
fn leap_seconds_list_sha1_verification_catches_tampering_and_accepts_short_hex_words() {
    // Missing #h line -> MissingChecksum.
    let without_hash: String = core::str::from_utf8(IERS_LEAP_LIST)
        .unwrap()
        .lines()
        .filter(|l| !l.starts_with("#h"))
        .map(|l| format!("{l}\n"))
        .collect();
    assert_eq!(
        parse_leap_seconds_list(without_hash.as_bytes()),
        Err(EopFileError::MissingChecksum)
    );

    // Tampered data digit -> ChecksumMismatch citing the #h line.
    let tampered_data = core::str::from_utf8(IERS_LEAP_LIST).unwrap().replacen(
        "3692217600      37",
        "3692217600      38",
        1,
    );
    assert!(matches!(
        parse_leap_seconds_list(tampered_data.as_bytes()),
        Err(EopFileError::ChecksumMismatch { line: 120, .. })
    ));

    // Tampered #$ update timestamp -> ChecksumMismatch.
    let tampered_update = core::str::from_utf8(IERS_LEAP_LIST).unwrap().replacen(
        "#$\t3992312697",
        "#$\t3992312698",
        1,
    );
    assert!(matches!(
        parse_leap_seconds_list(tampered_update.as_bytes()),
        Err(EopFileError::ChecksumMismatch { line: 120, .. })
    ));

    // Tampered #@ expiration timestamp -> ChecksumMismatch.
    let tampered_exp = core::str::from_utf8(IERS_LEAP_LIST).unwrap().replacen(
        "#@\t4023129600",
        "#@\t4023129601",
        1,
    );
    assert!(matches!(
        parse_leap_seconds_list(tampered_exp.as_bytes()),
        Err(EopFileError::ChecksumMismatch { line: 120, .. })
    ));

    // Uppercase hex digits in #h are accepted.
    let upper_hex = core::str::from_utf8(IERS_LEAP_LIST)
        .unwrap()
        .replacen("a9bad145", "A9BAD145", 1);
    assert!(parse_leap_seconds_list(upper_hex.as_bytes()).is_ok());

    // Independent FIPS 180-4 SHA-1 vector for ASCII digits "39923126974023129600227206080010":
    //   028bb9c1 050c8841 dc3a07b9 de382376 acdaf3b0
    // The first two 32-bit words are < 0x1000_0000 and omit leading zeros under NIST %x formatting.
    let short_hex_list = concat!(
        "#$ 3992312697\n",
        "#@ 4023129600\n",
        "2272060800 10\n",
        "#h 28bb9c1 50c8841 dc3a07b9 de382376 acdaf3b0\n",
    );
    let parsed = parse_leap_seconds_list(short_hex_list.as_bytes()).expect("valid short-hex #h");
    assert_eq!(parsed.entries.len(), 1);
    assert_eq!(
        parsed.sha1_digest,
        Some([
            0x028b_b9c1,
            0x050c_8841,
            0xdc3a_07b9,
            0xde38_2376,
            0xacda_f3b0,
        ])
    );
}

#[test]
fn parsers_tolerate_crlf_trailing_blanks_and_missing_last_newline() {
    fn mutate_whitespace(bytes: &[u8]) -> Vec<u8> {
        let text = core::str::from_utf8(bytes).unwrap();
        let mut out = String::new();
        let lines: Vec<&str> = text.lines().collect();
        for (i, line) in lines.iter().enumerate() {
            out.push_str(line);
            out.push_str("    ");
            if i + 1 < lines.len() {
                out.push_str("\r\n");
            }
        }
        // Trailing blank line without final newline.
        out.push_str("\r\n   ");
        out.into_bytes()
    }

    assert_eq!(
        parse_finals2000a(&mutate_whitespace(FINALS2000A_ALL)).unwrap(),
        parse_finals2000a(FINALS2000A_ALL).unwrap()
    );
    assert_eq!(
        parse_finals_iau1980(&mutate_whitespace(FINALS_IAU1980)).unwrap(),
        parse_finals_iau1980(FINALS_IAU1980).unwrap()
    );
    assert_eq!(
        parse_eop_20_c04(&mutate_whitespace(EOPC04_20)).unwrap(),
        parse_eop_20_c04(EOPC04_20).unwrap()
    );
    assert_eq!(
        parse_eop_14_c04(&mutate_whitespace(EOPC04_14_IAU2000)).unwrap(),
        parse_eop_14_c04(EOPC04_14_IAU2000).unwrap()
    );
    assert_eq!(
        parse_leap_seconds_list(&mutate_whitespace(IERS_LEAP_LIST)).unwrap(),
        parse_leap_seconds_list(IERS_LEAP_LIST).unwrap()
    );
    assert_eq!(
        parse_iers_leap_second_dat(&mutate_whitespace(IERS_LEAP_DAT)).unwrap(),
        parse_iers_leap_second_dat(IERS_LEAP_DAT).unwrap()
    );
    assert_eq!(
        parse_tai_utc_dat(&mutate_whitespace(USNO_TAI_UTC)).unwrap(),
        parse_tai_utc_dat(USNO_TAI_UTC).unwrap()
    );
}

#[test]
fn parsers_refuse_malformed_records_with_line_numbers_and_keep_blanks_absent() {
    // Non-UTF-8 and empty inputs.
    assert_eq!(parse_finals2000a(&[0xff, 0xfe]), Err(EopFileError::NotUtf8));
    assert_eq!(parse_finals2000a(b"   \r\n  "), Err(EopFileError::Empty));
    assert_eq!(
        parse_eop_20_c04(b"# comment only\n"),
        Err(EopFileError::Empty)
    );
    assert_eq!(parse_eop_14_c04(b"   \n"), Err(EopFileError::Empty));
    assert_eq!(
        parse_iers_leap_second_dat(b"# header\n"),
        Err(EopFileError::Empty)
    );
    assert_eq!(parse_tai_utc_dat(b""), Err(EopFileError::Empty));

    // Malformed finals2000A records report exact 1-based line number.
    let bad_flag = b"261216 61390.00 I  0.089190 0.000043  0.345320 0.000043  I-0.1050881 0.0000142\n261217 61391.00 X  0.088283 0.000041  0.345652 0.000041  I-0.1064926 0.0000156\n";
    assert!(matches!(
        parse_finals2000a(bad_flag),
        Err(EopFileError::MalformedLine { line: 2, .. })
    ));

    let bad_date_mjd =
        b"261216 61391.00 I  0.089190 0.000043  0.345320 0.000043  I-0.1050881 0.0000142\n";
    assert!(matches!(
        parse_finals2000a(bad_date_mjd),
        Err(EopFileError::MalformedLine { line: 1, .. })
    ));

    let bad_nan =
        b"261216 61390.00 I       NaN 0.000043  0.345320 0.000043  I-0.1050881 0.0000142\n";
    assert_eq!(
        parse_finals2000a(bad_nan),
        Err(EopFileError::NonFinite {
            line: 1,
            field: "pm_x_a_arcsec",
        })
    );

    let non_mono = b"261217 61391.00 I  0.088283 0.000041  0.345652 0.000041  I-0.1064926 0.0000156\n261216 61390.00 I  0.089190 0.000043  0.345320 0.000043  I-0.1050881 0.0000142\n";
    assert!(matches!(
        parse_finals2000a(non_mono),
        Err(EopFileError::NonMonotonicEpoch { line: 2, .. })
    ));

    let bad_gap =
        b"261216X61390.00 I  0.089190 0.000043  0.345320 0.000043  I-0.1050881 0.0000142\n";
    assert!(matches!(
        parse_finals2000a(bad_gap),
        Err(EopFileError::MalformedLine { line: 1, .. })
    ));

    // Short finals line with omitted trailing optional columns leaves them None, never 0.0.
    let short_finals =
        b"261216 61390.00 I  0.089190 0.000043  0.345320 0.000043  I-0.1050881 0.0000142";
    let parsed_short = parse_finals2000a(short_finals).unwrap();
    let r = parsed_short.rows[0];
    assert_eq!(r.pm_x_a_arcsec, Some(0.089190));
    assert_eq!(r.ut1_utc_a_s, Some(-0.1050881));
    assert_eq!(r.lod_a_ms, None);
    assert_eq!(r.dx_a_mas, None);
    assert_eq!(r.pm_x_b_arcsec, None);

    // Blank columns in EOP 20 C04 remain None and are skipped under MissingFieldPolicy::SkipRow.
    let c04_with_blanks = concat!(
        "# EOP (IERS) 20 C04\n",
        "2016  12  31   0  57753.00    0.081440    0.263099  -0.4077697                                                                                                                            \n",
    );
    let parsed_c04 = parse_eop_20_c04(c04_with_blanks.as_bytes()).unwrap();
    assert_eq!(parsed_c04.rows[0].ut1_utc_s, Some(-0.4077697));
    assert_eq!(parsed_c04.rows[0].dx_arcsec, None);
    assert_eq!(parsed_c04.rows[0].lod_s, None);
    assert_eq!(parsed_c04.rows[0].pm_x_rate_arcsec_per_day, None);
    let skipped = parsed_c04
        .to_iers2010_samples(
            &C04ConversionOptions::new().with_missing_lod(MissingFieldPolicy::SkipRow),
        )
        .unwrap();
    assert!(skipped.is_empty());

    // Malformed Leap_Second.dat and tai-utc.dat lines report their line numbers.
    assert!(matches!(
        parse_iers_leap_second_dat(
            b"    41317.0    1  1 1972       10\n    41499.0    2  7 1972       11\n"
        ),
        Err(EopFileError::MalformedLine { line: 2, .. })
    ));
    assert!(matches!(
        parse_tai_utc_dat(
            b" 1972 JAN  1 =JD 2441317.5  TAI-UTC= 10.0 S + (MJD - 41317.) X 0.0 S\n bad line\n"
        ),
        Err(EopFileError::MalformedLine { line: 2, .. })
    ));
}

#[test]
fn interpolated_ut1_and_polar_motion_between_rows_match_astropy_bits() {
    let o = oracle();
    let interp = &o["interpolations"];

    let finals_all = parse_finals2000a(FINALS2000A_ALL).unwrap();
    let finals_opts = FinalsConversionOptions::default();
    for case in interp["finals2000A_all"].as_array().unwrap() {
        let mjd_int = case["mjd_int"].as_i64().unwrap() as i32;
        let jd1 = req_f64(&case["jd1_bits"]);
        let jd2 = req_f64(&case["jd2_bits"]);
        let (before, after) = finals_all
            .bracket_iers2010_samples(mjd_int, &finals_opts)
            .expect("bracket finals2000A");
        let (dut1, pm) =
            Iau2006Rotation::interpolate_eop_utc([jd1, jd2], before, after).expect("interpolate");
        let label = case["label"].as_str().unwrap();
        assert_eq!(
            dut1.to_bits(),
            req_hex_bits(&case["dut1_s_bits"]),
            "finals2000A {label} dut1"
        );
        assert_eq!(
            pm.xp_rad.to_bits(),
            req_hex_bits(&case["xp_rad_bits"]),
            "finals2000A {label} xp"
        );
        assert_eq!(
            pm.yp_rad.to_bits(),
            req_hex_bits(&case["yp_rad_bits"]),
            "finals2000A {label} yp"
        );
    }

    let c04_20 = parse_eop_20_c04(EOPC04_20).unwrap();
    let c04_opts = C04ConversionOptions::default();
    for case in interp["eopc04_20"].as_array().unwrap() {
        let mjd_int = case["mjd_int"].as_i64().unwrap() as i32;
        let jd1 = req_f64(&case["jd1_bits"]);
        let jd2 = req_f64(&case["jd2_bits"]);
        let (before, after) = c04_20
            .bracket_iers2010_samples(mjd_int, &c04_opts)
            .expect("bracket EOP 20 C04");
        let (dut1, pm) =
            Iau2006Rotation::interpolate_eop_utc([jd1, jd2], before, after).expect("interpolate");
        let label = case["label"].as_str().unwrap();
        assert_eq!(
            dut1.to_bits(),
            req_hex_bits(&case["dut1_s_bits"]),
            "eopc04_20 {label} dut1"
        );
        assert_eq!(
            pm.xp_rad.to_bits(),
            req_hex_bits(&case["xp_rad_bits"]),
            "eopc04_20 {label} xp"
        );
        assert_eq!(
            pm.yp_rad.to_bits(),
            req_hex_bits(&case["yp_rad_bits"]),
            "eopc04_20 {label} yp"
        );
    }

    let c04_14 = parse_eop_14_c04(EOPC04_14_IAU2000).unwrap();
    for case in interp["eopc04_14_iau2000"].as_array().unwrap() {
        let mjd_int = case["mjd_int"].as_i64().unwrap() as i32;
        let jd1 = req_f64(&case["jd1_bits"]);
        let jd2 = req_f64(&case["jd2_bits"]);
        let (before, after) = c04_14
            .bracket_iers2010_samples(mjd_int, &c04_opts)
            .expect("bracket EOP 14 C04");
        let (dut1, pm) =
            Iau2006Rotation::interpolate_eop_utc([jd1, jd2], before, after).expect("interpolate");
        let label = case["label"].as_str().unwrap();
        assert_eq!(
            dut1.to_bits(),
            req_hex_bits(&case["dut1_s_bits"]),
            "eopc04_14 {label} dut1"
        );
        assert_eq!(
            pm.xp_rad.to_bits(),
            req_hex_bits(&case["xp_rad_bits"]),
            "eopc04_14 {label} xp"
        );
        assert_eq!(
            pm.yp_rad.to_bits(),
            req_hex_bits(&case["yp_rad_bits"]),
            "eopc04_14 {label} yp"
        );
    }
}

#[test]
fn leap_second_interpolation_is_continuous_in_ut1_minus_tai_across_providers() {
    let finals = parse_finals2000a(FINALS2000A_ALL).unwrap();
    let leaps = parse_leap_seconds_list(IERS_LEAP_LIST).unwrap();
    let leap_entries = leaps.to_leap_second_entries();
    let opts = FinalsConversionOptions::default();

    // 1. TimeTables (Skyfield delta-T = TT - UT1 = 32.184 - (UT1 - TAI)).
    let ut1_entries = finals.to_ut1_entries(&opts);
    let tables = TimeTables::new(&leap_entries, &ut1_entries).unwrap();
    let epochs = [
        (2016, 12, 31, 23, 59, 59.5),
        (2016, 12, 31, 23, 59, 60.0),
        (2016, 12, 31, 23, 59, 60.5),
        (2017, 1, 1, 0, 0, 0.0),
        (2017, 1, 1, 0, 0, 0.5),
    ];
    let scales: Vec<TimeScales> = epochs
        .iter()
        .map(|&(y, m, d, h, min, s)| {
            TimeScales::from_utc_with_tables(y, m, d, h, min, s, tables).unwrap()
        })
        .collect();
    for pair in scales.windows(2) {
        let dut1_s = ((pair[1].jd_whole - pair[0].jd_whole)
            + (pair[1].ut1_fraction - pair[0].ut1_fraction))
            * 86_400.0;
        // Each 0.5 SI-second step advances UT1 by ~0.5 s (never jumping by 1 s).
        assert!(
            (dut1_s - 0.5).abs() < 1.0e-5,
            "UT1 step across leap second must be continuous: got {dut1_s} s"
        );
    }

    // 2. Iers2010EarthOrientationProvider (4-point Hermite with leap unwrapping).
    let iers2010 = finals
        .to_iers2010_provider_with_leap_seconds(leap_entries.clone(), &opts)
        .unwrap();
    let iers_epochs = [
        (57753, 86_399.5),
        (57753, 86_400.0),
        (57753, 86_400.5),
        (57754, 0.0),
        (57754, 0.5),
    ];
    let iers_ut1: Vec<TimeScales> = iers_epochs
        .iter()
        .map(|&(mjd, sec)| {
            iers2010
                .orientation_at_utc_mjd(mjd, sec)
                .unwrap()
                .time_scales()
        })
        .collect();
    for pair in iers_ut1.windows(2) {
        let dut1_s = ((pair[1].jd_whole - pair[0].jd_whole)
            + (pair[1].ut1_fraction - pair[0].ut1_fraction))
            * 86_400.0;
        assert!(
            (dut1_s - 0.5).abs() < 1.0e-5,
            "Iers2010 UT1 step across leap second must be continuous: got {dut1_s} s"
        );
    }

    // 3. Hypothetical future leap second supplied via a newer leap-second table:
    // TAI-UTC steps 37 -> 38 at MJD 62000, UT1-UTC jumps -0.500 -> +0.499.
    let mut future_leaps = leap_entries.clone();
    future_leaps.push(LeapSecondEntry {
        mjd: 62_000,
        tai_utc: 38.0,
    });
    let future_samples = vec![
        Iers2010EopSample {
            mjd_utc: 61_998,
            xp_arcsec: 0.1,
            yp_arcsec: 0.3,
            ut1_minus_utc_s: -0.499,
            lod_s: 0.001,
            dx_arcsec: 0.0,
            dy_arcsec: 0.0,
            pole_rates_rad_s: None,
        },
        Iers2010EopSample {
            mjd_utc: 61_999,
            xp_arcsec: 0.101,
            yp_arcsec: 0.301,
            ut1_minus_utc_s: -0.500,
            lod_s: 0.001,
            dx_arcsec: 0.0,
            dy_arcsec: 0.0,
            pole_rates_rad_s: None,
        },
        Iers2010EopSample {
            mjd_utc: 62_000,
            xp_arcsec: 0.102,
            yp_arcsec: 0.302,
            ut1_minus_utc_s: 0.499,
            lod_s: 0.001,
            dx_arcsec: 0.0,
            dy_arcsec: 0.0,
            pole_rates_rad_s: None,
        },
        Iers2010EopSample {
            mjd_utc: 62_001,
            xp_arcsec: 0.103,
            yp_arcsec: 0.303,
            ut1_minus_utc_s: 0.498,
            lod_s: 0.001,
            dx_arcsec: 0.0,
            dy_arcsec: 0.0,
            pole_rates_rad_s: None,
        },
    ];
    let future_provider = Iers2010EarthOrientationProvider::new_with_leap_seconds(
        future_samples.clone(),
        future_leaps.clone(),
    )
    .unwrap();
    // MJD 61999 has 86401 seconds with the future leap table.
    let pre = future_provider
        .orientation_at_utc_mjd(61_999, 86_399.5)
        .unwrap()
        .time_scales();
    let during = future_provider
        .orientation_at_utc_mjd(61_999, 86_400.5)
        .unwrap()
        .time_scales();
    let post = future_provider
        .orientation_at_utc_mjd(62_000, 0.5)
        .unwrap()
        .time_scales();
    for pair in [[pre, during], [during, post]] {
        let dut1_s = ((pair[1].jd_whole - pair[0].jd_whole)
            + (pair[1].ut1_fraction - pair[0].ut1_fraction))
            * 86_400.0;
        assert!(
            (dut1_s - 1.0).abs() < 1.0e-5,
            "future leap-second UT1 step must be ~1.0 s, got {dut1_s} s"
        );
    }

    // Iau2006Rotation with the same future leap table interpolates UT1-TAI continuously too.
    let (dut1_mid, _) = Iau2006Rotation::interpolate_eop_utc_with_leap_seconds(
        [2_400_000.5 + 61_999.0, 0.5],
        future_samples[1],
        future_samples[2],
        &future_leaps,
    )
    .unwrap();
    assert!((dut1_mid - (-0.5005)).abs() < 1.0e-12);
}

#[test]
fn outside_coverage_and_final_vs_predicted_controls() {
    let finals = parse_finals2000a(FINALS2000A_ALL).unwrap();
    let leaps = parse_leap_seconds_list(IERS_LEAP_LIST)
        .unwrap()
        .to_leap_second_entries();

    // Excluding predictions stops coverage at MJD 61391 (2026-12-17, last 'I' row).
    let finals_only_opts = FinalsConversionOptions::new().with_include_predictions(false);
    let ut1_final_only = finals.to_ut1_entries(&finals_only_opts);
    assert_eq!(ut1_final_only.last().unwrap().mjd, 61391);
    let final_tables = TimeTables::new(&leaps, &ut1_final_only).unwrap();

    // MJD 61392 (2026-12-18) is outside strict coverage when predictions are excluded.
    assert_eq!(
        TimeScales::from_utc_with_tables(2026, 12, 18, 0, 0, 0.0, final_tables),
        Err(CoverageError::OutsideCoverage(DegradeReason::AfterCoverage))
    );
    // Before table start (MJD 57750, 2016-12-28) returns BeforeCoverage.
    assert_eq!(
        TimeScales::from_utc_with_tables(2016, 12, 28, 0, 0, 0.0, final_tables),
        Err(CoverageError::OutsideCoverage(
            DegradeReason::BeforeCoverage
        ))
    );
    // Permissive returns degraded long-term value with explicit DegradeReason.
    let permissive_after = TimeScales::from_utc_validated_with_tables(
        2026,
        12,
        18,
        0,
        0,
        0.0,
        ValidityMode::Permissive,
        final_tables,
    )
    .unwrap();
    assert_eq!(
        permissive_after.degraded,
        Some(DegradeReason::AfterCoverage)
    );
    assert_eq!(
        permissive_after.value.ut1_degraded,
        Some(DegradeReason::AfterCoverage)
    );

    // Including predictions allows interpolating smoothly across final MJD 61391 -> predicted MJD 61392.
    let with_pred_opts = FinalsConversionOptions::new().with_include_predictions(true);
    let ut1_with_pred = finals.to_ut1_entries(&with_pred_opts);
    assert_eq!(ut1_with_pred.last().unwrap().mjd, 61593);
    let pred_tables = TimeTables::new(&leaps, &ut1_with_pred).unwrap();
    let across_seam = TimeScales::from_utc_with_tables(2026, 12, 17, 12, 0, 0.0, pred_tables)
        .expect("final-to-predicted seam in coverage");
    assert_eq!(across_seam.ut1_degraded, None);

    // Iers2010EarthOrientationProvider obeys the same Strict vs Permissive contract.
    let iers_strict = finals.to_iers2010_provider(&finals_only_opts).unwrap();
    assert_eq!(
        iers_strict.orientation_at_utc_mjd(61392, 0.0),
        Err(FrameTransformError::Ut1OutsideCoverage {
            reason: DegradeReason::AfterCoverage
        })
    );
    let iers_perm = iers_strict.with_validity(ValidityMode::Permissive);
    assert_eq!(
        iers_perm
            .orientation_at_utc_mjd(61392, 0.0)
            .unwrap()
            .ut1_degraded(),
        Some(DegradeReason::AfterCoverage)
    );

    // prefer_bulletin_b true vs false changes MJD 61345 (where Bulletin B and A differ).
    let bull_b =
        finals.to_ut1_entries(&FinalsConversionOptions::new().with_prefer_bulletin_b(true));
    let bull_a =
        finals.to_ut1_entries(&FinalsConversionOptions::new().with_prefer_bulletin_b(false));
    let b_61345 = bull_b.iter().find(|e| e.mjd == 61345).unwrap().ut1_utc;
    let a_61345 = bull_a.iter().find(|e| e.mjd == 61345).unwrap().ut1_utc;
    assert_eq!(b_61345, -0.0546810);
    assert_eq!(a_61345, -0.0547092);
    assert_ne!(b_61345.to_bits(), a_61345.to_bits());
}

#[test]
fn newer_table_updates_ut1_gmst_and_gcrs_to_itrs_while_default_keeps_embedded_bits() {
    // Capture default embedded bits before loading any external table.
    let default_j2000_ts = TimeScales::from_utc(2000, 1, 1, 12, 0, 0.0).unwrap();
    let default_2026_ts = TimeScales::from_utc(2026, 12, 16, 12, 0, 0.0).unwrap();
    let default_2026_gmst = greenwich_mean_sidereal_time_radians(&default_2026_ts).unwrap();
    let default_2026_rot = gcrs_to_itrs_matrix(&default_2026_ts).unwrap();
    let default_2026_eo = EarthOrientation::from_utc(2026, 12, 16, 12, 0, 0.0).unwrap();

    // Verify default 2000-01-01 12:00:00 UTC keeps today's pinned Skyfield 1.54 bits.
    assert_eq!(
        default_j2000_ts.tt_fraction.to_bits(),
        0x3f48_57a5_f913_84a8
    );
    assert_eq!(
        default_j2000_ts.ut1_fraction.to_bits(),
        0x3ed1_3c47_4fcb_1480
    );

    // Load newer finals2000A.all + leap-seconds.list into TimeTables.
    let finals = parse_finals2000a(FINALS2000A_ALL).unwrap();
    let leaps = parse_leap_seconds_list(IERS_LEAP_LIST)
        .unwrap()
        .to_leap_second_entries();
    let opts = FinalsConversionOptions::default();
    let ut1_entries = finals.to_ut1_entries(&opts);
    let tables = TimeTables::new(&leaps, &ut1_entries).unwrap();

    let updated_2026_ts =
        TimeScales::from_utc_with_tables(2026, 12, 16, 12, 0, 0.0, tables).unwrap();
    let updated_2026_gmst = greenwich_mean_sidereal_time_radians(&updated_2026_ts).unwrap();
    let updated_2026_rot = gcrs_to_itrs_matrix(&updated_2026_ts).unwrap();

    // TT and TDB depend only on UTC and leap seconds, so they match bit for bit.
    assert_eq!(
        updated_2026_ts.jd_tt.to_bits(),
        default_2026_ts.jd_tt.to_bits()
    );
    assert_eq!(
        updated_2026_ts.jd_tdb.to_bits(),
        default_2026_ts.jd_tdb.to_bits()
    );

    // UT1 shifts by the ~-104.5 ms difference between the newer IERS measurement
    // (-0.1058 s) and the older embedded prediction (-0.0013 s).
    let dut1_shift_s = ((updated_2026_ts.jd_whole - default_2026_ts.jd_whole)
        + (updated_2026_ts.ut1_fraction - default_2026_ts.ut1_fraction))
        * 86_400.0;
    assert!(
        (dut1_shift_s - (-0.1045)).abs() < 0.002,
        "expected ~-0.1045 s UT1 shift, got {dut1_shift_s} s"
    );

    // GMST shifts by dUT1 * sidereal-to-solar rate * 2pi / 86400.
    let expected_dgmst = dut1_shift_s * 1.002_737_811_911_354_6 * core::f64::consts::TAU / 86_400.0;
    let actual_dgmst = updated_2026_gmst - default_2026_gmst;
    assert!(
        (actual_dgmst - expected_dgmst).abs() < 1.0e-12,
        "GMST shift {actual_dgmst} vs expected {expected_dgmst}"
    );

    // Rotating an equatorial LEO radius vector reflects the exact Earth-rotation shift.
    let r_gcrs = [7000.0_f64, 0.0, 0.0];
    let mul = |m: [[f64; 3]; 3], v: [f64; 3]| {
        [
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
        ]
    };
    let p_default = mul(default_2026_rot, r_gcrs);
    let p_updated = mul(updated_2026_rot, r_gcrs);
    let dx = p_updated[0] - p_default[0];
    let dy = p_updated[1] - p_default[1];
    let dz = p_updated[2] - p_default[2];
    let diff_km = (dx * dx + dy * dy + dz * dz).sqrt();
    let expected_arc_km = 7000.0 * expected_dgmst.abs();
    assert!(
        (diff_km - expected_arc_km).abs() < 1.0e-3,
        "GCRS->ITRS shift {diff_km} km vs expected {expected_arc_km} km"
    );

    // Epoch past the embedded table end (MJD 61589 = 2027-07-03):
    // 2027-07-05 12:00:00 UTC (MJD 61591.5) is refused by default strict mode,
    // but in coverage and valid with the newer loaded table!
    assert_eq!(
        TimeScales::from_utc_validated(2027, 7, 5, 12, 0, 0.0, ValidityMode::Strict),
        Err(CoverageError::OutsideCoverage(DegradeReason::AfterCoverage))
    );
    let post_embedded_ts =
        TimeScales::from_utc_with_tables(2027, 7, 5, 12, 0, 0.0, tables).unwrap();
    assert_eq!(post_embedded_ts.ut1_degraded, None);
    let post_gmst = greenwich_mean_sidereal_time_radians(&post_embedded_ts).unwrap();
    let post_rot = gcrs_to_itrs_matrix(&post_embedded_ts).unwrap();
    assert!(post_gmst.is_finite() && post_rot[0][0].is_finite());

    // PolarMotionSeriesEarthOrientationProvider backed by the loaded table also covers 2027-07-05.
    let pm_provider: PolarMotionSeriesEarthOrientationProvider = finals
        .to_polar_motion_provider(leaps.clone(), &opts)
        .unwrap();
    let tdb_s =
        (post_embedded_ts.jd_whole - 2_451_545.0 + post_embedded_ts.tdb_fraction) * 86_400.0;
    let pm_eo = pm_provider.orientation_at_tdb_seconds(tdb_s).unwrap();
    assert_eq!(pm_eo.ut1_degraded(), None);
    assert_ne!(pm_eo.polar_motion(), PolarMotion::ZERO);

    // Default embedded path remains bit-identical after loading external tables.
    assert_eq!(
        TimeScales::from_utc(2026, 12, 16, 12, 0, 0.0).unwrap(),
        default_2026_ts
    );
    assert_eq!(
        greenwich_mean_sidereal_time_radians(&default_2026_ts)
            .unwrap()
            .to_bits(),
        default_2026_gmst.to_bits()
    );
    assert_eq!(
        EarthOrientation::from_utc(2026, 12, 16, 12, 0, 0.0).unwrap(),
        default_2026_eo
    );

    // EOP 20 C04 also builds working Iers2010 and PolarMotionSeries providers with pole rates.
    let c04_20 = parse_eop_20_c04(EOPC04_20).unwrap();
    let c04_samples = c04_20
        .to_iers2010_samples(&C04ConversionOptions::default())
        .unwrap();
    assert!(c04_samples.iter().all(|s| s.pole_rates_rad_s.is_some()));
    let c04_provider = c04_20
        .to_iers2010_provider_with_leap_seconds(leaps.clone(), &C04ConversionOptions::default())
        .unwrap();
    let c04_eo = c04_provider
        .orientation_at_utc_mjd(61360, 43_200.0)
        .unwrap();
    assert_eq!(c04_eo.ut1_degraded(), None);

    let c04_pm_provider = c04_20.to_polar_motion_provider(leaps).unwrap();
    let c04_tdb_s = (c04_eo.time_scales().jd_whole - 2_451_545.0
        + c04_eo.time_scales().tdb_fraction)
        * 86_400.0;
    let c04_pm_eo = c04_pm_provider
        .orientation_at_tdb_seconds(c04_tdb_s)
        .unwrap();
    assert_eq!(c04_pm_eo.ut1_degraded(), None);
}

#[test]
fn c04_12h_series_parses_and_refuses_midnight_only_conversions() {
    let c04_12h = concat!(
        "# EOP (IERS) 20 C04 TIME SERIES  consistent with ITRF 2020 - sampled at 12h UTC\n",
        "2026  11  16  12  61360.50    0.119000    0.327500  -0.0712000    0.000455   -0.000155   -0.001300    0.000880   0.0012000    0.000041    0.000042   0.0000269    0.001692    0.000589    0.000097    0.000068   0.0000140\n",
        "2026  11  17  12  61361.50    0.117600    0.328400  -0.0725000    0.000420   -0.000180   -0.001200    0.001000   0.0014000    0.000041    0.000041   0.0001060    0.001696    0.000590    0.000108    0.000066   0.0000139\n",
    );
    let table = parse_eop_20_c04(c04_12h.as_bytes()).unwrap();
    assert_eq!(table.rows.len(), 2);
    assert_eq!(table.rows[0].hour, 12);
    assert_eq!(table.rows[0].mjd, 61360.5);
    assert_eq!(table.rows[0].mjd_utc, 61360);

    // Midnight-keyed conversions refuse 12h UTC tables instead of truncating.
    assert!(matches!(
        table.to_ut1_entries(),
        Err(EopFileError::Conversion { .. })
    ));
    assert!(matches!(
        table.to_iers2010_samples(&C04ConversionOptions::default()),
        Err(EopFileError::Conversion { .. })
    ));

    // PolarMotionSample carries continuous TDB seconds and accepts 12h UTC rows cleanly.
    let leaps = TimeTables::embedded().leap_seconds;
    let pm_samples = table.to_polar_motion_samples(leaps).unwrap();
    assert_eq!(pm_samples.len(), 2);
    assert!(
        (pm_samples[1].epoch_tdb_seconds - pm_samples[0].epoch_tdb_seconds - 86_400.0).abs()
            < 1.0e-3
    );
}

#[test]
fn ut1_entry_and_iers2010_samples_match_embedded_skyfield_and_orekit_bits() {
    let finals = parse_finals2000a(FINALS2000A_ALL).unwrap();
    let leaps = parse_leap_seconds_list(IERS_LEAP_LIST)
        .unwrap()
        .to_leap_second_entries();

    // Bulletin A UT1-UTC matches embedded UT1_DATA bit-for-bit across the 2017 leap second,
    // so TimeScales::from_utc_with_tables matches Skyfield 1.54 (TimeScales::from_utc) bit for bit.
    let entries =
        finals.to_ut1_entries(&FinalsConversionOptions::new().with_prefer_bulletin_b(false));
    let m57753 = entries.iter().find(|e| e.mjd == 57753).unwrap();
    let m57754 = entries.iter().find(|e| e.mjd == 57754).unwrap();
    assert_eq!(
        *m57753,
        Ut1Entry {
            mjd: 57753,
            ut1_utc: -0.4077601,
        }
    );
    assert_eq!(
        *m57754,
        Ut1Entry {
            mjd: 57754,
            ut1_utc: 0.5912821,
        }
    );
    let tables = TimeTables::new(&leaps, &entries).unwrap();
    for (y, m, d, h, min, s) in [
        (2016, 12, 31, 12, 0, 0.0),
        (2016, 12, 31, 23, 59, 60.5),
        (2017, 1, 1, 6, 0, 0.0),
    ] {
        let from_file = TimeScales::from_utc_with_tables(y, m, d, h, min, s, tables).unwrap();
        let embedded = TimeScales::from_utc(y, m, d, h, min, s).unwrap();
        assert_eq!(from_file.jd_whole.to_bits(), embedded.jd_whole.to_bits());
        assert_eq!(
            from_file.ut1_fraction.to_bits(),
            embedded.ut1_fraction.to_bits()
        );
        assert_eq!(
            from_file.tt_fraction.to_bits(),
            embedded.tt_fraction.to_bits()
        );
        assert_eq!(
            from_file.tdb_fraction.to_bits(),
            embedded.tdb_fraction.to_bits()
        );
    }

    // Bulletin B combined samples at MJD 57751..57756 match the pinned Orekit 13.1.10
    // Iers2010EopSample rows bit for bit on all six daily EOP fields.
    let orekit_fixture = include_str!("fixtures/earth_orientation/iers2010.txt");
    let samples = finals
        .to_iers2010_samples(&FinalsConversionOptions::default())
        .unwrap();
    let mut matched = 0usize;
    for line in orekit_fixture.lines() {
        let mut parts = line.split_whitespace();
        if parts.next() != Some("sample") {
            continue;
        }
        let vals: Vec<f64> = parts.map(|s| s.parse().unwrap()).collect();
        let mjd = vals[0] as i32;
        if !(57751..=57756).contains(&mjd) {
            continue;
        }
        let raw_row = finals.rows.iter().find(|r| r.mjd_utc == mjd).unwrap();
        let actual = samples.iter().find(|s| s.mjd_utc == mjd).unwrap();
        assert_eq!(
            actual.xp_arcsec.to_bits(),
            vals[1].to_bits(),
            "MJD {mjd} xp"
        );
        assert_eq!(
            actual.yp_arcsec.to_bits(),
            vals[2].to_bits(),
            "MJD {mjd} yp"
        );
        assert_eq!(
            actual.ut1_minus_utc_s.to_bits(),
            vals[3].to_bits(),
            "MJD {mjd} ut1"
        );
        assert_eq!(actual.lod_s.to_bits(), vals[4].to_bits(), "MJD {mjd} lod");
        // `iers2010.txt` stores Orekit's `dx_mas * (ARCSEC_TO_RAD / 1000.0)` divided back by
        // `ARCSEC_TO_RAD`, whereas `to_iers2010_samples` converts `dx_mas * 1e-3` directly.
        let arcsec_to_rad = core::f64::consts::TAU / 1_296_000.0;
        let mas_to_rad = arcsec_to_rad / 1000.0;
        let orekit_dx = (raw_row.dx_b_mas.unwrap() * mas_to_rad) / arcsec_to_rad;
        let orekit_dy = (raw_row.dy_b_mas.unwrap() * mas_to_rad) / arcsec_to_rad;
        assert_eq!(
            orekit_dx.to_bits(),
            vals[5].to_bits(),
            "MJD {mjd} orekit dx"
        );
        assert_eq!(
            orekit_dy.to_bits(),
            vals[6].to_bits(),
            "MJD {mjd} orekit dy"
        );
        assert_eq!(
            actual.dx_arcsec.to_bits(),
            (raw_row.dx_b_mas.unwrap() * 1.0e-3).to_bits(),
            "MJD {mjd} dx"
        );
        assert_eq!(
            actual.dy_arcsec.to_bits(),
            (raw_row.dy_b_mas.unwrap() * 1.0e-3).to_bits(),
            "MJD {mjd} dy"
        );
        matched += 1;
    }
    assert_eq!(matched, 6);
}

#[test]
fn loaded_finals2000a_and_leap_second_files_match_skyfield_bits() {
    let data: Value = serde_json::from_str(SKYFIELD_FINALS_JSON).unwrap();
    let ut1 = parse_finals2000a(FINALS2000A_ALL)
        .unwrap()
        .to_ut1_entries(&FinalsConversionOptions::default());
    let file_leaps = parse_leap_seconds_list(IERS_LEAP_LIST)
        .unwrap()
        .to_leap_second_entries();
    let cases = data["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 7);
    for leaps in [TimeTables::embedded().leap_seconds, file_leaps.as_slice()] {
        let tables = TimeTables::new(leaps, &ut1).unwrap();
        for case in cases {
            let utc = case["utc"].as_array().unwrap();
            let field = |index: usize| utc[index].as_i64().unwrap() as i32;
            let scales = TimeScales::from_utc_with_tables(
                field(0),
                field(1),
                field(2),
                field(3),
                field(4),
                utc[5].as_f64().unwrap(),
                tables,
            )
            .unwrap();
            assert_eq!(scales.ut1_degraded, None, "{utc:?}");
            for (name, value) in [
                ("tt_bits", scales.jd_tt),
                ("ut1_bits", scales.jd_ut1),
                ("ut1_fraction_bits", scales.ut1_fraction),
            ] {
                let expected = opt_hex_bits(&case[name]).unwrap();
                assert_eq!(value.to_bits(), expected, "{utc:?} {name}");
            }
        }
    }
}

#[test]
fn eop_20_c04_extends_ut1_and_polar_motion_back_to_1962() {
    let c04 = parse_eop_20_c04(EOPC04_20).expect("parse EOP 20 C04 with 1962 rows");
    assert_eq!(c04.rows.first().unwrap().mjd_utc, 37665);

    let ut1_all = c04.to_ut1_entries().expect("0h UTC C04 UT1 entries");
    assert_eq!(ut1_all.first().unwrap().mjd, 37665);

    let ut1_1962_only: Vec<Ut1Entry> = ut1_all.iter().copied().filter(|e| e.mjd <= 37669).collect();
    assert_eq!(ut1_1962_only.len(), 5);

    // Built-in strict UTC refuses 1962 because embedded UT1 starts on 1973-01-02 (MJD 41684).
    assert_eq!(
        TimeScales::from_utc_validated(1962, 1, 1, 12, 0, 0.0, ValidityMode::Strict),
        Err(CoverageError::OutsideCoverage(
            DegradeReason::BeforeCoverage
        ))
    );

    let leap_sources = [
        ("embedded", TimeTables::embedded().leap_seconds.to_vec()),
        (
            "leap-seconds.list",
            parse_leap_seconds_list(IERS_LEAP_LIST)
                .unwrap()
                .to_leap_second_entries(),
        ),
        (
            "Leap_Second.dat",
            parse_iers_leap_second_dat(IERS_LEAP_DAT)
                .unwrap()
                .to_leap_second_entries(),
        ),
        (
            "tai-utc.dat",
            parse_tai_utc_dat(USNO_TAI_UTC)
                .unwrap()
                .to_leap_second_entries(),
        ),
    ];

    // Pin 1962-01-01 0h and 12h TAI-UTC against ERFA 2.0.1 `eraDat` (`erfa_utc.json`).
    let erfa_utc: Value = serde_json::from_str(ERFA_UTC_JSON).unwrap();
    let erfa_dat = |y: i64, m: i64, d: i64, fd: f64| -> f64 {
        for row in erfa_utc["dat"].as_array().unwrap() {
            if row[0].as_i64() == Some(y)
                && row[1].as_i64() == Some(m)
                && row[2].as_i64() == Some(d)
                && req_f64(&row[3]) == fd
            {
                return req_f64(&row[5]);
            }
        }
        panic!("missing ERFA eraDat row for {y}-{m:02}-{d:02} +{fd}");
    };
    let dat_1962_0h = erfa_dat(1962, 1, 1, 0.0);
    let dat_1962_12h = erfa_dat(1962, 1, 1, 0.5);

    for (source_name, leaps) in &leap_sources {
        // Full excerpt extends UT1 coverage back to 1962-01-01 (MJD 37665).
        let tables = TimeTables::new(leaps, &ut1_all).expect(source_name);
        assert_eq!(tables.ut1_coverage().first_mjd, 37665, "{source_name}");
        assert_eq!(
            tables.ut1_coverage().entries,
            ut1_all.len(),
            "{source_name}"
        );

        // A pre-1972-only EOP 20 C04 slice also builds valid TimeTables.
        let tables_1962 = TimeTables::new(leaps, &ut1_1962_only).expect(source_name);
        assert_eq!(tables_1962.ut1_coverage().first_mjd, 37665, "{source_name}");
        assert_eq!(tables_1962.ut1_coverage().last_mjd, 37669, "{source_name}");
        assert_eq!(tables_1962.ut1_coverage().entries, 5, "{source_name}");

        // 1962-01-01 00:00:00 and 12:00:00 UTC are in strict coverage and match ERFA TT & C04 UT1.
        let ts_0h = TimeScales::from_utc_with_tables(1962, 1, 1, 0, 0, 0.0, tables).unwrap();
        let ts_12h = TimeScales::from_utc_with_tables(1962, 1, 1, 12, 0, 0.0, tables).unwrap();
        assert_eq!(ts_0h.ut1_degraded, None, "{source_name}");
        assert_eq!(ts_12h.ut1_degraded, None, "{source_name}");

        let tt_minus_utc_0h = ((ts_0h.jd_whole - 2_437_665.5) + ts_0h.tt_fraction) * 86_400.0;
        let tt_minus_utc_12h = ((ts_12h.jd_whole - 2_437_666.0) + ts_12h.tt_fraction) * 86_400.0;
        assert!(
            (tt_minus_utc_0h - (dat_1962_0h + 32.184)).abs() < 1.0e-11,
            "{source_name} 0h TT-UTC: {tt_minus_utc_0h}"
        );
        assert!(
            (tt_minus_utc_12h - (dat_1962_12h + 32.184)).abs() < 1.0e-11,
            "{source_name} 12h TT-UTC: {tt_minus_utc_12h}"
        );

        let ut1_minus_utc_0h = ((ts_0h.jd_whole - 2_437_665.5) + ts_0h.ut1_fraction) * 86_400.0;
        let ut1_minus_utc_12h = ((ts_12h.jd_whole - 2_437_666.0) + ts_12h.ut1_fraction) * 86_400.0;
        assert!(
            (ut1_minus_utc_0h - 0.032_633_8).abs() < 1.0e-7,
            "{source_name} 0h UT1-UTC: {ut1_minus_utc_0h}"
        );
        assert!(
            (ut1_minus_utc_12h - 0.032_344_25).abs() < 1.0e-6,
            "{source_name} 12h UT1-UTC: {ut1_minus_utc_12h}"
        );

        // Continuous scales and GLONASST also resolve in 1962 through TimeTables.
        let tai_12h = TimeScales::from_scale_with_tables(
            TimeScale::Tai,
            1962,
            1,
            1,
            12,
            0,
            dat_1962_12h,
            tables,
        )
        .expect("1962 TAI via TimeTables");
        assert_eq!(tai_12h.ut1_degraded, None);
        assert!(
            (((tai_12h.jd_whole - ts_12h.jd_whole) + (tai_12h.ut1_fraction - ts_12h.ut1_fraction))
                * 86_400.0)
                .abs()
                < 1.0e-10
        );
        let glo_12h =
            TimeScales::from_scale_with_tables(TimeScale::Glonasst, 1962, 1, 1, 15, 0, 0.0, tables)
                .expect("1962 GLONASST via TimeTables");
        assert_eq!(glo_12h.jd_ut1.to_bits(), ts_12h.jd_ut1.to_bits());

        // Pre-1960 UTC remains refused as OutOfRange.
        assert_eq!(
            TimeScales::from_utc_with_tables(1959, 12, 31, 23, 59, 59.0, tables),
            Err(CoverageError::InvalidInput {
                field: "leap_seconds",
                kind: TimeScaleInputErrorKind::OutOfRange,
            })
        );

        // UT1 is continuous across the 1971-12-31 -> 1972-01-01 +0.107758 s transition.
        let pre_1972 =
            TimeScales::from_utc_with_tables(1971, 12, 31, 23, 59, 59.5, tables).unwrap();
        let step_1972 =
            TimeScales::from_utc_with_tables(1971, 12, 31, 23, 59, 60.05, tables).unwrap();
        let post_1972 = TimeScales::from_utc_with_tables(1972, 1, 1, 0, 0, 0.0, tables).unwrap();
        let dt_ut1_a = ((step_1972.jd_whole - pre_1972.jd_whole)
            + (step_1972.ut1_fraction - pre_1972.ut1_fraction))
            * 86_400.0;
        let dt_ut1_b = ((post_1972.jd_whole - step_1972.jd_whole)
            + (post_1972.ut1_fraction - step_1972.ut1_fraction))
            * 86_400.0;
        assert!(
            (dt_ut1_a - 0.55).abs() < 1.0e-4,
            "{source_name}: {dt_ut1_a}"
        );
        assert!(
            (dt_ut1_b - 0.057_758).abs() < 1.0e-4,
            "{source_name}: {dt_ut1_b}"
        );

        // PolarMotionSeries preserves all 1962-1971 rows and evaluates 1962 TDB epochs cleanly.
        let pm_samples = c04.to_polar_motion_samples(leaps).unwrap();
        assert_eq!(pm_samples.len(), c04.rows.len(), "{source_name}");
        let pm_provider = c04.to_polar_motion_provider(leaps.clone()).unwrap();
        let tdb_1962_12h = (ts_12h.jd_whole - 2_451_545.0 + ts_12h.tdb_fraction) * 86_400.0;
        let pm_eo = pm_provider
            .orientation_at_tdb_seconds(tdb_1962_12h)
            .unwrap();
        assert_eq!(pm_eo.ut1_degraded(), None, "{source_name}");
        let arcsec_to_rad = core::f64::consts::TAU / 1_296_000.0;
        assert!(
            (pm_eo.polar_motion().xp_rad / arcsec_to_rad - (-0.014_300)).abs() < 1.0e-6,
            "{source_name} xp"
        );
        assert!(
            (pm_eo.polar_motion().yp_rad / arcsec_to_rad - 0.213_550).abs() < 1.0e-6,
            "{source_name} yp"
        );

        // Iers2010EarthOrientationProvider and Iau2006Rotation also cover 1962 with loaded leaps.
        let iers2010 = c04
            .to_iers2010_provider_with_leap_seconds(leaps.clone(), &C04ConversionOptions::default())
            .unwrap();
        let iers_eo = iers2010.orientation_at_utc_mjd(37665, 43_200.0).unwrap();
        assert_eq!(iers_eo.ut1_degraded(), None, "{source_name}");

        let (before_62, after_62) = c04
            .bracket_iers2010_samples(37665, &C04ConversionOptions::default())
            .unwrap();
        let rot_default =
            Iau2006Rotation::from_utc([2_400_000.5 + 37665.0, 0.5], before_62, after_62).unwrap();
        let rot_loaded = Iau2006Rotation::from_utc_with_leap_seconds(
            [2_400_000.5 + 37665.0, 0.5],
            before_62,
            after_62,
            leaps,
        )
        .unwrap();
        for r in 0..3 {
            for c in 0..3 {
                assert_eq!(
                    rot_loaded.gcrs_to_cirs_matrix()[r][c].to_bits(),
                    rot_default.gcrs_to_cirs_matrix()[r][c].to_bits()
                );
                assert_eq!(
                    rot_loaded.cirs_to_itrs_matrix()[r][c].to_bits(),
                    rot_default.cirs_to_itrs_matrix()[r][c].to_bits()
                );
            }
        }
    }

    // Custom post-1972-only leap tables still refuse pre-table epochs as OutOfRange.
    let future_only = [LeapSecondEntry {
        mjd: 61_358,
        tai_utc: 37.0,
    }];
    let future_tables = TimeTables::new(&future_only, &ut1_all).unwrap();
    assert_eq!(future_tables.ut1_coverage().first_mjd, 61_358);
    assert_eq!(
        TimeScales::from_utc_with_tables(1962, 1, 1, 12, 0, 0.0, future_tables),
        Err(CoverageError::InvalidInput {
            field: "leap_seconds",
            kind: TimeScaleInputErrorKind::OutOfRange,
        })
    );
    let future_pm = c04.to_polar_motion_samples(&future_only).unwrap();
    assert_eq!(future_pm.len(), 6);
}

#[test]
fn eop_14_c04_rejects_non_ascii_utf8_without_panicking() {
    // Byte index 4 falls inside the second multi-byte UTF-8 character of "aéé\n".
    for bad in [
        "aéé\n".as_bytes(),
        "éééé\n".as_bytes(),
        "   \naéé\n".as_bytes(),
    ] {
        let err = parse_eop_14_c04(bad).expect_err("non-ASCII EOP 14 C04 must fail cleanly");
        assert!(
            matches!(err, EopFileError::MalformedLine { .. }),
            "unexpected error for {bad:?}: {err:?}"
        );
    }
    assert!(matches!(
        parse_eop_14_c04("aéé\n".as_bytes()),
        Err(EopFileError::MalformedLine { line: 1, .. })
    ));
    assert!(matches!(
        parse_eop_14_c04("   \naéé\n".as_bytes()),
        Err(EopFileError::MalformedLine { line: 2, .. })
    ));
}

#[test]
fn iers2010_custom_leap_table_validation_and_coverage() {
    let sample = |mjd_utc: i32| Iers2010EopSample {
        mjd_utc,
        xp_arcsec: 0.1,
        yp_arcsec: 0.3,
        ut1_minus_utc_s: 0.0,
        lod_s: 0.001,
        dx_arcsec: 0.0,
        dy_arcsec: 0.0,
        pole_rates_rad_s: None,
    };

    // 1. Huge TAI-UTC offset beyond signed 64-bit whole seconds returns a typed error, never panics.
    let overflow_leaps = vec![LeapSecondEntry {
        mjd: 60_000,
        tai_utc: 1.7e20,
    }];
    assert!(matches!(
        Iers2010EarthOrientationProvider::new_with_leap_seconds(
            vec![sample(60_000), sample(60_001)],
            overflow_leaps.clone(),
        ),
        Err(FrameTransformError::InvalidInput {
            field: "leap_seconds",
            ..
        })
    ));
    assert!(matches!(
        Iers2010EarthOrientationProvider::new_with_leap_seconds(vec![], overflow_leaps),
        Err(FrameTransformError::InvalidInput {
            field: "leap_seconds",
            ..
        })
    ));

    // A large representable step (> 1.7e11 s) does not overflow i128 in day-length calculation.
    let large_step_provider = Iers2010EarthOrientationProvider::new_with_leap_seconds(
        vec![sample(60_000), sample(60_001)],
        vec![
            LeapSecondEntry {
                mjd: 60_000,
                tai_utc: 0.0,
            },
            LeapSecondEntry {
                mjd: 60_001,
                tai_utc: 1.0e12,
            },
        ],
    )
    .expect("large representable step constructs cleanly");
    assert!(large_step_provider
        .orientation_at_utc_mjd(60_000, 43_200.0)
        .is_ok());

    // 2. A leap-second drop of >= 86400 s that collapses or reverses sample TAI epochs is refused
    // instead of dividing by zero in Hermite differentiation or leaving samples unsorted.
    assert!(matches!(
        Iers2010EarthOrientationProvider::new_with_leap_seconds(
            vec![sample(60_000), sample(60_001)],
            vec![
                LeapSecondEntry {
                    mjd: 60_000,
                    tai_utc: 86_400.0,
                },
                LeapSecondEntry {
                    mjd: 60_001,
                    tai_utc: 0.0,
                },
            ],
        ),
        Err(FrameTransformError::InvalidInput { .. })
    ));
    assert!(matches!(
        Iers2010EarthOrientationProvider::new_with_leap_seconds(
            vec![sample(60_004), sample(60_005)],
            vec![
                LeapSecondEntry {
                    mjd: 60_000,
                    tai_utc: 100_000.0,
                },
                LeapSecondEntry {
                    mjd: 60_005,
                    tai_utc: 0.0,
                },
            ],
        ),
        Err(FrameTransformError::InvalidInput {
            field: "samples",
            ..
        })
    ));

    // 3. A custom post-1972 subset table does not extrapolate 1968 rubber-second drift before its start.
    let subset_leaps = vec![LeapSecondEntry {
        mjd: 57_754,
        tai_utc: 37.0,
    }];
    assert!(matches!(
        Iers2010EarthOrientationProvider::new_with_leap_seconds(
            vec![sample(57_753), sample(57_754)],
            subset_leaps.clone(),
        ),
        Err(FrameTransformError::InvalidInput {
            field: "samples",
            ..
        })
    ));
    let subset_provider = Iers2010EarthOrientationProvider::new_with_leap_seconds(
        vec![sample(57_754), sample(57_755)],
        subset_leaps,
    )
    .expect("samples within subset table coverage")
    .with_validity(ValidityMode::Permissive);
    assert!(matches!(
        subset_provider.orientation_at_utc_mjd(57_753, 86_390.0),
        Err(FrameTransformError::InvalidInput {
            field: "mjd_utc",
            ..
        })
    ));
    let covered = subset_provider
        .orientation_at_utc_mjd(57_754, 43_200.0)
        .expect("covered UTC date");
    assert_eq!(covered.ut1_degraded(), None);
}

#[test]
fn iau2006_custom_leap_table_coverage_and_boundary_step() {
    let row = |mjd_utc: i32, ut1_minus_utc_s: f64| Iers2010EopSample {
        mjd_utc,
        xp_arcsec: 0.08,
        yp_arcsec: 0.26,
        ut1_minus_utc_s,
        lod_s: 0.001,
        dx_arcsec: 0.0,
        dy_arcsec: 0.0,
        pole_rates_rad_s: None,
    };

    // 1. Querying MJD 61999 with a custom table starting at MJD 62000 must return InvalidInput
    // rather than reading dat24 from the embedded table.
    let future_only = [LeapSecondEntry {
        mjd: 62_000,
        tai_utc: 38.0,
    }];
    assert!(matches!(
        Iau2006Rotation::from_utc_with_leap_seconds(
            [2_400_000.5 + 61_999.0, 0.5],
            row(61_999, -0.500),
            row(62_000, 0.499),
            &future_only,
        ),
        Err(FrameTransformError::InvalidInput {
            field: "leap_seconds",
            ..
        })
    ));

    // When the custom table covers 61999..=62000, the rotation matches a full extended table bit for bit.
    let covering_subset = [
        LeapSecondEntry {
            mjd: 61_999,
            tai_utc: 37.0,
        },
        LeapSecondEntry {
            mjd: 62_000,
            tai_utc: 38.0,
        },
    ];
    let mut full_extended = TimeTables::embedded().leap_seconds.to_vec();
    full_extended.push(LeapSecondEntry {
        mjd: 62_000,
        tai_utc: 38.0,
    });
    let rot_subset = Iau2006Rotation::from_utc_with_leap_seconds(
        [2_400_000.5 + 61_999.0, 0.5],
        row(61_999, -0.500),
        row(62_000, 0.499),
        &covering_subset,
    )
    .unwrap();
    let rot_full = Iau2006Rotation::from_utc_with_leap_seconds(
        [2_400_000.5 + 61_999.0, 0.5],
        row(61_999, -0.500),
        row(62_000, 0.499),
        &full_extended,
    )
    .unwrap();
    for r in 0..3 {
        for c in 0..3 {
            assert_eq!(
                rot_subset.gcrs_to_cirs_matrix()[r][c].to_bits(),
                rot_full.gcrs_to_cirs_matrix()[r][c].to_bits()
            );
            assert_eq!(
                rot_subset.cirs_to_itrs_matrix()[r][c].to_bits(),
                rot_full.cirs_to_itrs_matrix()[r][c].to_bits()
            );
        }
    }

    // 2. An interval whose start precedes a custom table's first MJD is rejected rather than
    // falling into the pre-1972 branch and dropping the leap restoration.
    let leap_2017_only = [LeapSecondEntry {
        mjd: 57_754,
        tai_utc: 37.0,
    }];
    assert!(matches!(
        Iau2006Rotation::interpolate_eop_utc_with_leap_seconds(
            [2_400_000.5 + 57_754.0, 0.5],
            row(57_753, -0.407_769_7),
            row(57_755, 0.590_217_2),
            &leap_2017_only,
        ),
        Err(FrameTransformError::InvalidInput {
            field: "leap_seconds",
            ..
        })
    ));

    // When the custom table covers both 57753 and 57754, interpolation matches the embedded path bit for bit.
    let leap_2017_pair = [
        LeapSecondEntry {
            mjd: 57_753,
            tai_utc: 36.0,
        },
        LeapSecondEntry {
            mjd: 57_754,
            tai_utc: 37.0,
        },
    ];
    let (dut1_custom, pm_custom) = Iau2006Rotation::interpolate_eop_utc_with_leap_seconds(
        [2_400_000.5 + 57_754.0, 0.5],
        row(57_753, -0.407_769_7),
        row(57_755, 0.590_217_2),
        &leap_2017_pair,
    )
    .unwrap();
    let (dut1_embedded, pm_embedded) = Iau2006Rotation::interpolate_eop_utc(
        [2_400_000.5 + 57_754.0, 0.5],
        row(57_753, -0.407_769_7),
        row(57_755, 0.590_217_2),
    )
    .unwrap();
    assert_eq!(dut1_custom.to_bits(), dut1_embedded.to_bits());
    assert_eq!(pm_custom.xp_rad.to_bits(), pm_embedded.xp_rad.to_bits());
    assert_eq!(pm_custom.yp_rad.to_bits(), pm_embedded.yp_rad.to_bits());
}

#[test]
fn leap_second_file_overflow_checks_and_expiration_line_number() {
    // 1. Drifting tai-utc.dat segment at an extreme finite MJD returns None instead of Some(inf).
    let drifting_only =
        b" 1968 FEB  1 =JD 2439887.5  TAI-UTC=   4.2131700 S + (MJD - 39126.) X 10.0       S\n";
    let parsed_drift = parse_tai_utc_dat(drifting_only).expect("parse drifting tai-utc.dat");
    assert_eq!(parsed_drift.tai_minus_utc_at_mjd(1.0e308), None);
    assert!(parsed_drift.tai_minus_utc_at_mjd(40_000.0).is_some());

    // 2. Overflowing #@ expiration NTP timestamp reports the #@ line number (line 2), not #h (line 4),
    // even when the #h SHA-1 checksum matches the digits on the file.
    let bad_expiration = concat!(
        "#$ 3992312697\n",
        "#@ 18446744073709551615\n",
        "2272060800 10\n",
        "#h 09747b3f 8287af37 02f5eedd 844c30ce f69bcc97\n",
    );
    assert!(matches!(
        parse_leap_seconds_list(bad_expiration.as_bytes()),
        Err(EopFileError::MalformedLine { line: 2, .. })
    ));
}

#[test]
fn finals_rejects_negative_jdn_and_negative_year_dates() {
    // Negative MJDs below JDN 0 (-2_400_001) sit outside civil_from_julian_day_number's
    // domain, and negative proleptic years have no 2-digit finals year representation.
    let invalid_records: &[&[u8]] = &[
        b"83 2 0 -2474810", // Fliegel truncating inverse yields day == 0 (-4917-02-00)
        b"00 230 -2468571", // Fliegel truncating inverse yields Feb 30 (-4900-02-30)
        b"00 228 -2468571", // Proleptic Gregorian -4900-02-28 still has JDN < 0
        b"00 226 -2468575", // Diverges from julian_day_number(-4900, 2, 26) by 2 days
        b"871123 -2400002", // JDN = -1
        b"871124 -2400001", // JDN = 0 resolves to negative year -4713
        b"991231  -678942", // Year -1 (last day before year 0000)
    ];

    for &record in invalid_records {
        assert!(
            matches!(
                parse_finals2000a(record),
                Err(EopFileError::MalformedLine { line: 1, .. })
            ),
            "parse_finals2000a unexpectedly accepted {:?}",
            core::str::from_utf8(record).unwrap()
        );
        assert!(
            matches!(
                parse_finals_iau1980(record),
                Err(EopFileError::MalformedLine { line: 1, .. })
            ),
            "parse_finals_iau1980 unexpectedly accepted {:?}",
            core::str::from_utf8(record).unwrap()
        );
    }

    // Line numbers are preserved when an invalid negative-JDN record appears after a valid row.
    let line_two_bad = b"581117     0.00\n00 230 -2468571\n";
    assert!(matches!(
        parse_finals2000a(line_two_bad),
        Err(EopFileError::MalformedLine { line: 2, .. })
    ));
    assert!(matches!(
        parse_finals_iau1980(line_two_bad),
        Err(EopFileError::MalformedLine { line: 2, .. })
    ));

    // Non-negative proleptic Gregorian years at or after 0000-01-01 remain valid and consistent.
    let valid_boundary = b"00 1 1  -678941\n581116    -1.00\n581117     0.00\n";
    for table in [
        parse_finals2000a(valid_boundary).expect("parse_finals2000a valid boundary rows"),
        parse_finals_iau1980(valid_boundary).expect("parse_finals_iau1980 valid boundary rows"),
    ] {
        assert_eq!(table.rows.len(), 3);
        assert_eq!(
            (
                table.rows[0].year,
                table.rows[0].month,
                table.rows[0].day,
                table.rows[0].mjd_utc
            ),
            (0, 1, 1, -678_941)
        );
        assert_eq!(
            (
                table.rows[1].year,
                table.rows[1].month,
                table.rows[1].day,
                table.rows[1].mjd_utc
            ),
            (1858, 11, 16, -1)
        );
        assert_eq!(
            (
                table.rows[2].year,
                table.rows[2].month,
                table.rows[2].day,
                table.rows[2].mjd_utc
            ),
            (1858, 11, 17, 0)
        );
    }
}

#[test]
fn iau2006_custom_leap_step_overflow_recovery() {
    const MJD_ORIGIN: f64 = 2_400_000.5;
    const SECONDS_PER_DAY: f64 = 86_400.0;

    let row = |mjd_utc: i32, ut1_minus_utc_s: f64| Iers2010EopSample {
        mjd_utc,
        xp_arcsec: 0.0,
        yp_arcsec: 0.0,
        ut1_minus_utc_s,
        lod_s: 0.0,
        dx_arcsec: 0.0,
        dy_arcsec: 0.0,
        pole_rates_rad_s: None,
    };
    let rotation_bits = |rotation: Iau2006Rotation| {
        [
            *rotation.gcrs_to_cirs_matrix(),
            *rotation.cirs_to_itrs_matrix(),
        ]
        .map(|m| m.map(|r| r.map(f64::to_bits)))
    };

    // 1. Both leap_change and (hi - lo) overflow f64 subtraction, yet UT1 - TAI == 0 at
    // both endpoints and dat0 == dat24 == 0 on day 60001, so the exact DUT1 is 0.0 and
    // the rotation matches the zero-UT1 rotation at 2023-02-26 12:00:00 UTC bit for bit.
    let leaps_three = [
        LeapSecondEntry {
            mjd: 60_000,
            tai_utc: -1.0e308,
        },
        LeapSecondEntry {
            mjd: 60_001,
            tai_utc: 0.0,
        },
        LeapSecondEntry {
            mjd: 60_003,
            tai_utc: 1.0e308,
        },
    ];
    let utc_case1 = [MJD_ORIGIN + 60_001.0, 0.5];
    let (dut1_case1, pm_case1) = Iau2006Rotation::interpolate_eop_utc_with_leap_seconds(
        utc_case1,
        row(60_000, -1.0e308),
        row(60_003, 1.0e308),
        &leaps_three,
    )
    .expect("exact interpolation recovers finite DUT1 = 0");
    assert_eq!(dut1_case1.to_bits(), 0.0_f64.to_bits());
    assert_eq!(pm_case1.xp_rad.to_bits(), 0.0_f64.to_bits());
    assert_eq!(pm_case1.yp_rad.to_bits(), 0.0_f64.to_bits());

    let rot_case1 = Iau2006Rotation::from_utc_with_leap_seconds(
        utc_case1,
        row(60_000, -1.0e308),
        row(60_003, 1.0e308),
        &leaps_three,
    )
    .expect("from_utc_with_leap_seconds recovers finite zero-UT1 rotation");
    let expected_case1 = Iau2006Rotation::new(
        [MJD_ORIGIN + 60_001.0, 0.5 + 32.184 / SECONDS_PER_DAY],
        [MJD_ORIGIN + 60_001.0, 0.5],
        [0.0, 0.0],
    )
    .unwrap();
    assert_eq!(rotation_bits(rot_case1), rotation_bits(expected_case1));

    // 2. Exact lower midnight endpoint (weight == 0.0) with an overflowing leap step
    // returns before.ut1_minus_utc_s instead of failing on 0.0 * (-inf) = NaN.
    let leaps_two = [
        LeapSecondEntry {
            mjd: 60_000,
            tai_utc: -1.0e308,
        },
        LeapSecondEntry {
            mjd: 60_001,
            tai_utc: 1.0e308,
        },
    ];
    let utc_case2 = [MJD_ORIGIN + 60_000.0, 0.0];
    let (dut1_case2, _) = Iau2006Rotation::interpolate_eop_utc_with_leap_seconds(
        utc_case2,
        row(60_000, 0.0),
        row(60_001, 0.0),
        &leaps_two,
    )
    .expect("lower midnight endpoint recovers finite DUT1 = 0");
    assert_eq!(dut1_case2.to_bits(), 0.0_f64.to_bits());

    let (dut1_case2_nonzero, _) = Iau2006Rotation::interpolate_eop_utc_with_leap_seconds(
        utc_case2,
        row(60_000, 0.375),
        row(60_001, -0.25),
        &leaps_two,
    )
    .expect("lower midnight endpoint preserves before.ut1_minus_utc_s");
    assert_eq!(dut1_case2_nonzero.to_bits(), 0.375_f64.to_bits());

    // 3. Overflowing restoration (dat0 - start_dat = +2e308) with finite exact DUT1 = +1e308.
    let utc_case3 = [MJD_ORIGIN + 60_001.0, 0.0];
    let (dut1_case3, _) = Iau2006Rotation::interpolate_eop_utc_with_leap_seconds(
        utc_case3,
        row(60_000, 0.0),
        row(60_002, 0.0),
        &leaps_two,
    )
    .expect("overflowing restoration recovers finite DUT1 = +1e308");
    assert_eq!(dut1_case3.to_bits(), 1.0e308_f64.to_bits());

    // 4. Overflowing daily step (dat24 - dat0 = +2e308) that cancels at noon yields finite
    // TAI, TT, and UT1, both when dut1 - dat0 == 0 and when dut1 - dat0 overflows before /86400.
    let utc_noon = [MJD_ORIGIN + 60_000.0, 0.5];
    let rot_noon_cancel = Iau2006Rotation::from_utc_with_leap_seconds(
        utc_noon,
        row(60_000, -1.0e308),
        row(60_001, 1.0e308),
        &leaps_two,
    )
    .expect("noon cancellation across overflowing daily leap step gives finite rotation");
    let expected_noon_zero = Iau2006Rotation::new(
        [MJD_ORIGIN + 60_000.0, 0.5 + 32.184 / SECONDS_PER_DAY],
        [MJD_ORIGIN + 60_000.0, 0.5],
        [0.0, 0.0],
    )
    .unwrap();
    assert_eq!(
        rotation_bits(rot_noon_cancel),
        rotation_bits(expected_noon_zero)
    );

    // At weight = 0.25 over [60000, 60002], exact DUT1 = +1e308 and dat0 = -1e308, so
    // (DUT1 - dat0) = +2e308 overflows f64 subtraction while (DUT1 - dat0)/86400 is finite.
    let rot_noon_offset = Iau2006Rotation::from_utc_with_leap_seconds(
        utc_noon,
        row(60_000, 1.5e308),
        row(60_002, 1.5e308),
        &leaps_two,
    )
    .expect("overflowing (dut1 - dat0) recovers finite (dut1 - dat0) / 86400");
    let expected_noon_offset = Iau2006Rotation::new(
        [MJD_ORIGIN + 60_000.0, 0.5 + 32.184 / SECONDS_PER_DAY],
        [
            MJD_ORIGIN + 60_000.0,
            0.5 + 2.0 * (1.0e308 / SECONDS_PER_DAY),
        ],
        [0.0, 0.0],
    )
    .unwrap();
    assert_eq!(
        rotation_bits(rot_noon_offset),
        rotation_bits(expected_noon_offset)
    );

    // 5. A genuinely non-representable exact DUT1 (+2e308 > f64::MAX) is still rejected.
    assert!(matches!(
        Iau2006Rotation::interpolate_eop_utc_with_leap_seconds(
            utc_case3,
            row(60_000, 1.0e308),
            row(60_002, 1.0e308),
            &leaps_two,
        ),
        Err(FrameTransformError::InvalidInput {
            field: "earth orientation",
            reason: "non-finite",
        })
    ));
    assert!(matches!(
        Iau2006Rotation::from_utc_with_leap_seconds(
            utc_case3,
            row(60_000, 1.0e308),
            row(60_002, 1.0e308),
            &leaps_two,
        ),
        Err(FrameTransformError::InvalidInput {
            field: "earth orientation",
            reason: "non-finite",
        })
    ));
}

#[test]
fn blank_lod_and_pole_offsets_of_predicted_rows_are_kept_as_missing() {
    let finals = parse_finals2000a(FINALS2000A_ALL).unwrap();
    let samples = |options: FinalsConversionOptions| finals.to_iers2010_samples(&options).unwrap();
    let kept = samples(FinalsConversionOptions::default());
    let zeros = samples(
        FinalsConversionOptions::new()
            .with_missing_lod(MissingFieldPolicy::Zero)
            .with_missing_celestial_pole(MissingFieldPolicy::Zero),
    );
    assert_eq!(kept.len(), zeros.len());
    let (mut without_lod, mut without_offsets) = (0, 0);
    for (kept, zero) in kept.iter().zip(&zeros) {
        let row = finals
            .rows
            .iter()
            .find(|row| row.mjd_utc == kept.mjd_utc)
            .unwrap();
        let has_offsets = row.dx_b_mas.or(row.dx_a_mas).is_some();
        assert_eq!(kept.lod().is_some(), row.lod_a_ms.is_some());
        assert_eq!(kept.celestial_pole_offsets().is_some(), has_offsets);
        assert_eq!(
            kept.ut1_minus_utc_s.to_bits(),
            zero.ut1_minus_utc_s.to_bits()
        );
        assert_eq!(kept.xp_arcsec.to_bits(), zero.xp_arcsec.to_bits());
        assert_eq!(kept.yp_arcsec.to_bits(), zero.yp_arcsec.to_bits());
        if row.lod_a_ms.is_none() {
            without_lod += 1;
            assert_eq!(zero.lod_s, 0.0);
        }
        if !has_offsets {
            without_offsets += 1;
            assert_eq!([zero.dx_arcsec, zero.dy_arcsec], [0.0; 2]);
        }
    }
    assert!(without_lod > without_offsets && without_offsets > 0);

    // MJD 61394 is the last row with dX/dY, MJD 61469 the next row.
    let provider = finals
        .to_iers2010_provider(&FinalsConversionOptions::default())
        .unwrap();
    for (mjd, seconds) in [(61393, 43_200.0), (61394, 0.0)] {
        provider.orientation_at_utc_mjd(mjd, seconds).unwrap();
    }
    for (mjd, seconds) in [(61394, 1.0), (61469, 0.0), (61469, 43_200.0)] {
        assert!(matches!(
            provider.orientation_at_utc_mjd(mjd, seconds),
            Err(FrameTransformError::InvalidInput {
                field: "dx_arcsec, dy_arcsec",
                ..
            })
        ));
        let at = |rows: &[Iers2010EopSample]| {
            let after = rows
                .iter()
                .position(|row| row.mjd_utc > mjd)
                .expect("row after the epoch");
            let utc = [2_400_000.5 + f64::from(mjd), seconds / 86_400.0];
            let rotation = Iau2006Rotation::from_utc(utc, rows[after - 1], rows[after]).unwrap();
            (
                *rotation.gcrs_to_cirs_matrix(),
                *rotation.cirs_to_itrs_matrix(),
            )
        };
        assert_eq!(at(&kept), at(&zeros));
    }
    // Zeros in place of the blanks answer everywhere, with the zeros.
    finals
        .to_iers2010_provider(
            &FinalsConversionOptions::new()
                .with_missing_lod(MissingFieldPolicy::Zero)
                .with_missing_celestial_pole(MissingFieldPolicy::Zero),
        )
        .unwrap()
        .orientation_at_utc_mjd(61469, 43_200.0)
        .unwrap();
}

#[test]
fn missing_lod_is_the_slope_of_ut1() {
    // -86400 s * d(UT1 - TAI)/dt of the cubic through the four nearest daily
    // values, by the Lagrange form in exact rationals, milliseconds. The day before
    // MJD 57754 has 86401 s.
    const EXPECTED_MS: [(i32, f64); 6] = [
        (57751, 0.8212127727772347),
        (57752, 0.8231186136113826),
        (57753, 0.8881072918304586),
        (57754, 1.0085799368673625),
        (57755, 1.1605850315663186),
        (57756, 1.3363799368673626),
    ];
    let finals = parse_finals2000a(FINALS2000A_ALL).unwrap();
    let published: Vec<_> = finals
        .to_iers2010_samples(&FinalsConversionOptions::default())
        .unwrap()
        .into_iter()
        .filter(|sample| (57751..=57756).contains(&sample.mjd_utc))
        .collect();
    let with_lod = |lod: &dyn Fn(usize) -> f64| {
        let rows = published.iter().enumerate().map(|(index, row)| {
            let mut row = *row;
            row.lod_s = lod(index);
            row
        });
        Iers2010EarthOrientationProvider::new(rows.collect()).unwrap()
    };
    let missing = with_lod(&|_| Iers2010EopSample::MISSING);
    let expected = with_lod(&|index| EXPECTED_MS[index].1 * 1.0e-3);
    for (index, (mjd, lod_ms)) in EXPECTED_MS.into_iter().enumerate() {
        assert_eq!(published[index].mjd_utc, mjd);
        // The published values and the slope differ by 0.038 ms at most; the
        // published values themselves reach 1.3 ms.
        assert!((published[index].lod_s * 1.0e3 - lod_ms).abs() < 0.04);
        // 1e-12 s of LOD is 1e-21 rad/s; the rest is rounding of the rate.
        let rate = |provider: &Iers2010EarthOrientationProvider| {
            provider
                .orientation_at_utc_mjd(mjd, 0.0)
                .unwrap()
                .earth_rotation_vector_itrf_rad_s()
        };
        for (a, b) in rate(&missing).into_iter().zip(rate(&expected)) {
            assert!((a - b).abs() < 1.0e-19, "MJD {mjd}: {a:e} {b:e}");
        }
    }
    let mut alone = published[0];
    alone.lod_s = Iers2010EopSample::MISSING;
    assert!(matches!(
        Iers2010EarthOrientationProvider::new(vec![alone]),
        Err(FrameTransformError::InvalidInput { field: "lod_s", .. })
    ));
}
