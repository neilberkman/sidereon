use std::fs;
use std::path::PathBuf;

use serde_json::Value;
use sidereon_core::astro::time::{tdb_minus_tt_seconds, Instant, JulianDateSplit, TimeScale};
use sidereon_core::gnss_almanac::{
    resolve_week_rollover, AlmanacError, AlmanacFormat, AlmanacHealth, AlmanacParseOptions,
    AlmanacRecord, AlmanacWriteOptions, GnssAlmanac, GpsAlmanacHealth, QzssAlmanacHealth,
};
use sidereon_core::{GnssSatelliteId, GnssSystem};

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gnss_almanac")
        .join(name)
}

fn read_fixture(name: &str) -> String {
    fs::read_to_string(fixture_path(name)).unwrap()
}

fn gpst_from_week_tow(week: u32, tow_s: f64) -> Instant {
    const GPS_ORIGIN_TO_J2000_S: i128 = 630_763_200;
    let whole_tow = tow_s.floor() as i128;
    let frac_tow = tow_s - whole_tow as f64;
    let whole_j2000_s = i128::from(week) * 604_800 - GPS_ORIGIN_TO_J2000_S + whole_tow;
    let nanos = whole_j2000_s * 1_000_000_000 + (frac_tow * 1.0e9).round() as i128;
    Instant::from_nanos(TimeScale::Gpst, nanos)
}

fn parse_hex_bits(hex: &str) -> u64 {
    u64::from_str_radix(hex, 16).unwrap()
}

#[test]
fn rtklib_alm2pos_oracle_matches_bit_for_bit() {
    let oracle_text = read_fixture("rtklib_alm2pos_oracle.json");
    let oracle: Value = serde_json::from_str(&oracle_text).unwrap();
    let cases = oracle["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 42);

    let ref_2026 = Instant::from_utc_civil(2026, 12, 22, 0, 0, 0.0).unwrap();
    let ref_2024 = Instant::from_utc_civil(2024, 6, 3, 0, 0, 0.0).unwrap();

    let sem_gps = GnssAlmanac::parse_sem(&read_fixture("navcen_2026_w402.al3"), ref_2026).unwrap();
    let yuma_gps =
        GnssAlmanac::parse_yuma(&read_fixture("navcen_2026_w402.alm"), ref_2026).unwrap();
    let yuma_qzss = GnssAlmanac::parse_yuma(&read_fixture("qzss_q2024155.alm"), ref_2024).unwrap();

    let galileo_yuma_text = "\
******** Week 269 almanac for PRN-11 ********
ID:                         11
Health:                     000
Eccentricity:               0.0003421
Time of Applicability(s):   302400.0000
Orbital Inclination(rad):   0.9773843811
Rate of Right Ascen(r/s):  -5.5E-09
SQRT(A)  (m 1/2):           5440.618225
Right Ascen at Week(rad):   1.23456789
Argument of Perigee(rad):  -0.98765432
Mean Anom(rad):             0.45678901
Af0(s):                    -1.25E-04
Af1(s/s):                   3.637978807E-12
week:                       269
";
    let yuma_galileo = GnssAlmanac::parse_yuma_with_options(
        galileo_yuma_text,
        ref_2024,
        AlmanacParseOptions::new().with_default_system(GnssSystem::Galileo),
    )
    .unwrap();

    for case in cases {
        let label = case["label"].as_str().unwrap();
        let fixture = case["fixture"].as_str().unwrap();
        let sys_code = case["system"].as_str().unwrap();
        let prn = case["prn"].as_u64().unwrap() as u16;
        let alm_week = case["alm_week"].as_u64().unwrap() as u32;
        let alm_toa_s = case["alm_toa_s"].as_f64().unwrap();
        let query_week = case["query_week"].as_u64().unwrap() as u32;
        let query_tow_s = case["query_tow_s"].as_f64().unwrap();
        let rs_bits = case["rs_m_bits"].as_array().unwrap();
        let expected_x = parse_hex_bits(rs_bits[0].as_str().unwrap());
        let expected_y = parse_hex_bits(rs_bits[1].as_str().unwrap());
        let expected_z = parse_hex_bits(rs_bits[2].as_str().unwrap());
        let expected_dts = parse_hex_bits(case["dts_s_bits"].as_str().unwrap());

        let (alm, sat) = match (fixture, sys_code) {
            ("navcen_2026_w402.al3", "G") => (
                &sem_gps,
                GnssSatelliteId::new(GnssSystem::Gps, prn as u8).unwrap(),
            ),
            ("navcen_2026_w402.alm", "G") => (
                &yuma_gps,
                GnssSatelliteId::new(GnssSystem::Gps, prn as u8).unwrap(),
            ),
            ("qzss_q2024155.alm", "J") => (
                &yuma_qzss,
                GnssSatelliteId::new(GnssSystem::Qzss, (prn - 192) as u8).unwrap(),
            ),
            ("synthetic_galileo", "E") => (
                &yuma_galileo,
                GnssSatelliteId::new(GnssSystem::Galileo, prn as u8).unwrap(),
            ),
            other => panic!("unexpected oracle case {other:?}"),
        };

        let record = alm
            .record(sat)
            .unwrap_or_else(|| panic!("missing satellite {sat} in {fixture} for {label}"));
        assert_eq!(record.week, alm_week, "{label}: week");
        assert_eq!(record.toa_s.to_bits(), alm_toa_s.to_bits(), "{label}: toa");

        let query = gpst_from_week_tow(query_week, query_tow_s);
        let state = record
            .satellite_state_at(query)
            .unwrap_or_else(|err| panic!("{label}: evaluation failed: {err}"));

        assert_eq!(
            state.position_ecef_m.x_m.to_bits(),
            expected_x,
            "{label}: x_m bits"
        );
        assert_eq!(
            state.position_ecef_m.y_m.to_bits(),
            expected_y,
            "{label}: y_m bits"
        );
        assert_eq!(
            state.position_ecef_m.z_m.to_bits(),
            expected_z,
            "{label}: z_m bits"
        );
        assert_eq!(
            state.clock_bias_s.to_bits(),
            expected_dts,
            "{label}: dts bits"
        );
    }
}

#[test]
fn real_navcen_and_qzss_archives_parse_cross_check_and_decode_health() {
    let ref_2026 = Instant::from_utc_civil(2026, 12, 22, 0, 0, 0.0).unwrap();
    let sem = GnssAlmanac::parse_sem_bytes(
        &fs::read(fixture_path("navcen_2026_w402.al3")).unwrap(),
        ref_2026,
    )
    .unwrap();
    let yuma = GnssAlmanac::parse_yuma_bytes(
        &fs::read(fixture_path("navcen_2026_w402.alm")).unwrap(),
        ref_2026,
    )
    .unwrap();

    assert_eq!(sem.format, AlmanacFormat::Sem);
    assert_eq!(yuma.format, AlmanacFormat::Yuma);
    assert_eq!(sem.title.as_deref(), Some("CURRENT.ALM"));
    assert_eq!(sem.records.len(), 32);
    assert_eq!(yuma.records.len(), 32);

    // Every satellite present in both NAVCEN SEM and YUMA at the same epoch agrees to < 2 m.
    let epoch = sem.records[0].toa_instant().unwrap();
    for sem_rec in &sem.records {
        assert_eq!(sem_rec.week, 2450);
        assert_eq!(sem_rec.raw_week, 402);
        assert!(sem_rec.svn.is_some());
        assert!(sem_rec.ura.is_some());
        assert!(sem_rec.satellite_config.is_some());
        assert_eq!(sem_rec.health_status(), AlmanacHealth::Healthy);
        let gps_h = sem_rec.gps_health().unwrap();
        assert!(gps_h.all_ok);
        assert!(!gps_h.satellite_absent);

        let yuma_rec = yuma.record(sem_rec.satellite).unwrap();
        let p_sem = sem_rec.position_ecef_at(epoch).unwrap();
        let p_yuma = yuma_rec.position_ecef_at(epoch).unwrap();
        let dx = p_sem.x_m - p_yuma.x_m;
        let dy = p_sem.y_m - p_yuma.y_m;
        let dz = p_sem.z_m - p_yuma.z_m;
        let dist_m = (dx * dx + dy * dy + dz * dz).sqrt();
        assert!(
            dist_m < 2.0,
            "{} SEM vs YUMA position difference {dist_m} m exceeds 2 m",
            sem_rec.satellite
        );
    }

    // QZSS standalone and combined GPS + QZSS YUMA files.
    let ref_2024 = Instant::from_utc_civil(2024, 6, 3, 0, 0, 0.0).unwrap();
    let qzss_only = GnssAlmanac::parse_yuma(&read_fixture("qzss_q2024155.alm"), ref_2024).unwrap();
    assert_eq!(qzss_only.records.len(), 4);
    for rec in &qzss_only.records {
        assert_eq!(rec.satellite.system, GnssSystem::Qzss);
        assert_eq!(rec.week, 2317);
        assert_eq!(rec.raw_week, 269);
        // Real QZSS operational satellites carry health=001 (L1CA/L2C/L5/L1C OK, L1CB unavailable).
        assert_eq!(rec.health, 1);
        assert_eq!(rec.health_status(), AlmanacHealth::PartiallyHealthy);
        let qh = rec.qzss_health().unwrap();
        assert!(qh.l1ca_healthy);
        assert!(qh.l2c_healthy);
        assert!(qh.l5_healthy);
        assert!(qh.l1c_healthy);
        assert!(!qh.l1cb_healthy);
        assert!(qh.any_signal_healthy());
    }

    let combined = GnssAlmanac::parse_yuma(&read_fixture("qzss_qg2024155.alm"), ref_2024).unwrap();
    let gps_count = combined
        .records
        .iter()
        .filter(|r| r.satellite.system == GnssSystem::Gps)
        .count();
    let qzss_count = combined
        .records
        .iter()
        .filter(|r| r.satellite.system == GnssSystem::Qzss)
        .count();
    assert_eq!(gps_count, 31);
    assert_eq!(qzss_count, 4);
}

#[test]
fn week_rollover_resolution_and_constellation_writers_round_trip() {
    // 1024-week rollover across multiple GPS epochs and the April 2019 boundary.
    assert_eq!(resolve_week_rollover(0, 2047, 1024), 2048);
    assert_eq!(resolve_week_rollover(1023, 2048, 1024), 2047);
    assert_eq!(resolve_week_rollover(402, 2450, 1024), 2450);
    assert_eq!(resolve_week_rollover(402, 1426, 1024), 1426);
    assert_eq!(resolve_week_rollover(402, 402, 1024), 402);
    assert_eq!(resolve_week_rollover(2450, 1500, 1024), 2450);

    // Same raw file resolved against an earlier reference epoch yields week 1426 instead of 2450.
    let sem_text = read_fixture("navcen_2026_w402.al3");
    let ref_2007 = Instant::from_utc_civil(2007, 5, 1, 0, 0, 0.0).unwrap();
    let sem_2007 = GnssAlmanac::parse_sem(&sem_text, ref_2007).unwrap();
    assert_eq!(sem_2007.records[0].week, 1426);

    // Full SEM and YUMA write + re-parse round-trip (both modulo-1024 and full continuous week).
    let ref_2026 = Instant::from_utc_civil(2026, 12, 22, 0, 0, 0.0).unwrap();
    let sem_2026 = GnssAlmanac::parse_sem(&sem_text, ref_2026).unwrap();

    let sem_out = sem_2026.to_sem("ROUNDTRIP.ALM").unwrap();
    let sem_reparsed = GnssAlmanac::parse_sem(&sem_out, ref_2026).unwrap();
    assert_eq!(sem_reparsed.title.as_deref(), Some("ROUNDTRIP.ALM"));
    assert_eq!(sem_reparsed.records.len(), sem_2026.records.len());
    for (orig, rt) in sem_2026.records.iter().zip(sem_reparsed.records.iter()) {
        assert_eq!(orig.satellite, rt.satellite);
        assert_eq!(orig.week, rt.week);
        assert_eq!(orig.svn, rt.svn);
        assert_eq!(orig.ura, rt.ura);
        assert_eq!(orig.health, rt.health);
        assert_eq!(orig.satellite_config, rt.satellite_config);
        assert!((orig.inclination_rad - rt.inclination_rad).abs() < 1e-15);
        assert!((orig.omega0_rad - rt.omega0_rad).abs() < 1e-15);
        assert_eq!(orig.sqrt_a_m_sqrt.to_bits(), rt.sqrt_a_m_sqrt.to_bits());
    }

    let yuma_full_week = sem_2026
        .to_yuma_with_options(AlmanacWriteOptions::new().with_week_modulo_1024(false))
        .unwrap();
    // Full continuous week (2450 >= 1024) survives regardless of reference date.
    let yuma_reparsed = GnssAlmanac::parse_yuma(&yuma_full_week, ref_2007).unwrap();
    assert_eq!(yuma_reparsed.records[0].week, 2450);
    assert_eq!(yuma_reparsed.records[0].raw_week, 2450);
    assert_eq!(
        yuma_reparsed.records[0].eccentricity.to_bits(),
        sem_2026.records[0].eccentricity.to_bits()
    );

    // Multi-constellation parsing and writing: BeiDou (BDT week origin) and NavIC.
    let bds_yuma = "\
******** Week 961 almanac for PRN-19 ********
ID:                         19
Health:                     000
Eccentricity:               0.0012
Time of Applicability(s):   259200.0000
Orbital Inclination(rad):   0.9599310886
Rate of Right Ascen(r/s):  -7.5E-09
SQRT(A)  (m 1/2):           5282.619
Right Ascen at Week(rad):   0.5
Argument of Perigee(rad):  -1.2
Mean Anom(rad):             0.8
Af0(s):                     1.5E-05
Af1(s/s):                   0.0
week:                       961
";
    let ref_bds = Instant::from_utc_civil(2024, 6, 3, 0, 0, 0.0).unwrap();
    let bds = GnssAlmanac::parse_yuma_with_options(
        bds_yuma,
        ref_bds,
        AlmanacParseOptions::new().with_default_system(GnssSystem::BeiDou),
    )
    .unwrap();
    assert_eq!(bds.records[0].satellite.to_string(), "C19");
    assert_eq!(bds.records[0].week, 961);
    let bds_state = bds.records[0].satellite_state_at(ref_bds).unwrap();
    assert!(bds_state.position_ecef_m.x_m.is_finite());

    let navic_yuma = bds_yuma.replace("PRN-19", "PRN-05").replace("19\n", "05\n");
    let navic = GnssAlmanac::parse_yuma_with_options(
        &navic_yuma,
        ref_bds,
        AlmanacParseOptions::new().with_default_system(GnssSystem::Navic),
    )
    .unwrap();
    assert_eq!(navic.records[0].satellite.to_string(), "I05");
    assert_eq!(navic.records[0].week, 1985);
}

#[test]
fn health_decoders_and_strict_error_conditions() {
    let absent = GpsAlmanacHealth::decode(0x3F);
    assert!(!absent.all_ok);
    assert!(absent.satellite_absent);
    assert_eq!(absent.nav_data_health, 0b001);
    assert_eq!(absent.signal_health, 0x1F);

    let nav_bad = GpsAlmanacHealth::decode(0x20);
    assert!(!nav_bad.all_ok);
    assert!(!nav_bad.satellite_absent);
    assert_eq!(nav_bad.nav_data_health, 1);
    assert_eq!(nav_bad.signal_health, 0);

    let qzss_dead = QzssAlmanacHealth::decode(0x1F);
    assert!(!qzss_dead.any_signal_healthy());

    let ref_2026 = Instant::from_utc_civil(2026, 12, 22, 0, 0, 0.0).unwrap();

    // Pre-1980 reference epoch rejected cleanly.
    let pre_gps = Instant::from_utc_civil(1979, 1, 1, 0, 0, 0.0).unwrap();
    assert!(matches!(
        GnssAlmanac::parse_sem("1\n0 0\n", pre_gps),
        Err(AlmanacError::InvalidReferenceTime { .. })
    ));

    // Empty and invalid UTF-8 inputs rejected.
    assert!(matches!(
        GnssAlmanac::parse_sem("   \n", ref_2026),
        Err(AlmanacError::EmptyInput)
    ));
    assert!(matches!(
        GnssAlmanac::parse_yuma("   \n", ref_2026),
        Err(AlmanacError::EmptyInput)
    ));
    assert!(matches!(
        GnssAlmanac::parse_sem_bytes(&[0xFF, 0xFE], ref_2026),
        Err(AlmanacError::InvalidUtf8)
    ));

    // SEM count mismatch rejected.
    let bad_count = "\
2  BAD.ALM
402 147456

1
80
0
 0.0 0.0 0.0
 5153.6 0.0 0.0
 0.0 0.0 0.0
0
12
";
    assert!(matches!(
        GnssAlmanac::parse_sem(bad_count, ref_2026),
        Err(AlmanacError::RecordCountMismatch {
            declared: 2,
            actual: 1
        })
    ));

    // SEM write refuses records with mismatched week or TOA.
    let mut mixed =
        GnssAlmanac::parse_yuma(&read_fixture("navcen_2026_w402.alm"), ref_2026).unwrap();
    mixed.records[1].toa_s += 4096.0;
    assert!(matches!(
        mixed.to_sem("MIXED.ALM"),
        Err(AlmanacError::InvalidSemWrite { .. })
    ));

    // Invalid orbit parameters fail with typed errors instead of returning zero or NaN.
    let mut bad_orbit: AlmanacRecord = mixed.records[0].clone();
    bad_orbit.sqrt_a_m_sqrt = 0.0;
    assert!(matches!(
        bad_orbit.satellite_state_at(ref_2026),
        Err(AlmanacError::InvalidOrbit {
            field: "sqrt_a_m_sqrt",
            ..
        })
    ));

    let mut hyperbolic = mixed.records[0].clone();
    hyperbolic.eccentricity = 1.05;
    assert!(matches!(
        hyperbolic.satellite_state_at(ref_2026),
        Err(AlmanacError::InvalidOrbit {
            field: "eccentricity",
            ..
        })
    ));

    let mut nan_orbit = mixed.records[0].clone();
    nan_orbit.af0_s = f64::NAN;
    assert!(matches!(
        nan_orbit.satellite_state_at(ref_2026),
        Err(AlmanacError::InvalidOrbit { field: "af0_s", .. })
    ));
}

#[test]
fn extreme_sqrt_a_avoids_a_cubed_underflow_and_overflow() {
    let ref_2026 = Instant::from_utc_civil(2026, 12, 22, 0, 0, 0.0).unwrap();
    let base = GnssAlmanac::parse_yuma(&read_fixture("navcen_2026_w402.alm"), ref_2026).unwrap();

    // Case 1: sqrt_a = 1e-55 -> a = 1e-110, a^3 underflows to 0.0.
    // At tk = 0 (exact toa), M = M0 and position is finite and well-defined.
    let mut small_a = base.records[0].clone();
    small_a.eccentricity = 0.0;
    small_a.inclination_rad = 0.0;
    small_a.omega_dot_rad_s = 0.0;
    small_a.omega0_rad = 0.0;
    small_a.argument_of_perigee_rad = 0.0;
    small_a.mean_anomaly_rad = 0.5;
    small_a.toa_s = 0.0;
    small_a.af0_s = 0.0;
    small_a.af1_s_s = 0.0;
    small_a.sqrt_a_m_sqrt = 1.0e-55;

    let toa = small_a.toa_instant().unwrap();
    let state_toa = small_a.satellite_state_at(toa).unwrap();
    let a_small = small_a.sqrt_a_m_sqrt * small_a.sqrt_a_m_sqrt;
    assert!((state_toa.position_ecef_m.x_m - a_small * libm::cos(0.5)).abs() < 1.0e-124);
    assert!((state_toa.position_ecef_m.y_m - a_small * libm::sin(0.5)).abs() < 1.0e-124);
    assert_eq!(state_toa.position_ecef_m.z_m, 0.0);

    // Non-zero tk with sqrt_a = 1e-55 also stays finite with orbital radius a_small.
    let state_small_nonzero = small_a
        .satellite_state_at(gpst_from_week_tow(small_a.week, 1.0))
        .unwrap();
    let sx = state_small_nonzero.position_ecef_m.x_m;
    let sy = state_small_nonzero.position_ecef_m.y_m;
    let r_small = (sx * sx + sy * sy).sqrt();
    assert!(((r_small - a_small) / a_small).abs() < 1.0e-14);

    // Also test sqrt_a = 1e-50 where a^3 = 1e-300 is finite non-zero but mu / a^3 overflows.
    let mut sub_overflow = small_a.clone();
    sub_overflow.sqrt_a_m_sqrt = 1.0e-50;
    let state_sub = sub_overflow.satellite_state_at(toa).unwrap();
    let a_sub = 1.0e-100_f64;
    assert!((state_sub.position_ecef_m.x_m - a_sub * libm::cos(0.5)).abs() < 1.0e-114);
    assert!((state_sub.position_ecef_m.y_m - a_sub * libm::sin(0.5)).abs() < 1.0e-114);

    // Case 2: sqrt_a = 1e52 -> a = 1e104, a^3 overflows to +inf.
    // Mean motion n = sqrt(mu) / sqrt_a^3 ~= 1.9964981843217357e-149 must not collapse to 0.
    let mut large_a = small_a.clone();
    large_a.sqrt_a_m_sqrt = 1.0e52;
    large_a.mean_anomaly_rad = 0.0;
    large_a.omega_dot_rad_s = 7.292_115_146_7e-5; // cancels Earth rotation so o = 0

    let query = gpst_from_week_tow(large_a.week, 3600.0);
    let state_large = large_a.satellite_state_at(query).unwrap();
    let expected_n0 = ((3.986_005_0e14_f64.sqrt() / 1.0e52) / 1.0e52) / 1.0e52;
    let expected_y = (1.0e52_f64 * 1.0e52_f64) * (expected_n0 * 3600.0);
    assert!(
        state_large.position_ecef_m.y_m > 0.0,
        "mean motion collapsed to zero"
    );
    assert!(
        ((state_large.position_ecef_m.y_m - expected_y) / expected_y).abs() < 1.0e-14,
        "expected y ~= {expected_y:e}, got {:e}",
        state_large.position_ecef_m.y_m
    );
}

#[test]
fn sem_huge_declared_count_returns_mismatch_without_oom() {
    let ref_2026 = Instant::from_utc_civil(2026, 12, 22, 0, 0, 0.0).unwrap();
    let max_input = format!("{}\n0 0\n", usize::MAX);
    assert!(matches!(
        GnssAlmanac::parse_sem(&max_input, ref_2026),
        Err(AlmanacError::RecordCountMismatch {
            declared,
            actual: 0
        }) if declared == usize::MAX
    ));

    assert!(matches!(
        GnssAlmanac::parse_sem("1000000000000\n0 0\n", ref_2026),
        Err(AlmanacError::RecordCountMismatch {
            declared: 1_000_000_000_000,
            actual: 0
        })
    ));
}

#[test]
fn coordinate_time_scales_just_before_j2000_succeed() {
    let ref_2026 = Instant::from_utc_civil(2026, 12, 22, 0, 0, 0.0).unwrap();
    let base = GnssAlmanac::parse_yuma(&read_fixture("navcen_2026_w402.alm"), ref_2026).unwrap();
    let mut rec = base.records[0].clone();
    rec.week = 1042;
    rec.toa_s = 561_600.0;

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
    ];

    let sample_sem = "\
1  J2000.ALM
18 561600

1
80
0
 2.42519378662109E-03  4.15039062500000E-03 -2.65936250798404E-09
 5.15366992187500E+03 -6.77625417709351E-01  4.97312545776367E-02
-4.50058460235596E-01  1.02996826171875E-04 -7.27595761418343E-12
0
12
";
    for (idx, epoch) in epochs.into_iter().enumerate() {
        let parsed = GnssAlmanac::parse_sem(sample_sem, epoch)
            .unwrap_or_else(|err| panic!("parse_sem epoch {idx} failed: {err}"));
        assert_eq!(parsed.records[0].week, 1042, "epoch {idx}");

        let state = rec
            .satellite_state_at(epoch)
            .unwrap_or_else(|err| panic!("satellite_state_at epoch {idx} failed: {err}"));
        assert!(state.position_ecef_m.x_m.is_finite(), "epoch {idx}");
    }
}

#[test]
fn resolve_week_rollover_clamps_upper_u32_bound() {
    assert_eq!(resolve_week_rollover(0, u32::MAX, 1024), 4_294_966_272);
    assert_eq!(resolve_week_rollover(510, u32::MAX, 1024), 4_294_966_782);
    assert_eq!(resolve_week_rollover(511, u32::MAX, 1024), 4_294_966_783);
    assert_eq!(resolve_week_rollover(1, u32::MAX, u32::MAX), 1);
    assert_eq!(resolve_week_rollover(1023, 0, 1024), 1023);
}

#[test]
fn programmatic_construction_outside_crate_writes_sem_and_yuma() {
    let gps_sat = GnssSatelliteId::new(GnssSystem::Gps, 7).unwrap();
    let qzss_sat = GnssSatelliteId::new(GnssSystem::Qzss, 2).unwrap();

    // Invalid toa_s rejected by constructor.
    assert!(matches!(
        AlmanacRecord::new(gps_sat, 2450, -1.0),
        Err(AlmanacError::InvalidOrbit { field: "toa_s", .. })
    ));
    assert!(matches!(
        AlmanacRecord::new(gps_sat, 2450, 700_000.0),
        Err(AlmanacError::InvalidOrbit { field: "toa_s", .. })
    ));
    assert!(matches!(
        AlmanacRecord::new(gps_sat, 2450, f64::NAN),
        Err(AlmanacError::InvalidOrbit { field: "toa_s", .. })
    ));

    let mut gps_rec = AlmanacRecord::new(gps_sat, 2450, 147_456.0)
        .unwrap()
        .with_sem_metadata(73, 0, 12);
    gps_rec.eccentricity = 0.0025;
    gps_rec.inclination_rad = 0.955;
    gps_rec.omega_dot_rad_s = -8.0e-9;
    gps_rec.sqrt_a_m_sqrt = 5153.65;
    gps_rec.omega0_rad = -1.2;
    gps_rec.argument_of_perigee_rad = 0.4;
    gps_rec.mean_anomaly_rad = -0.8;
    gps_rec.af0_s = 1.0e-4;
    gps_rec.af1_s_s = -3.6e-12;
    assert_eq!(gps_rec.prn, 7);
    assert_eq!(gps_rec.raw_week, 402);

    let mut qzss_rec = AlmanacRecord::new(qzss_sat, 2450, 147_456.0).unwrap();
    qzss_rec.health = 1;
    qzss_rec.eccentricity = 0.075;
    qzss_rec.inclination_rad = 0.71;
    qzss_rec.omega_dot_rad_s = -1.9e-9;
    qzss_rec.sqrt_a_m_sqrt = 6493.07;
    qzss_rec.omega0_rad = 0.05;
    qzss_rec.argument_of_perigee_rad = -1.58;
    qzss_rec.mean_anomaly_rad = -2.0;
    assert_eq!(qzss_rec.prn, 194);

    let almanac = GnssAlmanac::new(AlmanacFormat::Yuma, vec![gps_rec.clone(), qzss_rec.clone()])
        .with_title("CUSTOM.ALM");
    assert_eq!(almanac.title.as_deref(), Some("CUSTOM.ALM"));

    let ref_2026 = Instant::from_utc_civil(2026, 12, 22, 0, 0, 0.0).unwrap();
    let yuma_text = almanac.to_yuma().unwrap();
    let reparsed_yuma = GnssAlmanac::parse_yuma(&yuma_text, ref_2026).unwrap();
    assert_eq!(reparsed_yuma.records.len(), 2);
    assert_eq!(reparsed_yuma.records[0].satellite, gps_sat);
    assert_eq!(reparsed_yuma.records[1].satellite, qzss_sat);
    assert_eq!(
        reparsed_yuma.records[0].sqrt_a_m_sqrt.to_bits(),
        gps_rec.sqrt_a_m_sqrt.to_bits()
    );

    let sem_almanac = GnssAlmanac::new(AlmanacFormat::Sem, vec![gps_rec.clone()]);
    let sem_text = sem_almanac.to_sem("CUSTOM.ALM").unwrap();
    let reparsed_sem = GnssAlmanac::parse_sem(&sem_text, ref_2026).unwrap();
    assert_eq!(reparsed_sem.title.as_deref(), Some("CUSTOM.ALM"));
    assert_eq!(reparsed_sem.records[0].svn, Some(73));
    assert_eq!(reparsed_sem.records[0].satellite_config, Some(12));
    let epoch = gps_rec.toa_instant().unwrap();
    let pos_orig = gps_rec.position_ecef_at(epoch).unwrap();
    let pos_rt = reparsed_sem.records[0].position_ecef_at(epoch).unwrap();
    assert!((pos_orig.x_m - pos_rt.x_m).abs() < 1.0e-6);
}
