#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::*;
use crate::astro::passes::UtcInstant;
use crate::astro::sgp4::JulianDate as Sgp4JulianDate;
use crate::astro::time::civil::{
    civil_from_split_julian_date, j2000_seconds_from_split, seconds_between_splits,
    split_julian_date, split_julian_date_from_j2000_seconds,
};
use crate::astro::time::exact::ExactEpoch;
use crate::astro::time::gnss::week_from_calendar;
use crate::astro::time::gps_coord::{GpsCoordSeconds, ModifiedJulianDateSplit};
use crate::astro::time::iso8601::Iso8601Options;
use crate::astro::time::scales::{tai_utc_offset_s, TimeScales, TimeTables};
use crate::astro::time::ValidityMode;
use crate::bias::civil_datetime_instant;
use crate::ionex::{exact_j2000_second, ionex_epoch_from_j2000_seconds};
use crate::ppp_corrections::CivilDateTime;

const ALL_SCALES: [TimeScale; 11] = [
    TimeScale::Utc,
    TimeScale::Tai,
    TimeScale::Tt,
    TimeScale::Tcg,
    TimeScale::Tdb,
    TimeScale::Tcb,
    TimeScale::Gpst,
    TimeScale::Gst,
    TimeScale::Bdt,
    TimeScale::Qzsst,
    TimeScale::Glonasst,
];

const CONTINUOUS_SCALES: [TimeScale; 9] = [
    TimeScale::Tai,
    TimeScale::Tt,
    TimeScale::Tcg,
    TimeScale::Tdb,
    TimeScale::Tcb,
    TimeScale::Gpst,
    TimeScale::Gst,
    TimeScale::Bdt,
    TimeScale::Qzsst,
];

const ATOMIC_SCALES: [TimeScale; 6] = [
    TimeScale::Tai,
    TimeScale::Tt,
    TimeScale::Gpst,
    TimeScale::Gst,
    TimeScale::Bdt,
    TimeScale::Qzsst,
];

fn assert_split_bits(actual: JulianDateSplit, expected: JulianDateSplit, ctx: &str) {
    assert_eq!(
        (actual.jd_whole.to_bits(), actual.fraction.to_bits()),
        (expected.jd_whole.to_bits(), expected.fraction.to_bits()),
        "{ctx}: actual={actual:?} expected={expected:?}"
    );
}

fn assert_instant_bits(actual: Instant, expected: Instant, ctx: &str) {
    assert_eq!(actual.scale, expected.scale, "{ctx}: scale mismatch");
    match (actual.repr, expected.repr) {
        (InstantRepr::Nanos(a), InstantRepr::Nanos(b)) => assert_eq!(a, b, "{ctx}: nanos mismatch"),
        (InstantRepr::JulianDate(a), InstantRepr::JulianDate(b)) => {
            assert_split_bits(a, b, ctx);
        }
        other => panic!("{ctx}: repr mismatch: {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// 1. Every second of one full day (2020-06-24) across every conversion family
// ---------------------------------------------------------------------------

#[test]
fn every_second_of_day_unix_and_cross_scale_bijections() {
    // 2020-06-24 00:00:00 UTC -> Unix seconds = 1_592_956_800 (TAI-UTC = 37 s, GPST-UTC = 18 s).
    let day_start_unix_s: i64 = 1_592_956_800;
    let day_start_j2000_s: i64 = day_start_unix_s - J2000_UNIX_SECONDS;

    for sec in 0..86_400_i64 {
        let unix_s = day_start_unix_s + sec;
        let unix_us = unix_s * 1_000_000;
        let unix_ns = i128::from(unix_s) * 1_000_000_000;
        let j2000_s = day_start_j2000_s + sec;

        // Same-scale Unix s / us / ns in UTC and a continuous scale (GPST).
        for scale in [TimeScale::Utc, TimeScale::Gpst] {
            let inst_s = instant_from_unix_seconds(scale, unix_s).unwrap();
            let inst_us = instant_from_unix_microseconds(scale, unix_us).unwrap();
            let inst_ns = instant_from_unix_nanoseconds(scale, unix_ns).unwrap();
            assert_instant_bits(inst_s, inst_us, "unix s == us");
            assert_instant_bits(inst_s, inst_ns, "unix s == ns");
            assert_eq!(instant_to_unix_seconds(inst_s).unwrap(), unix_s);
            assert_eq!(instant_to_unix_microseconds(inst_s).unwrap(), unix_us);
            assert_eq!(instant_to_unix_nanoseconds(inst_s).unwrap(), unix_ns);
            assert_eq!(instant_to_whole_j2000_seconds(inst_s).unwrap(), j2000_s);
            assert_eq!(
                instant_to_j2000_seconds(inst_s).unwrap().to_bits(),
                (j2000_s as f64).to_bits()
            );

            // Split-JD view of the Nanos instant preserves exact whole seconds & nanos.
            let split = instant_to_julian_date_split(inst_s).unwrap();
            assert!((0.0..1.0).contains(&split.fraction));
            let split_inst = Instant::from_julian_date(scale, split);
            assert_eq!(instant_to_unix_seconds(split_inst).unwrap(), unix_s);
            assert_eq!(instant_to_unix_microseconds(split_inst).unwrap(), unix_us);
            assert_eq!(instant_to_unix_nanoseconds(split_inst).unwrap(), unix_ns);
            assert_eq!(instant_to_whole_j2000_seconds(split_inst).unwrap(), j2000_s);
        }

        // Cross-scale UTC Unix -> GPST, TAI, TT, GST, BDT, QZSST, GLONASST and back.
        let gpst = utc_unix_microseconds_to_instant(TimeScale::Gpst, unix_us).unwrap();
        let expected_gpst =
            Instant::from_nanos(TimeScale::Gpst, (i128::from(j2000_s) + 18) * 1_000_000_000);
        assert_instant_bits(gpst, expected_gpst, "UTC us -> GPST");
        assert_eq!(instant_to_utc_unix_seconds(gpst).unwrap(), unix_s);
        assert_eq!(instant_to_utc_unix_microseconds(gpst).unwrap(), unix_us);
        assert_eq!(instant_to_utc_unix_nanoseconds(gpst).unwrap(), unix_ns);

        let tt = utc_unix_seconds_to_instant(TimeScale::Tt, unix_s).unwrap();
        let expected_tt = Instant::from_nanos(
            TimeScale::Tt,
            (i128::from(j2000_s) + 37) * 1_000_000_000 + 32_184_000_000,
        );
        assert_instant_bits(tt, expected_tt, "UTC s -> TT");
        assert_eq!(instant_to_utc_unix_seconds(tt).unwrap(), unix_s);

        let bdt = utc_unix_seconds_to_instant(TimeScale::Bdt, unix_s).unwrap();
        let expected_bdt =
            Instant::from_nanos(TimeScale::Bdt, (i128::from(j2000_s) + 4) * 1_000_000_000);
        assert_instant_bits(bdt, expected_bdt, "UTC s -> BDT");
        assert_eq!(instant_to_utc_unix_seconds(bdt).unwrap(), unix_s);

        // Calendar bijection & bit-identity with civil::split_julian_date.
        let h = (sec / 3_600) as u8;
        let m = ((sec % 3_600) / 60) as u8;
        let s = (sec % 60) as f64;
        let cal_inst = instant_from_calendar(TimeScale::Utc, 2020, 6, 24, h, m, s).unwrap();
        let (exp_whole, exp_frac) = split_julian_date(2020, 6, 24, i32::from(h), i32::from(m), s);
        assert_split_bits(
            cal_inst.julian_date().unwrap(),
            JulianDateSplit {
                jd_whole: exp_whole,
                fraction: exp_frac,
            },
            "calendar vs split_julian_date",
        );
        let back_cal = instant_to_calendar(cal_inst).unwrap();
        assert_eq!(
            back_cal,
            CalendarDateTime {
                scale: TimeScale::Utc,
                year: 2020,
                month: 6,
                day: 24,
                hour: h,
                minute: m,
                second: s,
            }
        );

        // MJD bijection & bit-identity with ModifiedJulianDateSplit::from_instant.
        let mjd = instant_to_mjd_split(cal_inst).unwrap();
        assert_eq!(
            mjd,
            ModifiedJulianDateSplit::from_instant(cal_inst).unwrap()
        );
        assert!((0.0..1.0).contains(&mjd.fraction));
        assert_instant_bits(
            instant_from_mjd_split(TimeScale::Utc, mjd.mjd_whole, mjd.fraction).unwrap(),
            cal_inst,
            "mjd bijection",
        );

        // GPS, Galileo, and BeiDou week/TOW bijections across all 86,400 seconds
        // (2020-06-24 is Wednesday -> dow 3, GPS/Galileo week 2111, BeiDou week 755).
        let tow = (3 * 86_400 + sec) as f64;
        let gps_wt_inst = instant_from_gps_week_tow(2111, tow).unwrap();
        assert_eq!(instant_to_gps_week_tow(gps_wt_inst).unwrap(), (2111, tow));
        let gal_wt_inst = instant_from_galileo_week_tow(2111, tow).unwrap();
        assert_eq!(
            instant_to_galileo_week_tow(gal_wt_inst).unwrap(),
            (2111, tow)
        );
        let bdt_wt_inst = instant_from_beidou_week_tow(755, tow).unwrap();
        assert_eq!(instant_to_beidou_week_tow(bdt_wt_inst).unwrap(), (755, tow));

        // JD <-> MJD split bijection on every second of the day.
        let cal_split = cal_inst.julian_date().unwrap();
        let mjd_from_jd = mjd_split_from_julian_date_split(
            TimeScale::Utc,
            cal_split.jd_whole,
            cal_split.fraction,
        )
        .unwrap();
        let jd_from_mjd = julian_date_split_from_mjd_split(mjd_from_jd).unwrap();
        assert_split_bits(jd_from_mjd, cal_split, "jd <-> mjd every second");

        // Binary64 J2000 seconds split vs ExactEpoch::split_julian_date.
        let bin_split = split_julian_date_from_binary_j2000_seconds(j2000_s as f64).unwrap();
        let (exact_w, exact_f) = ExactEpoch::new(j2000_s, 0).unwrap().split_julian_date();
        assert_split_bits(
            bin_split,
            JulianDateSplit {
                jd_whole: exact_w,
                fraction: exact_f,
            },
            "binary j2000 split vs ExactEpoch",
        );
        assert_eq!(
            instant_to_j2000_seconds(Instant::from_julian_date(TimeScale::Gpst, bin_split))
                .unwrap()
                .to_bits(),
            (j2000_s as f64).to_bits()
        );

        // Whole J2000 seconds vs ionex internal path.
        let whole_inst = instant_from_whole_j2000_seconds(TimeScale::Utc, j2000_s);
        assert_instant_bits(
            whole_inst,
            ionex_epoch_from_j2000_seconds(j2000_s),
            "whole j2000 vs ionex",
        );
        assert_eq!(instant_to_whole_j2000_seconds(whole_inst).unwrap(), j2000_s);
        assert_eq!(exact_j2000_second(whole_inst), Some(j2000_s));
    }
}

#[test]
fn every_second_of_day_timescales_carry_window_and_utc_unix_bridge() {
    // 2020-06-24: across all 86,400 seconds, including 11:58:51..11:59:23 UTC
    // where TimeScales.tt_fraction >= 1.0 (32.184 s window ahead of TAI).
    let day_start_unix_s: i64 = 1_592_956_800;
    let mut saw_tt_over_one = false;
    let mut saw_tdb_over_one = false;
    for sec in 0..86_400_i64 {
        let unix_s = day_start_unix_s + sec;
        let unix_us = unix_s * 1_000_000;
        let ts_s = TimeScales::from_utc_unix_seconds(unix_s).unwrap();
        let ts_us = TimeScales::from_utc_unix_microseconds(unix_us).unwrap();
        let ts_ref = UtcInstant::from_unix_microseconds(unix_us)
            .try_time_scales()
            .unwrap();
        assert_eq!(ts_s, ts_ref, "sec={sec}");
        assert_eq!(ts_us, ts_ref, "sec={sec}");

        if ts_s.tt_fraction >= 1.0 {
            saw_tt_over_one = true;
            // Raw uncarried fraction fails JulianDateSplit::new, whereas
            // normalized tt_julian_date_split carries the whole day cleanly.
            assert!(JulianDateSplit::new(ts_s.jd_whole, ts_s.tt_fraction).is_err());
        }
        if ts_s.tdb_fraction >= 1.0 {
            saw_tdb_over_one = true;
        }
        for split in [
            ts_s.tt_julian_date_split().unwrap(),
            ts_s.ut1_julian_date_split().unwrap(),
            ts_s.tdb_julian_date_split().unwrap(),
            ts_s.tcg_julian_date_split().unwrap(),
            ts_s.tcb_julian_date_split().unwrap(),
        ] {
            assert!(
                (0.0..1.0).contains(&split.fraction),
                "carried fraction must stay in [0, 1) at sec={sec}: {split:?}"
            );
            assert_eq!(split.jd_whole.fract(), 0.0);
        }
    }
    assert!(
        saw_tt_over_one,
        "expected 32.184 s window with tt_fraction >= 1.0"
    );
    assert!(saw_tdb_over_one, "expected window with tdb_fraction >= 1.0");
}

// ---------------------------------------------------------------------------
// 2. January 1, GPS/Galileo/BeiDou week starts, leap-second boundaries,
//    pre-1972 and pre-1960 dates, negative values, range ends, and errors
// ---------------------------------------------------------------------------

#[test]
fn january_first_all_conversions() {
    // 2020-01-01 00:00:00 (Unix = 1_577_836_800, J2000 = 631_108_800, MJD = 58_849,
    // JD = 2_458_849.5, GPS/Galileo continuous week 2086 + 3*86400 s, BDT week 730 + 3*86400 s).
    let unix_s = 1_577_836_800_i64;
    let j2000_s = unix_s - J2000_UNIX_SECONDS;
    let mjd = 58_849.0;
    let jd_midnight = 2_458_849.5;

    for scale in ALL_SCALES {
        let from_cal = instant_from_calendar(scale, 2020, 1, 1, 0, 0, 0.0).unwrap();
        let from_jd = instant_from_julian_date_split(scale, jd_midnight, 0.0).unwrap();
        let from_mjd = instant_from_mjd_split(scale, mjd, 0.0).unwrap();
        let from_j2000 = instant_from_j2000_seconds(scale, j2000_s as f64).unwrap();
        assert_instant_bits(from_cal, from_jd, "Jan 1 cal == jd");
        assert_instant_bits(from_cal, from_mjd, "Jan 1 cal == mjd");
        assert_instant_bits(from_cal, from_j2000, "Jan 1 cal == j2000");

        let from_unix = instant_from_unix_seconds(scale, unix_s).unwrap();
        assert_eq!(instant_to_calendar(from_unix).unwrap().year, 2020);
        assert_eq!(instant_to_calendar(from_unix).unwrap().month, 1);
        assert_eq!(instant_to_calendar(from_unix).unwrap().day, 1);
        assert_split_bits(
            instant_to_julian_date_split(from_unix).unwrap(),
            JulianDateSplit {
                jd_whole: jd_midnight,
                fraction: 0.0,
            },
            "Jan 1 unix -> split",
        );
        assert_eq!(instant_to_mjd_split(from_unix).unwrap().mjd_whole, mjd);
        assert_eq!(instant_to_whole_j2000_seconds(from_unix).unwrap(), j2000_s);
    }

    // Cross-scale UTC Jan 1 2020 -> all scales and back (including coordinate TDB/TCG/TCB).
    for scale in ALL_SCALES {
        let inst = utc_unix_seconds_to_instant(scale, unix_s).unwrap();
        assert_eq!(
            instant_to_utc_unix_seconds(inst).unwrap(),
            unix_s,
            "Jan 1 UTC -> {scale:?} -> UTC"
        );
    }

    // GNSS weeks on Jan 1 2020 (Wednesday -> 3 * 86_400 = 259_200 s).
    assert_eq!(week_from_calendar(TimeScale::Gpst, 2020, 1, 1), Some(2086));
    assert_eq!(week_from_calendar(TimeScale::Bdt, 2020, 1, 1), Some(730));
    let gpst = instant_from_gps_week_tow(2086, 259_200.0).unwrap();
    let gst = instant_from_galileo_week_tow(2086, 259_200.0).unwrap();
    let bdt = instant_from_beidou_week_tow(730, 259_200.0).unwrap();
    assert_eq!(instant_to_gps_week_tow(gpst).unwrap(), (2086, 259_200.0));
    assert_eq!(instant_to_galileo_week_tow(gst).unwrap(), (2086, 259_200.0));
    assert_eq!(instant_to_beidou_week_tow(bdt).unwrap(), (730, 259_200.0));
    assert_eq!(instant_to_calendar(gpst).unwrap().year, 2020);
    assert_eq!(instant_to_calendar(bdt).unwrap().year, 2020);
}

#[test]
fn leap_second_before_during_and_after() {
    // 2016-12-31 23:59:59 UTC (TAI-UTC = 36 s, GPST-UTC = 17 s, BDT-UTC = 3 s).
    // 2016-12-31 23:59:60 UTC (inserted leap second).
    // 2017-01-01 00:00:00 UTC (TAI-UTC = 37 s, GPST-UTC = 18 s, BDT-UTC = 4 s).
    let before_s = 1_483_228_799_i64;
    let after_s = 1_483_228_800_i64;
    let before_us = before_s * 1_000_000 + 999_999;
    let after_us = after_s * 1_000_000;
    let before_ns = i128::from(before_s) * 1_000_000_000 + 999_999_999;
    let after_ns = i128::from(after_s) * 1_000_000_000;

    // Crossing the leap second: GPST advances by 2 seconds between 23:59:59 and 00:00:00.
    let gpst_before = utc_unix_seconds_to_instant(TimeScale::Gpst, before_s).unwrap();
    let gpst_after = utc_unix_seconds_to_instant(TimeScale::Gpst, after_s).unwrap();
    assert_eq!(
        instant_to_unix_seconds(gpst_after).unwrap()
            - instant_to_unix_seconds(gpst_before).unwrap(),
        2
    );
    assert_eq!(instant_to_utc_unix_seconds(gpst_before).unwrap(), before_s);
    assert_eq!(instant_to_utc_unix_seconds(gpst_after).unwrap(), after_s);

    // Sub-microsecond and nanosecond boundaries right before/after the leap second.
    let gpst_before_us = utc_unix_microseconds_to_instant(TimeScale::Gpst, before_us).unwrap();
    let gpst_after_us = utc_unix_microseconds_to_instant(TimeScale::Gpst, after_us).unwrap();
    assert_eq!(
        instant_to_unix_microseconds(gpst_after_us).unwrap()
            - instant_to_unix_microseconds(gpst_before_us).unwrap(),
        1_000_001
    );
    assert_eq!(
        instant_to_utc_unix_microseconds(gpst_before_us).unwrap(),
        before_us
    );
    assert_eq!(
        instant_to_utc_unix_microseconds(gpst_after_us).unwrap(),
        after_us
    );

    let tai_before_ns = utc_unix_nanoseconds_to_instant(TimeScale::Tai, before_ns).unwrap();
    let tai_after_ns = utc_unix_nanoseconds_to_instant(TimeScale::Tai, after_ns).unwrap();
    assert_eq!(
        instant_to_unix_nanoseconds(tai_after_ns).unwrap()
            - instant_to_unix_nanoseconds(tai_before_ns).unwrap(),
        1_000_000_001
    );
    assert_eq!(
        instant_to_utc_unix_nanoseconds(tai_before_ns).unwrap(),
        before_ns
    );
    assert_eq!(
        instant_to_utc_unix_nanoseconds(tai_after_ns).unwrap(),
        after_ns
    );

    // Every atomic instant inside the inserted leap second [23:59:60, 23:59:61)
    // is refused by instant_to_utc_unix_* with InvalidLeapSecond.
    let gpst_during_s = instant_from_unix_seconds(TimeScale::Gpst, after_s + 17).unwrap();
    let gpst_during_mid =
        instant_from_unix_microseconds(TimeScale::Gpst, after_us + 17_500_000).unwrap();
    let tai_during = instant_from_unix_seconds(TimeScale::Tai, after_s + 36).unwrap();
    let bdt_during = instant_from_unix_seconds(TimeScale::Bdt, after_s + 3).unwrap();
    let tt_during = instant_from_unix_nanoseconds(
        TimeScale::Tt,
        i128::from(after_s + 36) * 1_000_000_000 + 32_184_000_000,
    )
    .unwrap();
    for inst in [
        gpst_during_s,
        gpst_during_mid,
        tai_during,
        bdt_during,
        tt_during,
    ] {
        let err = instant_to_utc_unix_seconds(inst).unwrap_err();
        assert!(
            matches!(
                err,
                TimeConversionError::InvalidLeapSecond {
                    field: "instant",
                    ..
                }
            ),
            "expected InvalidLeapSecond for {inst:?}, got {err:?}"
        );
        let err_ns = instant_to_utc_unix_nanoseconds(inst).unwrap_err();
        assert!(matches!(
            err_ns,
            TimeConversionError::InvalidLeapSecond {
                field: "instant",
                ..
            }
        ));
    }

    // Calendar :60 accepted on UTC 23:59 and GLONASST 02:59, matches bias::civil_datetime_instant,
    // and bijects through instant_to_calendar.
    for (scale, y, m, d, h, min, sec) in [
        (TimeScale::Utc, 2016, 12, 31, 23, 59, 60.0),
        (TimeScale::Utc, 2016, 12, 31, 23, 59, 60.5),
        (TimeScale::Glonasst, 2017, 1, 1, 2, 59, 60.0),
        (TimeScale::Glonasst, 2017, 1, 1, 2, 59, 60.5),
    ] {
        let inst = instant_from_calendar(scale, y, m, d, h, min, sec).unwrap();
        let ref_inst = civil_datetime_instant(
            CivilDateTime {
                year: y,
                month: m,
                day: d,
                hour: h,
                minute: min,
                second: sec,
            },
            scale,
        )
        .unwrap();
        assert_instant_bits(
            inst,
            ref_inst,
            "leap calendar vs bias::civil_datetime_instant",
        );
        let back = instant_to_calendar(inst).unwrap();
        assert_eq!(back.scale, scale);
        assert_eq!(
            (back.year, back.month, back.day, back.hour, back.minute),
            (y, m, d, h, min)
        );
        assert_eq!(back.second.to_bits(), sec.to_bits());

        // Continuous extractors must refuse stored :60 labels with InvalidLeapSecond.
        assert!(matches!(
            instant_to_unix_seconds(inst),
            Err(TimeConversionError::InvalidLeapSecond {
                field: "instant",
                ..
            })
        ));
        assert!(matches!(
            instant_to_utc_unix_seconds(inst),
            Err(TimeConversionError::InvalidLeapSecond {
                field: "instant",
                ..
            })
        ));
        assert!(matches!(
            instant_to_whole_j2000_seconds(inst),
            Err(TimeConversionError::InvalidLeapSecond {
                field: "instant",
                ..
            })
        ));
        assert!(matches!(
            instant_to_j2000_seconds(inst),
            Err(TimeConversionError::InvalidLeapSecond {
                field: "instant",
                ..
            })
        ));
        assert!(matches!(
            instant_to_julian_date_split(inst),
            Err(TimeConversionError::InvalidLeapSecond {
                field: "instant",
                ..
            })
        ));
        assert!(matches!(
            instant_to_mjd_split(inst),
            Err(TimeConversionError::InvalidLeapSecond {
                field: "instant",
                ..
            })
        ));
    }

    // Continuous scales reject :60 everywhere with InvalidLeapSecond naming "second".
    for scale in CONTINUOUS_SCALES {
        let err = instant_from_calendar(scale, 2016, 12, 31, 23, 59, 60.0).unwrap_err();
        assert_eq!(err.field(), "second");
        assert!(matches!(
            err,
            TimeConversionError::InvalidLeapSecond { field: "second", scale: s, .. } if s == scale
        ));
    }
    // Non-leap UTC day rejects :60 with InvalidLeapSecond naming "second".
    let err = instant_from_calendar(TimeScale::Utc, 2020, 6, 24, 23, 59, 60.0).unwrap_err();
    assert!(matches!(
        err,
        TimeConversionError::InvalidLeapSecond {
            field: "second",
            scale: TimeScale::Utc,
            ..
        }
    ));
}

#[test]
fn pre_1972_rubber_seconds_and_pre_1960_table_boundary() {
    // 1965-03-10 11:59:10 UTC (inside 1960..1972 rubber-second era).
    let pre72_s = UtcInstant::from_utc(1965, 3, 10, 11, 59, 10, 0)
        .unwrap()
        .unix_microseconds()
        / 1_000_000;
    let pre72_us = pre72_s * 1_000_000 + 123_456;
    let pre72_ns = i128::from(pre72_s) * 1_000_000_000 + 123_456_789;

    for scale in ATOMIC_SCALES {
        let inst_s = utc_unix_seconds_to_instant(scale, pre72_s).unwrap();
        assert!(inst_s.julian_date().is_some());
        assert_eq!(instant_to_utc_unix_seconds(inst_s).unwrap(), pre72_s);

        let inst_us = utc_unix_microseconds_to_instant(scale, pre72_us).unwrap();
        assert_eq!(instant_to_utc_unix_microseconds(inst_us).unwrap(), pre72_us);

        let inst_ns = utc_unix_nanoseconds_to_instant(scale, pre72_ns).unwrap();
        assert_eq!(instant_to_utc_unix_nanoseconds(inst_ns).unwrap(), pre72_ns);
    }

    // 1960-01-01 00:00:00 UTC is the exact start of the leap-second table.
    let start_1960_s = UtcInstant::from_utc(1960, 1, 1, 0, 0, 0, 0)
        .unwrap()
        .unix_microseconds()
        / 1_000_000;
    for scale in ALL_SCALES {
        let inst = utc_unix_seconds_to_instant(scale, start_1960_s).unwrap();
        assert_eq!(
            instant_to_utc_unix_seconds(inst).unwrap(),
            start_1960_s,
            "1960-01-01T00:00:00 UTC -> {scale:?} -> UTC"
        );
    }

    // Pre-1972 positive-step segment starts biject cleanly across atomic scales.
    for (y, m, d) in [(1961, 1, 1), (1964, 4, 1), (1968, 2, 1)] {
        let step_s = UtcInstant::from_utc(y, m, d, 0, 0, 0, 0)
            .unwrap()
            .unix_microseconds()
            / 1_000_000;
        for scale in ATOMIC_SCALES {
            let inst = utc_unix_seconds_to_instant(scale, step_s).unwrap();
            assert_eq!(
                instant_to_utc_unix_seconds(inst).unwrap(),
                step_s,
                "{y}-{m:02}-{d:02} -> {scale:?} -> UTC"
            );
        }
    }

    // 1959-12-31 23:59:59 UTC precedes the leap-second table -> BeforeLeapSecondTable.
    let before_1960_s = start_1960_s - 1;
    for scale in [
        TimeScale::Tai,
        TimeScale::Tt,
        TimeScale::Gpst,
        TimeScale::Gst,
        TimeScale::Bdt,
        TimeScale::Qzsst,
        TimeScale::Tdb,
        TimeScale::Tcg,
        TimeScale::Tcb,
    ] {
        let err = utc_unix_seconds_to_instant(scale, before_1960_s).unwrap_err();
        assert!(
            matches!(
                err,
                TimeConversionError::BeforeLeapSecondTable {
                    field: "utc_unix_seconds",
                    ..
                }
            ),
            "expected BeforeLeapSecondTable for {scale:?}, got {err:?}"
        );
    }
    // Reverse from a 1959 TAI/GPST instant also returns BeforeLeapSecondTable.
    let tai_1959 = instant_from_calendar(TimeScale::Tai, 1959, 12, 31, 23, 59, 59.0).unwrap();
    assert!(matches!(
        instant_to_utc_unix_seconds(tai_1959),
        Err(TimeConversionError::BeforeLeapSecondTable {
            field: "instant",
            ..
        })
    ));

    // Pre-1972 skipped UTC labels (1961-07-31 23:59:59.95 and 1968-01-31 23:59:59.9).
    let ok_1961_us = UtcInstant::from_utc(1961, 7, 31, 23, 59, 59, 949_999)
        .unwrap()
        .unix_microseconds();
    let skipped_1961_us = UtcInstant::from_utc(1961, 7, 31, 23, 59, 59, 950_000)
        .unwrap()
        .unix_microseconds();
    let ok_1961 = utc_unix_microseconds_to_instant(TimeScale::Tai, ok_1961_us).unwrap();
    assert_eq!(
        instant_to_utc_unix_microseconds(ok_1961).unwrap(),
        ok_1961_us
    );
    assert!(matches!(
        utc_unix_microseconds_to_instant(TimeScale::Tai, skipped_1961_us),
        Err(TimeConversionError::InvalidLeapSecond {
            field: "utc_unix_microseconds",
            scale: TimeScale::Utc,
            ..
        })
    ));
    let next_1961_us = UtcInstant::from_utc(1961, 8, 1, 0, 0, 0, 0)
        .unwrap()
        .unix_microseconds();
    let next_1961 = utc_unix_microseconds_to_instant(TimeScale::Tai, next_1961_us).unwrap();
    assert_eq!(
        instant_to_utc_unix_microseconds(next_1961).unwrap(),
        next_1961_us
    );

    // 1971-12-31 23:59:59 -> 1972-01-01 00:00:00 transition into exact integer leaps.
    let end_1971_s = UtcInstant::from_utc(1971, 12, 31, 23, 59, 59, 0)
        .unwrap()
        .unix_microseconds()
        / 1_000_000;
    let start_1972_s = end_1971_s + 1;
    let gpst_1971 = utc_unix_seconds_to_instant(TimeScale::Gpst, end_1971_s).unwrap();
    let gpst_1972 = utc_unix_seconds_to_instant(TimeScale::Gpst, start_1972_s).unwrap();
    assert!(gpst_1971.julian_date().is_some());
    assert!(matches!(gpst_1972.repr, InstantRepr::Nanos(_)));
    assert_eq!(instant_to_utc_unix_seconds(gpst_1971).unwrap(), end_1971_s);
    assert_eq!(
        instant_to_utc_unix_seconds(gpst_1972).unwrap(),
        start_1972_s
    );

    // Pre-1960 same-scale Unix / calendar / JD / MJD / J2000 still work cleanly.
    let utc_1959 = instant_from_unix_seconds(TimeScale::Utc, before_1960_s).unwrap();
    assert_eq!(instant_to_unix_seconds(utc_1959).unwrap(), before_1960_s);
    assert_eq!(
        instant_to_utc_unix_seconds(utc_1959).unwrap(),
        before_1960_s
    );
}

#[test]
fn gnss_week_starts_carries_borrows_and_scale_checks() {
    // GPS week 0 start: 1980-01-06T00:00:00 GPST = JD 2444244.5.
    let gps0 = instant_from_gps_week_tow(0, 0.0).unwrap();
    assert_split_bits(
        gps0.julian_date().unwrap(),
        JulianDateSplit {
            jd_whole: 2_444_244.5,
            fraction: 0.0,
        },
        "GPS week 0",
    );
    assert_eq!(instant_to_gps_week_tow(gps0).unwrap(), (0, 0.0));
    assert_instant_bits(
        gps0,
        GpsCoordSeconds::new(TimeScale::Gpst, 0, 0.0)
            .unwrap()
            .to_instant()
            .unwrap(),
        "GPS week 0 vs GpsCoordSeconds",
    );

    // Galileo continuous week 1024 (1999-08-22T00:00:00 GST, broadcast week 0).
    let gal1024 = instant_from_galileo_week_tow(1024, 0.0).unwrap();
    assert_eq!(
        instant_to_calendar(gal1024).unwrap(),
        CalendarDateTime {
            scale: TimeScale::Gst,
            year: 1999,
            month: 8,
            day: 22,
            hour: 0,
            minute: 0,
            second: 0.0,
        }
    );
    assert_eq!(instant_to_galileo_week_tow(gal1024).unwrap(), (1024, 0.0));

    // BeiDou week 0 start: 2006-01-01T00:00:00 BDT = JD 2453736.5.
    let bdt0 = instant_from_beidou_week_tow(0, 0.0).unwrap();
    assert_split_bits(
        bdt0.julian_date().unwrap(),
        JulianDateSplit {
            jd_whole: BDT_EPOCH_JD,
            fraction: 0.0,
        },
        "BDT week 0",
    );
    assert_eq!(instant_to_beidou_week_tow(bdt0).unwrap(), (0, 0.0));

    // QZSS week via GnssWeekTow.
    let qz = GnssWeekTow::new(TimeScale::Qzsst, 2200, 12_345.25).unwrap();
    let qz_inst = qz.to_instant().unwrap();
    assert_eq!(GnssWeekTow::from_instant(qz_inst).unwrap(), qz);

    // Positive overflow carry and negative borrow.
    let carried = instant_from_gps_week_tow(100, SECONDS_PER_WEEK + 5.5).unwrap();
    assert_eq!(instant_to_gps_week_tow(carried).unwrap(), (101, 5.5));
    let borrowed = instant_from_gps_week_tow(100, -10.25).unwrap();
    assert_eq!(
        instant_to_gps_week_tow(borrowed).unwrap(),
        (99, SECONDS_PER_WEEK - 10.25)
    );

    // Negative before week 0 is refused (never clamped to week 0).
    assert!(matches!(
        instant_from_gps_week_tow(0, -1.0),
        Err(TimeConversionError::OutOfRange { field: "tow_s", .. })
    ));
    let pre_gps = instant_from_calendar(TimeScale::Gpst, 1979, 12, 31, 23, 59, 59.0).unwrap();
    assert!(matches!(
        instant_to_gps_week_tow(pre_gps),
        Err(TimeConversionError::OutOfRange {
            field: "instant",
            ..
        })
    ));

    // Week overflow past u32::MAX refused.
    assert!(matches!(
        instant_from_gps_week_tow(u32::MAX, SECONDS_PER_WEEK),
        Err(TimeConversionError::OutOfRange { field: "tow_s", .. })
    ));
    let max_week_end = instant_from_gps_week_tow(u32::MAX, 604_799.0).unwrap();
    assert_eq!(
        instant_to_gps_week_tow(max_week_end).unwrap(),
        (u32::MAX, 604_799.0)
    );

    // Non-GNSS and wrong scales refused with UnsupportedScale.
    assert!(matches!(
        instant_from_gnss_week_tow(GnssWeekTow {
            system: TimeScale::Utc,
            week: 100,
            tow_s: 0.0,
        }),
        Err(TimeConversionError::UnsupportedScale {
            field: "system",
            scale: TimeScale::Utc,
            ..
        })
    ));
    assert!(matches!(
        instant_to_gps_week_tow(gal1024),
        Err(TimeConversionError::UnsupportedScale {
            field: "scale",
            scale: TimeScale::Gst,
            ..
        })
    ));
    assert!(matches!(
        instant_to_galileo_week_tow(gps0),
        Err(TimeConversionError::UnsupportedScale {
            field: "scale",
            scale: TimeScale::Gpst,
            ..
        })
    ));
    assert!(matches!(
        instant_to_beidou_week_tow(gps0),
        Err(TimeConversionError::UnsupportedScale {
            field: "scale",
            scale: TimeScale::Gpst,
            ..
        })
    ));
}

#[test]
fn negative_values_range_ends_and_typed_errors() {
    // Negative Unix seconds/microseconds/nanoseconds (pre-1970) and i64/i128 ends.
    for s in [i64::MIN, -1_000_000_000, -1, 0, 1, i64::MAX] {
        let inst = instant_from_unix_seconds(TimeScale::Tai, s).unwrap();
        assert_eq!(instant_to_unix_seconds(inst).unwrap(), s);
    }
    for us in [i64::MIN, -1_000_000_001, -1, 0, 1, i64::MAX] {
        let inst = instant_from_unix_microseconds(TimeScale::Utc, us).unwrap();
        assert_eq!(instant_to_unix_microseconds(inst).unwrap(), us);
    }
    for ns in [
        i128::MIN + J2000_UNIX_NANOS,
        -1_000_000_000_001,
        -1,
        0,
        1,
        i128::MAX,
    ] {
        let inst = instant_from_unix_nanoseconds(TimeScale::Tt, ns).unwrap();
        assert_eq!(instant_to_unix_nanoseconds(inst).unwrap(), ns);
    }
    assert!(matches!(
        instant_from_unix_nanoseconds(TimeScale::Tt, i128::MIN),
        Err(TimeConversionError::OutOfRange {
            field: "unix_nanoseconds",
            ..
        })
    ));

    // Whole J2000 seconds at i64 ends.
    for s in [i64::MIN, -86_400, -43_200, -1, 0, 1, 43_200, i64::MAX] {
        let inst = instant_from_whole_j2000_seconds(TimeScale::Utc, s);
        assert_eq!(instant_to_whole_j2000_seconds(inst).unwrap(), s);
        assert_eq!(exact_j2000_second(inst), Some(s));
    }

    // Binary64 J2000 seconds: negative, tiny subnormal, -0.0, and large ends.
    for s in [
        -9_223_372_036_854_775_808.0,
        -1.0e15,
        -86_400.0,
        -43_200.0 - libm::scalbn(1.0, -37),
        -43_200.0,
        -0.5,
        -f64::from_bits(1),
        -0.0,
        0.0,
        f64::from_bits(1),
        0.5,
        43_200.0 - libm::scalbn(1.0, -37),
        800_004_500.1,
        9_223_372_036_854_774_784.0,
    ] {
        let split = split_julian_date_from_binary_j2000_seconds(s).unwrap();
        assert!((0.0..1.0).contains(&split.fraction), "s={s}: {split:?}");
        assert_eq!(split.jd_whole.fract().abs(), 0.5, "s={s}: {split:?}");
    }
    assert!(matches!(
        split_julian_date_from_binary_j2000_seconds(f64::NAN),
        Err(TimeConversionError::NotFinite { field: "j2000_s" })
    ));
    assert!(matches!(
        split_julian_date_from_binary_j2000_seconds(f64::INFINITY),
        Err(TimeConversionError::NotFinite { field: "j2000_s" })
    ));
    assert!(matches!(
        split_julian_date_from_binary_j2000_seconds(1.0e25),
        Err(TimeConversionError::OutOfRange {
            field: "j2000_s",
            ..
        })
    ));

    // Negative JD, negative MJD, negative fraction carry, and tiny negative fraction.
    let neg_jd = normalize_julian_date_split(-100.5, -0.25).unwrap();
    assert_split_bits(
        neg_jd,
        JulianDateSplit {
            jd_whole: -101.5,
            fraction: 0.75,
        },
        "negative JD carry",
    );
    let tiny_neg = normalize_julian_date_split(2_451_545.0, -1.0e-20).unwrap();
    assert_split_bits(
        tiny_neg,
        JulianDateSplit {
            jd_whole: 2_451_545.0,
            fraction: 0.0,
        },
        "tiny negative fraction carry",
    );
    let neg_mjd = normalize_mjd_split(TimeScale::Tt, -10.0, -1.25).unwrap();
    assert_eq!(neg_mjd.mjd_whole, -12.0);
    assert_eq!(neg_mjd.fraction, 0.75);
    let mjd_jd = julian_date_split_from_mjd_split(neg_mjd).unwrap();
    let mjd_back =
        mjd_split_from_julian_date_split(TimeScale::Tt, mjd_jd.jd_whole, mjd_jd.fraction).unwrap();
    assert_eq!(mjd_back, neg_mjd);

    // Calendar year bounds 0000 and 9999 and every field error.
    let y0 = instant_from_calendar(TimeScale::Tai, 0, 1, 1, 0, 0, 0.0).unwrap();
    assert_eq!(instant_to_calendar(y0).unwrap().year, 0);
    let y9999 = instant_from_calendar(TimeScale::Tai, 9999, 12, 31, 23, 59, 59.999_999).unwrap();
    assert_eq!(instant_to_calendar(y9999).unwrap().year, 9999);
    assert_eq!(
        instant_from_calendar(TimeScale::Tai, -1, 1, 1, 0, 0, 0.0)
            .unwrap_err()
            .field(),
        "year"
    );
    assert_eq!(
        instant_from_calendar(TimeScale::Tai, 10_000, 1, 1, 0, 0, 0.0)
            .unwrap_err()
            .field(),
        "year"
    );
    assert_eq!(
        instant_from_calendar(TimeScale::Tai, 2020, 13, 1, 0, 0, 0.0)
            .unwrap_err()
            .field(),
        "month"
    );
    assert_eq!(
        instant_from_calendar(TimeScale::Tai, 2021, 2, 29, 0, 0, 0.0)
            .unwrap_err()
            .field(),
        "day"
    );
    assert_eq!(
        instant_from_calendar(TimeScale::Tai, 2020, 6, 24, 24, 0, 0.0)
            .unwrap_err()
            .field(),
        "hour"
    );
    assert_eq!(
        instant_from_calendar(TimeScale::Tai, 2020, 6, 24, 0, 60, 0.0)
            .unwrap_err()
            .field(),
        "minute"
    );
    assert_eq!(
        instant_from_calendar(TimeScale::Tai, 2020, 6, 24, 0, 0, -0.001)
            .unwrap_err()
            .field(),
        "second"
    );
    assert!(matches!(
        instant_from_calendar(TimeScale::Tai, 2020, 6, 24, 0, 0, f64::NAN),
        Err(TimeConversionError::NotFinite { field: "second" })
    ));

    // NotFinite & OutOfRange on JD/MJD splits.
    assert!(matches!(
        normalize_julian_date_split(f64::NAN, 0.0),
        Err(TimeConversionError::NotFinite { field: "jd_whole" })
    ));
    assert!(matches!(
        normalize_julian_date_split(2_451_545.0, f64::INFINITY),
        Err(TimeConversionError::NotFinite { field: "fraction" })
    ));
    assert!(matches!(
        normalize_julian_date_split(f64::MAX, 0.0),
        Err(TimeConversionError::OutOfRange {
            field: "jd_whole",
            ..
        })
    ));
    assert!(matches!(
        normalize_mjd_split(TimeScale::Utc, f64::NAN, 0.0),
        Err(TimeConversionError::NotFinite { field: "mjd_whole" })
    ));
    assert!(matches!(
        normalize_mjd_split(TimeScale::Utc, 51_544.0, f64::NEG_INFINITY),
        Err(TimeConversionError::NotFinite { field: "fraction" })
    ));

    // Non-whole instants refused with NotWholeUnit.
    let half_sec = Instant::from_nanos(TimeScale::Gpst, 500_000_000);
    assert!(matches!(
        instant_to_whole_j2000_seconds(half_sec),
        Err(TimeConversionError::NotWholeUnit {
            field: "instant",
            ..
        })
    ));
    assert!(matches!(
        instant_to_unix_seconds(half_sec),
        Err(TimeConversionError::NotWholeUnit {
            field: "instant",
            ..
        })
    ));
    let sub_us = Instant::from_nanos(TimeScale::Gpst, 1_500);
    assert!(matches!(
        instant_to_unix_microseconds(sub_us),
        Err(TimeConversionError::NotWholeUnit {
            field: "instant",
            ..
        })
    ));
    // One ULP off a whole second split is refused with NotWholeUnit.
    let nudged = Instant::from_julian_date(
        TimeScale::Utc,
        JulianDateSplit {
            jd_whole: 2_451_545.0,
            fraction: (11.0 / SECONDS_PER_DAY).next_up(),
        },
    );
    assert!(matches!(
        instant_to_whole_j2000_seconds(nudged),
        Err(TimeConversionError::NotWholeUnit {
            field: "instant",
            ..
        })
    ));
}

#[test]
fn existing_engine_paths_match_bit_for_bit() {
    // 1. ISO 8601 parser vs instant_from_calendar on ordinary and leap epochs.
    for (text, scale, y, m, d, h, min, s) in [
        (
            "2000-01-01T12:00:00",
            TimeScale::Gpst,
            2000,
            1,
            1,
            12,
            0,
            0.0,
        ),
        (
            "2020-06-24T12:34:56.123456789",
            TimeScale::Tai,
            2020,
            6,
            24,
            12,
            34,
            56.123_456_789,
        ),
        (
            "2016-12-31T23:59:60Z",
            TimeScale::Utc,
            2016,
            12,
            31,
            23,
            59,
            60.0,
        ),
        (
            "2016-12-31T23:59:60.5Z",
            TimeScale::Utc,
            2016,
            12,
            31,
            23,
            59,
            60.5,
        ),
    ] {
        let iso = Instant::parse_iso8601(text, scale, Iso8601Options::default()).unwrap();
        let cal = instant_from_calendar(scale, y, m, d, h, min, s).unwrap();
        assert_instant_bits(cal, iso, text);
    }

    // 2. TimeScales::from_utc_unix_microseconds_validated_with_tables vs from_utc_validated_with_tables.
    let tables = TimeTables::embedded();
    let unix_us = UtcInstant::from_utc(2020, 6, 24, 11, 59, 10, 654_321)
        .unwrap()
        .unix_microseconds();
    let from_unix = TimeScales::from_utc_unix_microseconds_validated_with_tables(
        unix_us,
        ValidityMode::Strict,
        tables,
    )
    .unwrap();
    let from_cal = TimeScales::from_utc_validated_with_tables(
        2020,
        6,
        24,
        11,
        59,
        10.0 + 654_321.0 / 1_000_000.0,
        ValidityMode::Strict,
        tables,
    )
    .unwrap();
    assert_eq!(from_unix, from_cal);

    // 3. CalendarDateTime::to_time_scales vs TimeScales::from_scale.
    let cal_gpst = CalendarDateTime::new(TimeScale::Gpst, 2020, 6, 24, 12, 0, 18.25).unwrap();
    assert_eq!(
        cal_gpst.to_time_scales().unwrap(),
        TimeScales::from_scale(TimeScale::Gpst, 2020, 6, 24, 12, 0, 18.25).unwrap()
    );
}

// ---------------------------------------------------------------------------
// 3. Bit-by-bit comparisons against hand-built arithmetic patterns
// ---------------------------------------------------------------------------

/// Hand-built UTC-microseconds-to-GPST formula: exact post-1972 nanos, and
/// pre-1972 TT fraction minus 51.184 / 86400 carried on a noon anchor.
fn hand_built_utc_micros_to_gpst(epoch_unix_us: i64) -> Option<Instant> {
    const POST_1972_US: i64 = 730 * 86_400_000_000;
    const J2000_US: i64 = 946_728_000_000_000;
    let scales = UtcInstant::from_unix_microseconds(epoch_unix_us).try_time_scales()?;
    if epoch_unix_us >= POST_1972_US {
        let unix_days = epoch_unix_us.div_euclid(86_400_000_000);
        let midnight_jd = 2_400_000.5 + (unix_days + 40_587) as f64;
        let tai_minus_utc_s = tai_utc_offset_s(midnight_jd);
        if tai_minus_utc_s.is_finite() && tai_minus_utc_s.fract() == 0.0 {
            let gps_minus_utc_s = tai_minus_utc_s as i64 - 19;
            let gps_us = i128::from(epoch_unix_us) - i128::from(J2000_US)
                + i128::from(gps_minus_utc_s) * 1_000_000;
            return Some(Instant::from_nanos(TimeScale::Gpst, gps_us * 1_000));
        }
    }
    let fraction = scales.tt_fraction - 51.184 / 86_400.0;
    let carry = fraction.floor();
    let split = JulianDateSplit::new(scales.jd_whole + carry, fraction - carry).ok()?;
    Some(Instant::from_julian_date(TimeScale::Gpst, split))
}

/// Hand-built binary64 J2000 midnight split (exact bit-level long division).
fn hand_built_binary_midnight_split(j2000_s: f64) -> (f64, f64) {
    let bits = j2000_s.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    let mut sig = i128::from(bits & ((1_u64 << 52) - 1));
    let exp = if biased == 0 {
        -1074
    } else {
        sig |= 1 << 52;
        biased - 1075
    };
    if bits >> 63 == 1 {
        sig = -sig;
    }
    if exp < -110 {
        return (2_451_544.5, 0.5);
    }
    let scale = (-exp).max(0) as u32;
    let unit = 1_i128 << scale;
    let value = sig << exp.max(0);
    let per_day = 86_400_i128 * unit;
    let from_midnight = value + 43_200_i128 * unit;
    let day = from_midnight.div_euclid(per_day);
    let within = from_midnight.rem_euclid(per_day) as u128;
    let denom = per_day as u128;
    let frac = if within == 0 {
        0.0
    } else {
        let mut rem = within;
        let mut q: u64 = 0;
        let mut sig_bits = 0_u32;
        let mut place = 0_u32;
        while sig_bits < 54 {
            rem <<= 1;
            place += 1;
            let bit = rem >= denom;
            if bit {
                rem -= denom;
            }
            if sig_bits > 0 || bit {
                q = (q << 1) | u64::from(bit);
                sig_bits += 1;
            }
        }
        let up = q & 1 == 1 && (rem != 0 || q & 2 != 0);
        let mant = (q >> 1) + u64::from(up);
        mant as f64 * f64::from_bits(u64::from(1023 - (place - 1)) << 52)
    };
    (2_451_544.5 + day as f64, frac)
}

/// Hand-built whole-second reader limited to the noon-anchored split form.
fn hand_built_reader_epoch_whole_second(epoch: &Instant) -> Option<i64> {
    match epoch.repr {
        InstantRepr::Nanos(nanos) => {
            if nanos.rem_euclid(1_000_000_000) != 0 {
                return None;
            }
            i64::try_from(nanos.div_euclid(1_000_000_000)).ok()
        }
        InstantRepr::JulianDate(split) => {
            let (origin, _) = split_julian_date_from_j2000_seconds(0);
            let days = split.jd_whole - origin;
            if !days.is_finite() || days.fract() != 0.0 || days.abs() >= 9.007_199_254_740_992e15 {
                return None;
            }
            let residual = (split.fraction * 86_400.0).round();
            if !(0.0..86_400.0).contains(&residual) {
                return None;
            }
            let seconds = (days as i128)
                .checked_mul(86_400)?
                .checked_add(residual as i128)?;
            let seconds = i64::try_from(seconds).ok()?;
            let (jd_whole, fraction) = split_julian_date_from_j2000_seconds(seconds);
            (jd_whole.to_bits() == split.jd_whole.to_bits()
                && fraction.to_bits() == split.fraction.to_bits())
            .then_some(seconds)
        }
    }
}

#[test]
fn compare_hand_built_utc_micros_to_gpst_by_bits() {
    // Post-1972 (1972-01-01 through 2020-06-24 and leap boundaries): bit-identical.
    for us in [
        UtcInstant::from_utc(1972, 1, 1, 0, 0, 0, 0)
            .unwrap()
            .unix_microseconds(),
        UtcInstant::from_utc(2016, 12, 31, 23, 59, 59, 999_999)
            .unwrap()
            .unix_microseconds(),
        UtcInstant::from_utc(2017, 1, 1, 0, 0, 0, 0)
            .unwrap()
            .unix_microseconds(),
        UtcInstant::from_utc(2020, 6, 24, 11, 59, 10, 500_000)
            .unwrap()
            .unix_microseconds(),
    ] {
        let engine = utc_unix_microseconds_to_instant(TimeScale::Gpst, us).unwrap();
        let hand = hand_built_utc_micros_to_gpst(us).unwrap();
        assert_instant_bits(engine, hand, "post-1972 UTC us -> GPST");
    }

    // Pre-1972 rubber-second era (1965-03-10 11:59:10 UTC): hand-built version
    // subtracts 51.184/86400 from Skyfield's noon-anchored tt_fraction (two
    // float steps), whereas the engine computes exact rational TAI-UTC - 19 s
    // on the civil-midnight anchor. They agree to within ~1e-12 s (< 1 ULP of
    // day fraction), and only the engine bijects cleanly back to UTC microseconds.
    let pre72_us = UtcInstant::from_utc(1965, 3, 10, 11, 59, 10, 0)
        .unwrap()
        .unix_microseconds();
    let engine_pre72 = utc_unix_microseconds_to_instant(TimeScale::Gpst, pre72_us).unwrap();
    let hand_pre72 = hand_built_utc_micros_to_gpst(pre72_us).unwrap();
    let engine_j2000 = instant_to_j2000_seconds(engine_pre72).unwrap();
    let hand_j2000 = instant_to_j2000_seconds(hand_pre72).unwrap();
    assert!((engine_j2000 - hand_j2000).abs() < 1.0e-10);
    assert_eq!(
        instant_to_utc_unix_microseconds(engine_pre72).unwrap(),
        pre72_us
    );

    // Pre-1960 (1959-12-31 23:59:59 UTC): hand-built version silently clamps
    // TAI-UTC to 1.4228180 s via UtcInstant::try_time_scales; the engine
    // rightly refuses it with BeforeLeapSecondTable.
    let pre60_us = UtcInstant::from_utc(1959, 12, 31, 23, 59, 59, 0)
        .unwrap()
        .unix_microseconds();
    assert!(hand_built_utc_micros_to_gpst(pre60_us).is_some());
    assert!(matches!(
        utc_unix_microseconds_to_instant(TimeScale::Gpst, pre60_us),
        Err(TimeConversionError::BeforeLeapSecondTable { .. })
    ));

    // Past year 9999: hand-built version fails (UtcInstant::try_time_scales
    // returns None), while the engine succeeds in exact i128 arithmetic.
    let far_future_us = UtcInstant::from_utc(9999, 12, 31, 23, 59, 59, 0)
        .unwrap()
        .unix_microseconds()
        + 10_000_000;
    assert!(hand_built_utc_micros_to_gpst(far_future_us).is_none());
    let engine_far = utc_unix_microseconds_to_instant(TimeScale::Gpst, far_future_us).unwrap();
    assert_eq!(
        instant_to_utc_unix_microseconds(engine_far).unwrap(),
        far_future_us
    );
}

#[test]
fn compare_hand_built_j2000_split_algorithms_by_bits() {
    let samples = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        43_200.0,
        -43_200.0,
        -43_200.0 - libm::scalbn(1.0, -37),
        646_315_200.0,
        800_004_500.1,
        800_004_500.125,
        -9_223_372_036_854_775_808.0,
        9_223_372_036_854_774_784.0,
    ];

    for &s in &samples {
        let engine = split_julian_date_from_binary_j2000_seconds(s).unwrap();
        let (hw, hf) = hand_built_binary_midnight_split(s);
        assert_split_bits(
            engine,
            JulianDateSplit {
                jd_whole: hw,
                fraction: hf,
            },
            "exact bit-level binary_midnight_split matches bit for bit",
        );
    }

    // Contrast with defective hand-built f64 splits at 800_004_500.1 s:
    let s = 800_004_500.1_f64;
    let engine = split_julian_date_from_binary_j2000_seconds(s).unwrap();

    // 1. Adding J2000_JD before flooring (recombined JD loses ~22 bits of fraction).
    let jd_recombined = J2000_JD + s / SECONDS_PER_DAY;
    let recombined_whole = (jd_recombined - 0.5).floor() + 0.5;
    let recombined_frac = jd_recombined - recombined_whole;
    assert_eq!(recombined_whole.to_bits(), engine.jd_whole.to_bits());
    assert_ne!(
        recombined_frac.to_bits(),
        engine.fraction.to_bits(),
        "recombining J2000_JD before flooring drops low fraction bits"
    );

    // 2. Dividing by 86400 and subtracting days.floor() (noon anchor + binade loss):
    // When s lies just above 86_400 (ulp(s) = 2^-36) while days = s / 86_400 lies
    // just above 1.0 (ulp(days) = 2^-52, which is 1.318 * ulp(s) / 86_400),
    // dividing by 86_400 collapses distinct binary64 inputs and drifts by 1 ULP on
    // reconstruction. The engine splits on civil midnight (0.5 + residual, half the
    // ULP) in exact arithmetic and recovers s bit for bit.
    let s_binade = 86_400.0 + 2.0 * libm::scalbn(1.0, -36);
    let engine_binade = split_julian_date_from_binary_j2000_seconds(s_binade).unwrap();
    let days = s_binade / SECONDS_PER_DAY;
    let noon_whole = J2000_JD + days.floor();
    let noon_frac = days - days.floor();
    assert_ne!(noon_whole.to_bits(), engine_binade.jd_whole.to_bits());
    let noon_reconstructed = instant_to_j2000_seconds(Instant::from_julian_date(
        TimeScale::Gpst,
        JulianDateSplit::new(noon_whole, noon_frac).unwrap(),
    ))
    .unwrap();
    assert_eq!(
        instant_to_j2000_seconds(Instant::from_julian_date(TimeScale::Gpst, engine_binade))
            .unwrap()
            .to_bits(),
        s_binade.to_bits()
    );
    assert_ne!(
        noon_reconstructed.to_bits(),
        s_binade.to_bits(),
        "s / 86400 - floor(s / 86400) loses 1 ULP across the 86400/65536 binade ratio"
    );

    // 3. Nearest integer second plus residual/86400: near noon (s = 86_400.0 - 0.25),
    // snapping up to 86_400 pushes residual negative (-0.25 / 86_400 < 0), leaving
    // fraction outside [0, 1) (unnormalized negative fraction).
    let near_noon: f64 = 86_400.0 - 0.25;
    let (rw, rf) = split_julian_date_from_j2000_seconds(near_noon.round() as i64);
    let rf_plus = rf + (near_noon - near_noon.round()) / SECONDS_PER_DAY;
    assert!(
        rf_plus < 0.0,
        "nearest-second + residual yields negative fraction"
    );
    let engine_near_noon = split_julian_date_from_binary_j2000_seconds(near_noon).unwrap();
    assert!((0.0..1.0).contains(&engine_near_noon.fraction));
    assert_eq!(
        instant_to_j2000_seconds(Instant::from_julian_date(TimeScale::Gpst, engine_near_noon))
            .unwrap()
            .to_bits(),
        near_noon.to_bits()
    );
    assert_ne!(rw, engine_near_noon.jd_whole);
}

#[test]
fn compare_hand_built_whole_second_and_j2000_extractors_by_bits() {
    // Noon-anchored whole-second splits and Nanos: hand-built reader matches engine.
    for s in [i64::MIN, -86_400, -1, 0, 11, 646_315_200, i64::MAX] {
        let noon_inst = instant_from_whole_j2000_seconds(TimeScale::Utc, s);
        assert_eq!(
            hand_built_reader_epoch_whole_second(&noon_inst),
            Some(s),
            "noon split s={s}"
        );
        assert_eq!(instant_to_whole_j2000_seconds(noon_inst).unwrap(), s);

        let nanos_inst = Instant::from_nanos(TimeScale::Utc, i128::from(s) * 1_000_000_000);
        assert_eq!(
            hand_built_reader_epoch_whole_second(&nanos_inst),
            Some(s),
            "nanos s={s}"
        );
        assert_eq!(instant_to_whole_j2000_seconds(nanos_inst).unwrap(), s);
    }

    // Civil-midnight (*.5) whole-second split: hand-built reader (noon-only)
    // returns None, while the engine recovers the exact whole second.
    let midnight_inst = instant_from_calendar(TimeScale::Utc, 2020, 6, 24, 12, 0, 11.0).unwrap();
    assert_eq!(hand_built_reader_epoch_whole_second(&midnight_inst), None);
    let expected_s = UtcInstant::from_utc(2020, 6, 24, 12, 0, 11, 0)
        .unwrap()
        .unix_microseconds()
        / 1_000_000
        - J2000_UNIX_SECONDS;
    assert_eq!(
        instant_to_whole_j2000_seconds(midnight_inst).unwrap(),
        expected_s
    );
    assert_eq!(exact_j2000_second(midnight_inst), Some(expected_s));

    // Contrast with defective hand-built "f64.round() as i64" whole-second
    // extractor: silently accepts fractional seconds (0.4 s -> 0) and saturates 2^63.
    let fractional = instant_from_j2000_seconds(TimeScale::Utc, 0.4).unwrap();
    let naive_whole = j2000_seconds_from_split(
        fractional.julian_date().unwrap().jd_whole,
        fractional.julian_date().unwrap().fraction,
    )
    .round() as i64;
    assert_eq!(naive_whole, 0);
    assert!(matches!(
        instant_to_whole_j2000_seconds(fractional),
        Err(TimeConversionError::NotWholeUnit {
            field: "instant",
            ..
        })
    ));

    // Contrast with hand-built Nanos -> f64 sum `whole as f64 + rem as f64 / 1e9`:
    // two-step float conversion can differ by 1 ULP from single-step nearest_ratio.
    let ns_sample: i128 = 1_000_000_000_000_000_001; // 1e9 s + 1 ns
    let inst_ns = Instant::from_nanos(TimeScale::Gpst, ns_sample);
    let engine_s = instant_to_j2000_seconds(inst_ns).unwrap();
    let split_sum_s = ns_sample.div_euclid(1_000_000_000) as f64
        + ns_sample.rem_euclid(1_000_000_000) as f64 / 1.0e9;
    assert_eq!(engine_s.to_bits(), split_sum_s.to_bits());

    // Where a sub-second fraction falls near a half-ULP midpoint, single
    // nearest_ratio differs from two-step float addition by 1 ULP and is exact.
    let tricky_ns: i128 = 1_000_000_000 + 238_418_579; // 1 + 0.238418579 s
    let engine_tricky =
        instant_to_j2000_seconds(Instant::from_nanos(TimeScale::Gpst, tricky_ns)).unwrap();
    let exact_tricky = rational_to_f64_nearest(&BigRational::new(
        tricky_ns.into(),
        1_000_000_000_i128.into(),
    ));
    assert_eq!(engine_tricky.to_bits(), exact_tricky.to_bits());

    // Compare hand-built split -> J2000 formulas:
    // 1. `(whole - 2451545.0) * 86400.0 + frac * 86400.0` (j2000_seconds_from_split)
    // 2. `seconds_between_splits(whole, frac, 2451545.0, 0.0)`
    // On a whole second split at J2000 + 1 s (`(2451544.5, 43201/86400)`),
    // seconds_between_splits loses bits in `(-0.5 + 43201/86400) * 86400`,
    // whereas instant_to_j2000_seconds returns exact 1.0.
    let j2000_plus_1 = instant_from_calendar(TimeScale::Gpst, 2000, 1, 1, 12, 0, 1.0).unwrap();
    let sp = j2000_plus_1.julian_date().unwrap();
    let via_between = seconds_between_splits(sp.jd_whole, sp.fraction, J2000_JD, 0.0);
    let via_engine = instant_to_j2000_seconds(j2000_plus_1).unwrap();
    assert_eq!(via_engine.to_bits(), 1.0_f64.to_bits());
    assert_ne!(
        via_between.to_bits(),
        1.0_f64.to_bits(),
        "seconds_between_splits drifts by several ps near J2000 noon"
    );
}

#[test]
fn compare_hand_built_carry_and_sgp4_and_calendar_patterns() {
    // 1. Hand-built trunc-based carry leaves negative fractions negative and
    // leaves fraction == 1.0 uncarried; engine normalizes to [0.0, 1.0).
    let trunc_carry = |w: f64, f: f64| -> (f64, f64) {
        if (-1.0..=1.0).contains(&f) {
            (w, f)
        } else {
            let c = f.trunc();
            (w + c, f - c)
        }
    };
    assert_eq!(trunc_carry(2_451_545.0, -0.25), (2_451_545.0, -0.25));
    assert_eq!(trunc_carry(2_451_545.0, 1.0), (2_451_545.0, 1.0));
    assert_split_bits(
        normalize_julian_date_split(2_451_545.0, -0.25).unwrap(),
        JulianDateSplit {
            jd_whole: 2_451_544.0,
            fraction: 0.75,
        },
        "engine carries negative fraction into [0, 1)",
    );
    assert_split_bits(
        normalize_julian_date_split(2_451_545.0, 1.0).unwrap(),
        JulianDateSplit {
            jd_whole: 2_451_546.0,
            fraction: 0.0,
        },
        "engine carries 1.0 into next whole day",
    );

    // 2. Hand-built calendar-to-microsecond split `second.trunc()` +
    // `(second.fract() * 1e6).round()` fails at 59.9999999 s (microsecond = 1_000_000);
    // engine instant_from_calendar succeeds at full split precision.
    let sec = 59.999_999_9_f64;
    let hand_us = (sec.fract() * 1_000_000.0).round() as i32;
    assert_eq!(hand_us, 1_000_000);
    assert!(UtcInstant::from_utc(2020, 6, 24, 12, 0, sec.trunc() as i32, hand_us).is_none());
    let engine_cal = instant_from_calendar(TimeScale::Utc, 2020, 6, 24, 12, 0, sec).unwrap();
    assert_eq!(instant_to_calendar(engine_cal).unwrap().second, sec);

    // 3. Hand-built Unix-microseconds-to-SGP4-JD vs engine Sgp4JulianDate::from_unix_microseconds:
    // hand-built ignores TAI-noon anchor (which carries negative fraction during the
    // 37 s before UTC noon where TAI has crossed noon and UTC has not).
    let pre_noon_us = UtcInstant::from_utc(2020, 6, 24, 11, 59, 40, 0)
        .unwrap()
        .unix_microseconds();
    let engine_sgp4 = Sgp4JulianDate::from_unix_microseconds(pre_noon_us);
    assert!(
        engine_sgp4.fraction() < 0.0,
        "engine SGP4 split uses TAI-noon anchor with negative fraction before UTC noon"
    );
    let days = i128::from(pre_noon_us.div_euclid(86_400_000_000));
    let rem = pre_noon_us.rem_euclid(86_400_000_000);
    let mut naive_whole = 2_440_587_i128 + days;
    let mut naive_frac = 0.5 + rem as f64 / 86_400_000_000.0;
    if naive_frac >= 1.0 {
        naive_whole += 1;
        naive_frac -= 1.0;
    }
    assert_ne!(naive_whole as f64, engine_sgp4.whole());
    assert!(naive_frac > 0.0);

    // 4. Hand-built carry_split_jd using jd_whole.floor() converts a *.5
    // civil-midnight anchor into a *.0 noon anchor with fraction + 0.5; engine
    // normalize_julian_date_split preserves the *.5 anchor bit-for-bit.
    let raw_half = (2_451_544.5_f64, 0.25_f64);
    let floored_carry_whole = raw_half.0.floor();
    let floored_carry_frac = (raw_half.0 - floored_carry_whole) + raw_half.1;
    assert_eq!(
        (floored_carry_whole, floored_carry_frac),
        (2_451_544.0, 0.75)
    );
    let engine_half = normalize_julian_date_split(raw_half.0, raw_half.1).unwrap();
    assert_split_bits(
        engine_half,
        JulianDateSplit {
            jd_whole: 2_451_544.5,
            fraction: 0.25,
        },
        "engine preserves *.5 civil-midnight anchor",
    );

    // 5. Hand-built Nanos -> split `(2451544.5 + days, within_day as f64 / 86400e9)`
    // matches engine instant_to_julian_date_split bit-for-bit on ordinary dates,
    // because 86_400_000_000_000 is exact in binary64 (47 bits).
    for ns in [
        -86_400_000_000_000_i128,
        -43_200_000_000_001,
        0,
        43_199_999_999_999,
        646_272_000_123_456_789,
    ] {
        let inst = Instant::from_nanos(TimeScale::Gpst, ns);
        let engine_split = instant_to_julian_date_split(inst).unwrap();
        let shifted = ns + 43_200_000_000_000;
        let days = shifted.div_euclid(86_400_000_000_000);
        let within = shifted.rem_euclid(86_400_000_000_000);
        let hand_split = JulianDateSplit {
            jd_whole: 2_451_544.5 + days as f64,
            fraction: within as f64 / 86_400_000_000_000.0,
        };
        assert_split_bits(engine_split, hand_split, "Nanos -> split JD");
    }

    // 6. Hand-built linear J2000 sum `(jd_whole - 2451545.0) * 86400.0 + frac * 86400.0`:
    // near J2000 noon (2000-01-01 12:00:00.1), `-43200.0 + 43200.1` cancels 16 bits
    // of mantissa, whereas instant_to_j2000_seconds evaluates in exact arithmetic and
    // returns exact 0.1 bit-for-bit.
    let near_j2000 = instant_from_calendar(TimeScale::Gpst, 2000, 1, 1, 12, 0, 0.1).unwrap();
    let sp = near_j2000.julian_date().unwrap();
    let linear_j2000 = (sp.jd_whole - J2000_JD) * SECONDS_PER_DAY + sp.fraction * SECONDS_PER_DAY;
    let engine_j2000 = instant_to_j2000_seconds(near_j2000).unwrap();
    assert_eq!(engine_j2000.to_bits(), 0.1_f64.to_bits());
    assert_ne!(
        linear_j2000.to_bits(),
        0.1_f64.to_bits(),
        "linear float subtraction cancels 16 bits near J2000 noon"
    );

    // 7. Hand-built calendar nanosecond truncation `sec + (ns / 1000) / 1e6` drops
    // sub-microsecond digits, while engine instant_from_calendar and
    // instant_from_unix_nanoseconds preserve them.
    let ns_part = 123_456_789_u32;
    let truncated_sec = 12.0 + f64::from(ns_part / 1_000) / 1_000_000.0;
    let full_sec = 12.123_456_789_f64;
    assert_ne!(truncated_sec.to_bits(), full_sec.to_bits());
    let full_inst = instant_from_calendar(TimeScale::Utc, 2020, 6, 24, 12, 0, full_sec).unwrap();
    assert_eq!(
        instant_to_calendar(full_inst).unwrap().second.to_bits(),
        full_sec.to_bits()
    );

    // 8. Rewriting :60 to :59 + 1 s collapses the leap second onto 00:00:00 of the
    // next UTC day; engine instant_from_calendar preserves :60 distinctly.
    let leap_inst = instant_from_calendar(TimeScale::Utc, 2016, 12, 31, 23, 59, 60.0).unwrap();
    let next_day = instant_from_calendar(TimeScale::Utc, 2017, 1, 1, 0, 0, 0.0).unwrap();
    assert_ne!(
        leap_inst.julian_date().unwrap().jd_whole.to_bits(),
        next_day.julian_date().unwrap().jd_whole.to_bits()
    );
    assert_eq!(instant_to_calendar(leap_inst).unwrap().second, 60.0);
    assert_eq!(instant_to_calendar(next_day).unwrap().second, 0.0);
}

#[test]
fn coordinate_scales_utc_unix_bijections_and_convenience_methods() {
    let epochs_s = [
        UtcInstant::from_utc(1965, 3, 10, 11, 59, 10, 0)
            .unwrap()
            .unix_microseconds()
            / 1_000_000,
        J2000_UNIX_SECONDS,
        1_483_228_799, // 2016-12-31 23:59:59 UTC (before leap second)
        1_483_228_800, // 2017-01-01 00:00:00 UTC (after leap second)
        1_592_956_800, // 2020-06-24 00:00:00 UTC
        UtcInstant::from_utc(9999, 12, 31, 23, 59, 59, 0)
            .unwrap()
            .unix_microseconds()
            / 1_000_000,
    ];

    for scale in [TimeScale::Tdb, TimeScale::Tcg, TimeScale::Tcb] {
        for &s in &epochs_s {
            let inst_s = Instant::from_utc_unix_seconds(scale, s).unwrap();
            assert_eq!(inst_s.to_utc_unix_seconds().unwrap(), s, "{scale:?} s={s}");

            let us = s * 1_000_000 + 250_000;
            let inst_us = Instant::from_utc_unix_microseconds(scale, us).unwrap();
            assert_eq!(
                inst_us.to_utc_unix_microseconds().unwrap(),
                us,
                "{scale:?} us={us}"
            );

            let ns = i128::from(s) * 1_000_000_000 + 125_000_000;
            let inst_ns = Instant::from_utc_unix_nanoseconds(scale, ns).unwrap();
            assert_eq!(
                inst_ns.to_utc_unix_nanoseconds().unwrap(),
                ns,
                "{scale:?} ns={ns}"
            );
        }
    }

    // Exercise every inherent convenience wrapper on Instant, JulianDateSplit,
    // ModifiedJulianDateSplit, GnssWeekTow, CalendarDateTime, and TimeScales.
    let s = 1_592_956_800_i64;
    let inst = Instant::from_unix_seconds(TimeScale::Gpst, s).unwrap();
    assert_eq!(inst.unix_seconds().unwrap(), s);
    assert_eq!(inst.unix_microseconds().unwrap(), s * 1_000_000);
    assert_eq!(
        inst.unix_nanoseconds().unwrap(),
        i128::from(s) * 1_000_000_000
    );
    assert_eq!(
        Instant::from_unix_microseconds(TimeScale::Gpst, s * 1_000_000).unwrap(),
        inst
    );
    assert_eq!(
        Instant::from_unix_nanoseconds(TimeScale::Gpst, i128::from(s) * 1_000_000_000).unwrap(),
        inst
    );
    let split = inst.to_julian_date_split().unwrap();
    assert_eq!(
        JulianDateSplit::normalized(split.jd_whole, split.fraction).unwrap(),
        split
    );
    assert_eq!(
        Instant::from_normalized_julian_date(TimeScale::Gpst, split.jd_whole, split.fraction)
            .unwrap()
            .to_julian_date_split()
            .unwrap(),
        split
    );
    let mjd = ModifiedJulianDateSplit::from_julian_date_split(
        TimeScale::Gpst,
        split.jd_whole,
        split.fraction,
    )
    .unwrap();
    assert_eq!(mjd.normalized().unwrap(), mjd);
    assert_eq!(mjd.to_julian_date_split().unwrap(), split);
    assert_eq!(
        Instant::from_normalized_mjd_split(TimeScale::Gpst, mjd.mjd_whole, mjd.fraction)
            .unwrap()
            .to_julian_date_split()
            .unwrap(),
        split
    );

    let wt = inst.to_gnss_week_tow().unwrap();
    assert_eq!(
        Instant::from_gnss_week_tow(wt)
            .unwrap()
            .to_gnss_week_tow()
            .unwrap(),
        wt
    );

    let j2000_whole = inst.to_whole_j2000_seconds().unwrap();
    let from_whole = Instant::from_whole_j2000_seconds(TimeScale::Gpst, j2000_whole);
    assert_eq!(from_whole.to_whole_j2000_seconds().unwrap(), j2000_whole);
    let from_f64 = Instant::from_j2000_seconds(TimeScale::Gpst, j2000_whole as f64).unwrap();
    assert_eq!(from_f64.to_j2000_seconds().unwrap(), j2000_whole as f64);
    assert_eq!(
        JulianDateSplit::from_binary_j2000_seconds(j2000_whole as f64).unwrap(),
        from_f64.to_julian_date_split().unwrap()
    );

    let cal = inst.to_calendar().unwrap();
    assert_eq!(
        Instant::from_calendar(
            cal.scale, cal.year, cal.month, cal.day, cal.hour, cal.minute, cal.second
        )
        .unwrap()
        .to_calendar()
        .unwrap(),
        cal
    );
    let tables = TimeTables::embedded();
    let ts_direct = cal.to_time_scales_with_tables(tables).unwrap();
    let ts_val = cal
        .to_time_scales_validated_with_tables(ValidityMode::Strict, tables)
        .unwrap();
    assert_eq!(ts_direct, ts_val.value);

    let ts_ns = TimeScales::from_utc_unix_nanoseconds(i128::from(s) * 1_000_000_000).unwrap();
    let ts_s_val =
        TimeScales::from_utc_unix_seconds_validated_with_tables(s, ValidityMode::Strict, tables)
            .unwrap();
    let ts_ns_val = TimeScales::from_utc_unix_nanoseconds_validated_with_tables(
        i128::from(s) * 1_000_000_000,
        ValidityMode::Strict,
        tables,
    )
    .unwrap();
    assert_eq!(ts_ns, ts_s_val.value);
    assert_eq!(ts_ns, ts_ns_val.value);
    assert_eq!(ts_ns.tt_instant().unwrap().scale, TimeScale::Tt);
    assert_eq!(ts_ns.tdb_instant().unwrap().scale, TimeScale::Tdb);
    assert_eq!(ts_ns.tcg_instant().unwrap().scale, TimeScale::Tcg);
    assert_eq!(ts_ns.tcb_instant().unwrap().scale, TimeScale::Tcb);

    // Out-of-range Unix timestamps (> year 9999) rejected by TimeScales::from_utc_unix_seconds.
    assert!(TimeScales::from_utc_unix_seconds(i64::MAX).is_err());
    assert!(TimeScales::from_utc_unix_seconds(i64::MIN).is_err());
}

#[test]
fn noon_split_calendar_and_gnss_week_tow_exact_whole_seconds() {
    // Every whole second across one 86,400-second day starting at J2000 noon
    // (2000-01-01T12:00:00 .. 2000-01-02T11:59:59) stored as a `*.0` noon
    // split must recover exact calendar fields and GNSS week/TOW without
    // picosecond drift or minute/hour rollback.
    for s in 0..SECONDS_PER_DAY_I64 {
        let inst = instant_from_whole_j2000_seconds(TimeScale::Gpst, s);
        let cal = instant_to_calendar(inst).unwrap();
        let (ey, em, ed, eh, emin, es) = civil_from_j2000_seconds(s);
        assert_eq!(
            (cal.year, cal.month, cal.day, cal.hour, cal.minute),
            (ey as i32, em as u8, ed as u8, eh as u8, emin as u8),
            "noon split calendar date/hour/minute mismatch at s={s}"
        );
        assert_eq!(
            cal.second.to_bits(),
            (es as f64).to_bits(),
            "noon split calendar second mismatch at s={s}: got {}",
            cal.second
        );

        let (week, tow_s) = instant_to_gps_week_tow(inst).unwrap();
        let gps_elapsed = GPS_EPOCH_TO_J2000_S + i128::from(s);
        let expected_week = (gps_elapsed / SECONDS_PER_WEEK_I128) as u32;
        let expected_tow = (gps_elapsed % SECONDS_PER_WEEK_I128) as f64;
        assert_eq!(week, expected_week, "noon split GPS week mismatch at s={s}");
        assert_eq!(
            tow_s.to_bits(),
            expected_tow.to_bits(),
            "noon split GPS TOW mismatch at s={s}: got {tow_s}"
        );
    }

    // BeiDou week 0 boundary on a `*.0` noon anchor (`2005-12-31T12:00:00 + 0.5 d`).
    let bdt_week0 = Instant::from_julian_date(
        TimeScale::Bdt,
        JulianDateSplit::new(2_453_736.0, 0.5).unwrap(),
    );
    assert_eq!(instant_to_beidou_week_tow(bdt_week0).unwrap(), (0, 0.0));
    let bdt_week0_plus_1 = instant_from_whole_j2000_seconds(TimeScale::Bdt, 189_345_601);
    assert_eq!(
        instant_to_beidou_week_tow(bdt_week0_plus_1).unwrap(),
        (0, 1.0)
    );

    // Year 0000-01-01T00:00:00 on a `*.0` noon anchor (`MIN_CIVIL_JDN - 1 + 0.5 d`).
    let min_civil_noon = Instant::from_julian_date(
        TimeScale::Utc,
        JulianDateSplit::new(1_721_059.0, 0.5).unwrap(),
    );
    let cal_min = instant_to_calendar(min_civil_noon).unwrap();
    assert_eq!(
        (
            cal_min.year,
            cal_min.month,
            cal_min.day,
            cal_min.hour,
            cal_min.minute,
            cal_min.second.to_bits()
        ),
        (0, 1, 1, 0, 0, 0.0_f64.to_bits())
    );
}

#[test]
fn coordinate_scale_utc_unix_leap_and_positive_step_boundaries() {
    // All post-1972 leap-second midnights (specifically including 1972-07-01,
    // 2009-01-01, 2012-07-01, and 2015-07-01) plus microseconds immediately
    // before/after leap seconds and pre-1972 positive steps must invert
    // accurately in TDB, TCG, and TCB.
    let leaps = embedded_leap_seconds();
    for scale in [TimeScale::Tdb, TimeScale::Tcg, TimeScale::Tcb] {
        for entry in leaps {
            let midnight_s =
                (i64::from(entry.mjd) - i64::from(UNIX_EPOCH_MJD)) * SECONDS_PER_DAY_I64;
            let inst_s = utc_unix_seconds_to_instant(scale, midnight_s).unwrap();
            assert_eq!(
                instant_to_utc_unix_seconds(inst_s).unwrap(),
                midnight_s,
                "{scale:?} leap midnight MJD {}",
                entry.mjd
            );

            let midnight_us = midnight_s * 1_000_000;
            let inst_before_us = utc_unix_microseconds_to_instant(scale, midnight_us - 1).unwrap();
            assert_eq!(
                instant_to_utc_unix_microseconds(inst_before_us).unwrap(),
                midnight_us - 1,
                "{scale:?} 1 us before MJD {}",
                entry.mjd
            );
            let inst_after_us = utc_unix_microseconds_to_instant(scale, midnight_us + 1).unwrap();
            assert_eq!(
                instant_to_utc_unix_microseconds(inst_after_us).unwrap(),
                midnight_us + 1,
                "{scale:?} 1 us after MJD {}",
                entry.mjd
            );
        }

        // Specific pre-1972 positive-step boundaries (1961-01-01, 1964-04-01, 1972-01-01).
        for (y, m, d) in [(1961, 1, 1), (1964, 4, 1), (1972, 1, 1)] {
            let step_us = UtcInstant::from_utc(y, m, d, 0, 0, 0, 0)
                .unwrap()
                .unix_microseconds();
            for us in [step_us - 1, step_us, step_us + 1] {
                let inst = utc_unix_microseconds_to_instant(scale, us).unwrap();
                assert_eq!(
                    instant_to_utc_unix_microseconds(inst).unwrap(),
                    us,
                    "{scale:?} pre-1972 positive step {y}-{m:02}-{d:02} us={us}"
                );
            }
        }

        // Instants inside the first 20 microseconds of an inserted leap second
        // (and inside a pre-1972 positive step) must report InvalidLeapSecond,
        // never NotWholeUnit.
        for &(y, m, d, sec) in &[
            (2016, 12, 31, 60.0),
            (2016, 12, 31, 60.000_001),
            (2016, 12, 31, 60.000_005),
            (2012, 6, 30, 60.000_001),
            (1964, 3, 31, 60.000_001),
            (1971, 12, 31, 60.05),
        ] {
            let ts = TimeScales::from_utc(y, m, d, 23, 59, sec).unwrap();
            let leap_inst = match scale {
                TimeScale::Tdb => ts.tdb_instant().unwrap(),
                TimeScale::Tcg => ts.tcg_instant().unwrap(),
                TimeScale::Tcb => ts.tcb_instant().unwrap(),
                _ => unreachable!(),
            };
            assert!(
                matches!(
                    instant_to_utc_unix_seconds(leap_inst),
                    Err(TimeConversionError::InvalidLeapSecond {
                        field: "instant",
                        ..
                    })
                ),
                "{scale:?} {y}-{m:02}-{d:02}T23:59:{sec} must fail with InvalidLeapSecond (s)"
            );
            assert!(
                matches!(
                    instant_to_utc_unix_microseconds(leap_inst),
                    Err(TimeConversionError::InvalidLeapSecond {
                        field: "instant",
                        ..
                    })
                ),
                "{scale:?} {y}-{m:02}-{d:02}T23:59:{sec} must fail with InvalidLeapSecond (us)"
            );
            assert!(
                matches!(
                    instant_to_utc_unix_nanoseconds(leap_inst),
                    Err(TimeConversionError::InvalidLeapSecond {
                        field: "instant",
                        ..
                    })
                ),
                "{scale:?} {y}-{m:02}-{d:02}T23:59:{sec} must fail with InvalidLeapSecond (ns)"
            );
        }

        // Pre-1972 negative-step edges (1961-07-31 / 1961-08-01, 1968-01-31 / 1968-02-01).
        for (y, m, d, us_before) in [(1961, 8, 1, 50_001_i64), (1968, 2, 1, 100_001_i64)] {
            let mid_us = UtcInstant::from_utc(y, m, d, 0, 0, 0, 0)
                .unwrap()
                .unix_microseconds();
            for us in [mid_us - us_before, mid_us] {
                let inst = utc_unix_microseconds_to_instant(scale, us).unwrap();
                assert_eq!(instant_to_utc_unix_microseconds(inst).unwrap(), us);
            }
        }
    }
}

#[test]
fn utc_unix_extraction_accepts_equivalent_representations_and_anchors() {
    // 1. Pre-1972 exact InstantRepr::Nanos: at 1960-01-01T00:00:00 UTC,
    // TAI - UTC = 471_741 / 500_000 = 0.943482 s (exact integer microseconds).
    let start_s: i64 = -315_619_200;
    let tai_start_us = start_s * 1_000_000 + 943_482;
    let tai_nanos = Instant::from_unix_microseconds(TimeScale::Tai, tai_start_us).unwrap();
    assert_eq!(tai_nanos.to_utc_unix_seconds().unwrap(), start_s);
    assert_eq!(
        tai_nanos.to_utc_unix_microseconds().unwrap(),
        start_s * 1_000_000
    );
    assert_eq!(
        tai_nanos.to_utc_unix_nanoseconds().unwrap(),
        i128::from(start_s) * 1_000_000_000
    );

    let gpst_nanos =
        Instant::from_unix_microseconds(TimeScale::Gpst, tai_start_us - 19_000_000).unwrap();
    assert_eq!(gpst_nanos.to_utc_unix_seconds().unwrap(), start_s);
    let tt_nanos =
        Instant::from_unix_microseconds(TimeScale::Tt, tai_start_us + 32_184_000).unwrap();
    assert_eq!(tt_nanos.to_utc_unix_seconds().unwrap(), start_s);

    // Perturbing the pre-1972 Nanos instant by 1 ns must fail with NotWholeUnit.
    let tai_plus_1ns =
        Instant::from_unix_nanoseconds(TimeScale::Tai, i128::from(tai_start_us) * 1_000 + 1)
            .unwrap();
    assert!(matches!(
        tai_plus_1ns.to_utc_unix_seconds(),
        Err(TimeConversionError::NotWholeUnit {
            field: "instant",
            ..
        })
    ));

    // 2. Pre-1972 `*.0` noon-anchored atomic splits from TimeScales::tt_instant()
    // and re-anchored noon TAI splits.
    let pre_1972_s = UtcInstant::from_utc(1965, 3, 10, 11, 59, 10, 0)
        .unwrap()
        .unix_microseconds()
        / 1_000_000;
    let tt_1965 = TimeScales::from_utc(1965, 3, 10, 11, 59, 10.0)
        .unwrap()
        .tt_instant()
        .unwrap();
    assert_eq!(tt_1965.to_utc_unix_seconds().unwrap(), pre_1972_s);
    let tt_1960 = TimeScales::from_utc(1960, 1, 1, 0, 0, 0.0)
        .unwrap()
        .tt_instant()
        .unwrap();
    assert_eq!(tt_1960.to_utc_unix_seconds().unwrap(), start_s);

    let tai_1965_half = utc_unix_seconds_to_instant(TimeScale::Tai, pre_1972_s)
        .unwrap()
        .julian_date()
        .unwrap();
    let tai_1965_noon = Instant::from_julian_date(
        TimeScale::Tai,
        normalize_julian_date_split(tai_1965_half.jd_whole - 0.5, tai_1965_half.fraction + 0.5)
            .unwrap(),
    );
    assert_eq!(tai_1965_noon.julian_date().unwrap().jd_whole.fract(), 0.0);
    assert_eq!(tai_1965_noon.to_utc_unix_seconds().unwrap(), pre_1972_s);

    // 3. Coordinate scales re-anchored onto `*.5` civil-midnight splits via MJD,
    // exact rational equal-value `*.5` splits, calendar, and binary64 J2000 seconds.
    let coord_epochs = [
        pre_1972_s,
        J2000_UNIX_SECONDS,
        1_592_956_800,          // 2020-06-24 00:00:00 UTC (noon-split fraction >= 0.5)
        1_592_956_800 + 43_200, // 2020-06-24 12:00:00 UTC (noon-split fraction < 0.5)
    ];
    for scale in [TimeScale::Tdb, TimeScale::Tcg, TimeScale::Tcb] {
        for s in coord_epochs {
            let canonical = utc_unix_seconds_to_instant(scale, s).unwrap();
            let mjd = instant_to_mjd_split(canonical).unwrap();
            let half_anchor = instant_from_mjd_split(scale, mjd.mjd_whole, mjd.fraction).unwrap();
            assert_eq!(
                half_anchor.julian_date().unwrap().jd_whole.fract().abs(),
                0.5
            );
            assert_eq!(
                half_anchor.to_utc_unix_seconds().unwrap(),
                s,
                "{scale:?} *.5 split s={s}"
            );

            // Perturbing the *.5 split by 1 ULP must still be rejected.
            let sp = half_anchor.julian_date().unwrap();
            let nudged = Instant::from_julian_date(
                scale,
                JulianDateSplit::new(sp.jd_whole, sp.fraction.next_up()).unwrap(),
            );
            assert!(matches!(
                nudged.to_utc_unix_seconds(),
                Err(TimeConversionError::NotWholeUnit {
                    field: "instant",
                    ..
                })
            ));
        }

        // Near J2000, calendar and binary64 J2000-second `*.5` constructors
        // also reproduce the canonical `*.5` split and invert cleanly.
        let at_j2000 = utc_unix_seconds_to_instant(scale, J2000_UNIX_SECONDS).unwrap();
        let cal = instant_to_calendar(at_j2000).unwrap();
        let from_cal = cal.to_instant().unwrap();
        assert_eq!(
            from_cal.to_utc_unix_seconds().unwrap(),
            J2000_UNIX_SECONDS,
            "{scale:?} via instant_from_calendar at J2000"
        );
        let from_j2000 =
            instant_from_j2000_seconds(scale, instant_to_j2000_seconds(at_j2000).unwrap()).unwrap();
        assert_eq!(
            from_j2000.to_utc_unix_seconds().unwrap(),
            J2000_UNIX_SECONDS,
            "{scale:?} via instant_from_j2000_seconds at J2000"
        );

        // Exact rational match check accepts InstantRepr::Nanos directly.
        let sample_ns: i128 = 1_234_567_890;
        let nanos_inst = Instant::from_nanos(scale, sample_ns);
        let nanos_rat = exact_instant_jd_rational(nanos_inst).unwrap();
        assert!(instant_matches_jd_rational(
            nanos_inst, &nanos_rat, &nanos_rat
        ));

        // Nanos extremes on coordinate scales classify table bounds accurately.
        assert!(matches!(
            Instant::from_nanos(scale, i128::MIN).to_utc_unix_seconds(),
            Err(TimeConversionError::BeforeLeapSecondTable {
                field: "instant",
                ..
            })
        ));
        assert!(matches!(
            Instant::from_nanos(scale, i128::MAX).to_utc_unix_seconds(),
            Err(TimeConversionError::OutOfRange {
                field: "instant",
                ..
            })
        ));
    }

    // 4. Post-1972 TimeScales::tt_instant() across every second of 2020-06-24
    // (including 15, 56, 97, 138, 321 where two-step tt_fraction differs by 1 ULP
    // from single-step nearest_ratio), plus every leap-second midnight and `:60.0`.
    let base_day_s: i64 = 1_592_956_800; // 2020-06-24T00:00:00 UTC
    for offset in 0..SECONDS_PER_DAY_I64 {
        let s = base_day_s + offset;
        let tt_inst = TimeScales::from_utc_unix_seconds(s)
            .unwrap()
            .tt_instant()
            .unwrap();
        assert_eq!(
            tt_inst.to_utc_unix_seconds().unwrap(),
            s,
            "TimeScales::tt_instant failed at 2020-06-24 offset={offset}"
        );
    }
    for entry in embedded_leap_seconds() {
        let midnight_s = (i64::from(entry.mjd) - i64::from(UNIX_EPOCH_MJD)) * SECONDS_PER_DAY_I64;
        let tt_mid = TimeScales::from_utc_unix_seconds(midnight_s)
            .unwrap()
            .tt_instant()
            .unwrap();
        assert_eq!(
            tt_mid.to_utc_unix_seconds().unwrap(),
            midnight_s,
            "TimeScales::tt_instant failed at leap midnight MJD {}",
            entry.mjd
        );
    }
    let tt_leap_start = TimeScales::from_utc(2016, 12, 31, 23, 59, 60.0)
        .unwrap()
        .tt_instant()
        .unwrap();
    assert!(matches!(
        tt_leap_start.to_utc_unix_seconds(),
        Err(TimeConversionError::InvalidLeapSecond {
            field: "instant",
            scale: TimeScale::Tt,
            ..
        })
    ));
}

#[test]
fn utc_unix_nanoseconds_i128_extremes_no_spurious_overflow() {
    for scale in [
        TimeScale::Utc,
        TimeScale::Glonasst,
        TimeScale::Tai,
        TimeScale::Tt,
        TimeScale::Gpst,
        TimeScale::Gst,
        TimeScale::Bdt,
        TimeScale::Qzsst,
    ] {
        for extreme in [i128::MAX, i128::MAX - 1, i128::MAX - 10_800_000_000_000] {
            let inst = utc_unix_nanoseconds_to_instant(scale, extreme).unwrap();
            assert_eq!(
                instant_to_utc_unix_nanoseconds(inst).unwrap(),
                extreme,
                "{scale:?} extreme={extreme}"
            );
        }
        assert!(matches!(
            instant_to_utc_unix_nanoseconds(Instant::from_nanos(scale, i128::MAX)),
            Err(TimeConversionError::OutOfRange {
                field: "instant",
                ..
            })
        ));
    }

    // GLONASST exact lower limit: `utc_unix_ns - J2000_UNIX_NANOS + GLONASST_MINUS_UTC_NANOS >= i128::MIN`.
    let glonass_min_valid = i128::MIN + J2000_UNIX_NANOS - GLONASST_MINUS_UTC_NANOS;
    let inst_min = utc_unix_nanoseconds_to_instant(TimeScale::Glonasst, glonass_min_valid).unwrap();
    assert_eq!(
        inst_min,
        Instant::from_nanos(TimeScale::Glonasst, i128::MIN)
    );
    assert_eq!(
        instant_to_utc_unix_nanoseconds(inst_min).unwrap(),
        glonass_min_valid
    );

    let within_3h_window = i128::MIN + J2000_UNIX_NANOS - 1;
    let inst_win = utc_unix_nanoseconds_to_instant(TimeScale::Glonasst, within_3h_window).unwrap();
    assert_eq!(
        instant_to_utc_unix_nanoseconds(inst_win).unwrap(),
        within_3h_window
    );

    assert!(matches!(
        utc_unix_nanoseconds_to_instant(TimeScale::Glonasst, glonass_min_valid - 1),
        Err(TimeConversionError::OutOfRange {
            field: "utc_unix_nanoseconds",
            ..
        })
    ));
}

#[test]
fn max_exact_days_boundary_consistency_and_idempotence() {
    let max_d = MAX_EXACT_DAYS as f64;

    // 1. normalize_julian_date_split must reject `jdn == -MAX_EXACT_DAYS`
    // (`jd_whole == -2^50 - 0.5`) and stay idempotent at both `*.5` ends.
    assert!(matches!(
        normalize_julian_date_split(-max_d + 0.5, -0.5),
        Err(TimeConversionError::OutOfRange {
            field: "jd_whole",
            ..
        })
    ));
    let min_half = normalize_julian_date_split(-max_d + 1.5, -1.0).unwrap();
    assert_eq!(min_half.jd_whole.to_bits(), (-max_d + 0.5).to_bits());
    assert_eq!(min_half.fraction.to_bits(), 0.0_f64.to_bits());
    assert_eq!(
        normalize_julian_date_split(min_half.jd_whole, min_half.fraction).unwrap(),
        min_half
    );
    let max_half = normalize_julian_date_split(max_d - 0.5, 0.0).unwrap();
    assert_eq!(
        normalize_julian_date_split(max_half.jd_whole, max_half.fraction).unwrap(),
        max_half
    );
    assert!(matches!(
        normalize_julian_date_split(max_d - 0.5, 1.0),
        Err(TimeConversionError::OutOfRange {
            field: "jd_whole",
            ..
        })
    ));

    // 2. instant_to_julian_date_split on Nanos must enforce the same
    // `jdn in (-MAX_EXACT_DAYS + 1)..=MAX_EXACT_DAYS` domain.
    let nanos_jdn_neg_max =
        (-i128::from(MAX_EXACT_DAYS) - i128::from(J2000_JULIAN_DAY_NUMBER)) * NANOS_PER_DAY;
    assert!(matches!(
        instant_to_julian_date_split(Instant::from_nanos(TimeScale::Tt, nanos_jdn_neg_max)),
        Err(TimeConversionError::OutOfRange {
            field: "instant",
            ..
        })
    ));
    let nanos_jdn_min_ok = (-i128::from(MAX_EXACT_DAYS) + 1 - i128::from(J2000_JULIAN_DAY_NUMBER))
        * NANOS_PER_DAY
        - NANOS_PER_HALF_DAY;
    let split_min_ok =
        instant_to_julian_date_split(Instant::from_nanos(TimeScale::Tt, nanos_jdn_min_ok)).unwrap();
    assert_eq!(split_min_ok.jd_whole.to_bits(), (-max_d + 0.5).to_bits());
    assert_eq!(
        normalize_julian_date_split(split_min_ok.jd_whole, split_min_ok.fraction).unwrap(),
        split_min_ok
    );

    // 3. split_julian_date_from_binary_j2000_seconds / instant_from_j2000_seconds
    // must bound `jd_whole` (not raw days from J2000).
    let over_j2000_s = max_d * SECONDS_PER_DAY;
    assert!(matches!(
        split_julian_date_from_binary_j2000_seconds(over_j2000_s),
        Err(TimeConversionError::OutOfRange {
            field: "j2000_s",
            ..
        })
    ));
    assert!(matches!(
        instant_from_j2000_seconds(TimeScale::Tt, over_j2000_s),
        Err(TimeConversionError::OutOfRange {
            field: "j2000_s",
            ..
        })
    ));
    let max_ok_j2000_s = (MAX_EXACT_DAYS - J2000_JULIAN_DAY_NUMBER) as f64 * SECONDS_PER_DAY;
    let inst_max_ok = instant_from_j2000_seconds(TimeScale::Tt, max_ok_j2000_s).unwrap();
    let sp_max_ok = instant_to_julian_date_split(inst_max_ok).unwrap();
    assert_eq!(sp_max_ok.jd_whole.to_bits(), (max_d - 0.5).to_bits());
    assert_eq!(
        normalize_julian_date_split(sp_max_ok.jd_whole, sp_max_ok.fraction).unwrap(),
        sp_max_ok
    );
    let min_ok_j2000_s = (-MAX_EXACT_DAYS + 1 - J2000_JULIAN_DAY_NUMBER) as f64 * SECONDS_PER_DAY;
    let inst_min_ok = instant_from_j2000_seconds(TimeScale::Tt, min_ok_j2000_s).unwrap();
    let sp_min_ok = instant_to_julian_date_split(inst_min_ok).unwrap();
    assert_eq!(sp_min_ok.jd_whole.to_bits(), (-max_d + 0.5).to_bits());
    let under_j2000_s = (-MAX_EXACT_DAYS - J2000_JULIAN_DAY_NUMBER) as f64 * SECONDS_PER_DAY;
    assert!(matches!(
        split_julian_date_from_binary_j2000_seconds(under_j2000_s),
        Err(TimeConversionError::OutOfRange {
            field: "j2000_s",
            ..
        })
    ));

    // 4. instant_from_mjd_split must enforce the same `jd_whole <= MAX_EXACT_DAYS`
    // domain as julian_date_split_from_mjd_split and instant_to_julian_date_split.
    assert!(matches!(
        instant_from_mjd_split(TimeScale::Tt, max_d, 0.0),
        Err(TimeConversionError::OutOfRange {
            field: "mjd_whole",
            ..
        })
    ));
    assert!(matches!(
        instant_from_mjd_split(TimeScale::Tt, (MAX_EXACT_DAYS - 2_400_000) as f64, 0.0),
        Err(TimeConversionError::OutOfRange {
            field: "mjd_whole",
            ..
        })
    ));
    let mjd_max_ok_val = (MAX_EXACT_DAYS - 2_400_001) as f64;
    let inst_mjd_max = instant_from_mjd_split(TimeScale::Tt, mjd_max_ok_val, 0.0).unwrap();
    let sp_mjd_max = instant_to_julian_date_split(inst_mjd_max).unwrap();
    assert_eq!(sp_mjd_max.jd_whole.to_bits(), (max_d - 0.5).to_bits());
    assert_eq!(
        instant_to_mjd_split(inst_mjd_max).unwrap().mjd_whole,
        mjd_max_ok_val
    );
    let inst_mjd_min = instant_from_mjd_split(TimeScale::Tt, -max_d, 0.0).unwrap();
    let sp_mjd_min = instant_to_julian_date_split(inst_mjd_min).unwrap();
    assert_eq!(
        normalize_julian_date_split(sp_mjd_min.jd_whole, sp_mjd_min.fraction).unwrap(),
        sp_mjd_min
    );
    assert_eq!(
        instant_to_mjd_split(inst_mjd_min).unwrap().mjd_whole,
        -max_d
    );
}

#[test]
fn large_non_canonical_split_whole_unix_units() {
    // Non-canonical quarter-day split at 2^38 + 0.5 days: exact whole second
    // and exact whole nanosecond; exceeds i64 microseconds.
    let sp_38 = JulianDateSplit::new((1_i64 << 38) as f64 + 0.25, 0.25).unwrap();
    let expected_s_38: i64 = 23_749_240_293_244_800;
    let expected_ns_38: i128 = i128::from(expected_s_38) * NANOS_PER_SECOND;
    let utc_38 = Instant::from_julian_date(TimeScale::Utc, sp_38);
    let tai_38 = Instant::from_julian_date(TimeScale::Tai, sp_38);
    let glonass_38 = Instant::from_julian_date(TimeScale::Glonasst, sp_38);
    let tt_38 = Instant::from_julian_date(TimeScale::Tt, sp_38);

    assert_eq!(instant_to_unix_seconds(utc_38).unwrap(), expected_s_38);
    assert_eq!(instant_to_unix_nanoseconds(utc_38).unwrap(), expected_ns_38);
    assert_eq!(instant_to_unix_nanoseconds(tai_38).unwrap(), expected_ns_38);
    assert_eq!(
        instant_to_utc_unix_nanoseconds(utc_38).unwrap(),
        expected_ns_38
    );
    assert_eq!(
        instant_to_utc_unix_nanoseconds(tai_38).unwrap(),
        expected_ns_38 - 37 * NANOS_PER_SECOND
    );
    assert_eq!(
        instant_to_utc_unix_nanoseconds(glonass_38).unwrap(),
        expected_ns_38 - GLONASST_MINUS_UTC_NANOS
    );
    assert_eq!(
        instant_to_utc_unix_nanoseconds(tt_38).unwrap(),
        expected_ns_38 - 37 * NANOS_PER_SECOND - TT_MINUS_TAI_NANOS
    );
    assert!(matches!(
        instant_to_unix_microseconds(utc_38),
        Err(TimeConversionError::OutOfRange {
            field: "instant",
            ..
        })
    ));

    // Quarter-day split at 2^46 + 0.5 days (still inside i64 seconds).
    let sp_46 = JulianDateSplit::new((1_i64 << 46) as f64 + 0.25, 0.25).unwrap();
    let expected_s_46: i64 = 6_079_859_286_083_452_800;
    let expected_ns_46: i128 = i128::from(expected_s_46) * NANOS_PER_SECOND;
    let utc_46 = Instant::from_julian_date(TimeScale::Utc, sp_46);
    let tai_46 = Instant::from_julian_date(TimeScale::Tai, sp_46);
    assert_eq!(instant_to_unix_seconds(utc_46).unwrap(), expected_s_46);
    assert_eq!(instant_to_unix_nanoseconds(utc_46).unwrap(), expected_ns_46);
    assert_eq!(
        instant_to_utc_unix_nanoseconds(utc_46).unwrap(),
        expected_ns_46
    );
    assert_eq!(
        instant_to_utc_unix_nanoseconds(tai_46).unwrap(),
        expected_ns_46 - 37 * NANOS_PER_SECOND
    );

    // Unnormalized split with fraction > 1.0 at 2^38 + 1.5 days.
    let sp_unnorm = JulianDateSplit {
        jd_whole: (1_i64 << 38) as f64,
        fraction: 1.5,
    };
    let expected_s_unnorm: i64 = 23_749_240_293_331_200;
    let utc_unnorm = Instant::from_julian_date(TimeScale::Utc, sp_unnorm);
    assert_eq!(
        instant_to_unix_seconds(utc_unnorm).unwrap(),
        expected_s_unnorm
    );
    assert_eq!(
        instant_to_unix_nanoseconds(utc_unnorm).unwrap(),
        i128::from(expected_s_unnorm) * NANOS_PER_SECOND
    );
    assert_eq!(
        instant_to_utc_unix_nanoseconds(utc_unnorm).unwrap(),
        i128::from(expected_s_unnorm) * NANOS_PER_SECOND
    );

    // Quarter-day split at 2^41 + 0.5 days: exact whole microsecond exceeding
    // i64::MAX must report OutOfRange, never NotWholeUnit.
    let sp_41 = JulianDateSplit::new((1_i64 << 41) as f64 + 0.25, 0.25).unwrap();
    for scale in [TimeScale::Utc, TimeScale::Glonasst, TimeScale::Tai] {
        let inst_41 = Instant::from_julian_date(scale, sp_41);
        assert!(matches!(
            instant_to_unix_microseconds(inst_41),
            Err(TimeConversionError::OutOfRange {
                field: "instant",
                ..
            })
        ));
        assert!(matches!(
            instant_to_utc_unix_microseconds(inst_41),
            Err(TimeConversionError::OutOfRange {
                field: "instant",
                ..
            })
        ));
    }

    // Negative large non-canonical split at -(2^46 + 0.5) days.
    let sp_neg_46 = JulianDateSplit::new(-((1_i64 << 46) as f64) - 0.25, -0.25).unwrap();
    let utc_neg_46 = Instant::from_julian_date(TimeScale::Utc, sp_neg_46);
    let expected_s_neg_46 = instant_to_unix_seconds(utc_neg_46).unwrap();
    assert_eq!(
        instant_to_unix_nanoseconds(utc_neg_46).unwrap(),
        i128::from(expected_s_neg_46) * NANOS_PER_SECOND
    );
    assert!(matches!(
        instant_to_unix_microseconds(utc_neg_46),
        Err(TimeConversionError::OutOfRange {
            field: "instant",
            ..
        })
    ));

    // Large quarter-day anchor paired with an encoded non-dyadic whole second.
    let sp_46_plus_1s =
        JulianDateSplit::new((1_i64 << 46) as f64 + 0.25, 1.0 / SECONDS_PER_DAY).unwrap();
    let utc_46_plus_1s = Instant::from_julian_date(TimeScale::Utc, sp_46_plus_1s);
    let s_46_plus_1s = instant_to_unix_seconds(utc_46_plus_1s).unwrap();
    assert_eq!(
        instant_to_unix_nanoseconds(utc_46_plus_1s).unwrap(),
        i128::from(s_46_plus_1s) * NANOS_PER_SECOND
    );

    // Exact day splits above MAX_EXACT_DAYS that remain within i128 nanoseconds
    // (2^51 and 2^80 days) succeed consistently across same-scale and UTC paths.
    for shift in [51_u32, 80_u32] {
        let sp_big = JulianDateSplit::new((1_u128 << shift) as f64, 0.0).unwrap();
        let utc_big = Instant::from_julian_date(TimeScale::Utc, sp_big);
        let tai_big = Instant::from_julian_date(TimeScale::Tai, sp_big);
        let ns_utc = instant_to_unix_nanoseconds(utc_big).unwrap();
        let ns_tai_utc = instant_to_utc_unix_nanoseconds(tai_big).unwrap();
        assert_eq!(ns_utc - ns_tai_utc, 37 * NANOS_PER_SECOND);
        assert!(matches!(
            instant_to_unix_seconds(utc_big),
            Err(TimeConversionError::OutOfRange {
                field: "instant",
                ..
            })
        ));
    }

    // Splits exceeding i128 nanoseconds report OutOfRange.
    for big_days in [(1_u128 << 81) as f64, 2.0e24] {
        let inst_over =
            Instant::from_julian_date(TimeScale::Utc, JulianDateSplit::new(big_days, 0.0).unwrap());
        assert!(matches!(
            instant_to_unix_nanoseconds(inst_over),
            Err(TimeConversionError::OutOfRange {
                field: "instant",
                ..
            })
        ));
    }

    // Truly non-whole splits at large magnitudes still report NotWholeUnit.
    for sp_frac in [
        JulianDateSplit::new((1_i64 << 38) as f64 + 0.25, 0.25_f64.next_up()).unwrap(),
        JulianDateSplit::new((1_i64 << 50) as f64, 0.5_f64.next_up()).unwrap(),
    ] {
        let inst_frac = Instant::from_julian_date(TimeScale::Utc, sp_frac);
        assert!(matches!(
            instant_to_unix_nanoseconds(inst_frac),
            Err(TimeConversionError::NotWholeUnit {
                field: "instant",
                ..
            })
        ));
    }
}

#[test]
fn coordinate_scale_year_10000_utc_unix_out_of_range() {
    let ts_10k = TimeScales::from_tt_split(5_373_484.0, 0.5 + 69.184 / SECONDS_PER_DAY).unwrap();
    let ts_10k_two_step = TimeScales::from_tt_split(
        5_373_484.0,
        (43_200.0 + 37.0) / SECONDS_PER_DAY + 32.184 / SECONDS_PER_DAY,
    )
    .unwrap();

    for scale in [TimeScale::Tdb, TimeScale::Tcg, TimeScale::Tcb] {
        let inst_10k = match scale {
            TimeScale::Tdb => ts_10k.tdb_instant().unwrap(),
            TimeScale::Tcg => ts_10k.tcg_instant().unwrap(),
            TimeScale::Tcb => ts_10k.tcb_instant().unwrap(),
            _ => unreachable!(),
        };
        let inst_10k_two_step = match scale {
            TimeScale::Tdb => ts_10k_two_step.tdb_instant().unwrap(),
            TimeScale::Tcg => ts_10k_two_step.tcg_instant().unwrap(),
            TimeScale::Tcb => ts_10k_two_step.tcb_instant().unwrap(),
            _ => unreachable!(),
        };
        let mjd_10k = instant_to_mjd_split(inst_10k).unwrap();
        let inst_10k_half =
            instant_from_mjd_split(scale, mjd_10k.mjd_whole, mjd_10k.fraction).unwrap();

        let end_inst = utc_unix_nanoseconds_to_instant(scale, MAX_UTC_CIVIL_UNIX_NANOS).unwrap();
        assert_eq!(
            instant_to_utc_unix_nanoseconds(end_inst).unwrap(),
            MAX_UTC_CIVIL_UNIX_NANOS
        );
        assert!(matches!(
            instant_to_utc_unix_microseconds(end_inst),
            Err(TimeConversionError::NotWholeUnit {
                field: "instant",
                ..
            })
        ));
        assert!(matches!(
            instant_to_utc_unix_seconds(end_inst),
            Err(TimeConversionError::NotWholeUnit {
                field: "instant",
                ..
            })
        ));

        let end_sp = end_inst.julian_date().unwrap();
        let end_plus_1ns = Instant::from_julian_date(
            scale,
            JulianDateSplit::new(
                end_sp.jd_whole,
                end_sp.fraction + 1.0 / NANOS_PER_DAY as f64,
            )
            .unwrap(),
        );
        let end_plus_2ns = Instant::from_julian_date(
            scale,
            JulianDateSplit::new(
                end_sp.jd_whole,
                end_sp.fraction + 2.0 / NANOS_PER_DAY as f64,
            )
            .unwrap(),
        );

        for (label, inst) in [
            ("ts_10k", inst_10k),
            ("ts_10k_two_step", inst_10k_two_step),
            ("ts_10k_half", inst_10k_half),
            ("end_plus_1ns", end_plus_1ns),
            ("end_plus_2ns", end_plus_2ns),
        ] {
            assert!(
                matches!(
                    instant_to_utc_unix_seconds(inst),
                    Err(TimeConversionError::OutOfRange {
                        field: "instant",
                        reason: "UTC date falls outside proleptic Gregorian years 0..=9999",
                    })
                ),
                "{scale:?} {label} seconds expected OutOfRange, got {:?}",
                instant_to_utc_unix_seconds(inst)
            );
            assert!(
                matches!(
                    instant_to_utc_unix_microseconds(inst),
                    Err(TimeConversionError::OutOfRange {
                        field: "instant",
                        reason: "UTC date falls outside proleptic Gregorian years 0..=9999",
                    })
                ),
                "{scale:?} {label} microseconds expected OutOfRange, got {:?}",
                instant_to_utc_unix_microseconds(inst)
            );
            assert!(
                matches!(
                    instant_to_utc_unix_nanoseconds(inst),
                    Err(TimeConversionError::OutOfRange {
                        field: "instant",
                        reason: "UTC date falls outside proleptic Gregorian years 0..=9999",
                    })
                ),
                "{scale:?} {label} nanoseconds expected OutOfRange, got {:?}",
                instant_to_utc_unix_nanoseconds(inst)
            );
        }

        // Sub-nanosecond fractions inside (9999-12-31T23:59:59.999_999_999,
        // 10000-01-01T00:00:00) remain inside year 9999 and report NotWholeUnit.
        let end_plus_1ulp = Instant::from_julian_date(
            scale,
            JulianDateSplit::new(end_sp.jd_whole, end_sp.fraction.next_up()).unwrap(),
        );
        let end_plus_half_ns = Instant::from_julian_date(
            scale,
            JulianDateSplit::new(
                end_sp.jd_whole,
                end_sp.fraction + 0.5 / NANOS_PER_DAY as f64,
            )
            .unwrap(),
        );
        for (label, inst) in [
            ("end_plus_1ulp", end_plus_1ulp),
            ("end_plus_half_ns", end_plus_half_ns),
        ] {
            assert!(
                matches!(
                    instant_to_utc_unix_seconds(inst),
                    Err(TimeConversionError::NotWholeUnit {
                        field: "instant",
                        ..
                    })
                ),
                "{scale:?} {label} seconds expected NotWholeUnit, got {:?}",
                instant_to_utc_unix_seconds(inst)
            );
            assert!(
                matches!(
                    instant_to_utc_unix_microseconds(inst),
                    Err(TimeConversionError::NotWholeUnit {
                        field: "instant",
                        ..
                    })
                ),
                "{scale:?} {label} microseconds expected NotWholeUnit, got {:?}",
                instant_to_utc_unix_microseconds(inst)
            );
            assert!(
                matches!(
                    instant_to_utc_unix_nanoseconds(inst),
                    Err(TimeConversionError::NotWholeUnit {
                        field: "instant",
                        ..
                    })
                ),
                "{scale:?} {label} nanoseconds expected NotWholeUnit, got {:?}",
                instant_to_utc_unix_nanoseconds(inst)
            );
        }
    }
}

#[test]
fn pre_1972_negative_step_midnights_utc_unix_extraction() {
    // Both pre-1972 negative-step midnights plus every other rubber-second
    // segment boundary must invert cleanly in seconds, microseconds, and
    // nanoseconds across all six atomic scales and all three coordinate scales.
    let segment_boundaries = [
        (1960, 1, 1),
        (1961, 1, 1),
        (1961, 8, 1),
        (1962, 1, 1),
        (1963, 11, 1),
        (1964, 1, 1),
        (1964, 4, 1),
        (1964, 9, 1),
        (1965, 1, 1),
        (1965, 3, 1),
        (1965, 7, 1),
        (1965, 9, 1),
        (1966, 1, 1),
        (1968, 2, 1),
        (1972, 1, 1),
    ];

    for (y, m, d) in segment_boundaries {
        let unix_us = UtcInstant::from_utc(y, m, d, 0, 0, 0, 0)
            .unwrap()
            .unix_microseconds();
        let unix_s = unix_us / 1_000_000;
        let unix_ns = i128::from(unix_us) * 1_000;

        for scale in ATOMIC_SCALES {
            let inst_s = utc_unix_seconds_to_instant(scale, unix_s).unwrap();
            let inst_us = utc_unix_microseconds_to_instant(scale, unix_us).unwrap();
            let inst_ns = utc_unix_nanoseconds_to_instant(scale, unix_ns).unwrap();
            assert_instant_bits(inst_s, inst_us, "pre-1972 boundary s vs us");
            assert_instant_bits(inst_s, inst_ns, "pre-1972 boundary s vs ns");

            assert_eq!(
                instant_to_utc_unix_seconds(inst_s).unwrap(),
                unix_s,
                "{scale:?} {y}-{m:02}-{d:02} seconds"
            );
            assert_eq!(
                instant_to_utc_unix_microseconds(inst_us).unwrap(),
                unix_us,
                "{scale:?} {y}-{m:02}-{d:02} microseconds"
            );
            assert_eq!(
                instant_to_utc_unix_nanoseconds(inst_ns).unwrap(),
                unix_ns,
                "{scale:?} {y}-{m:02}-{d:02} nanoseconds"
            );
        }
    }

    // Specific negative-step checks: canonical *.5, canonical *.0 noon split,
    // TimeScales::tt_instant(), exact Nanos, last valid sub-second before skip,
    // coordinate scales, and off-grid gap rejection at TAI(skip_end) - 1 ns.
    for (y, m, d, tai_minus_utc_us, skip_len_us) in [
        (1961, 8, 1, 1_647_570_i64, 50_000_i64),
        (1968, 2, 1, 6_185_682_i64, 100_000_i64),
    ] {
        let midnight_us = UtcInstant::from_utc(y, m, d, 0, 0, 0, 0)
            .unwrap()
            .unix_microseconds();
        let midnight_s = midnight_us / 1_000_000;
        let midnight_ns = i128::from(midnight_us) * 1_000;

        // TimeScales::tt_instant() at both negative-step midnights.
        let ts_tt = TimeScales::from_utc(y, m, d, 0, 0, 0.0)
            .unwrap()
            .tt_instant()
            .unwrap();
        assert_eq!(instant_to_utc_unix_seconds(ts_tt).unwrap(), midnight_s);
        assert_eq!(
            instant_to_utc_unix_microseconds(ts_tt).unwrap(),
            midnight_us
        );
        assert_eq!(instant_to_utc_unix_nanoseconds(ts_tt).unwrap(), midnight_ns);

        // Exact Nanos and canonical *.0 noon split across all atomic scales.
        let tai_midnight_ns = midnight_ns + i128::from(tai_minus_utc_us) * 1_000;
        for scale in ATOMIC_SCALES {
            let scale_offset_ns = fixed_scale_minus_tai_nanos(scale);
            let scale_exact_ns = tai_midnight_ns + scale_offset_ns;
            let exact_nanos_inst = instant_from_unix_nanoseconds(scale, scale_exact_ns).unwrap();
            assert_eq!(
                instant_to_utc_unix_seconds(exact_nanos_inst).unwrap(),
                midnight_s
            );
            assert_eq!(
                instant_to_utc_unix_microseconds(exact_nanos_inst).unwrap(),
                midnight_us
            );
            assert_eq!(
                instant_to_utc_unix_nanoseconds(exact_nanos_inst).unwrap(),
                midnight_ns
            );

            let cand_jd_rat = exact_atomic_jd_rational(scale, midnight_ns).unwrap();
            let noon_split = rational_jd_to_canonical_split(&cand_jd_rat, false).unwrap();
            let noon_inst = Instant::from_julian_date(scale, noon_split);
            assert_eq!(instant_to_utc_unix_seconds(noon_inst).unwrap(), midnight_s);
            assert_eq!(
                instant_to_utc_unix_microseconds(noon_inst).unwrap(),
                midnight_us
            );
            assert_eq!(
                instant_to_utc_unix_nanoseconds(noon_inst).unwrap(),
                midnight_ns
            );

            // Last valid microsecond and nanosecond before the negative step.
            let last_valid_us = midnight_us - skip_len_us - 1;
            let last_valid_us_inst =
                utc_unix_microseconds_to_instant(scale, last_valid_us).unwrap();
            assert_eq!(
                instant_to_utc_unix_microseconds(last_valid_us_inst).unwrap(),
                last_valid_us
            );
            let last_valid_ns = midnight_ns - i128::from(skip_len_us) * 1_000 - 1;
            let last_valid_ns_inst = utc_unix_nanoseconds_to_instant(scale, last_valid_ns).unwrap();
            assert_eq!(
                instant_to_utc_unix_nanoseconds(last_valid_ns_inst).unwrap(),
                last_valid_ns
            );

            // Genuinely off-grid instant 1 ns before TAI(skip_end) must remain
            // refused with NotWholeUnit in both Nanos and split representations.
            let gap_nanos_inst = instant_from_unix_nanoseconds(scale, scale_exact_ns - 1).unwrap();
            let gap_split_inst = Instant::from_julian_date(
                scale,
                instant_to_julian_date_split(gap_nanos_inst).unwrap(),
            );
            for gap_inst in [gap_nanos_inst, gap_split_inst] {
                assert!(
                    matches!(
                        instant_to_utc_unix_seconds(gap_inst),
                        Err(TimeConversionError::NotWholeUnit {
                            field: "instant",
                            ..
                        })
                    ),
                    "{scale:?} {y}-{m:02}-{d:02} gap-1ns seconds"
                );
                assert!(
                    matches!(
                        instant_to_utc_unix_microseconds(gap_inst),
                        Err(TimeConversionError::NotWholeUnit {
                            field: "instant",
                            ..
                        })
                    ),
                    "{scale:?} {y}-{m:02}-{d:02} gap-1ns microseconds"
                );
                assert!(
                    matches!(
                        instant_to_utc_unix_nanoseconds(gap_inst),
                        Err(TimeConversionError::NotWholeUnit {
                            field: "instant",
                            ..
                        })
                    ),
                    "{scale:?} {y}-{m:02}-{d:02} gap-1ns nanoseconds"
                );
            }
        }

        for scale in [TimeScale::Tdb, TimeScale::Tcg, TimeScale::Tcb] {
            let inst_s = utc_unix_seconds_to_instant(scale, midnight_s).unwrap();
            let inst_us = utc_unix_microseconds_to_instant(scale, midnight_us).unwrap();
            let inst_ns = utc_unix_nanoseconds_to_instant(scale, midnight_ns).unwrap();
            assert_eq!(instant_to_utc_unix_seconds(inst_s).unwrap(), midnight_s);
            assert_eq!(
                instant_to_utc_unix_microseconds(inst_us).unwrap(),
                midnight_us
            );
            assert_eq!(
                instant_to_utc_unix_nanoseconds(inst_ns).unwrap(),
                midnight_ns
            );
        }
    }
}

#[test]
fn pre_1972_skipped_interval_calendar_rejection_and_boundary_carry() {
    // 1. Nanos instants inside the 1961-07-31 and 1968-01-31 skipped UTC /
    // GLONASST intervals must be refused with InvalidLeapSecond.
    let nanos_skipped_cases = [
        (TimeScale::Utc, 1961, 7, 31, 23, 59, 59, 950_000_000_i128),
        (TimeScale::Utc, 1961, 7, 31, 23, 59, 59, 960_000_000_i128),
        (TimeScale::Utc, 1961, 7, 31, 23, 59, 59, 999_999_999_i128),
        (TimeScale::Utc, 1968, 1, 31, 23, 59, 59, 900_000_000_i128),
        (TimeScale::Utc, 1968, 1, 31, 23, 59, 59, 950_000_000_i128),
        (TimeScale::Utc, 1968, 1, 31, 23, 59, 59, 999_999_999_i128),
        (TimeScale::Glonasst, 1961, 8, 1, 2, 59, 59, 950_000_000_i128),
        (TimeScale::Glonasst, 1961, 8, 1, 2, 59, 59, 960_000_000_i128),
        (TimeScale::Glonasst, 1961, 8, 1, 2, 59, 59, 999_999_999_i128),
        (TimeScale::Glonasst, 1968, 2, 1, 2, 59, 59, 900_000_000_i128),
        (TimeScale::Glonasst, 1968, 2, 1, 2, 59, 59, 950_000_000_i128),
        (TimeScale::Glonasst, 1968, 2, 1, 2, 59, 59, 999_999_999_i128),
    ];

    for (scale, y, m, d, h, min, s, sub_ns) in nanos_skipped_cases {
        let base_us = UtcInstant::from_utc(y, m, d, h, min, s, 0)
            .unwrap()
            .unix_microseconds();
        let unix_ns = i128::from(base_us) * 1_000 + sub_ns;
        let inst = instant_from_unix_nanoseconds(scale, unix_ns).unwrap();
        assert!(
            inst.to_iso8601_full_precision().is_err(),
            "{scale:?} {y}-{m:02}-{d:02}T{h:02}:{min:02}:{s:02}.{sub_ns:09} expected ISO 8601 err"
        );
        assert!(
            matches!(
                instant_to_calendar(inst),
                Err(TimeConversionError::InvalidLeapSecond {
                    field: "instant",
                    scale: err_scale,
                    ..
                }) if err_scale == scale
            ),
            "{scale:?} {y}-{m:02}-{d:02}T{h:02}:{min:02}:{s:02}.{sub_ns:09} expected InvalidLeapSecond, got {:?}",
            instant_to_calendar(inst)
        );
    }

    // Also test the exact UtcInstant microsecond construction from the contract.
    let utc_1961_96_us = UtcInstant::from_utc(1961, 7, 31, 23, 59, 59, 960_000)
        .unwrap()
        .unix_microseconds();
    let utc_1961_96_nanos = instant_from_unix_microseconds(TimeScale::Utc, utc_1961_96_us).unwrap();
    assert!(matches!(
        CalendarDateTime::from_instant(utc_1961_96_nanos),
        Err(TimeConversionError::InvalidLeapSecond {
            field: "instant",
            scale: TimeScale::Utc,
            ..
        })
    ));

    // 2. JulianDateSplit instants inside skipped intervals (*.5 and *.0 splits).
    let split_skipped_cases = [
        (TimeScale::Utc, 1961, 7, 31, 23, 59, 59.96_f64),
        (TimeScale::Utc, 1968, 1, 31, 23, 59, 59.9_f64),
        (TimeScale::Utc, 1968, 1, 31, 23, 59, 59.95_f64),
        (TimeScale::Glonasst, 1961, 8, 1, 2, 59, 59.96_f64),
        (TimeScale::Glonasst, 1968, 2, 1, 2, 59, 59.9_f64),
        (TimeScale::Glonasst, 1968, 2, 1, 2, 59, 59.95_f64),
    ];
    for (scale, y, m, d, h, min, sec) in split_skipped_cases {
        let (jd_whole, fraction) = split_julian_date(y, m, d, h, min, sec);
        let half_inst =
            Instant::from_julian_date(scale, JulianDateSplit::new(jd_whole, fraction).unwrap());
        let noon_split = if fraction < 0.5 {
            JulianDateSplit::new(jd_whole - 0.5, fraction + 0.5).unwrap()
        } else {
            JulianDateSplit::new(jd_whole + 0.5, fraction - 0.5).unwrap()
        };
        let noon_inst = Instant::from_julian_date(scale, noon_split);

        for inst in [half_inst, noon_inst] {
            assert!(inst.to_iso8601_full_precision().is_err());
            assert!(
                matches!(
                    instant_to_calendar(inst),
                    Err(TimeConversionError::InvalidLeapSecond {
                        field: "instant",
                        scale: err_scale,
                        ..
                    }) if err_scale == scale
                ),
                "{scale:?} {y}-{m:02}-{d:02}T{h:02}:{min:02}:{sec} split={inst:?} got {:?}",
                instant_to_calendar(inst)
            );
        }
    }

    // One ULP above the 1961-07-31 / 1961-08-01 59.95 tick enters the skipped window.
    for (scale, y, m, d, h) in [
        (TimeScale::Utc, 1961, 7, 31, 23),
        (TimeScale::Glonasst, 1961, 8, 1, 2),
    ] {
        let (jd_whole, frac_5995) = split_julian_date(y, m, d, h, 59, 59.95);
        let inside_skip = Instant::from_julian_date(
            scale,
            JulianDateSplit::new(jd_whole, frac_5995.next_up()).unwrap(),
        );
        assert!(inside_skip.to_iso8601_full_precision().is_err());
        assert!(matches!(
            instant_to_calendar(inside_skip),
            Err(TimeConversionError::InvalidLeapSecond {
                field: "instant",
                scale: err_scale,
                ..
            }) if err_scale == scale
        ));
    }

    // Continuous scales and unaffected UTC/GLONASST hours are NOT rejected.
    for (scale, y, m, d, h, min, sec) in [
        (TimeScale::Tai, 1961, 7, 31, 23, 59, 59.96_f64),
        (TimeScale::Tt, 1968, 1, 31, 23, 59, 59.95_f64),
        (TimeScale::Glonasst, 1961, 7, 31, 23, 59, 59.96_f64),
        (TimeScale::Utc, 1961, 8, 1, 2, 59, 59.96_f64),
    ] {
        let inst = instant_from_calendar(scale, y, m, d, h, min, sec).unwrap();
        let cal = instant_to_calendar(inst).unwrap();
        assert_eq!(cal.second, sec);
    }

    // 3. Forward direction immediately below the 1968 negative step must carry
    // past the skipped window to match Instant::parse_iso8601.
    for (scale, text, y, m, d, h, exp_y, exp_m, exp_d, exp_h) in [
        (
            TimeScale::Utc,
            "1968-01-31T23:59:59.89999999999999",
            1968,
            1,
            31,
            23,
            1968,
            2,
            1,
            0,
        ),
        (
            TimeScale::Glonasst,
            "1968-02-01T02:59:59.89999999999999",
            1968,
            2,
            1,
            2,
            1968,
            2,
            1,
            3,
        ),
    ] {
        let cal_in = CalendarDateTime::new(scale, y, m, d, h, 59, 59.899_999_999_999_99).unwrap();
        let inst = cal_in.to_instant().unwrap();
        let iso = Instant::parse_iso8601(text, scale, Iso8601Options::default()).unwrap();
        assert_instant_bits(inst, iso, text);
        assert!(inst.to_iso8601_full_precision().is_ok());

        let decoded = CalendarDateTime::from_instant(inst).unwrap();
        assert_eq!(
            (
                decoded.scale,
                decoded.year,
                decoded.month,
                decoded.day,
                decoded.hour,
                decoded.minute,
                decoded.second,
            ),
            (scale, exp_y, exp_m, exp_d, exp_h, 0, 0.0)
        );
        assert_instant_bits(decoded.to_instant().unwrap(), inst, "1968 carry invert");
        assert!(decoded.to_time_scales().is_ok());
    }

    // 4. Forward direction immediately below the 1961 negative step (whose
    // nearest binary64 fraction falls strictly below 59.95 s) must match
    // Instant::parse_iso8601, format in ISO 8601, and decode to a valid
    // CalendarDateTime with second < 59.95 that inverts bit-for-bit.
    for (scale, text, y, m, d, h) in [
        (
            TimeScale::Utc,
            "1961-07-31T23:59:59.94999999999999",
            1961,
            7,
            31,
            23,
        ),
        (
            TimeScale::Glonasst,
            "1961-08-01T02:59:59.94999999999999",
            1961,
            8,
            1,
            2,
        ),
    ] {
        let cal_in = CalendarDateTime::new(scale, y, m, d, h, 59, 59.949_999_999_999_99).unwrap();
        let inst = cal_in.to_instant().unwrap();
        let iso = Instant::parse_iso8601(text, scale, Iso8601Options::default()).unwrap();
        assert_instant_bits(inst, iso, text);
        assert!(inst.to_iso8601_full_precision().is_ok());

        let decoded = CalendarDateTime::from_instant(inst).unwrap();
        assert_eq!(
            (
                decoded.scale,
                decoded.year,
                decoded.month,
                decoded.day,
                decoded.hour,
                decoded.minute,
            ),
            (scale, y, m, d, h, 59)
        );
        assert!(
            decoded.second < 59.95,
            "{scale:?} 1961 decoded second must be < 59.95, got {}",
            decoded.second
        );
        assert!(CalendarDateTime::new(
            decoded.scale,
            decoded.year,
            decoded.month,
            decoded.day,
            decoded.hour,
            decoded.minute,
            decoded.second,
        )
        .is_ok());
        assert_instant_bits(decoded.to_instant().unwrap(), inst, "1961 edge invert");
        assert!(decoded.to_time_scales().is_ok());
    }

    // 5. Off-anchor split strictly below 59.95 whose nearest f64 second reaches
    // 59.95 must carry past the skipped minute rather than emitting second = 59.95.
    let just_below_1961_skip = Instant::from_julian_date(
        TimeScale::Utc,
        JulianDateSplit::new(2_437_512.5, -0.050_000_000_000_000_5 / SECONDS_PER_DAY).unwrap(),
    );
    let carried = instant_to_calendar(just_below_1961_skip).unwrap();
    assert_eq!(
        (
            carried.scale,
            carried.year,
            carried.month,
            carried.day,
            carried.hour,
            carried.minute,
            carried.second,
        ),
        (TimeScale::Utc, 1961, 8, 1, 0, 0, 0.0)
    );
    assert!(carried.to_instant().is_ok());
}

#[test]
fn glonasst_calendar_midnight_carry_matches_iso8601() {
    let expected_split = JulianDateSplit {
        jd_whole: 2_459_025.5,
        fraction: 0.0,
    };
    let iso = Instant::parse_iso8601(
        "2020-06-24T23:59:59.99999999999999",
        TimeScale::Glonasst,
        Iso8601Options::default(),
    )
    .unwrap();
    assert_split_bits(iso.julian_date().unwrap(), expected_split, "iso glonasst");

    for sec in [60.0_f64.next_down(), 59.999_999_999_999_99] {
        let inst = instant_from_calendar(TimeScale::Glonasst, 2020, 6, 24, 23, 59, sec).unwrap();
        let sp = inst.julian_date().unwrap();
        assert_split_bits(sp, expected_split, "glonasst 23:59 carry");
        assert_instant_bits(inst, iso, "glonasst 23:59 vs iso8601");
        assert_split_bits(
            instant_to_julian_date_split(inst).unwrap(),
            sp,
            "glonasst split agrees with instant_to_julian_date_split",
        );
        assert_eq!(
            civil_from_split_julian_date(sp.jd_whole, sp.fraction),
            (2020, 6, 25, 0, 0, 0.0)
        );
        let cal = instant_to_calendar(inst).unwrap();
        assert_eq!(
            (cal.scale, cal.year, cal.month, cal.day, cal.hour, cal.minute, cal.second),
            (TimeScale::Glonasst, 2020, 6, 25, 0, 0, 0.0)
        );
    }

    // GLONASST 23:59 on 2016-12-31 also carries cleanly while 02:59:60 on
    // 2017-01-01 and UTC 23:59:60 on 2016-12-31 keep their leap-second encodings.
    let glo_nye = instant_from_calendar(
        TimeScale::Glonasst,
        2016,
        12,
        31,
        23,
        59,
        60.0_f64.next_down(),
    )
    .unwrap();
    assert_split_bits(
        glo_nye.julian_date().unwrap(),
        JulianDateSplit {
            jd_whole: 2_457_754.5,
            fraction: 0.0,
        },
        "glonasst 2016-12-31T23:59 carry",
    );

    let glo_leap = instant_from_calendar(TimeScale::Glonasst, 2017, 1, 1, 2, 59, 60.0).unwrap();
    let glo_leap_cal = instant_to_calendar(glo_leap).unwrap();
    assert_eq!(
        (
            glo_leap_cal.year,
            glo_leap_cal.month,
            glo_leap_cal.day,
            glo_leap_cal.hour,
            glo_leap_cal.minute,
            glo_leap_cal.second,
        ),
        (2017, 1, 1, 2, 59, 60.0)
    );

    let utc_leap = instant_from_calendar(TimeScale::Utc, 2016, 12, 31, 23, 59, 60.0).unwrap();
    assert_split_bits(
        utc_leap.julian_date().unwrap(),
        JulianDateSplit {
            jd_whole: 2_457_753.5,
            fraction: 1.0,
        },
        "utc 23:59:60.0 sentinel preserved",
    );
}

#[test]
fn positive_step_split_near_boundary_lands_on_second_60() {
    let make_near_boundary_splits = |boundary: f64| -> [JulianDateSplit; 2] {
        let prev = boundary.next_down();
        [
            JulianDateSplit::new(boundary, -1.0e-20).unwrap(),
            JulianDateSplit::new(prev, (boundary - prev) - 1.0e-20).unwrap(),
        ]
    };

    // On the boundary itself a negative fraction is the form of a `:60` label:
    // the last `f64` second of a whole inserted second, and a second after a
    // shorter step.
    let on_boundary = |split: JulianDateSplit| split.fraction < 0.0;
    let last_second = 61.0_f64.next_down();
    let text = |second: f64| {
        if second == 60.0 {
            "60"
        } else {
            "60.99999999999999"
        }
    };

    // Explicit checks for the 2016-12-31 UTC / 2017-01-01 GLONASST positive leap
    // second in both negative-residual and next_down positive-fraction forms.
    for split in make_near_boundary_splits(2_457_754.5) {
        let inst = Instant::from_julian_date(TimeScale::Utc, split);
        let cal = instant_to_calendar(inst).unwrap();
        let second = if on_boundary(split) {
            last_second
        } else {
            60.0
        };
        assert_eq!(
            (cal.scale, cal.year, cal.month, cal.day, cal.hour, cal.minute, cal.second),
            (TimeScale::Utc, 2016, 12, 31, 23, 59, second),
            "UTC 2016-12-31 near-boundary split={split:?}"
        );
        assert_eq!(
            inst.to_iso8601_full_precision().unwrap(),
            format!("2016-12-31T23:59:{}Z", text(second))
        );
        assert!(cal.to_instant().is_ok());
        assert!(cal.to_time_scales().is_ok());
    }

    for split in make_near_boundary_splits(2_457_754.625) {
        let inst = Instant::from_julian_date(TimeScale::Glonasst, split);
        let cal = instant_to_calendar(inst).unwrap();
        let second = if on_boundary(split) {
            last_second
        } else {
            60.0
        };
        assert_eq!(
            (cal.scale, cal.year, cal.month, cal.day, cal.hour, cal.minute, cal.second),
            (TimeScale::Glonasst, 2017, 1, 1, 2, 59, second),
            "GLONASST 2017-01-01 near-boundary split={split:?}"
        );
        assert_eq!(
            inst.to_iso8601_full_precision().unwrap(),
            format!("2017-01-01T02:59:{}", text(second))
        );
        assert!(cal.to_instant().is_ok());
        assert!(cal.to_time_scales().is_ok());
    }

    // All 27 post-1972 positive leap days and all 9 pre-1972 positive-step days
    // in both UTC (23:59:60) and GLONASST (02:59:60).
    let pre_1972_positive_step_mjds: [i32; 9] = [
        37_300, 38_334, 38_486, 38_639, 38_761, 38_820, 38_942, 39_004, 41_317,
    ];
    let mut positive_step_mjds: Vec<i32> = pre_1972_positive_step_mjds.to_vec();
    for entry in embedded_leap_seconds().iter().skip(1) {
        positive_step_mjds.push(entry.mjd);
    }
    assert_eq!(positive_step_mjds.len(), 36);

    for mjd in positive_step_mjds {
        let next_jdn = MJD_EPOCH_JDN + i64::from(mjd);
        let prev_jdn = next_jdn - 1;
        let (py, pm, pd) = civil_from_julian_day_number(prev_jdn);
        let (ny, nm, nd) = civil_from_julian_day_number(next_jdn);
        assert!(
            utc_minute_end_s(py as i32, pm as i32, pd as i32, 23, 59) > 60.0,
            "expected positive UTC step at MJD {mjd}"
        );

        let utc_boundary = 2_400_000.5 + f64::from(mjd);
        for split in make_near_boundary_splits(utc_boundary) {
            let inst = Instant::from_julian_date(TimeScale::Utc, split);
            let cal = if on_boundary(split) && mjd <= 41_317 {
                let refused = instant_to_calendar(inst);
                assert!(
                    matches!(refused, Err(TimeConversionError::InvalidLeapSecond { .. })),
                    "MJD {mjd} split={split:?}: {refused:?}"
                );
                continue;
            } else {
                instant_to_calendar(inst).unwrap()
            };
            let second = if on_boundary(split) {
                last_second
            } else {
                60.0
            };
            assert_eq!(
                (cal.scale, cal.year, cal.month, cal.day, cal.hour, cal.minute, cal.second),
                (
                    TimeScale::Utc,
                    py as i32,
                    pm as u8,
                    pd as u8,
                    23,
                    59,
                    second
                ),
                "UTC MJD {mjd} split={split:?}"
            );
            assert_eq!(
                inst.to_iso8601_full_precision().unwrap(),
                format!("{py:04}-{pm:02}-{pd:02}T23:59:{}Z", text(second))
            );
            assert!(CalendarDateTime::new(
                cal.scale, cal.year, cal.month, cal.day, cal.hour, cal.minute, cal.second,
            )
            .is_ok());
            assert!(cal.to_instant().is_ok());
            assert!(cal.to_time_scales().is_ok());
        }

        let glo_boundary = utc_boundary + 0.125;
        for split in make_near_boundary_splits(glo_boundary) {
            let inst = Instant::from_julian_date(TimeScale::Glonasst, split);
            let cal = if on_boundary(split) && mjd <= 41_317 {
                let refused = instant_to_calendar(inst);
                assert!(
                    matches!(refused, Err(TimeConversionError::InvalidLeapSecond { .. })),
                    "MJD {mjd} split={split:?}: {refused:?}"
                );
                continue;
            } else {
                instant_to_calendar(inst).unwrap()
            };
            let second = if on_boundary(split) {
                last_second
            } else {
                60.0
            };
            assert_eq!(
                (cal.scale, cal.year, cal.month, cal.day, cal.hour, cal.minute, cal.second),
                (
                    TimeScale::Glonasst,
                    ny as i32,
                    nm as u8,
                    nd as u8,
                    2,
                    59,
                    second
                ),
                "GLONASST MJD {mjd} split={split:?}"
            );
            assert_eq!(
                inst.to_iso8601_full_precision().unwrap(),
                format!("{ny:04}-{nm:02}-{nd:02}T02:59:{}", text(second))
            );
            assert!(CalendarDateTime::new(
                cal.scale, cal.year, cal.month, cal.day, cal.hour, cal.minute, cal.second,
            )
            .is_ok());
            assert!(cal.to_instant().is_ok());
            assert!(cal.to_time_scales().is_ok());
        }
    }

    // Normal minutes, opposite hours on leap days, zero-step pre-1972
    // transitions, and continuous scales still carry to 00:00:00 / 03:00:00.
    let glo_midnight = Instant::from_julian_date(
        TimeScale::Glonasst,
        JulianDateSplit::new(2_457_754.5, -1.0e-20).unwrap(),
    );
    let glo_mid_cal = instant_to_calendar(glo_midnight).unwrap();
    assert_eq!(
        (
            glo_mid_cal.year,
            glo_mid_cal.month,
            glo_mid_cal.day,
            glo_mid_cal.hour,
            glo_mid_cal.minute,
            glo_mid_cal.second,
        ),
        (2017, 1, 1, 0, 0, 0.0)
    );

    let utc_03 = Instant::from_julian_date(
        TimeScale::Utc,
        JulianDateSplit::new(2_457_754.625, -1.0e-20).unwrap(),
    );
    let utc_03_cal = instant_to_calendar(utc_03).unwrap();
    assert_eq!(
        (
            utc_03_cal.year,
            utc_03_cal.month,
            utc_03_cal.day,
            utc_03_cal.hour,
            utc_03_cal.minute,
            utc_03_cal.second,
        ),
        (2017, 1, 1, 3, 0, 0.0)
    );

    for mjd in [37_665_i32, 38_395, 39_126, 59_025] {
        let next_jdn = MJD_EPOCH_JDN + i64::from(mjd);
        let (ny, nm, nd) = civil_from_julian_day_number(next_jdn);
        let utc_boundary = 2_400_000.5 + f64::from(mjd);
        let utc_cal = instant_to_calendar(Instant::from_julian_date(
            TimeScale::Utc,
            JulianDateSplit::new(utc_boundary, -1.0e-20).unwrap(),
        ))
        .unwrap();
        assert_eq!(
            (
                utc_cal.year,
                utc_cal.month,
                utc_cal.day,
                utc_cal.hour,
                utc_cal.minute,
                utc_cal.second,
            ),
            (ny as i32, nm as u8, nd as u8, 0, 0, 0.0)
        );

        let glo_cal = instant_to_calendar(Instant::from_julian_date(
            TimeScale::Glonasst,
            JulianDateSplit::new(utc_boundary + 0.125, -1.0e-20).unwrap(),
        ))
        .unwrap();
        assert_eq!(
            (
                glo_cal.year,
                glo_cal.month,
                glo_cal.day,
                glo_cal.hour,
                glo_cal.minute,
                glo_cal.second,
            ),
            (ny as i32, nm as u8, nd as u8, 3, 0, 0.0)
        );
    }

    for scale in CONTINUOUS_SCALES {
        let cal = instant_to_calendar(Instant::from_julian_date(
            scale,
            JulianDateSplit::new(2_457_754.5, -1.0e-20).unwrap(),
        ))
        .unwrap();
        assert_eq!(
            (cal.scale, cal.year, cal.month, cal.day, cal.hour, cal.minute, cal.second),
            (scale, 2017, 1, 1, 0, 0, 0.0)
        );
    }
}

// ---------------------------------------------------------------------------
// MJD from a split Julian date in one exact step
// ---------------------------------------------------------------------------

#[test]
fn mjd_split_from_julian_date_split_takes_one_exact_step() {
    let two_m54 = libm::scalbn(1.0, -54);
    let mjd_of = |w: f64, f: f64| mjd_split_from_julian_date_split(TimeScale::Tt, w, f);
    let via_instant = |w: f64, f: f64| {
        instant_to_mjd_split(Instant::from_julian_date(
            TimeScale::Tt,
            JulianDateSplit {
                jd_whole: w,
                fraction: f,
            },
        ))
    };
    let mjd_bits = |m: ModifiedJulianDateSplit| (m.mjd_whole.to_bits(), m.fraction.to_bits());
    let exact_mjd_fraction = |w: f64, f: f64, whole: i128| {
        nearest_of(&(exact_of(w) + exact_of(f) - mjd_epoch_rational() - rat_int(whole)))
    };

    // Exact MJD 51544 + 2^-54, which a binary64 fraction holds with no error.
    for (w, f) in [
        (2_451_545.0, -(0.5_f64.next_down())),
        (2_451_544.25, 0.25 + two_m54),
    ] {
        let m = mjd_of(w, f).unwrap();
        assert_eq!(
            mjd_bits(m),
            (51_544.0_f64.to_bits(), two_m54.to_bits()),
            "({w}, {f})"
        );
        assert_eq!(
            mjd_bits(via_instant(w, f).unwrap()),
            mjd_bits(m),
            "({w}, {f})"
        );
    }

    // One ULP below civil midnight with a 1e-20 day residual.
    let anchor = 2_451_544.5_f64;
    let below = anchor.next_down();
    let (w, f) = (below, (anchor - below) + 1.0e-20);
    let m = mjd_of(w, f).unwrap();
    assert_eq!(m.mjd_whole, 51_544.0);
    assert!(m.fraction > 0.0 && m.fraction < 1.0e-19, "{m:?}");
    assert_eq!(
        m.fraction.to_bits(),
        exact_mjd_fraction(w, f, 51_544).to_bits()
    );
    assert_eq!(mjd_bits(via_instant(w, f).unwrap()), mjd_bits(m));

    // Every negative-fraction noon whole second of the morning of 2000-01-01.
    for s in 1..=43_199_i64 {
        let f = -(s as f64) / 86_400.0;
        let m = mjd_of(2_451_545.0, f).unwrap();
        assert_eq!(m.mjd_whole, 51_544.0, "s={s}");
        assert_eq!(
            m.fraction.to_bits(),
            exact_mjd_fraction(2_451_545.0, f, 51_544).to_bits(),
            "s={s}"
        );
        assert_eq!(
            mjd_bits(via_instant(2_451_545.0, f).unwrap()),
            mjd_bits(m),
            "s={s}"
        );
    }
    let second_before_noon = mjd_of(2_451_545.0, -1.0 / 86_400.0).unwrap();
    assert_eq!(
        second_before_noon.fraction.to_bits(),
        nearest_ratio(43_199, 86_400).to_bits()
    );
    let back = instant_from_mjd_split(
        TimeScale::Tt,
        second_before_noon.mjd_whole,
        second_before_noon.fraction,
    )
    .unwrap();
    assert_eq!(instant_to_whole_j2000_seconds(back).unwrap(), -1);

    // A Julian date above 2^50 whose MJD lies inside the MJD domain.
    let two50 = (1_i64 << 50) as f64;
    for (w, whole, frac) in [
        (two50 + 1.0, two50 - 2_400_000.0, 0.5_f64),
        (two50 + 100.0, two50 - 2_399_901.0, 0.5),
        (two50 + 2_400_000.5, two50, 0.0),
    ] {
        let m = mjd_of(w, 0.0).unwrap();
        assert_eq!(
            mjd_bits(m),
            (whole.to_bits(), frac.to_bits()),
            "jd_whole={w}"
        );
        assert_eq!(
            mjd_bits(via_instant(w, 0.0).unwrap()),
            mjd_bits(m),
            "jd_whole={w}"
        );
    }
    assert!(matches!(
        mjd_of(two50 + 2_400_001.5, 0.0),
        Err(TimeConversionError::OutOfRange {
            field: "jd_whole",
            ..
        })
    ));
}

// ---------------------------------------------------------------------------
// Range checks on the final MJD, Julian date and GNSS week
// ---------------------------------------------------------------------------

#[test]
fn mjd_and_julian_date_range_checks_apply_to_final_values() {
    let two50 = (1_i64 << 50) as f64;

    // An MJD below -2^50 whose Julian date lies inside (-2^50, 2^50].
    for mjd_whole in [-two50 - 1.0, -two50 - 2_400_000.0] {
        let expected = JulianDateSplit {
            jd_whole: mjd_whole + 2_400_000.5,
            fraction: 0.0,
        };
        let inst = instant_from_mjd_split(TimeScale::Tt, mjd_whole, 0.0).unwrap();
        assert_instant_bits(
            inst,
            Instant::from_julian_date(TimeScale::Tt, expected),
            "instant_from_mjd_split below the MJD domain",
        );
        let raw = ModifiedJulianDateSplit {
            scale: TimeScale::Tt,
            mjd_whole,
            fraction: 0.0,
        };
        assert_split_bits(
            julian_date_split_from_mjd_split(raw).unwrap(),
            expected,
            "julian_date_split_from_mjd_split below the MJD domain",
        );
        assert!(matches!(
            instant_to_mjd_split(inst),
            Err(TimeConversionError::OutOfRange { .. })
        ));
    }
    assert!(matches!(
        instant_from_mjd_split(TimeScale::Tt, -two50 - 2_400_001.0, 0.0),
        Err(TimeConversionError::OutOfRange {
            field: "mjd_whole",
            ..
        })
    ));

    // A Julian date a fraction of a picosecond below MJD -2^50 whose nearest
    // MJD is exactly -2^50.
    let split = JulianDateSplit {
        jd_whole: -two50 + 2_400_000.5,
        fraction: -1.0e-20,
    };
    let m = instant_to_mjd_split(Instant::from_julian_date(TimeScale::Tt, split)).unwrap();
    assert_eq!(
        (m.mjd_whole.to_bits(), m.fraction.to_bits()),
        ((-two50).to_bits(), 0.0_f64.to_bits())
    );
    let direct =
        mjd_split_from_julian_date_split(TimeScale::Tt, split.jd_whole, split.fraction).unwrap();
    assert_eq!(
        (direct.mjd_whole.to_bits(), direct.fraction.to_bits()),
        (m.mjd_whole.to_bits(), m.fraction.to_bits())
    );
}

#[test]
fn gnss_week_range_checks_apply_to_the_carried_week() {
    // Week 0: an instant or a week/TOW pair a fraction of a picosecond before
    // the epoch whose nearest reading is week 0, TOW 0.
    for (scale, epoch_jd) in [
        (TimeScale::Gpst, 2_444_244.5),
        (TimeScale::Gst, 2_444_244.5),
        (TimeScale::Qzsst, 2_444_244.5),
        (TimeScale::Bdt, 2_453_736.5),
    ] {
        let just_before = Instant::from_julian_date(
            scale,
            JulianDateSplit {
                jd_whole: epoch_jd,
                fraction: -1.0e-20,
            },
        );
        let wt = instant_to_gnss_week_tow(just_before).unwrap();
        assert_eq!(
            (wt.week, wt.tow_s.to_bits()),
            (0, 0.0_f64.to_bits()),
            "{scale:?}"
        );
        let from_tow = instant_from_gnss_week_tow(GnssWeekTow {
            system: scale,
            week: 0,
            tow_s: -1.0e-15,
        })
        .unwrap();
        assert_instant_bits(
            from_tow,
            Instant::from_julian_date(
                scale,
                JulianDateSplit {
                    jd_whole: epoch_jd,
                    fraction: 0.0,
                },
            ),
            "week 0 with a sub-picosecond negative TOW",
        );

        // One nanosecond before the epoch stays refused in both directions.
        let ns_before = Instant::from_julian_date(
            scale,
            JulianDateSplit {
                jd_whole: epoch_jd,
                fraction: -1.0e-9 / 86_400.0,
            },
        );
        assert!(matches!(
            instant_to_gnss_week_tow(ns_before),
            Err(TimeConversionError::OutOfRange {
                field: "instant",
                ..
            })
        ));
        assert!(matches!(
            instant_from_gnss_week_tow(GnssWeekTow {
                system: scale,
                week: 0,
                tow_s: -1.0e-9,
            }),
            Err(TimeConversionError::OutOfRange { field: "tow_s", .. })
        ));
    }
}

// ---------------------------------------------------------------------------
// Ticks on a Julian-noon anchor read alike in every extractor
// ---------------------------------------------------------------------------

#[test]
fn noon_split_ticks_read_alike_in_j2000_seconds_calendar_and_week() {
    // `s + 0.1` seconds after J2000 noon on the `*.0` anchor, for every whole
    // second `s` of one day.
    let mut exact_reading_differs = 0_u32;
    for s in 0..86_400_i64 {
        let tenths = s * 10 + 1;
        let split = JulianDateSplit {
            jd_whole: 2_451_545.0,
            fraction: nearest_ratio(i128::from(tenths) * 1_000_000_000, TENTH_NS_PER_DAY as u128),
        };
        let inst = Instant::from_julian_date(TimeScale::Gpst, split);
        let want = nearest_ratio(i128::from(tenths), 10);
        assert_eq!(
            instant_to_j2000_seconds(inst).unwrap().to_bits(),
            want.to_bits(),
            "s={s}"
        );
        let exact = nearest_of(
            &((exact_of(split.jd_whole) + exact_of(split.fraction)
                - rat_int(i128::from(J2000_JULIAN_DAY_NUMBER)))
                * rat_int(86_400)),
        );
        if exact.to_bits() != want.to_bits() {
            exact_reading_differs += 1;
        }

        let cal = instant_to_calendar(inst).unwrap();
        assert_eq!(
            cal.second.to_bits(),
            nearest_ratio(i128::from(s.rem_euclid(60) * 10 + 1), 10).to_bits(),
            "s={s}"
        );
        let (week, tow) = instant_to_gps_week_tow(inst).unwrap();
        assert_eq!(week, if s < 43_200 { 1042 } else { 1043 }, "s={s}");
        let tow_tenths = (561_600 + s).rem_euclid(604_800) * 10 + 1;
        assert_eq!(
            tow.to_bits(),
            nearest_ratio(i128::from(tow_tenths), 10).to_bits(),
            "s={s}"
        );
    }
    assert!(exact_reading_differs > 0);
}

// ---------------------------------------------------------------------------
// Every public conversion against exact rational arithmetic, by bits
// ---------------------------------------------------------------------------

/// Fixed-seed SplitMix64, so every run draws the same inputs.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }

    /// Uniform in `[0, 1)` on the `2^-53` grid.
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * libm::scalbn(1.0, -53)
    }
}

type ErrKind = std::mem::Discriminant<TimeConversionError>;
type BitsResult = Result<(u64, u64), ErrKind>;
type CalendarFields = (i32, u8, u8, u8, u8, u64);

fn rat_int(value: i128) -> BigRational {
    BigRational::from_integer(BigInt::from(value))
}

fn half_rational() -> BigRational {
    BigRational::new(BigInt::from(1), BigInt::from(2))
}

fn mjd_epoch_rational() -> BigRational {
    BigRational::new(BigInt::from(4_800_001), BigInt::from(2))
}

/// The exact value of a finite `f64`, decoded from its bits.
fn exact_of(x: f64) -> BigRational {
    assert!(x.is_finite(), "exact_of({x})");
    let bits = x.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i64;
    let stored = bits & ((1_u64 << 52) - 1);
    let (mantissa, exponent) = if biased == 0 {
        (stored, -1074_i64)
    } else {
        (stored | (1_u64 << 52), biased - 1075)
    };
    let magnitude = if exponent >= 0 {
        BigRational::from_integer(BigInt::from(mantissa) << exponent as usize)
    } else {
        BigRational::new(
            BigInt::from(mantissa),
            BigInt::from(1) << exponent.unsigned_abs() as usize,
        )
    };
    if bits >> 63 == 1 {
        -magnitude
    } else {
        magnitude
    }
}

/// The `f64` nearest to `value`, ties to even, found by integer division.
fn nearest_of(value: &BigRational) -> f64 {
    if num_traits::Zero::is_zero(value) {
        return 0.0;
    }
    let magnitude = value.abs();
    let numer = magnitude.numer().clone();
    let denom = magnitude.denom().clone();
    // `unit` is the place of the last kept bit: `magnitude / 2^unit` lies in
    // `[2^52, 2^53)`, or `unit` is -1074 below the normal range.
    let quotient = |unit: i64| -> (BigInt, BigInt, BigInt) {
        let (n, d) = if unit >= 0 {
            (numer.clone(), &denom << unit as usize)
        } else {
            (&numer << unit.unsigned_abs() as usize, denom.clone())
        };
        let q = &n / &d;
        let r = &n - &q * &d;
        (q, r, d)
    };
    let low = BigInt::from(1_u64 << 52);
    let high = BigInt::from(1_u64 << 53);
    let mut unit = (numer.bits() as i64 - denom.bits() as i64 - 52).max(-1074);
    loop {
        let (q, _, _) = quotient(unit);
        if q >= high {
            unit += 1;
        } else if q < low && unit > -1074 {
            unit -= 1;
        } else {
            break;
        }
    }
    let (q, r, d) = quotient(unit);
    let mut kept = q.to_u64().expect("53-bit quotient");
    let twice = &r + &r;
    if twice > d || (twice == d && kept & 1 == 1) {
        kept += 1;
    }
    let nearest = libm::scalbn(kept as f64, unit as i32);
    if value.is_negative() {
        -nearest
    } else {
        nearest
    }
}

/// Floor of an exact day count and the nearest `f64` to its remainder, with a
/// remainder whose nearest `f64` is `1.0` carried into the next day.
fn floor_and_nearest(value: &BigRational) -> (BigInt, f64) {
    let floored = value.floor();
    let mut whole = floored.to_integer();
    let mut fraction = nearest_of(&(value - &floored));
    if fraction >= 1.0 {
        whole += BigInt::from(1);
        fraction = 0.0;
    }
    (whole, fraction)
}

fn half_grid_split(jd: &BigRational) -> Option<JulianDateSplit> {
    let (jdn, fraction) = floor_and_nearest(&(jd + half_rational()));
    let jdn = jdn.to_i64()?;
    (jdn > -MAX_EXACT_DAYS && jdn <= MAX_EXACT_DAYS).then_some(JulianDateSplit {
        jd_whole: jdn as f64 - 0.5,
        fraction,
    })
}

fn integer_grid_split(jd: &BigRational) -> Option<JulianDateSplit> {
    let (whole, fraction) = floor_and_nearest(jd);
    let whole = whole.to_i64()?;
    (whole.unsigned_abs() <= MAX_EXACT_DAYS.unsigned_abs()).then_some(JulianDateSplit {
        jd_whole: whole as f64 + 0.0,
        fraction,
    })
}

/// `normalize_julian_date_split`: a `*.5` anchor within `2^50` days keeps the
/// half-day grid, any other anchor goes to the integer grid.
fn expected_normalized(jd_whole: f64, fraction: f64) -> Option<JulianDateSplit> {
    let jd = exact_of(jd_whole) + exact_of(fraction);
    if jd_whole.fract().abs() == 0.5 && jd_whole.abs() <= MAX_EXACT_DAYS as f64 {
        half_grid_split(&jd)
    } else {
        integer_grid_split(&jd)
    }
}

fn expected_mjd_from_mjd_value(mjd: &BigRational) -> Option<(f64, f64)> {
    let (whole, fraction) = floor_and_nearest(mjd);
    let whole = whole.to_i64()?;
    (whole.unsigned_abs() <= MAX_EXACT_DAYS.unsigned_abs())
        .then_some((whole as f64 + 0.0, fraction))
}

fn expected_mjd(jd: &BigRational) -> Option<(f64, f64)> {
    expected_mjd_from_mjd_value(&(jd - mjd_epoch_rational()))
}

/// What the calendar, week and J2000-seconds extractors read from a split:
/// the 0.1 ns tick a `*.5` or `*.0` split with `fraction` in `[0, 1)`
/// encodes, else the exact value of its two parts (Julian days).
fn tick_reading(split: JulianDateSplit) -> BigRational {
    let (w, f) = (split.jd_whole, split.fraction);
    let canonical = (0.0..1.0).contains(&f)
        && w.abs() <= MAX_EXACT_DAYS as f64
        && (w.fract() == 0.0 || w.fract().abs() == 0.5);
    if canonical {
        let per_day = BigInt::from(TENTH_NS_PER_DAY);
        let center = (exact_of(f) * BigRational::from_integer(per_day.clone()) + half_rational())
            .floor()
            .to_integer();
        for delta in [0_i64, -1, 1] {
            let k = &center + BigInt::from(delta);
            if !k.is_negative() && k < per_day {
                let tick = BigRational::new(k, per_day.clone());
                if nearest_of(&tick).to_bits() == (f + 0.0).to_bits() {
                    return exact_of(w) + tick;
                }
            }
        }
    }
    exact_of(w) + exact_of(f)
}

/// The whole unit after J2000 (`units_per_day` per day) the whole-unit
/// extractors read from a split: its exact value when that is whole, else a
/// fraction that is the nearest `f64` to a whole unit on a whole-unit
/// `jd_whole`.
fn whole_unit_reading(split: JulianDateSplit, units_per_day: i128) -> Option<BigInt> {
    let per_day = rat_int(units_per_day);
    let from_j2000 = exact_of(split.jd_whole) - rat_int(i128::from(J2000_JULIAN_DAY_NUMBER));
    let total = (&from_j2000 + exact_of(split.fraction)) * &per_day;
    if total.is_integer() {
        return Some(total.to_integer());
    }
    let boundary = from_j2000 * &per_day;
    if split.fraction.abs() > 1.0 || !boundary.is_integer() {
        return None;
    }
    let k = (exact_of(split.fraction) * &per_day + half_rational())
        .floor()
        .to_integer();
    let encoded = nearest_of(&BigRational::new(k.clone(), BigInt::from(units_per_day)));
    (encoded.to_bits() == split.fraction.to_bits()).then(|| boundary.to_integer() + k)
}

fn expected_j2000_seconds(split: JulianDateSplit) -> f64 {
    if let Some(seconds) = whole_unit_reading(split, 86_400) {
        return nearest_of(&BigRational::from_integer(seconds));
    }
    nearest_of(
        &((tick_reading(split) - rat_int(i128::from(J2000_JULIAN_DAY_NUMBER))) * rat_int(86_400)),
    )
}

fn expected_week_tow(scale: TimeScale, jd: &BigRational) -> Option<(u32, f64)> {
    let epoch_jdn = week_epoch_julian_day_number(scale)?;
    let days = jd - (rat_int(i128::from(epoch_jdn)) - half_rational());
    let floored = days.floor();
    let whole_days = floored.to_integer().to_i64()?;
    let mut week = whole_days.div_euclid(7);
    let tow_exact =
        rat_int(i128::from(whole_days.rem_euclid(7) * 86_400)) + (days - floored) * rat_int(86_400);
    let mut tow = nearest_of(&tow_exact);
    if tow >= 604_800.0 {
        week += 1;
        tow = 0.0;
    }
    Some((u32::try_from(week).ok()?, tow))
}

fn expected_from_week_tow(scale: TimeScale, week: u32, tow_s: f64) -> Option<JulianDateSplit> {
    let epoch_jdn = week_epoch_julian_day_number(scale)?;
    let days = (rat_int(i128::from(week) * 604_800) + exact_of(tow_s)) / rat_int(86_400);
    let (whole, fraction) = floor_and_nearest(&days);
    if whole.is_negative() || &whole / BigInt::from(7) > BigInt::from(u32::MAX) {
        return None;
    }
    let whole = whole.to_i64()?;
    Some(JulianDateSplit {
        jd_whole: (epoch_jdn + whole) as f64 - 0.5,
        fraction,
    })
}

/// Calendar fields of an exact Julian date in a continuous scale.
fn expected_calendar(jd: &BigRational) -> Option<CalendarFields> {
    let shifted = jd + half_rational();
    let floored = shifted.floor();
    let mut jdn = floored.to_integer().to_i64()?;
    let second_of_day = (&shifted - &floored) * rat_int(86_400);
    let whole = second_of_day.floor().to_integer().to_i64()?;
    let (mut hour, mut minute) = (whole / 3_600, (whole % 3_600) / 60);
    let mut second = nearest_of(&(second_of_day - rat_int(i128::from(hour * 3_600 + minute * 60))));
    if second >= 60.0 {
        second = 0.0;
        minute += 1;
        if minute == 60 {
            minute = 0;
            hour += 1;
            if hour == 24 {
                hour = 0;
                jdn += 1;
            }
        }
    }
    if !(MIN_CIVIL_JDN..=MAX_CIVIL_JDN).contains(&jdn) {
        return None;
    }
    let (year, month, day) = civil_from_julian_day_number(jdn);
    Some((
        year as i32,
        month as u8,
        day as u8,
        hour as u8,
        minute as u8,
        second.to_bits(),
    ))
}

fn calendar_fields(cal: CalendarDateTime) -> CalendarFields {
    (
        cal.year,
        cal.month,
        cal.day,
        cal.hour,
        cal.minute,
        cal.second.to_bits(),
    )
}

fn split_key(result: &Result<JulianDateSplit, TimeConversionError>) -> BitsResult {
    match result {
        Ok(s) => Ok((s.jd_whole.to_bits(), s.fraction.to_bits())),
        Err(e) => Err(std::mem::discriminant(e)),
    }
}

fn split_bits_of(inst: Instant) -> (u64, u64) {
    match inst.repr {
        InstantRepr::JulianDate(s) => (s.jd_whole.to_bits(), s.fraction.to_bits()),
        InstantRepr::Nanos(n) => panic!("expected a split Julian date, got {n} ns"),
    }
}

fn instant_split_key(result: &Result<Instant, TimeConversionError>) -> BitsResult {
    match result {
        Ok(inst) => Ok(split_bits_of(*inst)),
        Err(e) => Err(std::mem::discriminant(e)),
    }
}

fn mjd_key(result: &Result<ModifiedJulianDateSplit, TimeConversionError>) -> BitsResult {
    match result {
        Ok(m) => Ok((m.mjd_whole.to_bits(), m.fraction.to_bits())),
        Err(e) => Err(std::mem::discriminant(e)),
    }
}

fn expect_split(
    ctx: &str,
    got: &Result<JulianDateSplit, TimeConversionError>,
    want: Option<JulianDateSplit>,
) {
    match (got, want) {
        (Ok(g), Some(w)) => assert_split_bits(*g, w, ctx),
        (Err(TimeConversionError::OutOfRange { .. }), None) => {}
        (g, w) => panic!("{ctx}: got {g:?}, exact rational gives {w:?}"),
    }
}

fn expect_mjd(
    ctx: &str,
    got: &Result<ModifiedJulianDateSplit, TimeConversionError>,
    want: Option<(f64, f64)>,
) {
    match (got, want) {
        (Ok(m), Some((whole, fraction))) => assert_eq!(
            (m.mjd_whole.to_bits(), m.fraction.to_bits()),
            (whole.to_bits(), fraction.to_bits()),
            "{ctx}"
        ),
        (Err(TimeConversionError::OutOfRange { .. }), None) => {}
        (g, w) => panic!("{ctx}: got {g:?}, exact rational gives {w:?}"),
    }
}

/// Every split-taking conversion and extractor on one `(jd_whole, fraction)`.
fn check_split_conversions(w: f64, f: f64) {
    let ctx = format!(
        "split ({w:e}, {f:e}) bits ({:#x}, {:#x})",
        w.to_bits(),
        f.to_bits()
    );
    let split = JulianDateSplit {
        jd_whole: w,
        fraction: f,
    };
    let jd = exact_of(w) + exact_of(f);
    let tt = Instant::from_julian_date(TimeScale::Tt, split);

    // Two-part Julian dates and the functions that compute the same split.
    let normalized = normalize_julian_date_split(w, f);
    expect_split(
        &format!("{ctx}: normalize_julian_date_split"),
        &normalized,
        expected_normalized(w, f),
    );
    let key = split_key(&normalized);
    assert_eq!(split_key(&JulianDateSplit::normalized(w, f)), key, "{ctx}");
    assert_eq!(split_key(&instant_to_julian_date_split(tt)), key, "{ctx}");
    assert_eq!(split_key(&tt.to_julian_date_split()), key, "{ctx}");
    assert_eq!(
        instant_split_key(&instant_from_julian_date_split(TimeScale::Tt, w, f)),
        key,
        "{ctx}"
    );
    assert_eq!(
        instant_split_key(&Instant::from_normalized_julian_date(TimeScale::Tt, w, f)),
        key,
        "{ctx}"
    );

    // Modified Julian Dates of the split.
    let mjd = mjd_split_from_julian_date_split(TimeScale::Tt, w, f);
    expect_mjd(
        &format!("{ctx}: mjd_split_from_julian_date_split"),
        &mjd,
        expected_mjd(&jd),
    );
    let mjd_k = mjd_key(&mjd);
    assert_eq!(
        mjd_key(&ModifiedJulianDateSplit::from_julian_date_split(
            TimeScale::Tt,
            w,
            f
        )),
        mjd_k,
        "{ctx}"
    );
    assert_eq!(
        mjd_key(&instant_to_mjd_split(tt)),
        mjd_k,
        "{ctx}: instant_to_mjd_split"
    );
    if let Ok(existing) = ModifiedJulianDateSplit::from_instant(tt) {
        assert_eq!(
            Ok((existing.mjd_whole.to_bits(), existing.fraction.to_bits())),
            mjd_k,
            "{ctx}: ModifiedJulianDateSplit::from_instant"
        );
    }

    // The same two numbers read as an MJD.
    let from_mjd = instant_from_mjd_split(TimeScale::Tt, w, f);
    match (&from_mjd, half_grid_split(&(&jd + mjd_epoch_rational()))) {
        (Ok(inst), Some(want)) => assert_eq!(
            split_bits_of(*inst),
            (want.jd_whole.to_bits(), want.fraction.to_bits()),
            "{ctx}: instant_from_mjd_split"
        ),
        (Err(TimeConversionError::OutOfRange { .. }), None) => {}
        (g, want) => panic!("{ctx}: instant_from_mjd_split {g:?} vs {want:?}"),
    }
    let from_mjd_key = instant_split_key(&from_mjd);
    let raw_mjd = ModifiedJulianDateSplit {
        scale: TimeScale::Tt,
        mjd_whole: w,
        fraction: f,
    };
    assert_eq!(
        split_key(&julian_date_split_from_mjd_split(raw_mjd)),
        from_mjd_key,
        "{ctx}"
    );
    assert_eq!(
        split_key(&raw_mjd.to_julian_date_split()),
        from_mjd_key,
        "{ctx}"
    );
    assert_eq!(
        instant_split_key(&Instant::from_normalized_mjd_split(TimeScale::Tt, w, f)),
        from_mjd_key,
        "{ctx}"
    );
    let normalized_mjd = normalize_mjd_split(TimeScale::Tt, w, f);
    expect_mjd(
        &format!("{ctx}: normalize_mjd_split"),
        &normalized_mjd,
        expected_mjd_from_mjd_value(&jd),
    );
    assert_eq!(
        mjd_key(&raw_mjd.normalized()),
        mjd_key(&normalized_mjd),
        "{ctx}"
    );
    if let Ok(n) = normalized_mjd {
        if let Ok(composed) = julian_date_split_from_mjd_split(n) {
            assert_eq!(split_key(&Ok(composed)), from_mjd_key, "{ctx}: composed");
        }
        if from_mjd.is_ok() {
            if let Ok(existing) = Instant::from_mjd_split(n) {
                assert_eq!(
                    Ok(split_bits_of(existing)),
                    from_mjd_key,
                    "{ctx}: Instant::from_mjd_split"
                );
            }
        }
    }

    // J2000 seconds and whole units (TT has no leap labels).
    let j2000 = instant_to_j2000_seconds(tt);
    let want_j2000 = expected_j2000_seconds(split);
    match j2000 {
        Ok(v) => assert_eq!(
            v.to_bits(),
            want_j2000.to_bits(),
            "{ctx}: instant_to_j2000_seconds"
        ),
        Err(e) => panic!("{ctx}: instant_to_j2000_seconds {e:?}"),
    }
    assert_eq!(
        tt.to_j2000_seconds().map(f64::to_bits),
        j2000.map(f64::to_bits),
        "{ctx}"
    );
    let whole_s = instant_to_whole_j2000_seconds(tt);
    let unix_s = instant_to_unix_seconds(tt);
    let unix_us = instant_to_unix_microseconds(tt);
    let unix_ns = instant_to_unix_nanoseconds(tt);
    for (label, got, units_per_day, offset, i64_target) in [
        (
            "instant_to_whole_j2000_seconds",
            whole_s.map(i128::from),
            86_400_i128,
            0_i128,
            true,
        ),
        (
            "instant_to_unix_seconds",
            unix_s.map(i128::from),
            86_400,
            i128::from(J2000_UNIX_SECONDS),
            true,
        ),
        (
            "instant_to_unix_microseconds",
            unix_us.map(i128::from),
            MICROSECONDS_PER_DAY,
            J2000_UNIX_MICROSECONDS,
            true,
        ),
        (
            "instant_to_unix_nanoseconds",
            unix_ns,
            NANOS_PER_DAY,
            J2000_UNIX_NANOS,
            false,
        ),
    ] {
        let want = whole_unit_reading(split, units_per_day).map(|u| u + BigInt::from(offset));
        match (got, want) {
            (Ok(v), Some(u)) => assert_eq!(BigInt::from(v), u, "{ctx}: {label}"),
            (Err(TimeConversionError::NotWholeUnit { .. }), None) => {}
            (Err(TimeConversionError::OutOfRange { .. }), Some(u)) => {
                let fits = if i64_target {
                    u.to_i64().is_some()
                } else {
                    u.to_i128().is_some()
                };
                assert!(!fits, "{ctx}: {label} refused {u}");
            }
            (g, w) => panic!("{ctx}: {label} {g:?} vs {w:?}"),
        }
    }
    if let (Ok(s), Ok(us)) = (unix_s, unix_us) {
        assert_eq!(i128::from(s) * 1_000_000, i128::from(us), "{ctx}");
    }
    if let (Ok(s), Ok(ns)) = (unix_s, unix_ns) {
        assert_eq!(i128::from(s) * 1_000_000_000, ns, "{ctx}");
    }
    if let (Ok(s), Ok(j)) = (unix_s, whole_s) {
        assert_eq!(s - J2000_UNIX_SECONDS, j, "{ctx}");
    }
    if let Ok(j) = whole_s {
        assert_eq!(want_j2000.to_bits(), (j as f64).to_bits(), "{ctx}");
    }
    let utc = Instant::from_julian_date(TimeScale::Utc, split);
    assert_eq!(
        instant_to_utc_unix_seconds(utc),
        instant_to_unix_seconds(utc),
        "{ctx}"
    );
    assert_eq!(
        instant_to_utc_unix_microseconds(utc),
        instant_to_unix_microseconds(utc),
        "{ctx}"
    );
    assert_eq!(
        instant_to_utc_unix_nanoseconds(utc),
        instant_to_unix_nanoseconds(utc),
        "{ctx}"
    );

    // GNSS week and seconds of week.
    let reading = tick_reading(split);
    for scale in [TimeScale::Gpst, TimeScale::Bdt] {
        let inst = Instant::from_julian_date(scale, split);
        let got = instant_to_gnss_week_tow(inst);
        match (&got, expected_week_tow(scale, &reading)) {
            (Ok(wt), Some((week, tow))) => assert_eq!(
                (wt.week, wt.tow_s.to_bits()),
                (week, tow.to_bits()),
                "{ctx}: {scale:?} week/TOW"
            ),
            (Err(TimeConversionError::OutOfRange { .. }), None) => {}
            (g, want) => panic!("{ctx}: {scale:?} week/TOW {g:?} vs {want:?}"),
        }
        let key = got.map(|wt| (wt.week, wt.tow_s.to_bits()));
        assert_eq!(
            GnssWeekTow::from_instant(inst).map(|wt| (wt.week, wt.tow_s.to_bits())),
            key,
            "{ctx}"
        );
        let specific = if scale == TimeScale::Gpst {
            instant_to_gps_week_tow(inst)
        } else {
            instant_to_beidou_week_tow(inst)
        };
        assert_eq!(specific.map(|(wk, t)| (wk, t.to_bits())), key, "{ctx}");
    }
    assert_eq!(
        instant_to_galileo_week_tow(Instant::from_julian_date(TimeScale::Gst, split))
            .map(|(wk, t)| (wk, t.to_bits())),
        instant_to_gps_week_tow(Instant::from_julian_date(TimeScale::Gpst, split))
            .map(|(wk, t)| (wk, t.to_bits())),
        "{ctx}"
    );

    // Calendar fields in a continuous scale.
    let cal = instant_to_calendar(tt);
    match (&cal, expected_calendar(&reading)) {
        (Ok(c), Some(want)) => assert_eq!(calendar_fields(*c), want, "{ctx}: instant_to_calendar"),
        (Err(TimeConversionError::OutOfRange { .. }), None) => {}
        (g, want) => panic!("{ctx}: instant_to_calendar {g:?} vs {want:?}"),
    }
    let cal_key = cal.map(calendar_fields);
    assert_eq!(
        CalendarDateTime::from_instant(tt).map(calendar_fields),
        cal_key,
        "{ctx}"
    );
    assert_eq!(tt.to_calendar().map(calendar_fields), cal_key, "{ctx}");
}

/// Every extractor on one nanosecond instant.
fn check_nanos_conversions(nanos: i128) {
    let ctx = format!("nanos {nanos}");
    let jd = rat_int(i128::from(J2000_JULIAN_DAY_NUMBER))
        + BigRational::new(BigInt::from(nanos), BigInt::from(NANOS_PER_DAY));
    let tt = Instant::from_nanos(TimeScale::Tt, nanos);
    assert_eq!(
        instant_from_unix_nanoseconds(TimeScale::Tt, nanos + J2000_UNIX_NANOS).unwrap(),
        tt,
        "{ctx}"
    );
    expect_split(
        &format!("{ctx}: instant_to_julian_date_split"),
        &instant_to_julian_date_split(tt),
        half_grid_split(&jd),
    );
    expect_mjd(
        &format!("{ctx}: instant_to_mjd_split"),
        &instant_to_mjd_split(tt),
        expected_mjd(&jd),
    );
    assert_eq!(
        instant_to_j2000_seconds(tt).unwrap().to_bits(),
        nearest_of(&BigRational::new(
            BigInt::from(nanos),
            BigInt::from(NANOS_PER_SECOND)
        ))
        .to_bits(),
        "{ctx}"
    );
    let unix_ns = nanos + J2000_UNIX_NANOS;
    for (label, got, unit) in [
        (
            "seconds",
            instant_to_unix_seconds(tt).map(i128::from),
            NANOS_PER_SECOND,
        ),
        (
            "microseconds",
            instant_to_unix_microseconds(tt).map(i128::from),
            NANOS_PER_MICROSECOND,
        ),
        ("nanoseconds", instant_to_unix_nanoseconds(tt), 1),
    ] {
        if unix_ns % unit == 0 {
            assert_eq!(got, Ok(unix_ns / unit), "{ctx}: {label}");
        } else {
            assert!(
                matches!(got, Err(TimeConversionError::NotWholeUnit { .. })),
                "{ctx}: {label} {got:?}"
            );
        }
    }
    match (instant_to_calendar(tt), expected_calendar(&jd)) {
        (Ok(c), Some(want)) => assert_eq!(calendar_fields(c), want, "{ctx}: calendar"),
        (Err(TimeConversionError::OutOfRange { .. }), None) => {}
        (g, want) => panic!("{ctx}: calendar {g:?} vs {want:?}"),
    }
    let gps = Instant::from_nanos(TimeScale::Gpst, nanos);
    match (
        instant_to_gnss_week_tow(gps),
        expected_week_tow(TimeScale::Gpst, &jd),
    ) {
        (Ok(wt), Some((week, tow))) => assert_eq!(
            (wt.week, wt.tow_s.to_bits()),
            (week, tow.to_bits()),
            "{ctx}: week/TOW"
        ),
        (Err(TimeConversionError::OutOfRange { .. }), None) => {}
        (g, want) => panic!("{ctx}: week/TOW {g:?} vs {want:?}"),
    }
}

/// `instant_from_calendar` in a continuous scale: the shortest decimal
/// reading of `second`, one nearest `f64` day fraction, a whole-day carry.
fn check_calendar_forward(scale: TimeScale, date: (i32, u8, u8), clock: (u8, u8), second: f64) {
    let (year, month, day) = date;
    let (hour, minute) = clock;
    let ctx = format!("{scale:?} {year}-{month}-{day} {hour}:{minute}:{second}");
    let got = instant_from_calendar(scale, year, month, day, hour, minute, second).unwrap();
    let text = format!("{second}");
    let decimal = match text.split_once('.') {
        Some((int, frac)) => {
            rat_int(int.parse::<i128>().unwrap())
                + BigRational::new(
                    frac.parse::<BigInt>().unwrap(),
                    num_traits::pow(BigInt::from(10), frac.len()),
                )
        }
        None => rat_int(text.parse::<i128>().unwrap()),
    };
    let jdn = julian_day_number(year, i32::from(month), i32::from(day));
    let day_fraction =
        (rat_int(i128::from(hour) * 3_600 + i128::from(minute) * 60) + decimal) / rat_int(86_400);
    let mut fraction = nearest_of(&day_fraction);
    let mut jd_whole = jdn as f64 - 0.5;
    let carried = fraction >= 1.0;
    if carried {
        jd_whole += 1.0;
        fraction = 0.0;
    }
    assert_instant_bits(
        got,
        Instant::from_julian_date(scale, JulianDateSplit { jd_whole, fraction }),
        &ctx,
    );
    assert_instant_bits(
        CalendarDateTime::new(scale, year, month, day, hour, minute, second)
            .unwrap()
            .to_instant()
            .unwrap(),
        got,
        &ctx,
    );
    assert_instant_bits(
        Instant::from_calendar(scale, year, month, day, hour, minute, second).unwrap(),
        got,
        &ctx,
    );
    if !carried
        && text
            .split_once('.')
            .is_none_or(|(_, frac)| frac.len() <= 10)
    {
        assert_eq!(
            calendar_fields(instant_to_calendar(got).unwrap()),
            (year, month, day, hour, minute, second.to_bits()),
            "{ctx}: calendar fields back"
        );
    }
}

#[test]
fn every_public_conversion_matches_exact_rationals_and_its_pairs() {
    let mut rng = SplitMix64(0x0123_4567_89AB_CDEF);
    let two50 = (1_i64 << 50) as f64;

    // Anchors: the canonical `*.5` and `*.0` epochs and both ends of the
    // 2^50-day range (with the 2_400_000.5 MJD offset on either side), each
    // with its `next_up`, `next_down` and a quarter-day offset.
    let base_anchors = [
        2_451_545.0,
        2_451_544.5,
        2_400_000.5,
        2_400_001.0,
        2_444_244.5,
        2_453_736.5,
        2_440_587.5,
        2_436_934.5,
        2_441_317.5,
        2_457_754.5,
        0.0,
        0.5,
        -0.5,
        -1.0,
        1_721_059.5,
        5_373_484.5,
        5_373_485.5,
        two50,
        two50 - 0.5,
        -two50,
        -two50 + 0.5,
        two50 + 1.0,
        two50 + 2_400_000.5,
        two50 + 2_400_001.5,
        two50 - 2_400_000.5,
        -two50 + 2_400_000.5,
        -two50 - 2_400_000.5,
    ];
    let mut anchors = Vec::new();
    for a in base_anchors {
        anchors.extend([a, a.next_up(), a.next_down(), a + 0.25]);
    }
    for _ in 0..12 {
        let day = rng.below(20_000_000) as f64 - 10_000_000.0;
        anchors.extend([day, day + 0.5, day + rng.unit()]);
    }

    // Fractions: both zeros, the smallest subnormal, sub-picosecond residuals,
    // `next_up` and `next_down` around 0, 0.5 and 1, carries past one day,
    // and second and hour boundaries.
    let fixed_fractions = [
        0.0,
        -0.0,
        f64::from_bits(1),
        1.0e-20,
        -1.0e-20,
        libm::scalbn(1.0, -54),
        -libm::scalbn(1.0, -54),
        0.5,
        0.5_f64.next_down(),
        0.5_f64.next_up(),
        -0.5,
        -(0.5_f64.next_down()),
        0.25,
        0.75,
        0.125,
        1.0_f64.next_down(),
        1.0,
        -1.0,
        -(1.0_f64.next_down()),
        1.5,
        -1.5,
        2.0,
        1.0e6,
        -1.0e6,
        1.0 / 86_400.0,
        -1.0 / 86_400.0,
        43_199.9 / 86_400.0,
        86_399.0 / 86_400.0,
        86_399.999_999 / 86_400.0,
        10_800.0 / 86_400.0,
    ];
    let mut drawn_fractions = Vec::new();
    for _ in 0..16 {
        let second = nearest_ratio(i128::from(rng.below(86_400)), 86_400);
        drawn_fractions.extend([second, second.next_up(), second.next_down(), -second]);
        drawn_fractions.push(nearest_ratio(
            i128::from(rng.below(86_400_000_000)),
            86_400_000_000,
        ));
        drawn_fractions.push(nearest_ratio(
            i128::from(rng.below(TENTH_NS_PER_DAY as u64)),
            TENTH_NS_PER_DAY as u128,
        ));
        drawn_fractions.push(rng.unit());
        drawn_fractions.push(2.0 * rng.unit() - 1.0);
    }

    let mut cases = Vec::new();
    for &w in &anchors {
        for &f in &fixed_fractions {
            cases.push((w, f));
        }
    }
    for &w in &base_anchors {
        for &f in &drawn_fractions {
            cases.push((w, f));
        }
    }
    for _ in 0..1_000 {
        let w = (rng.below(40_000_000) as f64 - 20_000_000.0) * 0.5;
        let f = (2.0 * rng.unit() - 1.0) * libm::scalbn(1.0, -(rng.below(60) as i32));
        cases.push((w, f));
    }
    for (w, f) in cases {
        check_split_conversions(w, f);
    }

    // Nanosecond instants: second, day and week-epoch boundaries, both signs.
    let gps_epoch_ns = -GPS_EPOCH_TO_J2000_S * NANOS_PER_SECOND;
    let bdt_epoch_ns = J2000_TO_BDT_EPOCH_S * NANOS_PER_SECOND;
    let mut nanos_cases = vec![
        0,
        1,
        -1,
        NANOS_PER_SECOND,
        -NANOS_PER_SECOND,
        NANOS_PER_HALF_DAY,
        -NANOS_PER_HALF_DAY,
        NANOS_PER_HALF_DAY - 1,
        -NANOS_PER_HALF_DAY - 1,
        gps_epoch_ns,
        gps_epoch_ns - 1,
        bdt_epoch_ns,
        bdt_epoch_ns - 1,
    ];
    for _ in 0..2_000 {
        let magnitude = i128::from(rng.next_u64() >> rng.below(64));
        nanos_cases.push(if rng.below(2) == 0 {
            magnitude
        } else {
            -magnitude
        });
    }
    for nanos in nanos_cases {
        check_nanos_conversions(nanos);
    }

    // Binary64 J2000 seconds: whole, dyadic and decimal seconds, both signs,
    // `next_up` and `next_down`, the tiny-exponent shortcut and both range ends.
    let max_ok_s = (MAX_EXACT_DAYS - J2000_JULIAN_DAY_NUMBER) as f64 * SECONDS_PER_DAY;
    let min_ok_s = (-MAX_EXACT_DAYS - J2000_JULIAN_DAY_NUMBER) as f64 * SECONDS_PER_DAY + 43_200.0;
    let mut seconds_cases = vec![
        0.0,
        -0.0,
        f64::from_bits(1),
        -f64::from_bits(1),
        libm::scalbn(1.0, -58),
        -libm::scalbn(1.0, -110),
        0.1,
        -0.1,
        43_200.0,
        -43_200.0,
        43_200.0_f64.next_down(),
        -(43_200.0_f64.next_up()),
        86_400.0 + libm::scalbn(1.0, -35),
        max_ok_s,
        max_ok_s.next_up(),
        max_ok_s + 43_200.0,
        min_ok_s,
        min_ok_s.next_down(),
        min_ok_s.next_up(),
    ];
    for _ in 0..2_000 {
        let span = libm::scalbn(1.0, rng.below(70) as i32);
        seconds_cases.push((2.0 * rng.unit() - 1.0) * span);
        seconds_cases.push(rng.below(1 << 40) as f64 - libm::scalbn(1.0, 39));
        let digits = rng.below(10) as u32;
        seconds_cases.push(nearest_ratio(
            i128::from(rng.below(1 << 50)) - (1 << 49),
            u128::from(10_u64.pow(digits)),
        ));
    }
    for s in seconds_cases {
        let ctx = format!("j2000_s {s:e} bits {:#x}", s.to_bits());
        let got = split_julian_date_from_binary_j2000_seconds(s);
        let jd = rat_int(i128::from(J2000_JULIAN_DAY_NUMBER)) + exact_of(s) / rat_int(86_400);
        expect_split(&ctx, &got, half_grid_split(&jd));
        let key = split_key(&got);
        assert_eq!(
            split_key(&JulianDateSplit::from_binary_j2000_seconds(s)),
            key,
            "{ctx}"
        );
        assert_eq!(
            instant_split_key(&instant_from_j2000_seconds(TimeScale::Gpst, s)),
            key,
            "{ctx}"
        );
        assert_eq!(
            instant_split_key(&Instant::from_j2000_seconds(TimeScale::Gpst, s)),
            key,
            "{ctx}"
        );
        if s.fract() == 0.0 {
            if let Ok(split) = got {
                let inst = Instant::from_julian_date(TimeScale::Gpst, split);
                assert_eq!(
                    instant_to_j2000_seconds(inst).unwrap().to_bits(),
                    (s + 0.0).to_bits(),
                    "{ctx}"
                );
                if s.abs() < 9.0e18 {
                    assert_eq!(
                        instant_to_whole_j2000_seconds(inst).unwrap() as f64,
                        s,
                        "{ctx}"
                    );
                }
            }
        }
    }

    // GNSS week and TOW into an instant: carries and borrows, sub-picosecond
    // negatives and the `u32::MAX` week end.
    let mut week_cases: Vec<(u32, f64)> = vec![
        (0, 0.0),
        (0, -0.0),
        (0, -1.0e-15),
        (0, -1.0e-9),
        (0, 604_800.0),
        (0, 604_800.0_f64.next_down()),
        (1, -604_800.0),
        (1, -(604_800.0_f64.next_down())),
        (2_000, 1.0e-20),
        (2_000, -1.0e-20),
        (u32::MAX, 0.0),
        (u32::MAX, 604_799.999),
        (u32::MAX, 604_800.0),
        (u32::MAX - 1, 1.0e6),
        (5, 1.0e12),
        (5, -1.0e12),
    ];
    for _ in 0..1_000 {
        let week = rng.below(5_000) as u32;
        week_cases.push((week, (2.0 * rng.unit() - 1.0) * 1.3e6));
        week_cases.push((
            week,
            nearest_ratio(i128::from(rng.below(6_048_000_000)), 10_000),
        ));
    }
    for (week, tow_s) in week_cases {
        for scale in [TimeScale::Gpst, TimeScale::Bdt] {
            let ctx = format!("{scale:?} week {week} tow {tow_s:e}");
            let week_tow = GnssWeekTow {
                system: scale,
                week,
                tow_s,
            };
            let got = instant_from_gnss_week_tow(week_tow);
            match (&got, expected_from_week_tow(scale, week, tow_s)) {
                (Ok(inst), Some(want)) => assert_eq!(
                    split_bits_of(*inst),
                    (want.jd_whole.to_bits(), want.fraction.to_bits()),
                    "{ctx}"
                ),
                (Err(TimeConversionError::OutOfRange { .. }), None) => {}
                (g, want) => panic!("{ctx}: {g:?} vs {want:?}"),
            }
            let key = instant_split_key(&got);
            assert_eq!(instant_split_key(&week_tow.to_instant()), key, "{ctx}");
            assert_eq!(
                instant_split_key(&Instant::from_gnss_week_tow(week_tow)),
                key,
                "{ctx}"
            );
            let specific = if scale == TimeScale::Gpst {
                instant_from_gps_week_tow(week, tow_s)
            } else {
                instant_from_beidou_week_tow(week, tow_s)
            };
            assert_eq!(instant_split_key(&specific), key, "{ctx}");
        }
    }

    // Calendar fields in continuous scales: random dates with seconds of up
    // to ten decimal digits, and the last binary64 seconds of a minute.
    for _ in 0..2_000 {
        let year = rng.below(10_000) as i32;
        let month = rng.below(12) as u8 + 1;
        let max_day = days_in_month(i64::from(year), i64::from(month)) as u64;
        let day = (rng.below(max_day) + 1) as u8;
        let hour = rng.below(24) as u8;
        let minute = rng.below(60) as u8;
        let per_second = 10_u64.pow(rng.below(11) as u32);
        let second = nearest_ratio(
            i128::from(rng.below(60 * per_second)),
            u128::from(per_second),
        );
        let scale = if rng.below(2) == 0 {
            TimeScale::Tt
        } else {
            TimeScale::Gpst
        };
        check_calendar_forward(scale, (year, month, day), (hour, minute), second);
    }
    for second in [
        0.0,
        59.999_999_999_9,
        60.0_f64.next_down().next_down(),
        60.0_f64.next_down(),
    ] {
        check_calendar_forward(TimeScale::Tt, (1999, 12, 31), (23, 59), second);
        check_calendar_forward(TimeScale::Gpst, (2016, 12, 31), (23, 59), second);
        check_calendar_forward(TimeScale::Tt, (9999, 12, 30), (23, 59), second);
    }

    // UTC Unix counts into every atomic scale around every post-1972 leap
    // second (before, at and after midnight, and inside the inserted second).
    let leaps = embedded_leap_seconds();
    let first_post_1972_ns =
        (i128::from(leaps[0].mjd) - i128::from(UNIX_EPOCH_MJD)) * NANOS_PER_DAY;
    for scale in ATOMIC_SCALES {
        let scale_minus_tai_ns: i128 = match scale {
            TimeScale::Tai => 0,
            TimeScale::Tt => 32_184_000_000,
            TimeScale::Bdt => -33_000_000_000,
            _ => -19_000_000_000,
        };
        for (i, entry) in leaps.iter().enumerate() {
            let midnight = (i128::from(entry.mjd) - i128::from(UNIX_EPOCH_MJD)) * NANOS_PER_DAY;
            for offset in [
                -1_000_000_001_i128,
                -1_000_000_000,
                -1_000,
                -1,
                0,
                1,
                1_000,
                999_999_999,
                1_000_000_000,
            ] {
                let utc_ns = midnight + offset;
                if utc_ns < first_post_1972_ns {
                    continue;
                }
                let ctx = format!("{scale:?} utc_ns {utc_ns}");
                let utc_mjd = utc_ns.div_euclid(NANOS_PER_DAY) + i128::from(UNIX_EPOCH_MJD);
                let tai_utc = leaps
                    .iter()
                    .rev()
                    .find(|e| i128::from(e.mjd) <= utc_mjd)
                    .unwrap()
                    .tai_utc as i128;
                let j2000_ns =
                    utc_ns - J2000_UNIX_NANOS + tai_utc * NANOS_PER_SECOND + scale_minus_tai_ns;
                let inst = utc_unix_nanoseconds_to_instant(scale, utc_ns).unwrap();
                assert_eq!(inst, Instant::from_nanos(scale, j2000_ns), "{ctx}");
                assert_eq!(instant_to_utc_unix_nanoseconds(inst), Ok(utc_ns), "{ctx}");
                let as_split =
                    Instant::from_julian_date(scale, instant_to_julian_date_split(inst).unwrap());
                assert_eq!(
                    instant_to_utc_unix_nanoseconds(as_split),
                    Ok(utc_ns),
                    "{ctx}: split"
                );
                if utc_ns % NANOS_PER_MICROSECOND == 0 {
                    let us = i64::try_from(utc_ns / NANOS_PER_MICROSECOND).unwrap();
                    assert_eq!(
                        utc_unix_microseconds_to_instant(scale, us),
                        Ok(inst),
                        "{ctx}"
                    );
                    assert_eq!(instant_to_utc_unix_microseconds(inst), Ok(us), "{ctx}");
                    assert_eq!(
                        instant_to_utc_unix_microseconds(as_split),
                        Ok(us),
                        "{ctx}: split"
                    );
                }
                if utc_ns % NANOS_PER_SECOND == 0 {
                    let s = i64::try_from(utc_ns / NANOS_PER_SECOND).unwrap();
                    assert_eq!(utc_unix_seconds_to_instant(scale, s), Ok(inst), "{ctx}");
                    assert_eq!(instant_to_utc_unix_seconds(inst), Ok(s), "{ctx}");
                    assert_eq!(instant_to_utc_unix_seconds(as_split), Ok(s), "{ctx}: split");
                }
            }
            if i > 0 {
                let leap_start = midnight - J2000_UNIX_NANOS
                    + (entry.tai_utc as i128 - 1) * NANOS_PER_SECOND
                    + scale_minus_tai_ns;
                for inside in [0_i128, 1, 500_000_000, 999_999_999] {
                    let got = instant_to_utc_unix_nanoseconds(Instant::from_nanos(
                        scale,
                        leap_start + inside,
                    ));
                    assert!(
                        matches!(got, Err(TimeConversionError::InvalidLeapSecond { .. })),
                        "{scale:?} leap entry {i} +{inside} ns: {got:?}"
                    );
                }
            }
        }

        // The rubber-second era: segment starts, both negative steps and the
        // table start, against the exact piecewise-linear TAI - UTC.
        for (y, m, d) in [
            (1960, 1, 1),
            (1961, 1, 1),
            (1961, 8, 1),
            (1962, 1, 1),
            (1963, 11, 1),
            (1964, 1, 1),
            (1964, 4, 1),
            (1964, 9, 1),
            (1965, 1, 1),
            (1965, 3, 1),
            (1965, 7, 1),
            (1965, 9, 1),
            (1966, 1, 1),
            (1968, 2, 1),
            (1971, 12, 31),
        ] {
            let midnight = i128::from(julian_day_number(y, m, d) - UNIX_EPOCH_JDN) * NANOS_PER_DAY;
            for offset in [
                -100_000_001_i128,
                -100_000_000,
                -50_000_001,
                -50_000_000,
                -1_000_000_000,
                -1,
                0,
                1,
                1_000,
                1_000_000_000,
                43_200_000_000_000,
            ] {
                let utc_ns = midnight + offset;
                let ctx = format!("{scale:?} utc_ns {utc_ns}");
                let got = utc_unix_nanoseconds_to_instant(scale, utc_ns);
                if utc_ns < UTC_TABLE_START_UNIX_NANOS {
                    assert!(
                        matches!(got, Err(TimeConversionError::BeforeLeapSecondTable { .. })),
                        "{ctx}: {got:?}"
                    );
                    continue;
                }
                if pre_1972_skipped_window(utc_ns).is_some() {
                    assert!(
                        matches!(got, Err(TimeConversionError::InvalidLeapSecond { .. })),
                        "{ctx}: {got:?}"
                    );
                    continue;
                }
                let utc_mjd = utc_ns.div_euclid(NANOS_PER_DAY) + i128::from(UNIX_EPOCH_MJD);
                let fd = BigRational::new(
                    BigInt::from(utc_ns.rem_euclid(NANOS_PER_DAY)),
                    BigInt::from(NANOS_PER_DAY),
                );
                let tai_minus_utc =
                    rubber_second_tai_minus_utc_rational(utc_mjd as i32, &fd).unwrap();
                let offset_days = (tai_minus_utc
                    + BigRational::new(
                        BigInt::from(scale_minus_tai_ns),
                        BigInt::from(NANOS_PER_SECOND),
                    ))
                    / rat_int(86_400);
                let mjd = rat_int(utc_mjd) + fd + offset_days;
                let want = half_grid_split(&(mjd + mjd_epoch_rational())).unwrap();
                let inst = got.unwrap();
                assert_instant_bits(inst, Instant::from_julian_date(scale, want), &ctx);
                assert_eq!(instant_to_utc_unix_nanoseconds(inst), Ok(utc_ns), "{ctx}");
                if utc_ns % NANOS_PER_MICROSECOND == 0 {
                    let us = i64::try_from(utc_ns / NANOS_PER_MICROSECOND).unwrap();
                    assert_instant_bits(
                        utc_unix_microseconds_to_instant(scale, us).unwrap(),
                        inst,
                        &ctx,
                    );
                    assert_eq!(instant_to_utc_unix_microseconds(inst), Ok(us), "{ctx}");
                }
            }
        }
    }

    // TDB, TCG and TCB through the UTC Unix path are the TimeScales values.
    for us in [
        i64::try_from(UTC_TABLE_START_UNIX_SECONDS * 1_000_000).unwrap(),
        0,
        946_728_000_000_000,
        1_483_228_799_000_000,
        1_483_228_800_000_000,
        1_592_999_950_654_321,
        4_102_444_800_123_456,
    ] {
        let ts = TimeScales::from_utc_unix_microseconds(us).unwrap();
        for (scale, want) in [
            (TimeScale::Tdb, ts.tdb_instant()),
            (TimeScale::Tcg, ts.tcg_instant()),
            (TimeScale::Tcb, ts.tcb_instant()),
        ] {
            assert_instant_bits(
                utc_unix_microseconds_to_instant(scale, us).unwrap(),
                want.unwrap(),
                &format!("{scale:?} us {us}"),
            );
        }
        for (got, fraction) in [
            (ts.tt_julian_date_split(), ts.tt_fraction),
            (ts.ut1_julian_date_split(), ts.ut1_fraction),
            (ts.tdb_julian_date_split(), ts.tdb_fraction),
            (ts.tcg_julian_date_split(), ts.tcg_fraction()),
            (ts.tcb_julian_date_split(), ts.tcb_fraction()),
        ] {
            assert_eq!(
                split_key(&got),
                split_key(&normalize_julian_date_split(ts.jd_whole, fraction)),
                "us {us}"
            );
        }
    }

    // Stored UTC leap labels: every extractor without a `:60` refuses them.
    for entry in leaps.iter().skip(1) {
        let day_jdn = i64::from(entry.mjd) + MJD_EPOCH_JDN - 1;
        let (y, m, d) = civil_from_julian_day_number(day_jdn);
        let label = Instant::from_julian_date(
            TimeScale::Utc,
            JulianDateSplit {
                jd_whole: day_jdn as f64 - 0.5,
                fraction: 1.0,
            },
        );
        let quarter_past =
            instant_from_calendar(TimeScale::Utc, y as i32, m as u8, d as u8, 23, 59, 60.25)
                .unwrap();
        for (inst, second) in [(label, 60.0_f64), (quarter_past, 60.25)] {
            let ctx = format!("leap label {y}-{m}-{d} {second}");
            let cal = instant_to_calendar(inst).unwrap();
            assert_eq!(
                (cal.hour, cal.minute, cal.second.to_bits()),
                (23, 59, second.to_bits()),
                "{ctx}"
            );
            for err in [
                instant_to_julian_date_split(inst).err(),
                instant_to_mjd_split(inst).err(),
                instant_to_j2000_seconds(inst).err(),
                instant_to_unix_seconds(inst).err(),
                instant_to_unix_microseconds(inst).err(),
                instant_to_unix_nanoseconds(inst).err(),
                instant_to_whole_j2000_seconds(inst).err(),
                instant_to_utc_unix_seconds(inst).err(),
            ] {
                assert!(
                    matches!(err, Some(TimeConversionError::InvalidLeapSecond { .. })),
                    "{ctx}: {err:?}"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Conversions against the calendar, seasonal and broadcast epochs of the crate
// ---------------------------------------------------------------------------

/// Proleptic Gregorian date of a Julian Day Number by counting: 400-year
/// cycles, then years, then months. No formula of the crate is used.
fn counted_date(jdn: i128) -> (i128, i64, i64) {
    // 2000-01-01 has the day number 2_451_545 and opens a 400-year cycle.
    let days = jdn - 2_451_545;
    let mut year = 2_000 + 400 * days.div_euclid(146_097);
    let mut rest = days.rem_euclid(146_097) as i64;
    let leap = |year: i128| year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    loop {
        let length = if leap(year) { 366 } else { 365 };
        if rest < length {
            break;
        }
        rest -= length;
        year += 1;
    }
    let february = if leap(year) { 29 } else { 28 };
    let mut month = 1;
    for length in [31, february, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31] {
        if rest < length {
            break;
        }
        rest -= length;
        month += 1;
    }
    (year, month, rest + 1)
}

#[test]
fn calendar_conversions_agree_on_every_day_number() {
    let mut rng = SplitMix64(0x4A44_4E5F_4441_5953);
    let mut days = Vec::new();
    // The ends of the accepted years, day number 0, the start of year -4900,
    // the 400-year cycles of the date conversion and both ends of the splits.
    for center in [
        MIN_CIVIL_JDN,
        MAX_CIVIL_JDN,
        0,
        -68_569,
        146_097,
        -146_097,
        2_451_545,
        -2_000_000,
        MAX_EXACT_DAYS - 2,
        -MAX_EXACT_DAYS + 4,
    ] {
        days.extend(center - 2..=center + 2);
    }
    for _ in 0..20_000 {
        let magnitude = (rng.next_u64() >> (14 + rng.below(40))) as i64;
        days.push(if rng.below(2) == 0 {
            magnitude
        } else {
            -magnitude
        });
        days.push(MIN_CIVIL_JDN + rng.below(3_652_425) as i64);
    }
    let (mut dated, mut refused) = (0, 0);
    for jdn in days {
        if !is_valid_half_day_jdn(jdn) {
            continue;
        }
        let (year, month, day) = counted_date(i128::from(jdn));
        assert_eq!(
            civil_from_julian_day_number(jdn),
            (year as i64, month, day),
            "day {jdn}"
        );
        let day_nanos = i128::from(jdn - J2000_JULIAN_DAY_NUMBER) * NANOS_PER_DAY;
        // Midnight, 06:00 and 18:00 are exact in every representation.
        for (quarter, hour) in [(0_i128, 0_u8), (1, 6), (3, 18)] {
            let ctx = format!("day {jdn} hour {hour}");
            let fraction = quarter as f64 / 4.0;
            let nanos = day_nanos - NANOS_PER_HALF_DAY + quarter * (NANOS_PER_DAY / 4);
            let split = JulianDateSplit {
                jd_whole: jdn as f64 - 0.5,
                fraction,
            };
            let instants = [
                Instant::from_nanos(TimeScale::Tt, nanos),
                Instant::from_julian_date(TimeScale::Tt, split),
            ];
            for instant in instants {
                match instant_to_calendar(instant) {
                    Ok(cal) => {
                        assert_eq!(
                            calendar_fields(cal),
                            (year as i32, month as u8, day as u8, hour, 0, 0),
                            "{ctx}"
                        );
                        assert!((0..=9999).contains(&year), "{ctx}");
                        assert_instant_bits(cal.to_instant().unwrap(), instants[1], &ctx);
                        dated += 1;
                    }
                    Err(err) => {
                        assert!(
                            matches!(err, TimeConversionError::OutOfRange { .. }),
                            "{ctx}: {err:?}"
                        );
                        assert!(!(0..=9999).contains(&year), "{ctx}");
                        refused += 1;
                    }
                }
                assert_split_bits(instant_to_julian_date_split(instant).unwrap(), split, &ctx);
            }
            // The day of the year of the seasonal models names the same day.
            let first_of_year =
                jdn - (1..month).fold(day - 1, |sum, m| sum + days_in_month(year as i64, m));
            assert_eq!(
                crate::astro::time::civil::fractional_day_of_year_from_instant(instants[1])
                    .to_bits(),
                ((jdn - first_of_year + 1) as f64 + fraction).to_bits(),
                "{ctx}: day of year"
            );
        }
    }
    assert!(dated > 60_000 && refused > 60_000, "{dated} {refused}");
}

/// A nanosecond count, its civil-midnight and noon splits, its Modified Julian
/// Date and its whole and fractional seconds are one epoch for the VMF1 season.
#[test]
fn vmf1_season_reads_every_form_of_an_epoch_alike() {
    use crate::astro::time::RtklibEpoch;
    use crate::tropo::{tropo_mapping, tropo_mapping_at_rtklib_epoch, MappingModel};

    let receiver = crate::frame::Wgs84Geodetic::new(-0.6, 0.3, 120.0).unwrap();
    let model = MappingModel::Vmf1 {
        ah: 0.001_24,
        aw: 0.000_58,
    };
    let bits =
        |factors: crate::tropo::MappingFactors| (factors.dry.to_bits(), factors.wet.to_bits());
    let mut rng = SplitMix64(0x5345_4153_4F4E_5331);
    let mut distinct = std::collections::BTreeSet::new();
    for _ in 0..400 {
        // A day of 2^16 steps: each is a whole number of nanoseconds, of 1/512
        // seconds and a binary fraction of a day.
        let day = rng.below(80_000) as i128 - 20_000;
        let step = rng.below(1 << 16) as i128;
        let nanos = day * NANOS_PER_DAY + step * NS_PER_SCALED_DAY;
        let ctx = format!("day {day} step {step}");
        let instant = Instant::from_nanos(TimeScale::Gpst, nanos);
        let midnight = instant_to_julian_date_split(instant).unwrap();
        let noon =
            normalize_julian_date_split(J2000_JD + day as f64, step as f64 / NS_DAY_SCALE).unwrap();
        let mjd = instant_to_mjd_split(instant).unwrap();
        let seconds = instant_to_j2000_seconds(instant).unwrap();
        let want = bits(tropo_mapping(model, 0.35, receiver, instant).unwrap());
        for form in [
            Instant::from_julian_date(TimeScale::Gpst, midnight),
            Instant::from_julian_date(TimeScale::Gpst, noon),
            instant_from_mjd_split(TimeScale::Gpst, mjd.mjd_whole, mjd.fraction).unwrap(),
            instant_from_j2000_seconds(TimeScale::Gpst, seconds).unwrap(),
        ] {
            assert_eq!(
                bits(tropo_mapping(model, 0.35, receiver, form).unwrap()),
                want,
                "{ctx}: {form:?}"
            );
        }
        let whole = seconds.floor();
        let epoch = RtklibEpoch::new(whole as i64, seconds - whole).unwrap();
        assert_eq!(
            bits(tropo_mapping_at_rtklib_epoch(model, 0.35, receiver, epoch).unwrap()),
            want,
            "{ctx}: whole and fractional seconds"
        );
        distinct.insert(want);
    }
    assert!(distinct.len() > 300, "{}", distinct.len());

    // An inserted second is read as the midnight that follows it.
    let leap = instant_from_calendar(TimeScale::Utc, 2016, 12, 31, 23, 59, 60.0).unwrap();
    let next = instant_from_calendar(TimeScale::Utc, 2017, 1, 1, 0, 0, 0.0).unwrap();
    assert_eq!(
        bits(tropo_mapping(model, 0.35, receiver, leap).unwrap()),
        bits(tropo_mapping(model, 0.35, receiver, next).unwrap())
    );
}

/// Seconds since J2000 made from a week and seconds of week give a broadcast
/// record the exact time from its reference epochs, however many weeks away.
#[cfg(sidereon_repo_tests)]
#[test]
fn week_and_seconds_of_week_reach_the_reference_epochs_of_broadcast_records() {
    use crate::{GnssSatelliteId, GnssSystem};

    let nav = include_str!("../../../tests/fixtures/nav/ESBC00DNK_R_20201770000_01D_MN.rnx");
    // A difference beyond half a week is brought back by one week, once.
    let from_reference = |delta_s: f64| {
        if delta_s > 302_400.0 {
            delta_s - 604_800.0
        } else if delta_s < -302_400.0 {
            delta_s + 604_800.0
        } else {
            delta_s
        }
    };
    let mut compared = 0;
    for record in crate::rinex_nav::parse_nav(nav).unwrap() {
        let sat: GnssSatelliteId = record.satellite_id;
        let toe = record.toe;
        // Queries are on the GPST axis; BDT is 14 s behind it.
        let ahead_s = if sat.system == GnssSystem::BeiDou {
            14.0
        } else {
            0.0
        };
        for weeks in [0_i64, 1, -1, 2, -2, 52, -300] {
            for offset_s in [0.0, 7_200.0, -4_096.5] {
                let week = u32::try_from(i64::from(toe.week) + weeks).unwrap();
                let instant = instant_from_gnss_week_tow(GnssWeekTow {
                    system: toe.system,
                    week,
                    tow_s: toe.tow_s + offset_s,
                })
                .unwrap();
                let t = instant_to_j2000_seconds(instant).unwrap() + ahead_s;
                let (tk, dt, _) =
                    crate::rinex_nav::record_deltas_at_j2000_s(&record, sat, t).unwrap();
                let ctx = format!("{sat} toe {toe:?} weeks {weeks} offset {offset_s}");
                let want = from_reference(weeks as f64 * 604_800.0 + offset_s);
                assert_eq!(tk.to_bits(), want.to_bits(), "{ctx}");
                let toc = instant_from_gnss_week_tow(record.toc).unwrap();
                let toc_s = instant_to_j2000_seconds(toc).unwrap() + ahead_s;
                let want = from_reference(t - toc_s);
                assert_eq!(dt.to_bits(), want.to_bits(), "{ctx}: clock");
                compared += 1;
            }
        }
    }
    assert!(compared > 1_000, "{compared}");
}

/// A year and a one-based fractional day of the year: a TLE epoch with its
/// eight decimals is a whole number of microseconds, and comes back as printed.
#[test]
fn day_of_year_reads_the_printed_decimal_both_ways() {
    let mut rng = SplitMix64(0x544C_455F_4550_4F43);
    for i in 0..20_000 {
        let scale = ALL_SCALES[rng.below(11) as usize];
        let year = 1957 + rng.below(100) as i32;
        let january_1 = julian_day_number(year, 1, 1);
        let days_in_year = julian_day_number(year + 1, 1, 1) - january_1;
        // Count of 1e-8 days after the start of the year; 864 us each.
        let count = rng.below(days_in_year as u64 * 100_000_000) as i64;
        let text = format!("{}.{:08}", count / 100_000_000 + 1, count % 100_000_000);
        let day_of_year: f64 = text.parse().unwrap();
        let ctx = format!("{scale:?} {year} {text}");
        let instant = instant_from_day_of_year(scale, year, day_of_year).unwrap();
        let unix_us = (january_1 - UNIX_EPOCH_JDN) * 86_400_000_000 + count * 864;
        assert_eq!(instant_to_unix_microseconds(instant), Ok(unix_us), "{ctx}");
        let (back_year, back_day) = instant_to_day_of_year(instant).unwrap();
        assert_eq!(
            (back_year, back_day.to_bits()),
            (year, day_of_year.to_bits()),
            "{ctx}"
        );
        let counted = instant_from_unix_microseconds(scale, unix_us).unwrap();
        assert_eq!(
            instant_to_day_of_year(counted),
            Ok((year, day_of_year)),
            "{ctx}"
        );
        if i < 2_000 {
            let split =
                Instant::from_julian_date(scale, instant_to_julian_date_split(counted).unwrap());
            assert_instant_bits(instant, split, &ctx);
        }
    }
    // Days outside the year carry; the calendar limits and labels are refused.
    let carried = instant_from_day_of_year(TimeScale::Utc, 2023, 366.5).unwrap();
    assert_eq!(instant_to_day_of_year(carried), Ok((2024, 1.5)));
    let label = instant_from_calendar(TimeScale::Utc, 2016, 12, 31, 23, 59, 60.0).unwrap();
    assert!(matches!(
        instant_to_day_of_year(label),
        Err(TimeConversionError::InvalidLeapSecond { .. })
    ));
    for (year, day, field) in [
        (2020, f64::NAN, "day_of_year"),
        (2020, f64::INFINITY, "day_of_year"),
        (2020, 1.0e300, "day_of_year"),
        (-1, 1.0, "year"),
        (10_000, 1.0, "year"),
    ] {
        let err = instant_from_day_of_year(TimeScale::Utc, year, day).unwrap_err();
        assert_eq!(err.field(), field);
    }
    let late = instant_from_unix_seconds(TimeScale::Utc, 253_402_300_800).unwrap();
    assert!(matches!(
        instant_to_day_of_year(late),
        Err(TimeConversionError::OutOfRange { .. })
    ));
}

/// Every UTC day with an inserted second: its last Unix midnight and the exact
/// length of the insertion in tenths of a nanosecond.
fn inserted_seconds() -> Vec<(i64, i64)> {
    let mut days = Vec::new();
    for mjd in EMBEDDED_UTC_START_MJD..61_000 {
        let jdn = i64::from(mjd) + MJD_EPOCH_JDN;
        let (y, m, d) = civil_from_julian_day_number(jdn);
        let end = utc_minute_end_s(y as i32, m as i32, d as i32, 23, 59);
        if end > 60.0 {
            days.push((jdn, ((end - 60.0) * 1.0e10).round() as i64));
        }
    }
    days
}

/// Checks each function that reads an instant on a `:60` label of `date`:
/// `instant_to_calendar` returns it, the rounded counts refuse it or count it
/// as the second after it, and all others refuse it.
fn assert_every_reader_sees_the_label(label: Instant, date: (i32, u8, u8), second: f64, ctx: &str) {
    let scale = label.scale;
    let pair = label.julian_date().unwrap();
    let hour = if scale == TimeScale::Utc { 23 } else { 2 };
    for cal in [
        instant_to_calendar(label),
        label.to_calendar(),
        CalendarDateTime::from_instant(label),
    ] {
        let cal = cal.unwrap();
        assert_eq!(
            (cal.year, cal.month, cal.day, cal.hour, cal.minute, cal.second),
            (date.0, date.1, date.2, hour, 59, second),
            "{ctx}"
        );
    }
    let whole_j2000 = instant_to_whole_j2000_seconds;
    let refused = [
        instant_to_unix_seconds(label).err(),
        instant_to_unix_microseconds(label).err(),
        instant_to_unix_nanoseconds(label).err(),
        instant_to_utc_unix_seconds(label).err(),
        instant_to_utc_unix_microseconds(label).err(),
        instant_to_utc_unix_nanoseconds(label).err(),
        instant_to_j2000_seconds(label).err(),
        whole_j2000(label).err(),
        instant_to_day_of_year(label).err(),
        instant_to_julian_date_split(label).err(),
        instant_to_mjd_split(label).err(),
        mjd_split_from_julian_date_split(scale, pair.jd_whole, pair.fraction).err(),
        ModifiedJulianDateSplit::from_julian_date_split(scale, pair.jd_whole, pair.fraction).err(),
    ];
    for (reader, refused) in refused.into_iter().enumerate() {
        assert!(
            matches!(refused, Some(TimeConversionError::InvalidLeapSecond { .. })),
            "{ctx}: reader {reader} {refused:?}"
        );
    }
    let back = instant_from_julian_date_split(scale, pair.jd_whole, pair.fraction).unwrap();
    assert_instant_bits(back, label, ctx);

    // The count of the same fraction of the second after the label.
    let jdn = julian_day_number(date.0, i32::from(date.1), i32::from(date.2));
    let after_s = (jdn - UNIX_EPOCH_JDN) * 86_400 + (i64::from(hour) + 1) * 3_600;
    let ahead_s = if scale == TimeScale::Utc { 0 } else { 10_800 };
    let text = format!("{second:.10}");
    let past: i128 = text.strip_prefix("60.").unwrap().parse().unwrap();
    let second_parts = 10_000_000_000_i128;
    let own = i128::from(after_s) * second_parts + past;
    let utc = own - i128::from(ahead_s) * second_parts;
    for rounding in ROUNDINGS {
        for handling in HANDLINGS {
            let s = second_parts;
            let origin = J2000_UNIX_SECONDS;
            for (reader, (count, expected)) in [
                (
                    instant_to_rounded_unix_seconds(label, rounding, handling),
                    rounded_count(own, s, rounding),
                ),
                (
                    instant_to_rounded_unix_microseconds(label, rounding, handling),
                    rounded_count(own, s / 1_000_000, rounding),
                ),
                (
                    instant_to_rounded_whole_j2000_seconds(label, rounding, handling),
                    rounded_count(own, s, rounding) - origin,
                ),
                (
                    instant_to_rounded_utc_unix_seconds(label, rounding, handling),
                    rounded_count(utc, s, rounding),
                ),
                (
                    instant_to_rounded_utc_unix_microseconds(label, rounding, handling),
                    rounded_count(utc, s / 1_000_000, rounding),
                ),
            ]
            .into_iter()
            .enumerate()
            {
                let ctx = format!("{ctx}: rounded reader {reader} {rounding:?} {handling:?}");
                if handling == LeapSecondHandling::FollowingSecond {
                    assert_eq!(count, Ok(expected), "{ctx}");
                } else {
                    assert!(
                        matches!(count, Err(TimeConversionError::InvalidLeapSecond { .. })),
                        "{ctx}: {count:?}"
                    );
                }
            }
        }
    }
}

/// The one epoch of an SP3 text under `time_system`.
fn sp3_epoch(time_system: &str, label: &str) -> Option<Instant> {
    let text = format!(
        "\
#cP2020  6 24  0  0  0.00000000       1 ORBIT IGS14 FIT  TST
## 2111 432000.00000000   900.00000000 59024 0.0000000000000
+    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c G  cc {time_system} ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%f  1.2500000  1.025000000  0.00000000000  0.000000000000000
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
%i    0    0    0    0      0      0      0      0         0
/* TEST SP3-c
*  {label}
PG01  15000.000000 -20000.000000   5000.000000    123.456789
EOF
"
    );
    crate::sp3::Sp3::parse(text.as_bytes())
        .ok()?
        .epochs
        .first()
        .copied()
}

/// The one epoch of a RINEX clock text under `time_system`.
fn rinex_clock_epoch(time_system: &str, label: &str) -> Option<Instant> {
    let text = format!(
        "{:<60}RINEX VERSION / TYPE\n{time_system:<60}TIME SYSTEM ID\n{:<60}END OF HEADER\n\
         AS G05  {label}  1    1.000000000000e-04\n",
        "     3.00           C", ""
    );
    let clock = crate::rinex_clock::RinexClock::parse(&text).ok()?;
    let point = clock.series().values().next()?.first()?;
    Some(point.epoch)
}

/// Epochs of `:60` labels and of the second before them, read from product
/// texts on every day that ends with an inserted second.
#[test]
fn every_reader_sees_the_labels_of_sp3_and_rinex_clock_epochs() {
    let mut labels = 0;
    for (jdn, length) in inserted_seconds() {
        let next = civil_from_julian_day_number(jdn + 1);
        let (y, m, d) = civil_from_julian_day_number(jdn);
        // In units of 10 ns for SP3; whole microseconds fit both texts.
        let units = length / 100;
        for past in [0, units / 4 / 100 * 100, units / 2 / 100 * 100, units - 1] {
            let sp3_second = format!("60.{past:08}");
            let clock_second = format!("60.{:06}", past / 100);
            let mut epochs = vec![
                (
                    sp3_epoch("UTC", &format!("{y:4} {m:2} {d:2} 23 59 {sp3_second}")),
                    (y, m, d),
                    &sp3_second,
                ),
                (
                    sp3_epoch(
                        "GLO",
                        &format!("{:4} {:2} {:2}  2 59 {sp3_second}", next.0, next.1, next.2),
                    ),
                    next,
                    &sp3_second,
                ),
            ];
            // The epochs of a RINEX clock file under GLO are UTC.
            for time_system in ["UTC", "GLO"] {
                epochs.push((
                    rinex_clock_epoch(
                        time_system,
                        &format!("{y:4} {m:02} {d:02} 23 59 {clock_second}"),
                    ),
                    (y, m, d),
                    &clock_second,
                ));
            }
            for (index, (epoch, date, second)) in epochs.into_iter().enumerate() {
                let ctx = format!("text {index} {date:?} {second}");
                let epoch = epoch.unwrap_or_else(|| panic!("{ctx}"));
                let scale = if index == 1 {
                    TimeScale::Glonasst
                } else {
                    TimeScale::Utc
                };
                assert_eq!(epoch.scale, scale, "{ctx}");
                let split = epoch.julian_date().unwrap();
                assert!(split.fraction < 0.0, "{ctx}: {split:?}");
                let date = (date.0 as i32, date.1 as u8, date.2 as u8);
                assert_every_reader_sees_the_label(epoch, date, second.parse().unwrap(), &ctx);
                labels += 1;
            }
        }
        // The second before the label is an ordinary one.
        for (epoch, date, hour) in [
            (
                sp3_epoch("UTC", &format!("{y:4} {m:2} {d:2} 23 59 59.25000000")),
                (y, m, d),
                23,
            ),
            (
                sp3_epoch(
                    "GLO",
                    &format!("{:4} {:2} {:2}  2 59 59.25000000", next.0, next.1, next.2),
                ),
                next,
                2,
            ),
            (
                rinex_clock_epoch("UTC", &format!("{y:4} {m:02} {d:02} 23 59 59.250000")),
                (y, m, d),
                23,
            ),
        ] {
            let epoch = epoch.unwrap();
            let date = (date.0 as i32, date.1 as u8, date.2 as u8);
            let ctx = format!("{epoch:?}");
            let cal = instant_to_calendar(epoch).unwrap();
            assert_eq!(
                (cal.year, cal.month, cal.day, cal.hour, cal.minute, cal.second),
                (date.0, date.1, date.2, hour, 59, 59.25),
                "{ctx}"
            );
            let jdn = julian_day_number(date.0, i32::from(date.1), i32::from(date.2));
            let unix_us = ((jdn - UNIX_EPOCH_JDN) * 86_400 + i64::from(hour) * 3_600 + 3_599)
                * 1_000_000
                + 250_000;
            assert_eq!(instant_to_unix_microseconds(epoch), Ok(unix_us), "{ctx}");
            for handling in HANDLINGS {
                assert_eq!(
                    instant_to_rounded_unix_seconds(epoch, TimeRounding::Floor, handling),
                    Ok(unix_us.div_euclid(1_000_000)),
                    "{ctx}"
                );
            }
            instant_to_julian_date_split(epoch).unwrap();
            instant_to_day_of_year(epoch).unwrap();
        }
    }
    assert!(labels > 27 * 16, "{labels}");
}

/// On the days before 1972 that end with a step shorter than a second, a pair
/// on the boundary can name a second after the step.
#[test]
fn pairs_after_a_short_inserted_step_are_refused() {
    let mut pairs = 0;
    for (jdn, length) in inserted_seconds() {
        if length == 10_000_000_000 {
            continue;
        }
        for (scale, boundary) in [
            (TimeScale::Utc, jdn as f64 + 0.5),
            (TimeScale::Glonasst, jdn as f64 + 0.625),
        ] {
            let (y, m, d) = civil_from_julian_day_number(jdn);
            let end = utc_minute_end_s(y as i32, m as i32, d as i32, 23, 59);
            for second in [end, 60.9] {
                let fraction = crate::astro::time::civil::days_from_seconds(-61, second);
                let split = JulianDateSplit {
                    jd_whole: boundary,
                    fraction,
                };
                let epoch = Instant::from_julian_date(scale, split);
                let following = LeapSecondHandling::FollowingSecond;
                for refused in [
                    instant_from_julian_date_split(scale, boundary, fraction).err(),
                    instant_to_calendar(epoch).err(),
                    instant_to_unix_microseconds(epoch).err(),
                    instant_to_utc_unix_microseconds(epoch).err(),
                    instant_to_julian_date_split(epoch).err(),
                    instant_to_mjd_split(epoch).err(),
                    mjd_split_from_julian_date_split(scale, boundary, fraction).err(),
                    instant_to_j2000_seconds(epoch).err(),
                    instant_to_day_of_year(epoch).err(),
                    instant_to_rounded_unix_seconds(epoch, TimeRounding::Floor, following).err(),
                    instant_to_rounded_utc_unix_seconds(epoch, TimeRounding::Floor, following)
                        .err(),
                ] {
                    assert!(
                        matches!(refused, Some(TimeConversionError::InvalidLeapSecond { .. })),
                        "{epoch:?}: {refused:?}"
                    );
                }
                pairs += 1;
            }
        }
    }
    assert!(pairs > 0);
}

/// No constructor, parser or carried date stores an ordinary second before a
/// label as the pair of a label; the uncarried pairs that share its bits are
/// the label here.
#[test]
fn ordinary_seconds_before_a_label_are_not_stored_as_one() {
    use crate::astro::time::civil::{split_julian_date_add_seconds, stored_leap_label};
    use crate::astro::time::gps_coord::GpsCoordDays;

    let mut rng = SplitMix64(0x4F52_4449_4E41_5259);
    for (jdn, _) in inserted_seconds() {
        for (scale, day, hour, boundary) in [
            (TimeScale::Utc, jdn, 23, jdn as f64 + 0.5),
            (TimeScale::Glonasst, jdn + 1, 2, jdn as f64 + 0.625),
        ] {
            let (y, m, d) = civil_from_julian_day_number(day);
            let (y, m, d) = (y as i32, m as i32, d as i32);
            let clock_s = i64::from(hour) * 3_600 + 3_540;
            let midnight = day as f64 - 0.5;
            for i in 0..200_u64 {
                let second = match i {
                    0 => 59.0,
                    1 => 59.25,
                    // The parser's 0.1 ns ticks end here.
                    2 => 59.999_999_999_9,
                    _ => {
                        let unit = 10_u64.pow((i % 11) as u32);
                        59.0 + rng.below(unit) as f64 / unit as f64
                    }
                };
                let civil = CivilDateTime {
                    year: y,
                    month: m as u8,
                    day: d as u8,
                    hour: hour as u8,
                    minute: 59,
                    second,
                };
                let iso = format!("{y:04}-{m:02}-{d:02}T{hour:02}:59:{second:013.10}");
                let parsed = Instant::parse_iso8601(&iso, scale, Iso8601Options::default());
                let parsed = parsed.unwrap();
                let of_day = (clock_s as f64 + second) / 86_400.0;
                let mjd = |whole: f64, fraction: f64| {
                    ModifiedJulianDateSplit::new(scale, whole, fraction)
                        .and_then(|mjd| mjd.to_instant())
                        .unwrap()
                };
                let pair = |(jd_whole, fraction)| {
                    Instant::from_julian_date(scale, JulianDateSplit { jd_whole, fraction })
                };
                let mut instants = vec![
                    civil_datetime_instant(civil, scale).unwrap(),
                    parsed,
                    pair(split_julian_date(y, m, d, hour, 59, second)),
                    pair(split_julian_date_add_seconds(boundary, 0.0, second - 60.0)),
                    pair(split_julian_date_add_seconds(
                        midnight,
                        0.0,
                        clock_s as f64 + second,
                    )),
                    pair(
                        ExactEpoch::from_civil(y, m, d, hour, 59, second)
                            .unwrap()
                            .split_julian_date(),
                    ),
                    mjd(midnight - 2_400_000.5, of_day),
                    GpsCoordSeconds::from_instant(parsed)
                        .and_then(|gps| gps.to_instant())
                        .unwrap(),
                    GpsCoordDays::from_instant(parsed)
                        .and_then(|gps| gps.to_instant())
                        .unwrap(),
                    instant_from_calendar(scale, y, m as u8, d as u8, hour as u8, 59, second)
                        .unwrap(),
                    instant_from_mjd_split(
                        scale,
                        boundary - 2_400_000.5,
                        (second - 60.0) / 86_400.0,
                    )
                    .unwrap(),
                ];
                if scale == TimeScale::Utc {
                    instants.push(Instant::from_utc_civil(y, m, d, hour, 59, second).unwrap());
                }
                for (producer, instant) in instants.into_iter().enumerate() {
                    let split = instant.julian_date().unwrap();
                    let ctx = format!("{scale:?} {y}-{m}-{d} {second} from {producer}: {split:?}");
                    assert!(stored_leap_label(scale, split).is_none(), "{ctx}");
                }
            }
            // The same bits written without a carry are the label's.
            let fraction = -0.999 / 86_400.0;
            let label = Instant::from_julian_date(
                scale,
                JulianDateSplit {
                    jd_whole: boundary,
                    fraction,
                },
            );
            let label_second = instant_to_calendar(label).unwrap().second;
            assert_eq!(label_second, 60.001);
            if scale == TimeScale::Utc {
                // A Modified Julian Date has no label, so its instant is carried.
                let carried = ModifiedJulianDateSplit::new(scale, boundary - 2_400_000.5, fraction)
                    .and_then(|mjd| mjd.to_instant())
                    .unwrap();
                assert_eq!(instant_to_calendar(carried).unwrap().second, 59.001);
                let (y, m, d) = civil_from_julian_day_number(jdn + 1);
                let (whole, below) = split_julian_date(y as i32, m as i32, d as i32, 0, -1, 59.001);
                assert_eq!((whole, below), (boundary, fraction));
            }
            // Normalized first, they are the second before it.
            let carried = normalize_julian_date_split(boundary, fraction).unwrap();
            let carried = Instant::from_julian_date(scale, carried);
            assert_eq!(instant_to_calendar(carried).unwrap().second, 59.001);
        }
    }
}

#[test]
fn stored_leap_labels_keep_their_bits_there_and_back() {
    let days = inserted_seconds();
    // 27 whole leap seconds and the positive steps of 1960-1971.
    assert_eq!(
        days.iter().filter(|day| day.1 == 10_000_000_000).count(),
        27
    );
    assert!(days.len() > 27, "{}", days.len());
    let mut rng = SplitMix64(0x4C45_4150_4C41_4245);
    let (mut labels, mut before_boundary) = (0, 0);
    for &(jdn, length) in &days {
        for i in 0..60_u64 {
            let tenth_ns = match i {
                0 => 0,
                1 => length / 2,
                2 => length / 4,
                _ => {
                    rng.below(length as u64) as i64 / 10_i64.pow((i % 10) as u32)
                        * 10_i64.pow((i % 10) as u32)
                }
            };
            let second: f64 = format!("60.{tenth_ns:010}").parse().unwrap();
            for (scale, jdn, hour) in [(TimeScale::Utc, jdn, 23), (TimeScale::Glonasst, jdn + 1, 2)]
            {
                let (y, m, d) = civil_from_julian_day_number(jdn);
                let (y, m, d) = (y as i32, m as u8, d as u8);
                let ctx = format!("{scale:?} {y}-{m}-{d} {second}");
                if second >= scale_minute_end_s(scale, y, m, d, hour, 59) {
                    continue;
                }
                labels += 1;
                let label = instant_from_calendar(scale, y, m, d, hour, 59, second).unwrap();
                let pair = label.julian_date().unwrap();
                for back in [
                    instant_from_julian_date_split(scale, pair.jd_whole, pair.fraction),
                    Instant::from_normalized_julian_date(scale, pair.jd_whole, pair.fraction),
                ] {
                    assert_instant_bits(back.unwrap(), label, &ctx);
                }
                let cal = instant_to_calendar(label).unwrap();
                assert_eq!(
                    (cal.year, cal.month, cal.day, cal.hour, cal.minute, cal.second),
                    (y, m, d, hour, 59, second),
                    "{ctx}"
                );
                assert_every_reader_sees_the_label(label, (y, m, d), second, &ctx);
                // The form of SP3 and RINEX clock epochs.
                let boundary = jdn as f64 - 0.5 + if hour == 23 { 1.0 } else { 0.125 };
                let fraction = crate::astro::time::civil::days_from_seconds(-61, second);
                assert!(fraction < 0.0, "{ctx}");
                before_boundary += 1;
                let kept = instant_from_julian_date_split(scale, boundary, fraction).unwrap();
                let stored = JulianDateSplit {
                    jd_whole: boundary,
                    fraction,
                };
                assert_instant_bits(kept, Instant::from_julian_date(scale, stored), &ctx);
                assert_every_reader_sees_the_label(kept, (y, m, d), second, &ctx);
                // The same pairs a day later hold no label and are normalized.
                let next = jdn + 1;
                if !days
                    .iter()
                    .any(|day| day.0 == next || day.0 == next - 1 && scale != TimeScale::Utc)
                {
                    let plain = [
                        (pair.jd_whole + 1.0, pair.fraction),
                        (boundary + 1.0, fraction),
                    ];
                    for (whole, fraction) in plain {
                        let split = instant_from_julian_date_split(scale, whole, fraction).unwrap();
                        assert_instant_bits(
                            split,
                            Instant::from_julian_date(
                                scale,
                                normalize_julian_date_split(whole, fraction).unwrap(),
                            ),
                            &ctx,
                        );
                    }
                }
            }
        }
    }
    assert!(labels > 3_000 && before_boundary == labels, "{labels}");
    // A continuous scale has no labels: the pairs carry.
    let carried = instant_from_julian_date_split(TimeScale::Tai, 2_457_753.5, 1.0).unwrap();
    assert_eq!(carried.julian_date().unwrap().jd_whole, 2_457_754.5);
}

const ROUNDINGS: [TimeRounding; 2] = [TimeRounding::Nearest, TimeRounding::Floor];
const HANDLINGS: [LeapSecondHandling; 2] = [
    LeapSecondHandling::Refuse,
    LeapSecondHandling::FollowingSecond,
];

/// Floor or nearest unit of a count of `per_unit` parts, a tie going up.
fn rounded_count(parts: i128, per_unit: i128, rounding: TimeRounding) -> i64 {
    let shift = if rounding == TimeRounding::Nearest {
        per_unit / 2
    } else {
        0
    };
    i64::try_from((parts + shift).div_euclid(per_unit)).unwrap()
}

#[test]
fn rounded_counts_match_integer_arithmetic_in_every_scale() {
    assert_eq!(LeapSecondHandling::default(), LeapSecondHandling::Refuse);
    let mut rng = SplitMix64(0x524F_554E_4445_4421);
    for i in 0..30_000 {
        // Whole nanoseconds, half of them ties or next to one, 1960 to 2100.
        let us = -315_619_200_000_000 + rng.below(4_417_977_600_000_000) as i128;
        let below = match i % 6 {
            0 => 500,
            1 => 499,
            2 => 501,
            3 => 0,
            _ => rng.below(1_000) as i128,
        };
        let second_tie = i % 7 == 0;
        let ns = if second_tie {
            us.div_euclid(1_000_000) * 1_000_000_000 + 500_000_000
        } else {
            us * 1_000 + below
        };
        if pre_1972_skipped_window(ns).is_some() {
            continue;
        }
        for scale in ALL_SCALES {
            let nanos = instant_from_unix_nanoseconds(scale, ns).unwrap();
            let split =
                Instant::from_julian_date(scale, instant_to_julian_date_split(nanos).unwrap());
            for rounding in ROUNDINGS {
                let ctx = format!("{scale:?} {ns} {rounding:?}");
                let want_us = rounded_count(ns, 1_000, rounding);
                let want_s = rounded_count(ns, 1_000_000_000, rounding);
                for instant in [nanos, split] {
                    for leap in HANDLINGS {
                        let got = instant_to_rounded_unix_microseconds(instant, rounding, leap);
                        assert_eq!(got, Ok(want_us), "{ctx}");
                        let got = instant_to_rounded_unix_seconds(instant, rounding, leap);
                        assert_eq!(got, Ok(want_s), "{ctx}");
                        let got = instant_to_rounded_whole_j2000_seconds(instant, rounding, leap);
                        assert_eq!(got, Ok(want_s - J2000_UNIX_SECONDS), "{ctx}");
                    }
                }
            }
        }
        // The splits TimeScales stores can lie a few picoseconds beside the
        // nanosecond they stand for.
        if i % 4 == 0 {
            let us = ns.div_euclid(1_000);
            let scales = TimeScales::from_utc_unix_microseconds(us as i64).unwrap();
            for instant in [
                scales.tt_instant().unwrap(),
                scales.tdb_instant().unwrap(),
                scales.tcg_instant().unwrap(),
                scales.tcb_instant().unwrap(),
            ] {
                for rounding in ROUNDINGS {
                    assert_eq!(
                        instant.to_rounded_utc_unix_microseconds(rounding, HANDLINGS[0]),
                        Ok(us as i64),
                        "TimeScales {instant:?} {rounding:?}"
                    );
                }
            }
        }
        // From the UTC count through another scale and back, rounded.
        let scale = ALL_SCALES[(i % 11) as usize];
        let instant = utc_unix_nanoseconds_to_instant(scale, ns).unwrap();
        for rounding in ROUNDINGS {
            let ctx = format!("UTC through {scale:?} {ns} {rounding:?}");
            let leap = LeapSecondHandling::Refuse;
            assert_eq!(
                instant_to_rounded_utc_unix_microseconds(instant, rounding, leap),
                Ok(rounded_count(ns, 1_000, rounding)),
                "{ctx}"
            );
            assert_eq!(
                instant_to_rounded_utc_unix_seconds(instant, rounding, leap),
                Ok(rounded_count(ns, 1_000_000_000, rounding)),
                "{ctx}"
            );
        }
    }
}

/// Any split: a rounded count is the exact one where that exists, and else the
/// rounded value of the 0.1 ns tick or of the two parts.
#[test]
fn rounded_counts_of_arbitrary_splits_round_the_exact_value_once() {
    let mut rng = SplitMix64(0x4152_4249_5452_4152);
    let to_us = rat_int(86_400_000_000);
    for i in 0..20_000 {
        let scale = CONTINUOUS_SCALES[(i % 9) as usize];
        let anchor = [0.0, 0.5, 0.25, 0.3][(i % 4) as usize];
        let whole = 2_400_000.0 + rng.below(100_000) as f64 + anchor;
        let fraction = rng.below(1 << 53) as f64 / (1_u64 << 53) as f64 * 3.0 - 1.0;
        let instant = Instant::from_julian_date(
            scale,
            JulianDateSplit {
                jd_whole: whole,
                fraction,
            },
        );
        let split = JulianDateSplit {
            jd_whole: whole,
            fraction,
        };
        let value = tick_reading(split) * &to_us - rat_int(210_866_760_000_000_000);
        for rounding in ROUNDINGS {
            let want = if rounding == TimeRounding::Nearest {
                (&value + half_rational()).floor()
            } else {
                value.floor()
            };
            let want = instant_to_unix_microseconds(instant)
                .unwrap_or_else(|_| want.to_integer().to_i64().unwrap());
            let got = instant_to_rounded_unix_microseconds(instant, rounding, HANDLINGS[0]);
            assert_eq!(got, Ok(want), "{scale:?} {whole} {fraction} {rounding:?}");
        }
    }
    for (jd_whole, fraction) in [(f64::NAN, 0.0), (2_451_545.0, f64::INFINITY)] {
        let instant =
            Instant::from_julian_date(TimeScale::Utc, JulianDateSplit { jd_whole, fraction });
        assert!(matches!(
            instant.rounded_unix_seconds(TimeRounding::Floor, HANDLINGS[0]),
            Err(TimeConversionError::NotFinite { .. })
        ));
    }
    let far = Instant::from_nanos(TimeScale::Utc, i128::MAX);
    assert!(matches!(
        far.rounded_unix_microseconds(TimeRounding::Nearest, HANDLINGS[0]),
        Err(TimeConversionError::OutOfRange { .. })
    ));
}

#[test]
fn rounded_counts_treat_inserted_and_skipped_labels_as_stated() {
    let refused = |result: Result<i64, TimeConversionError>, ctx: &str| {
        assert!(
            matches!(result, Err(TimeConversionError::InvalidLeapSecond { .. })),
            "{ctx}: {result:?}"
        );
    };
    let [refuse, following] = HANDLINGS;
    let mut rng = SplitMix64(0x464F_4C4C_4F57_494E);
    for (jdn, length) in inserted_seconds() {
        let midnight_s = (jdn + 1 - UNIX_EPOCH_JDN) * 86_400;
        let (y, m, d) = civil_from_julian_day_number(jdn);
        let (gy, gm, gd) = civil_from_julian_day_number(jdn + 1);
        for i in 0..40_u64 {
            // Whole nanoseconds of the inserted second, below its last one.
            let past_ns = match i {
                0 => 0,
                1 => length / 20 / 1_000 * 1_000 + 500,
                _ => rng.below(length as u64 / 10 - 1) as i64,
            };
            let second = format!("60.{past_ns:09}").parse::<f64>().unwrap();
            let utc =
                instant_from_calendar(TimeScale::Utc, y as i32, m as u8, d as u8, 23, 59, second)
                    .unwrap();
            let glonasst = instant_from_calendar(
                TimeScale::Glonasst,
                gy as i32,
                gm as u8,
                gd as u8,
                2,
                59,
                second,
            )
            .unwrap();
            let scales =
                CalendarDateTime::new(TimeScale::Utc, y as i32, m as u8, d as u8, 23, 59, second)
                    .unwrap()
                    .to_time_scales()
                    .unwrap();
            let mut instants = vec![
                utc,
                glonasst,
                scales.tt_instant().unwrap(),
                scales.tdb_instant().unwrap(),
                scales.tcg_instant().unwrap(),
                scales.tcb_instant().unwrap(),
            ];
            // 1971-12-31 ends with a step of 0.107758 s, later days with 1 s.
            if midnight_s > 63_072_000 {
                for scale in ATOMIC_SCALES {
                    // The nanosecond before the midnight after the insertion,
                    // moved back: no table is read inside the insertion.
                    let after = utc_unix_seconds_to_instant(scale, midnight_s).unwrap();
                    let InstantRepr::Nanos(after) = after.repr else {
                        panic!("{scale:?}")
                    };
                    let nanos = after - 1_000_000_000 + i128::from(past_ns);
                    let nanos = Instant::from_nanos(scale, nanos);
                    instants.push(nanos);
                    instants.push(Instant::from_julian_date(
                        scale,
                        instant_to_julian_date_split(nanos).unwrap(),
                    ));
                }
            }
            let count_ns = i128::from(midnight_s) * 1_000_000_000 + i128::from(past_ns);
            for instant in instants {
                for rounding in ROUNDINGS {
                    let ctx = format!("{y}-{m}-{d} {second} {instant:?} {rounding:?}");
                    refused(
                        instant_to_rounded_utc_unix_microseconds(instant, rounding, refuse),
                        &ctx,
                    );
                    refused(instant.to_rounded_utc_unix_seconds(rounding, refuse), &ctx);
                    assert_eq!(
                        instant.to_rounded_utc_unix_microseconds(rounding, following),
                        Ok(rounded_count(count_ns, 1_000, rounding)),
                        "{ctx}"
                    );
                    assert_eq!(
                        instant.to_rounded_utc_unix_seconds(rounding, following),
                        Ok(rounded_count(count_ns, 1_000_000_000, rounding)),
                        "{ctx}"
                    );
                }
            }
            for (instant, ahead_s) in [(utc, 0), (glonasst, 10_800)] {
                for rounding in ROUNDINGS {
                    refused(
                        instant.rounded_unix_microseconds(rounding, refuse),
                        "own scale",
                    );
                    refused(
                        instant.to_rounded_whole_j2000_seconds(rounding, refuse),
                        "J2000",
                    );
                    let count = count_ns + i128::from(ahead_s) * 1_000_000_000;
                    assert_eq!(
                        instant.rounded_unix_microseconds(rounding, following),
                        Ok(rounded_count(count, 1_000, rounding))
                    );
                    assert_eq!(
                        instant.to_rounded_whole_j2000_seconds(rounding, following),
                        Ok(rounded_count(count, 1_000_000_000, rounding) - J2000_UNIX_SECONDS)
                    );
                }
            }
        }
        // Just before the insertion the nearest microsecond is its start.
        for scale in ALL_SCALES {
            let before = i128::from(midnight_s) * 1_000_000_000 - 400;
            let instant = utc_unix_nanoseconds_to_instant(scale, before).unwrap();
            let ctx = format!("{y}-{m}-{d} {scale:?}");
            let nearest = TimeRounding::Nearest;
            refused(
                instant.to_rounded_utc_unix_microseconds(nearest, refuse),
                &ctx,
            );
            assert_eq!(
                instant.to_rounded_utc_unix_microseconds(nearest, following),
                Ok(midnight_s * 1_000_000),
                "{ctx}"
            );
            assert_eq!(
                instant.to_rounded_utc_unix_microseconds(TimeRounding::Floor, refuse),
                Ok(midnight_s * 1_000_000 - 1),
                "{ctx}"
            );
        }
    }
    // 1961-07-31 ends at 23:59:59.95 and 1968-01-31 at 23:59:59.9.
    for (midnight_s, skipped_ns) in [(-265_680_000, 50_000_000), (-60_480_000, 100_000_000)] {
        for scale in ALL_SCALES {
            let before = i128::from(midnight_s) * 1_000_000_000 - skipped_ns - 400;
            let instant = utc_unix_nanoseconds_to_instant(scale, before).unwrap();
            assert_eq!(
                instant.to_rounded_utc_unix_microseconds(TimeRounding::Nearest, refuse),
                Ok(midnight_s * 1_000_000),
                "{scale:?} {midnight_s}"
            );
        }
    }
    for scale in ATOMIC_SCALES {
        let early = Instant::from_nanos(scale, -2_000_000_000_000_000_001);
        assert!(matches!(
            early.to_rounded_utc_unix_seconds(TimeRounding::Floor, refuse),
            Err(TimeConversionError::BeforeLeapSecondTable { .. })
        ));
    }
}

/// A second whose nearest day fraction is that of the minute's end stays in its
/// minute. The ISO 8601 parser gives the same instant before an inserted second
/// and the boundary, which is the next midnight, on every other day.
#[test]
fn labels_next_to_the_end_of_a_minute_stay_in_it() {
    for (scale, jdn, hour) in [
        (TimeScale::Utc, 2_452_007, 23),
        (TimeScale::Glonasst, 2_452_007, 2),
        (TimeScale::Utc, 2_457_754, 23),
        (TimeScale::Glonasst, 2_457_755, 2),
    ] {
        let (y, m, d) = civil_from_julian_day_number(jdn);
        let (y, m, d) = (y as i32, m as u8, d as u8);
        for second in [59.999_999_999_999_99, 60.0_f64.next_down()] {
            let ctx = format!("{scale:?} {y}-{m}-{d} {second}");
            let label = instant_from_calendar(scale, y, m, d, hour, 59, second).unwrap();
            let civil = CivilDateTime {
                year: y,
                month: m,
                day: d,
                hour,
                minute: 59,
                second,
            };
            assert_instant_bits(label, civil_datetime_instant(civil, scale).unwrap(), &ctx);
            let text = format!("{y:04}-{m:02}-{d:02}T{hour:02}:59:{second}");
            let parsed = Instant::parse_iso8601(&text, scale, Iso8601Options::default()).unwrap();
            if jdn == 2_452_007 {
                assert_ne!(parsed, label, "{ctx}");
            } else {
                assert_instant_bits(parsed, label, &ctx);
            }
            let cal = instant_to_calendar(label).unwrap();
            assert_eq!((cal.day, cal.hour, cal.minute), (d, hour, 59), "{ctx}");
            assert_eq!(cal.second.to_bits(), second.to_bits(), "{ctx}");
        }
    }
}

#[test]
fn time_scales_from_unix_counts_refuse_what_from_utc_refuses() {
    for us in [
        -315_619_200_000_001_i64,
        -400_000_000_000_000,
        -265_680_000_020_000,
        -60_480_000_050_000,
    ] {
        assert!(TimeScales::from_utc_unix_microseconds(us).is_err(), "{us}");
        assert!(
            TimeScales::from_utc_unix_nanoseconds(i128::from(us) * 1_000).is_err(),
            "{us}"
        );
        assert!(
            UtcInstant::from_unix_microseconds(us)
                .try_time_scales()
                .is_some(),
            "{us}"
        );
    }
    assert!(TimeScales::from_utc_unix_seconds(-315_619_201).is_err());
    assert!(TimeScales::from_utc_unix_seconds(-315_619_200).is_ok());
}
