#![cfg(sidereon_repo_tests)]
//! Skyfield 1.54 searchlib.find_minima on TEME range.

use serde_json::Value;
use sidereon_core::astro::conjunction::PcMethod;
use sidereon_core::astro::events::EventFinderError;
use sidereon_core::astro::sgp4::{Error as Sgp4Error, JulianDate, Satellite};
use sidereon_core::astro::tca::{
    find_tca_candidates_between_tles, find_tca_conjunctions_between_tles,
    screen_tca_candidates_from_tle_catalog_parallel, screen_tca_candidates_from_tle_catalog_serial,
    screen_tca_conjunctions_from_tle_catalog_parallel,
    screen_tca_conjunctions_from_tle_catalog_serial, TcaError, TcaFinderOptions, TcaObject,
    TcaPcOptions, TcaTle, TcaWindow,
};

fn reference() -> Value {
    let rows: Value = serde_json::from_str(include_str!("fixtures/skyfield_tca.json")).unwrap();
    assert_eq!(rows["skyfield"], "1.54");
    assert_eq!(rows["sgp4"], "2.22");
    rows
}

fn bits(value: &Value) -> u64 {
    u64::from_str_radix(value.as_str().unwrap(), 16).unwrap()
}

fn tle<'a>(rows: &'a Value, name: &str) -> TcaTle<'a> {
    let lines = &rows["tles"][name];
    TcaTle::new(lines[0].as_str().unwrap(), lines[1].as_str().unwrap())
}

fn case<'a>(rows: &'a Value, name: &str) -> &'a Value {
    rows["windows"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["name"] == name)
        .unwrap()
}

fn window(row: &Value) -> TcaWindow {
    let jd = |date: &Value| {
        JulianDate(
            f64::from_bits(bits(&date[0])),
            f64::from_bits(bits(&date[1])),
        )
    };
    TcaWindow::new(jd(&row["start"]), jd(&row["end"]))
}

#[test]
fn default_tca_matches_skyfield_minima() {
    let rows = reference();
    for row in rows["windows"].as_array().unwrap() {
        let name = row["name"].as_str().unwrap();
        let primary = tle(&rows, row["pair"][0].as_str().unwrap());
        let secondary = tle(&rows, row["pair"][1].as_str().unwrap());
        let candidates = find_tca_candidates_between_tles(
            primary,
            secondary,
            window(row),
            TcaFinderOptions::default(),
        )
        .unwrap();
        let events = row["events"].as_array().unwrap();
        assert_eq!(candidates.len(), events.len(), "{name}");
        for (candidate, event) in candidates.iter().zip(events) {
            let check = |value: f64, expected: &Value, field: &str| {
                assert_eq!(value.to_bits(), bits(expected), "{name} {field}");
            };
            check(candidate.tca_time.0, &event["jd"][0], "whole");
            check(candidate.tca_time.1, &event["jd"][1], "fraction");
            check(
                candidate.tca_seconds_since_window_start,
                &event["seconds"],
                "seconds",
            );
            check(candidate.miss_distance_km, &event["km"], "range");
            for i in 0..3 {
                check(
                    candidate.relative_position_km[i],
                    &event["position"][i],
                    "position",
                );
                check(
                    candidate.relative_velocity_km_s[i],
                    &event["velocity"][i],
                    "velocity",
                );
            }
        }
    }
}

#[test]
fn default_screening_and_conjunctions_use_the_same_minima() {
    let rows = reference();
    let primary = tle(&rows, "25544");
    let close = tle(&rows, "fast");
    let far = tle(&rows, "opposite");
    let row = case(&rows, "coplanar");
    let window = window(row);
    let limit = f64::from_bits(bits(&row["events"][0]["km"]));
    let options = TcaFinderOptions::default();
    let pc = TcaPcOptions::new(0.02, PcMethod::Alfano2005);
    let pair = find_tca_conjunctions_between_tles(primary, close, window, options, pc).unwrap();
    assert_eq!(pair.len(), 1);
    assert_eq!(
        pair[0].candidate.miss_distance_km.to_bits(),
        limit.to_bits()
    );

    let catalog = [far, close, primary, close];
    for screen in [
        screen_tca_conjunctions_from_tle_catalog_serial,
        screen_tca_conjunctions_from_tle_catalog_parallel,
    ] {
        let hits = screen(primary, &catalog, window, limit, options, pc).unwrap();
        assert_eq!(hits.len(), 2);
        for (hit, index) in hits.iter().zip([1, 3]) {
            assert_eq!(hit.secondary_index, index);
            assert_eq!(hit.conjunction, pair[0]);
        }
        let below = f64::from_bits(limit.to_bits() - 1);
        assert!(screen(primary, &catalog, window, below, options, pc)
            .unwrap()
            .is_empty());
    }
}

#[test]
fn tca_controls_reject_negative_and_nonfinite_values() {
    let rows = reference();
    let satellite = tle(&rows, "25544");
    let start = window(&rows["windows"][0]).start;
    let empty = TcaWindow::new(start, start);
    let search = |options| find_tca_candidates_between_tles(satellite, satellite, empty, options);
    for (step, tolerance) in [
        (0.0, -1.0),
        (f64::NAN, 0.0),
        (-1.0, 1.0),
        (60.0, -1.0),
        (f64::NAN, 1.0),
        (60.0, f64::INFINITY),
    ] {
        let mut options = TcaFinderOptions::default();
        options.coarse_step_seconds = step;
        options.time_tolerance_seconds = tolerance;
        assert!(matches!(
            search(options),
            Err(TcaError::InvalidInput { .. })
        ));
    }
    assert!(search(TcaFinderOptions::default()).unwrap().is_empty());
}

#[test]
fn single_tca_control_uses_the_other_scan_default() {
    let rows = reference();
    let window = window(case(&rows, "coplanar"));
    let search = |options| {
        find_tca_candidates_between_tles(tle(&rows, "25544"), tle(&rows, "fast"), window, options)
            .unwrap()
    };
    let mut step = TcaFinderOptions::default();
    step.coarse_step_seconds = 30.0;
    step.time_tolerance_seconds = 0.0;
    let by_step = search(step);
    assert_eq!(by_step.len(), 1);
    step.time_tolerance_seconds = 0.001;
    assert_eq!(by_step, search(step));

    let mut tolerance = TcaFinderOptions::default();
    tolerance.coarse_step_seconds = 0.0;
    tolerance.time_tolerance_seconds = 0.01;
    let by_tolerance = search(tolerance);
    assert_eq!(by_tolerance.len(), 1);
    tolerance.coarse_step_seconds = 60.0;
    assert_eq!(by_tolerance, search(tolerance));
}

#[test]
fn positive_tca_controls_keep_the_one_sided_minimum() {
    let rows = reference();
    let row = case(&rows, "after");
    assert!(row["events"].as_array().unwrap().is_empty());
    let mut options = TcaFinderOptions::default();
    options.coarse_step_seconds = 60.0;
    options.time_tolerance_seconds = 0.001;
    let candidates = find_tca_candidates_between_tles(
        tle(&rows, "25544"),
        tle(&rows, "fast"),
        window(row),
        options,
    )
    .unwrap();
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0].tca_seconds_since_window_start, 0.0);
}

#[test]
fn skyfield_minimum_at_window_end_is_included() {
    check_fixture_minimum("station_end");
}

#[test]
fn skyfield_minimum_just_before_split_window_end_is_included() {
    check_fixture_minimum("station_split_end");
}

fn check_fixture_minimum(name: &str) {
    let rows = reference();
    let row = case(&rows, name);
    let pair = &row["pair"];
    let events = row["events"].as_array().unwrap();
    assert_eq!(events.len(), 1, "{name}");
    let event = &events[0];
    check_admitted_minimum(
        tle(&rows, pair[0].as_str().unwrap()),
        tle(&rows, pair[1].as_str().unwrap()),
        window(row),
        [
            bits(&event["jd"][0]),
            bits(&event["jd"][1]),
            bits(&event["seconds"]),
            bits(&event["km"]),
        ],
    );
}

#[test]
fn skyfield_minimum_at_window_start_is_included() {
    check_fixture_minimum("start");
}

#[test]
fn skyfield_minimum_before_resplit_window_start_keeps_negative_elapsed_time() {
    let rows = reference();
    let event = &case(&rows, "start_resplit")["events"][0];
    // Skyfield admits the minimum by its binary64 TT date, which precedes
    // the split TT start of the same UTC instant by about 5.96 µs.
    assert!(f64::from_bits(bits(&event["seconds"])) < 0.0);
    check_fixture_minimum("start_resplit");
}

fn check_admitted_minimum(
    primary: TcaTle<'_>,
    secondary: TcaTle<'_>,
    interval: TcaWindow,
    expected: [u64; 4],
) {
    let options = TcaFinderOptions::default();
    let candidates =
        find_tca_candidates_between_tles(primary, secondary, interval, options).unwrap();
    let [serial, parallel] = [
        screen_tca_candidates_from_tle_catalog_serial,
        screen_tca_candidates_from_tle_catalog_parallel,
    ]
    .map(|screen| screen(primary, &[secondary], interval, 50_000.0, options).unwrap());
    assert_eq!(
        [candidates.len(), serial.len(), parallel.len()],
        [1, 1, 1],
        "{interval:?}"
    );
    let actual = [candidates[0], serial[0].candidate, parallel[0].candidate].map(|candidate| {
        [
            candidate.tca_time.0.to_bits(),
            candidate.tca_time.1.to_bits(),
            candidate.tca_seconds_since_window_start.to_bits(),
            candidate.miss_distance_km.to_bits(),
        ]
    });
    assert_eq!(actual, [expected; 3], "{interval:?}");
}

#[test]
fn split_bounds_exclude_minima_on_the_same_tt_grid_point() {
    let rows = reference();
    let mut left = window(case(&rows, "start"));
    let mut right = window(case(&rows, "end"));
    left.start.1 += 1.0e-10;
    right.end.1 -= 1.0e-10;
    for interval in [left, right] {
        let events = find_tca_candidates_between_tles(
            tle(&rows, "25544"),
            tle(&rows, "fast"),
            interval,
            TcaFinderOptions::default(),
        )
        .unwrap();
        assert!(events.is_empty(), "{interval:?} {events:?}");
    }
}

#[test]
fn split_utc_start_excludes_earlier_minimum() {
    check_utc_exclusion("split_start");
}

#[test]
fn leap_second_excludes_minimum_past_midnight() {
    check_utc_exclusion("leap_end");
}

fn check_utc_exclusion(name: &str) {
    let rows = reference();
    let primary = tle(&rows, "25544");
    let secondary = tle(&rows, "fast");
    let options = TcaFinderOptions::default();
    let row = rows["outside_utc"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["name"] == name)
        .unwrap();
    let interval = window(row);
    assert_eq!(row["events"].as_array().unwrap().len(), 1);
    let events = find_tca_candidates_between_tles(primary, secondary, interval, options).unwrap();
    assert!(events.is_empty(), "{interval:?} {events:?}");
    for screen in [
        screen_tca_candidates_from_tle_catalog_serial,
        screen_tca_candidates_from_tle_catalog_parallel,
    ] {
        let hits = screen(primary, &[secondary], interval, 50_000.0, options).unwrap();
        assert!(hits.is_empty(), "{interval:?} {hits:?}");
    }
}

#[test]
fn flat_minimum_screening_uses_the_midpoint_norm() {
    let rows = reference();
    let row = case(&rows, "flat_midpoint");
    let primary = tle(&rows, "25544");
    let secondary = tle(&rows, "opposite");
    let options = TcaFinderOptions::default();
    let event = &row["events"][0];
    let sampled = f64::from_bits(bits(&event["sampled_km"]));
    let norm = f64::from_bits(bits(&event["km"]));
    assert!(sampled < norm);
    for screen in [
        screen_tca_candidates_from_tle_catalog_serial,
        screen_tca_candidates_from_tle_catalog_parallel,
    ] {
        let hits = |limit| screen(primary, &[secondary], window(row), limit, options).unwrap();
        assert!(hits(sampled).is_empty());
        let at_norm = hits(norm);
        assert_eq!(at_norm.len(), 1);
        assert_eq!(
            at_norm[0].candidate.miss_distance_km.to_bits(),
            norm.to_bits()
        );
    }
}

#[test]
fn fixed_step_scan_after_decay_beyond_window_end() {
    let rows = reference();
    check_scan_recovery(
        DECAYING,
        tle(&rows, "08195"),
        since_epoch(DECAYING, 0.0, 3000.0),
        &[[
            0x4142_b863_c000_0000,
            0x3fa5_2798_7e8b_5388,
            0x409c_9ba5_712e_bf13,
            0x40dd_add9_07da_39e1,
        ]],
    );
}

#[test]
fn screening_uses_fixed_step_scan_only_for_the_pair_with_exterior_decay() {
    let rows = reference();
    let primary = tle(&rows, "08195");
    let healthy = tle(&rows, "25544");
    let interval = since_epoch(DECAYING, 0.0, 3000.0);
    let options = TcaFinderOptions::default();
    let mut scan = options;
    scan.coarse_step_seconds = 60.0;
    scan.time_tolerance_seconds = 0.001;
    let search = |secondary, options| {
        find_tca_candidates_between_tles(primary, secondary, interval, options).unwrap()
    };
    let skyfield = search(healthy, options);
    assert_ne!(skyfield, search(healthy, scan));
    let expected: Vec<_> = search(DECAYING, scan)
        .into_iter()
        .map(|candidate| (0, candidate))
        .chain(skyfield.into_iter().map(|candidate| (1, candidate)))
        .collect();
    for screen in [
        screen_tca_candidates_from_tle_catalog_serial,
        screen_tca_candidates_from_tle_catalog_parallel,
    ] {
        let hits = screen(primary, &[DECAYING, healthy], interval, 50_000.0, options).unwrap();
        let actual: Vec<_> = hits
            .iter()
            .map(|hit| (hit.secondary_index, hit.candidate))
            .collect();
        assert_eq!(actual, expected);
    }
}

#[test]
fn fixed_step_scan_after_decay_during_refinement_before_window_start() {
    let rows = reference();
    let primary = TcaTle::new(
        "1 28872U 05037B   05333.02012661  .25992681  00000-0  00000-0 0  1538",
        "2 28872  96.4736 157.9986 0241000 244.0492 110.6523 16.46015938 10700",
    );
    check_scan_recovery(
        primary,
        tle(&rows, "25544"),
        since_epoch(primary, 24_699.0, 3500.0),
        &[
            [
                0x4142_b863_c000_0000,
                0x3fd3_a0dc_2ea2_b71d,
                0x404e_2c5a_67b5_0b7c,
                0x40c3_0b06_aa7e_3f4c,
            ],
            [
                0x4142_b863_c000_0000,
                0x3fd5_9ff0_2185_0b97,
                0x40a5_86f7_cf49_e72a,
                0x40c2_901b_e70b_4950,
            ],
        ],
    );
}

#[test]
fn decay_at_window_end_returns_propagation_error() {
    let rows = reference();
    let secondary = tle(&rows, "08195");
    let interval = since_epoch(DECAYING, 0.0, 3100.0);
    let options = TcaFinderOptions::default();
    let error = TcaError::Propagate {
        object: TcaObject::Primary,
        source: Sgp4Error::Sgp4 { code: 6 },
    };
    assert_eq!(
        find_tca_candidates_between_tles(DECAYING, secondary, interval, options).unwrap_err(),
        error
    );
    for screen in [
        screen_tca_candidates_from_tle_catalog_serial,
        screen_tca_candidates_from_tle_catalog_parallel,
    ] {
        assert_eq!(
            screen(DECAYING, &[secondary], interval, 50_000.0, options).unwrap_err(),
            error
        );
    }
}

#[test]
fn fixed_step_scan_when_tt_sample_lands_past_split_utc_end() {
    let rows = reference();
    let satellite =
        Satellite::from_tle(DECAYING_AT_SPLIT_END.line1, DECAYING_AT_SPLIT_END.line2).unwrap();
    let interval = TcaWindow::new(satellite.epoch_jd(), SPLIT_END);
    check_scan_recovery(
        DECAYING_AT_SPLIT_END,
        tle(&rows, "25544"),
        interval,
        &[
            [
                0x4142_b863_c000_0000,
                0x3f97_b761_1f60_9aec,
                0x4070_6200_0f94_bc5f,
                0x40c2_f8b9_7f73_606e,
            ],
            [
                0x4142_b863_c000_0000,
                0x3fac_30e4_236e_fa88,
                0x40a7_9493_813a_78b8,
                0x40c3_30f7_c97f_b1e6,
            ],
        ],
    );
}

#[test]
fn fixed_step_scan_keeps_one_sided_minimum_near_decay() {
    let rows = reference();
    check_scan_recovery(
        DECAYING,
        tle(&rows, "25544"),
        since_epoch(DECAYING, 0.0, 3018.4),
        &[
            [
                0x4142_b863_c000_0000,
                0x3f97_b75c_4ccd_dfe0,
                0x4070_61ea_2b1b_31eb,
                0x40c2_f8b9_d0ed_95c3,
            ],
            [
                0x4142_b863_c000_0000,
                0x3fac_310f_4328_a9d2,
                0x40a7_94cc_cccc_cccc,
                0x40c3_30f8_10c4_66a3,
            ],
        ],
    );
}

#[test]
fn fixed_step_scan_when_leap_second_sample_lands_past_utc_end() {
    let rows = reference();
    let primary = TcaTle::new(
        "1 28872U 05037B   16366.96423495  .25992681  00000-0  24476-3 0  1536",
        DECAYING.line2,
    );
    let interval = TcaWindow::new(
        JulianDate(2_457_754.5, -1.0 / 86_400.0),
        JulianDate(2_457_754.5, 0.0),
    );
    check_scan_recovery(
        primary,
        tle(&rows, "25544"),
        interval,
        &[[
            0x4142_c04d_4000_0000,
            0x0000_0000_0000_0000,
            0x3ff0_0000_0000_0000,
            0x40c5_5608_4120_4eec,
        ]],
    );
}

#[test]
fn fixed_step_scan_keeps_minimum_in_last_80_microseconds() {
    let rows = reference();
    let interval = TcaWindow::new(
        JulianDate(SPLIT_END.0, SPLIT_END.1 - 80.0e-6 / 86_400.0),
        SPLIT_END,
    );
    check_scan_recovery(
        DECAYING_AT_SPLIT_END,
        tle(&rows, "25544"),
        interval,
        &[[
            0x4142_b863_c000_0000,
            0x3fac_9df6_b77f_c573,
            0x0000_0000_0000_0000,
            0x40c3_3c52_5c78_9c31,
        ]],
    );
}

const DECAYING: TcaTle<'static> = TcaTle::new(
    "1 28872U 05037B   05333.02012661  .25992681  00000-0  24476-3 0  1534",
    "2 28872  96.4736 157.9986 0303955 244.0492 110.6523 16.46015938 10708",
);

const DECAYING_AT_SPLIT_END: TcaTle<'static> = TcaTle::new(
    "1 28872U 05037B   05333.02012662  .25992681  00000-0  24476-3 0  1535",
    DECAYING.line2,
);

const SPLIT_END: JulianDate = JulianDate(2_453_703.5, 0.0558926686007471);

fn since_epoch(tle: TcaTle<'_>, start: f64, duration: f64) -> TcaWindow {
    let epoch = Satellite::from_tle(tle.line1, tle.line2)
        .unwrap()
        .epoch_jd();
    let start = TcaWindow::from_start_and_duration_seconds(epoch, start)
        .unwrap()
        .end;
    TcaWindow::from_start_and_duration_seconds(start, duration).unwrap()
}

fn check_scan_recovery(
    primary: TcaTle<'_>,
    secondary: TcaTle<'_>,
    interval: TcaWindow,
    expected: &[[u64; 4]],
) {
    let options = TcaFinderOptions::default();
    let candidates =
        find_tca_candidates_between_tles(primary, secondary, interval, options).unwrap();
    let [serial, parallel] = [
        screen_tca_candidates_from_tle_catalog_serial,
        screen_tca_candidates_from_tle_catalog_parallel,
    ]
    .map(|screen| screen(primary, &[secondary], interval, 50_000.0, options).unwrap());
    assert_eq!(
        [candidates.len(), serial.len(), parallel.len()],
        [expected.len(); 3],
        "{interval:?}"
    );
    // Regression locks for the fixed-step scan at 60 s and 0.001 s.
    for (index, expected) in expected.iter().enumerate() {
        let actual = [
            candidates[index],
            serial[index].candidate,
            parallel[index].candidate,
        ]
        .map(|candidate| {
            [
                candidate.tca_time.0.to_bits(),
                candidate.tca_time.1.to_bits(),
                candidate.tca_seconds_since_window_start.to_bits(),
                candidate.miss_distance_km.to_bits(),
            ]
        });
        assert_eq!(actual, [*expected; 3], "{interval:?}");
    }
}

#[test]
fn collapsed_tt_window_uses_the_fixed_step_scan() {
    let rows = reference();
    let primary = tle(&rows, "25544");
    let secondary = tle(&rows, "fast");
    // An 86 ns window whose ends give one binary64 TT date, which
    // Skyfield's find_minima rejects. Regression lock: the range falls
    // across the window, so the scan keeps the one-sided minimum at its end.
    let start = JulianDate(2_458_303.0, 0.0);
    let interval = TcaWindow::new(start, JulianDate(start.0, 1.0e-12));
    check_scan_recovery(
        primary,
        secondary,
        interval,
        &[[
            0x4142_c15f_8000_0000,
            0x3d71_9799_812d_ea11,
            0x3e77_315c_dfce_0815,
            0x4097_518f_0aa8_c18e,
        ]],
    );
    let mut scan = TcaFinderOptions::default();
    scan.coarse_step_seconds = 60.0;
    scan.time_tolerance_seconds = 0.001;
    assert_eq!(
        find_tca_candidates_between_tles(primary, secondary, interval, scan).unwrap(),
        find_tca_candidates_between_tles(primary, secondary, interval, TcaFinderOptions::default())
            .unwrap()
    );
}

#[test]
fn long_window_returns_too_many_samples() {
    let rows = reference();
    let row = &rows["long_window"];
    // Skyfield finds 96,701 minima here. The default search refuses windows
    // longer than 1,000,000 grid steps.
    assert_eq!(row["count"], 96_701);
    let error = find_tca_candidates_between_tles(
        tle(&rows, "25544"),
        tle(&rows, "fast"),
        window(row),
        TcaFinderOptions::default(),
    )
    .unwrap_err();
    assert_eq!(
        error,
        TcaError::EventFinder(EventFinderError::InvalidInput {
            field: "step_seconds",
            reason: "too many samples",
        })
    );
}
