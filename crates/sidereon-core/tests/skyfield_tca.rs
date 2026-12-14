#![cfg(sidereon_repo_tests)]
//! Skyfield 1.54 searchlib.find_minima on TEME range.

use serde_json::Value;
use sidereon_core::astro::conjunction::PcMethod;
use sidereon_core::astro::sgp4::JulianDate;
use sidereon_core::astro::tca::{
    find_tca_candidates_between_tles, find_tca_conjunctions_between_tles,
    screen_tca_candidates_from_tle_catalog_parallel, screen_tca_candidates_from_tle_catalog_serial,
    screen_tca_conjunctions_from_tle_catalog_parallel,
    screen_tca_conjunctions_from_tle_catalog_serial, TcaError, TcaFinderOptions, TcaPcOptions,
    TcaTle, TcaWindow,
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
    let by_step = search(step);
    assert_eq!(by_step.len(), 1);
    step.time_tolerance_seconds = 0.001;
    assert_eq!(by_step, search(step));

    let mut tolerance = TcaFinderOptions::default();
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
fn distinct_dates_with_the_same_tt_cannot_bracket_a_minimum() {
    let rows = reference();
    let start = JulianDate(2_458_303.0, 0.0);
    let end = JulianDate(start.0, 1.0e-12);
    assert!(matches!(
        find_tca_candidates_between_tles(
            tle(&rows, "25544"),
            tle(&rows, "fast"),
            TcaWindow::new(start, end),
            TcaFinderOptions::default(),
        ),
        Err(TcaError::InvalidInput {
            field: "window_end",
            ..
        })
    ));
}
