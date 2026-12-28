//! Tests over public products.
//!
//! - `IGS0OPSFIN_2024{004,005,006}0000_01D_15M_ORB_G03_G04_G05.SP3`: IGS final
//!   orbits of 2024-01-04 to 2024-01-06, satellites G03, G04 and G05.
//! - `BRDC00IGS_R_20240050000_01D_MN_G03_G04_G05.rnx`: the IGS broadcast
//!   navigation file of 2024-01-05, the same three satellites.
//! - `GRG0MGXFIN_20201760000_01D_15M_ORB.SP3`: the CNES/CLS final orbits of
//!   2020-06-24, all constellations, every 15 minutes.
//! - `BRDM00DLR_S_20201760000_01D_MN.rnx`: the DLR broadcast navigation file
//!   of 2020-06-24, all constellations.
//!
//! G03 (SVN69) was repositioned on 2024-01-05. NANU 2023075 forecast the
//! delta-V outage for 07:45 to 19:45 UTC and NANU 2024001 states the satellite
//! was unusable from 07:48 to 12:31 UTC. The IGS final products hold its
//! orbit until 09:00 GPS time that day and again from the next day, with no
//! clock on the day and no maneuver flag. BeiDou C03, a geostationary
//! satellite, was marked unhealthy from 08:00 to 13:00 BDT on 2020-06-24 and
//! returned on an orbit 3.5 km lower.

use super::broadcast::{analyze_data_sets, data_set_step, data_set_timeline, satellite_data_sets};
use super::orbit::gap_fit_rms_m;
use super::*;
use crate::astro::error::PropagationError;
use crate::astro::forces::{SpaceWeather, SpaceWeatherSource, SphericalHarmonicGravityConfig};
use crate::astro::frames::orientation::{EarthOrientation, EarthOrientationProvider};
use crate::astro::frames::transforms::FrameTransformError;
use crate::astro::frames::TdbEarthOrientationProvider;
use crate::astro::propagator::{
    ForceModelKind, IntegrationMethod, IntegratorKind, PropagationContext,
};
use crate::astro::time::civil::j2000_seconds;
use crate::astro::time::ValidityMode;
use crate::ephemeris::BroadcastEphemeris;
use crate::orbit_determination::options_tests::{
    drag, refused_options, unusable_fixed_weather, with_components, with_estimator, Refused,
};
use crate::orbit_determination::{OrbitFitEstimator, OrbitFitOptions};
use crate::sp3::{OrbitResidualTolerance, Sp3};
use std::sync::Arc;

const SP3_004: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/sp3/IGS0OPSFIN_20240040000_01D_15M_ORB_G03_G04_G05.SP3"
));
const SP3_005: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/sp3/IGS0OPSFIN_20240050000_01D_15M_ORB_G03_G04_G05.SP3"
));
const SP3_006: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/sp3/IGS0OPSFIN_20240060000_01D_15M_ORB_G03_G04_G05.SP3"
));
const ULTRA_1800: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/sp3/IGS0OPSULT_20261311800_02D_15M_ORB_2245_0415.SP3"
));
const ULTRA_0000: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/sp3/IGS0OPSULT_20261320000_02D_15M_ORB_2145_0415.SP3"
));
const GRG_2020: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3"
));
const NAV_005: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/nav/BRDC00IGS_R_20240050000_01D_MN_G03_G04_G05.rnx"
));
const NAV_2020: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/nav/BRDM00DLR_S_20201760000_01D_MN.rnx"
));
const SEED_ORACLE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/rtk/rtklib_ephpos_post_event_seed.json"
));

/// GPS minus UTC in January 2024, seconds.
const LEAP_S: f64 = 18.0;

fn gps(prn: u8) -> GnssSatelliteId {
    GnssSatelliteId::new(GnssSystem::Gps, prn).unwrap()
}

fn sat(system: GnssSystem, prn: u8) -> GnssSatelliteId {
    GnssSatelliteId::new(system, prn).unwrap()
}

/// Seconds since J2000 of a civil epoch of January 2024.
fn jan(day: i32, hour: i32, minute: i32, second: f64) -> f64 {
    j2000_seconds(2024, 1, day, hour, minute, second)
}

/// Minutes into the day of an SP3 epoch line, or `None` for any other line.
fn epoch_minutes(line: &str) -> Option<u32> {
    let fields: Vec<&str> = line.strip_prefix("*  ")?.split_whitespace().collect();
    Some(fields[3].parse::<u32>().unwrap() * 60 + fields[4].parse::<u32>().unwrap())
}

/// `text` with every position record of `prn` replaced by `map` of the
/// record's minutes into the day and its line.
fn map_records(text: &str, prn: u8, map: impl Fn(u32, &str) -> String) -> String {
    let token = format!("PG{prn:02}");
    let mut minutes = 0;
    let mut out = String::new();
    for line in text.lines() {
        if let Some(epoch) = epoch_minutes(line) {
            minutes = epoch;
        }
        if line.starts_with(&token) {
            out.push_str(&map(minutes, line));
        } else {
            out.push_str(line);
        }
        out.push('\n');
    }
    out
}

/// `text` with every position record of `prn` at an epoch `select` accepts
/// passed through `edit`.
fn edit_records(
    text: &str,
    prn: u8,
    select: impl Fn(u32) -> bool,
    edit: impl Fn(&str) -> String,
) -> String {
    map_records(text, prn, |minutes, line| {
        if select(minutes) {
            edit(line)
        } else {
            line.to_string()
        }
    })
}

/// `text` with the X coordinate of every position record of `prn` moved by
/// `shift_mm` of the record's minutes into the day, millimeters: the unit of
/// the last digit of an SP3 coordinate.
fn moved_x(text: &str, prn: u8, shift_mm: impl Fn(u32) -> i64) -> String {
    map_records(text, prn, |minutes, line| match shift_mm(minutes) {
        0 => line.to_string(),
        shift_mm => shifted_x(line, shift_mm as f64 * 1.0e-6),
    })
}

/// X displacement of a velocity change of `rate_mm_s` with a step of
/// `step_mm`, `changed_at_s` seconds into the day, at `minutes` into the day,
/// millimeters.
fn changed_mm(minutes: u32, changed_at_s: i64, step_mm: i64, rate_mm_s: i64) -> i64 {
    let elapsed_s = 60 * i64::from(minutes) - changed_at_s;
    if elapsed_s >= 0 {
        step_mm + rate_mm_s * elapsed_s
    } else {
        0
    }
}

/// Regression lock: a value this crate computes, pinned to its bits.
#[track_caller]
fn assert_bits(actual: f64, bits: u64) {
    assert_eq!(
        actual.to_bits(),
        bits,
        "{actual:?} is {:#018x}",
        actual.to_bits()
    );
}

/// A record with no orbit and no clock, as a product writes a satellite it
/// leaves out at an epoch.
fn missing(line: &str) -> String {
    format!(
        "{}      0.000000      0.000000      0.000000 999999.999999",
        &line[..4]
    )
}

/// The record with `flag` in the 1-based column `column`.
fn flagged(line: &str, column: usize, flag: char) -> String {
    let mut bytes: Vec<u8> = format!("{line:<80}").into_bytes();
    bytes[column - 1] = flag as u8;
    String::from_utf8(bytes).unwrap()
}

/// The record with its X coordinate moved by `shift_km`.
fn shifted_x(line: &str, shift_km: f64) -> String {
    let x: f64 = line[4..18].trim().parse().unwrap();
    format!("{}{:14.6}{}", &line[..4], x + shift_km, &line[18..])
}

fn products() -> [Sp3; 3] {
    [SP3_004, SP3_005, SP3_006].map(|text| Sp3::parse_str(text).unwrap())
}

fn event(kind: SatelliteEventKind, start: f64, end: Option<f64>) -> SatelliteEvent {
    SatelliteEvent::new(gps(1), kind, start, end, Vec::new())
}

/// The bounds of every event of a timeline.
fn intervals(timeline: &SatelliteTimeline) -> Vec<(f64, Option<f64>)> {
    timeline
        .events
        .iter()
        .map(|event| (event.start_j2000_s, event.end_j2000_s))
        .collect()
}

/// The untested spans of a timeline.
fn spans(timeline: &SatelliteTimeline) -> Vec<(f64, f64, UntestedReason)> {
    timeline
        .untested
        .iter()
        .map(|span| (span.start_j2000_s, span.end_j2000_s, span.reason))
        .collect()
}

/// The spans the hold-out predictions leave at the two ends of a one-day
/// product of 96 epochs on day `day` of January 2024: ten intervals each.
fn day_run_ends(day: i32) -> [(f64, f64, UntestedReason); 2] {
    [
        (
            jan(day, 0, 0, 0.0),
            jan(day, 2, 30, 0.0),
            UntestedReason::RunEnd,
        ),
        (
            jan(day, 21, 15, 0.0),
            jan(day, 23, 45, 0.0),
            UntestedReason::RunEnd,
        ),
    ]
}

/// The orbit timeline of G04 in one day-004 product, without the arc fit.
fn day4_g04(text: &str) -> SatelliteTimeline {
    let product = Sp3::parse_str(text).unwrap();
    let options = Sp3OrbitEventOptions {
        satellites: SatelliteSelection::Satellites(vec![gps(4)]),
        gap_fit: None,
        ..Sp3OrbitEventOptions::default()
    };
    let report = sp3_orbit_events(&[&product], &options).unwrap();
    report.timeline(gps(4)).unwrap().clone()
}

#[test]
fn event_free_arcs_end_at_the_events_of_their_target() {
    use SatelliteEventKind::{ClockJump, Maneuver, Outage};
    let timeline = SatelliteTimeline::new(
        gps(1),
        0.0,
        1000.0,
        vec![
            event(ClockJump, 600.0, Some(700.0)),
            event(Maneuver, 100.0, Some(200.0)),
            event(Outage, 800.0, Some(850.0)),
            event(Maneuver, 200.0, Some(300.0)),
        ],
        Vec::new(),
    );
    let arcs = |target| -> Vec<(f64, f64)> {
        timeline
            .event_free_arcs(target)
            .iter()
            .map(|arc| (arc.start_j2000_s, arc.end_j2000_s))
            .collect()
    };
    // The two maneuvers touch at 200 s: one usable epoch lies between them.
    assert_eq!(
        arcs(FitTarget::Orbit),
        [
            (0.0, 100.0),
            (200.0, 200.0),
            (300.0, 800.0),
            (850.0, 1000.0)
        ]
    );
    assert_eq!(
        arcs(FitTarget::Clock),
        [(0.0, 600.0), (700.0, 800.0), (850.0, 1000.0)]
    );
    assert_eq!(
        arcs(FitTarget::OrbitAndClock),
        [
            (0.0, 100.0),
            (200.0, 200.0),
            (300.0, 600.0),
            (700.0, 800.0),
            (850.0, 1000.0)
        ]
    );
    assert_eq!(
        timeline.event_free_arcs(FitTarget::Orbit)[1].duration_s(),
        0.0
    );

    // Clean history runs to the next event of any kind, or to the last epoch.
    let history: Vec<Option<f64>> = (0..5)
        .map(|index| timeline.clean_history_after_s(index))
        .collect();
    assert_eq!(
        history,
        [Some(0.0), Some(300.0), Some(100.0), Some(150.0), None]
    );
    assert_eq!(timeline.events_of(Maneuver).count(), 2);
}

#[test]
fn an_event_with_no_end_closes_the_arcs() {
    let timeline = SatelliteTimeline::new(
        gps(1),
        0.0,
        1000.0,
        vec![
            event(SatelliteEventKind::Outage, 400.0, None),
            event(SatelliteEventKind::Maneuver, -50.0, Some(100.0)),
        ],
        Vec::new(),
    );
    let arcs = timeline.event_free_arcs(FitTarget::Orbit);
    assert_eq!(arcs.len(), 1);
    assert_eq!((arcs[0].start_j2000_s, arcs[0].end_j2000_s), (100.0, 400.0));
    assert_eq!(timeline.clean_history_after_s(0), Some(300.0));
    assert_eq!(timeline.clean_history_after_s(1), None);
}

#[test]
fn overlapping_events_join_and_an_outage_joins_what_explains_it() {
    use SatelliteEventKind::{ClockJump, Maneuver, Outage};
    let flag = EventEvidence::Sp3ManeuverFlag { records: 1 };
    let health = EventEvidence::BroadcastHealth {
        health: 63,
        records: 4,
    };
    let mut gap = event(Maneuver, 300.0, Some(900.0));
    gap.evidence.push(flag);
    let mut outage = event(Outage, 200.0, Some(500.0));
    outage.evidence.push(health);
    let timeline = SatelliteTimeline::new(
        gps(1),
        0.0,
        1000.0,
        vec![
            gap,
            outage,
            event(ClockJump, 250.0, Some(260.0)),
            event(Outage, 950.0, Some(960.0)),
        ],
        Vec::new(),
    );
    // The outage overlaps the maneuver and the clock jump and joins both; the
    // later outage overlaps nothing and stays.
    let summary: Vec<_> = timeline
        .events
        .iter()
        .map(|event| (event.kind, event.start_j2000_s, event.end_j2000_s))
        .collect();
    assert_eq!(
        summary,
        [
            (Maneuver, 200.0, Some(900.0)),
            (ClockJump, 200.0, Some(500.0)),
            (Outage, 950.0, Some(960.0)),
        ]
    );
    assert_eq!(timeline.events[0].evidence, [flag, health]);
    assert_eq!(timeline.events[1].evidence, [health]);
    assert_eq!(timeline.events[0].size(), None);

    // The clock jump ends at 500 s inside the maneuver, which runs to 900 s:
    // no clean history follows it. The maneuver has 50 s before the outage
    // and the outage 40 s before the data ends.
    let history: Vec<Option<f64>> = (0..3)
        .map(|index| timeline.clean_history_after_s(index))
        .collect();
    assert_eq!(history, [Some(50.0), Some(0.0), Some(40.0)]);
    let joint = timeline.event_free_arcs(FitTarget::OrbitAndClock);
    assert_eq!(
        joint
            .iter()
            .map(|arc| (arc.start_j2000_s, arc.end_j2000_s))
            .collect::<Vec<_>>(),
        [(0.0, 200.0), (900.0, 950.0), (960.0, 1000.0)]
    );
}

#[test]
fn clean_history_does_not_run_through_an_event_still_in_progress() {
    // G04 flagged as maneuvering from 15:00 to 16:00 of day 004. Its clock
    // has one difference past five times its noise between 15:30 and 15:45,
    // inside the flagged run.
    let day4 = edit_records(
        SP3_004,
        4,
        |minutes| (15 * 60..=16 * 60).contains(&minutes),
        |line| flagged(line, 79, 'M'),
    );
    let parsed = [
        Sp3::parse_str(&day4).unwrap(),
        Sp3::parse_str(SP3_005).unwrap(),
        Sp3::parse_str(SP3_006).unwrap(),
    ];
    let refs: Vec<&Sp3> = parsed.iter().collect();
    let orbit = sp3_orbit_events(&refs, &Sp3OrbitEventOptions::default()).unwrap();
    let clock = sp3_clock_events(&refs, &ClockJumpOptions::default()).unwrap();
    let combined = orbit.combine(clock).unwrap();
    let g04 = combined.timeline(gps(4)).unwrap();
    let found: Vec<_> = g04
        .events
        .iter()
        .map(|event| (event.kind, event.start_j2000_s, event.end_j2000_s))
        .collect();
    assert_eq!(
        found,
        [
            (
                SatelliteEventKind::Maneuver,
                jan(4, 14, 45, 0.0),
                Some(jan(4, 16, 0, 0.0))
            ),
            (
                SatelliteEventKind::ClockJump,
                jan(4, 15, 30, 0.0),
                Some(jan(4, 15, 45, 0.0))
            ),
        ]
    );
    // The clock jump ends at 15:45 with the maneuver still in progress.
    assert_eq!(g04.clean_history_after_s(1), Some(0.0));
    // From 16:00 of day 004 to 23:45 of day 006.
    assert_eq!(g04.clean_history_after_s(0), Some(200_700.0));
    let joint = g04.event_free_arcs(FitTarget::OrbitAndClock);
    assert_eq!(joint.len(), 2);
    assert_eq!(joint[1].start_j2000_s, jan(4, 16, 0, 0.0));
    assert_eq!(joint[1].duration_s(), 200_700.0);
}

#[test]
fn reports_in_different_time_scales_are_not_combined() {
    let gpst = SatelliteEventReport::new(TimeScale::Gpst, BTreeMap::new());
    let utc = SatelliteEventReport::new(TimeScale::Utc, BTreeMap::new());
    assert_eq!(
        gpst.combine(utc),
        Err(SatelliteEventError::MixedTimeScales {
            first: TimeScale::Gpst,
            other: TimeScale::Utc,
        })
    );
    assert_eq!(
        sp3_orbit_events(&[], &Sp3OrbitEventOptions::default()),
        Err(SatelliteEventError::NoProducts)
    );
}

#[test]
fn sp3_maneuver_flags_place_the_event_after_the_epoch_before_the_run() {
    // G04 flagged at 03:00, 03:15 and 03:30 of day 005 and at the first epoch
    // of day 006. The positions are the product's own, so no other test fires.
    let day5 = edit_records(
        SP3_005,
        4,
        |minutes| (180..=210).contains(&minutes),
        |line| flagged(line, 79, 'M'),
    );
    let day6 = edit_records(
        SP3_006,
        4,
        |minutes| minutes == 0,
        |line| flagged(line, 79, 'M'),
    );
    let parsed = [
        Sp3::parse_str(SP3_004).unwrap(),
        Sp3::parse_str(&day5).unwrap(),
        Sp3::parse_str(&day6).unwrap(),
    ];
    // Given out of order: the series is ranked by first epoch.
    let report = sp3_orbit_events(
        &[&parsed[2], &parsed[0], &parsed[1]],
        &Sp3OrbitEventOptions::default(),
    )
    .unwrap();
    assert_eq!(report.time_scale, TimeScale::Gpst);
    let timeline = report.timeline(gps(4)).unwrap();
    let found: Vec<_> = timeline
        .events
        .iter()
        .map(|event| {
            (
                event.kind,
                event.start_j2000_s,
                event.end_j2000_s,
                event.evidence.clone(),
            )
        })
        .collect();
    assert_eq!(
        found,
        [
            (
                SatelliteEventKind::Maneuver,
                jan(5, 2, 45, 0.0),
                Some(jan(5, 3, 30, 0.0)),
                vec![EventEvidence::Sp3ManeuverFlag { records: 3 }],
            ),
            (
                SatelliteEventKind::Maneuver,
                jan(5, 23, 45, 0.0),
                Some(jan(6, 0, 0, 0.0)),
                vec![EventEvidence::Sp3ManeuverFlag { records: 1 }],
            ),
        ]
    );
    let arcs = timeline.event_free_arcs(FitTarget::Orbit);
    assert_eq!(arcs.len(), 3);
    assert_eq!(arcs[1].start_j2000_s, jan(5, 3, 30, 0.0));
    assert_eq!(arcs[1].end_j2000_s, jan(5, 23, 45, 0.0));
    // A maneuver does not end a clock arc.
    assert_eq!(timeline.event_free_arcs(FitTarget::Clock).len(), 1);
    assert!(report.timeline(gps(5)).unwrap().events.is_empty());

    // One satellite selected: only its timeline is built.
    let options = Sp3OrbitEventOptions {
        satellites: SatelliteSelection::Satellites(vec![gps(4)]),
        ..Sp3OrbitEventOptions::default()
    };
    let only = sp3_orbit_events(&[&parsed[0], &parsed[1], &parsed[2]], &options).unwrap();
    assert_eq!(
        only.satellites.keys().copied().collect::<Vec<_>>(),
        [gps(4)]
    );
    assert_eq!(only.timeline(gps(4)), Some(timeline));
}

#[test]
fn the_documented_g03_maneuver_is_found_across_the_gap_the_products_leave() {
    let parsed = products();
    let refs: Vec<&Sp3> = parsed.iter().collect();
    let report = sp3_orbit_events(&refs, &Sp3OrbitEventOptions::default()).unwrap();

    let g03 = report.timeline(gps(3)).unwrap();
    assert_eq!(g03.first_j2000_s, jan(4, 0, 0, 0.0));
    assert_eq!(g03.last_j2000_s, jan(6, 23, 45, 0.0));
    assert_eq!(g03.events.len(), 1);
    // The gap ends one run and starts another, and the hold-out predictions
    // leave ten intervals at each end of both.
    assert_eq!(
        spans(g03),
        [
            day_run_ends(4)[0],
            (
                jan(5, 6, 30, 0.0),
                jan(5, 9, 0, 0.0),
                UntestedReason::RunEnd
            ),
            day_run_ends(6)[0],
            day_run_ends(6)[1],
        ]
    );
    let found = &g03.events[0];
    assert_eq!(found.kind, SatelliteEventKind::Maneuver);
    // The products hold G03 until 09:00 of day 005 and from 00:00 of day 006.
    // The fit takes six hours on each side, so the event runs from 03:00 of
    // day 005 to 06:00 of day 006.
    assert_eq!(found.start_j2000_s, jan(5, 3, 0, 0.0));
    assert_eq!(found.end_j2000_s, Some(jan(6, 6, 0, 0.0)));
    // NANU 2024001: unusable 07:48 to 12:31 UTC. The event holds that window.
    assert!(found.start_j2000_s < jan(5, 7, 48, LEAP_S));
    assert!(found.end_j2000_s.unwrap() > jan(5, 12, 31, LEAP_S));
    let [EventEvidence::ArcFitResidual {
        rms_3d_m,
        bound_m,
        samples,
    }] = found.evidence[..]
    else {
        panic!("evidence {:?}", found.evidence);
    };
    assert_eq!((bound_m, samples), (500.0, 50));
    // Regression lock, not a reference value: the residual one orbit leaves
    // across the maneuver, 2818.145 m, 5.6 times the bound.
    assert_bits(rms_3d_m, 0x40a6_044a_48b7_3665);
    assert_eq!(found.size(), Some(EventSize::PositionM(rms_3d_m)));

    let arcs = g03.event_free_arcs(FitTarget::Orbit);
    assert_eq!(
        arcs.iter()
            .map(|arc| (arc.start_j2000_s, arc.end_j2000_s))
            .collect::<Vec<_>>(),
        [
            (jan(4, 0, 0, 0.0), jan(5, 3, 0, 0.0)),
            (jan(6, 6, 0, 0.0), jan(6, 23, 45, 0.0)),
        ]
    );
    assert_eq!(g03.clean_history_after_s(0), Some(63_900.0));

    for prn in [4, 5] {
        let timeline = report.timeline(gps(prn)).unwrap();
        assert!(timeline.events.is_empty(), "G{prn:02}");
        assert_eq!(
            spans(timeline),
            [day_run_ends(4)[0], day_run_ends(6)[1]],
            "G{prn:02}"
        );
        assert_eq!(timeline.event_free_arcs(FitTarget::Orbit).len(), 1);
    }
}

#[test]
fn an_unperturbed_satellite_fits_across_the_same_gap() {
    // G04 and G05 with the records G03 lacks removed: 09:15 to 23:45 of day
    // 005. Nothing happened to either, and one orbit fits both sides.
    let mut day5 = SP3_005.to_string();
    for prn in [4, 5] {
        day5 = edit_records(&day5, prn, |minutes| minutes >= 9 * 60 + 15, missing);
    }
    let parsed = [
        Sp3::parse_str(SP3_004).unwrap(),
        Sp3::parse_str(&day5).unwrap(),
        Sp3::parse_str(SP3_006).unwrap(),
    ];
    let refs: Vec<&Sp3> = parsed.iter().collect();
    let report = sp3_orbit_events(&refs, &Sp3OrbitEventOptions::default()).unwrap();
    for prn in [4, 5] {
        let timeline = report.timeline(gps(prn)).unwrap();
        assert!(
            timeline.events.is_empty(),
            "G{prn:02} {:?}",
            timeline.events
        );
        // The arc fit ran across the gap; only the run ends are untested.
        assert_eq!(timeline.untested.len(), 4, "G{prn:02}");
        assert!(timeline
            .untested
            .iter()
            .all(|span| span.reason == UntestedReason::RunEnd));
    }

    // The residuals behind that verdict, against the 500 m bound: 35.043 m,
    // 51.851 m and 2818.145 m. Regression locks for the default force model.
    let series = series::collect(&refs, &SatelliteSelection::All).unwrap();
    let rms = |prn| {
        let fits = gap_fit_rms_m(&series, gps(prn), &GapFitOptions::default());
        assert_eq!(fits.len(), 1, "G{prn:02}");
        assert_eq!(
            (fits[0].0, fits[0].1),
            (jan(5, 9, 0, 0.0), jan(6, 0, 0, 0.0))
        );
        fits[0].2
    };
    assert_bits(rms(4), 0x4041_8580_cd35_2b84);
    assert_bits(rms(5), 0x4049_eceb_6a76_538a);
    assert_bits(rms(3), 0x40a6_044a_48b7_3665);

    // A gap the test declines is listed, not passed.
    let options = Sp3OrbitEventOptions {
        gap_fit: Some(GapFitOptions {
            max_gap_s: 3600.0,
            ..GapFitOptions::default()
        }),
        ..Sp3OrbitEventOptions::default()
    };
    let declined = sp3_orbit_events(&refs, &options).unwrap();
    let g03 = declined.timeline(gps(3)).unwrap();
    assert!(g03.events.is_empty());
    let gaps: Vec<_> = spans(g03)
        .into_iter()
        .filter(|span| span.2 != UntestedReason::RunEnd)
        .collect();
    assert_eq!(
        gaps,
        [(
            jan(5, 9, 0, 0.0),
            jan(6, 0, 0, 0.0),
            UntestedReason::GapTooLong
        )]
    );
}

#[test]
fn an_injected_position_step_is_found_by_the_hold_out_residual() {
    // G04 moved 5 m along X from 12:00 of day 004 on.
    let stepped = moved_x(SP3_004, 4, |minutes| {
        changed_mm(minutes, 12 * 3600, 5_000, 0)
    });
    let product = Sp3::parse_str(&stepped).unwrap();
    let options = Sp3OrbitEventOptions {
        gap_fit: None,
        ..Sp3OrbitEventOptions::default()
    };
    let report = sp3_orbit_events(&[&product], &options).unwrap();
    let timeline = report.timeline(gps(4)).unwrap();
    assert_eq!(timeline.events.len(), 1);
    let found = &timeline.events[0];
    assert_eq!(found.kind, SatelliteEventKind::Maneuver);
    // The step lies between 11:45 and 12:00. It leaves residuals above the
    // tolerance at the samples around it, and the event runs from two samples
    // before them to two samples after.
    assert_eq!(found.start_j2000_s, jan(4, 10, 45, 0.0));
    assert_eq!(found.end_j2000_s, Some(jan(4, 13, 0, 0.0)));
    let [EventEvidence::HoldOutResidual {
        residual_m,
        tolerance_m,
    }] = found.evidence[..]
    else {
        panic!("evidence {:?}", found.evidence);
    };
    assert!(tolerance_m > 0.2 && tolerance_m < 0.5, "{tolerance_m}");
    // Regression lock: half the step.
    assert_bits(residual_m, 0x4005_3dbe_8e0f_ed12);
    assert_eq!(found.size(), Some(EventSize::PositionM(residual_m)));
    assert_eq!(spans(timeline), day_run_ends(4));
    assert!(report.timeline(gps(5)).unwrap().events.is_empty());

    // The unedited product has no event, and its two ends are listed.
    let clean = Sp3::parse_str(SP3_004).unwrap();
    let report = sp3_orbit_events(&[&clean], &options).unwrap();
    assert_eq!(report.events().count(), 0);
    for timeline in report.satellites.values() {
        assert_eq!(spans(timeline), day_run_ends(4));
    }
    // With the hold-out check off nothing is listed for it.
    let options = Sp3OrbitEventOptions {
        orbit_residual_tolerance: None,
        ..options
    };
    let report = sp3_orbit_events(&[&clean], &options).unwrap();
    assert!(report.timeline(gps(4)).unwrap().untested.is_empty());
}

/// Reasons of the untested spans of a timeline, in order.
fn reasons(timeline: &SatelliteTimeline) -> Vec<UntestedReason> {
    timeline.untested.iter().map(|span| span.reason).collect()
}

#[test]
fn the_eccentric_galileo_orbits_at_900_s_have_no_event() {
    // At 900 s the interpolation misses the orbits of E14 and E18, with an
    // eccentricity of 0.16, by up to 18 m in this product: a flat tolerance
    // of 1 m takes that for two maneuvers of each.
    let product = Sp3::parse_str(GRG_2020).unwrap();
    let eccentric = [14, 18].map(|prn| sat(GnssSystem::Galileo, prn));
    let report = sp3_orbit_events(&[&product], &Sp3OrbitEventOptions::default()).unwrap();
    assert_eq!(report.events().count(), 0);
    for satellite in eccentric {
        // The bound on the interpolation error is above the largest tolerance
        // everywhere, so between the ends of the run nothing is ruled out.
        assert_eq!(
            reasons(report.timeline(satellite).unwrap()),
            [
                UntestedReason::RunEnd,
                UntestedReason::ToleranceAboveMaximum,
                UntestedReason::RunEnd
            ]
        );
    }
    // The satellites on nearly circular orbits are examined between the ends.
    let g05 = report.timeline(gps(5)).unwrap();
    assert_eq!(reasons(g05), [UntestedReason::RunEnd; 2]);

    let flat = Sp3OrbitEventOptions {
        hold_out_tolerance_m: Some(1.0),
        ..Sp3OrbitEventOptions::default()
    };
    let report = sp3_orbit_events(&[&product], &flat).unwrap();
    let found: Vec<_> = report.events().map(|event| event.satellite).collect();
    assert_eq!(found, eccentric.map(|satellite| [satellite; 2]).concat());

    // Without limits for a satellite its samples are not judged.
    let unlimited = Sp3OrbitEventOptions {
        orbit_residual_tolerance: Some(OrbitResidualTolerance::new().without_built_in_limits()),
        ..Sp3OrbitEventOptions::default()
    };
    let report = sp3_orbit_events(&[&product], &unlimited).unwrap();
    assert_eq!(report.events().count(), 0);
    assert_eq!(
        reasons(report.timeline(gps(5)).unwrap()),
        [
            UntestedReason::RunEnd,
            UntestedReason::NoOrbitLimits,
            UntestedReason::RunEnd
        ]
    );
}

#[test]
fn a_residual_above_a_tolerance_over_the_maximum_is_an_event() {
    // E14 moved 2 km along X from 12:00 on: far more than the interpolation
    // error of its orbit at 900 s.
    let stepped: String = GRG_2020
        .lines()
        .scan(0, |minutes, line| {
            *minutes = epoch_minutes(line).unwrap_or(*minutes);
            let moved = line.starts_with("PE14") && *minutes >= 12 * 60;
            Some(
                if moved {
                    shifted_x(line, 2.0)
                } else {
                    line.to_string()
                } + "\n",
            )
        })
        .collect();
    let product = Sp3::parse_str(&stepped).unwrap();
    let e14 = sat(GnssSystem::Galileo, 14);
    let report = sp3_orbit_events(&[&product], &Sp3OrbitEventOptions::default()).unwrap();
    let timeline = report.timeline(e14).unwrap();
    let noon_s = j2000_seconds(2020, 6, 24, 12, 0, 0.0);
    assert!(covered(timeline, noon_s - 900.0, noon_s));
    assert_eq!(report.events().count(), timeline.events.len());
    let [EventEvidence::HoldOutResidual {
        residual_m,
        tolerance_m,
    }] = timeline.events[0].evidence[..]
    else {
        panic!("evidence {:?}", timeline.events[0].evidence);
    };
    assert!(residual_m > 900.0 && tolerance_m > 1.0 && tolerance_m < 100.0);
}

#[test]
fn a_discontinuity_past_the_last_counted_sample_lies_inside_its_event() {
    // Day 004 holds 96 samples of G04. The hold-out predictions count from
    // 02:15 to 21:30; the samples before and after have fewer than five nodes
    // on one side. Each edit below lies in one of the two spans listed as
    // untested, 00:00 to 02:30 and 21:15 to 23:45.
    let edited = |changed_at_s: i64, step_mm: i64, rate_mm_s: i64| {
        day4_g04(&moved_x(SP3_004, 4, |minutes| {
            changed_mm(minutes, changed_at_s, step_mm, rate_mm_s)
        }))
    };
    let (at_2230_s, at_2245_s) = (22 * 3600 + 1800, 22 * 3600 + 2700);

    // A 50 m step between 22:30 and 22:45 moves the prediction of 21:30, the
    // last one counted, through the last three nodes of its stencil. The
    // event runs to the last of them, the end of the run.
    let timeline = edited(at_2245_s, 50_000, 0);
    assert_eq!(
        intervals(&timeline),
        [(jan(4, 21, 0, 0.0), Some(jan(4, 23, 45, 0.0)))]
    );
    assert_eq!(spans(&timeline), day_run_ends(4));
    assert_eq!(
        timeline
            .event_free_arcs(FitTarget::Orbit)
            .iter()
            .map(|arc| (arc.start_j2000_s, arc.end_j2000_s))
            .collect::<Vec<_>>(),
        [
            (jan(4, 0, 0, 0.0), jan(4, 21, 0, 0.0)),
            (jan(4, 23, 45, 0.0), jan(4, 23, 45, 0.0)),
        ]
    );

    // A 5 km step at the same place reaches predictions farther back.
    let timeline = edited(at_2245_s, 5_000_000, 0);
    assert_eq!(
        intervals(&timeline),
        [(jan(4, 20, 0, 0.0), Some(jan(4, 23, 45, 0.0)))]
    );

    // A velocity change of 0.2 m/s at 22:30, the size of the G03 maneuver.
    let timeline = edited(at_2230_s, 0, 200);
    assert_eq!(
        intervals(&timeline),
        [(jan(4, 20, 30, 0.0), Some(jan(4, 23, 45, 0.0)))]
    );
    assert_eq!(spans(&timeline), day_run_ends(4));

    // The start of the run: the samples up to 01:00 lie 50 m off, a step
    // between 01:00 and 01:15.
    let timeline = day4_g04(&moved_x(SP3_004, 4, |minutes| {
        50_000 - changed_mm(minutes, 75 * 60, 50_000, 0)
    }));
    assert_eq!(
        intervals(&timeline),
        [(jan(4, 0, 0, 0.0), Some(jan(4, 3, 15, 0.0)))]
    );
    assert_eq!(spans(&timeline), day_run_ends(4));

    // And a velocity change of 0.2 m/s at 01:15: the samples before it lie
    // on the line the later ones leave.
    let timeline = day4_g04(&moved_x(SP3_004, 4, |minutes| {
        200 * 60 * i64::from(75_u32.saturating_sub(minutes))
    }));
    assert_eq!(
        intervals(&timeline),
        [(jan(4, 0, 0, 0.0), Some(jan(4, 3, 45, 0.0)))]
    );
    assert_eq!(spans(&timeline), day_run_ends(4));
}

#[test]
fn a_velocity_change_between_two_samples_lies_inside_its_event() {
    // G04 moves along X at 1 cm/s from 12:07:30 of day 004 on, midway between
    // two samples. The step and the kink this makes at the samples around it
    // nearly cancel there, and the largest residual is at 12:30, the second
    // sample after the change.
    let timeline = day4_g04(&moved_x(SP3_004, 4, |minutes| {
        changed_mm(minutes, 12 * 3600 + 450, 0, 10)
    }));
    assert_eq!(
        intervals(&timeline),
        [(jan(4, 11, 15, 0.0), Some(jan(4, 13, 30, 0.0)))]
    );
    let [EventEvidence::HoldOutResidual { residual_m, .. }] = timeline.events[0].evidence[..]
    else {
        panic!("evidence {:?}", timeline.events[0].evidence);
    };
    // Regression lock: 1.17 m.
    assert_bits(residual_m, 0x3ff2_b5e0_25f2_19c0);
}

/// Whether one event of the timeline starts at or before `from_s` and ends
/// at or after `to_s`.
fn covered(timeline: &SatelliteTimeline, from_s: f64, to_s: f64) -> bool {
    timeline.events.iter().any(|event| {
        event.start_j2000_s <= from_s && event.end_j2000_s.is_some_and(|end_s| end_s >= to_s)
    })
}

#[test]
fn steps_and_velocity_changes_lie_inside_their_events_wherever_they_fall() {
    let day_s = jan(4, 0, 0, 0.0);

    // A velocity change along X at every 75 s from 11:45 to 12:15, at four
    // rates from 1 cm/s up. Each is found, and its event holds the epoch of
    // the change.
    for rate_mm_s in [10_i64, 20, 50, 200] {
        for changed_at_s in (11 * 3600 + 2700..=12 * 3600 + 900).step_by(75) {
            let timeline = day4_g04(&moved_x(SP3_004, 4, |minutes| {
                changed_mm(minutes, changed_at_s, 0, rate_mm_s)
            }));
            let at_s = day_s + changed_at_s as f64;
            assert!(
                covered(&timeline, at_s, at_s),
                "{rate_mm_s} mm/s at {changed_at_s} s: {:?}",
                intervals(&timeline)
            );
        }
    }

    // A step along X between each pair of consecutive samples from 10:00 to
    // 14:00, at four sizes from 2.2 m up. Its event holds both samples.
    for size_mm in [2_200_i64, 5_000, 50_000, 5_000_000] {
        for first_after in 40_i64..=56 {
            let timeline = day4_g04(&moved_x(SP3_004, 4, |minutes| {
                changed_mm(minutes, 900 * first_after, size_mm, 0)
            }));
            let after_s = day_s + 900.0 * first_after as f64;
            assert!(
                covered(&timeline, after_s - 900.0, after_s),
                "{size_mm} mm before sample {first_after}: {:?}",
                intervals(&timeline)
            );
        }
    }

    // A step and a velocity change together, as where two orbits are joined:
    // a 2 cm/s change with a step of minus three quarters to plus three
    // quarters of the 18 m that change adds in one interval, at every 150 s
    // of the interval after 12:00.
    for step_mm in [-13_500_i64, -9_000, -4_500, 4_500, 9_000, 13_500] {
        for changed_at_s in (12 * 3600 + 150..=12 * 3600 + 900).step_by(150) {
            let timeline = day4_g04(&moved_x(SP3_004, 4, |minutes| {
                changed_mm(minutes, changed_at_s, step_mm, 20)
            }));
            let at_s = day_s + changed_at_s as f64;
            assert!(
                covered(&timeline, at_s - 150.0, at_s),
                "{step_mm} mm and 20 mm/s at {changed_at_s} s: {:?}",
                intervals(&timeline)
            );
        }
    }
}

/// Whether a discontinuity from `from_s` to `to_s` is inside an event of the
/// timeline or, with no event reported, inside a span listed as untested.
fn placed(timeline: &SatelliteTimeline, from_s: f64, to_s: f64) -> bool {
    covered(timeline, from_s, to_s)
        || (timeline.events.is_empty()
            && timeline
                .untested
                .iter()
                .any(|span| span.start_j2000_s <= from_s && span.end_j2000_s >= to_s))
}

#[test]
fn near_a_run_end_a_discontinuity_lies_inside_an_event_or_an_untested_span() {
    // The first and the last four hours of day 004. A discontinuity there is
    // either inside an event or, when it moves no counted prediction past the
    // tolerance, inside a span listed as untested with no event reported.
    let day_s = jan(4, 0, 0, 0.0);
    let ends = || (0_i64..=16).chain(79..=95);

    // A step between each pair of consecutive samples.
    for size_mm in [2_200_i64, 50_000, 500_000, 5_000_000] {
        for first_after in ends().filter(|sample| *sample > 0) {
            let timeline = day4_g04(&moved_x(SP3_004, 4, |minutes| {
                changed_mm(minutes, 900 * first_after, size_mm, 0)
            }));
            let after_s = day_s + 900.0 * first_after as f64;
            assert!(
                placed(&timeline, after_s - 900.0, after_s),
                "{size_mm} mm before sample {first_after}: {:?} {:?}",
                intervals(&timeline),
                spans(&timeline)
            );
        }
    }

    // A velocity change at every 300 s, up to the last sample.
    for rate_mm_s in [10_i64, 200, 5_000] {
        let times = ends()
            .flat_map(|sample| [0, 300, 600].map(|s| 900 * sample + s))
            .filter(|changed_at_s| *changed_at_s <= 900 * 95);
        for changed_at_s in times {
            let timeline = day4_g04(&moved_x(SP3_004, 4, |minutes| {
                changed_mm(minutes, changed_at_s, 0, rate_mm_s)
            }));
            let at_s = day_s + changed_at_s as f64;
            assert!(
                placed(&timeline, at_s, at_s),
                "{rate_mm_s} mm/s at {changed_at_s} s: {:?} {:?}",
                intervals(&timeline),
                spans(&timeline)
            );
        }
    }
}

#[test]
fn a_run_end_the_predictions_do_not_reach_is_listed_as_untested() {
    // A 1 cm/s velocity change at 22:30 and a 50 m step at the last sample
    // move no counted prediction past the tolerance. No event is reported and
    // the span that holds each of them is listed.
    let edited = |changed_at_s: i64, step_mm: i64, rate_mm_s: i64| {
        day4_g04(&moved_x(SP3_004, 4, |minutes| {
            changed_mm(minutes, changed_at_s, step_mm, rate_mm_s)
        }))
    };
    let slow = edited(22 * 3600 + 1800, 0, 10);
    let last = edited(23 * 3600 + 2700, 50_000, 0);
    for timeline in [&slow, &last] {
        assert!(timeline.events.is_empty(), "{:?}", timeline.events);
        assert_eq!(spans(timeline), day_run_ends(4));
        let end = timeline.untested[1];
        assert!(end.start_j2000_s <= jan(4, 22, 30, 0.0));
        assert_eq!(end.end_j2000_s, jan(4, 23, 45, 0.0));
    }
    // The same velocity change at 12:00 is found.
    let interior = edited(12 * 3600, 0, 10);
    assert_eq!(interior.events.len(), 1);
    assert!(interior.events[0].start_j2000_s <= jan(4, 12, 0, 0.0));
    assert!(interior.events[0].end_j2000_s.unwrap() > jan(4, 12, 0, 0.0));

    // Eighteen samples leave nine nodes to predict from, fewer than a
    // prediction takes: the whole run is listed.
    let short = edit_records(SP3_004, 4, |minutes| minutes >= 18 * 15, missing);
    let timeline = day4_g04(&short);
    assert!(timeline.events.is_empty());
    assert_eq!(
        spans(&timeline),
        [(
            jan(4, 0, 0, 0.0),
            jan(4, 4, 15, 0.0),
            UntestedReason::RunEnd
        )]
    );
}

/// The three products with G04's records from 09:15 to 23:45 of day 005
/// removed, the gap the products leave for G03, and G04's X moving at
/// `rate_mm_s` from `changed_at_s` seconds after 00:00 of day 005 on.
fn g04_gap_products(changed_at_s: i64, rate_mm_s: i64) -> [Sp3; 3] {
    let shift = |minutes: u32| changed_mm(minutes, changed_at_s, 0, rate_mm_s);
    let day5 = edit_records(
        &moved_x(SP3_005, 4, shift),
        4,
        |minutes| minutes >= 9 * 60 + 15,
        missing,
    );
    let day6 = moved_x(SP3_006, 4, |minutes| shift(minutes + 24 * 60));
    [
        Sp3::parse_str(SP3_004).unwrap(),
        Sp3::parse_str(&day5).unwrap(),
        Sp3::parse_str(&day6).unwrap(),
    ]
}

/// The orbit timeline of G04 over [`g04_gap_products`], with a hold-out
/// tolerance of 1 m or, when `hold_out` is false, with that check off.
fn g04_across_the_gap(changed_at_s: i64, rate_mm_s: i64, hold_out: bool) -> SatelliteTimeline {
    let parsed = g04_gap_products(changed_at_s, rate_mm_s);
    let refs: Vec<&Sp3> = parsed.iter().collect();
    let options = Sp3OrbitEventOptions {
        satellites: SatelliteSelection::Satellites(vec![gps(4)]),
        hold_out_tolerance_m: hold_out.then_some(1.0),
        orbit_residual_tolerance: None,
        ..Sp3OrbitEventOptions::default()
    };
    let report = sp3_orbit_events(&refs, &options).unwrap();
    report.timeline(gps(4)).unwrap().clone()
}

/// Whether an event of the timeline carries arc-fit evidence.
fn arc_fit_failed(timeline: &SatelliteTimeline) -> bool {
    timeline.events.iter().any(|event| {
        event
            .evidence
            .iter()
            .any(|evidence| matches!(evidence, EventEvidence::ArcFitResidual { .. }))
    })
}

/// The spans the hold-out check leaves for G04 over [`g04_gap_products`]:
/// ten intervals at each end of the two runs.
fn g04_gap_run_ends() -> [(f64, f64, UntestedReason); 4] {
    [
        day_run_ends(4)[0],
        (
            jan(5, 6, 30, 0.0),
            jan(5, 9, 0, 0.0),
            UntestedReason::RunEnd,
        ),
        day_run_ends(6)[0],
        day_run_ends(6)[1],
    ]
}

#[test]
fn an_arc_fit_event_covers_the_spans_next_to_its_gap_the_hold_out_did_not_examine() {
    // A velocity change along X in one of the two spans next to the gap that
    // the hold-out check does not examine, 06:30 to 09:00 of day 005 and
    // 00:00 to 02:30 of day 006. The hold-out check finds none of these and
    // the arc fit finds each. The event runs over every fitted sample, six
    // hours on each side of the gap, containing the change in every case.
    let day5_s = jan(5, 0, 0, 0.0);
    let (d5_0807_s, d5_0837_s) = (8 * 3600 + 450, 8 * 3600 + 2250);
    let (d6_0007_s, d6_0107_s) = (86_400 + 450, 86_400 + 3600 + 450);
    for (rate_mm_s, changed_at_s) in [
        (20, d5_0837_s),
        (200, d5_0807_s),
        (1_000, d5_0837_s),
        (200, d6_0007_s),
        (200, d6_0107_s),
        (1_000, d6_0007_s),
    ] {
        let timeline = g04_across_the_gap(changed_at_s, rate_mm_s, true);
        let at_s = day5_s + changed_at_s as f64;
        let row = format!("{rate_mm_s} mm/s at {changed_at_s} s");
        assert!(covered(&timeline, at_s, at_s), "{row}");
        assert_eq!(
            intervals(&timeline),
            [(jan(5, 3, 0, 0.0), Some(jan(6, 6, 0, 0.0)))],
            "{row}"
        );
        assert!(
            matches!(
                timeline.events[0].evidence[..],
                [EventEvidence::ArcFitResidual { .. }]
            ),
            "{row}: {:?}",
            timeline.events[0].evidence
        );
        assert_eq!(spans(&timeline), g04_gap_run_ends(), "{row}");
    }

    // A change of 0.2 m/s, the size of the G03 maneuver, at 00:07:30 of day
    // 006: no arc holds it, and no clean history is counted through it.
    let timeline = g04_across_the_gap(d6_0007_s, 200, true);
    assert_eq!(
        timeline
            .event_free_arcs(FitTarget::Orbit)
            .iter()
            .map(|arc| (arc.start_j2000_s, arc.end_j2000_s))
            .collect::<Vec<_>>(),
        [
            (jan(4, 0, 0, 0.0), jan(5, 3, 0, 0.0)),
            (jan(6, 6, 0, 0.0), jan(6, 23, 45, 0.0)),
        ]
    );
    assert_eq!(timeline.clean_history_after_s(0), Some(63_900.0));

    // With the hold-out check off the event has the same span and no run ends
    // are listed.
    let timeline = g04_across_the_gap(d6_0007_s, 200, false);
    assert_eq!(
        intervals(&timeline),
        [(jan(5, 3, 0, 0.0), Some(jan(6, 6, 0, 0.0)))]
    );
    assert!(timeline.untested.is_empty());
}

#[test]
fn before_a_gap_a_discontinuity_lies_inside_an_event_or_an_untested_span() {
    // A velocity change of 2 cm/s along X fails the arc fit from anywhere on
    // the side before the gap. Every 450 s from 05:45 to 06:45 of day 005,
    // across 06:30, where the hold-out check stops examining: the change lies
    // inside an event each time.
    let day5_s = jan(5, 0, 0, 0.0);
    for changed_at_s in (5 * 3600 + 2700..=6 * 3600 + 2700).step_by(450) {
        let timeline = g04_across_the_gap(changed_at_s, 20, true);
        let at_s = day5_s + changed_at_s as f64;
        assert!(arc_fit_failed(&timeline), "{changed_at_s} s");
        assert!(
            placed(&timeline, at_s, at_s),
            "{changed_at_s} s: {:?} {:?}",
            intervals(&timeline),
            spans(&timeline)
        );
    }

    // Half that rate passes the fit even at the first fitted sample, 03:00,
    // where a change leaves the fit the most. The hold-out check finds it.
    let parsed = g04_gap_products(3 * 3600, 10);
    let refs: Vec<&Sp3> = parsed.iter().collect();
    let series = series::collect(&refs, &SatelliteSelection::All).unwrap();
    let fits = gap_fit_rms_m(&series, gps(4), &GapFitOptions::default());
    assert_eq!(fits.len(), 1);
    assert!(fits[0].2 < GapFitOptions::default().bound_m);
    // Regression lock: 399.58 m.
    assert_bits(fits[0].2, 0x4078_f955_d009_51b5);
    let timeline = g04_across_the_gap(3 * 3600, 10, true);
    assert!(!arc_fit_failed(&timeline));
    let at_s = day5_s + 3.0 * 3600.0;
    assert!(covered(&timeline, at_s, at_s));
}

#[test]
fn after_a_gap_a_discontinuity_lies_inside_an_event_or_an_untested_span() {
    // A velocity change of 0.2 m/s along X after the gap fails the arc fit
    // up to 02:37:30 of day 006. Every 450 s from 02:00 to 03:00, across
    // 02:30, where the hold-out check starts examining: the change lies
    // inside an event each time.
    let day5_s = jan(5, 0, 0, 0.0);
    for changed_at_s in (86_400 + 2 * 3600..=86_400 + 3 * 3600).step_by(450) {
        let timeline = g04_across_the_gap(changed_at_s, 200, true);
        let at_s = day5_s + changed_at_s as f64;
        assert_eq!(
            arc_fit_failed(&timeline),
            changed_at_s <= 86_400 + 2 * 3600 + 2250,
            "{changed_at_s} s"
        );
        assert!(
            placed(&timeline, at_s, at_s),
            "{changed_at_s} s: {:?} {:?}",
            intervals(&timeline),
            spans(&timeline)
        );
    }
}

/// Day 004 and day 006 with G04 omitted after `last_before_min` minutes into
/// day 004 and before `first_after_min` minutes into day 006, and G04's X
/// moving at `rate_mm_s` from `changed_at_s` seconds into day 004 on.
fn g04_long_gap_products(
    last_before_min: u32,
    first_after_min: u32,
    changed_at_s: i64,
    rate_mm_s: i64,
) -> [Sp3; 2] {
    let shift = |minutes: u32| changed_mm(minutes, changed_at_s, 0, rate_mm_s);
    let day4 = edit_records(
        &moved_x(SP3_004, 4, shift),
        4,
        |minutes| minutes > last_before_min,
        missing,
    );
    let day6 = edit_records(
        &moved_x(SP3_006, 4, |minutes| shift(minutes + 48 * 60)),
        4,
        |minutes| minutes < first_after_min,
        missing,
    );
    [
        Sp3::parse_str(&day4).unwrap(),
        Sp3::parse_str(&day6).unwrap(),
    ]
}

#[test]
fn across_a_long_gap_an_arc_fit_event_covers_every_fitted_sample() {
    let run = |last_before_min, first_after_min, changed_at_s, rate_mm_s| {
        let parsed =
            g04_long_gap_products(last_before_min, first_after_min, changed_at_s, rate_mm_s);
        let refs: Vec<&Sp3> = parsed.iter().collect();
        let options = Sp3OrbitEventOptions {
            satellites: SatelliteSelection::Satellites(vec![gps(4)]),
            hold_out_tolerance_m: Some(1.0),
            ..Sp3OrbitEventOptions::default()
        };
        sp3_orbit_events(&refs, &options)
            .unwrap()
            .timeline(gps(4))
            .unwrap()
            .clone()
    };

    // A 42-hour gap, day 004 15:00 to day 006 09:00, inside the two-day
    // default limit. Unperturbed G04 fits across it with no event.
    assert!(run(15 * 60, 9 * 60, 0, 0).events.is_empty());

    // A 7 mm/s change at 10:07:30 of day 004 lies in the examined samples
    // before the gap: below the 1 m hold-out tolerance, above the 500 m
    // arc-fit bound. The event covers every fitted sample, 09:00 of day 004
    // to 15:00 of day 006, so it contains the change and no orbit arc does.
    let at_1007_s = 10 * 3600 + 450;
    let at_1007 = jan(4, 10, 7, 30.0);
    let timeline = run(15 * 60, 9 * 60, at_1007_s, 7);
    assert!(
        covered(&timeline, at_1007, at_1007),
        "{:?}",
        intervals(&timeline)
    );
    assert_eq!(
        intervals(&timeline),
        [(jan(4, 9, 0, 0.0), Some(jan(6, 15, 0, 0.0)))]
    );
    assert!(matches!(
        timeline.events[0].evidence[..],
        [EventEvidence::ArcFitResidual { .. }]
    ));
    assert_eq!(
        timeline
            .event_free_arcs(FitTarget::Orbit)
            .iter()
            .map(|arc| (arc.start_j2000_s, arc.end_j2000_s))
            .collect::<Vec<_>>(),
        [
            (jan(4, 0, 0, 0.0), jan(4, 9, 0, 0.0)),
            (jan(6, 15, 0, 0.0), jan(6, 23, 45, 0.0)),
        ]
    );
    assert_eq!(timeline.clean_history_after_s(0), Some(31_500.0));

    // At 9 mm/s from the same epoch both the hold-out check and the arc fit
    // fire; their intervals overlap and join into one event carrying both.
    let timeline = run(15 * 60, 9 * 60, at_1007_s, 9);
    assert_eq!(
        intervals(&timeline),
        [(jan(4, 9, 0, 0.0), Some(jan(6, 15, 0, 0.0)))]
    );
    assert!(timeline.events[0]
        .evidence
        .iter()
        .any(|e| matches!(e, EventEvidence::HoldOutResidual { .. })));
    assert!(timeline.events[0]
        .evidence
        .iter()
        .any(|e| matches!(e, EventEvidence::ArcFitResidual { .. })));

    // At the 48-hour limit, day 004 12:00 to day 006 12:00: unperturbed G04
    // fits with no event, and 7 mm/s from 07:07:30 lies inside its event.
    assert!(run(12 * 60, 12 * 60, 0, 0).events.is_empty());
    let at_0707 = jan(4, 7, 7, 30.0);
    let timeline = run(12 * 60, 12 * 60, 7 * 3600 + 450, 7);
    assert!(
        covered(&timeline, at_0707, at_0707),
        "{:?}",
        intervals(&timeline)
    );
    assert_eq!(
        intervals(&timeline),
        [(jan(4, 6, 0, 0.0), Some(jan(6, 18, 0, 0.0)))]
    );
}

#[test]
fn a_product_that_predicted_through_a_maneuver_departs_from_the_one_that_observed_it() {
    // A second product for day 004 whose G04 orbit is observed until 12:00,
    // predicted from 12:15 on, and lies 50 m off from 18:00 on.
    let predicted = edit_records(
        SP3_004,
        4,
        |minutes| minutes > 12 * 60,
        |line| flagged(line, 80, 'P'),
    );
    let predicted = moved_x(&predicted, 4, |minutes| {
        changed_mm(minutes, 18 * 3600, 50_000, 0)
    });
    let observed = Sp3::parse_str(SP3_004).unwrap();
    let predicted = Sp3::parse_str(&predicted).unwrap();
    let report =
        sp3_orbit_events(&[&predicted, &observed], &Sp3OrbitEventOptions::default()).unwrap();
    let timeline = report.timeline(gps(4)).unwrap();
    assert_eq!(timeline.events.len(), 1, "{:?}", timeline.events);
    let found = &timeline.events[0];
    // After the last orbit the predicting product observed, and at or before
    // the first epoch at which the two differ.
    assert_eq!(found.start_j2000_s, jan(4, 12, 0, 0.0));
    assert_eq!(found.end_j2000_s, Some(jan(4, 18, 0, 0.0)));
    let [EventEvidence::ProductDisagreement {
        separation_m,
        bound_m,
    }] = found.evidence[..]
    else {
        panic!("evidence {:?}", found.evidence);
    };
    assert_eq!(bound_m, 10.0);
    // Regression lock: the 50 m of the edit, as the difference of two parsed
    // coordinates gives it.
    assert_bits(separation_m, 0x4049_0000_0001_0000);
    assert_eq!(found.size(), Some(EventSize::PositionM(separation_m)));
    // The observed orbit is the one kept, so the series itself is continuous.
    assert!(report.timeline(gps(5)).unwrap().events.is_empty());
}

#[test]
fn a_slow_departure_is_not_dated_by_the_last_epoch_under_the_bound() {
    // G04 moves along X at 1 mm/s from 06:00 of day 004 on. A second product
    // holds the unedited orbit, marked predicted at every epoch. The two are
    // 9.9 m apart at 08:45 and 10.8 m apart at 09:00, three hours after the
    // change, and the 0.3 m kink is below the hold-out tolerance.
    let maneuvered = moved_x(SP3_004, 4, |minutes| changed_mm(minutes, 6 * 3600, 0, 1));
    let maneuvered = Sp3::parse_str(&maneuvered).unwrap();
    let options = Sp3OrbitEventOptions {
        gap_fit: None,
        ..Sp3OrbitEventOptions::default()
    };
    let events = |predicted_text: &str| {
        let predicted = Sp3::parse_str(predicted_text).unwrap();
        let report = sp3_orbit_events(&[&predicted, &maneuvered], &options).unwrap();
        report.timeline(gps(4)).unwrap().events.clone()
    };

    // Predicted throughout: nothing dates the event after the first epoch
    // the two products share.
    let found = events(&edit_records(
        SP3_004,
        4,
        |_| true,
        |line| flagged(line, 80, 'P'),
    ));
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0].start_j2000_s, jan(4, 0, 0, 0.0));
    assert_eq!(found[0].end_j2000_s, Some(jan(4, 9, 0, 0.0)));
    assert!(found[0].start_j2000_s <= jan(4, 6, 0, 0.0));
    let [EventEvidence::ProductDisagreement { separation_m, .. }] = found[0].evidence[..] else {
        panic!("evidence {:?}", found[0].evidence);
    };
    // Regression lock: 63.9 m at 23:45, the largest separation.
    assert_bits(separation_m, 0x404f_f333_3338_0000);

    // Observed until 03:00 and predicted after: the event follows 03:00.
    let found = events(&edit_records(
        SP3_004,
        4,
        |minutes| minutes > 3 * 60,
        |line| flagged(line, 80, 'P'),
    ));
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0].start_j2000_s, jan(4, 3, 0, 0.0));
    assert_eq!(found[0].end_j2000_s, Some(jan(4, 9, 0, 0.0)));

    // Neither orbit marked predicted: nothing says which product departed,
    // and the event is again dated from the first shared epoch.
    let found = events(SP3_004);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0].start_j2000_s, jan(4, 0, 0, 0.0));
    assert_eq!(found[0].end_j2000_s, Some(jan(4, 9, 0, 0.0)));
}

#[test]
fn consecutive_ultra_rapid_products_agree_far_inside_the_bound() {
    // Two IGS ultra-rapid products six hours apart, over the epochs they
    // share: the earlier one predicts what the later one observed.
    let earlier = Sp3::parse_str(ULTRA_1800).unwrap();
    let later = Sp3::parse_str(ULTRA_0000).unwrap();
    let mut options = Sp3OrbitEventOptions {
        gap_fit: None,
        orbit_residual_tolerance: None,
        ..Sp3OrbitEventOptions::default()
    };
    let report = sp3_orbit_events(&[&earlier, &later], &options).unwrap();
    assert_eq!(report.events().count(), 0);

    // With the bound at one micrometer every pair is reported, which gives
    // the largest separation the two products reach.
    options.product_disagreement_bound_m = Some(1.0e-6);
    let report = sp3_orbit_events(&[&earlier, &later], &options).unwrap();
    let largest = report
        .events()
        .filter_map(|event| match event.size() {
            Some(EventSize::PositionM(separation_m)) => Some(separation_m),
            _ => None,
        })
        .fold(0.0, f64::max);
    assert!(report.events().count() > 20);
    // Regression lock: 8.5 cm.
    assert_bits(largest, 0x3fb5_e0ee_a097_defc);
}

fn clock_samples(prn: u8) -> Vec<ClockSample> {
    let parsed = products();
    let mut samples = Vec::new();
    for product in &parsed {
        for index in 0..product.epoch_count() {
            if let Some(clock_s) = product.state(gps(prn), index).ok().and_then(|s| s.clock_s) {
                samples.push(ClockSample::new(
                    product.epoch_grid_second_at(index).unwrap(),
                    clock_s,
                ));
            }
        }
    }
    samples
}

#[test]
fn an_injected_clock_step_is_found_at_its_epoch_and_size() {
    // The IGS final clock of G05 over the three days: 288 samples, and no
    // difference beyond five times the noise of the series.
    let clean = clock_samples(5);
    assert_eq!(clean.len(), 288);
    let options = ClockJumpOptions::default();
    let timeline = clock_series_jumps(gps(5), &clean, &options).unwrap();
    assert!(timeline.events.is_empty());
    assert!(timeline.untested.is_empty());

    // 2 ns added from 2024-01-05 06:00 on.
    let step_at = jan(5, 6, 0, 0.0);
    let mut stepped = clean.clone();
    for sample in stepped.iter_mut().filter(|s| s.epoch_j2000_s >= step_at) {
        sample.clock_s += 2.0e-9;
    }
    // The order of the samples does not matter.
    stepped.reverse();
    let timeline = clock_series_jumps(gps(5), &stepped, &options).unwrap();
    assert_eq!(timeline.events.len(), 1, "{:?}", timeline.events);
    let found = &timeline.events[0];
    assert_eq!(found.kind, SatelliteEventKind::ClockJump);
    assert_eq!(found.start_j2000_s, jan(5, 5, 45, 0.0));
    assert_eq!(found.end_j2000_s, Some(step_at));
    let [EventEvidence::ClockSeriesStep {
        step_s,
        noise_s,
        threshold_sigmas,
    }] = found.evidence[..]
    else {
        panic!("evidence {:?}", found.evidence);
    };
    assert_eq!(threshold_sigmas, 5.0);
    // Regression locks. The noise of a 15-minute difference of this clock is
    // 0.31 ns, and the step is found as the 2 ns added plus the clock's own
    // difference over that interval.
    assert_bits(noise_s, 0x3df5_1704_aff0_29f9);
    assert_bits(step_s, 0x3e21_f1c2_73e4_0000);
    assert_eq!(found.size(), Some(EventSize::ClockS(step_s)));
    let arcs = timeline.event_free_arcs(FitTarget::Clock);
    assert_eq!(arcs.len(), 2);
    assert_eq!(arcs[0].end_j2000_s, jan(5, 5, 45, 0.0));
    assert_eq!(arcs[1].start_j2000_s, step_at);
    assert_eq!(timeline.event_free_arcs(FitTarget::Orbit).len(), 1);

    // A step inside the noise is not a jump.
    let mut small = clean.clone();
    for sample in small.iter_mut().filter(|s| s.epoch_j2000_s >= step_at) {
        sample.clock_s += 1.0e-10;
    }
    assert!(clock_series_jumps(gps(5), &small, &options)
        .unwrap()
        .events
        .is_empty());
}

#[test]
fn a_noiseless_clock_series_reports_only_its_step() {
    // A clock with a constant rate, stepped by 1 microsecond at sample 20.
    // The rates are equal up to their last digit, so the noise estimate is
    // near zero and only the floor keeps arithmetic residue out.
    let samples: Vec<ClockSample> = (0..40)
        .map(|index| {
            let t = f64::from(index) * 300.0;
            ClockSample::new(
                7.5e8 + t,
                1.0e-4 + 2.6e-11 * t + if index >= 20 { 1.0e-6 } else { 0.0 },
            )
        })
        .collect();
    let timeline = clock_series_jumps(gps(1), &samples, &ClockJumpOptions::default()).unwrap();
    assert_eq!(timeline.events.len(), 1, "{:?}", timeline.events);
    assert_eq!(timeline.events[0].start_j2000_s, 7.5e8 + 19.0 * 300.0);
    assert_eq!(timeline.events[0].end_j2000_s, Some(7.5e8 + 20.0 * 300.0));
    let Some(EventSize::ClockS(step_s)) = timeline.events[0].size() else {
        panic!("size");
    };
    // Regression lock: the microsecond of the step, as the first differences
    // of the series give it.
    assert_bits(step_s, 0x3eb0_c6f7_a0b5_ed80);
}

#[test]
fn a_clock_series_that_cannot_be_tested_says_so() {
    let options = ClockJumpOptions::default();
    let sample = ClockSample::new;
    assert_eq!(
        clock_series_jumps(gps(1), &[], &options),
        Err(SatelliteEventError::EmptySeries)
    );
    assert_eq!(
        clock_series_jumps(gps(1), &[sample(0.0, 0.0), sample(f64::NAN, 0.0)], &options),
        Err(SatelliteEventError::InvalidSample {
            index: 1,
            reason: "epoch or clock is not finite",
        })
    );
    assert_eq!(
        clock_series_jumps(gps(1), &[sample(30.0, 0.0), sample(30.0, 1.0)], &options),
        Err(SatelliteEventError::InvalidSample {
            index: 1,
            reason: "repeats the epoch of another sample",
        })
    );
    let bad = ClockJumpOptions {
        threshold_sigmas: 0.0,
        ..ClockJumpOptions::default()
    };
    assert_eq!(
        clock_series_jumps(gps(1), &[sample(0.0, 0.0)], &bad),
        Err(SatelliteEventError::InvalidOption {
            field: "threshold_sigmas",
            reason: "not a positive finite number",
        })
    );
    // The call names the satellite, so a selection has nothing to select.
    for satellites in [
        SatelliteSelection::System(GnssSystem::Gps),
        SatelliteSelection::Satellites(vec![gps(1)]),
    ] {
        let selected = ClockJumpOptions {
            satellites,
            ..ClockJumpOptions::default()
        };
        assert!(matches!(
            clock_series_jumps(gps(1), &[sample(0.0, 0.0)], &selected),
            Err(SatelliteEventError::InvalidOption {
                field: "satellites",
                ..
            })
        ));
    }

    // Six samples give four differences at the series' sampling, fewer than
    // the ten the noise estimate needs; the pair across the gap is not one.
    let short: Vec<ClockSample> = [0.0, 30.0, 60.0, 90.0, 120.0, 900.0]
        .iter()
        .map(|&t| sample(t, 1.0e-9 * t))
        .collect();
    let timeline = clock_series_jumps(gps(1), &short, &options).unwrap();
    assert!(timeline.events.is_empty());
    let reasons: Vec<_> = timeline
        .untested
        .iter()
        .map(|span| (span.start_j2000_s, span.end_j2000_s, span.reason))
        .collect();
    assert_eq!(
        reasons,
        [
            (0.0, 900.0, UntestedReason::TooFewSamples),
            (120.0, 900.0, UntestedReason::ClockGap),
        ]
    );
}

#[test]
fn sp3_clock_events_read_the_flag_and_the_series() {
    // G05 flagged with a clock event at 06:00 of day 004.
    let day4 = edit_records(
        SP3_004,
        5,
        |minutes| minutes == 360,
        |line| flagged(line, 75, 'E'),
    );
    let parsed = [
        Sp3::parse_str(&day4).unwrap(),
        Sp3::parse_str(SP3_005).unwrap(),
        Sp3::parse_str(SP3_006).unwrap(),
    ];
    let refs: Vec<&Sp3> = parsed.iter().collect();
    let report = sp3_clock_events(&refs, &ClockJumpOptions::default()).unwrap();

    let g05 = report.timeline(gps(5)).unwrap();
    assert_eq!(g05.events.len(), 1, "{:?}", g05.events);
    assert_eq!(g05.events[0].kind, SatelliteEventKind::ClockJump);
    assert_eq!(g05.events[0].start_j2000_s, jan(4, 5, 45, 0.0));
    assert_eq!(g05.events[0].end_j2000_s, Some(jan(4, 6, 0, 0.0)));
    assert_eq!(
        g05.events[0].evidence,
        [EventEvidence::Sp3ClockEventFlag { records: 1 }]
    );
    assert_eq!(g05.events[0].size(), None);
    assert_eq!(g05.event_free_arcs(FitTarget::Clock).len(), 2);
    assert_eq!(g05.event_free_arcs(FitTarget::Orbit).len(), 1);
    assert!(g05.untested.is_empty());

    // The flag is the only event of G05: its clock series passes the test
    // over the three days, product boundaries included. G04 has one
    // difference just past five times its noise, 0.17 ns between 15:30 and
    // 15:45 of day 004.
    let g04 = report.timeline(gps(4)).unwrap();
    assert!(g04.untested.is_empty());
    assert_eq!(g04.events.len(), 1, "{:?}", g04.events);
    assert_eq!(g04.events[0].start_j2000_s, jan(4, 15, 30, 0.0));
    assert_eq!(g04.events[0].end_j2000_s, Some(jan(4, 15, 45, 0.0)));
    let [EventEvidence::ClockSeriesStep {
        step_s, noise_s, ..
    }] = g04.events[0].evidence[..]
    else {
        panic!("evidence {:?}", g04.events[0].evidence);
    };
    // Regression locks: a step of 0.166 ns, 5.09 times the noise.
    assert_bits(step_s, 0x3de6_d09b_13a0_000a);
    assert_bits(noise_s, 0x3dc1_ee78_3cd8_e603);

    // G03 has no clock on the day of its maneuver: the day is a gap the test
    // does not span. On day 006 its clock steps by 0.39 ns between 20:00 and
    // 20:15, 5.1 times the noise of its 15-minute differences.
    let g03 = report.timeline(gps(3)).unwrap();
    assert_eq!(g03.untested.len(), 1);
    assert_eq!(g03.untested[0].reason, UntestedReason::ClockGap);
    assert_eq!(g03.untested[0].start_j2000_s, jan(4, 23, 45, 0.0));
    assert_eq!(g03.untested[0].end_j2000_s, jan(6, 0, 0, 0.0));
    assert_eq!(g03.events.len(), 1, "{:?}", g03.events);
    assert_eq!(g03.events[0].start_j2000_s, jan(6, 20, 0, 0.0));
    assert_eq!(g03.events[0].end_j2000_s, Some(jan(6, 20, 15, 0.0)));
    let [EventEvidence::ClockSeriesStep {
        step_s, noise_s, ..
    }] = g03.events[0].evidence[..]
    else {
        panic!("evidence {:?}", g03.events[0].evidence);
    };
    // Regression locks: a step of -0.386 ns, 5.1 times the noise.
    assert_bits(step_s, 0xbdfa_8695_74c8_001f);
    assert_bits(noise_s, 0x3dd4_c8c5_8c1c_1d15);
    assert_eq!(g03.events[0].size(), Some(EventSize::ClockS(step_s)));
}

#[test]
fn the_documented_g03_outage_and_maneuver_show_in_the_broadcast_message() {
    let nav = BroadcastEphemeris::from_nav(NAV_005).unwrap();
    let report = broadcast_events(&nav, &BroadcastEventOptions::default()).unwrap();
    assert_eq!(report.time_scale, TimeScale::Gpst);

    let g03 = report.timeline(gps(3)).unwrap();
    assert_eq!(g03.events.len(), 1, "{:?}", g03.events);
    assert!(g03.untested.is_empty());
    let found = &g03.events[0];
    assert_eq!(found.kind, SatelliteEventKind::Maneuver);
    // First unusable data set on the air at 07:48:48 GPS time, first healthy
    // one after it at 12:30:18.
    assert_eq!(found.start_j2000_s, jan(5, 7, 48, 48.0));
    assert_eq!(found.end_j2000_s, Some(jan(5, 12, 30, 18.0)));
    // NANU 2024001 gives 07:48 and 12:31 UTC, to the minute.
    assert!((found.start_j2000_s - jan(5, 7, 48, LEAP_S)).abs() < 60.0);
    assert!((found.end_j2000_s.unwrap() - jan(5, 12, 31, LEAP_S)).abs() <= 60.0);

    let [EventEvidence::BroadcastHealth { health, records }, EventEvidence::BroadcastUpload { toe_offset_s }, EventEvidence::BroadcastOrbitStep {
        separation_m,
        bound_m,
        semi_major_axis_step_m,
        along_track_delta_v_m_s,
    }] = found.evidence[..]
    else {
        panic!("evidence {:?}", found.evidence);
    };
    // All six health bits set, on four data sets; the healthy data set that
    // follows is the first of an upload, its toe 16 s before the hour.
    assert_eq!((health, records, toe_offset_s), (63, 4, -16.0));
    assert_eq!(bound_m, 300.0);
    // Regression locks: the two healthy data sets 985.198 m apart midway
    // between their reference epochs, the semi-major axis 2742.330 m higher,
    // 0.200006 m/s.
    assert_bits(separation_m, 0x408e_c996_6f18_9ce7);
    assert_bits(semi_major_axis_step_m, 0x40a5_6ca8_eef0_0000);
    assert_bits(along_track_delta_v_m_s, 0x3fc9_99ca_4ab4_9ac5);
    assert_eq!(
        found.size(),
        Some(EventSize::AlongTrackDeltaVMS(along_track_delta_v_m_s))
    );
    assert_eq!(g03.clean_history_after_s(0), Some(34_200.0));

    for prn in [4, 5] {
        let timeline = report.timeline(gps(prn)).unwrap();
        assert!(timeline.events.is_empty() && timeline.untested.is_empty());
    }

    // With no reach past the age limit the two healthy data sets cannot be
    // compared: the outage stands and the pair is listed.
    let options = BroadcastEventOptions {
        max_extrapolation_s: 0.0,
        satellites: SatelliteSelection::System(GnssSystem::Gps),
        ..BroadcastEventOptions::default()
    };
    let report = broadcast_events(&nav, &options).unwrap();
    let g03 = report.timeline(gps(3)).unwrap();
    assert_eq!(g03.events.len(), 1);
    assert_eq!(g03.events[0].kind, SatelliteEventKind::Outage);
    assert_eq!(g03.events[0].size(), None);
    assert_eq!(g03.untested.len(), 1);
    assert_eq!(
        g03.untested[0].reason,
        UntestedReason::BroadcastExtrapolation
    );
}

#[test]
fn precise_and_broadcast_evidence_of_one_maneuver_combine() {
    let parsed = products();
    let refs: Vec<&Sp3> = parsed.iter().collect();
    let precise = sp3_orbit_events(&refs, &Sp3OrbitEventOptions::default()).unwrap();
    let nav = BroadcastEphemeris::from_nav(NAV_005).unwrap();
    let broadcast = broadcast_events(&nav, &BroadcastEventOptions::default()).unwrap();
    let broadcast_size = broadcast.timeline(gps(3)).unwrap().events[0].size();
    let combined = precise.combine(broadcast).unwrap();

    let g03 = combined.timeline(gps(3)).unwrap();
    assert_eq!(g03.events.len(), 1, "{:?}", g03.events);
    let found = &g03.events[0];
    // The precise event, 03:00 of day 005 to 06:00 of day 006, holds the
    // broadcast one, 07:48:48 to 12:30:18, and the two join over the wider.
    assert_eq!(found.start_j2000_s, jan(5, 3, 0, 0.0));
    assert_eq!(found.end_j2000_s, Some(jan(6, 6, 0, 0.0)));
    assert_eq!(found.evidence.len(), 4);
    // The size is the velocity change the broadcast report alone gives.
    assert!(matches!(
        found.size(),
        Some(EventSize::AlongTrackDeltaVMS(_))
    ));
    assert_eq!(found.size(), broadcast_size);
    let arcs = combined.event_free_arcs(FitTarget::Orbit);
    let g03_arcs: Vec<_> = arcs.iter().filter(|arc| arc.satellite == gps(3)).collect();
    assert_eq!(g03_arcs.len(), 2);
    assert_eq!(g03_arcs[0].end_j2000_s, jan(5, 3, 0, 0.0));
    assert_eq!(g03_arcs[1].start_j2000_s, jan(6, 6, 0, 0.0));
    assert_eq!(arcs.len(), 4);
}

#[test]
fn the_2020_broadcast_file_holds_one_maneuver_and_no_false_one() {
    let nav = BroadcastEphemeris::from_nav(NAV_2020).unwrap();
    let report = broadcast_events(&nav, &BroadcastEventOptions::default()).unwrap();
    let found: Vec<_> = report
        .events()
        .map(|event| (event.satellite, event.kind, event.end_j2000_s.is_some()))
        .collect();
    use SatelliteEventKind::{Maneuver, Outage};
    assert_eq!(
        found,
        [
            // Galileo E14 and E18, on their eccentric orbits, are marked
            // unusable all day.
            (sat(GnssSystem::Galileo, 14), Outage, false),
            (sat(GnssSystem::Galileo, 18), Outage, false),
            (sat(GnssSystem::BeiDou, 3), Maneuver, true),
            (sat(GnssSystem::BeiDou, 7), Outage, true),
            (sat(GnssSystem::BeiDou, 13), Outage, true),
        ]
    );
    let c03 = report.timeline(sat(GnssSystem::BeiDou, 3)).unwrap();
    let step = c03.events[0]
        .evidence
        .iter()
        .find_map(|evidence| match evidence {
            EventEvidence::BroadcastOrbitStep {
                separation_m,
                semi_major_axis_step_m,
                along_track_delta_v_m_s,
                ..
            } => Some((
                *separation_m,
                *semi_major_axis_step_m,
                *along_track_delta_v_m_s,
            )),
            _ => None,
        })
        .unwrap();
    // Regression locks: the data sets on either side of the outage, with the
    // semi-major axis 3.5 km lower.
    assert_bits(step.0, 0x4087_c422_15d2_55ba);
    assert_bits(step.1, 0xc0ab_90ff_a00b_4000);
    assert_bits(step.2, 0xbfc0_7752_908a_d369);
    assert!(matches!(
        c03.events[0].evidence[0],
        EventEvidence::BroadcastHealth { health: 1, .. }
    ));

    // Every span left untested is a data set set aside as defective: the file
    // repeats some BeiDou data sets with a clock epoch or a reference epoch
    // one hour off their elements.
    let mut reasons: BTreeMap<String, usize> = BTreeMap::new();
    for timeline in report.satellites.values() {
        for span in &timeline.untested {
            *reasons.entry(format!("{:?}", span.reason)).or_default() += 1;
            assert_eq!(timeline.satellite.system, GnssSystem::BeiDou);
        }
    }
    assert_eq!(reasons.len(), 1);
    assert!(reasons.contains_key("IsolatedDataSet"));
}

#[test]
fn healthy_data_sets_of_unperturbed_satellites_agree_inside_the_bounds() {
    // Every pair of consecutive data sets the detector compares, for the
    // satellites with no event that day, by constellation: the largest
    // separation and clock difference, against the 300 m and 1 microsecond
    // bounds.
    let nav = BroadcastEphemeris::from_nav(NAV_2020).unwrap();
    let options = BroadcastEventOptions::default();
    let report = broadcast_events(&nav, &options).unwrap();
    let mut largest: BTreeMap<GnssSystem, (f64, f64, usize)> = BTreeMap::new();
    for timeline in report.satellites.values() {
        if !timeline.events.is_empty() {
            continue;
        }
        let sets = satellite_data_sets(&nav, timeline.satellite);
        let analyzed = analyze_data_sets(timeline.satellite, &sets, &options).unwrap();
        let kept: Vec<_> = sets
            .iter()
            .enumerate()
            .filter(|&(index, set)| set.healthy && !analyzed.rejected[index])
            .map(|(_, set)| set)
            .collect();
        for pair in kept.windows(2) {
            let step = data_set_step(pair[0], pair[1], options.max_extrapolation_s).unwrap();
            let entry = largest
                .entry(timeline.satellite.system)
                .or_insert((0.0, 0.0, 0));
            entry.0 = entry.0.max(step.separation_m);
            entry.1 = entry.1.max(step.clock_step_s.abs());
            entry.2 += 1;
        }
    }
    // Largest found: GPS 3.9 m and 9.9 ns, Galileo 1.9 m and 1.0 ns, QZSS
    // 1.3 m and 2.0 ns, NavIC 84 m and 274 ns, BeiDou 275 m and 242 ns. The
    // BeiDou figure is a geostationary satellite, C59, and the file's
    // repeated BeiDou data sets with a clock epoch an hour off their elements
    // are among the pairs.
    // Regression locks: the pairs compared and the bits of the two largest
    // values, by constellation.
    let found = [
        (
            GnssSystem::Gps,
            353,
            0x400e_d853_5ca8_e542,
            0x3e45_2980_0265_c000,
        ),
        (
            GnssSystem::Galileo,
            2123,
            0x3fff_08d4_e2ed_e44b,
            0x3e10_bdbf_6ee0_0000,
        ),
        (
            GnssSystem::BeiDou,
            969,
            0x4071_31a7_0a2e_c3d6,
            0x3e90_3b58_87f6_0800,
        ),
        (
            GnssSystem::Qzss,
            91,
            0x3ff4_893b_8c89_a7e3,
            0x3e20_f800_0001_fc00,
        ),
        (
            GnssSystem::Navic,
            395,
            0x4055_06e7_e3c0_4196,
            0x3e92_5c4c_000d_bc00,
        ),
    ];
    assert_eq!(largest.len(), found.len());
    for (system, pairs, separation_bits, clock_bits) in found {
        let (separation_m, clock_s, compared) = largest[&system];
        assert_eq!(compared, pairs, "{system:?}");
        assert_bits(separation_m, separation_bits);
        assert_bits(clock_s, clock_bits);
        // Inside the 300 m and 1 microsecond bounds of the detector.
        assert!(separation_m < options.orbit_step_bound_m, "{system:?}");
        assert!(clock_s < options.clock_step_bound_s, "{system:?}");
    }

    // Three hours from each toe is an hour past the GPS age limit and the
    // farthest the detector compares GPS data sets. Over every pair of
    // healthy data sets of the GPS satellites with no event, the largest
    // separation there is 41 m. Four hours from each toe, beyond the
    // detector's reach, it is 127 m. Regression locks.
    let mut farthest = [0.0_f64; 2];
    for timeline in report.satellites.values() {
        if !timeline.events.is_empty() || timeline.satellite.system != GnssSystem::Gps {
            continue;
        }
        let sets = satellite_data_sets(&nav, timeline.satellite);
        let healthy: Vec<_> = sets.iter().filter(|set| set.healthy).collect();
        for (index, earlier) in healthy.iter().enumerate() {
            for later in &healthy[index + 1..] {
                let reach_s = 2.0 * options.max_extrapolation_s;
                let Some(step) = data_set_step(earlier, later, reach_s) else {
                    continue;
                };
                if step.age_s == 10_800.0 {
                    farthest[0] = farthest[0].max(step.separation_m);
                } else if step.age_s == 14_400.0 {
                    farthest[1] = farthest[1].max(step.separation_m);
                }
            }
        }
    }
    assert_bits(farthest[0], 0x4044_8faf_68fe_4bcf);
    assert_bits(farthest[1], 0x405f_c3d7_0a60_ced8);
    let far = satellite_data_sets(&nav, gps(21));
    let step = data_set_step(&far[0], &far[3], options.max_extrapolation_s).unwrap();
    assert_eq!(step.age_s, 10_800.0);
    assert!(data_set_step(&far[0], &far[4], options.max_extrapolation_s).is_none());
    assert!(data_set_timeline(gps(21), &far, &options)
        .unwrap()
        .events
        .is_empty());
}

fn oracle_bits(value: &serde_json::Value) -> f64 {
    f64::from_bits(u64::from_str_radix(value.as_str().unwrap(), 16).unwrap())
}

#[test]
fn post_event_seed_matches_rtklib_ephpos() {
    let oracle: serde_json::Value = serde_json::from_str(SEED_ORACLE).unwrap();
    assert_eq!(oracle["prn"], 3);
    assert_eq!(oracle["iode"], 46);
    let cases = oracle["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 4);

    let nav = BroadcastEphemeris::from_nav(NAV_005).unwrap();
    let options = BroadcastEventOptions::default();
    let report = broadcast_events(&nav, &options).unwrap();
    let maneuver = &report.timeline(gps(3)).unwrap().events[0];

    for (index, case) in cases.iter().enumerate() {
        let case = case.as_array().unwrap();
        let epoch_s = case[0].as_f64().unwrap() + oracle_bits(&case[1]);
        // The first case is the data set's own toe, the default epoch.
        let requested = (index > 0).then_some(epoch_s);
        let seed = post_event_broadcast_seed(&nav, maneuver, requested, &options).unwrap();
        assert_eq!(seed.epoch_j2000_s, epoch_s);
        assert_eq!(case[2], 0, "the data set is healthy");
        let expected: Vec<u64> = case[3..11]
            .iter()
            .map(|v| oracle_bits(v).to_bits())
            .collect();
        let actual: Vec<u64> = seed
            .position_ecef_m
            .iter()
            .chain(&seed.velocity_ecef_m_s)
            .chain([&seed.clock_s, &seed.clock_drift_s_s])
            .map(|value| value.to_bits())
            .collect();
        assert_eq!(actual, expected, "case {index}");

        assert_eq!(seed.satellite, gps(3));
        assert_eq!(seed.toe_j2000_s, jan(5, 13, 59, 44.0));
        assert_eq!(seed.transmitted_j2000_s, jan(5, 12, 30, 18.0));
        assert_eq!(seed.post_event_j2000_s, jan(5, 12, 30, 18.0));
        assert_eq!(seed.issue_of_data.map(|issue| issue.issue), Some(46));
        assert_eq!(seed.sv_accuracy_m, Some(2.8));
        // The file's last G03 data set was on the air at 22:00:18.
        assert_eq!(seed.broadcast_history_s, 34_200.0);
        assert_eq!(seed.history_s_at(jan(5, 18, 30, 18.0)), 21_600.0);
        assert_eq!(seed.history_s_at(jan(5, 12, 0, 0.0)), 0.0);
    }
    assert_eq!(cases[0][0].as_f64().unwrap(), jan(5, 13, 59, 44.0));
}

#[test]
fn the_seed_follows_the_broadcast_end_of_an_event_the_precise_products_end_later() {
    let parsed = products();
    let refs: Vec<&Sp3> = parsed.iter().collect();
    let precise = sp3_orbit_events(&refs, &Sp3OrbitEventOptions::default()).unwrap();
    let gap = &precise.timeline(gps(3)).unwrap().events[0];
    assert_eq!(gap.end_j2000_s, Some(jan(6, 6, 0, 0.0)));

    let nav = BroadcastEphemeris::from_nav(NAV_005).unwrap();
    let options = BroadcastEventOptions::default();
    let seed = post_event_broadcast_seed(&nav, gap, None, &options).unwrap();
    // Eleven and a half hours before the precise products resume at 00:00,
    // seventeen and a half before the precise event ends.
    assert_eq!(seed.post_event_j2000_s, jan(5, 12, 30, 18.0));
    assert_eq!(seed.issue_of_data.map(|issue| issue.issue), Some(46));
    assert_eq!(seed.history_s_at(jan(6, 0, 0, 0.0)), 41_382.0);
    assert_eq!(seed.history_s_at(gap.end_j2000_s.unwrap()), 62_982.0);
    let broadcast = broadcast_events(&nav, &options).unwrap();
    let from_broadcast = post_event_broadcast_seed(
        &nav,
        &broadcast.timeline(gps(3)).unwrap().events[0],
        None,
        &options,
    )
    .unwrap();
    assert_eq!(seed, from_broadcast);

    // An event the broadcast file does not show: its own end is used.
    let quiet = SatelliteEvent::new(
        gps(4),
        SatelliteEventKind::ClockJump,
        jan(5, 3, 0, 0.0),
        Some(jan(5, 3, 15, 0.0)),
        Vec::new(),
    );
    let seed = post_event_broadcast_seed(&nav, &quiet, None, &options).unwrap();
    assert_eq!(seed.post_event_j2000_s, jan(5, 3, 15, 0.0));
    assert!(seed.transmitted_j2000_s >= jan(5, 3, 15, 0.0));
    assert!(seed.transmitted_j2000_s < jan(5, 5, 15, 0.0));
    assert_eq!(seed.toe_j2000_s, seed.epoch_j2000_s);
}

#[test]
fn a_seed_that_cannot_be_formed_is_refused() {
    let nav = BroadcastEphemeris::from_nav(NAV_005).unwrap();
    let options = BroadcastEventOptions::default();
    let report = broadcast_events(&nav, &options).unwrap();
    let maneuver = &report.timeline(gps(3)).unwrap().events[0];

    // The event names the satellite, so a selection has nothing to select.
    let selected = BroadcastEventOptions {
        satellites: SatelliteSelection::Satellites(vec![gps(3)]),
        ..BroadcastEventOptions::default()
    };
    assert!(matches!(
        post_event_broadcast_seed(&nav, maneuver, None, &selected),
        Err(SatelliteEventError::InvalidOption {
            field: "satellites",
            ..
        })
    ));

    // 7202 s from toe, one second past the age RTKLIB serves a GPS data set to.
    let toe_s = jan(5, 13, 59, 44.0);
    assert_eq!(
        post_event_broadcast_seed(&nav, maneuver, Some(toe_s + 7202.0), &options),
        Err(SatelliteEventError::SeedEpochOutsideEphemeris {
            epoch_j2000_s: toe_s + 7202.0,
            distance_s: 7202.0,
            limit_s: 7201.0,
        })
    );

    let open = |satellite, start: f64, end: Option<f64>| {
        SatelliteEvent::new(
            satellite,
            SatelliteEventKind::Maneuver,
            start,
            end,
            Vec::new(),
        )
    };
    // No broadcast event overlaps and the event has no end.
    assert_eq!(
        post_event_broadcast_seed(&nav, &open(gps(4), jan(5, 3, 0, 0.0), None), None, &options),
        Err(SatelliteEventError::EventNotEnded { satellite: gps(4) })
    );
    // Nothing is transmitted after the end.
    assert_eq!(
        post_event_broadcast_seed(
            &nav,
            &open(gps(4), jan(6, 3, 0, 0.0), Some(jan(6, 6, 0, 0.0))),
            None,
            &options
        ),
        Err(SatelliteEventError::NoPostEventEphemeris { satellite: gps(4) })
    );
    // A satellite the file does not hold.
    assert_eq!(
        post_event_broadcast_seed(
            &nav,
            &open(gps(9), jan(5, 3, 0, 0.0), Some(jan(5, 6, 0, 0.0))),
            None,
            &options
        ),
        Err(SatelliteEventError::NoPostEventEphemeris { satellite: gps(9) })
    );
    let glonass = sat(GnssSystem::Glonass, 1);
    assert_eq!(
        post_event_broadcast_seed(
            &nav,
            &open(glonass, jan(5, 3, 0, 0.0), Some(jan(5, 6, 0, 0.0))),
            None,
            &options
        ),
        Err(SatelliteEventError::UnsupportedSystem(GnssSystem::Glonass))
    );

    // Galileo E14 is unusable to the end of the 2020 file: the outage has no
    // end and nothing follows it.
    let nav = BroadcastEphemeris::from_nav(NAV_2020).unwrap();
    let report = broadcast_events(&nav, &options).unwrap();
    let e14 = sat(GnssSystem::Galileo, 14);
    let outage = &report.timeline(e14).unwrap().events[0];
    assert_eq!(outage.end_j2000_s, None);
    assert_eq!(
        post_event_broadcast_seed(&nav, outage, None, &options),
        Err(SatelliteEventError::NoPostEventEphemeris { satellite: e14 })
    );
}

#[test]
fn options_outside_their_domain_are_refused() {
    let parsed = Sp3::parse_str(SP3_004).unwrap();
    let options = Sp3OrbitEventOptions {
        product_disagreement_bound_m: Some(f64::NAN),
        ..Sp3OrbitEventOptions::default()
    };
    assert_eq!(
        sp3_orbit_events(&[&parsed], &options),
        Err(SatelliteEventError::InvalidOption {
            field: "product_disagreement_bound_m",
            reason: "not a positive finite number",
        })
    );
    let options = Sp3OrbitEventOptions {
        hold_out_tolerance_m: Some(-1.0),
        ..Sp3OrbitEventOptions::default()
    };
    assert!(matches!(
        sp3_orbit_events(&[&parsed], &options),
        Err(SatelliteEventError::Continuity(_))
    ));
    let options = Sp3OrbitEventOptions {
        gap_fit: Some(GapFitOptions {
            min_side_samples: 1,
            ..GapFitOptions::default()
        }),
        ..Sp3OrbitEventOptions::default()
    };
    assert_eq!(
        sp3_orbit_events(&[&parsed], &options),
        Err(SatelliteEventError::InvalidOption {
            field: "gap_fit.min_side_samples",
            reason: "fewer than two",
        })
    );
    let nav = BroadcastEphemeris::from_nav(NAV_005).unwrap();
    let options = BroadcastEventOptions {
        max_extrapolation_s: -1.0,
        ..BroadcastEventOptions::default()
    };
    assert_eq!(
        broadcast_events(&nav, &options),
        Err(SatelliteEventError::InvalidOption {
            field: "max_extrapolation_s",
            reason: "not a finite number at least zero",
        })
    );
}

/// The default event options with `fit` and `validity` for the gap test.
fn with_fit(fit: OrbitFitOptions, validity: ValidityMode) -> Sp3OrbitEventOptions {
    Sp3OrbitEventOptions {
        gap_fit: Some(GapFitOptions {
            fit,
            validity,
            ..GapFitOptions::default()
        }),
        ..Sp3OrbitEventOptions::default()
    }
}

#[test]
fn fit_options_no_samples_can_be_fitted_with_end_the_call() {
    let parsed = products();
    let refs: Vec<&Sp3> = parsed.iter().collect();
    for Refused {
        label,
        options,
        mode,
        refusal,
    } in refused_options()
    {
        let label = format!("{label}, {:?}", options.estimator);
        let options = with_fit(options, mode);
        let expected = Err(SatelliteEventError::GapFitOptions(refusal));
        assert_eq!(sp3_orbit_events(&refs, &options), expected, "{label}");
        // No satellite of the first day has a gap.
        assert_eq!(sp3_orbit_events(&refs[..1], &options), expected, "{label}");
        // Without the gap test nothing reads the fit options.
        let skipped = Sp3OrbitEventOptions {
            gap_fit: None,
            ..options
        };
        assert!(sp3_orbit_events(&refs[..1], &skipped).is_ok(), "{label}");
    }
}

#[test]
fn the_g03_maneuver_is_not_passed_over_with_wrong_fit_options() {
    use std::error::Error;

    let parsed = products();
    let refs: Vec<&Sp3> = parsed.iter().collect();
    let options = with_fit(
        OrbitFitOptions {
            space_weather: Some(SpaceWeatherSource::Fixed(SpaceWeather::default())),
            ..OrbitFitOptions::default()
        },
        ValidityMode::Permissive,
    );
    let error = sp3_orbit_events(&refs, &options).unwrap_err();
    let refusal = error.source().unwrap();
    assert!(matches!(
        refusal.downcast_ref(),
        Some(OrbitFitOptionsError::Propagation(
            PropagationError::InvalidInput(_)
        ))
    ));
    assert_eq!(
        refusal.source().unwrap().to_string(),
        "Invalid input: space weather source without drag"
    );
}

/// Earth orientation up to an epoch, TDB seconds since J2000.
struct FramesUntil(f64);

impl EarthOrientationProvider for FramesUntil {
    fn orientation_at_tdb_seconds(
        &self,
        epoch_tdb_seconds: f64,
    ) -> Result<EarthOrientation, FrameTransformError> {
        if epoch_tdb_seconds > self.0 {
            return Err(FrameTransformError::InvalidInput {
                field: "epoch",
                reason: "after the last frame",
            });
        }
        TdbEarthOrientationProvider::new()
            .with_validity(ValidityMode::Permissive)
            .orientation_at_tdb_seconds(epoch_tdb_seconds)
    }

    fn ut1_validity(&self) -> ValidityMode {
        ValidityMode::Permissive
    }
}

#[test]
fn a_fit_that_fails_on_the_samples_of_one_gap_leaves_that_gap_untested() {
    // G04 without its records of 09:15 to 11:45 on day 004, a gap the frames
    // cover. They end before the second side of the gap of G03.
    let day4 = edit_records(
        SP3_004,
        4,
        |minutes| (9 * 60 + 15..12 * 60).contains(&minutes),
        missing,
    );
    let parsed = [&day4, SP3_005, SP3_006].map(|text| Sp3::parse_str(text).unwrap());
    let refs: Vec<&Sp3> = parsed.iter().collect();
    let g03_gap = (
        jan(5, 9, 0, 0.0),
        jan(6, 0, 0, 0.0),
        UntestedReason::FitFailed,
    );
    let g04_gap = (
        jan(4, 9, 0, 0.0),
        jan(4, 12, 0, 0.0),
        UntestedReason::FitFailed,
    );
    let failed = |fit: OrbitFitOptions| {
        let report = sp3_orbit_events(&refs, &with_fit(fit, ValidityMode::Permissive)).unwrap();
        [3, 4].map(|prn| {
            spans(report.timeline(gps(prn)).unwrap())
                .into_iter()
                .filter(|span| span.2 != UntestedReason::RunEnd)
                .collect::<Vec<_>>()
        })
    };
    let frames = OrbitFitOptions {
        propagation_context: PropagationContext::new()
            .with_body_fixed_frame_provider(Arc::new(FramesUntil(jan(5, 12, 0, 0.0)))),
        ..with_components(|components| {
            components.zonal = None;
            components.spherical_harmonic =
                Some(SphericalHarmonicGravityConfig::egm96(2, 0).unwrap());
        })
    };
    assert_eq!(failed(frames), [vec![g03_gap], vec![]]);

    // Budgets the arcs exceed.
    let steps = with_estimator(OrbitFitEstimator::Auto, |options| {
        options.integrator_options.max_steps = 1;
    });
    assert_eq!(failed(steps), [vec![g03_gap], vec![g04_gap]]);
    let evaluations = with_estimator(OrbitFitEstimator::Auto, |options| {
        options.solver_options.max_nfev = 1;
    });
    assert_eq!(failed(evaluations), [vec![g03_gap], vec![g04_gap]]);
}

#[test]
fn unusable_fixed_weather_ends_the_call_where_a_fit_reads_it() {
    let events = |parsed: &[Sp3; 3], space_weather| {
        let refs: Vec<&Sp3> = parsed.iter().collect();
        let fit = OrbitFitOptions {
            drag: Some(drag(SpaceWeather::default())),
            space_weather: Some(space_weather),
            ..OrbitFitOptions::default()
        };
        sp3_orbit_events(&refs, &with_fit(fit, ValidityMode::Permissive))
    };
    // The atmosphere model ends below the GPS orbits.
    let report = events(&products(), unusable_fixed_weather()).unwrap();
    assert!(arc_fit_failed(report.timeline(gps(3)).unwrap()));
    assert_eq!(
        Ok(report),
        events(
            &products(),
            SpaceWeatherSource::Fixed(SpaceWeather::default())
        )
    );

    // G03 with its positions scaled to about 780 km above the ground.
    let low = [SP3_004, SP3_005, SP3_006].map(|text| {
        let scaled = map_records(text, 3, |_, line| {
            let position: String = [4, 18, 32]
                .map(|column| {
                    let value: f64 = line[column..column + 14].trim().parse().unwrap();
                    format!("{:14.6}", 0.27 * value)
                })
                .concat();
            format!("{}{position}{}", &line[..4], &line[46..])
        });
        Sp3::parse_str(&scaled).unwrap()
    });
    assert_eq!(
        events(&low, unusable_fixed_weather()),
        Err(SatelliteEventError::GapFitOptions(
            OrbitFitOptionsError::Propagation(PropagationError::InvalidInput(
                "f107 not finite".into()
            ))
        ))
    );
}

/// Regression locks: the residuals of G03 and G04 across the gap of G03 for
/// fit options other than the default.
#[test]
fn accepted_fit_options_keep_the_residual_bits() {
    use OrbitFitEstimator::{Auto, NormalizedQr, TrustRegion};

    let parsed = g04_gap_products(0, 0);
    let refs: Vec<&Sp3> = parsed.iter().collect();
    let series = series::collect(&refs, &SatelliteSelection::All).unwrap();
    let cases = [
        (
            "geometry thresholds that are not finite",
            with_estimator(Auto, |options| {
                options.geometry_thresholds.cond_cutoff = f64::NAN;
                options.geometry_thresholds.gdop_cutoff = f64::INFINITY;
            }),
            [0x40a6_044a_48b7_3665, 0x4041_8580_cd35_2b84],
        ),
        (
            "zero minimum step",
            with_estimator(Auto, |options| options.integrator_options.min_step = 0.0),
            [0x40a6_044a_48b7_3665, 0x4041_8580_cd35_2b84],
        ),
        (
            "normalized QR with Dormand-Prince 5(4)",
            with_estimator(NormalizedQr, |options| {
                options.integrator_options.method = Some(IntegrationMethod::DormandPrince54);
            }),
            [0x40a6_044a_4099_425b, 0x4041_857f_aeba_d18b],
        ),
        (
            "normalized QR with Runge-Kutta 4",
            with_estimator(NormalizedQr, |options| {
                options.integrator = IntegratorKind::Rk4
            }),
            [0x40a6_044a_9272_57cb, 0x4041_8581_8a4e_0843],
        ),
        (
            "trust region",
            with_estimator(TrustRegion, |options| {
                options.force_model = ForceModelKind::two_body_j2();
            }),
            [0x40a6_56fa_0fc9_c731, 0x4068_f7a2_fc38_7b88],
        ),
    ];
    for (label, fit, bits) in cases {
        let options = GapFitOptions {
            fit,
            ..GapFitOptions::default()
        };
        let actual = [3, 4].map(|prn| {
            let fits = gap_fit_rms_m(&series, gps(prn), &options);
            assert_eq!(fits.len(), 1, "{label}, G{prn:02}");
            fits[0].2.to_bits()
        });
        assert_eq!(actual, bits, "{label}: {actual:#018x?}");
    }
}

/// The record with its coordinates zeroed and its valid clock and flags kept.
fn clock_only(line: &str) -> String {
    format!(
        "{}      0.000000      0.000000      0.000000{}",
        &line[..4],
        &line[46..]
    )
}

#[test]
fn post_event_seed_does_not_leap_across_a_later_broadcast_event() {
    let nav = BroadcastEphemeris::from_nav(NAV_005).unwrap();
    let options = BroadcastEventOptions::default();

    // G03 has healthy data sets through 06:00:18 and then enters its
    // maneuver outage at 07:48:48. An event ending at 06:30:00 has no
    // healthy data set before the maneuver; the seed must not leap across
    // the maneuver to the post-maneuver ephemeris at 12:30:18.
    let before_maneuver = SatelliteEvent::new(
        gps(3),
        SatelliteEventKind::ClockJump,
        jan(5, 6, 15, 0.0),
        Some(jan(5, 6, 30, 0.0)),
        Vec::new(),
    );
    assert_eq!(
        post_event_broadcast_seed(&nav, &before_maneuver, None, &options),
        Err(SatelliteEventError::NoPostEventEphemeris { satellite: gps(3) })
    );

    // Ending right at the maneuver start (07:48:48) likewise leaves no
    // healthy pre-maneuver data set.
    let touching_maneuver = SatelliteEvent::new(
        gps(3),
        SatelliteEventKind::ClockJump,
        jan(5, 6, 15, 0.0),
        Some(jan(5, 7, 48, 48.0)),
        Vec::new(),
    );
    assert_eq!(
        post_event_broadcast_seed(&nav, &touching_maneuver, None, &options),
        Err(SatelliteEventError::NoPostEventEphemeris { satellite: gps(3) })
    );

    // Ending at 05:45:00 still has the 06:00:18 healthy data set before the
    // maneuver begins at 07:48:48.
    let before_last_healthy = SatelliteEvent::new(
        gps(3),
        SatelliteEventKind::ClockJump,
        jan(5, 5, 30, 0.0),
        Some(jan(5, 5, 45, 0.0)),
        Vec::new(),
    );
    let seed = post_event_broadcast_seed(&nav, &before_last_healthy, None, &options).unwrap();
    assert_eq!(seed.post_event_j2000_s, jan(5, 5, 45, 0.0));
    assert!(seed.transmitted_j2000_s >= jan(5, 5, 45, 0.0));
    assert!(seed.transmitted_j2000_s < jan(5, 7, 48, 48.0));
    assert_eq!(
        seed.broadcast_history_s,
        jan(5, 7, 48, 48.0) - jan(5, 5, 45, 0.0)
    );

    // When the next broadcast event is a healthy-to-healthy clock step
    // `[D2, D3]` (no BroadcastHealth), D2 at the event's start is still usable
    // on the pre-step arc, whereas an event ending strictly between D2 and D3
    // has no pre-step data set and must not leap across the step to D3.
    let mut records = nav.records().to_vec();
    let g04_indices: Vec<usize> = records
        .iter()
        .enumerate()
        .filter(|(_, record)| record.satellite_id == gps(4))
        .map(|(index, _)| index)
        .collect();
    for &idx in &g04_indices[3..] {
        records[idx].clock.af0 += 1.0e-4;
    }
    let stepped = BroadcastEphemeris::new(records).unwrap();
    let sets = satellite_data_sets(&stepped, gps(4));
    let d2_tx = sets[2].transmitted_s;
    let d3_tx = sets[3].transmitted_s;
    let before_d2 = SatelliteEvent::new(
        gps(4),
        SatelliteEventKind::Maneuver,
        d2_tx - 600.0,
        Some(d2_tx - 300.0),
        Vec::new(),
    );
    let seed = post_event_broadcast_seed(&stepped, &before_d2, None, &options).unwrap();
    assert_eq!(seed.transmitted_j2000_s, d2_tx);
    assert_eq!(seed.broadcast_history_s, 300.0);

    let after_d2 = SatelliteEvent::new(
        gps(4),
        SatelliteEventKind::Maneuver,
        d2_tx - 600.0,
        Some(d2_tx),
        Vec::new(),
    );
    let seed = post_event_broadcast_seed(&stepped, &after_d2, None, &options).unwrap();
    assert_eq!(seed.transmitted_j2000_s, d2_tx);
    assert_eq!(seed.broadcast_history_s, 0.0);

    // Strictly inside `[d2_tx, d3_tx]` overlaps the broadcast step, so
    // `post_event_s` becomes `d3_tx` and selects `D3`.
    let inside_step = SatelliteEvent::new(
        gps(4),
        SatelliteEventKind::Maneuver,
        d2_tx + 60.0,
        Some(d2_tx + 120.0),
        Vec::new(),
    );
    let seed = post_event_broadcast_seed(&stepped, &inside_step, None, &options).unwrap();
    assert_eq!(seed.post_event_j2000_s, d3_tx);
    assert_eq!(seed.transmitted_j2000_s, d3_tx);
}

// Data sets before and after an event can share one transmission time: a file
// that states none gives each `toe` less half its fit interval, and an upload
// that changes the fit interval puts two of them at one epoch. The event then
// has no length, and the seed is still the data set that ends it.
#[test]
fn post_event_seed_is_the_data_set_that_ends_an_event_of_no_length() {
    let nav = BroadcastEphemeris::from_nav(NAV_005).unwrap();
    let options = BroadcastEventOptions::default();
    let of_g04: Vec<usize> = nav
        .records()
        .iter()
        .enumerate()
        .filter(|(_, record)| record.satellite_id == gps(4))
        .map(|(index, _)| index)
        .collect();
    let check = |edited: &BroadcastEphemeris, kind, before: usize, after: usize| {
        let sets = satellite_data_sets(edited, gps(4));
        let shared_s = sets[before].transmitted_s;
        assert_eq!(sets[after].transmitted_s, shared_s);
        assert!(sets[before].toe_s < sets[after].toe_s);
        let report = broadcast_events(edited, &options).unwrap();
        let timeline = report.timeline(gps(4)).unwrap();
        let found: Vec<&SatelliteEvent> = timeline.events.iter().collect();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].kind, kind);
        assert_eq!(found[0].start_j2000_s, shared_s);
        assert_eq!(found[0].end_j2000_s, Some(shared_s));
        // The broadcast event itself, one that ends at its epoch, and one of a
        // precise product around it.
        let ending =
            SatelliteEvent::new(gps(4), kind, shared_s - 300.0, Some(shared_s), Vec::new());
        let around = SatelliteEvent::new(
            gps(4),
            kind,
            shared_s - 300.0,
            Some(shared_s + 300.0),
            Vec::new(),
        );
        for event in [found[0], &ending, &around] {
            let seed = post_event_broadcast_seed(edited, event, None, &options).unwrap();
            assert_eq!(seed.post_event_j2000_s, shared_s);
            assert_eq!(seed.toe_j2000_s, sets[after].toe_s);
            assert_eq!(seed.broadcast_history_s, timeline.last_j2000_s - shared_s);
        }
    };

    // A clock step between a 4 h fit at `toe` 02:00 and an 8 h fit at 04:00.
    let mut records = nav.records().to_vec();
    for (block, hours) in [(1, 4.0), (2, 8.0)] {
        let record = &mut records[of_g04[block]];
        record.stated.transmission_time_sow = None;
        record.fit_interval_s = Some(hours * 3600.0);
    }
    for &index in &of_g04[2..] {
        records[index].clock.af0 += 1.0e-4;
    }
    let stepped = BroadcastEphemeris::new(records).unwrap();
    check(&stepped, SatelliteEventKind::ClockJump, 1, 2);

    // An unusable data set between the two, and the satellite 2e-5 rad, about
    // 530 m, ahead on its orbit after it.
    let mut records = nav.records().to_vec();
    let shared = records[of_g04[2]].transmission_time_sow();
    assert!(shared.is_some());
    for &index in &of_g04[3..5] {
        records[index].stated.transmission_time_sow = shared;
    }
    records[of_g04[3]].sv_health = 63.0;
    for &index in &of_g04[4..] {
        records[index].elements.m0 += 2.0e-5;
    }
    let moved = BroadcastEphemeris::new(records).unwrap();
    check(&moved, SatelliteEventKind::Maneuver, 2, 4);
}

#[test]
fn post_event_seed_skips_isolated_defective_data_sets() {
    let nav = BroadcastEphemeris::from_nav(NAV_2020).unwrap();
    let options = BroadcastEventOptions::default();
    let c02 = sat(GnssSystem::BeiDou, 2);
    let report = broadcast_events(&nav, &options).unwrap();
    let timeline = report.timeline(c02).unwrap();
    assert!(timeline.untested.iter().any(|span| {
        span.start_j2000_s == 646_250_384.0 && span.reason == UntestedReason::IsolatedDataSet
    }));

    // Event ending 60 s before the defective isolated data set at 646250384 s:
    // the seed must skip that defective record and pick the next clean one.
    let prior = SatelliteEvent::new(
        c02,
        SatelliteEventKind::ClockJump,
        646_249_484.0,
        Some(646_250_324.0),
        Vec::new(),
    );
    let seed = post_event_broadcast_seed(&nav, &prior, None, &options).unwrap();
    assert_ne!(seed.transmitted_j2000_s, 646_250_384.0);
    assert!(seed.transmitted_j2000_s > 646_250_384.0);

    // The earlier isolated records on C01 and C02 at 646243184 s are also
    // skipped.
    for prn in [1, 2] {
        let s = sat(GnssSystem::BeiDou, prn);
        let ev = SatelliteEvent::new(
            s,
            SatelliteEventKind::ClockJump,
            646_242_284.0,
            Some(646_243_124.0),
            Vec::new(),
        );
        let seed = post_event_broadcast_seed(&nav, &ev, None, &options).unwrap();
        assert_ne!(seed.transmitted_j2000_s, 646_243_184.0, "C{prn:02}");
        assert!(seed.transmitted_j2000_s > 646_243_184.0, "C{prn:02}");
    }

    // When a clean data set and an isolated defective data set share the
    // same transmission time (as repeated BeiDou records in NAV_2020 do),
    // the clean record is still selectable while the defective one is skipped.
    let mut checked_shared_tx = false;
    for (&satellite, timeline) in &report.satellites {
        if !timeline.events.is_empty() {
            continue;
        }
        let sets = satellite_data_sets(&nav, satellite);
        let analyzed = analyze_data_sets(satellite, &sets, &options).unwrap();
        for (idx, set) in sets.iter().enumerate() {
            if !analyzed.rejected[idx] {
                continue;
            }
            if let Some(clean) = sets.iter().enumerate().find_map(|(i, other)| {
                (i != idx
                    && other.healthy
                    && !analyzed.rejected[i]
                    && other.transmitted_s == set.transmitted_s)
                    .then_some(other)
            }) {
                let ev = SatelliteEvent::new(
                    satellite,
                    SatelliteEventKind::ClockJump,
                    set.transmitted_s - 600.0,
                    Some(set.transmitted_s - 60.0),
                    Vec::new(),
                );
                let seed = post_event_broadcast_seed(&nav, &ev, None, &options).unwrap();
                assert_eq!(seed.transmitted_j2000_s, clean.transmitted_s);
                assert_eq!(seed.toe_j2000_s, clean.toe_s);
                checked_shared_tx = true;
                break;
            }
        }
        if checked_shared_tx {
            break;
        }
    }
    assert!(checked_shared_tx);
}

#[test]
fn isolated_defective_data_set_before_an_outage_leaves_no_spurious_event() {
    let nav = BroadcastEphemeris::from_nav(NAV_005).unwrap();
    let options = BroadcastEventOptions::default();
    let mut records = nav.records().to_vec();
    let g04_indices: Vec<usize> = records
        .iter()
        .enumerate()
        .filter(|(_, record)| record.satellite_id == gps(4))
        .map(|(index, _)| index)
        .collect();
    // Block 2 shifted by +1e-4 s (isolated defective record), block 3 marked
    // unhealthy (sv_health = 63).
    records[g04_indices[2]].clock.af0 += 1.0e-4;
    records[g04_indices[3]].sv_health = 63.0;
    let edited = BroadcastEphemeris::new(records).unwrap();
    let data_sets = satellite_data_sets(&edited, gps(4));
    let block2_tx = data_sets[2].transmitted_s;
    let block3_tx = data_sets[3].transmitted_s;
    let block4_tx = data_sets[4].transmitted_s;

    let report = broadcast_events(&edited, &options).unwrap();
    let g04 = report.timeline(gps(4)).unwrap();
    assert_eq!(
        g04.untested,
        [UntestedInterval {
            start_j2000_s: block2_tx,
            end_j2000_s: block2_tx,
            reason: UntestedReason::IsolatedDataSet,
        }]
    );
    assert_eq!(g04.events.len(), 1, "{:?}", g04.events);
    assert_eq!(g04.events[0].kind, SatelliteEventKind::Outage);
    assert_eq!(g04.events[0].start_j2000_s, block3_tx);
    assert_eq!(g04.events[0].end_j2000_s, Some(block4_tx));

    // When a defective record is accepted first (staying inside the bound of
    // its predecessor and closing an outage) and only retracted when the next
    // healthy record agrees with the earlier one, the outage it closed must
    // extend to the clean record and no spurious step may remain.
    let mut records = nav.records().to_vec();
    records[g04_indices[1]].sv_health = 63.0;
    records[g04_indices[2]].clock.af0 += 8.0e-7;
    for &idx in &g04_indices[3..] {
        records[idx].clock.af0 -= 3.0e-7;
    }
    let edited = BroadcastEphemeris::new(records).unwrap();
    let data_sets = satellite_data_sets(&edited, gps(4));
    let report = broadcast_events(&edited, &options).unwrap();
    let g04 = report.timeline(gps(4)).unwrap();
    assert_eq!(
        g04.untested,
        [UntestedInterval {
            start_j2000_s: data_sets[2].transmitted_s,
            end_j2000_s: data_sets[2].transmitted_s,
            reason: UntestedReason::IsolatedDataSet,
        }]
    );
    assert_eq!(g04.events.len(), 1, "{:?}", g04.events);
    assert_eq!(g04.events[0].kind, SatelliteEventKind::Outage);
    assert_eq!(g04.events[0].start_j2000_s, data_sets[1].transmitted_s);
    assert_eq!(g04.events[0].end_j2000_s, Some(data_sets[3].transmitted_s));
}

#[test]
fn sp3_timeline_bounds_follow_the_modality_being_tested() {
    let day4 = Sp3::parse_str(SP3_004).unwrap();
    let day5 = Sp3::parse_str(SP3_005).unwrap();

    // On day 005, G03 carries 37 position records and zero clocks.
    let clock_day5 = sp3_clock_events(&[&day5], &ClockJumpOptions::default()).unwrap();
    assert_eq!(clock_day5.timeline(gps(3)), None);
    assert!(clock_day5.timeline(gps(4)).is_some());

    // Across day 004 and day 005, G03's clocks stop at day 004 23:45.
    let clock_days45 = sp3_clock_events(&[&day4, &day5], &ClockJumpOptions::default()).unwrap();
    let g03 = clock_days45.timeline(gps(3)).unwrap();
    assert_eq!(g03.first_j2000_s, jan(4, 0, 0, 0.0));
    assert_eq!(g03.last_j2000_s, jan(4, 23, 45, 0.0));
    let arcs = g03.event_free_arcs(FitTarget::Clock);
    assert_eq!(arcs.len(), 1);
    assert_eq!(
        (arcs[0].start_j2000_s, arcs[0].end_j2000_s),
        (jan(4, 0, 0, 0.0), jan(4, 23, 45, 0.0))
    );

    // Symmetrically, G04 with clock-only records from 12:00 to 23:45 on day
    // 004 ends its orbit timeline at 11:45.
    let afternoon_clock_only = edit_records(SP3_004, 4, |minutes| minutes >= 12 * 60, clock_only);
    let edited = Sp3::parse_str(&afternoon_clock_only).unwrap();
    let orbit = sp3_orbit_events(&[&edited], &Sp3OrbitEventOptions::default()).unwrap();
    let g04 = orbit.timeline(gps(4)).unwrap();
    assert_eq!(g04.first_j2000_s, jan(4, 0, 0, 0.0));
    assert_eq!(g04.last_j2000_s, jan(4, 11, 45, 0.0));
    let arcs = g04.event_free_arcs(FitTarget::Orbit);
    assert_eq!(arcs.len(), 1);
    assert_eq!(
        (arcs[0].start_j2000_s, arcs[0].end_j2000_s),
        (jan(4, 0, 0, 0.0), jan(4, 11, 45, 0.0))
    );

    // A satellite with only clock-only records all day and no maneuver flag
    // is omitted from sp3_orbit_events.
    let all_clock_only = edit_records(SP3_004, 4, |_| true, clock_only);
    let edited = Sp3::parse_str(&all_clock_only).unwrap();
    let orbit = sp3_orbit_events(&[&edited], &Sp3OrbitEventOptions::default()).unwrap();
    assert_eq!(orbit.timeline(gps(4)), None);

    // An E-flagged clockless record on day 005 is kept by sp3_clock_events
    // with its flag event; an M-flagged clock-only record is kept by
    // sp3_orbit_events with its flag event.
    let flagged_day5 = edit_records(
        SP3_005,
        3,
        |minutes| minutes == 180,
        |line| flagged(line, 75, 'E'),
    );
    let flagged_day5 = Sp3::parse_str(&flagged_day5).unwrap();
    let clock_flagged = sp3_clock_events(&[&flagged_day5], &ClockJumpOptions::default()).unwrap();
    let g03 = clock_flagged.timeline(gps(3)).unwrap();
    assert_eq!(g03.first_j2000_s, jan(5, 3, 0, 0.0));
    assert_eq!(g03.last_j2000_s, jan(5, 3, 0, 0.0));
    assert_eq!(g03.events.len(), 1);
    assert_eq!(
        g03.events[0].evidence,
        [EventEvidence::Sp3ClockEventFlag { records: 1 }]
    );

    let clock_days45_flagged =
        sp3_clock_events(&[&day4, &flagged_day5], &ClockJumpOptions::default()).unwrap();
    let g03 = clock_days45_flagged.timeline(gps(3)).unwrap();
    assert_eq!(g03.first_j2000_s, jan(4, 0, 0, 0.0));
    assert_eq!(g03.last_j2000_s, jan(5, 3, 0, 0.0));
    assert!(g03.untested.iter().any(|span| {
        span.start_j2000_s == jan(4, 23, 45, 0.0)
            && span.end_j2000_s == jan(5, 3, 0, 0.0)
            && span.reason == UntestedReason::ClockGap
    }));

    let flagged_clock_only = edit_records(
        &all_clock_only,
        4,
        |minutes| minutes == 360,
        |line| flagged(line, 79, 'M'),
    );
    let flagged_clock_only = Sp3::parse_str(&flagged_clock_only).unwrap();
    let orbit_flagged =
        sp3_orbit_events(&[&flagged_clock_only], &Sp3OrbitEventOptions::default()).unwrap();
    let g04 = orbit_flagged.timeline(gps(4)).unwrap();
    assert_eq!(g04.first_j2000_s, jan(4, 6, 0, 0.0));
    assert_eq!(g04.last_j2000_s, jan(4, 6, 0, 0.0));
    assert_eq!(g04.events.len(), 1);
    assert_eq!(
        g04.events[0].evidence,
        [EventEvidence::Sp3ManeuverFlag { records: 1 }]
    );
}

#[test]
fn post_event_seed_refuses_invalid_event_bounds() {
    let nav = BroadcastEphemeris::from_nav(NAV_005).unwrap();
    let options = BroadcastEventOptions::default();

    let neg_inf_end = SatelliteEvent::new(
        gps(3),
        SatelliteEventKind::Maneuver,
        jan(5, 7, 0, 0.0),
        Some(f64::NEG_INFINITY),
        Vec::new(),
    );
    assert_eq!(
        post_event_broadcast_seed(&nav, &neg_inf_end, None, &options),
        Err(SatelliteEventError::InvalidEvent {
            satellite: gps(3),
            reason: "end epoch is not finite",
        })
    );

    let nan_start = SatelliteEvent::new(
        gps(3),
        SatelliteEventKind::Maneuver,
        f64::NAN,
        Some(jan(5, 8, 0, 0.0)),
        Vec::new(),
    );
    assert_eq!(
        post_event_broadcast_seed(&nav, &nan_start, None, &options),
        Err(SatelliteEventError::InvalidEvent {
            satellite: gps(3),
            reason: "start epoch is not finite",
        })
    );

    let inverted = SatelliteEvent::new(
        gps(3),
        SatelliteEventKind::Maneuver,
        jan(5, 13, 0, 0.0),
        Some(jan(5, 12, 30, 18.0)),
        Vec::new(),
    );
    assert_eq!(
        post_event_broadcast_seed(&nav, &inverted, None, &options),
        Err(SatelliteEventError::InvalidEvent {
            satellite: gps(3),
            reason: "start epoch follows end epoch",
        })
    );

    let nan_evidence = SatelliteEvent::new(
        gps(3),
        SatelliteEventKind::Maneuver,
        jan(5, 7, 48, 48.0),
        Some(jan(5, 12, 30, 18.0)),
        vec![EventEvidence::HoldOutResidual {
            residual_m: f64::NAN,
            tolerance_m: 1.0,
        }],
    );
    assert_eq!(
        post_event_broadcast_seed(&nav, &nan_evidence, None, &options),
        Err(SatelliteEventError::InvalidEvent {
            satellite: gps(3),
            reason: "evidence holds a value that is not finite",
        })
    );
}

#[test]
fn clock_series_jumps_handles_extreme_finite_values_without_non_finite_ok() {
    // Alternating ±0.7e308 every 10 s with threshold_sigmas = 0.5: the true
    // phase departures are ∓2.8e308 s, which exceed f64::MAX, so the call
    // must return a typed overflow error rather than Ok with step_s = ±inf.
    let alternating: Vec<ClockSample> = (0..20)
        .map(|i| {
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            ClockSample::new(10.0 * f64::from(i), sign * 0.7e308)
        })
        .collect();
    let opts = ClockJumpOptions {
        threshold_sigmas: 0.5,
        ..ClockJumpOptions::default()
    };
    assert_eq!(
        clock_series_jumps(gps(1), &alternating, &opts),
        Err(SatelliteEventError::NumericOverflow {
            satellite: gps(1),
            quantity: "clock_step_s",
        })
    );

    // Step from -1e308 to +1e308 at 30 s spacing: true step is +2e308 s
    // (> f64::MAX). Must return a typed overflow error rather than dropping
    // the jump as TooFewSamples.
    let huge_step: Vec<ClockSample> = (0..20)
        .map(|i| {
            let clock = if i < 10 { -1.0e308 } else { 1.0e308 };
            ClockSample::new(30.0 * f64::from(i), clock)
        })
        .collect();
    assert_eq!(
        clock_series_jumps(gps(1), &huge_step, &ClockJumpOptions::default()),
        Err(SatelliteEventError::NumericOverflow {
            satellite: gps(1),
            quantity: "clock_step_s",
        })
    );

    // Step from -0.5e308 to +0.5e308 across a 0.01 s interval: the rate
    // (1e310 s/s) overflows f64, yet the step (+1e308 s) and noise (0 s) are
    // finite and must be detected rather than dropped as TooFewSamples.
    let finite_step_high_rate: Vec<ClockSample> = (0..20)
        .map(|i| {
            let clock = if i < 10 { -0.5e308 } else { 0.5e308 };
            ClockSample::new(0.01 * f64::from(i), clock)
        })
        .collect();
    let timeline =
        clock_series_jumps(gps(1), &finite_step_high_rate, &ClockJumpOptions::default()).unwrap();
    assert!(timeline.untested.is_empty(), "{:?}", timeline.untested);
    assert_eq!(timeline.events.len(), 1, "{:?}", timeline.events);
    let [EventEvidence::ClockSeriesStep {
        step_s, noise_s, ..
    }] = timeline.events[0].evidence[..]
    else {
        panic!("evidence {:?}", timeline.events[0].evidence);
    };
    assert!(step_s.is_finite() && (step_s - 1.0e308).abs() <= 1.0e293);
    assert_eq!(noise_s, 0.0);

    // Even count of alternating ±0.7e308 pairs with default 5-sigma threshold:
    // no rate exceeds the threshold, so no jump is emitted and Ok is returned.
    let balanced: Vec<ClockSample> = (0..21)
        .map(|i| {
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            ClockSample::new(10.0 * f64::from(i), sign * 0.7e308)
        })
        .collect();
    let timeline = clock_series_jumps(gps(1), &balanced, &ClockJumpOptions::default()).unwrap();
    assert!(timeline.events.is_empty());
    assert!(timeline.untested.is_empty());

    // Two samples spanning more than f64::MAX seconds have one difference,
    // fewer than min_differences, and must be reported as TooFewSamples.
    let two_far = [
        ClockSample::new(-1.0e308, 0.0),
        ClockSample::new(1.0e308, 0.0),
    ];
    let timeline = clock_series_jumps(gps(1), &two_far, &ClockJumpOptions::default()).unwrap();
    assert_eq!(
        spans(&timeline),
        [(-1.0e308, 1.0e308, UntestedReason::TooFewSamples)]
    );
}

#[test]
fn combine_refuses_corrupted_report_fields() {
    let valid_timeline = || {
        SatelliteTimeline::new(
            gps(4),
            jan(5, 0, 0, 0.0),
            jan(5, 23, 45, 0.0),
            Vec::new(),
            Vec::new(),
        )
    };
    let report_with = |timeline: SatelliteTimeline| {
        let mut map = BTreeMap::new();
        map.insert(gps(4), timeline);
        SatelliteEventReport::new(TimeScale::Gpst, map)
    };
    let empty = || SatelliteEventReport::new(TimeScale::Gpst, BTreeMap::new());

    // Non-finite timeline bound (in self and in other).
    let mut bad = valid_timeline();
    bad.first_j2000_s = f64::NAN;
    assert_eq!(
        report_with(bad.clone()).combine(empty()),
        Err(SatelliteEventError::InvalidTimeline {
            satellite: gps(4),
            reason: "first or last epoch is not finite",
        })
    );
    assert_eq!(
        empty().combine(report_with(bad)),
        Err(SatelliteEventError::InvalidTimeline {
            satellite: gps(4),
            reason: "first or last epoch is not finite",
        })
    );

    // Inverted timeline bounds.
    let mut bad = valid_timeline();
    bad.first_j2000_s = jan(5, 12, 0, 0.0);
    bad.last_j2000_s = jan(5, 6, 0, 0.0);
    assert_eq!(
        report_with(bad).combine(empty()),
        Err(SatelliteEventError::InvalidTimeline {
            satellite: gps(4),
            reason: "first epoch follows last epoch",
        })
    );

    // Mismatched map key vs timeline.satellite.
    let mut bad = valid_timeline();
    bad.satellite = gps(5);
    assert_eq!(
        report_with(bad).combine(empty()),
        Err(SatelliteEventError::InvalidTimeline {
            satellite: gps(4),
            reason: "satellite differs from its map key",
        })
    );

    // Event with NaN start or mismatched satellite or non-finite evidence.
    let mut bad = valid_timeline();
    bad.events.push(SatelliteEvent::new(
        gps(4),
        SatelliteEventKind::Maneuver,
        f64::NAN,
        Some(jan(5, 6, 0, 0.0)),
        Vec::new(),
    ));
    assert_eq!(
        report_with(bad).combine(empty()),
        Err(SatelliteEventError::InvalidEvent {
            satellite: gps(4),
            reason: "start epoch is not finite",
        })
    );

    let mut bad = valid_timeline();
    bad.events.push(SatelliteEvent::new(
        gps(5),
        SatelliteEventKind::Maneuver,
        jan(5, 3, 0, 0.0),
        Some(jan(5, 6, 0, 0.0)),
        Vec::new(),
    ));
    assert_eq!(
        report_with(bad).combine(empty()),
        Err(SatelliteEventError::InvalidEvent {
            satellite: gps(5),
            reason: "satellite differs from its timeline",
        })
    );

    let mut bad = valid_timeline();
    bad.events.push(SatelliteEvent::new(
        gps(4),
        SatelliteEventKind::ClockJump,
        jan(5, 3, 0, 0.0),
        Some(jan(5, 6, 0, 0.0)),
        vec![EventEvidence::ClockSeriesStep {
            step_s: f64::INFINITY,
            noise_s: 1.0e-10,
            threshold_sigmas: 5.0,
        }],
    ));
    assert_eq!(
        report_with(bad).combine(empty()),
        Err(SatelliteEventError::InvalidEvent {
            satellite: gps(4),
            reason: "evidence holds a value that is not finite",
        })
    );

    // Untested span with inverted bounds.
    let mut bad = valid_timeline();
    bad.untested.push(UntestedInterval {
        start_j2000_s: jan(5, 12, 0, 0.0),
        end_j2000_s: jan(5, 6, 0, 0.0),
        reason: UntestedReason::ClockGap,
    });
    assert_eq!(
        report_with(bad).combine(empty()),
        Err(SatelliteEventError::InvalidTimeline {
            satellite: gps(4),
            reason: "untested span start follows end",
        })
    );

    // Non-finite mutated timeline/event fields do not leak NaN or infinity
    // from clean_history_after_s, event_free_arcs or size().
    let mut mutated = valid_timeline();
    mutated.events.push(SatelliteEvent::new(
        gps(4),
        SatelliteEventKind::ClockJump,
        jan(5, 3, 0, 0.0),
        Some(f64::NEG_INFINITY),
        vec![EventEvidence::ClockSeriesStep {
            step_s: f64::NAN,
            noise_s: 1.0e-10,
            threshold_sigmas: 5.0,
        }],
    ));
    assert_eq!(mutated.clean_history_after_s(0), None);
    assert!(mutated.event_free_arcs(FitTarget::Clock).is_empty());
    assert_eq!(mutated.events[0].size(), None);
}

// The history after an event has no value where the arcs have none: a timeline
// or an event whose bounds are not finite, or end before they start.
#[test]
fn clean_history_has_no_value_where_the_bounds_are_invalid() {
    let event = |start_s: f64, end_s: f64| {
        SatelliteEvent::new(
            gps(4),
            SatelliteEventKind::Maneuver,
            start_s,
            Some(end_s),
            Vec::new(),
        )
    };
    let timeline = SatelliteTimeline::new(gps(4), 0.0, 100.0, vec![event(10.0, 20.0)], Vec::new());
    assert_eq!(timeline.clean_history_after_s(0), Some(80.0));

    let mut invalid = Vec::new();
    for first_j2000_s in [f64::NAN, f64::NEG_INFINITY, 200.0] {
        let mut bad = timeline.clone();
        bad.first_j2000_s = first_j2000_s;
        invalid.push(bad);
    }
    let mut bad = timeline.clone();
    bad.events[0] = event(50.0, 20.0);
    invalid.push(bad);
    let mut bad = timeline.clone();
    bad.events.push(event(60.0, 15.0));
    invalid.push(bad);
    for bad in invalid {
        assert_eq!(bad.clean_history_after_s(0), None, "{bad:?}");
        assert!(bad.event_free_arcs(FitTarget::Orbit).is_empty(), "{bad:?}");
    }
}

#[test]
fn sp3_events_do_not_depend_on_slice_order_when_first_epochs_tie() {
    // Two products spanning the exact same day: one clean, one with a 5 m orbit
    // kink (< 10 m product disagreement bound, > 1 m hold-out tolerance) and a
    // 50 ns clock step.
    let modified = map_records(SP3_004, 4, |minutes, line| {
        let mut out = if minutes == 10 * 60 {
            shifted_x(line, 0.005)
        } else {
            line.to_string()
        };
        if minutes >= 10 * 60 {
            let clk: f64 = out[46..60].trim().parse().unwrap();
            out = format!("{}{:14.6}{}", &out[..46], clk + 0.05, &out[60..]);
        }
        out
    });
    let clean = Sp3::parse_str(SP3_004).unwrap();
    let perturbed = Sp3::parse_str(&modified).unwrap();

    let orbit_opts = Sp3OrbitEventOptions {
        satellites: SatelliteSelection::Satellites(vec![gps(4)]),
        gap_fit: None,
        ..Sp3OrbitEventOptions::default()
    };
    let orbit_ab = sp3_orbit_events(&[&clean, &perturbed], &orbit_opts).unwrap();
    let orbit_ba = sp3_orbit_events(&[&perturbed, &clean], &orbit_opts).unwrap();
    assert_eq!(orbit_ab, orbit_ba);

    let clock_opts = ClockJumpOptions {
        satellites: SatelliteSelection::Satellites(vec![gps(4)]),
        ..ClockJumpOptions::default()
    };
    let clock_ab = sp3_clock_events(&[&clean, &perturbed], &clock_opts).unwrap();
    let clock_ba = sp3_clock_events(&[&perturbed, &clean], &clock_opts).unwrap();
    assert_eq!(clock_ab, clock_ba);
}

#[test]
fn sp3_flag_runs_handle_out_of_order_and_duplicate_epochs() {
    let text = "\
#dP2024  1  5  0  0  0.00000000       4 ORBIT IGS20 FIT  IGS\n\
## 2295 432000.00000000   900.00000000 60314 0.0000000000000\n\
+    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0\n\
%c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n\
*  2024  1  5  0 30  0.00000000\n\
PG01  15000.000000 -20000.000000   5000.000000    100.000000\n\
*  2024  1  5  0 15  0.00000000\n\
PG01  15100.000000 -20000.000000   5000.000000    100.000000              E   M\n\
*  2024  1  5  0 15  0.00000000\n\
PG01  15100.000000 -20000.000000   5000.000000    100.000000              E   M\n\
*  2024  1  5  0 45  0.00000000\n\
PG01  15200.000000 -20000.000000   5000.000000    100.000000\n\
EOF\n";
    let product = Sp3::parse_str(text).unwrap();
    let orbit = sp3_orbit_events(&[&product], &Sp3OrbitEventOptions::default()).unwrap();
    let clock = sp3_clock_events(&[&product], &ClockJumpOptions::default()).unwrap();

    for (label, report, expected_evidence) in [
        (
            "orbit",
            &orbit,
            EventEvidence::Sp3ManeuverFlag { records: 1 },
        ),
        (
            "clock",
            &clock,
            EventEvidence::Sp3ClockEventFlag { records: 1 },
        ),
    ] {
        let tl = report.timeline(gps(1)).unwrap();
        assert_eq!(tl.events.len(), 1, "{label}");
        let ev = &tl.events[0];
        assert!(
            ev.start_j2000_s <= ev.end_j2000_s.unwrap(),
            "{label} inverted bounds: {ev:?}"
        );
        assert_eq!(ev.start_j2000_s, jan(5, 0, 0, 0.0), "{label}");
        assert_eq!(ev.end_j2000_s, Some(jan(5, 0, 15, 0.0)), "{label}");
        assert_eq!(ev.evidence, [expected_evidence], "{label}");
        assert_eq!(tl.clean_history_after_s(0), Some(1800.0), "{label}");
    }
    orbit.combine(clock).unwrap();
}

#[test]
fn broadcast_events_do_not_depend_on_record_order_when_timestamps_tie() {
    let nav = BroadcastEphemeris::from_nav(NAV_005).unwrap();
    let g04_recs: Vec<_> = nav
        .records()
        .iter()
        .filter(|r| r.satellite_id == gps(4))
        .copied()
        .collect();
    let healthy = g04_recs[0];
    let mut unhealthy = g04_recs[0];
    unhealthy.sv_health = 63.0;

    let ab = BroadcastEphemeris::new(vec![healthy, unhealthy]).unwrap();
    let ba = BroadcastEphemeris::new(vec![unhealthy, healthy]).unwrap();
    let opts = BroadcastEventOptions::default();
    let rep_ab = broadcast_events(&ab, &opts).unwrap();
    let rep_ba = broadcast_events(&ba, &opts).unwrap();
    assert_eq!(rep_ab, rep_ba);
    // Unhealthy before healthy at the same transmission time closes the outage there.
    let ev = &rep_ab.timeline(gps(4)).unwrap().events[0];
    assert_eq!(ev.end_j2000_s, Some(ev.start_j2000_s));
}

#[test]
fn broadcast_negative_health_and_corrupt_transmission_time_are_handled() {
    let nav = BroadcastEphemeris::from_nav(NAV_005).unwrap();
    let g04_recs: Vec<_> = nav
        .records()
        .iter()
        .filter(|r| r.satellite_id == gps(4))
        .copied()
        .collect();

    // Negative health word (-1.0) is excluded by RTKLIB satexclude and must
    // report a nonzero BroadcastHealth word.
    let mut neg_health = g04_recs[0];
    neg_health.sv_health = -1.0;
    let b_neg = BroadcastEphemeris::new(vec![neg_health, g04_recs[1]]).unwrap();
    let rep_neg = broadcast_events(&b_neg, &BroadcastEventOptions::default()).unwrap();
    let ev_neg = &rep_neg.timeline(gps(4)).unwrap().events[0];
    assert!(
        matches!(
            ev_neg.evidence.first(),
            Some(EventEvidence::BroadcastHealth { health, records: 1 }) if *health != 0
        ),
        "expected nonzero health word for sv_health = -1.0, got {:?}",
        ev_neg.evidence
    );

    // Corrupt negative transmission_time_sow (-8e8) cannot be adjusted within
    // half a week of toc and must fall back to the curve-fit start rather than
    // placing the event 25 years in the past.
    let mut bad_tx = g04_recs[0];
    bad_tx.stated.transmission_time_sow = Some(-8.0e8);
    bad_tx.sv_health = 63.0;
    let b_tx = BroadcastEphemeris::new(vec![bad_tx, g04_recs[1]]).unwrap();
    let rep_tx = broadcast_events(&b_tx, &BroadcastEventOptions::default()).unwrap();
    let ev_tx = &rep_tx.timeline(gps(4)).unwrap().events[0];
    let expected_end = ev_tx.end_j2000_s.unwrap();
    assert!(
        expected_end - ev_tx.start_j2000_s < 86_400.0,
        "corrupt transmission_time_sow shifted start far into the past: {ev_tx:?}"
    );
}

#[test]
fn clean_history_is_zero_when_a_zero_duration_event_starts_at_event_end() {
    use SatelliteEventKind::{ClockJump, Maneuver};
    let timeline = SatelliteTimeline::new(
        gps(1),
        0.0,
        1000.0,
        vec![
            event(Maneuver, 100.0, Some(200.0)),
            event(ClockJump, 200.0, Some(200.0)),
        ],
        Vec::new(),
    );
    assert_eq!(timeline.clean_history_after_s(0), Some(0.0));
    assert_eq!(timeline.clean_history_after_s(1), Some(800.0));
}

#[test]
fn hold_out_events_distinguish_sub_microsecond_epochs() {
    let n = 35_u32;
    let dt = 5.0e-7_f64;
    let kink = 17_u32;
    let mut text = format!(
        "#dP2024  1  5  0  0  0.00000000      {n:2} ORBIT IGS20 FIT  IGS\n\
         ## 2295 432000.00000000    0.00000050 60314 0.0000000000000\n\
         +    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0\n\
         %c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n"
    );
    for i in 0..n {
        let sec = f64::from(i) * dt;
        text.push_str(&format!("*  2024  1  5  0  0 {sec:11.8}\n"));
        let x = 15000.0 + f64::from(i) * 0.001 + if i == kink { 0.01 } else { 0.0 };
        text.push_str(&format!(
            "PG01{x:14.6}{:14.6}{:14.6}{:14.6}\n",
            -20000.0, 5000.0, 100.0
        ));
    }
    text.push_str("EOF\n");
    let product = Sp3::parse_str(&text).unwrap();
    let opts = Sp3OrbitEventOptions {
        gap_fit: None,
        hold_out_tolerance_m: Some(1.0),
        ..Sp3OrbitEventOptions::default()
    };
    let report = sp3_orbit_events(&[&product], &opts).unwrap();
    let tl = report.timeline(gps(1)).unwrap();
    assert_eq!(tl.events.len(), 1, "{:?}", tl.events);
    let ev = &tl.events[0];
    let t0 = jan(5, 0, 0, 0.0);
    let center = 0.5 * (ev.start_j2000_s + ev.end_j2000_s.unwrap());
    let expected_center = t0 + f64::from(kink) * dt;
    assert!(
        (center - expected_center).abs() < 1.0e-9,
        "expected event centered at kink epoch {expected_center}, got {ev:?}"
    );
    assert!(
        ev.start_j2000_s > t0 && ev.end_j2000_s.unwrap() < t0 + f64::from(n - 1) * dt,
        "expected event bounded inside the interior, got {ev:?}"
    );
    // Run ends are the first 10 and last 10 intervals (indices 0..10 and 24..34).
    assert_eq!(tl.untested.len(), 2, "{:?}", tl.untested);
    assert!((tl.untested[0].end_j2000_s - (t0 + 10.0 * dt)).abs() < 1.0e-9);
    assert!((tl.untested[1].start_j2000_s - (t0 + 24.0 * dt)).abs() < 1.0e-9);
}

#[test]
fn cnav_records_are_order_independent_and_distinct_parameters_are_kept() {
    use crate::rinex_nav::{CnavParameters, NavMessage};

    let nav = BroadcastEphemeris::from_nav(NAV_005).unwrap();
    let base = *nav
        .records()
        .iter()
        .find(|r| r.satellite_id == gps(3))
        .unwrap();

    let make_cnav = |toe_shift_s: f64,
                     tx_sow: f64,
                     adot_m_s: f64,
                     delta_n0_dot_rad_s2: f64,
                     top_shift_s: f64| {
        let mut rec = base;
        rec.message = NavMessage::GpsCnav;
        rec.issue_of_data = None;
        rec.fit_interval_s = None;
        rec.stated.transmission_time_sow = None;
        rec.toe.tow_s += toe_shift_s;
        rec.elements.toe_sow += toe_shift_s;
        rec.toc.tow_s += toe_shift_s;
        rec.clock.toc_sow += toe_shift_s;
        let mut top = rec.toe;
        top.tow_s += top_shift_s;
        rec.cnav = Some(CnavParameters {
            adot_m_s,
            delta_n0_dot_rad_s2,
            top,
            ura_ed_index: 0,
            ura_ned0_index: 0,
            ura_ned1_index: 0,
            ura_ned2_index: 0,
            transmission_time_sow: tx_sow,
            flags: None,
        });
        rec
    };

    let tx0 = base.toe.tow_s - 3600.0;
    let tx1 = base.toe.tow_s - 3590.0;
    let b0 = make_cnav(0.0, tx0, 0.0, 0.0, 0.0);
    let b1_clean = make_cnav(2.0, tx1, 0.0, 0.0, 0.0);
    let b1_adot = make_cnav(2.0, tx1, 2000.0, 0.0, 0.0);
    let b1_ndot = make_cnav(2.0, tx1, 0.0, 1.0e-10, 0.0);
    let b1_top = make_cnav(2.0, tx1, 0.0, 0.0, 60.0);

    // Distinct CNAV parameters at the same (tx, toe, toc, elements, clock) must
    // neither be deduplicated away nor depend on slice order.
    let eph_a = BroadcastEphemeris::new(vec![b0, b1_clean, b1_adot]).unwrap();
    let eph_b = BroadcastEphemeris::new(vec![b0, b1_adot, b1_clean]).unwrap();
    assert_eq!(satellite_data_sets(&eph_a, gps(3)).len(), 3);
    assert_eq!(satellite_data_sets(&eph_b, gps(3)).len(), 3);
    let opts = BroadcastEventOptions::default();
    let rep_a = broadcast_events(&eph_a, &opts).unwrap();
    let rep_b = broadcast_events(&eph_b, &opts).unwrap();
    assert_eq!(rep_a, rep_b);

    let tl = rep_a.timeline(gps(3)).unwrap();
    let query_event = SatelliteEvent::new(
        gps(3),
        SatelliteEventKind::Outage,
        tl.last_j2000_s,
        Some(tl.last_j2000_s),
        Vec::new(),
    );
    let seed_a = post_event_broadcast_seed(&eph_a, &query_event, None, &opts).unwrap();
    let seed_b = post_event_broadcast_seed(&eph_b, &query_event, None, &opts).unwrap();
    assert_eq!(seed_a, seed_b);

    // Distinct delta_n0_dot and top records are kept too, regardless of order.
    let all_a = BroadcastEphemeris::new(vec![b0, b1_clean, b1_adot, b1_ndot, b1_top]).unwrap();
    let all_b = BroadcastEphemeris::new(vec![b1_top, b1_ndot, b1_adot, b1_clean, b0]).unwrap();
    assert_eq!(satellite_data_sets(&all_a, gps(3)).len(), 5);
    assert_eq!(
        broadcast_events(&all_a, &opts).unwrap(),
        broadcast_events(&all_b, &opts).unwrap()
    );

    // Retransmissions of the same CNAV data set (differing only in
    // transmission_time_sow) are deduplicated to the earliest transmission.
    let b1_retransmit = make_cnav(2.0, tx1 + 24.0, 0.0, 0.0, 0.0);
    let retx_a = BroadcastEphemeris::new(vec![b0, b1_clean, b1_retransmit]).unwrap();
    let retx_b = BroadcastEphemeris::new(vec![b1_retransmit, b0, b1_clean]).unwrap();
    let kept_a = satellite_data_sets(&retx_a, gps(3));
    let kept_b = satellite_data_sets(&retx_b, gps(3));
    assert_eq!(kept_a.len(), 2);
    assert_eq!(kept_b.len(), 2);
    assert_eq!(kept_a[1].transmitted_s, kept_b[1].transmitted_s);
    assert_eq!(
        kept_a[1].record.transmission_time_sow(),
        Some(tx1),
        "retransmission should keep earliest transmission time"
    );

    // BeiDou D1 and D2 share message_rank 0; ordering must not depend on slice order.
    let nav_2020 = BroadcastEphemeris::from_nav(NAV_2020).unwrap();
    let bds_base = *nav_2020
        .records()
        .iter()
        .find(|r| r.satellite_id.system == GnssSystem::BeiDou)
        .unwrap();
    let mut bds_d1 = bds_base;
    bds_d1.message = NavMessage::BeidouD1;
    bds_d1.issue_of_data = None;
    let mut bds_d2 = bds_base;
    bds_d2.message = NavMessage::BeidouD2;
    bds_d2.issue_of_data = None;
    let bds_ab = BroadcastEphemeris::new(vec![bds_d1, bds_d2]).unwrap();
    let bds_ba = BroadcastEphemeris::new(vec![bds_d2, bds_d1]).unwrap();
    let ds_ab = satellite_data_sets(&bds_ab, bds_base.satellite_id);
    let ds_ba = satellite_data_sets(&bds_ba, bds_base.satellite_id);
    assert_eq!(ds_ab.len(), 2);
    assert_eq!(ds_ba.len(), 2);
    assert_eq!(ds_ab[0].record.message, ds_ba[0].record.message);
    assert_eq!(ds_ab[1].record.message, ds_ba[1].record.message);
}
