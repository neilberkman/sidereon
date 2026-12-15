#![cfg(sidereon_repo_tests)]
//! The README quickstart's pass search, compiled outside the crate and
//! compared with Skyfield 1.54 pass events at a 10 degree mask.
//!
//! The pass windows, element sets and stations are the inputs of
//! `skyfield_passes/skyfield_passes.json`; the rise, culmination and set
//! events are the matching rows of `skyfield_events.json` (Skyfield 1.54,
//! sgp4 2.22, NumPy 2.5.5 with FlexiBLAS NETLIB, scalar kernels built with
//! `-ffp-contract=off` and the portable libm preload).

use serde_json::Value;
use sidereon::passes::{
    find_passes_for_satellite, find_passes_for_satellite_with_validity, GroundStation, PassError,
    PassFinderOptions, SatellitePass, UtcInstant,
};
use sidereon::sgp4::Satellite;
use sidereon::{DegradeReason, ValidityMode};
use sidereon_core::astro::time::scales::ut1_coverage;

include!("readme/passes_above_10_deg.rs");

const README: &str = include_str!("../README.md");
const QUICKSTART_PASS_SEARCH: &str = include_str!("readme/passes_above_10_deg.rs");
const PASS_INPUTS: &str =
    include_str!("../../sidereon-core/tests/fixtures/skyfield_passes/skyfield_passes.json");
const PASS_EVENTS: &str = include_str!("../../sidereon-core/tests/fixtures/skyfield_events.json");

/// AOS, LOS and culmination in UTC unix microseconds, and the bits of the
/// peak elevation in degrees.
type PassBits = (i64, i64, i64, u64);

struct Window {
    satellite: Satellite,
    station: GroundStation,
    start: UtcInstant,
    end: UtcInstant,
    passes: Vec<PassBits>,
}

fn bits(word: &Value) -> u64 {
    u64::from_str_radix(word.as_str().unwrap(), 16).unwrap()
}

/// The 2018 ISS over London for one day, with Skyfield's passes at
/// `mask_deg`.
fn iss_over_london(mask_deg: f64) -> Window {
    let inputs: Value = serde_json::from_str(PASS_INPUTS).unwrap();
    let events: Value = serde_json::from_str(PASS_EVENTS).unwrap();
    assert_eq!(inputs["skyfield"], "1.54");
    assert_eq!(inputs["sgp4"], "2.22");
    assert_eq!(events["skyfield"], "1.54");
    assert_eq!(events["sgp4"], "2.22");
    assert_eq!(events["numpy"], "2.5.5");
    assert_eq!(events["flexiblas_backend"], "NETLIB");

    let cases = inputs["passes"].as_array().unwrap();
    let rows = events["passes"].as_array().unwrap();
    assert_eq!(cases.len(), rows.len());
    let index = cases
        .iter()
        .position(|case| {
            case["satellite"] == "25544"
                && case["station"] == "london"
                && case["mask_deg"].as_f64() == Some(mask_deg)
        })
        .unwrap();
    let (case, row) = (&cases[index], &rows[index]);

    // The satellite is below the mask when the window opens and when it
    // closes, so every pass is one rise (0), culmination (1) and set (2).
    for key in ["opening_elevation", "closing_elevation"] {
        for word in row[key].as_array().unwrap() {
            assert!(f64::from_bits(bits(word)) < mask_deg, "{key}");
        }
    }
    let events = row["events"].as_array().unwrap();
    assert_eq!(events.len() % 3, 0);
    let passes = events
        .chunks(3)
        .map(|pass| {
            let kinds: Vec<_> = pass
                .iter()
                .map(|event| event[1].as_u64().unwrap())
                .collect();
            assert_eq!(kinds, [0, 1, 2]);
            (
                pass[0][0].as_i64().unwrap(),
                pass[2][0].as_i64().unwrap(),
                pass[1][0].as_i64().unwrap(),
                bits(&pass[1][2]),
            )
        })
        .collect();

    let tle = &inputs["satellites"]["25544"];
    let station = &inputs["stations"]["london"];
    Window {
        satellite: Satellite::from_tle(
            tle["line1"].as_str().unwrap(),
            tle["line2"].as_str().unwrap(),
        )
        .unwrap(),
        station: GroundStation {
            latitude_deg: station["latitude_deg"].as_f64().unwrap(),
            longitude_deg: station["longitude_deg"].as_f64().unwrap(),
            altitude_m: station["altitude_m"].as_f64().unwrap(),
        },
        start: UtcInstant::from_unix_microseconds(case["start_unix_us"].as_i64().unwrap()),
        end: UtcInstant::from_unix_microseconds(case["end_unix_us"].as_i64().unwrap()),
        passes,
    }
}

fn pass_bits(passes: &[SatellitePass]) -> Vec<PassBits> {
    passes
        .iter()
        .map(|pass| {
            (
                pass.aos.unix_microseconds(),
                pass.los.unix_microseconds(),
                pass.culmination.unix_microseconds(),
                pass.max_elevation_deg.to_bits(),
            )
        })
        .collect()
}

/// The info string and body of each fenced code block in the README.
fn readme_code_blocks() -> Vec<(&'static str, String)> {
    let mut blocks = Vec::new();
    let mut open: Option<(&'static str, String)> = None;
    for line in README.lines() {
        match (open.take(), line.strip_prefix("```")) {
            (None, Some(info)) => open = Some((info.trim(), String::new())),
            (None, None) => {}
            (Some(block), Some("")) => blocks.push(block),
            (Some((info, mut body)), _) => {
                body.push_str(line);
                body.push('\n');
                open = Some((info, body));
            }
        }
    }
    assert!(open.is_none(), "unclosed code block in the README");
    blocks
}

#[test]
fn readme_quickstart_shows_the_compiled_pass_search() {
    assert!(
        README.contains(QUICKSTART_PASS_SEARCH),
        "the README quickstart must contain tests/readme/passes_above_10_deg.rs verbatim"
    );
    // The quickstart searches the 24 hours after the system clock, so it is
    // compiled as a doctest but not run.
    let quickstart: Vec<_> = readme_code_blocks()
        .into_iter()
        .filter(|(_, body)| body.contains(QUICKSTART_PASS_SEARCH))
        .map(|(info, _)| info)
        .collect();
    assert_eq!(quickstart, ["rust,no_run"]);
}

/// A README example that runs as a doctest must not read the clock. A search
/// window taken from the clock eventually passes the end of the bundled UT1
/// table, and the strict pass search then returns
/// `PassError::Ut1OutsideCoverage` for the whole window.
#[test]
fn readme_doctests_that_run_do_not_read_the_clock() {
    const NOT_RUN: [&str; 3] = ["no_run", "ignore", "compile_fail"];
    for (info, body) in readme_code_blocks() {
        let mut attributes = info.split(',').map(str::trim);
        if attributes.next() != Some("rust") || attributes.any(|a| NOT_RUN.contains(&a)) {
            continue;
        }
        for clock in ["SystemTime::now", "Instant::now", "Utc::now", "Local::now"] {
            assert!(
                !body.contains(clock),
                "a README doctest that runs reads `{clock}`:\n{body}"
            );
        }
    }
}

#[test]
fn readme_pass_search_matches_skyfield_at_10_degrees() {
    let window = iss_over_london(10.0);
    let found =
        passes_above_10_deg(&window.satellite, window.station, window.start, window.end).unwrap();
    assert_eq!(window.passes.len(), 4);
    assert_eq!(pass_bits(&found), window.passes);
}

#[test]
fn readme_mask_moves_aos_and_los_off_the_horizon() {
    let masked = iss_over_london(10.0);
    let horizon = iss_over_london(0.0);
    let found = find_passes_for_satellite(
        &horizon.satellite,
        horizon.station,
        horizon.start,
        horizon.end,
        PassFinderOptions::default(),
    )
    .unwrap();
    assert_eq!(pass_bits(&found), horizon.passes);

    // Two horizon passes peak below 10 degrees and have no 10 degree pass.
    // The other four keep their culmination and peak, and their 10 degree AOS
    // and LOS lie strictly inside the horizon AOS and LOS.
    let mut kept = 0;
    for &(aos, los, culmination, peak) in &horizon.passes {
        match masked.passes.iter().find(|pass| pass.2 == culmination) {
            Some(&(masked_aos, masked_los, _, masked_peak)) => {
                assert_eq!(masked_peak, peak);
                assert!(aos < masked_aos && masked_los < los);
                kept += 1;
            }
            None => assert!(f64::from_bits(peak) < 10.0),
        }
    }
    assert_eq!((horizon.passes.len(), kept), (6, masked.passes.len()));

    // The 36 degree pass rises through the horizon 129.237480 s before it
    // rises through 10 degrees.
    let rise = |passes: &[PassBits]| {
        passes
            .iter()
            .find(|pass| pass.2 == 1_530_678_718_534_073)
            .unwrap()
            .0
    };
    assert_eq!(rise(&horizon.passes), 1_530_678_405_610_443);
    assert_eq!(rise(&masked.passes), 1_530_678_534_847_923);
}

/// A search window that reaches past the end of the bundled UT1 table is
/// refused as a whole under the default strict mode. The permissive mode
/// searches it with long-term UT1 and reports the departure.
#[test]
fn readme_pass_search_refuses_a_window_past_the_ut1_table() {
    // The README's element set and station.
    let iss = Satellite::from_tle(
        "1 25544U 98067A   26178.50947090  .00006280  00000+0  12016-3 0  9996",
        "2 25544  51.6322 248.9966 0004278 238.4942 121.5629 15.49454046573359",
    )
    .unwrap();
    let berkeley = GroundStation {
        latitude_deg: 37.87,
        longitude_deg: -122.27,
        altitude_m: 52.0,
    };

    // 24 hours centred on 00:00 UTC of the table's last day (MJD 40587 is the
    // Unix epoch).
    let last_day_us = (i64::from(ut1_coverage().last_mjd) - 40_587) * 86_400 * 1_000_000;
    let start = UtcInstant::from_unix_microseconds(last_day_us - 12 * 3_600 * 1_000_000);
    let end = UtcInstant::from_unix_microseconds(last_day_us + 12 * 3_600 * 1_000_000);

    assert_eq!(
        passes_above_10_deg(&iss, berkeley, start, end),
        Err(PassError::Ut1OutsideCoverage(DegradeReason::AfterCoverage))
    );

    let mut options = PassFinderOptions::default();
    options.elevation_mask_deg = 10.0;
    let permissive = find_passes_for_satellite_with_validity(
        &iss,
        berkeley,
        start,
        end,
        options,
        ValidityMode::Permissive,
    )
    .unwrap();
    assert_eq!(permissive.degraded, Some(DegradeReason::AfterCoverage));
}
