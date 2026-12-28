//! Every window search refuses a window that ends before it starts and takes one with
//! equal ends as a single instant without events.

use sidereon_core::astro::almanac::{
    lunar_solar_eclipses, meridian_transits, moon_phases, seasons, EphemerisSource, TransitBody,
};
use sidereon_core::astro::bodies::{
    find_moon_elevation_crossings, find_moon_transits, find_sun_elevation_crossings,
    MoonElevationOptions, SunElevationOptions, SUN_MOON_SCAN_STEP_SECONDS,
};
use sidereon_core::astro::frames::transforms::GeodeticStationKm;
use sidereon_core::astro::passes::UtcInstant;

/// Each search over one window: the number of events, or the error.
fn searches(start: UtcInstant, end: UtcInstant) -> Vec<(&'static str, Result<usize, String>)> {
    fn outcome<T, E: std::fmt::Debug>(result: Result<Vec<T>, E>) -> Result<usize, String> {
        result
            .map(|events| events.len())
            .map_err(|error| format!("{error:?}"))
    }
    let station = GeodeticStationKm {
        latitude_deg: 51.5,
        longitude_deg: 0.0,
        altitude_km: 0.0,
    };
    let analytic = EphemerisSource::Analytic;
    let (step, tolerance) = (SUN_MOON_SCAN_STEP_SECONDS, 1.0);
    vec![
        (
            "Sun elevation",
            outcome(find_sun_elevation_crossings(
                &station,
                start,
                end,
                SunElevationOptions::default(),
            )),
        ),
        (
            "Moon elevation",
            outcome(find_moon_elevation_crossings(
                &station,
                start,
                end,
                MoonElevationOptions::default(),
            )),
        ),
        (
            "Moon transits",
            outcome(find_moon_transits(&station, start, end, step, tolerance)),
        ),
        (
            "meridian transits",
            outcome(meridian_transits(
                analytic,
                TransitBody::Sun,
                &station,
                start,
                end,
                step,
                tolerance,
            )),
        ),
        (
            "Moon phases",
            outcome(moon_phases(analytic, start, end, 3600.0, tolerance)),
        ),
        (
            "seasons",
            outcome(seasons(analytic, start, end, 3600.0, tolerance)),
        ),
        (
            "eclipses",
            outcome(lunar_solar_eclipses(
                analytic, start, end, 3600.0, tolerance,
            )),
        ),
    ]
}

#[test]
fn reversed_windows_are_refused_and_equal_ends_hold_no_event() {
    let start = UtcInstant::from_utc(2024, 3, 1, 0, 0, 0, 0).unwrap();
    let after = |us| UtcInstant::from_unix_microseconds(start.unix_microseconds() + us);
    // Forty days hold events of every kind: the equinox and the Moon eclipse of March.
    for (name, result) in searches(start, after(40 * 86_400_000_000)) {
        assert!(
            result.as_ref().is_ok_and(|&events| events > 0),
            "{name}: {result:?}"
        );
    }
    for (name, result) in searches(start, start) {
        assert_eq!(result, Ok(0), "{name}");
    }
    for back_us in [1, 40 * 86_400_000_000] {
        for (name, result) in searches(start, after(-back_us)) {
            let error = result.expect_err(name);
            assert!(error.contains("end_"), "{name}: {error}");
        }
    }
}

/// An event exactly at the instant of a window with equal ends is not in it.
#[test]
fn equal_ends_at_the_instant_of_an_event_hold_no_event() {
    let start = UtcInstant::from_utc(2024, 3, 1, 0, 0, 0, 0).unwrap();
    let after = |us| UtcInstant::from_unix_microseconds(start.unix_microseconds() + us);
    let end = after(50 * 86_400_000_000);
    let analytic = EphemerisSource::Analytic;
    let eclipses = lunar_solar_eclipses(analytic, start, end, 3600.0, 1.0).unwrap();
    assert_eq!(eclipses.len(), 2);
    let phases = moon_phases(analytic, start, end, 3600.0, 1.0).unwrap();
    let seasons = seasons(analytic, start, end, 3600.0, 1.0).unwrap();
    let station = GeodeticStationKm {
        latitude_deg: 51.5,
        longitude_deg: 0.0,
        altitude_km: 0.0,
    };
    let day = after(86_400_000_000);
    let step = SUN_MOON_SCAN_STEP_SECONDS;
    let transits =
        meridian_transits(analytic, TransitBody::Sun, &station, start, day, step, 1.0).unwrap();
    let moon_transits = find_moon_transits(&station, start, day, step, 1.0).unwrap();
    let sun_options = SunElevationOptions::default();
    let sun = find_sun_elevation_crossings(&station, start, day, sun_options).unwrap();
    let moon_options = MoonElevationOptions::default();
    let moon = find_moon_elevation_crossings(&station, start, day, moon_options).unwrap();
    let instants: Vec<UtcInstant> = (eclipses.iter().map(|event| event.time_maximum))
        .chain(phases.iter().map(|event| event.time))
        .chain(seasons.iter().map(|event| event.time))
        .chain(transits.iter().map(|event| event.time))
        .chain(moon_transits.iter().map(|event| event.time))
        .chain(sun.iter().map(|event| event.time))
        .chain(moon.iter().map(|event| event.time))
        .collect();
    assert!(instants.len() > 12);
    for instant in instants {
        for (name, result) in searches(instant, instant) {
            assert_eq!(result, Ok(0), "{name} at {instant:?}");
        }
    }
}
