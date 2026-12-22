//! Pass searches that would take more sampling steps than any request needs.

use sidereon_core::astro::passes::{
    find_exact_passes, find_passes, find_passes_with_validity, predict_passes, GroundStation,
    PassError, PassFinderOptions, PassPredictionOptions, UtcInstant,
};
use sidereon_core::astro::sgp4::{ElementSet, JulianDate, OpsMode};
use sidereon_core::astro::time::ValidityMode;

const STATION: GroundStation = GroundStation {
    latitude_deg: -8.051,
    longitude_deg: 174.358,
    altitude_m: 1533.7,
};

fn too_many(field: &'static str) -> PassError {
    PassError::InvalidInput {
        field,
        reason: "too many samples",
    }
}

fn elements(mean_motion_rev_per_day: f64, mean_anomaly_deg: f64) -> ElementSet {
    ElementSet {
        epoch: JulianDate(2442102.5, 0.91636281),
        bstar: 6.589e-6,
        mean_motion_dot: None,
        mean_motion_double_dot: None,
        eccentricity: 0.2673345,
        argument_of_perigee_deg: 249.0759,
        inclination_deg: 5.68137,
        mean_anomaly_deg,
        mean_motion_rev_per_day,
        right_ascension_deg: 212.68985,
        catalog_number: None,
        omm_epoch_days: None,
    }
}

fn window(length_us: i64) -> (UtcInstant, UtcInstant) {
    let start_us = 131_577_534_760_129;
    [start_us, start_us + length_us]
        .map(UtcInstant::from_unix_microseconds)
        .into()
}

fn finder_options(coarse_step_s: f64, tolerance_s: f64) -> PassFinderOptions {
    let mut options = PassFinderOptions::default();
    options.elevation_mask_deg = 24.9977;
    options.coarse_step_seconds = coarse_step_s;
    options.time_tolerance_seconds = tolerance_s;
    options
}

#[test]
fn a_mean_motion_beyond_any_orbit_is_refused() {
    let (start, end) = window(2_584_909_054);
    for (n, anomaly) in [(1e160, 1e150), (1.85e9, 10.0)] {
        let set = elements(n, anomaly);
        let options = finder_options(4320.0, 0.0);
        assert_eq!(
            find_passes(&set, STATION, start, end, options),
            Err(too_many("mean_motion_rev_per_day"))
        );
        assert_eq!(
            find_exact_passes(&set, STATION, start, end, options),
            Err(too_many("mean_motion_rev_per_day"))
        );
        assert_eq!(
            predict_passes(&set, STATION, start, end, PassPredictionOptions::default()),
            Err(too_many("mean_motion_rev_per_day"))
        );
    }
}

#[test]
fn the_limit_counts_steps() {
    let set = elements(12.0, 10.0);
    let day_us = 86_400_000_000;
    let (start, end) = window(day_us);
    assert!(
        !find_passes(&set, STATION, start, end, finder_options(4320.0, 0.0))
            .unwrap()
            .is_empty()
    );
    // A step of a microsecond divides a day into 8.64e10.
    for tolerance in [0.0, 1.0e-3] {
        let options = finder_options(1.0e-6, tolerance);
        assert_eq!(
            find_passes(&set, STATION, start, end, options),
            Err(too_many("coarse_step_seconds"))
        );
        assert_eq!(
            find_exact_passes(&set, STATION, start, end, options),
            Err(too_many("coarse_step_seconds"))
        );
    }
    let mut fixed = PassPredictionOptions::default();
    fixed.step_seconds = 1;
    assert!(!predict_passes(&set, STATION, start, end, fixed)
        .unwrap()
        .is_empty());
    let (start, end) = window(1158 * day_us);
    assert_eq!(
        predict_passes(&set, STATION, start, end, fixed),
        Err(too_many("step_seconds"))
    );
}

/// A near-circular orbit of 15.5 rev/day with its epoch at 2024-01-02.
fn low_orbit() -> ElementSet {
    let mut set = elements(15.5, 0.0);
    set.epoch = JulianDate(2460311.5, 0.0);
    set.bstar = 0.0;
    set.eccentricity = 0.001;
    set.inclination_deg = 51.6;
    set
}

const MID_LATITUDE_STATION: GroundStation = GroundStation {
    latitude_deg: 45.0,
    longitude_deg: 10.0,
    altitude_m: 0.0,
};

fn days_from_2024_01_02(days: i64) -> (UtcInstant, UtcInstant) {
    let start_us = 1_704_153_600_000_000;
    [start_us, start_us + days * 86_400_000_000]
        .map(UtcInstant::from_unix_microseconds)
        .into()
}

#[test]
fn a_refused_search_names_its_cause() {
    let search = |set: &ElementSet, mask_deg, tolerance_s, days| {
        let (start, end) = days_from_2024_01_02(days);
        let mut options = PassFinderOptions::default();
        options.elevation_mask_deg = mask_deg;
        options.time_tolerance_seconds = tolerance_s;
        find_passes_with_validity(
            set,
            MID_LATITUDE_STATION,
            start,
            end,
            options,
            OpsMode::Improved,
            ValidityMode::Permissive,
        )
        .map(|passes| passes.value.len())
    };
    let set = low_orbit();
    // The caller gives no step here; the mask shortens it to milliseconds.
    assert_eq!(
        search(&set, 89.99, 1.0e-3, 10),
        Err(too_many("elevation_mask_deg"))
    );
    for tolerance in [0.0, 1.0e-3] {
        assert_eq!(
            search(&set, 5.0, tolerance, 1000 * 365),
            Err(too_many("end_time"))
        );
    }
    let mut inside_the_earth = low_orbit();
    inside_the_earth.eccentricity = 0.9999;
    assert_eq!(
        search(&inside_the_earth, 5.0, 1.0e-3, 1000),
        Err(too_many("eccentricity"))
    );
}

#[test]
fn a_step_that_is_no_whole_number_of_seconds_can_be_repeated_past_a_million() {
    let set = low_orbit();
    let mut options = PassFinderOptions::default();
    options.elevation_mask_deg = 5.0;
    options.time_tolerance_seconds = 1.0e-3;
    let (start, end) = days_from_2024_01_02(9);
    options.coarse_step_seconds = 0.7;
    let fine = find_passes(&set, MID_LATITUDE_STATION, start, end, options).unwrap();
    options.coarse_step_seconds = 7.0;
    let coarse = find_passes(&set, MID_LATITUDE_STATION, start, end, options).unwrap();
    assert!(fine.len() > 30);
    assert_eq!(fine.len(), coarse.len());
    for (fine, coarse) in fine.iter().zip(&coarse) {
        for (a, b) in [(fine.aos, coarse.aos), (fine.los, coarse.los)] {
            let apart_us = a.unix_microseconds() - b.unix_microseconds();
            assert!(apart_us.abs() <= 1_000, "{apart_us} us");
        }
    }
}
