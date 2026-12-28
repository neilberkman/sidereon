#![no_main]

mod compute_common;

use arbitrary::Arbitrary;
use compute_common::*;
use libfuzzer_sys::fuzz_target;
use sidereon_core::astro::coverage;
use sidereon_core::astro::passes::{GroundStation, UtcInstant};
use sidereon_core::astro::sgp4::{ElementSet, JulianDate, Satellite};

#[derive(Debug, Arbitrary)]
struct Input {
    sats: Vec<([f64; 11], i64, u32)>,
    stations: Vec<[f64; 3]>,
    epoch_us: i64,
    min_elevation_deg: f64,
}

fn element_set(raw: &([f64; 11], i64, u32)) -> ElementSet {
    let (doubles, year, catalog) = raw;
    ElementSet {
        epoch: JulianDate(*year as f64, doubles[10]),
        bstar: doubles[0],
        mean_motion_dot: Some(doubles[1]),
        mean_motion_double_dot: Some(doubles[2]),
        eccentricity: doubles[3],
        argument_of_perigee_deg: doubles[4],
        inclination_deg: doubles[5],
        mean_anomaly_deg: doubles[6],
        mean_motion_rev_per_day: doubles[7],
        right_ascension_deg: doubles[8],
        catalog_number: Some(*catalog),
        omm_epoch_days: None,
    }
}

// The coverage grid is a batch wrapper over the look-angle kernel. Feed a small
// set of arbitrary satellites/stations and reduce the grid; the batch builder and
// the column reductions must not panic regardless of per-cell errors.
fuzz_target!(|data: &[u8]| {
    let Some(input) = fuzz_input::<Input>(data) else {
        return;
    };

    let satellites: Vec<Satellite> = cap_vec(input.sats, 4)
        .iter()
        .filter_map(|raw| Satellite::from_elements(&element_set(raw)).ok())
        .collect();
    let stations: Vec<GroundStation> = cap_vec(input.stations, 4)
        .into_iter()
        .map(|s| GroundStation {
            latitude_deg: s[0],
            longitude_deg: s[1],
            altitude_m: s[2],
        })
        .collect();
    let instant = UtcInstant::from_unix_microseconds(input.epoch_us);

    let grid = coverage::look_angles_batch(&satellites, &stations, instant);
    let mask = coverage::try_visible_mask(&grid, input.min_elevation_deg);
    let counts = coverage::try_access_counts(&grid, input.min_elevation_deg);
    // The deprecated forms panic exactly where the checked forms return an error.
    #[allow(deprecated)]
    {
        if let Ok(mask) = mask {
            assert_eq!(coverage::visible_mask(&grid, input.min_elevation_deg), mask);
        }
        if let Ok(counts) = counts {
            assert_eq!(
                coverage::access_counts(&grid, input.min_elevation_deg),
                counts
            );
        }
    }
    let failed = grid.iter().flatten().any(|cell| cell.is_err());
    assert_eq!(coverage::try_max_elevation(&grid).is_err(), failed);
});
