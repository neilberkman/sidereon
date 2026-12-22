//! A broadcast record evaluated at a transmission time given as seconds since
//! J2000 or as an exact epoch gives the same state, however far that time lies
//! from the epoch that selected the record.

use sidereon_core::astro::time::ExactEpoch;
use sidereon_core::ephemeris::BroadcastEphemeris;
use sidereon_core::positioning::EphemerisSource;
use sidereon_core::{GnssSatelliteId, GnssSystem};

const NAV: &str = include_str!("fixtures/nav/ESBC00DNK_R_20201770000_01D_MN.rnx");
const WEEK_S: f64 = 604_800.0;

#[test]
fn seconds_and_exact_epochs_use_one_time_difference() {
    let store = BroadcastEphemeris::from_nav(NAV).unwrap();
    // 2020-06-25 12:00:00.
    let selection_s = 646_358_400.0;
    let mut compared = 0;
    for (system, prns) in [
        (GnssSystem::Gps, 1..=32),
        (GnssSystem::Galileo, 1..=36),
        (GnssSystem::BeiDou, 1..=46),
        (GnssSystem::Glonass, 1..=24),
    ] {
        for prn in prns {
            let sat = GnssSatelliteId::new(system, prn).unwrap();
            for offset_s in [
                0.0,
                -4_096.0,
                0.75 * WEEK_S,
                -1.25 * WEEK_S,
                3.0 * WEEK_S,
                -100.5 * WEEK_S,
                -3.8e16,
                1.0e200,
            ] {
                // An orbit integrated from its reference epoch takes too many steps.
                if system == GnssSystem::Glonass && offset_s.abs() > WEEK_S {
                    continue;
                }
                let t = selection_s + offset_s;
                let seconds = store
                    .try_position_clock_group_delay_selected_at_j2000_s(sat, t, selection_s)
                    .unwrap();
                let Some(epoch) = ExactEpoch::from_j2000_seconds(t) else {
                    continue;
                };
                let exact = store
                    .try_position_clock_group_delay_selected_at_exact_epoch(sat, epoch, selection_s)
                    .unwrap();
                let bits = |state: &([f64; 3], f64, Option<f64>)| {
                    (state.0.map(f64::to_bits), state.1.to_bits(), state.2)
                };
                assert_eq!(
                    seconds.as_ref().map(|state| bits(&state.value)),
                    exact.as_ref().map(|state| bits(&state.value)),
                    "{sat} {offset_s:e}"
                );
                compared += usize::from(seconds.is_some());
            }
        }
    }
    assert!(compared > 100, "{compared}");
}

#[test]
fn whole_weeks_count_for_the_drift_of_a_clock() {
    let store = BroadcastEphemeris::from_nav(NAV).unwrap();
    let selection_s = 646_358_400.0;
    let mut drifting = 0;
    for prn in 1..=32 {
        let sat = GnssSatelliteId::new(GnssSystem::Gps, prn).unwrap();
        let clock = |weeks: f64| {
            let t = selection_s + weeks * WEEK_S;
            store
                .try_position_clock_group_delay_selected_at_j2000_s(sat, t, selection_s)
                .unwrap()
                .map(|state| state.value.1)
        };
        let Some(start) = clock(0.0) else {
            continue;
        };
        // One week of the difference is taken off for the week rollover.
        let two_weeks = clock(3.0).unwrap() - start;
        let nine_weeks = clock(10.0).unwrap() - start;
        // The relativistic part of the clock stays below 1e-7 s.
        assert!((nine_weeks - 4.5 * two_weeks).abs() < 1.2e-6, "{sat}");
        drifting += usize::from(nine_weeks.abs() > 5e-6);
    }
    assert!(drifting > 0);
}
