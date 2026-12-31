#![no_main]

use libfuzzer_sys::fuzz_target;
use sidereon_core::astro::attitude::gnss::{AttitudeTrajectory, OrbitAttitudeTrajectory};
use sidereon_core::astro::frames::TdbEarthOrientationProvider;
use sidereon_core::astro::time::{tdb_from_tt_j2000_seconds, RtklibEpoch, ValidityMode};
use sidereon_core::ephemeris::{Sp3, Sp3State};

fn check_state(state: Sp3State) {
    assert!(state.position.as_array().iter().all(|x| x.is_finite()));
    let velocity = state.velocity.expect("SP3 finite-difference velocity");
    assert!(velocity.as_array().iter().all(|x| x.is_finite()));
    assert_eq!(state.clock_s.is_some(), state.clock_rate_s_s.is_some());
    assert!(state
        .clock_s
        .into_iter()
        .chain(state.clock_rate_s_s)
        .all(f64::is_finite));
}

fuzz_target!(|data: &[u8]| {
    let Ok(product) = Sp3::parse(data) else {
        return;
    };
    let Ok(records) = product.states_at(0) else {
        return;
    };
    let Some(&satellite) = records.keys().next() else {
        return;
    };
    let Some(first) = product.epochs.first().and_then(|epoch| epoch.julian_date()) else {
        return;
    };
    let seconds = (first.jd_whole - 2_451_545.0) * 86_400.0 + first.fraction * 86_400.0;
    let whole = seconds.floor();
    let Some(epoch) = RtklibEpoch::new(whole as i64, seconds - whole) else {
        return;
    };
    let pseudorange = data
        .last_chunk::<8>()
        .map_or(0.0, |bytes| f64::from_le_bytes(*bytes));
    for receive in [Some(epoch), epoch.checked_add_seconds(451.25)]
        .into_iter()
        .flatten()
    {
        if let Ok(state) = product.position_rtklib(satellite, receive) {
            check_state(state);
        }
        for range in [2.4e7, pseudorange] {
            let result = product.transmit_state_rtklib(satellite, receive, range);
            if !range.is_finite() || range <= 0.0 {
                assert!(matches!(result, Err(sidereon_core::Error::InvalidInput(_))));
            } else if let Ok((transmit, state)) = result {
                assert!((0.0..=1.0).contains(&transmit.parts().1));
                assert!(transmit.seconds_since(receive).is_finite());
                check_state(state);
            }
        }
    }
    if product.header.time_scale == sidereon_core::astro::time::TimeScale::Gpst {
        let provider = TdbEarthOrientationProvider::new().with_validity(ValidityMode::Permissive);
        let trajectory = OrbitAttitudeTrajectory::from_sp3(&product, satellite, &provider);
        let tdb = tdb_from_tt_j2000_seconds(seconds + 51.184 + 450.0);
        if let Some((acceleration, sun_velocity)) = trajectory.derivatives(tdb) {
            assert!(acceleration
                .into_iter()
                .chain(sun_velocity)
                .all(f64::is_finite));
        }
    }
});
