//! A cloned broadcast store answers as its source and stays independent of it.

use sidereon_core::observables::ObservableEphemerisSource;
use sidereon_core::rinex::nav::{BeidouSppSignal, BroadcastEphemeris, BroadcastSelectionPolicy};
use sidereon_core::{GnssSatelliteId, GnssSystem};

const NAV: &str = include_str!("fixtures/nav/ESBC00DNK_R_20201770000_01D_MN.rnx");

/// Bits of every state and BeiDou group delay over the day of the file.
fn answers(store: &BroadcastEphemeris) -> Vec<Option<[u64; 5]>> {
    let mut answers = Vec::new();
    for (system, prn) in [
        (GnssSystem::Gps, 1..=32),
        (GnssSystem::Glonass, 1..=24),
        (GnssSystem::Galileo, 1..=36),
        (GnssSystem::BeiDou, 1..=46),
    ] {
        for prn in prn {
            let sat = GnssSatelliteId::new(system, prn).unwrap();
            for hour in (0..24).step_by(3) {
                // 2020-06-25 00:00:00 in seconds past J2000.
                let t = 646_315_200.0 + f64::from(hour) * 3600.0;
                let state = store.observable_state_at_j2000_s(sat, t).ok();
                answers.push(state.map(|state| {
                    let [x, y, z] = state.position_ecef_m;
                    let delay = store.single_frequency_group_delay_s(sat, t);
                    [
                        x.to_bits(),
                        y.to_bits(),
                        z.to_bits(),
                        state.clock_s.map_or(0, f64::to_bits),
                        delay.map_or(0, f64::to_bits),
                    ]
                }));
            }
        }
    }
    answers
}

#[test]
fn a_clone_gives_the_same_bits_and_stays_independent() {
    let source = BroadcastEphemeris::from_nav(NAV).unwrap();
    let before = answers(&source);
    assert!(before.iter().flatten().count() > 100);

    let mut clone = source.clone();
    assert_eq!(answers(&clone), before);

    clone
        .set_beidou_spp_signals(BeidouSppSignal::B1i, BeidouSppSignal::B2i)
        .unwrap();
    clone.set_selection_policy(BroadcastSelectionPolicy::RtklibNearestReference);
    assert_eq!(
        clone.beidou_spp_signals(),
        (BeidouSppSignal::B1i, BeidouSppSignal::B2i)
    );
    assert_eq!(
        source.beidou_spp_signals(),
        (BeidouSppSignal::B1i, BeidouSppSignal::B3i)
    );
    assert_ne!(answers(&clone), before);
    assert_eq!(answers(&source), before);

    // The changed clone answers as a store read from the file and changed alike.
    let mut read = BroadcastEphemeris::from_nav(NAV).unwrap();
    read.set_beidou_spp_signals(BeidouSppSignal::B1i, BeidouSppSignal::B2i)
        .unwrap();
    read.set_selection_policy(BroadcastSelectionPolicy::RtklibNearestReference);
    assert_eq!(answers(&clone), answers(&read));

    // The clone outlives its source.
    drop(source);
    assert_eq!(answers(&clone), answers(&read));
}
