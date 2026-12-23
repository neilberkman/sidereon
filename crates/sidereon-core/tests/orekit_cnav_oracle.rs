#![cfg(sidereon_repo_tests)]

use serde_json::Value;
use sidereon_core::astro::time::ExactEpoch;
use sidereon_core::constants::{C_M_S, GPS_EPOCH_TO_J2000_S, SECONDS_PER_WEEK};
use sidereon_core::ephemeris::{
    satellite_position_ecef_cnav, satellite_state_cnav, BroadcastEphemeris, ClockPolynomial,
    CnavRates, ConstellationConstants, EphemerisSource, KeplerianElements, NavMessage,
    NavMessagePreference, ObservableEphemerisSource,
};
use sidereon_core::rinex::nav::parse_nav;
use sidereon_core::{GnssSatelliteId, GnssSystem};

fn bits(value: &Value) -> u64 {
    u64::from_str_radix(value.as_str().unwrap().strip_prefix("0x").unwrap(), 16).unwrap()
}

fn vector_bits(value: &Value) -> [u64; 3] {
    [bits(&value[0]), bits(&value[1]), bits(&value[2])]
}

#[test]
fn cnav_evaluation_and_store_fallback_match_orekit() {
    check_orekit_cases("broadcast", 20);
}

#[test]
fn cnav_clock_with_nonzero_af2_matches_orekit() {
    // All four broadcast clocks have af2 = 0. With one af2 step at -2700.125 s,
    // the expanded polynomial differs from Orekit's Horner form by one ULP.
    check_orekit_cases("nonzero_af2", 1);
}

fn check_orekit_cases(variant: &str, expected_count: usize) {
    let oracle: Value = serde_json::from_str(include_str!("fixtures/orekit_cnav_oracle.json"))
        .expect("Orekit CNAV fixture");
    let records = parse_nav(include_str!(
        "fixtures/nav/BRD400DLR_S_20261800000_01H_MN_trim.rnx"
    ))
    .expect("CNAV RINEX fixture");
    let cases: Vec<_> = oracle["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|case| case["variant"] == variant)
        .collect();
    assert_eq!(cases.len(), expected_count);
    for case in cases {
        let satellite = case["satellite"].as_str().unwrap();
        let (system, message) = match (satellite.as_bytes()[0], case["message"].as_str().unwrap()) {
            (b'G', "CNAV") => (GnssSystem::Gps, NavMessage::GpsCnav),
            (b'G', "CNV2") => (GnssSystem::Gps, NavMessage::GpsCnav2),
            (b'J', "CNAV") => (GnssSystem::Qzss, NavMessage::QzssCnav),
            (b'J', "CNV2") => (GnssSystem::Qzss, NavMessage::QzssCnav2),
            _ => panic!("unexpected CNAV fixture case {case}"),
        };
        let sat = GnssSatelliteId::new(system, satellite[1..].parse().unwrap()).unwrap();
        let mut record = *records
            .iter()
            .find(|record| record.satellite_id == sat && record.message == message)
            .expect("CNAV record");
        if variant == "nonzero_af2" {
            record.clock.af2 = f64::from_bits(bits(&case["af2"]));
            assert_ne!(record.clock.af2, 0.0);
        } else {
            assert_eq!(record.clock.af2.to_bits(), bits(&case["af2"]));
        }
        let cnav = record.cnav.unwrap();
        assert_eq!(
            u64::from(record.toe.week),
            case["toe_week"].as_u64().unwrap()
        );
        assert_eq!(record.toe.tow_s.to_bits(), bits(&case["toe_sow"]));
        assert_eq!(u64::from(cnav.top.week), case["top_week"].as_u64().unwrap());
        assert_eq!(cnav.top.tow_s.to_bits(), bits(&case["top_sow"]));

        let offset = case["offset_s"].as_f64().unwrap();
        let label = (satellite, message, offset);
        let rates = CnavRates {
            adot_m_s: cnav.adot_m_s,
            delta_n0_dot_rad_s2: cnav.delta_n0_dot_rad_s2,
        };
        let constants = record.constants();
        let sow = record.toe.tow_s + offset;
        let position = satellite_position_ecef_cnav(&record.elements, &rates, &constants, sow)
            .unwrap()
            .position()
            .unwrap();
        let state = satellite_state_cnav(
            &record.elements,
            &rates,
            &record.clock,
            &constants,
            sow,
            record.broadcast_clock_group_delay_s(),
        )
        .unwrap();
        let check = |field: &str, value: f64| {
            assert_eq!(value.to_bits(), bits(&case[field]), "{label:?} {field}");
        };
        let check_position = |path, position: [f64; 3]| {
            assert_eq!(
                position.map(f64::to_bits),
                vector_bits(&case["position_m"]),
                "{label:?} {path} position"
            );
        };
        check("clock_poly_s", state.clock.dt_clock_poly_s);
        check_position("orbit", position.as_array());
        check_position("state", state.orbit.position().unwrap().as_array());
        assert_eq!(state.orbit.kepler_iterations, 2, "{label:?}");
        check("clock_rel_s", state.clock.dt_rel_s);
        check("l1ca_clock_s", state.clock.dt_clock_total_s);

        // A CNAV-only store exercises PreferLegacy's fallback for each message independently.
        let mut store = BroadcastEphemeris::new(vec![record]).unwrap();
        // The record is evaluated whatever accuracy and health it states.
        store.set_selection_policy(
            sidereon_core::ephemeris::BroadcastSelectionPolicy::RtklibNearestReference,
        );
        assert_eq!(
            store.message_preference(),
            NavMessagePreference::PreferLegacy
        );
        let epoch = f64::from(record.toe.week) * SECONDS_PER_WEEK - GPS_EPOCH_TO_J2000_S + sow;
        let exact = ExactEpoch::from_binary_j2000_seconds(epoch).unwrap();
        for (path, (position, clock, delay)) in [
            (
                "store",
                store
                    .position_clock_group_delay_at_j2000_s(sat, epoch)
                    .unwrap(),
            ),
            (
                "exact epoch",
                store
                    .try_position_clock_group_delay_selected_at_epoch_query(sat, &exact, &exact)
                    .unwrap()
                    .unwrap()
                    .value,
            ),
        ] {
            check_position(path, position);
            check("clock_s", clock);
            check("group_delay_s", delay.unwrap());
        }
        let velocity = store.velocity_at_j2000_s(sat, epoch).unwrap().unwrap();
        assert_eq!(
            velocity.map(f64::to_bits),
            vector_bits(&case["velocity_m_s"]),
            "{label:?} store velocity"
        );
    }
}

#[test]
fn cnav_clock_retains_finite_relativity_when_the_dot_product_overflows() {
    let elements = KeplerianElements {
        sqrt_a: 128.0,
        e: 0.0,
        m0: 0.0,
        delta_n: 0.0,
        omega0: 0.0,
        i0: 0.0,
        omega: 0.0,
        omega_dot: 0.0,
        idot: 0.0,
        cuc: 0.0,
        cus: 0.0,
        crc: 0.0,
        crs: 0.0,
        cic: 0.0,
        cis: 0.0,
        toe_sow: 0.0,
    };
    let rates = CnavRates {
        adot_m_s: libm::scalbn(1.0, 1020),
        delta_n0_dot_rad_s2: 0.0,
    };
    let clock = ClockPolynomial {
        af0: 0.0,
        af1: 0.0,
        af2: 0.0,
        toc_sow: 0.0,
    };
    let state = satellite_state_cnav(
        &elements,
        &rates,
        &clock,
        &ConstellationConstants::GPS,
        0.0,
        0.0,
    )
    .unwrap();

    // Regression lock: r = (2^14, 0, 0) and vx = 2^1020. Scaling the quotient
    // by 2^15 is exact, and the numerator in Orekit's order exceeds binary64.
    let want = libm::scalbn(-rates.adot_m_s / (C_M_S * C_M_S), 15);
    assert_eq!(state.clock.dt_rel_s.to_bits(), want.to_bits());
}
