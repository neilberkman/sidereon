//! Provenance for committed CelesTrak CSSI space-weather fixtures.
//!
//! CSV source URL: https://celestrak.org/SpaceData/SW-All.csv
//! TXT source URL: https://celestrak.org/SpaceData/SW-All.txt
//! Retrieved: 2026-07-02T17:50:26Z
//! Full CSV SHA-256: 1bb9ee6e102d5dd88b94a9850fe53c5ab2d30bd129206c6e358d684d6757397d
//! Full TXT SHA-256: d0547ac0117eb8aef2ebe2c22d66917fa6ea8c69f2fc4c8eed337bb9a55d689b
//! Trim CSV SHA-256: c9c339aaccc4be3bc20f94fcecfd26a68cc54152159a08e7809050408d7a1310
//! Trim TXT SHA-256: 815cf91852aad32681ba88a41d9a521395b14fa9f855dae684c3ebb214c245a5

use sidereon_core::astro::constants::{MU_EARTH, RE_EARTH};
use sidereon_core::astro::forces::{DragForce, DragParameters, SpaceWeather, SpaceWeatherSource};
use sidereon_core::astro::propagator::{
    estimate_decay, estimate_decay_with_source, DecayConfig, DecayEstimate, IntegratorOptions,
};
use sidereon_core::astro::space_weather::{
    encode_csv, encode_txt, parse_csv, parse_txt, ObservationClass, SpaceWeatherDay,
    SpaceWeatherError, SpaceWeatherPolicy, SpaceWeatherTable,
};
use sidereon_core::astro::state::CartesianState;
use sidereon_core::astro::time::civil::j2000_seconds;
use std::sync::Arc;

const CSV: &str = include_str!("fixtures/space_weather/SW-All-20260702-trim.csv");
const TXT: &str = include_str!("fixtures/space_weather/SW-All-20260702-trim.txt");

fn csv_table() -> SpaceWeatherTable {
    parse_csv(CSV).expect("CSV fixture parses").value
}

fn assert_space_weather_bits(actual: SpaceWeather, expected: SpaceWeather) {
    assert_eq!(actual.f107.to_bits(), expected.f107.to_bits());
    assert_eq!(actual.f107a.to_bits(), expected.f107a.to_bits());
    assert_eq!(actual.ap.to_bits(), expected.ap.to_bits());
}

fn assert_estimate_bits(left: DecayEstimate, right: DecayEstimate) {
    assert_eq!(
        left.time_to_decay_s.to_bits(),
        right.time_to_decay_s.to_bits()
    );
    assert_eq!(
        left.reentry_altitude_km.to_bits(),
        right.reentry_altitude_km.to_bits()
    );
    assert_eq!(
        left.reentry_state.epoch_tdb_seconds.to_bits(),
        right.reentry_state.epoch_tdb_seconds.to_bits()
    );
    for idx in 0..3 {
        assert_eq!(
            left.reentry_state.position_array()[idx].to_bits(),
            right.reentry_state.position_array()[idx].to_bits()
        );
        assert_eq!(
            left.reentry_state.velocity_array()[idx].to_bits(),
            right.reentry_state.velocity_array()[idx].to_bits()
        );
    }
}

fn circular_state(epoch: f64, altitude_km: f64) -> CartesianState {
    let radius_km = RE_EARTH + altitude_km;
    let speed_km_s = (MU_EARTH / radius_km).sqrt();
    CartesianState::new(epoch, [radius_km, 0.0, 0.0], [0.0, speed_km_s, 0.0])
}

fn decay_config(space_weather: SpaceWeather) -> DecayConfig {
    let drag = DragParameters::from_bc_factor_m2_kg(
        0.8,
        space_weather,
        DragForce::DEFAULT_REENTRY_ALTITUDE_KM,
    )
    .expect("valid drag");
    let mut integrator_options = IntegratorOptions::default();
    integrator_options.abs_tol = 1.0e-8;
    integrator_options.rel_tol = 1.0e-10;
    integrator_options.initial_step = 5.0;
    integrator_options.min_step = 1.0e-6;
    integrator_options.max_step = 30.0;
    integrator_options.max_steps = 200_000;
    integrator_options.dense_output = false;
    DecayConfig::new(drag)
        .with_options(integrator_options)
        .with_scan_step_s(60.0)
        .with_crossing_tolerance_s(2.0)
        .with_max_duration_s(50_000.0)
        .with_max_scan_samples(2_000)
}

// Orekit 13.1.10 / Hipparchus 4.0.3, fixtures-generators/orekit_space_weather_oracle/generate.sh.
// The decimal values are Double.toString outputs. Blank magnetic fields
// enter CssiSpaceWeatherData as NaN so they cannot pass as measurements.
struct CssiCase {
    epoch: f64,
    daily_flux: f64,
    average_flux: f64,
    ap: [f64; 7],
}

fn cssi_cases() -> Vec<CssiCase> {
    let cases: Vec<_> = include_str!("fixtures/space_weather/orekit_cssi.txt")
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| {
            let mut fields = line.split_ascii_whitespace();
            let [year, month, day] =
                std::array::from_fn(|_| fields.next().unwrap().parse().unwrap());
            let mut values = fields.map(|field| field.parse::<f64>().unwrap());
            let case = CssiCase {
                epoch: j2000_seconds(year, month, day, 0, 0, values.next().unwrap()),
                daily_flux: values.next().unwrap(),
                average_flux: values.next().unwrap(),
                ap: std::array::from_fn(|_| values.next().unwrap()),
            };
            assert!(values.next().is_none());
            case
        })
        .collect();
    assert_eq!(cases.len(), 51);
    cases
}

fn assert_sample(table: &SpaceWeatherTable, case: &CssiCase, class: ObservationClass, ap: f64) {
    let expected = SpaceWeather {
        f107: case.daily_flux,
        f107a: case.average_flux,
        ap,
    };
    let sample = table.sample_at(case.epoch).unwrap();
    assert_space_weather_bits(sample.space_weather, expected);
    assert_space_weather_bits(table.space_weather_at(case.epoch).unwrap(), expected);
    assert_eq!(sample.class, class);
    assert!(!sample.ap_defaulted);
}

fn assert_ap_history(
    table: &SpaceWeatherTable,
    epoch: f64,
    class: ObservationClass,
    expected: [f64; 7],
) {
    let history = table
        .ap_history_at_with_policy(epoch, SpaceWeatherPolicy::default())
        .unwrap();
    for ap in [table.ap_array_at(epoch).unwrap(), history.ap] {
        assert_eq!(ap.map(f64::to_bits), expected.map(f64::to_bits), "{epoch}");
    }
    assert_eq!(history.class, class);
    assert!(!history.ap_defaulted);
    assert_eq!(history.bins_from_daily_ap, 0);
}

#[test]
fn orekit_cssi_daily_and_centered_flux() {
    let first_prediction = j2000_seconds(2026, 7, 2, 0, 0, 0.0);
    let last_daily = j2000_seconds(2026, 7, 4, 0, 0, 0.0);
    let cases = cssi_cases();
    for table in [csv_table(), parse_txt(TXT).unwrap().value] {
        for case in cases.iter().filter(|case| case.epoch <= last_daily) {
            let class = if case.epoch < first_prediction {
                ObservationClass::Observed
            } else {
                ObservationClass::DailyPredicted
            };
            assert_sample(&table, case, class, case.ap[0]);
        }
    }
}

#[test]
fn orekit_cssi_observed_ap_history() {
    let first_prediction = j2000_seconds(2026, 7, 2, 0, 0, 0.0);
    let cases = cssi_cases();
    for table in [csv_table(), parse_txt(TXT).unwrap().value] {
        for case in cases.iter().filter(|case| case.epoch < first_prediction) {
            assert_ap_history(&table, case.epoch, ObservationClass::Observed, case.ap);
        }
    }
}

#[test]
fn orekit_cssi_monthly_rows_require_geomagnetic_data() {
    let first = j2000_seconds(2026, 9, 1, 0, 0, 0.0);
    let tables = [csv_table(), parse_txt(TXT).unwrap().value];
    for case in cssi_cases().into_iter().filter(|case| case.epoch >= first) {
        // Orekit can interpolate the fluxes. Monthly rows have no AP_AVG,
        // so strict lookups deliberately refuse them. The trim also lacks
        // August 31, needed for the September 1 daily flux.
        assert!(case.daily_flux.is_finite() && case.average_flux.is_finite());
        assert!(case.ap.into_iter().all(f64::is_nan));
        let rejected = SpaceWeatherError::RejectedByPolicy {
            class: ObservationClass::MonthlyPredicted,
            year: 2026,
            month: if case.epoch < j2000_seconds(2026, 10, 1, 0, 0, 0.0) {
                9
            } else {
                10
            },
            day: 1,
        };
        let sample_error = if case.epoch == first {
            SpaceWeatherError::MissingData {
                year: 2026,
                month: 8,
                day: 31,
                field: "record",
            }
        } else {
            rejected.clone()
        };
        for table in &tables {
            assert_eq!(table.ap_array_at(case.epoch).unwrap_err(), rejected);
            assert_eq!(
                table
                    .ap_history_at_with_policy(case.epoch, SpaceWeatherPolicy::default())
                    .unwrap_err(),
                rejected
            );
            assert_eq!(table.sample_at(case.epoch).unwrap_err(), sample_error);
            assert_eq!(
                table.space_weather_at(case.epoch).unwrap_err(),
                sample_error
            );
        }
    }
}

#[test]
fn lenient_monthly_sample_holds_the_row_and_reports_quiet_ap() {
    let table = csv_table();
    // Regression lock for the crate's opt-in monthly hold. Orekit
    // interpolates both fluxes and lacks Ap at this epoch.
    let monthly_epoch = j2000_seconds(2026, 9, 15, 12, 0, 0.0);
    let monthly = table
        .sample_at_with_policy(monthly_epoch, SpaceWeatherPolicy::lenient())
        .expect("monthly predicted lookup");
    assert_space_weather_bits(
        monthly.space_weather,
        SpaceWeather {
            f107: 118.9,
            f107a: 128.7,
            ap: 4.0,
        },
    );
    assert_eq!(monthly.class, ObservationClass::MonthlyPredicted);
    assert!(monthly.ap_defaulted);
}

#[test]
fn real_fixtures_round_trip_and_match_across_formats() {
    let csv = parse_csv(CSV).expect("CSV fixture parses");
    assert!(csv.diagnostics.is_empty());
    assert_eq!(encode_csv(&csv.value), CSV);

    let txt = parse_txt(TXT).expect("TXT fixture parses");
    assert!(txt.diagnostics.is_empty());
    assert_eq!(encode_txt(&txt.value), TXT);

    assert_eq!(
        normalized_days(csv.value.days()),
        normalized_days(txt.value.days())
    );
    assert_eq!(
        normalized_days(csv.value.monthly()),
        normalized_days(txt.value.monthly())
    );
}

#[test]
fn decay_with_fixed_source_is_bit_identical_and_table_direction_is_sane() {
    let initial = circular_state(j2000_seconds(2003, 10, 30, 12, 0, 0.0), 125.0);
    let config = decay_config(SpaceWeather::default());
    let fixed = SpaceWeatherSource::Fixed(SpaceWeather::default());
    let baseline = estimate_decay(initial, &config).expect("fixed decay");
    let sourced =
        estimate_decay_with_source(initial, &config, &fixed).expect("sourced fixed decay");
    assert_estimate_bits(baseline, sourced);

    let table = Arc::new(csv_table());
    let active = estimate_decay_with_source(initial, &config, &SpaceWeatherSource::Table(table))
        .expect("table decay");
    assert!(active.time_to_decay_s < baseline.time_to_decay_s);

    let quiet_initial = circular_state(j2000_seconds(2026, 1, 7, 12, 0, 0.0), 125.0);
    let quiet_table = Arc::new(csv_table());
    let quiet_fixed = estimate_decay(quiet_initial, &config).expect("quiet fixed decay");
    let quiet_sourced = estimate_decay_with_source(
        quiet_initial,
        &config,
        &SpaceWeatherSource::Table(quiet_table),
    )
    .expect("quiet table decay");
    let rel = ((quiet_sourced.time_to_decay_s - quiet_fixed.time_to_decay_s)
        / quiet_fixed.time_to_decay_s)
        .abs();
    assert!(rel <= 0.25, "relative lifetime difference {rel}");
}

fn normalized_days(days: &[SpaceWeatherDay]) -> Vec<SpaceWeatherDay> {
    days.iter()
        .map(|row| {
            let mut row = *row;
            row.flux_qualifier = None;
            row
        })
        .collect()
}
