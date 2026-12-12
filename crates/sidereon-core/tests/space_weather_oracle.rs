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
const CSSI: &str = include_str!("fixtures/space_weather/orekit_cssi.txt");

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
    let cases = parse_cases(CSSI.split("# dates ").next().unwrap());
    assert_eq!(cases.len(), 51);
    cases
}

fn parse_cases(text: &str) -> Vec<CssiCase> {
    text.lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| {
            let mut fields = line.split_ascii_whitespace();
            let first = fields.next().unwrap();
            let epoch = if first == "J2000" {
                fields.next().unwrap().parse().unwrap()
            } else {
                let year = first.parse().unwrap();
                let [month, day] = std::array::from_fn(|_| fields.next().unwrap().parse().unwrap());
                let seconds = fields.next().unwrap().parse().unwrap();
                j2000_seconds(year, month, day, 0, 0, seconds)
            };
            let mut values = fields.map(|field| field.parse::<f64>().unwrap());
            let case = CssiCase {
                epoch,
                daily_flux: values.next().unwrap(),
                average_flux: values.next().unwrap(),
                ap: std::array::from_fn(|_| values.next().unwrap()),
            };
            assert!(values.next().is_none());
            case
        })
        .collect()
}

fn redated_csv(first_line: usize, dates: &str) -> String {
    let mut csv = format!("{}\n", CSV.lines().next().unwrap());
    let mut rows = CSV.lines().skip(first_line - 1);
    for date in dates.split_ascii_whitespace() {
        let (_, fields) = rows.next().unwrap().split_once(',').unwrap();
        csv.push_str(&format!("{date},{fields}\n"));
    }
    csv
}

fn redated_block(first_day: &str) -> (String, &'static str) {
    let block = CSSI
        .split("# dates ")
        .find(|block| block.starts_with(first_day))
        .unwrap();
    let (dates, values) = block.split_once('\n').unwrap();
    (redated_csv(9, dates), values)
}

fn redated_cases(first_day: &str, count: usize) -> (SpaceWeatherTable, Vec<CssiCase>) {
    let (csv, values) = redated_block(first_day);
    let parsed = parse_csv(&csv).unwrap();
    assert!(parsed.diagnostics.is_empty());
    let cases = parse_cases(values);
    assert_eq!(cases.len(), count);
    (parsed.value, cases)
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
fn orekit_cssi_last_daily_flux() {
    let midnight = j2000_seconds(2026, 7, 4, 0, 0, 0.0);
    let monthly = j2000_seconds(2026, 9, 1, 0, 0, 0.0);
    let daily_only = SpaceWeatherPolicy {
        allow_monthly_predicted: false,
        ..SpaceWeatherPolicy::default()
    };
    let tables = [csv_table(), parse_txt(TXT).unwrap().value];
    for table in &tables {
        assert!(table.sample_at_with_policy(midnight, daily_only).is_ok());
        for case in cssi_cases() {
            if case.epoch <= midnight || case.epoch >= monthly {
                continue;
            }
            // The monthly endpoint has flux but no Ap. Keep July 4's
            // daily Ap of 20 where Orekit returns NaN (regression lock).
            assert!(case.ap[0].is_nan());
            assert_sample(table, &case, ObservationClass::MonthlyPredicted, 20.0);
            assert_eq!(
                table.sample_at_with_policy(case.epoch, daily_only),
                Err(SpaceWeatherError::RejectedByPolicy {
                    class: ObservationClass::MonthlyPredicted,
                    year: 2026,
                    month: 9,
                    day: 1,
                })
            );
        }
    }
}

fn predicted_ap(case: &CssiCase, last_daily: f64) -> [f64; 7] {
    let mut expected = case.ap;
    // Only undefined entries need regression locks. The last daily row
    // supplies 20 for its slots. The affected means include seven and
    // four slots respectively from the preceding day (25).
    for (index, value) in expected.iter_mut().enumerate() {
        if value.is_nan() {
            assert!(case.epoch > last_daily);
            *value = match (index, case.epoch - last_daily) {
                (0..=4, _) => 20.0,
                (5, 43200.5) => 24.375,
                (5, 86399.5 | 86399.875) => 22.5,
                _ => panic!("unexpected missing Ap at {} index {index}", case.epoch),
            };
        }
    }
    expected
}

#[test]
fn orekit_cssi_predicted_ap_history() {
    let first_daily = j2000_seconds(2026, 7, 2, 0, 0, 0.0);
    let last_daily = j2000_seconds(2026, 7, 4, 0, 0, 0.0);
    let monthly = j2000_seconds(2026, 9, 1, 0, 0, 0.0);
    let tables = [csv_table(), parse_txt(TXT).unwrap().value];
    for case in cssi_cases() {
        if !(first_daily..monthly).contains(&case.epoch) {
            continue;
        }
        let expected = predicted_ap(&case, last_daily);
        for table in &tables {
            assert_ap_history(
                table,
                case.epoch,
                ObservationClass::DailyPredicted,
                expected,
            );
        }
    }
}

#[test]
fn orekit_cssi_ap_lags_across_leap_second() {
    // On the last observed day the inserted second is past Orekit's
    // 86400 s cutoff for three-hour Ap. Its daily Ap still applies.
    let (table, cases) = redated_cases("2016-12-28", 12);
    for case in cases {
        assert_sample(&table, &case, ObservationClass::DailyPredicted, case.ap[0]);
        assert_ap_history(
            &table,
            case.epoch,
            ObservationClass::DailyPredicted,
            case.ap,
        );
    }
}

#[test]
fn orekit_cssi_observed_leap_second_uses_last_bin() {
    let (table, cases) = redated_cases("2016-12-29", 1);
    let case = &cases[0];
    assert_sample(&table, case, ObservationClass::Observed, case.ap[0]);
    assert_ap_history(&table, case.epoch, ObservationClass::Observed, case.ap);
}

#[test]
fn orekit_cssi_centered_flux_across_leap_second() {
    check_centered_flux("2016-12-25", 3);
}

#[test]
fn orekit_cssi_centered_flux_on_shortened_day() {
    check_centered_flux("1968-01-25", 2);
}

fn check_centered_flux(first_day: &str, count: usize) {
    let (table, cases) = redated_cases(first_day, count);
    let last_daily = table.coverage().last_daily_predicted_j2000_s.unwrap();
    for case in cases {
        // The monthly endpoint has no daily Ap. Retain the last prediction's
        // daily Ap of 20 (regression lock).
        assert!(case.ap[0].is_nan());
        assert_sample(&table, &case, ObservationClass::MonthlyPredicted, 20.0);
        assert_ap_history(
            &table,
            case.epoch,
            ObservationClass::DailyPredicted,
            predicted_ap(&case, last_daily),
        );
    }
}

#[test]
fn skipped_utc_labels_are_invalid_before_flux_or_ap_lookup() {
    let (csv, _) = redated_block("1968-01-25");
    for input in [&csv, &csv.replace(",128.7,", ",1.7976931348623157e308,")] {
        let parsed = parse_csv(input).unwrap();
        assert!(parsed.diagnostics.is_empty());
        let table = parsed.value;
        // January 31 ended at 23:59:59.9. July 31, 1961 ended at
        // 23:59:59.95 and also tests validation before coverage.
        for epoch in [
            -1_007_208_000.062_5,
            j2000_seconds(1961, 7, 31, 23, 59, 59.96875),
        ] {
            let error = SpaceWeatherError::InvalidEpoch {
                epoch_j2000_s_bits: epoch.to_bits(),
            };
            assert_eq!(table.sample_at(epoch).unwrap_err(), error);
            assert_eq!(table.space_weather_at(epoch).unwrap_err(), error);
            assert_eq!(table.ap_array_at(epoch).unwrap_err(), error);
            let policy = SpaceWeatherPolicy::lenient();
            assert_eq!(
                table.sample_at_with_policy(epoch, policy).unwrap_err(),
                error
            );
            assert_eq!(
                table.ap_history_at_with_policy(epoch, policy).unwrap_err(),
                error
            );
        }
    }
}

#[test]
fn orekit_cssi_ap_lags_during_utc_drift() {
    let (table, cases) = redated_cases("1968-06-28", 3);
    // Two adjacent inputs put the six-hour lag on opposite sides of 06:00.
    for case in &cases[..2] {
        assert_ap_history(&table, case.epoch, ObservationClass::Observed, case.ap);
        assert_sample(&table, case, ObservationClass::Observed, case.ap[0]);
    }
}

#[test]
fn orekit_cssi_ap_cutoff_after_shortened_day() {
    for first_day in ["1968-01-28", "1961-07-28"] {
        let (csv, values) = redated_block(first_day);
        let csv = csv.replace(",103,5,3,3,3,5,2,12,12,5,", ",103,3,5,3,3,5,2,12,12,5,");
        let parsed = parse_csv(&csv).unwrap();
        assert!(parsed.diagnostics.is_empty());
        let cases = parse_cases(values);
        assert_eq!(cases.len(), 4);
        // The first prediction starts before the three-hour Ap cutoff.
        // At noon its first bin still contributes to the 12..33 h mean.
        for case in cases {
            assert_ap_history(
                &parsed.value,
                case.epoch,
                ObservationClass::DailyPredicted,
                case.ap,
            );
        }
    }
}

#[test]
fn orekit_cssi_ap_bins_use_utc_offset_from_midnight() {
    let (table, cases) = redated_cases("1999-12-29", 2);
    // The first label is just before 15:00, but its offset from midnight
    // is 54000 in binary64. The second label still falls in the prior bin.
    assert_eq!(cases[0].epoch, 10800.0_f64.next_down());
    for case in cases {
        assert_ap_history(&table, case.epoch, ObservationClass::Observed, case.ap);
        assert_sample(&table, &case, ObservationClass::Observed, case.ap[0]);
    }
}

#[test]
fn daily_flux_keeps_previous_utc_day_during_drift() {
    let (table, cases) = redated_cases("1968-06-28", 3);
    let case = cases.last().unwrap();
    assert_eq!(case.epoch, j2000_seconds(1968, 7, 1, 23, 59, 59.998046875));
    // Orekit's 86400 elapsed seconds still land on July 1. SpaceWeather::f107
    // takes June 30, the previous civil day (4.3.0 regression lock).
    assert_eq!(case.daily_flux.to_bits(), 249.7_f64.to_bits());
    let expected = CssiCase {
        daily_flux: 202.6,
        ..*case
    };
    assert_sample(&table, &expected, ObservationClass::Observed, case.ap[0]);
    assert_ap_history(&table, case.epoch, ObservationClass::Observed, case.ap);
}

#[test]
fn centered_flux_recovers_from_overflow() {
    let csv = redated_csv(14, "1999-12-31 2000-01-01 2000-02-01")
        .replace(",146.1,", ",1.7976931348623157e308,")
        .replace(",128.7,", ",1.7976931348623157e308,");
    let parsed = parse_csv(&csv).unwrap();
    assert!(parsed.diagnostics.is_empty());
    let cases: Vec<_> = CSSI
        .lines()
        .filter_map(|line| line.strip_prefix("# MAX "))
        .map(|line| {
            let (epoch, flux) = line.split_once(' ').unwrap();
            (epoch.parse::<f64>().unwrap(), flux.parse::<f64>().unwrap())
        })
        .collect();
    assert_eq!(cases.len(), 2);
    assert_eq!(cases[0].1, f64::INFINITY);
    assert!(cases[1].1.is_finite() && cases[1].1 < f64::MAX);
    for (epoch, flux) in cases {
        // Regression lock only for overflow. The exact line is constant,
        // but Orekit's finite value one ULP below the endpoints stands.
        let expected = if flux.is_finite() { flux } else { f64::MAX };
        let sample = parsed.value.sample_at(epoch).unwrap();
        assert_eq!(sample.space_weather.f107a.to_bits(), expected.to_bits());
    }
}

#[test]
fn centered_flux_preserves_distant_monthly_dates() {
    let csv = redated_csv(14, "2000-01-12 2000-01-13 11761221-02-01");
    let constant = csv.replace(",128.7,", ",146.1,");
    // Regression lock. The span is 2^32 * 86400 + 5 elapsed seconds,
    // since the endpoints have TAI-UTC of 32 s and 37 s. The left and
    // right weights are (span - 43200) / span and 43200 / span. Each
    // product and the sum are rounded separately.
    let epoch = j2000_seconds(2000, 1, 13, 12, 0, 0.0);
    for (input, expected) in [(&csv, 146.09999999797435_f64), (&constant, 146.1)] {
        let parsed = parse_csv(input).unwrap();
        assert!(parsed.diagnostics.is_empty());
        let sample = parsed.value.sample_at(epoch).unwrap();
        assert_eq!(sample.space_weather.f107a.to_bits(), expected.to_bits());
    }
}

#[test]
fn monthly_coverage_accepts_december_of_maximum_year() {
    let csv = redated_csv(14, "2000-01-12 2000-01-13 2147483647-12-01");
    let parsed = parse_csv(&csv).unwrap();
    assert!(parsed.diagnostics.is_empty());
    let table = parsed.value;
    let monthly = &table.monthly()[0];
    let december = j2000_seconds(monthly.year, 12, 1, 0, 0, 0.0);
    // The coverage ends 31 days after December 1, beyond the i32 year range.
    assert_eq!(
        table.coverage().end_j2000_s.to_bits(),
        (december + 31.0 * 86400.0).to_bits()
    );
}

#[test]
fn ap_mean_reports_the_newest_missing_slot_first() {
    // Integer sums are exact in either order. With AP1 blank on June 28
    // and no June 27 row, the 12..33 h mean encounters AP1 first in
    // Orekit's newest-to-oldest order.
    let csv = CSV.replace(",73,6,6,3,4,2,2,2,5,", ",73,,6,3,4,2,2,2,5,");
    let table = parse_csv(&csv).unwrap().value;
    let epoch = j2000_seconds(2026, 6, 28, 12, 0, 0.0);
    assert_eq!(
        table.ap_array_at(epoch),
        Err(SpaceWeatherError::MissingData {
            year: 2026,
            month: 6,
            day: 28,
            field: "AP",
        })
    );
}

#[test]
fn predicted_ap_history_requires_the_daily_index_at_each_lag() {
    // The July 2 bins are present but the daily index is missing.
    let csv = CSV.replace(",12,12,5,0.3,1,123,", ",12,12,,0.3,1,123,");
    let table = parse_csv(&csv).unwrap().value;
    let epoch = j2000_seconds(2026, 7, 3, 0, 0, 0.0);
    assert_eq!(
        table.ap_array_at(epoch),
        Err(SpaceWeatherError::MissingData {
            year: 2026,
            month: 7,
            day: 2,
            field: "AP_AVG",
        })
    );
}

#[test]
fn predicted_ap_history_counts_only_blank_bins() {
    let csv = CSV.replace(",103,5,3,3,3,5,2,12,12,", ",103,5,,3,3,5,2,12,12,");
    let table = parse_csv(&csv).unwrap().value;
    let epoch = j2000_seconds(2026, 7, 2, 12, 0, 0.0);
    assert_eq!(
        table.ap_array_at(epoch),
        Err(SpaceWeatherError::MissingData {
            year: 2026,
            month: 7,
            day: 2,
            field: "AP",
        })
    );
    let history = table
        .ap_history_at_with_policy(epoch, SpaceWeatherPolicy::lenient())
        .unwrap();
    let case = cssi_cases().into_iter().find(|c| c.epoch == epoch).unwrap();
    assert_eq!(history.ap.map(f64::to_bits), case.ap.map(f64::to_bits));
    assert_eq!(history.bins_from_daily_ap, 1);
    assert!(!history.ap_defaulted);
}

#[test]
fn last_daily_flux_uses_the_first_later_monthly_row() {
    let (daily, monthly) = CSV.split_at(CSV.find("2026-09-01").unwrap());
    let overlap = monthly.lines().next().unwrap().replace("09-01", "07-01");
    let csv = format!("{daily}{overlap}\n{monthly}");
    let table = parse_csv(&csv).unwrap().value;
    let noon = j2000_seconds(2026, 7, 4, 12, 0, 0.0);
    let case = cssi_cases().into_iter().find(|c| c.epoch == noon).unwrap();
    assert_sample(&table, &case, ObservationClass::MonthlyPredicted, 20.0);

    // Without a later endpoint the daily fluxes still apply (regression lock).
    let table = parse_csv(daily).unwrap().value;
    let sample = table.sample_at(noon).unwrap();
    assert_eq!(sample.class, ObservationClass::DailyPredicted);
    assert_eq!(sample.space_weather.f107a.to_bits(), 146.1_f64.to_bits());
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
