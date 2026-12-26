//! TT-UT1 across the ends of the UT1 table. The long-term curve joins the table
//! without a step, and every instant past the table is refused or reported.

use sidereon_core::astro::data::iers::Ut1Entry;
use sidereon_core::astro::frames::transforms::{
    greenwich_mean_sidereal_time_radians, with_ut1_validity, FrameTransformError,
};
use sidereon_core::astro::time::civil::civil_from_julian_day_number;
use sidereon_core::astro::time::eop::{CoverageError, DegradeReason, ValidityMode};
use sidereon_core::astro::time::scales::ut1_coverage;
use sidereon_core::astro::time::{TimeScales, TimeTables, Validated};

const TT_MINUS_UTC_S: f64 = 69.184;

/// Time scales at `second` UTC seconds after midnight of a Modified Julian Date.
type Resolve<'a> =
    &'a dyn Fn(i32, i64, ValidityMode) -> Result<Validated<TimeScales>, CoverageError>;

fn civil(mjd: i32, second: i64) -> (i32, i32, i32, i32, i32, f64) {
    let day = i64::from(mjd) + 2_400_001 + second.div_euclid(86_400);
    let (year, month, day) = civil_from_julian_day_number(day);
    let second = second.rem_euclid(86_400);
    (
        year as i32,
        month as i32,
        day as i32,
        (second / 3_600) as i32,
        (second / 60 % 60) as i32,
        (second % 60) as f64,
    )
}

fn embedded(
    mjd: i32,
    second: i64,
    mode: ValidityMode,
) -> Result<Validated<TimeScales>, CoverageError> {
    let (y, mo, d, h, mi, s) = civil(mjd, second);
    TimeScales::from_utc_validated(y, mo, d, h, mi, s, mode)
}

/// TT-UT1 in seconds, from the day fractions that share one whole day.
fn delta_t(scales: &TimeScales) -> f64 {
    (scales.tt_fraction - scales.ut1_fraction) * 86_400.0
}

fn assert_joins_after(last_mjd: i32, last_ut1_utc: f64, resolve: Resolve<'_>) {
    let at = |second: i64| {
        let accepted = resolve(last_mjd, second, ValidityMode::Permissive).unwrap();
        (delta_t(&accepted.value), accepted.degraded)
    };
    // The last row itself is inside the table. Table rows are rounded to 1e-7 s.
    let (end, degraded) = at(0);
    assert_eq!(degraded, None);
    let want = TT_MINUS_UTC_S - last_ut1_utc;
    assert!((end - want).abs() < 6.0e-8, "{end} is not {want}");

    // One second and one minute on, the curve has not left the last row.
    for second in [1, 60] {
        let (value, degraded) = at(second);
        assert_eq!(degraded, Some(DegradeReason::AfterCoverage));
        assert!(
            (value - end).abs() < 1.0e-6,
            "{second} s: {value} after {end}"
        );
    }
    assert_eq!(at(-1).1, None);

    // From two days before the end to three years after it, in steps of six
    // hours: TT-UT1 changes by at most 5 ms a day, as Earth's rotation does.
    let mut previous = at(-2 * 86_400).0;
    for step in -7..=3 * 4 * 366 {
        let value = at(step * 21_600).0;
        let change = (value - previous).abs();
        assert!(change < 1.25e-3, "step {step}: {previous} to {value}");
        previous = value;
    }
}

fn last_embedded_row() -> (i32, f64) {
    let last = sidereon_core::astro::data::iers::UT1_DATA.last().unwrap();
    assert_eq!(last.mjd, ut1_coverage().last_mjd);
    (last.mjd, last.ut1_utc)
}

#[test]
fn the_curve_joins_the_end_of_the_bundled_table() {
    let (mjd, ut1_utc) = last_embedded_row();
    assert_joins_after(mjd, ut1_utc, &embedded);
}

#[test]
fn the_curve_joins_the_end_of_a_caller_table() {
    // A year and a half of rows from 2019 on, losing 0.4 ms a day with an
    // annual term, and a short table of ten rows.
    for rows in [550, 10] {
        let table: Vec<Ut1Entry> = (0..rows)
            .map(|day| Ut1Entry {
                mjd: 58_500 + day,
                ut1_utc: -0.1 - 4.0e-4 * f64::from(day) + 0.02 * libm::sin(f64::from(day) / 58.0),
            })
            .collect();
        let leap_seconds = TimeTables::embedded().leap_seconds;
        let tables = TimeTables::new(leap_seconds, &table).unwrap();
        let last = table.last().unwrap();
        assert_joins_after(last.mjd, last.ut1_utc, &|mjd, second, mode| {
            let (y, mo, d, h, mi, s) = civil(mjd, second);
            TimeScales::from_utc_validated_with_tables(y, mo, d, h, mi, s, mode, tables)
        });
    }
}

#[test]
fn the_curve_joins_the_start_of_the_bundled_table() {
    let first_mjd = ut1_coverage().first_mjd;
    let at = |second| embedded(first_mjd, second, ValidityMode::Permissive).unwrap();
    let (before, start) = (at(-1), at(0));
    assert_eq!(before.degraded, Some(DegradeReason::BeforeCoverage));
    assert_eq!(start.degraded, None);
    let step = delta_t(&before.value) - delta_t(&start.value);
    // 1973-01-01 ends a leap second, which TT-UT1 does not see.
    assert!(step.abs() < 1.0e-6, "{step}");
}

#[test]
fn instants_past_the_table_are_refused_or_reported() {
    let (last_mjd, _) = last_embedded_row();
    assert!(embedded(last_mjd, 0, ValidityMode::Strict).is_ok());
    for second in [1, 86_400, 366 * 86_400, 36_525 * 86_400] {
        assert!(matches!(
            embedded(last_mjd, second, ValidityMode::Strict),
            Err(CoverageError::OutsideCoverage { .. })
        ));
        let accepted = embedded(last_mjd, second, ValidityMode::Permissive).unwrap();
        assert_eq!(accepted.degraded, Some(DegradeReason::AfterCoverage));
        assert_eq!(accepted.value.ut1_degraded, accepted.degraded);
        let (y, mo, d, h, mi, s) = civil(last_mjd, second);
        assert_eq!(
            TimeScales::from_utc(y, mo, d, h, mi, s).unwrap(),
            accepted.value
        );

        let ts = accepted.value;
        assert_eq!(
            greenwich_mean_sidereal_time_radians(&ts),
            Err(FrameTransformError::Ut1OutsideCoverage {
                reason: DegradeReason::AfterCoverage
            })
        );
        let angle = with_ut1_validity(
            &ts,
            ValidityMode::Permissive,
            greenwich_mean_sidereal_time_radians,
        )
        .unwrap();
        assert_eq!(angle.degraded, Some(DegradeReason::AfterCoverage));
        assert!(angle.value.is_finite());
    }
}
