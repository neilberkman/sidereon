//! Time scales and the public time model.
//!
//! The precise time-scale machinery, public in the core crate. It exposes three
//! layers:
//!
//! - [`scales`] - the parity-critical UTC->TAI->TT->TDB->UT1 conversion, which
//!   follows Skyfield's operation order so it agrees with Skyfield to 0 ULP.
//! - [`civil`] - the no-leap-second civil-calendar conversions (split Julian
//!   date, seconds since J2000, second-of-day, fractional day-of-year) that the
//!   GNSS bindings consume directly, so each interface stops reimplementing them.
//! - [`exact`] - [`ExactEpoch`], an epoch held exactly as whole seconds plus
//!   attoseconds and an exact remainder below them (the role RTKLIB's
//!   `gtime_t` plays), so intervals between labels are exact before they are
//!   rounded once.
//! - [`model`] - the public time model type family ([`TimeScale`], [`Instant`],
//!   [`Duration`], [`JulianDateSplit`], [`GnssWeekTow`]).
//! - [`eop`] - time/EOP validity + provenance API with strict-vs-permissive
//!   policy hooks.
//! - [`iso8601`] - ISO 8601 / RFC 3339 timestamp parsing and formatting.
//! - [`gps_coord`] - scale-dependent GPS coordinate seconds, GPS coordinate
//!   days, and split Modified Julian Dates.
//! - [`ccsds`] - CCSDS 301.0-B-4 Day Segmented (CDS) and Unsegmented (CUC)
//!   binary time codes.
//! - [`convert`] - unified public conversions for Unix integers, calendar
//!   fields with fractional seconds, normalized two-part Julian and Modified
//!   Julian dates, GNSS week and seconds of week, and binary64 or whole J2000
//!   seconds, with an input-to-function guide for callers.
//!
//! The legacy thin [`Time`] (seconds since J2000, used by the propagator) is
//! retained unchanged for backward compatibility.

pub mod ccsds;
pub mod civil;
pub mod convert;
pub mod eop;
pub mod exact;
pub mod gnss;
pub mod gps_coord;
pub mod iso8601;
pub mod label;
pub(crate) mod label_civil;
pub mod model;
mod rtklib;
pub mod scales;

pub use crate::astro::data::iers::Ut1Entry;
pub use ccsds::{
    decode_ccsds_cds, decode_ccsds_cuc, encode_ccsds_cds, encode_ccsds_cuc, CcsdsCdsPField,
    CcsdsCdsTime, CcsdsCucPField, CcsdsCucTime, CcsdsTimeError, CdsDayWidth, CdsEpoch,
    CdsSubmillis, CdsSubmillisResolution, CucEpoch, CCSDS_AGENCY_1950_EPOCH_MJD, CCSDS_EPOCH_JD,
    CCSDS_EPOCH_MJD,
};
pub use civil::{
    civil_from_j2000_seconds, civil_from_julian_day_number, civil_from_split_julian_date,
    day_of_year, day_of_year_int, days_in_month, fractional_day_of_year_from_instant, is_leap_year,
    j2000_seconds, j2000_seconds_from_split, julian_date_from_instant, mjd_from_jd, second_of_day,
    second_of_day_from_instant, split_julian_date, split_julian_date_add_seconds,
    split_julian_date_from_j2000_seconds,
};
pub use convert::{
    instant_from_beidou_week_tow, instant_from_calendar, instant_from_day_of_year,
    instant_from_galileo_week_tow, instant_from_gnss_week_tow, instant_from_gps_week_tow,
    instant_from_j2000_seconds, instant_from_julian_date_split, instant_from_mjd_split,
    instant_from_unix_microseconds, instant_from_unix_nanoseconds, instant_from_unix_seconds,
    instant_from_whole_j2000_seconds, instant_to_beidou_week_tow, instant_to_calendar,
    instant_to_day_of_year, instant_to_galileo_week_tow, instant_to_gnss_week_tow,
    instant_to_gps_week_tow, instant_to_j2000_seconds, instant_to_julian_date_split,
    instant_to_mjd_split, instant_to_rounded_unix_microseconds, instant_to_rounded_unix_seconds,
    instant_to_rounded_utc_unix_microseconds, instant_to_rounded_utc_unix_seconds,
    instant_to_rounded_whole_j2000_seconds, instant_to_unix_microseconds,
    instant_to_unix_nanoseconds, instant_to_unix_seconds, instant_to_utc_unix_microseconds,
    instant_to_utc_unix_nanoseconds, instant_to_utc_unix_seconds, instant_to_whole_j2000_seconds,
    julian_date_split_from_mjd_split, mjd_split_from_julian_date_split,
    normalize_julian_date_split, normalize_mjd_split, split_julian_date_from_binary_j2000_seconds,
    utc_unix_microseconds_to_instant, utc_unix_nanoseconds_to_instant, utc_unix_seconds_to_instant,
    CalendarDateTime, LeapSecondHandling, TimeConversionError, TimeRounding, BDT_EPOCH_JD,
    BDT_EPOCH_JDN, BDT_EPOCH_MJD, J2000_UNIX_SECONDS, UNIX_EPOCH_JD, UNIX_EPOCH_JDN,
    UNIX_EPOCH_MJD,
};
pub use eop::{
    CoverageError, DegradeReason, LeapSecondTable, TimeScaleInputErrorKind, Ut1Provenance,
    Validated, ValidityMode,
};
pub use exact::{ExactEpoch, ExactEpochQuery};
pub use gps_coord::{
    GpsCoordDays, GpsCoordSeconds, ModifiedJulianDateSplit, GPS_EPOCH_JD, GPS_EPOCH_JDN,
    GPS_EPOCH_MJD,
};
pub use iso8601::{
    Iso8601DateFormat, Iso8601DateTime, Iso8601Error, Iso8601FormatOptions, Iso8601Options,
    Iso8601Precision, Iso8601Separator, Iso8601UtcSuffix, ISO8601_GUARANTEED_FRACTIONAL_DIGITS,
    ISO8601_LEAP_SECOND_GUARANTEED_FRACTIONAL_DIGITS, ISO8601_MAX_FIXED_FRACTIONAL_DIGITS,
};
pub use label::label_states_time;
pub use model::{
    Duration, GnssWeekTow, Instant, InstantRepr, JulianDateSplit, TimeModelError, TimeScale,
    SECONDS_PER_WEEK,
};
pub use rtklib::RtklibEpoch;
pub(crate) use rtklib::{coordinate_epoch_to_tt, gps_time_of_week_of_instant, whole_and_fraction};
pub use scales::{
    find_leap_seconds, gps_utc_offset_s, leap_second_table, tai_to_utc_jd, tai_utc_offset_s,
    tcb_to_tdb_jd, tcg_to_tt_jd, tdb_from_tt_j2000_seconds, tdb_minus_tt_seconds, tdb_to_tcb_jd,
    timescale_offset_at_s, timescale_offset_s, try_find_leap_seconds, tt_from_tdb_j2000_seconds,
    tt_to_tcg_jd, utc_to_tai_jd, LeapSecondEntry, TimeOffsetError, TimeOffsetErrorCode, TimeScales,
    TimeTables, GLONASST_MINUS_UTC_S, TCG_TCB_REFERENCE_JD, TDB_TCB_OFFSET_TDB0_S,
    TDB_TCB_RATE_L_B, TT_TCG_RATE_L_G,
};

/// Legacy lightweight epoch: seconds since the J2000 TDB epoch.
///
/// Kept for the propagator/force-model API surface; the richer public time
/// model lives in [`model`].
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Time {
    /// Elapsed duration in seconds from 2000-01-01 12:00:00 TDB.
    ///
    /// Must be finite; validated on construction by [`Time::new`].
    pub seconds_since_j2000: f64,
}

impl Time {
    /// Creates a new [`Time`] after validating that `seconds_since_j2000` is finite.
    ///
    /// Returns [`TimeModelError::InvalidInput`] if the value is NaN or infinite.
    pub fn new(seconds_since_j2000: f64) -> Result<Self, TimeModelError> {
        if !seconds_since_j2000.is_finite() {
            return Err(TimeModelError::InvalidInput {
                field: "seconds_since_j2000",
                reason: "must be finite",
            });
        }
        Ok(Self {
            seconds_since_j2000,
        })
    }

    /// Returns elapsed seconds since J2000 in Barycentric Dynamical Time (TDB).
    pub fn tdb(&self) -> f64 {
        self.seconds_since_j2000
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn week_tow_normalizes_overflow() {
        let wt = GnssWeekTow::new(TimeScale::Gpst, 100, SECONDS_PER_WEEK + 5.0)
            .expect("valid week/TOW")
            .normalized()
            .expect("valid normalized week/TOW");
        assert_eq!(wt.week, 101);
        assert!((wt.tow_s - 5.0).abs() < 1e-9);
    }

    #[test]
    fn week_tow_borrows_negative() {
        let wt = GnssWeekTow::new(TimeScale::Gpst, 100, -10.0)
            .expect("valid week/TOW")
            .normalized()
            .expect("valid normalized week/TOW");
        assert_eq!(wt.week, 99);
        assert!((wt.tow_s - (SECONDS_PER_WEEK - 10.0)).abs() < 1e-6);
    }

    #[test]
    fn week_rollover_unrolls() {
        let wt = GnssWeekTow::new(TimeScale::Gpst, 10, 0.0).expect("valid week/TOW");
        assert_eq!(wt.unrolled_week(2).expect("valid unrolled week"), 10 + 2048);
    }

    #[test]
    fn scalar_time_rejects_nonfinite_epoch_seconds() {
        assert!(Time::new(f64::NAN).is_err());
        assert!(Time::new(f64::INFINITY).is_err());
        assert!(Time::new(f64::NEG_INFINITY).is_err());
    }

    #[test]
    fn scalar_time_valid_epoch_is_unchanged() {
        let t = Time::new(123.25).expect("valid scalar time");
        assert_eq!(t.seconds_since_j2000, 123.25);
        assert_eq!(t.tdb(), 123.25);
    }

    #[test]
    fn ut1_coverage_strict_vs_permissive() {
        let prov = scales::ut1_coverage();
        // Inside coverage: ok, not degraded.
        let mid = (prov.first_jd_tt + prov.last_jd_tt) / 2.0;
        assert_eq!(
            eop::check_ut1_coverage(&prov, mid, ValidityMode::Strict),
            Ok(None)
        );
        // Before coverage: strict errors, permissive degrades.
        let before = prov.first_jd_tt - 1.0;
        assert!(eop::check_ut1_coverage(&prov, before, ValidityMode::Strict).is_err());
        assert_eq!(
            eop::check_ut1_coverage(&prov, before, ValidityMode::Permissive),
            Ok(Some(DegradeReason::BeforeCoverage))
        );
    }

    #[test]
    fn time_scales_from_utc_unchanged_shape() {
        // J2000 epoch sanity: 2000-01-01 12:00:00 UTC.
        let ts = TimeScales::from_utc(2000, 1, 1, 12, 0, 0.0).expect("valid UTC instant");
        assert!((ts.jd_tt - 2451545.0).abs() < 1e-3);
    }

    #[test]
    fn time_scales_from_utc_rejects_non_finite_seconds() {
        let err = TimeScales::from_utc(2000, 1, 1, 12, 0, f64::NAN)
            .expect_err("non-finite second must error before time-scale arithmetic");
        assert_eq!(
            err,
            CoverageError::InvalidInput {
                field: "second",
                kind: TimeScaleInputErrorKind::NonFinite
            }
        );

        let err =
            TimeScales::from_utc_validated(2000, 1, 1, 12, 0, f64::INFINITY, ValidityMode::Strict)
                .expect_err("validated path must reject non-finite seconds before coverage checks");
        assert_eq!(
            err,
            CoverageError::InvalidInput {
                field: "second",
                kind: TimeScaleInputErrorKind::NonFinite
            }
        );
    }

    #[test]
    fn time_scales_from_utc_rejects_invalid_civil_datetime() {
        let err = TimeScales::from_utc(2001, 2, 29, 12, 0, 0.0)
            .expect_err("invalid civil date must error before time-scale arithmetic");
        assert_eq!(
            err,
            CoverageError::InvalidInput {
                field: "civil datetime",
                kind: TimeScaleInputErrorKind::InvalidCivilDate,
            }
        );

        let err = TimeScales::from_utc_validated(2000, 1, 1, 24, 0, 0.0, ValidityMode::Strict)
            .expect_err("invalid civil time must error before coverage checks");
        assert_eq!(
            err,
            CoverageError::InvalidInput {
                field: "civil datetime",
                kind: TimeScaleInputErrorKind::InvalidCivilTime,
            }
        );
    }

    #[test]
    fn time_scales_from_utc_maps_positive_leap_second_between_neighbors() {
        fn tt_delta_seconds(later: TimeScales, earlier: TimeScales) -> f64 {
            (later.jd_whole - earlier.jd_whole) * crate::constants::SECONDS_PER_DAY
                + (later.tt_fraction - earlier.tt_fraction) * crate::constants::SECONDS_PER_DAY
        }

        let before = TimeScales::from_utc(2016, 12, 31, 23, 59, 59.0).expect("leap eve second");
        let leap = TimeScales::from_utc(2016, 12, 31, 23, 59, 60.0).expect("inserted leap second");
        let after = TimeScales::from_utc(2017, 1, 1, 0, 0, 0.0).expect("post-leap midnight");

        assert!(
            (tt_delta_seconds(leap, before) - 1.0).abs() < 1.0e-8,
            "leap label must be one SI second after :59"
        );
        assert!(
            (tt_delta_seconds(after, leap) - 1.0).abs() < 1.0e-8,
            "post-leap midnight must be one SI second after :60"
        );
        assert_ne!(leap, after, "leap second must not collapse onto midnight");

        assert!(TimeScales::from_utc(2017, 1, 1, 0, 0, 60.0).is_err());
        assert!(TimeScales::from_utc(2016, 12, 31, 23, 59, 61.0).is_err());
        assert!(TimeScales::from_utc(2016, 12, 31, 23, 59, -1.0).is_err());
    }

    #[test]
    fn from_utc_validated_in_coverage_is_bit_identical_and_not_degraded() {
        // J2000 is comfortably inside the embedded UT1/EOP coverage interval.
        let plain = TimeScales::from_utc(2000, 1, 1, 12, 0, 0.0).expect("valid UTC instant");
        for mode in [ValidityMode::Strict, ValidityMode::Permissive] {
            let v = TimeScales::from_utc_validated(2000, 1, 1, 12, 0, 0.0, mode)
                .expect("in-coverage instant must not error in either mode");
            assert_eq!(v.degraded, None, "in-coverage must not be degraded");
            assert_eq!(v.value.ut1_degraded, None);
            // The numerics must be the EXACT same bits as the parity path.
            assert_eq!(
                v.value, plain,
                "validated numerics must equal from_utc bit-for-bit"
            );
        }
    }

    #[test]
    fn from_utc_validated_strict_errors_before_coverage() {
        let prov = scales::ut1_coverage();
        // The UT1 table starts at MJD 41684 (1973); pick an instant safely before.
        let (y, m, d) = (1960, 1, 1);
        let plain = TimeScales::from_utc(y, m, d, 0, 0, 0.0).expect("valid UTC instant");
        assert!(
            plain.jd_tt < prov.first_jd_tt,
            "fixture must be before coverage"
        );

        let err = TimeScales::from_utc_validated(y, m, d, 0, 0, 0.0, ValidityMode::Strict)
            .expect_err("strict mode must error before coverage");
        assert_eq!(
            err,
            CoverageError::OutsideCoverage(DegradeReason::BeforeCoverage)
        );
    }

    #[test]
    fn from_utc_validated_strict_errors_after_coverage() {
        let prov = scales::ut1_coverage();
        // The UT1 table ends at MJD 61589 (2027-07); pick an instant safely after.
        let (y, m, d) = (2100, 1, 1);
        let plain = TimeScales::from_utc(y, m, d, 0, 0, 0.0).expect("valid UTC instant");
        assert!(
            plain.jd_tt > prov.last_jd_tt,
            "fixture must be after coverage"
        );

        let err = TimeScales::from_utc_validated(y, m, d, 0, 0, 0.0, ValidityMode::Strict)
            .expect_err("strict mode must error after coverage");
        assert_eq!(
            err,
            CoverageError::OutsideCoverage(DegradeReason::AfterCoverage)
        );
    }

    #[test]
    fn from_utc_validated_permissive_returns_the_long_term_value_and_marks_it() {
        // Before coverage: permissive returns the long-term delta-T value,
        // marked degraded, and the numerics equal the plain path exactly.
        let plain_before = TimeScales::from_utc(1960, 1, 1, 0, 0, 0.0).expect("valid UTC instant");
        let before =
            TimeScales::from_utc_validated(1960, 1, 1, 0, 0, 0.0, ValidityMode::Permissive)
                .expect("permissive must not error");
        assert_eq!(before.degraded, Some(DegradeReason::BeforeCoverage));
        assert_eq!(
            before.value.ut1_degraded,
            Some(DegradeReason::BeforeCoverage)
        );
        assert_eq!(before.value, plain_before);

        // After coverage: permissive returns the long-term value, marked degraded.
        let plain_after = TimeScales::from_utc(2100, 1, 1, 0, 0, 0.0).expect("valid UTC instant");
        let after = TimeScales::from_utc_validated(2100, 1, 1, 0, 0, 0.0, ValidityMode::Permissive)
            .expect("permissive must not error");
        assert_eq!(after.degraded, Some(DegradeReason::AfterCoverage));
        assert_eq!(after.value.ut1_degraded, Some(DegradeReason::AfterCoverage));
        assert_eq!(after.value, plain_after);
    }

    #[test]
    fn embedded_from_utc_reports_ut1_outside_the_table() {
        let inside = TimeScales::from_utc(2000, 1, 1, 12, 0, 0.0).expect("valid UTC instant");
        assert_eq!(inside.ut1_degraded, None);

        let before = TimeScales::from_utc(1960, 1, 1, 0, 0, 0.0).expect("valid UTC instant");
        assert_eq!(before.ut1_degraded, Some(DegradeReason::BeforeCoverage));

        let after = TimeScales::from_utc(2100, 1, 1, 0, 0, 0.0).expect("valid UTC instant");
        assert_eq!(after.ut1_degraded, Some(DegradeReason::AfterCoverage));

        let after_gps =
            TimeScales::from_scale(TimeScale::Gpst, 2100, 1, 1, 0, 0, 0.0).expect("valid GPST");
        assert_eq!(after_gps.ut1_degraded, Some(DegradeReason::AfterCoverage));
    }

    #[test]
    fn validated_default_mode_refuses_outside_ut1_coverage() {
        let err = TimeScales::from_utc_validated(2100, 1, 1, 0, 0, 0.0, ValidityMode::default())
            .expect_err("the default validity mode must refuse UT1 outside the table");
        assert_eq!(
            err,
            CoverageError::OutsideCoverage(DegradeReason::AfterCoverage)
        );
        let inside =
            TimeScales::from_utc_validated(2000, 1, 1, 12, 0, 0.0, ValidityMode::default())
                .expect("in-coverage instant");
        assert_eq!(inside.degraded, None);
    }
}
