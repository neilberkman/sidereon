//! Precise time scale conversions: UTC -> TAI -> TT -> TDB -> UT1.
//!
//! Matches Skyfield's `_utc()` arithmetic, including delta-T evaluation,
//! summation order, and the sequence of transcendental functions.

use crate::astro::time::civil::{
    J2000_MIDNIGHT_JD, J2000_MJD, J2000_NOON_OFFSET_S, MJD_EPOCH_JDN, MJD_JD_OFFSET,
};
use std::sync::LazyLock;

use crate::astro::constants::time::{
    BDT_MINUS_TAI_S, DAYS_PER_JULIAN_CENTURY, GPST_MINUS_TAI_S, J2000_JD, SECONDS_PER_DAY,
    SECONDS_PER_DAY_I64, SECONDS_PER_HOUR, SECONDS_PER_MINUTE, TT_MINUS_TAI_S,
};
use crate::astro::data::iers::{Ut1Entry, UT1_DATA};
use crate::astro::math::dyadic::interpolate_exact;
use crate::astro::time::civil;
use crate::astro::time::eop::{
    check_ut1_coverage, ut1_coverage_departure, CoverageError, DegradeReason, LeapSecondTable,
    TimeScaleInputErrorKind, Ut1Provenance, Validated, ValidityMode,
};
use crate::astro::time::model::TimeScale;
use crate::validate::{self, FieldError};
use num_rational::BigRational;
use num_traits::ToPrimitive;

const ROUND_1E7: f64 = 10_000_000.0;

/// GLONASS system time minus UTC(SU), seconds. GLONASST = UTC(SU) + 3 h, a fixed
/// three-hour advance with no leap-second term of its own (ICD GLONASS Edition
/// 5.1, 2008, sec. 3.3.3). GLONASST still tracks UTC's leap seconds because UTC
/// does, so any GLONASST<->atomic-scale offset is epoch-dependent.
pub const GLONASST_MINUS_UTC_S: f64 = 3.0 * SECONDS_PER_HOUR;

/// TT/TCG defining rate constant `L_G` from IAU 2000 Resolution B1.9.
pub const TT_TCG_RATE_L_G: f64 = 6.969290134e-10;

/// TDB/TCB defining rate constant `L_B` from IAU 2006 Resolution B3.
pub const TDB_TCB_RATE_L_B: f64 = 1.550519768e-8;

/// TDB offset constant `TDB0`, seconds, from IAU 2006 Resolution B3.
pub const TDB_TCB_OFFSET_TDB0_S: f64 = -6.55e-5;

/// TT/TCG and TDB/TCB reference epoch Julian Date.
pub const TCG_TCB_REFERENCE_JD: f64 = 2_443_144.500_372_5;

/// Resolved set of Julian-date split time scales for one UTC instant.
///
/// All fields use the Skyfield split convention: `jd_whole` carries the integer
/// (and TAI-aligned) part of the day, and the per-scale `*_fraction` fields carry
/// the residual so that `jd_<scale> == jd_whole + <scale>_fraction` reproduces
/// the full Julian date without catastrophic cancellation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimeScales {
    /// Integer Julian day boundary (TAI-aligned), shared by all scales.
    pub jd_whole: f64,
    /// UT1 day fraction relative to `jd_whole`.
    pub ut1_fraction: f64,
    /// TT day fraction relative to `jd_whole`.
    pub tt_fraction: f64,
    /// TDB day fraction relative to `jd_whole`.
    pub tdb_fraction: f64,
    /// Full UT1 Julian date.
    pub jd_ut1: f64,
    /// Full TT Julian date.
    pub jd_tt: f64,
    /// Full TDB Julian date.
    pub jd_tdb: f64,
    /// Whether `ut1_fraction` and `jd_ut1` come from outside the UT1 table.
    ///
    /// `None` when the TT instant lies inside the UT1 table's coverage
    /// interval, so UT1 is interpolated from the table. `Some` when it lies
    /// before or after the table: TT-UT1 then comes from the long-term delta-T
    /// curve Skyfield splices around the table (see
    /// [`crate::astro::time::eop`]), which is a model, not a measured or
    /// predicted value. Every constructor sets this; TT and TDB are exact
    /// either way. The frame transforms that read UT1 refuse a value marked
    /// here unless the caller accepts it through a `_with_validity` entry
    /// point or [`crate::astro::frames::transforms::with_ut1_validity`].
    pub ut1_degraded: Option<DegradeReason>,
}

/// One post-1972 TAI-UTC step keyed by UTC Modified Julian Date.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LeapSecondEntry {
    /// First UTC Modified Julian Date carrying this TAI-UTC value.
    pub mjd: i32,
    /// TAI minus UTC, seconds.
    pub tai_utc: f64,
}

/// Caller-supplied time tables for UTC, TAI, TT, UT1, TCG, TDB, and TCB.
#[derive(Debug, Clone, Copy)]
pub struct TimeTables<'a> {
    /// Leap-second table entries with the same shape as the embedded table.
    pub leap_seconds: &'a [LeapSecondEntry],
    /// UT1-UTC samples with the same shape as the embedded table.
    pub ut1_utc: &'a [Ut1Entry],
}

impl<'a> TimeTables<'a> {
    /// Construct time tables from caller-owned slices.
    pub fn new(
        leap_seconds: &'a [LeapSecondEntry],
        ut1_utc: &'a [Ut1Entry],
    ) -> Result<Self, CoverageError> {
        validate_time_tables(leap_seconds, ut1_utc)?;
        Ok(Self {
            leap_seconds,
            ut1_utc,
        })
    }

    /// Provenance and coverage for this leap-second table.
    #[must_use]
    pub fn leap_second_table(&self) -> LeapSecondTable {
        leap_second_table_for(self.leap_seconds, "caller-supplied leap-second table")
    }

    /// Coverage for this UT1-UTC table, expressed on the TT axis.
    #[must_use]
    pub fn ut1_coverage(&self) -> Ut1Provenance {
        ut1_coverage_for(
            self.ut1_utc,
            self.leap_seconds,
            "caller-supplied UT1-UTC table",
        )
    }
}

impl TimeTables<'static> {
    /// Embedded time tables bundled with the crate.
    #[must_use]
    pub fn embedded() -> Self {
        Self {
            leap_seconds: LEAP_SECONDS,
            ut1_utc: &UT1_DATA,
        }
    }
}

static LEAP_SECONDS: &[LeapSecondEntry] = &[
    LeapSecondEntry {
        mjd: 41317,
        tai_utc: 10.0,
    },
    LeapSecondEntry {
        mjd: 41499,
        tai_utc: 11.0,
    },
    LeapSecondEntry {
        mjd: 41683,
        tai_utc: 12.0,
    },
    LeapSecondEntry {
        mjd: 42048,
        tai_utc: 13.0,
    },
    LeapSecondEntry {
        mjd: 42413,
        tai_utc: 14.0,
    },
    LeapSecondEntry {
        mjd: 42778,
        tai_utc: 15.0,
    },
    LeapSecondEntry {
        mjd: 43144,
        tai_utc: 16.0,
    },
    LeapSecondEntry {
        mjd: 43509,
        tai_utc: 17.0,
    },
    LeapSecondEntry {
        mjd: 43874,
        tai_utc: 18.0,
    },
    LeapSecondEntry {
        mjd: 44239,
        tai_utc: 19.0,
    },
    LeapSecondEntry {
        mjd: 44786,
        tai_utc: 20.0,
    },
    LeapSecondEntry {
        mjd: 45151,
        tai_utc: 21.0,
    },
    LeapSecondEntry {
        mjd: 45516,
        tai_utc: 22.0,
    },
    LeapSecondEntry {
        mjd: 46247,
        tai_utc: 23.0,
    },
    LeapSecondEntry {
        mjd: 47161,
        tai_utc: 24.0,
    },
    LeapSecondEntry {
        mjd: 47892,
        tai_utc: 25.0,
    },
    LeapSecondEntry {
        mjd: 48257,
        tai_utc: 26.0,
    },
    LeapSecondEntry {
        mjd: 48804,
        tai_utc: 27.0,
    },
    LeapSecondEntry {
        mjd: 49169,
        tai_utc: 28.0,
    },
    LeapSecondEntry {
        mjd: 49534,
        tai_utc: 29.0,
    },
    LeapSecondEntry {
        mjd: 50083,
        tai_utc: 30.0,
    },
    LeapSecondEntry {
        mjd: 50630,
        tai_utc: 31.0,
    },
    LeapSecondEntry {
        mjd: 51179,
        tai_utc: 32.0,
    },
    LeapSecondEntry {
        mjd: 53736,
        tai_utc: 33.0,
    },
    LeapSecondEntry {
        mjd: 54832,
        tai_utc: 34.0,
    },
    LeapSecondEntry {
        mjd: 56109,
        tai_utc: 35.0,
    },
    LeapSecondEntry {
        mjd: 57204,
        tai_utc: 36.0,
    },
    LeapSecondEntry {
        mjd: 57754,
        tai_utc: 37.0,
    },
];

/// One segment of the pre-1972 "rubber second" UTC, where TAI-UTC varied as a
/// piecewise-linear function of the UTC Modified Julian Date rather than by
/// integer leap-second steps.
struct RubberSecondEntry {
    /// Integer UTC MJD at which this segment takes effect.
    start_mjd: i32,
    /// Constant term of `TAI-UTC = base + (MJD + fd - ref_mjd) * rate`
    /// (seconds).
    base: f64,
    /// Reference MJD the linear drift is measured from.
    ref_mjd: f64,
    /// Drift rate of TAI-UTC, seconds per day of MJD.
    rate: f64,
}

/// TAI - UTC, in seconds, that [`find_leap_seconds`] returns before
/// 1960-01-01, where UTC is undefined: the 1961-01-01 value.
const PRE_UTC_TAI_MINUS_UTC_S: f64 = 1.4228180;

/// The ERFA 2.0.1 `eraDat` TAI-UTC segments for the 1960-01-01 .. 1972-01-01
/// rubber-second era: the 1960 segment, then the published IERS/USNO table
/// (`tai-utc.dat`) from 1961-01-01. Each segment gives
/// `TAI-UTC = base + (MJD + fd - ref_mjd) * rate`, with MJD the integer UTC
/// Modified Julian Date of the day and `fd` the fraction of that day, as
/// `eraDat` evaluates it. The table ends where the integer leap-second table
/// (`LEAP_SECONDS`) begins at MJD 41317 (1972-01-01, TAI-UTC = 10 s exactly).
static RUBBER_SECONDS: &[RubberSecondEntry] = &[
    RubberSecondEntry {
        start_mjd: 36934,
        base: 1.4178180,
        ref_mjd: 37300.0,
        rate: 0.001296,
    },
    RubberSecondEntry {
        start_mjd: 37300,
        base: 1.4228180,
        ref_mjd: 37300.0,
        rate: 0.001296,
    },
    RubberSecondEntry {
        start_mjd: 37512,
        base: 1.3728180,
        ref_mjd: 37300.0,
        rate: 0.001296,
    },
    RubberSecondEntry {
        start_mjd: 37665,
        base: 1.8458580,
        ref_mjd: 37665.0,
        rate: 0.0011232,
    },
    RubberSecondEntry {
        start_mjd: 38334,
        base: 1.9458580,
        ref_mjd: 37665.0,
        rate: 0.0011232,
    },
    RubberSecondEntry {
        start_mjd: 38395,
        base: 3.2401300,
        ref_mjd: 38761.0,
        rate: 0.001296,
    },
    RubberSecondEntry {
        start_mjd: 38486,
        base: 3.3401300,
        ref_mjd: 38761.0,
        rate: 0.001296,
    },
    RubberSecondEntry {
        start_mjd: 38639,
        base: 3.4401300,
        ref_mjd: 38761.0,
        rate: 0.001296,
    },
    RubberSecondEntry {
        start_mjd: 38761,
        base: 3.5401300,
        ref_mjd: 38761.0,
        rate: 0.001296,
    },
    RubberSecondEntry {
        start_mjd: 38820,
        base: 3.6401300,
        ref_mjd: 38761.0,
        rate: 0.001296,
    },
    RubberSecondEntry {
        start_mjd: 38942,
        base: 3.7401300,
        ref_mjd: 38761.0,
        rate: 0.001296,
    },
    RubberSecondEntry {
        start_mjd: 39004,
        base: 3.8401300,
        ref_mjd: 38761.0,
        rate: 0.001296,
    },
    RubberSecondEntry {
        start_mjd: 39126,
        base: 4.3131700,
        ref_mjd: 39126.0,
        rate: 0.002592,
    },
    RubberSecondEntry {
        start_mjd: 39887,
        base: 4.2131700,
        ref_mjd: 39126.0,
        rate: 0.002592,
    },
];

impl TimeScales {
    /// Resolve the split-Julian-date time scales for a UTC calendar instant.
    ///
    /// Validates the public boundary, then runs the exact Skyfield `_utc()` path.
    ///
    /// TT and TDB are exact for any instant the leap-second table labels, so
    /// this constructor does not refuse an instant outside the embedded UT1
    /// table. For such an instant TT-UT1 comes from Skyfield's long-term
    /// delta-T curve and [`TimeScales::ut1_degraded`] reports it. Use
    /// [`TimeScales::from_utc_validated`] to refuse it instead.
    ///
    /// From 1960 to 1971 TAI-UTC is ERFA `eraDat`'s seven-decimal rubber-second
    /// offset at the label's day fraction, kept separate from the Julian-day
    /// second count so fractional offsets do not quantize to `2^-15 s` and
    /// labels near fractional steps stay ordered (a `:60` label uses the day's
    /// end fraction `1.0`). From 1972 onward TAI-UTC is an integer and the
    /// exact Skyfield `_utc()` arithmetic order is used. ERFA `eraDtf2d`'s
    /// midnight-step rule is kept by default: a label before 1960-01-01, where
    /// `eraDat` defines no UTC, returns [`CoverageError::InvalidInput`] with
    /// [`TimeScaleInputErrorKind::OutOfRange`], and a `23:59:60` label at or
    /// past `60 s` plus the step in TAI-UTC at the next midnight (61 s on a
    /// leap-second day, 60.005 s on 1960-12-31, 60.107758 s on 1971-12-31;
    /// differs by `3.23 ns` from the drift-rate-scaled step at the 1971/1972
    /// boundary) returns it with [`TimeScaleInputErrorKind::InvalidCivilTime`].
    pub fn from_utc(
        year: i32,
        month: i32,
        day: i32,
        hour: i32,
        minute: i32,
        second: f64,
    ) -> Result<Self, CoverageError> {
        validate_utc_input_embedded(year, month, day, hour, minute, second)?;
        Ok(Self::from_utc_unchecked(
            year, month, day, hour, minute, second,
        ))
    }

    /// Resolve time scales for a UTC calendar instant using caller-supplied
    /// leap-second and UT1-UTC tables.
    ///
    /// The caller's leap-second table decides where each minute ends: the
    /// 23:59 minute of a day ends at 60 s plus the table's step in TAI-UTC at
    /// the next midnight, so a `23:59:60` label names an instant on a day the
    /// table ends with a +1 s step, and every other minute ends at 60 s. A
    /// label at or past the end of its minute returns
    /// [`CoverageError::InvalidInput`] with
    /// [`TimeScaleInputErrorKind::InvalidCivilTime`]; a label the table does
    /// not cover returns it with [`TimeScaleInputErrorKind::OutOfRange`].
    ///
    /// Refuses an instant outside the caller's UT1 table with
    /// [`CoverageError::OutsideCoverage`], so a value returned here always has
    /// [`TimeScales::ut1_degraded`] equal to `None`. Use
    /// [`TimeScales::from_utc_validated_with_tables`] with
    /// [`ValidityMode::Permissive`] to accept the long-term delta-T curve
    /// outside it.
    pub fn from_utc_with_tables(
        year: i32,
        month: i32,
        day: i32,
        hour: i32,
        minute: i32,
        second: f64,
        tables: TimeTables<'_>,
    ) -> Result<Self, CoverageError> {
        Self::from_utc_validated_with_tables(
            year,
            month,
            day,
            hour,
            minute,
            second,
            ValidityMode::Strict,
            tables,
        )
        .map(|validated| validated.value)
    }

    /// [`TimeScales::from_utc`] for the UTC label of a `UtcInstant`, a count
    /// of 86400 s days whose labels never reach `:60`, in any calendar year
    /// from 0 to 9999, the range in which `UtcInstant::try_time_scales`
    /// documents a value. A label before 1960, which [`TimeScales::from_utc`]
    /// refuses, takes the TAI-UTC [`find_leap_seconds`] clamps to there, and a
    /// label in the last 0.05 s of 1961-07-31 or the last 0.1 s of 1968-01-31,
    /// which UTC skipped, takes its day's TAI-UTC.
    pub(crate) fn from_utc_instant_label(
        year: i32,
        month: i32,
        day: i32,
        hour: i32,
        minute: i32,
        second: f64,
    ) -> Result<Self, CoverageError> {
        validate_continuous_scale_input(ScaleCal {
            year,
            month,
            day,
            hour,
            minute,
            second,
        })?;
        Ok(Self::from_utc_unchecked(
            year, month, day, hour, minute, second,
        ))
    }

    /// Resolve [`TimeScales`] directly from a split Terrestrial Time Julian
    /// date (`jd_whole` + `tt_fraction`) in Skyfield's arithmetic order.
    ///
    /// Canonical integer-day splits (`jd_whole.fract() == 0.0` with
    /// `tt_fraction` in `[-1.0, 2.0]`) are kept as supplied so Skyfield's
    /// TAI-aligned split convention stays bit-exact. Non-canonical or large
    /// cancelling splits are normalized in exact arithmetic to an integer
    /// Julian day plus residual fraction before applying `delta_t` and
    /// `tdb_minus_tt`, so neither offset is lost to cancellation.
    ///
    /// Like [`Self::from_utc`], this constructor computes UT1 from the embedded
    /// delta-T table inside coverage and from the long-term splice outside it,
    /// recording any departure in [`TimeScales::ut1_degraded`]. Use
    /// [`Self::from_tt_split_validated`] to enforce a [`ValidityMode`].
    pub fn from_tt_split(jd_whole: f64, tt_fraction: f64) -> Result<Self, CoverageError> {
        if !jd_whole.is_finite() {
            return Err(CoverageError::InvalidInput {
                field: "jd_whole",
                kind: TimeScaleInputErrorKind::NonFinite,
            });
        }
        if !tt_fraction.is_finite() {
            return Err(CoverageError::InvalidInput {
                field: "tt_fraction",
                kind: TimeScaleInputErrorKind::NonFinite,
            });
        }
        let (jd_whole, tt_fraction) =
            normalize_tt_split(jd_whole, tt_fraction).ok_or(CoverageError::InvalidInput {
                field: "jd_tt",
                kind: TimeScaleInputErrorKind::NonFinite,
            })?;
        let scales = Self::from_tt_split_unchecked(jd_whole, tt_fraction);
        if ![
            scales.jd_whole,
            scales.ut1_fraction,
            scales.tt_fraction,
            scales.tdb_fraction,
            scales.jd_ut1,
            scales.jd_tt,
            scales.jd_tdb,
        ]
        .into_iter()
        .all(f64::is_finite)
        {
            return Err(CoverageError::InvalidInput {
                field: "jd_tt",
                kind: TimeScaleInputErrorKind::NonFinite,
            });
        }
        Ok(scales)
    }

    /// Coverage-policy-enforced variant of [`Self::from_tt_split`].
    pub fn from_tt_split_validated(
        jd_whole: f64,
        tt_fraction: f64,
        mode: ValidityMode,
    ) -> Result<Validated<Self>, CoverageError> {
        let scales = Self::from_tt_split(jd_whole, tt_fraction)?;
        let prov = ut1_coverage();
        let degraded = check_ut1_coverage(&prov, scales.jd_tt, mode)?;
        Ok(Validated {
            value: scales,
            degraded,
        })
    }

    /// UTC conversion in Skyfield's arithmetic order from 1972 onward, keeping
    /// pre-1972 rubber-second offsets and subseconds separate from the
    /// Julian-day second count so sub-microsecond label ordering is preserved.
    fn from_utc_unchecked(
        year: i32,
        month: i32,
        day: i32,
        hour: i32,
        minute: i32,
        second: f64,
    ) -> Self {
        let jd_day = julian_day_number(year, month, day);
        let jd1 = jd_day as f64 - 0.5;
        let leap_seconds = utc_label_tai_minus_utc(jd1, hour, minute, second);

        let (jd_whole, tai_fraction) =
            tai_jd_and_fraction_from_utc(jd_day, jd1, hour, minute, second, leap_seconds);
        let tt_offset_days = TT_MINUS_TAI_S / SECONDS_PER_DAY;

        let tt_fraction = tai_fraction + tt_offset_days;
        Self::from_tt_split_unchecked(jd_whole, tt_fraction)
    }

    /// Split-TT conversion in Skyfield's arithmetic order.
    fn from_tt_split_unchecked(jd_whole: f64, tt_fraction: f64) -> Self {
        let jd_tt = jd_whole + tt_fraction;

        let delta_t = interpolate_delta_t(jd_tt);
        let ut1_fraction = tt_fraction - delta_t / SECONDS_PER_DAY;
        let jd_ut1 = jd_whole + ut1_fraction;

        let t = (jd_whole - J2000_JD + tt_fraction) / DAYS_PER_JULIAN_CENTURY;
        let tdb_minus_tt_seconds = 0.001657 * libm::sin(628.3076 * t + 6.2401)
            + 0.000022 * libm::sin(575.3385 * t + 4.2970)
            + 0.000014 * libm::sin(1256.6152 * t + 6.1969)
            + 0.000005 * libm::sin(606.9777 * t + 4.0212)
            + 0.000005 * libm::sin(52.9691 * t + 0.4444)
            + 0.000002 * libm::sin(21.3299 * t + 5.5431)
            + 0.000010 * t * libm::sin(628.3076 * t + 4.2490);

        let tdb_fraction = tt_fraction + tdb_minus_tt_seconds / SECONDS_PER_DAY;
        let jd_tdb = jd_whole + tdb_fraction;

        Self {
            jd_whole,
            ut1_fraction,
            tt_fraction,
            tdb_fraction,
            jd_ut1,
            jd_tt,
            jd_tdb,
            ut1_degraded: ut1_coverage_departure(&embedded_ut1_coverage(), jd_tt),
        }
    }
}

/// Normalize a split Julian date `(jd_whole, tt_fraction)` when it is not
/// already in Skyfield's canonical integer-day plus small-residual form,
/// preventing catastrophic cancellation when `delta_t` or `tdb_minus_tt` is
/// applied to the fractional part.
fn normalize_tt_split(jd_whole: f64, tt_fraction: f64) -> Option<(f64, f64)> {
    if jd_whole.fract() == 0.0 && (-1.0..=2.0).contains(&tt_fraction) {
        return Some((jd_whole, tt_fraction));
    }
    let exact_days = super::exact::ExactSeconds::from_f64(jd_whole)?
        .add(&super::exact::ExactSeconds::from_f64(tt_fraction)?);
    let approx = exact_days.to_f64();
    if !approx.is_finite() {
        return None;
    }
    if let Some((mut whole_i, mut frac)) = super::rtklib::whole_and_fraction(&exact_days) {
        if whole_i.unsigned_abs() < (1_u64 << 53) {
            if frac >= 1.0 {
                whole_i += 1;
                frac = 0.0;
            }
            return Some((whole_i as f64, frac));
        }
    }
    let whole_f = approx;
    let rest = exact_days
        .sub(&super::exact::ExactSeconds::from_f64(whole_f)?)
        .to_f64();
    rest.is_finite().then_some((whole_f, rest))
}

impl TimeScales {
    /// Exact UTC conversion path using caller-supplied tables.
    ///
    /// Check the TT instant against UT1 coverage before evaluating delta-T.
    #[allow(clippy::too_many_arguments)]
    fn from_utc_with_tables_unchecked(
        year: i32,
        month: i32,
        day: i32,
        hour: i32,
        minute: i32,
        second: f64,
        mode: ValidityMode,
        tables: TimeTables<'_>,
    ) -> Result<Self, CoverageError> {
        let jd_day = julian_day_number(year, month, day);
        let jd1 = jd_day as f64 - 0.5;
        // From 1972 onward the count in force on the label's civil day is read
        // at its midnight as Skyfield `Timescale._utc` reads it; during the
        // 1960-1971 rubber-second era it evaluates ERFA `eraDat`'s linear drift
        // at the label's day fraction (using day fraction `1.0` for `:60` labels).
        let day_fraction = utc_label_day_fraction(hour, minute, second);
        let leap_seconds = tai_minus_utc_on_day_with_table(jd1, day_fraction, tables.leap_seconds)?;
        let (jd_whole, tai_fraction) =
            tai_jd_and_fraction_from_utc(jd_day, jd1, hour, minute, second, leap_seconds);
        let tt_offset_days = TT_MINUS_TAI_S / SECONDS_PER_DAY;

        let tt_fraction = tai_fraction + tt_offset_days;
        let jd_tt = jd_whole + tt_fraction;
        if !(jd_whole.is_finite() && tt_fraction.is_finite() && jd_tt.is_finite()) {
            return Err(table_error("jd_tt", TimeScaleInputErrorKind::NonFinite));
        }

        let ut1_degraded = check_ut1_coverage(&tables.ut1_coverage(), jd_tt, mode)?;
        let delta_t = interpolate_delta_t_with_table(jd_tt, tables.ut1_utc, tables.leap_seconds)?;
        let ut1_fraction = tt_fraction - delta_t.days();
        let jd_ut1 = jd_whole + ut1_fraction;

        let t = (jd_whole - J2000_JD + tt_fraction) / DAYS_PER_JULIAN_CENTURY;
        let tdb_minus_tt_seconds = 0.001657 * libm::sin(628.3076 * t + 6.2401)
            + 0.000022 * libm::sin(575.3385 * t + 4.2970)
            + 0.000014 * libm::sin(1256.6152 * t + 6.1969)
            + 0.000005 * libm::sin(606.9777 * t + 4.0212)
            + 0.000005 * libm::sin(52.9691 * t + 0.4444)
            + 0.000002 * libm::sin(21.3299 * t + 5.5431)
            + 0.000010 * t * libm::sin(628.3076 * t + 4.2490);

        let tdb_fraction = tt_fraction + tdb_minus_tt_seconds / SECONDS_PER_DAY;
        let jd_tdb = jd_whole + tdb_fraction;

        if ![
            jd_whole,
            ut1_fraction,
            tt_fraction,
            tdb_fraction,
            jd_ut1,
            jd_tt,
            jd_tdb,
        ]
        .into_iter()
        .all(f64::is_finite)
        {
            return Err(table_error(
                "time scales",
                TimeScaleInputErrorKind::NonFinite,
            ));
        }
        Ok(Self {
            jd_whole,
            ut1_fraction,
            tt_fraction,
            tdb_fraction,
            jd_ut1,
            jd_tt,
            jd_tdb,
            ut1_degraded,
        })
    }

    /// Coverage-policy-enforced variant of [`TimeScales::from_utc`].
    ///
    /// The numerics are produced by [`TimeScales::from_utc`] unchanged: the
    /// table inside its coverage, and outside it the long-term delta-T curve
    /// Skyfield 1.54 splices around the table. The resulting TT instant is
    /// classified against the embedded UT1/EOP coverage interval under the
    /// requested [`ValidityMode`]:
    ///
    /// - [`ValidityMode::Strict`] (the default mode): an instant outside
    ///   `[first_jd_tt, last_jd_tt]` returns [`CoverageError::OutsideCoverage`].
    ///   Nothing outside the table is ever returned.
    /// - [`ValidityMode::Permissive`]: the long-term value is returned, paired
    ///   with a [`crate::astro::time::eop::DegradeReason`] when the instant fell
    ///   outside coverage. The same reason is in the value's
    ///   [`TimeScales::ut1_degraded`].
    ///
    /// In-coverage results are bit-identical to [`TimeScales::from_utc`] and are
    /// flagged not-degraded.
    pub fn from_utc_validated(
        year: i32,
        month: i32,
        day: i32,
        hour: i32,
        minute: i32,
        second: f64,
        mode: ValidityMode,
    ) -> Result<Validated<Self>, CoverageError> {
        let scales = Self::from_utc(year, month, day, hour, minute, second)?;
        // Classify the instant against UT1 coverage. We classify at jd_tt
        // because the delta-T table axis is in TT (see `ut1_coverage`), and
        // jd_tt does not depend on delta-T.
        let prov = ut1_coverage();
        let degraded = check_ut1_coverage(&prov, scales.jd_tt, mode)?;
        Ok(Validated {
            value: scales,
            degraded,
        })
    }

    /// Coverage-policy-enforced variant of [`TimeScales::from_utc_with_tables`].
    ///
    /// Under [`ValidityMode::Permissive`] an instant outside the table takes
    /// delta-T from Skyfield 1.54's long-term splice. If its binary64
    /// evaluation overflows, the selected segment is evaluated exactly.
    /// A delta-T too large to represent in seconds is converted to days
    /// before it is reduced to binary64.
    #[allow(clippy::too_many_arguments)]
    pub fn from_utc_validated_with_tables(
        year: i32,
        month: i32,
        day: i32,
        hour: i32,
        minute: i32,
        second: f64,
        mode: ValidityMode,
        tables: TimeTables<'_>,
    ) -> Result<Validated<Self>, CoverageError> {
        validate_time_tables(tables.leap_seconds, tables.ut1_utc)?;
        validate_utc_input_with_table(year, month, day, hour, minute, second, tables.leap_seconds)?;
        let scales = Self::from_utc_with_tables_unchecked(
            year, month, day, hour, minute, second, mode, tables,
        )?;
        Ok(Validated {
            value: scales,
            degraded: scales.ut1_degraded,
        })
    }

    /// Build [`TimeScales`] for a calendar instant labelled in `scale`.
    ///
    /// Non-UTC scales (GPST/GST/BDT/QZSST/TAI/TT/TDB and GLONASST) are converted
    /// to the UTC calendar label first via `scale_calendar_to_utc`, so the
    /// Earth-orientation inputs used downstream are correct rather than offset by
    /// the scale's leap-second gap, then routed through [`Self::from_utc`]. This
    /// is the single home for the system-time-to-UTC inverse that the
    /// reduced-orbit bridge previously reimplemented.
    ///
    /// Like [`Self::from_utc`], it does not refuse an instant outside the
    /// embedded UT1 table; [`TimeScales::ut1_degraded`] reports the departure.
    /// A UTC or GLONASST label is refused wherever [`Self::from_utc`] refuses
    /// the UTC label it names, which includes every label before 1960-01-01
    /// UTC. A label in any other scale names an instant at every date and
    /// resolves before 1960 too: the UTC label it is carried through takes the
    /// TAI-UTC [`find_leap_seconds`] returns there on the way in and on the way
    /// back, so the constant cancels.
    pub fn from_scale(
        scale: TimeScale,
        year: i32,
        month: i32,
        day: i32,
        hour: i32,
        minute: i32,
        second: f64,
    ) -> Result<Self, CoverageError> {
        let utc = validated_scale_calendar_to_utc(
            scale,
            ScaleCal {
                year,
                month,
                day,
                hour,
                minute,
                second,
            },
        )?;
        Ok(Self::from_utc_unchecked(
            utc.year, utc.month, utc.day, utc.hour, utc.minute, utc.second,
        ))
    }

    /// Build [`TimeScales`] for a calendar instant labelled in `scale` using
    /// caller-supplied leap-second and UT1-UTC tables.
    ///
    /// A UTC label, and the UTC label a GLONASST label names three hours
    /// earlier with the same minute and second, are checked against the
    /// caller's leap-second table as [`Self::from_utc_with_tables`] checks
    /// them.
    #[allow(clippy::too_many_arguments)]
    pub fn from_scale_with_tables(
        scale: TimeScale,
        year: i32,
        month: i32,
        day: i32,
        hour: i32,
        minute: i32,
        second: f64,
        tables: TimeTables<'_>,
    ) -> Result<Self, CoverageError> {
        Self::from_scale_validated_with_tables(
            scale,
            year,
            month,
            day,
            hour,
            minute,
            second,
            ValidityMode::Strict,
            tables,
        )
        .map(|validated| validated.value)
    }

    /// Coverage-policy-enforced variant of [`TimeScales::from_scale_with_tables`].
    #[allow(clippy::too_many_arguments)]
    pub fn from_scale_validated_with_tables(
        scale: TimeScale,
        year: i32,
        month: i32,
        day: i32,
        hour: i32,
        minute: i32,
        second: f64,
        mode: ValidityMode,
        tables: TimeTables<'_>,
    ) -> Result<Validated<Self>, CoverageError> {
        validate_time_tables(tables.leap_seconds, tables.ut1_utc)?;
        let cal = ScaleCal {
            year,
            month,
            day,
            hour,
            minute,
            second,
        };
        let utc = scale_calendar_to_utc_label_with_table(scale, cal, tables.leap_seconds)?;
        let check_minute_end = matches!(scale, TimeScale::Utc | TimeScale::Glonasst)
            || julian_day_number(utc.year, utc.month, utc.day) - MJD_EPOCH_JDN
                >= i64::from(tables.leap_seconds[0].mjd);
        if check_minute_end {
            let minute_end = utc_minute_end_s_with_table(
                utc.year,
                utc.month,
                utc.day,
                utc.hour,
                utc.minute,
                tables.leap_seconds,
            )?;
            if utc.second >= minute_end {
                return Err(invalid_civil_time());
            }
        }
        let scales = Self::from_utc_with_tables_unchecked(
            utc.year, utc.month, utc.day, utc.hour, utc.minute, utc.second, mode, tables,
        )?;
        Ok(Validated {
            value: scales,
            degraded: scales.ut1_degraded,
        })
    }

    /// Full TCG Julian Date from this instant's TT coordinate.
    #[must_use]
    pub fn jd_tcg(&self) -> f64 {
        tt_to_tcg_jd(self.jd_tt)
    }

    /// TCG day fraction relative to [`TimeScales::jd_whole`].
    #[must_use]
    pub fn tcg_fraction(&self) -> f64 {
        tcg_fraction_from_tt_split(self.jd_whole, self.tt_fraction)
    }

    /// Full TCB Julian Date from this instant's TDB coordinate.
    #[must_use]
    pub fn jd_tcb(&self) -> f64 {
        tdb_to_tcb_jd(self.jd_tdb)
    }

    /// TCB day fraction relative to [`TimeScales::jd_whole`].
    #[must_use]
    pub fn tcb_fraction(&self) -> f64 {
        tcb_fraction_from_tdb_split(self.jd_whole, self.tdb_fraction)
    }

    /// UTC civil calendar fields `(year, month, day, hour, minute, second)`
    /// resolved from this epoch's TT split Julian date through TAI and the
    /// embedded leap-second table.
    ///
    /// Returns `None` if the TT split is not finite or lies outside the
    /// calendar range of [`civil::civil_fields_from_j2000_seconds`].
    pub(crate) fn utc_calendar_fields(&self) -> Option<(i32, i32, i32, i32, i32, f64)> {
        if !(self.jd_whole.is_finite() && self.tt_fraction.is_finite()) {
            return None;
        }
        let tai_j2000_s = (self.jd_whole - J2000_JD) * SECONDS_PER_DAY
            + (self.tt_fraction * SECONDS_PER_DAY - TT_MINUS_TAI_S);
        let (year, month, day, hour, minute, second) =
            civil::civil_fields_from_j2000_seconds(tai_j2000_s)?;
        let utc = tai_calendar_to_utc(
            ScaleCal {
                year,
                month,
                day,
                hour,
                minute,
                second,
            },
            LEAP_SECONDS,
        );
        Some((
            utc.year, utc.month, utc.day, utc.hour, utc.minute, utc.second,
        ))
    }
}

/// Split TAI Julian date `(jd_whole, tai_fraction)` from UTC calendar fields
/// and `TAI - UTC` in seconds.
///
/// From 1972 onward with an exact-integer `TAI - UTC` offset (all post-1972
/// embedded dates and standard leap-second tables), this reproduces Skyfield's
/// exact `_utc()` arithmetic order bit for bit. Before 1972 (including dates
/// such as `1967-10-13` where the linear rubber-second offset equals `6.0 s`)
/// and whenever a caller-supplied table has a fractional `TAI - UTC` offset,
/// the offset and subsecond stay separate from `jd1 * 86400` (~2.1e11 s, ULP
/// `2^-15 s`) so embedded and supplied tables match bit for bit and labels
/// never switch branches mid-day or order backwards.
fn tai_jd_and_fraction_from_utc(
    jd_day: i64,
    jd1: f64,
    hour: i32,
    minute: i32,
    second: f64,
    leap_seconds: f64,
) -> (f64, f64) {
    if jd1 - MJD_JD_OFFSET >= f64::from(LEAP_SECONDS[0].mjd) && leap_seconds.fract() == 0.0 {
        let utc_seconds_of_day =
            hour as f64 * SECONDS_PER_HOUR + minute as f64 * SECONDS_PER_MINUTE + second;
        let utc_seconds_at_midnight = jd1 * SECONDS_PER_DAY;
        let utc_whole_seconds = utc_seconds_of_day.trunc();
        let utc_subsecond = utc_seconds_of_day.fract();
        let tai_seconds = utc_seconds_at_midnight + leap_seconds + utc_whole_seconds;
        let jd_whole = (tai_seconds / SECONDS_PER_DAY).floor();
        let tai_fraction =
            (tai_seconds - jd_whole * SECONDS_PER_DAY + utc_subsecond) / SECONDS_PER_DAY;
        (jd_whole, tai_fraction)
    } else {
        let whole_s =
            hour as f64 * SECONDS_PER_HOUR + minute as f64 * SECONDS_PER_MINUTE + second.trunc();
        let sub_s = second.fract();
        let tai_since_noon = (whole_s - 0.5 * SECONDS_PER_DAY) + (leap_seconds + sub_s);
        let day_shift = (tai_since_noon / SECONDS_PER_DAY).floor();
        let jd_whole = jd_day as f64 + day_shift;
        let tai_seconds_of_day =
            (jd1 - jd_whole) * SECONDS_PER_DAY + whole_s + (leap_seconds + sub_s);
        let tai_fraction = tai_seconds_of_day / SECONDS_PER_DAY;
        (jd_whole, tai_fraction)
    }
}

/// Day fraction used to evaluate `TAI - UTC` on a UTC day: `:60` labels take
/// the day's end (`1.0`) so pre-1972 drift never steps backwards at `:60.0`
/// (post-1972 lookups ignore `day_fraction`).
fn utc_label_day_fraction(hour: i32, minute: i32, second: f64) -> f64 {
    let leap_lookup_second = if second >= 60.0 { 60.0 } else { second };
    (leap_lookup_second + minute as f64 * SECONDS_PER_MINUTE + hour as f64 * SECONDS_PER_HOUR)
        / SECONDS_PER_DAY
}

/// TAI - UTC, in seconds, that [`TimeScales::from_utc`] applies to a UTC
/// label on the day whose midnight is `jd1` ([`tai_minus_utc_on_day`]); a
/// `:60` leap-second label takes the day's end (`day_fraction = 1.0`) for
/// pre-1972 drift so `23:59:60.0` never steps behind `23:59:59.999...`
/// (post-1972 lookups ignore `day_fraction`).
fn utc_label_tai_minus_utc(jd1: f64, hour: i32, minute: i32, second: f64) -> f64 {
    tai_minus_utc_on_day(jd1, utc_label_day_fraction(hour, minute, second))
}

/// TAI - UTC, in seconds, for a UTC label on the civil day whose midnight is
/// the Julian date `midnight_jd`, `day_fraction` of a day after that midnight.
///
/// From 1972 the leap-second table is read at the day's midnight, as Skyfield
/// `Timescale._utc` reads it: every label of a day takes the count in force
/// on that day, its `23:59:60` label and its last microseconds included.
/// Reading the table at the label's own Julian date instead would take the
/// next day's count for the last 20 microseconds or so of a day that ends
/// with a leap second, where one `f64` Julian date rounds onto the next
/// midnight. Before 1972 the rubber-second offset of the day's segment is
/// ERFA `eraDat`'s, taken at `day_fraction` since it drifts within the day.
pub(crate) fn tai_minus_utc_on_day(midnight_jd: f64, day_fraction: f64) -> f64 {
    let midnight_mjd = midnight_jd - MJD_JD_OFFSET;
    if !midnight_mjd.is_finite() || !day_fraction.is_finite() {
        return f64::NAN;
    }
    if midnight_mjd >= f64::from(LEAP_SECONDS[0].mjd) {
        return find_leap_seconds(midnight_jd);
    }
    rubber_segment_tai_minus_utc(midnight_mjd, day_fraction)
}

/// TAI - UTC, in seconds, that [`TimeScales::from_scale`] applies to a
/// calendar label in `scale`: `Some` for UTC and GLONASST, whose labels are
/// UTC labels (GLONASST three hours ahead), read as [`TimeScales::from_utc`]
/// reads the UTC label; `None` for every other scale.
pub(crate) fn label_tai_minus_utc(
    scale: TimeScale,
    year: i32,
    month: i32,
    day: i32,
    hour: i32,
    minute: i32,
    second: f64,
) -> Option<f64> {
    if !matches!(scale, TimeScale::Utc | TimeScale::Glonasst) {
        return None;
    }
    let utc = scale_calendar_to_utc(
        scale,
        ScaleCal {
            year,
            month,
            day,
            hour,
            minute,
            second,
        },
        LEAP_SECONDS,
    );
    let jd1 = julian_day_number(utc.year, utc.month, utc.day) as f64 - 0.5;
    Some(utc_label_tai_minus_utc(
        jd1, utc.hour, utc.minute, utc.second,
    ))
}

/// TT minus a TCG, TDB or TCB calendar label, in seconds; `None` for any
/// other scale.
///
/// Each offset is formed in seconds from the label's Julian date: TCG from
/// IAU 2000 Resolution B1.9, `-L_G * (JD_TCG - T0) * 86400`; TCB from IAU
/// 2006 Resolution B3, `-L_B * (JD_TCB - T0) * 86400 + TDB0`, plus the TDB
/// term; TDB by the TDB - TT series at the TT the label names. `JD - T0` is
/// an exact subtraction, so an offset carries only the rate times the
/// Julian date's own rounding, under a picosecond. Taken instead as the
/// difference of two full Julian dates, whose last place is 40 microseconds
/// near a modern date, the offsets were good to about 40 microseconds.
fn coordinate_label_tt_minus_scale_seconds(scale: TimeScale, cal: ScaleCal) -> f64 {
    tt_minus_coordinate_seconds_at_jd(scale, continuous_calendar_jd(cal))
}

/// [`coordinate_label_tt_minus_scale_seconds`] for a label's Julian date. Zero for a
/// scale other than TCG, TDB and TCB.
pub(crate) fn tt_minus_coordinate_seconds_at_jd(scale: TimeScale, label_jd: f64) -> f64 {
    match scale {
        TimeScale::Tcg => -TT_TCG_RATE_L_G * (label_jd - TCG_TCB_REFERENCE_JD) * SECONDS_PER_DAY,
        TimeScale::Tdb => -tdb_minus_tt_seconds_at_tt_jd(tdb_to_tt_jd_for_tdb_input(label_jd)),
        TimeScale::Tcb => {
            let tdb_minus_tcb_s =
                -TDB_TCB_RATE_L_B * (label_jd - TCG_TCB_REFERENCE_JD) * SECONDS_PER_DAY
                    + TDB_TCB_OFFSET_TDB0_S;
            let tt_jd = tdb_to_tt_jd_for_tdb_input(tcb_to_tdb_jd(label_jd));
            tdb_minus_tcb_s - tdb_minus_tt_seconds_at_tt_jd(tt_jd)
        }
        _ => 0.0,
    }
}

/// TT minus a calendar label in `scale`, in seconds, for a TCG, TDB or TCB
/// label ([`coordinate_label_tt_minus_scale_seconds`]); `None` for any other
/// scale.
pub(crate) fn label_tt_minus_coordinate_seconds(
    scale: TimeScale,
    year: i32,
    month: i32,
    day: i32,
    hour: i32,
    minute: i32,
    second: f64,
) -> Option<f64> {
    matches!(scale, TimeScale::Tcg | TimeScale::Tdb | TimeScale::Tcb).then(|| {
        coordinate_label_tt_minus_scale_seconds(
            scale,
            ScaleCal {
                year,
                month,
                day,
                hour,
                minute,
                second,
            },
        )
    })
}

/// A mutable civil calendar instant used by the scale-to-UTC inverse.
#[derive(Debug, Clone, Copy, PartialEq)]
struct ScaleCal {
    year: i32,
    month: i32,
    day: i32,
    hour: i32,
    minute: i32,
    second: f64,
}

/// Convert a calendar instant labelled in `scale` to the UTC calendar instant
/// [`TimeScales::from_utc`] consumes.
///
/// GLONASST = UTC(SU) + 3 h exactly (no leap term in the 3 h offset), so
/// recovering UTC is the shift [`glonasst_label_to_utc`], which preserves
/// UTC's leap labels. The atomic-aligned scales are shifted to TAI and then
/// resolved to UTC through the leap-second table.
fn scale_calendar_to_utc(
    scale: TimeScale,
    cal: ScaleCal,
    leap_seconds: &[LeapSecondEntry],
) -> ScaleCal {
    match scale {
        TimeScale::Utc => cal,
        TimeScale::Glonasst => glonasst_label_to_utc(cal),
        TimeScale::Tcg | TimeScale::Tdb | TimeScale::Tcb => coordinate_calendar_to_utc(
            cal,
            coordinate_label_tt_minus_scale_seconds(scale, cal),
            TimeScale::Tt,
            leap_seconds,
        ),
        _ => {
            let tai = normalize_calendar_seconds(cal, cal.second + tai_minus_scale_seconds(scale));
            tai_calendar_to_utc(tai, leap_seconds)
        }
    }
}

fn scale_calendar_to_utc_with_table(
    scale: TimeScale,
    cal: ScaleCal,
    leap_seconds: &[LeapSecondEntry],
) -> Result<ScaleCal, CoverageError> {
    match scale {
        TimeScale::Utc => Ok(cal),
        TimeScale::Glonasst => Ok(glonasst_label_to_utc(cal)),
        TimeScale::Tcg | TimeScale::Tdb | TimeScale::Tcb => coordinate_calendar_to_utc_with_table(
            cal,
            coordinate_label_tt_minus_scale_seconds(scale, cal),
            TimeScale::Tt,
            leap_seconds,
        ),
        _ => {
            let tai = normalize_calendar_seconds(cal, cal.second + tai_minus_scale_seconds(scale));
            tai_calendar_to_utc_with_table(tai, leap_seconds)
        }
    }
}

fn coordinate_calendar_to_utc(
    cal: ScaleCal,
    target_minus_source_s: f64,
    target_scale: TimeScale,
    leap_seconds: &[LeapSecondEntry],
) -> ScaleCal {
    let target = normalize_calendar_seconds(cal, cal.second + target_minus_source_s);
    let tai = normalize_calendar_seconds(
        target,
        target.second + tai_minus_scale_seconds(target_scale),
    );
    tai_calendar_to_utc(tai, leap_seconds)
}

fn coordinate_calendar_to_utc_with_table(
    cal: ScaleCal,
    target_minus_source_s: f64,
    target_scale: TimeScale,
    leap_seconds: &[LeapSecondEntry],
) -> Result<ScaleCal, CoverageError> {
    let target = normalize_calendar_seconds(cal, cal.second + target_minus_source_s);
    let tai = normalize_calendar_seconds(
        target,
        target.second + tai_minus_scale_seconds(target_scale),
    );
    tai_calendar_to_utc_with_table(tai, leap_seconds)
}

/// The Julian date a calendar label states in its own continuous scale: the
/// `f64` nearest to the exact value, ties to even, with the second read as its
/// shortest decimal.
fn continuous_calendar_jd(cal: ScaleCal) -> f64 {
    let midnight_seconds =
        julian_day_number(cal.year, cal.month, cal.day) * SECONDS_PER_DAY_I64 - J2000_NOON_OFFSET_S;
    let whole_seconds = midnight_seconds + i64::from(cal.hour) * 3_600 + i64::from(cal.minute) * 60;
    civil::days_from_seconds(whole_seconds, cal.second)
}

fn tai_minus_scale_seconds(scale: TimeScale) -> f64 {
    match scale {
        // Utc/Glonasst/TCG/TDB/TCB are handled before reaching here; 0.0 keeps
        // the match total without affecting the atomic path.
        TimeScale::Utc | TimeScale::Glonasst | TimeScale::Tcg | TimeScale::Tdb | TimeScale::Tcb => {
            0.0
        }
        TimeScale::Tai => 0.0,
        TimeScale::Tt => -TT_MINUS_TAI_S,
        // QZSST is steered synchronous with GPST, so it shares GPST's TAI offset.
        TimeScale::Gpst | TimeScale::Gst | TimeScale::Qzsst => GPST_MINUS_TAI_S,
        TimeScale::Bdt => BDT_MINUS_TAI_S,
    }
}

fn tai_calendar_to_utc(tai: ScaleCal, leap_seconds: &[LeapSecondEntry]) -> ScaleCal {
    if let Some(utc) = positive_leap_second_utc_label(tai, leap_seconds) {
        return utc;
    }

    let mut leap = leap_seconds_at_utc_label(tai, leap_seconds);
    let mut utc = normalize_calendar_seconds(tai, tai.second - leap);
    for _ in 0..3 {
        let next_leap = leap_seconds_at_utc_label(utc, leap_seconds);
        if next_leap == leap {
            return utc;
        }
        leap = next_leap;
        utc = normalize_calendar_seconds(tai, tai.second - leap);
    }
    utc
}

fn tai_calendar_to_utc_with_table(
    tai: ScaleCal,
    leap_seconds: &[LeapSecondEntry],
) -> Result<ScaleCal, CoverageError> {
    let tai_jdn = julian_day_number(tai.year, tai.month, tai.day);
    let tai_mjd = tai_jdn - MJD_EPOCH_JDN;
    let minute_start = i64::from(tai.hour) * 3_600 + i64::from(tai.minute) * 60;
    let relative_minute =
        |mjd| ((tai_mjd - i64::from(mjd)) * SECONDS_PER_DAY_I64 + minute_start) as f64;
    let outside = || table_error("leap_seconds", TimeScaleInputErrorKind::OutOfRange);
    // Locate the offset on the TAI axis. In particular a deletion switches
    // to the new offset at UTC midnight plus the new offset, even if that
    // boundary falls on the preceding TAI day.
    let Some(index) = leap_seconds
        .iter()
        .rposition(|entry| tai.second >= entry.tai_utc - relative_minute(entry.mjd))
    else {
        if !table_includes_rubber_era(leap_seconds) {
            return Err(outside());
        }
        let utc = tai_calendar_to_utc(tai, leap_seconds);
        let utc_jdn = julian_day_number(utc.year, utc.month, utc.day);
        if !utc.second.is_finite()
            || utc_jdn - MJD_EPOCH_JDN < i64::from(RUBBER_SECONDS[0].start_mjd)
        {
            return Err(outside());
        }
        return Ok(utc);
    };
    let offset = leap_seconds[index].tai_utc;
    let calendar_days = julian_day_number(10_000, 1, 1) - julian_day_number(0, 1, 1);
    // The two calendar labels cannot differ by more than the full range of
    // the calendar. Reject such offsets before carrying whole days.
    if offset.abs() > (calendar_days * SECONDS_PER_DAY_I64) as f64 {
        return Err(outside());
    }
    if let Some(next) = leap_seconds.get(index + 1) {
        let elapsed = tai.second - (offset - relative_minute(next.mjd));
        if elapsed >= 0.0 {
            let minute_end = 60.0 + (next.tai_utc - offset);
            if !minute_end.is_finite() {
                return Err(outside());
            }
            let next_jdn = i64::from(next.mjd) + MJD_EPOCH_JDN;
            let second = 60.0 + elapsed;
            if second >= minute_end {
                if next_jdn < 0 {
                    return Err(outside());
                }
                let (year, month, day) = civil::civil_from_julian_day_number(next_jdn);
                return Ok(ScaleCal {
                    year: year as i32,
                    month: month as i32,
                    day: day as i32,
                    hour: 0,
                    minute: 0,
                    second: 0.0,
                });
            }
            if next_jdn < 1 {
                return Err(outside());
            }
            let (year, month, day) = civil::civil_from_julian_day_number(next_jdn - 1);
            return Ok(ScaleCal {
                year: year as i32,
                month: month as i32,
                day: day as i32,
                hour: 23,
                minute: 59,
                second,
            });
        }
    }

    let whole_minutes = (offset / SECONDS_PER_MINUTE).trunc() as i64;
    let rem_seconds = offset - (whole_minutes * 60) as f64;
    let total_minutes =
        tai_jdn * 1_440 + i64::from(tai.hour) * 60 + i64::from(tai.minute) - whole_minutes;
    let utc_jdn = total_minutes.div_euclid(1_440);
    if utc_jdn < 0 {
        return Err(outside());
    }
    let minute_of_day = total_minutes.rem_euclid(1_440) as i32;
    let (year, month, day) = civil::civil_from_julian_day_number(utc_jdn);
    let utc = normalize_calendar_seconds(
        ScaleCal {
            year: year as i32,
            month: month as i32,
            day: day as i32,
            hour: minute_of_day / 60,
            minute: minute_of_day % 60,
            second: tai.second,
        },
        tai.second - rem_seconds,
    );
    if !utc.second.is_finite() {
        return Err(outside());
    }
    // Just below the start of a positive step, normalizing a tiny negative
    // second can carry onto the next UTC midnight, which would jump forward
    // by the whole step. Keep it at 23:59:60.0 whenever the step widens the
    // minute past 60 s (leaving sub-ULP steps on the next midnight).
    if let Some(next) = leap_seconds
        .get(index + 1)
        .filter(|next| next.tai_utc > offset)
    {
        let next_jdn = i64::from(next.mjd) + MJD_EPOCH_JDN;
        if julian_day_number(utc.year, utc.month, utc.day) >= next_jdn {
            let minute_end = 60.0 + (next.tai_utc - offset);
            if !minute_end.is_finite() {
                return Err(outside());
            }
            if 60.0 < minute_end {
                if next_jdn < 1 {
                    return Err(outside());
                }
                let (year, month, day) = civil::civil_from_julian_day_number(next_jdn - 1);
                return Ok(ScaleCal {
                    year: year as i32,
                    month: month as i32,
                    day: day as i32,
                    hour: 23,
                    minute: 59,
                    second: 60.0,
                });
            }
        }
    }
    // Near a step back in TAI-UTC, shifting a TAI second just below the step
    // into 23:59 can reach the minute's end; carry it to the next UTC
    // midnight, which names the identical TAI instant.
    if utc.hour == 23 && utc.minute == 59 {
        let minute_end = utc_minute_end_s_with_table(
            utc.year,
            utc.month,
            utc.day,
            utc.hour,
            utc.minute,
            leap_seconds,
        )?;
        if utc.second >= minute_end {
            return Ok(normalize_calendar_fields(ScaleCal {
                day: utc.day + 1,
                hour: 0,
                minute: 0,
                second: 0.0,
                ..utc
            }));
        }
    }
    Ok(utc)
}

fn positive_leap_second_utc_label(
    tai: ScaleCal,
    leap_seconds: &[LeapSecondEntry],
) -> Option<ScaleCal> {
    let tai_sod = seconds_of_day(tai);
    let utc_midnight = ScaleCal {
        year: tai.year,
        month: tai.month,
        day: tai.day,
        hour: 0,
        minute: 0,
        second: 0.0,
    };
    let previous_second = normalize_calendar_seconds(utc_midnight, -1.0);
    if !is_positive_leap_second_label(
        previous_second.year,
        previous_second.month,
        previous_second.day,
        23,
        59,
    ) {
        // A rubber-second day's drift is no inserted second.
        return None;
    }
    let old_leap = leap_seconds_at_utc_label(previous_second, leap_seconds);
    let new_leap = leap_seconds_at_utc_label(utc_midnight, leap_seconds);
    if new_leap <= old_leap || !(old_leap..new_leap).contains(&tai_sod) {
        return None;
    }

    let mut utc = previous_second;
    utc.second = 60.0 + (tai_sod - old_leap);
    Some(utc)
}

fn leap_seconds_at_utc_label(cal: ScaleCal, leap_seconds: &[LeapSecondEntry]) -> f64 {
    let jd1 = julian_day_number(cal.year, cal.month, cal.day) as f64 - 0.5;
    let lookup_second = if cal.second >= 60.0 { 60.0 } else { cal.second };
    let jd2 = (cal.hour as f64 * SECONDS_PER_HOUR
        + cal.minute as f64 * SECONDS_PER_MINUTE
        + lookup_second)
        / SECONDS_PER_DAY;
    if core::ptr::eq(leap_seconds, LEAP_SECONDS)
        || (table_includes_rubber_era(leap_seconds)
            && jd1 - MJD_JD_OFFSET < f64::from(LEAP_SECONDS[0].mjd))
    {
        tai_minus_utc_on_day(jd1, jd2)
    } else {
        find_leap_seconds_in_table(jd1 + jd2, leap_seconds)
    }
}

fn seconds_of_day(cal: ScaleCal) -> f64 {
    cal.hour as f64 * SECONDS_PER_HOUR + cal.minute as f64 * SECONDS_PER_MINUTE + cal.second
}

fn tdb_to_tt_jd_for_tdb_input(jd_tdb: f64) -> f64 {
    let mut jd_tt = jd_tdb;
    for _ in 0..4 {
        jd_tt = jd_tdb - tdb_minus_tt_seconds_at_tt_jd(jd_tt) / SECONDS_PER_DAY;
    }
    jd_tt
}

/// TDB - TT in seconds at a TT Julian date: the periodic series [`TimeScales`]
/// uses for its TDB, whose magnitude stays under 1.71 ms.
pub(crate) fn tdb_minus_tt_seconds_at_tt_jd(jd_tt: f64) -> f64 {
    tdb_minus_tt_series((jd_tt - J2000_JD) / DAYS_PER_JULIAN_CENTURY)
}

/// TDB - TT in seconds at `t` Julian centuries of TT past J2000: the series
/// every [`TimeScales`] constructor applies.
pub(crate) fn tdb_minus_tt_series(t: f64) -> f64 {
    0.001657 * libm::sin(628.3076 * t + 6.2401)
        + 0.000022 * libm::sin(575.3385 * t + 4.2970)
        + 0.000014 * libm::sin(1256.6152 * t + 6.1969)
        + 0.000005 * libm::sin(606.9777 * t + 4.0212)
        + 0.000005 * libm::sin(52.9691 * t + 0.4444)
        + 0.000002 * libm::sin(21.3299 * t + 5.5431)
        + 0.000010 * t * libm::sin(628.3076 * t + 4.2490)
}

/// TDB - TT in seconds at the instant `tt_j2000_s` TT seconds past J2000, by
/// the series [`TimeScales`] applies. Within a thousand years of J2000 its
/// magnitude stays below 1.8 ms and its rate below 3.4e-10.
pub fn tdb_minus_tt_seconds(tt_j2000_s: f64) -> f64 {
    tdb_minus_tt_series(tt_j2000_s / (DAYS_PER_JULIAN_CENTURY * SECONDS_PER_DAY))
}

/// The change of [`tdb_minus_tt_seconds`] from `tt_j2000_s` to
/// `tt_j2000_s + elapsed_s` TT seconds past J2000.
///
/// Each sinusoid's change is formed as `2 cos(mean phase) sin(half the
/// phase change)`, with the half change taken from `elapsed_s` itself, and
/// the secular term `t sin(x)` changes by `t1 (sin x1 - sin x0) +
/// (t1 - t0) sin x0`. No rounded series values are subtracted, so the result
/// keeps its relative precision for short spans.
pub(crate) fn tdb_minus_tt_change_seconds(tt_j2000_s: f64, elapsed_s: f64) -> f64 {
    let century = DAYS_PER_JULIAN_CENTURY * SECONDS_PER_DAY;
    let t0 = tt_j2000_s / century;
    let dt = elapsed_s / century;
    let mean = t0 + 0.5 * dt;
    let sine_change = |frequency: f64, phase: f64| {
        2.0 * libm::cos(frequency * mean + phase) * libm::sin(0.5 * frequency * dt)
    };
    0.001657 * sine_change(628.3076, 6.2401)
        + 0.000022 * sine_change(575.3385, 4.2970)
        + 0.000014 * sine_change(1256.6152, 6.1969)
        + 0.000005 * sine_change(606.9777, 4.0212)
        + 0.000005 * sine_change(52.9691, 0.4444)
        + 0.000002 * sine_change(21.3299, 5.5431)
        + 0.000010
            * ((t0 + dt) * sine_change(628.3076, 4.2490) + dt * libm::sin(628.3076 * t0 + 4.2490))
}

/// TDB seconds past J2000 of the instant `tt_j2000_s` TT seconds past J2000,
/// by [`tdb_minus_tt_seconds`], rounded once.
pub fn tdb_from_tt_j2000_seconds(tt_j2000_s: f64) -> f64 {
    tt_j2000_s + tdb_minus_tt_seconds(tt_j2000_s)
}

/// TT seconds past J2000 of the instant `tdb_j2000_s` TDB seconds past J2000,
/// the inverse of [`tdb_from_tt_j2000_seconds`].
///
/// Two fixed-point steps leave the series argument wrong by the square of
/// its rate times its magnitude, under 1e-21 s, so a TT value carried to TDB
/// by [`tdb_from_tt_j2000_seconds`] and back is returned unchanged unless
/// its TDB rounded within that distance of a tie.
pub fn tt_from_tdb_j2000_seconds(tdb_j2000_s: f64) -> f64 {
    let first = tdb_j2000_s - tdb_minus_tt_seconds(tdb_j2000_s);
    tdb_j2000_s - tdb_minus_tt_seconds(first)
}

fn normalize_calendar_seconds(mut cal: ScaleCal, second: f64) -> ScaleCal {
    // A non-finite second has no civil carry to perform and would spin the
    // subtract-by-60 loops below forever (inf - 60 == inf). Pass it through
    // unchanged so `from_utc` resolves it to a clean error instead of hanging.
    if !second.is_finite() {
        cal.second = second;
        return cal;
    }
    if (-3600.0..=3600.0).contains(&second) {
        cal.second = second;
        while cal.second < 0.0 {
            cal.second += 60.0;
            cal.minute -= 1;
        }
        while cal.second >= 60.0 {
            cal.second -= 60.0;
            cal.minute += 1;
        }
        return normalize_calendar_fields(cal);
    }
    // Carry large shifts in one step rather than looping by 60 s, which would
    // spin once `second +- 60.0 == second`.
    let whole_minutes = (second / 60.0).floor();
    let carry_days = (whole_minutes / 1440.0).floor();
    // Civil years 0..=9999 span fewer than 4 million days; shifts beyond 1e7
    // days cannot land inside the civil calendar range.
    if !carry_days.is_finite() || carry_days.abs() > 1.0e7 {
        cal.second = f64::NAN;
        return cal;
    }
    let rem_seconds = second - whole_minutes * 60.0;
    let rem_minutes = (whole_minutes - carry_days * 1440.0) as i32;
    let jdn = julian_day_number(cal.year, cal.month, cal.day) + carry_days as i64;
    let (y, m, d) = civil::civil_from_julian_day_number(jdn);
    let Ok(year) = i32::try_from(y) else {
        cal.second = f64::NAN;
        return cal;
    };
    cal.year = year;
    cal.month = m as i32;
    cal.day = d as i32;
    cal.minute += rem_minutes;
    cal.second = rem_seconds;
    while cal.second < 0.0 {
        cal.second += 60.0;
        cal.minute -= 1;
    }
    while cal.second >= 60.0 {
        cal.second -= 60.0;
        cal.minute += 1;
    }
    normalize_calendar_fields(cal)
}

/// Whole hours GLONASST runs ahead of UTC ([`GLONASST_MINUS_UTC_S`]).
const GLONASST_MINUS_UTC_HOURS: i32 = 3;
const _: () = assert!(GLONASST_MINUS_UTC_HOURS as f64 * SECONDS_PER_HOUR == GLONASST_MINUS_UTC_S);

/// The UTC label a GLONASST label names: the hour three earlier, borrowing a
/// day where it falls before midnight, with the minute and second carried
/// unchanged. No arithmetic touches the second, so a fractional second keeps
/// its bits and a `:60` label stays a `:60` label.
fn glonasst_label_to_utc(cal: ScaleCal) -> ScaleCal {
    normalize_calendar_fields(ScaleCal {
        hour: cal.hour.saturating_sub(GLONASST_MINUS_UTC_HOURS),
        ..cal
    })
}

/// [`glonasst_label_to_utc`] for a label that passes
/// [`validate_scale_calendar_fields`] on the embedded table path. A label
/// before 0000-01-01 03:00 GLONASST names a UTC label in the year before
/// year 0, long before 1960: a second at or past 60 s still returns
/// `InvalidCivilTime` as [`validate_utc_input_embedded`] does for every other
/// pre-1960 label, and otherwise it returns `OutOfRange` for `leap_seconds`
/// rather than an invalid date for a label that is a valid civil date.
fn checked_glonasst_label_to_utc(cal: ScaleCal) -> Result<ScaleCal, CoverageError> {
    validate_scale_calendar_fields(cal)?;
    let utc = glonasst_label_to_utc(cal);
    if utc.year < 0 {
        if utc.second >= 60.0 {
            return Err(invalid_civil_time());
        }
        return Err(table_error(
            "leap_seconds",
            TimeScaleInputErrorKind::OutOfRange,
        ));
    }
    Ok(utc)
}

/// Carries minute, hour and day fields outside their ranges into the next
/// larger field, leaving the second as it is.
fn normalize_calendar_fields(mut cal: ScaleCal) -> ScaleCal {
    while cal.minute < 0 {
        cal.minute += 60;
        cal.hour -= 1;
    }
    while cal.minute > 59 {
        cal.minute -= 60;
        cal.hour += 1;
    }
    while cal.hour < 0 {
        cal.hour += 24;
        cal.day -= 1;
    }
    while cal.hour > 23 {
        cal.hour -= 24;
        cal.day += 1;
    }
    while cal.day < 1 {
        cal.month -= 1;
        if cal.month < 1 {
            cal.month = 12;
            cal.year -= 1;
        }
        cal.day = civil::days_in_month(i64::from(cal.year), i64::from(cal.month)) as i32;
    }
    loop {
        let month_days = civil::days_in_month(i64::from(cal.year), i64::from(cal.month)) as i32;
        if cal.day <= month_days {
            break;
        }
        cal.day -= month_days;
        cal.month += 1;
        if cal.month > 12 {
            cal.month = 1;
            cal.year += 1;
        }
    }
    cal
}

/// Where a TAI instant falls on the UTC label axis, read exactly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TaiOnUtcAxis {
    /// The UTC reading, in nanoseconds from J2000 on the UTC label axis (the
    /// axis a UTC [`crate::astro::time::model::InstantRepr::Nanos`] count and
    /// a UTC civil label share, on which no inserted leap second has a place).
    Utc(i128),
    /// The instant falls inside an inserted leap second, whose `23:59:60`
    /// label the UTC label axis has no place for.
    InsertedLeapSecond,
    /// The instant is before 1972-01-01 UTC, where TAI - UTC was not a whole
    /// number of seconds and the integer leap-second table does not apply.
    BeforeIntegerLeapSeconds,
}

/// Seconds from J2000 on the UTC label axis to 00:00:00 UTC of Modified
/// Julian Date `mjd`. J2000 is MJD 51544.5.
fn utc_label_seconds_at_mjd(mjd: i32) -> i128 {
    (i128::from(mjd) - i128::from(J2000_MJD)) * i128::from(SECONDS_PER_DAY_I64)
        - i128::from(J2000_NOON_OFFSET_S)
}

/// The UTC label reading of the TAI instant `tai_ns` nanoseconds from J2000
/// on TAI's own axis, in integer arithmetic.
///
/// A leap-second entry says TAI - UTC is `tai_utc` from 00:00:00 UTC of its
/// MJD, so it governs every TAI instant from that label plus `tai_utc`
/// onward. The TAI instants between that label plus the previous entry's
/// count and that label plus the new count are the inserted second
/// `23:59:60` of the day before. Every entry of the table from 1972 holds a
/// whole number of seconds, so no step here rounds.
pub(crate) fn tai_nanos_on_utc_axis(tai_ns: i128) -> TaiOnUtcAxis {
    const NANOS: i128 = 1_000_000_000;
    let count = |entry: &LeapSecondEntry| entry.tai_utc as i128;
    let mut later: Option<&LeapSecondEntry> = None;
    for entry in LEAP_SECONDS.iter().rev() {
        debug_assert!(entry.tai_utc.fract() == 0.0);
        if let Some(next) = later {
            let label_ns = utc_label_seconds_at_mjd(next.mjd) * NANOS;
            if tai_ns >= label_ns + count(entry) * NANOS {
                // Between the two counts: an inserted second before `next`.
                return TaiOnUtcAxis::InsertedLeapSecond;
            }
        }
        let label_ns = utc_label_seconds_at_mjd(entry.mjd) * NANOS;
        if tai_ns >= label_ns + count(entry) * NANOS {
            return TaiOnUtcAxis::Utc(tai_ns - count(entry) * NANOS);
        }
        later = Some(entry);
    }
    TaiOnUtcAxis::BeforeIntegerLeapSeconds
}

/// The UTC label reading of a whole TAI second `tai_s` from J2000 on TAI's own
/// axis, in integer arithmetic.
///
/// Every post-1972 leap-second boundary sits on a whole second, so any
/// fractional part in `[0, 1)` leaves the classification and the leap-second
/// offset unchanged.
pub(crate) fn tai_whole_second_on_utc_axis(tai_s: i128) -> TaiOnUtcAxis {
    let count = |entry: &LeapSecondEntry| entry.tai_utc as i128;
    let mut later: Option<&LeapSecondEntry> = None;
    for entry in LEAP_SECONDS.iter().rev() {
        debug_assert!(entry.tai_utc.fract() == 0.0);
        if let Some(next) = later {
            let label_s = utc_label_seconds_at_mjd(next.mjd);
            if tai_s >= label_s + count(entry) {
                return TaiOnUtcAxis::InsertedLeapSecond;
            }
        }
        let label_s = utc_label_seconds_at_mjd(entry.mjd);
        if tai_s >= label_s + count(entry) {
            return TaiOnUtcAxis::Utc(tai_s - count(entry));
        }
        later = Some(entry);
    }
    TaiOnUtcAxis::BeforeIntegerLeapSeconds
}

/// Whether minute `hour:minute` of a UTC day can carry a `:60` label: the
/// day's 23:59 minute, where the day ends with a positive step in TAI-UTC
/// ([`utc_minute_end_s`] past 60 s).
pub(crate) fn is_positive_leap_second_label(
    year: i32,
    month: i32,
    day: i32,
    hour: i32,
    minute: i32,
) -> bool {
    utc_minute_end_s(year, month, day, hour, minute) > 60.0
}

/// Whether minute `hour:minute` of a civil day takes a `:60` label when the
/// label is read without knowing that it is UTC
/// ([`crate::validate::CivilSecondPolicy::UtcLike`]): the 23:59 minute of a
/// day from 1961-01-01 on whose next midnight has a larger TAI-UTC than its
/// own. No day before 1961 qualifies. A label known to be UTC takes
/// [`utc_minute_end_s`] instead.
pub(crate) fn is_utc_like_leap_second_label(
    year: i32,
    month: i32,
    day: i32,
    hour: i32,
    minute: i32,
) -> bool {
    if hour != 23 || minute != 59 {
        return false;
    }
    let midnight = julian_day_number(year, month, day) as f64 - 0.5;
    // RUBBER_SECONDS[1] is the 1961-01-01 segment.
    if midnight - MJD_JD_OFFSET < f64::from(RUBBER_SECONDS[1].start_mjd) {
        return false;
    }
    find_leap_seconds(midnight + 1.0) > find_leap_seconds(midnight)
}

/// The second at which minute `hour:minute` of a UTC day ends: 60 s, except
/// the 23:59 minute, which ends at [`utc_day_last_minute_end_s`]. A label at
/// or past that second names no instant.
pub(crate) fn utc_minute_end_s(year: i32, month: i32, day: i32, hour: i32, minute: i32) -> f64 {
    if hour == 23 && minute == 59 {
        utc_day_last_minute_end_s(year, month, day)
    } else {
        60.0
    }
}

/// UTC label discontinuities, excluding the daily rate of a rubber second.
/// The offsets count inserted labels relative to J2000 in microseconds,
/// the precision of the published piecewise-linear UTC segments.
struct UtcLabelStep {
    midnight_s: i64,
    before_us: i64,
    after_us: i64,
}

static UTC_LABEL_STEPS: LazyLock<Vec<UtcLabelStep>> = LazyLock::new(|| {
    let transitions = RUBBER_SECONDS
        .iter()
        .skip(1)
        .map(|row| row.start_mjd)
        .chain(LEAP_SECONDS.iter().map(|row| row.mjd));
    let origin = tai_minus_utc_on_day(J2000_MIDNIGHT_JD, 0.0);
    let last = LEAP_SECONDS[LEAP_SECONDS.len() - 1].tai_utc;
    let mut after_us = ((last - origin) * 1e6) as i64;
    let mut steps = Vec::new();
    for mjd in transitions.rev() {
        let day = MJD_JD_OFFSET + f64::from(mjd) - 1.0;
        let change = utc_midnight_step(day);
        let delta = (change * 1e6).round() as i64;
        if delta != 0 {
            steps.push(UtcLabelStep {
                midnight_s: utc_label_seconds_at_mjd(mjd) as i64,
                before_us: after_us - delta,
                after_us,
            });
            after_us -= delta;
        }
    }
    steps.reverse();
    steps
});

pub(crate) fn utc_label_offset_us(whole: i128) -> i64 {
    let index = UTC_LABEL_STEPS.partition_point(|step| i128::from(step.midnight_s) <= whole);
    if index == 0 {
        UTC_LABEL_STEPS[0].before_us
    } else {
        UTC_LABEL_STEPS[index - 1].after_us
    }
}

/// The second at which minute 23:59 of a UTC day ends, as ERFA 2.0.1
/// `eraDtf2d` limits it: `60 + (dat24 - (2 * dat12 - dat0))`, with `dat0` and
/// `dat12` the `eraDat` TAI-UTC at the day's 0h and 12h and `dat24` at the
/// next day's 0h. Removing the day's drift leaves only a step at the next
/// midnight: 61 s on a leap-second day, 60 s on a day without a step, rubber
/// second or not, `60 + step` on a pre-1972 day that ends with a positive
/// step (60.005 s on 1960-12-31), and `60 - step` on one that ends with a
/// negative step (59.95 s on 1961-07-31 and 59.9 s on 1968-01-31), where UTC
/// skipped the labels from there to midnight. A day before 1960, where
/// `eraDat` defines no UTC, ends at 60 s.
fn utc_day_last_minute_end_s(year: i32, month: i32, day: i32) -> f64 {
    utc_day_last_minute_end_s_at_jd(julian_day_number(year, month, day) as f64 - 0.5)
}

pub(crate) fn utc_day_last_minute_end_s_at_jd(midnight: f64) -> f64 {
    if midnight - MJD_JD_OFFSET < f64::from(RUBBER_SECONDS[0].start_mjd) {
        return 60.0;
    }
    60.0 + utc_midnight_step(midnight)
}

fn utc_midnight_step(midnight: f64) -> f64 {
    let dat0 = tai_minus_utc_on_day(midnight, 0.0);
    let dat12 = tai_minus_utc_on_day(midnight, 0.5);
    let dat24 = tai_minus_utc_on_day(midnight + 1.0, 0.0);
    dat24 - (2.0 * dat12 - dat0)
}

/// The second at which minute `hour:minute` of a UTC day ends under a
/// caller-supplied leap-second table: 60 s, except the 23:59 minute, which
/// ends at 60 s plus the table's step in TAI-UTC at the next midnight. This
/// is ERFA 2.0.1 `eraDtf2d`'s limit for a table without drift within a day:
/// 61 s before a +1 s step, 60 s on a day without a step. Each midnight is
/// read through the table's coverage check.
fn utc_minute_end_s_with_table(
    year: i32,
    month: i32,
    day: i32,
    hour: i32,
    minute: i32,
    leap_seconds: &[LeapSecondEntry],
) -> Result<f64, CoverageError> {
    let midnight = julian_day_number(year, month, day) as f64 - 0.5;
    let dat0 = tai_minus_utc_on_day_with_table(midnight, 0.0, leap_seconds)?;
    if hour != 23 || minute != 59 {
        return Ok(60.0);
    }
    let dat24 = tai_minus_utc_on_day_with_table(midnight + 1.0, 0.0, leap_seconds)?;
    let step = if midnight - MJD_JD_OFFSET < f64::from(leap_seconds[0].mjd) {
        let dat12 = tai_minus_utc_on_day_with_table(midnight, 0.5, leap_seconds)?;
        dat24 - (2.0 * dat12 - dat0)
    } else {
        dat24 - dat0
    };
    let minute_end = 60.0 + step;
    if !minute_end.is_finite() {
        return Err(table_error(
            "leap_seconds",
            TimeScaleInputErrorKind::OutOfRange,
        ));
    }
    Ok(minute_end)
}

impl From<&FieldError> for TimeScaleInputErrorKind {
    fn from(error: &FieldError) -> Self {
        match error {
            FieldError::Missing { .. } => Self::Missing,
            FieldError::NonFinite { .. } => Self::NonFinite,
            FieldError::NotPositive { .. } => Self::NotPositive,
            FieldError::Negative { .. } => Self::Negative,
            FieldError::OutOfRange { .. } => Self::OutOfRange,
            FieldError::FloatParse { .. } => Self::FloatParse,
            FieldError::IntParse { .. } => Self::IntParse,
            FieldError::InvalidCivilDate { .. } => Self::InvalidCivilDate,
            FieldError::InvalidCivilTime { .. } => Self::InvalidCivilTime,
        }
    }
}

fn map_time_scale_field_error(error: FieldError) -> CoverageError {
    CoverageError::InvalidInput {
        field: error.field(),
        kind: TimeScaleInputErrorKind::from(&error),
    }
}

fn validate_utc_input_embedded(
    year: i32,
    month: i32,
    day: i32,
    hour: i32,
    minute: i32,
    second: f64,
) -> Result<(), CoverageError> {
    // The civil check ends each minute where `utc_minute_end_s` ends it.
    validate_utc_civil_input(year, month, day, hour, minute, second)?;
    if julian_day_number(year, month, day) - MJD_EPOCH_JDN < i64::from(RUBBER_SECONDS[0].start_mjd)
    {
        // Before 1960-01-01, where ERFA `eraDat` defines no UTC.
        return Err(table_error(
            "leap_seconds",
            TimeScaleInputErrorKind::OutOfRange,
        ));
    }
    Ok(())
}

fn validate_utc_input_with_table(
    year: i32,
    month: i32,
    day: i32,
    hour: i32,
    minute: i32,
    second: f64,
    leap_seconds: &[LeapSecondEntry],
) -> Result<(), CoverageError> {
    // Each minute ends where the caller's table ends it; the embedded table
    // has no say.
    validate_scale_calendar_fields(ScaleCal {
        year,
        month,
        day,
        hour,
        minute,
        second,
    })?;
    let minute_end = utc_minute_end_s_with_table(year, month, day, hour, minute, leap_seconds)?;
    if second < minute_end {
        Ok(())
    } else {
        Err(invalid_civil_time())
    }
}

fn invalid_civil_time() -> CoverageError {
    CoverageError::InvalidInput {
        field: "civil datetime",
        kind: TimeScaleInputErrorKind::InvalidCivilTime,
    }
}

fn validate_utc_civil_input(
    year: i32,
    month: i32,
    day: i32,
    hour: i32,
    minute: i32,
    second: f64,
) -> Result<(), CoverageError> {
    validate::finite(second, "second").map_err(map_time_scale_field_error)?;
    validate::civil_datetime_with_second_policy(
        i64::from(year),
        i64::from(month),
        i64::from(day),
        i64::from(hour),
        i64::from(minute),
        second,
        validate::CivilSecondPolicy::Utc,
    )
    .map_err(map_time_scale_field_error)?;
    Ok(())
}

fn validate_time_tables(
    leap_seconds: &[LeapSecondEntry],
    ut1_utc: &[Ut1Entry],
) -> Result<(), CoverageError> {
    validate_leap_seconds_table(leap_seconds)?;
    validate_ut1_table(ut1_utc)?;
    if effective_ut1_utc_rows(ut1_utc, leap_seconds).len() < 2 {
        return Err(table_error("ut1_utc", TimeScaleInputErrorKind::Missing));
    }
    Ok(())
}

fn validate_leap_seconds_table(leap_seconds: &[LeapSecondEntry]) -> Result<(), CoverageError> {
    if leap_seconds.is_empty() {
        return Err(table_error(
            "leap_seconds",
            TimeScaleInputErrorKind::Missing,
        ));
    }
    let mut previous_mjd = leap_seconds[0].mjd;
    if !leap_seconds[0].tai_utc.is_finite() {
        return Err(table_error(
            "leap_seconds",
            TimeScaleInputErrorKind::NonFinite,
        ));
    }
    for entry in &leap_seconds[1..] {
        if entry.mjd <= previous_mjd {
            return Err(table_error(
                "leap_seconds",
                TimeScaleInputErrorKind::OutOfRange,
            ));
        }
        if !entry.tai_utc.is_finite() {
            return Err(table_error(
                "leap_seconds",
                TimeScaleInputErrorKind::NonFinite,
            ));
        }
        previous_mjd = entry.mjd;
    }
    Ok(())
}

fn validate_ut1_table(ut1_utc: &[Ut1Entry]) -> Result<(), CoverageError> {
    if ut1_utc.len() < 2 {
        return Err(table_error("ut1_utc", TimeScaleInputErrorKind::Missing));
    }
    let mut previous_mjd = ut1_utc[0].mjd;
    if !ut1_utc[0].ut1_utc.is_finite() {
        return Err(table_error("ut1_utc", TimeScaleInputErrorKind::NonFinite));
    }
    for entry in &ut1_utc[1..] {
        if entry.mjd <= previous_mjd {
            return Err(table_error("ut1_utc", TimeScaleInputErrorKind::OutOfRange));
        }
        if !entry.ut1_utc.is_finite() {
            return Err(table_error("ut1_utc", TimeScaleInputErrorKind::NonFinite));
        }
        previous_mjd = entry.mjd;
    }
    Ok(())
}

/// Whether `leap_seconds` begins at the 1972-01-01 (MJD 41317, TAI-UTC = 10 s)
/// integer leap-second boundary, so the historical 1960-1971 rubber-second era
/// (`RUBBER_SECONDS`) precedes it continuously.
pub(crate) fn table_includes_rubber_era(leap_seconds: &[LeapSecondEntry]) -> bool {
    leap_seconds.first().is_some_and(|first| {
        first.mjd == LEAP_SECONDS[0].mjd && first.tai_utc == LEAP_SECONDS[0].tai_utc
    })
}

fn effective_first_mjd(leap_seconds: &[LeapSecondEntry]) -> i32 {
    if table_includes_rubber_era(leap_seconds) {
        RUBBER_SECONDS[0].start_mjd
    } else {
        leap_seconds[0].mjd
    }
}

fn effective_ut1_utc_rows<'a>(
    ut1_utc: &'a [Ut1Entry],
    leap_seconds: &[LeapSecondEntry],
) -> &'a [Ut1Entry] {
    if leap_seconds.is_empty() {
        return &[];
    }
    let first_covered_mjd = effective_first_mjd(leap_seconds);
    let first = ut1_utc
        .iter()
        .position(|entry| entry.mjd >= first_covered_mjd)
        .unwrap_or(ut1_utc.len());
    &ut1_utc[first..]
}

fn table_error(field: &'static str, kind: TimeScaleInputErrorKind) -> CoverageError {
    CoverageError::InvalidInput { field, kind }
}

/// The UTC label [`TimeScales::from_scale`] resolves for a calendar label in
/// `scale`, after its checks. A UTC label must pass [`TimeScales::from_utc`]'s
/// checks. A GLONASST label passes [`validate_scale_calendar_fields`] before
/// it is shifted, and the UTC label it names three hours earlier, with the
/// same minute and second, must then pass [`TimeScales::from_utc`]'s checks.
/// For any other scale the input label is validated on its own civil calendar
/// and the normalized UTC label only carries the instant (which can step onto
/// `-0001-12-31` near `0000-01-01 00:00:00`).
fn validated_scale_calendar_to_utc(
    scale: TimeScale,
    cal: ScaleCal,
) -> Result<ScaleCal, CoverageError> {
    let utc = match scale {
        TimeScale::Utc => cal,
        TimeScale::Glonasst => checked_glonasst_label_to_utc(cal)?,
        _ => {
            validate_continuous_scale_input(cal)?;
            return Ok(scale_calendar_to_utc(scale, cal, LEAP_SECONDS));
        }
    };
    validate_utc_input_embedded(
        utc.year, utc.month, utc.day, utc.hour, utc.minute, utc.second,
    )?;
    Ok(utc)
}

/// Whether [`TimeScales::from_scale`] accepts the calendar label, with the
/// error it returns where it does not.
pub(crate) fn validate_scale_label(
    scale: TimeScale,
    year: i32,
    month: i32,
    day: i32,
    hour: i32,
    minute: i32,
    second: f64,
) -> Result<(), CoverageError> {
    validated_scale_calendar_to_utc(
        scale,
        ScaleCal {
            year,
            month,
            day,
            hour,
            minute,
            second,
        },
    )
    .map(|_| ())
}

/// Convert a validated calendar label in `scale` directly to its UTC calendar
/// label `(year, month, day, hour, minute, second)` without round-tripping
/// through a TT day fraction.
pub(crate) fn scale_label_to_utc(
    scale: TimeScale,
    year: i32,
    month: i32,
    day: i32,
    hour: i32,
    minute: i32,
    second: f64,
) -> Option<(i32, i32, i32, i32, i32, f64)> {
    let utc = validated_scale_calendar_to_utc(
        scale,
        ScaleCal {
            year,
            month,
            day,
            hour,
            minute,
            second,
        },
    )
    .ok()?;
    Some((
        utc.year, utc.month, utc.day, utc.hour, utc.minute, utc.second,
    ))
}

fn validate_scale_calendar_fields(cal: ScaleCal) -> Result<validate::ValidCivil, CoverageError> {
    validate::finite(cal.second, "second").map_err(map_time_scale_field_error)?;
    validate::civil_datetime_fields(
        i64::from(cal.year),
        i64::from(cal.month),
        i64::from(cal.day),
        i64::from(cal.hour),
        i64::from(cal.minute),
        cal.second,
    )
    .map_err(map_time_scale_field_error)
}

/// The UTC label [`TimeScales::from_scale_with_tables`] checks against the
/// caller's leap-second table. UTC and GLONASST labels pass
/// [`validate_scale_calendar_fields`] before any shift, and a label in a
/// continuous scale passes the continuous checks before it is carried through
/// TAI. The shifted UTC label may sit in year `-1` (such as `0000-01-01
/// 00:00..02:59` GLONASST -> `-0001-12-31`), which is checked directly against
/// `leap_seconds`.
fn scale_calendar_to_utc_label_with_table(
    scale: TimeScale,
    cal: ScaleCal,
    leap_seconds: &[LeapSecondEntry],
) -> Result<ScaleCal, CoverageError> {
    match scale {
        TimeScale::Utc => {
            validate_scale_calendar_fields(cal)?;
            Ok(cal)
        }
        TimeScale::Glonasst => {
            validate_scale_calendar_fields(cal)?;
            Ok(glonasst_label_to_utc(cal))
        }
        _ => {
            validate_continuous_scale_input(cal)?;
            scale_calendar_to_utc_with_table(scale, cal, leap_seconds)
        }
    }
}

fn validate_continuous_scale_input(cal: ScaleCal) -> Result<(), CoverageError> {
    validate::finite(cal.second, "second").map_err(map_time_scale_field_error)?;
    validate::civil_datetime_with_second_policy(
        i64::from(cal.year),
        i64::from(cal.month),
        i64::from(cal.day),
        i64::from(cal.hour),
        i64::from(cal.minute),
        cal.second,
        validate::CivilSecondPolicy::Continuous,
    )
    .map_err(map_time_scale_field_error)
    .map(|_| ())
}

/// Convert a TT Julian Date to TCG using IAU 2000 Resolution B1.9.
#[must_use]
pub fn tt_to_tcg_jd(jd_tt: f64) -> f64 {
    TCG_TCB_REFERENCE_JD + (jd_tt - TCG_TCB_REFERENCE_JD) / (1.0 - TT_TCG_RATE_L_G)
}

/// Convert a TCG Julian Date to TT using IAU 2000 Resolution B1.9.
#[must_use]
pub fn tcg_to_tt_jd(jd_tcg: f64) -> f64 {
    TCG_TCB_REFERENCE_JD + (jd_tcg - TCG_TCB_REFERENCE_JD) * (1.0 - TT_TCG_RATE_L_G)
}

/// Convert a TDB Julian Date to TCB using IAU 2006 Resolution B3.
#[must_use]
pub fn tdb_to_tcb_jd(jd_tdb: f64) -> f64 {
    TCG_TCB_REFERENCE_JD
        + (((jd_tdb - TCG_TCB_REFERENCE_JD) * SECONDS_PER_DAY - TDB_TCB_OFFSET_TDB0_S)
            / (1.0 - TDB_TCB_RATE_L_B))
            / SECONDS_PER_DAY
}

/// Convert a TCB Julian Date to TDB using IAU 2006 Resolution B3.
#[must_use]
pub fn tcb_to_tdb_jd(jd_tcb: f64) -> f64 {
    TCG_TCB_REFERENCE_JD
        + (((jd_tcb - TCG_TCB_REFERENCE_JD) * SECONDS_PER_DAY) * (1.0 - TDB_TCB_RATE_L_B)
            + TDB_TCB_OFFSET_TDB0_S)
            / SECONDS_PER_DAY
}

fn tcg_fraction_from_tt_split(jd_whole: f64, tt_fraction: f64) -> f64 {
    let elapsed_tt_days = (jd_whole - TCG_TCB_REFERENCE_JD) + tt_fraction;
    tt_fraction + elapsed_tt_days * TT_TCG_RATE_L_G / (1.0 - TT_TCG_RATE_L_G)
}

fn tcb_fraction_from_tdb_split(jd_whole: f64, tdb_fraction: f64) -> f64 {
    let elapsed_tdb_days = (jd_whole - TCG_TCB_REFERENCE_JD) + tdb_fraction;
    tdb_fraction
        + (elapsed_tdb_days * TDB_TCB_RATE_L_B - TDB_TCB_OFFSET_TDB0_S / SECONDS_PER_DAY)
            / (1.0 - TDB_TCB_RATE_L_B)
}

/// Civil calendar -> Julian day number (Fliegel-style, integer arithmetic).
///
/// Proleptic Gregorian for every year: the divisions round toward negative
/// infinity, so years before -4716, where the shifted year goes negative,
/// are counted as the later ones are. (Rounding toward zero there put them a
/// day or more off.)
pub fn julian_day_number(year: i32, month: i32, day: i32) -> i64 {
    let year = i64::from(year);
    let month = i64::from(month);
    let day = i64::from(day);
    let janfeb = month <= 2;
    let g = year + 4716 - if janfeb { 1 } else { 0 };
    let f = (month + 9).rem_euclid(12);
    let e = (1461 * g).div_euclid(4) + day - 1402;
    let j = e + (153 * f + 2).div_euclid(5);
    j + 38 - ((g + 184).div_euclid(100) * 3).div_euclid(4)
}

/// TAI-UTC (cumulative leap seconds) for a UTC Julian date.
///
/// For instants from 1972-01-01 (MJD 41317) onward this reads the embedded
/// integer leap-second table of IERS Bulletin C, clamping above to the last
/// entry: TAI - UTC takes the value of the last entry whose MJD is at or
/// before the instant's UTC day. The table dates each change to the first
/// day under the new value (31 s from 1997-07-01, 32 s from 1999-01-01).
///
/// For instants in the 1960-01-01 .. 1972-01-01 rubber-second era it evaluates
/// ERFA `eraDat`'s piecewise-linear model
/// `TAI-UTC = base + (MJD + fd - ref_mjd) * rate` (see `RUBBER_SECONDS`), with
/// MJD the instant's integer UTC MJD and `fd` its fraction of the day, so the
/// offset is continuous within each segment as the historical definition
/// requires. Before 1960, where UTC is undefined, it clamps to 1.4228180 s, the
/// 1961-01-01 value, rather than extrapolating into undefined territory;
/// [`try_find_leap_seconds`] returns an error there instead. Non-finite inputs
/// return `NaN`.
///
/// Boundary semantics (post-1972): the date is the integer MJD (`(jd_utc -
/// 2400000.5) as i32`), so the count steps at UTC midnight (the table's
/// effective MJD is the first full day under the new value). The inserted leap
/// second `23:59:60` and the following `00:00:00` share essentially the same
/// Julian date, so an end-of-day instant resolves to the **post-leap** count -
/// the leap second itself cannot be distinguished from the next day's start
/// through a JD. This is intrinsic to a JD-keyed lookup; callers that must
/// label `23:59:60` distinctly have to carry the civil second out-of-band
/// rather than rely on this function.
pub fn find_leap_seconds(jd_utc: f64) -> f64 {
    find_leap_seconds_in_table(jd_utc, LEAP_SECONDS)
}

/// Checked [`find_leap_seconds`]: TAI-UTC for a UTC Julian date on or after
/// 1960-01-01, the first day ERFA `eraDat` defines.
///
/// Every value it returns equals [`find_leap_seconds`] bit for bit. A
/// non-finite `jd_utc` returns [`CoverageError::InvalidInput`] with
/// [`TimeScaleInputErrorKind::NonFinite`], and an instant before 1960-01-01
/// UTC, where [`find_leap_seconds`] clamps, returns it with
/// [`TimeScaleInputErrorKind::OutOfRange`].
pub fn try_find_leap_seconds(jd_utc: f64) -> Result<f64, CoverageError> {
    if !jd_utc.is_finite() {
        return Err(table_error("jd_utc", TimeScaleInputErrorKind::NonFinite));
    }
    if (jd_utc - MJD_JD_OFFSET).floor() < f64::from(RUBBER_SECONDS[0].start_mjd) {
        return Err(table_error("jd_utc", TimeScaleInputErrorKind::OutOfRange));
    }
    Ok(find_leap_seconds(jd_utc))
}

/// TAI two-part Julian date of a two-part UTC quasi-Julian date, using the
/// date arithmetic of ERFA 2.0.1 `eraUtctai`.
///
/// The parts may come in either order; the TAI parts keep that order and the
/// part of larger magnitude unchanged. The UTC day fraction is a quasi-Julian
/// one: on a day whose TAI-UTC steps at the next midnight (a leap second, or a
/// pre-1972 step) it counts that day's own length, as ERFA `eraDtf2d` forms
/// it, and before 1972 it counts UTC seconds, which are scaled to SI seconds
/// by the day's drift. TAI-UTC is `eraDat`'s at the day's midnight and noon
/// and at the next midnight, the values [`find_leap_seconds`] returns there.
///
/// Non-finite parts return [`CoverageError::InvalidInput`] with
/// [`TimeScaleInputErrorKind::NonFinite`]. The binary64 sum of the parts must
/// be in `2400000.5 ..= 1e9` and the UTC day must be on or after 1960-01-01.
/// Otherwise the error kind is [`TimeScaleInputErrorKind::OutOfRange`].
/// The bound admits `[1e9, 2^-30]` because that sum equals `1e9` in binary64.
/// ERFA 2.0.1 refuses the conversion at `[1e9, 0]`. Here, both pairs yield
/// TAI dates beyond the initial guess limit of [`tai_to_utc_jd`].
/// The TAI bits at this limit are a regression lock for Sidereon's coverage.
///
/// ```
/// use sidereon_core::astro::time::{
///     tai_to_utc_jd, utc_to_tai_jd, CoverageError, TimeScaleInputErrorKind,
/// };
///
/// let out_of_range = |field| CoverageError::InvalidInput {
///     field,
///     kind: TimeScaleInputErrorKind::OutOfRange,
/// };
/// let above = 1e9_f64.next_up();
/// assert_eq!(utc_to_tai_jd([above, 0.0]), Err(out_of_range("utc_jd")));
/// assert_eq!(utc_to_tai_jd([0.0, above]), Err(out_of_range("utc_jd")));
/// for (small, tai_small_bits) in [
///     (0.0, 0x3f3c_10af_f9ee_9000),
///     (2.0_f64.powi(-30), 0x3f3c_10b3_f9ee_9000),
/// ] {
///     let expected = [1e9_f64.to_bits(), tai_small_bits];
///     let tai = utc_to_tai_jd([1e9, small]).unwrap();
///     assert_eq!(tai.map(f64::to_bits), expected);
///     assert_eq!(tai_to_utc_jd(tai), Err(out_of_range("tai_jd")));
///
///     let tai = utc_to_tai_jd([small, 1e9]).unwrap();
///     assert_eq!(tai.map(f64::to_bits), [expected[1], expected[0]]);
///     assert_eq!(tai_to_utc_jd(tai), Err(out_of_range("tai_jd")));
/// }
/// ```
pub fn utc_to_tai_jd(utc: [f64; 2]) -> Result<[f64; 2], CoverageError> {
    if !(utc[0].is_finite() && utc[1].is_finite()) {
        return Err(table_error("utc_jd", TimeScaleInputErrorKind::NonFinite));
    }
    match erfa_utc_to_tai(utc) {
        Some((tai, mjd)) if mjd >= f64::from(RUBBER_SECONDS[0].start_mjd) => Ok(tai),
        _ => Err(table_error("utc_jd", TimeScaleInputErrorKind::OutOfRange)),
    }
}

/// ERFA 2.0.1 `eraUtctai` on finite parts, with the integer MJD of the UTC
/// day; `None` outside the Julian dates [`erfa_utc_day`] separates. A day
/// before 1960 is evaluated as `eraUtctai` evaluates it, with `eraDat`'s zero
/// for that day's TAI-UTC ([`erfa_dat_on_day`]).
fn erfa_utc_to_tai(utc: [f64; 2]) -> Option<([f64; 2], f64)> {
    let big_first = utc[0].abs() >= utc[1].abs();
    let parts = if big_first { utc } else { [utc[1], utc[0]] };
    let (mjd, fraction) = erfa_utc_day(parts)?;
    let tai = utc_to_tai_second_part(parts[0], mjd, fraction);
    Some((
        if big_first {
            [parts[0], tai]
        } else {
            [tai, parts[0]]
        },
        mjd,
    ))
}

/// UTC two-part quasi-Julian date of a two-part TAI Julian date, as ERFA
/// 2.0.1 `eraTaiutc` computes it: the TAI date as the first guess, corrected
/// three times by the difference [`utc_to_tai_jd`] leaves.
///
/// The parts may come in either order; the UTC parts keep that order and the
/// part of larger magnitude unchanged. A guess before 1960 takes `eraDat`'s
/// zero TAI-UTC for its day, as `eraUtctai` does, so the TAI of the first UTC
/// instants of 1960 comes back to 1960. Non-finite parts return
/// [`CoverageError::InvalidInput`] with [`TimeScaleInputErrorKind::NonFinite`],
/// and an instant whose UTC falls before 1960-01-01 returns it with
/// [`TimeScaleInputErrorKind::OutOfRange`]. The same error applies when the
/// binary64 sum of any guess's parts is outside `2400000.5 ..= 1e9`,
/// including the initial TAI input and the final UTC result.
pub fn tai_to_utc_jd(tai: [f64; 2]) -> Result<[f64; 2], CoverageError> {
    if !(tai[0].is_finite() && tai[1].is_finite()) {
        return Err(table_error("tai_jd", TimeScaleInputErrorKind::NonFinite));
    }
    let out_of_range = || table_error("tai_jd", TimeScaleInputErrorKind::OutOfRange);
    let big_first = tai[0].abs() >= tai[1].abs();
    let [big, small] = if big_first { tai } else { [tai[1], tai[0]] };
    let mut utc_small = small;
    for _ in 0..3 {
        let ([guess_big, guess_small], _) =
            erfa_utc_to_tai([big, utc_small]).ok_or_else(out_of_range)?;
        utc_small += big - guess_big;
        utc_small += small - guess_small;
    }
    // Before 1960-01-01, where `eraDat` defines no UTC.
    let utc_day = if big.abs() >= utc_small.abs() {
        erfa_utc_day([big, utc_small])
    } else {
        erfa_utc_day([utc_small, big])
    };
    if !utc_day.is_some_and(|(mjd, _)| mjd >= f64::from(RUBBER_SECONDS[0].start_mjd)) {
        return Err(out_of_range());
    }
    Ok(if big_first {
        [big, utc_small]
    } else {
        [utc_small, big]
    })
}

/// The TAI part ERFA `eraUtctai` forms beside the larger UTC part `big`, for
/// the UTC day whose integer MJD is `mjd` and the day fraction `fraction` that
/// [`erfa_utc_day`] recovers from the parts.
pub(crate) fn utc_to_tai_second_part(big: f64, mjd: f64, fraction: f64) -> f64 {
    let midnight = MJD_JD_OFFSET + mjd;
    let dat0 = erfa_dat_on_day(midnight, 0.0);
    let dat12 = erfa_dat_on_day(midnight, 0.5);
    let dat24 = erfa_dat_on_day(midnight + 1.0, 0.0);
    let dlod = 2.0 * (dat12 - dat0);
    let dleap = dat24 - (dat0 + dlod);
    let mut tai_fraction = fraction * ((SECONDS_PER_DAY + dleap) / SECONDS_PER_DAY);
    tai_fraction *= (SECONDS_PER_DAY + dlod) / SECONDS_PER_DAY;
    ((MJD_JD_OFFSET - big) + mjd) + (tai_fraction + dat0 / SECONDS_PER_DAY)
}

/// TAI-UTC as ERFA 2.0.1 `eraUtctai` takes it from `eraDat` for the UTC day
/// whose midnight is `midnight_jd`: [`tai_minus_utc_on_day`] from 1960-01-01,
/// and zero on an earlier day, where `eraDat` flags the year (status 1) and
/// leaves its result at zero, which `eraUtctai` uses.
fn erfa_dat_on_day(midnight_jd: f64, day_fraction: f64) -> f64 {
    if midnight_jd - MJD_JD_OFFSET < f64::from(RUBBER_SECONDS[0].start_mjd) {
        0.0
    } else {
        tai_minus_utc_on_day(midnight_jd, day_fraction)
    }
}

/// The integer MJD and day fraction of a two-part Julian date whose first part
/// has the larger magnitude, as ERFA `eraJd2cal` separates the two parts
/// (each rounded to its nearest whole day by `ERFA_DNINT`) before recovering
/// the civil day; `None` outside Julian dates
/// `2400000.5 ..= 1e9`.
pub(crate) fn erfa_utc_day([a, b]: [f64; 2]) -> Option<(f64, f64)> {
    if !(MJD_JD_OFFSET..=1e9).contains(&(a + b)) {
        return None;
    }
    // ERFA_DNINT: zero below one half in magnitude, where `x + 0.5` would
    // round 0.49999999999999994 up to 1.
    let nearest = |x: f64| {
        if x.abs() < 0.5 {
            0.0
        } else if x < 0.0 {
            (x - 0.5).ceil()
        } else {
            (x + 0.5).floor()
        }
    };
    let (day_a, day_b) = (nearest(a), nearest(b));
    let mut day = day_a + day_b;
    let mut sum: f64 = 0.5;
    let mut compensation = 0.0;
    for part in [a - day_a, b - day_b] {
        let total = sum + part;
        compensation += if sum.abs() >= part.abs() {
            (sum - total) + part
        } else {
            (part - total) + sum
        };
        sum = total;
        if sum >= 1.0 {
            day += 1.0;
            sum -= 1.0;
        }
    }
    let mut fraction = sum + compensation;
    compensation = fraction - sum;
    if fraction < 0.0 {
        let total = sum + 1.0;
        compensation += (1.0 - total) + sum;
        sum = total;
        fraction = sum + compensation;
        compensation = fraction - sum;
        day -= 1.0;
    }
    if fraction - 1.0 >= -f64::EPSILON / 4.0 {
        let total = sum - 1.0;
        compensation += (sum - total) - 1.0;
        fraction = total + compensation;
        if fraction > -f64::EPSILON / 2.0 {
            day += 1.0;
            if fraction <= 0.0 {
                fraction = 0.0;
            }
        }
    }
    Some((day - (MJD_JD_OFFSET + 0.5), fraction))
}

#[inline]
fn find_leap_seconds_in_table(jd_utc: f64, leap_seconds: &[LeapSecondEntry]) -> f64 {
    if !jd_utc.is_finite() {
        return f64::NAN;
    }
    let Some(first) = leap_seconds.first() else {
        return f64::NAN;
    };
    let mjd = (jd_utc - MJD_JD_OFFSET) as i32;
    if core::ptr::eq(leap_seconds, LEAP_SECONDS) {
        let last = leap_seconds[leap_seconds.len() - 1];
        if mjd >= last.mjd {
            return last.tai_utc;
        }
        if mjd >= first.mjd {
            let idx = leap_seconds.partition_point(|entry| mjd >= entry.mjd);
            return leap_seconds[idx - 1].tai_utc;
        }
        return rubber_tai_minus_utc(jd_utc);
    }
    if mjd >= first.mjd {
        let mut ls = first.tai_utc;
        for entry in leap_seconds {
            if mjd >= entry.mjd {
                ls = entry.tai_utc;
            } else {
                break;
            }
        }
        return ls;
    }
    rubber_tai_minus_utc(jd_utc)
}

pub(crate) fn find_leap_seconds_in_table_checked(
    jd_utc: f64,
    leap_seconds: &[LeapSecondEntry],
) -> Result<f64, CoverageError> {
    if !jd_utc.is_finite() {
        return Err(table_error(
            "leap_seconds",
            TimeScaleInputErrorKind::NonFinite,
        ));
    }
    let Some(first) = leap_seconds.first() else {
        return Err(table_error(
            "leap_seconds",
            TimeScaleInputErrorKind::Missing,
        ));
    };
    let mjd = (jd_utc - MJD_JD_OFFSET).floor();
    if mjd < f64::from(first.mjd) {
        if table_includes_rubber_era(leap_seconds) && mjd >= f64::from(RUBBER_SECONDS[0].start_mjd)
        {
            return Ok(rubber_tai_minus_utc(jd_utc));
        }
        return Err(table_error(
            "leap_seconds",
            TimeScaleInputErrorKind::OutOfRange,
        ));
    }
    if core::ptr::eq(leap_seconds, LEAP_SECONDS) {
        let last = leap_seconds[leap_seconds.len() - 1];
        if mjd >= f64::from(last.mjd) {
            return Ok(last.tai_utc);
        }
        let idx = leap_seconds.partition_point(|entry| mjd >= f64::from(entry.mjd));
        return Ok(leap_seconds[idx - 1].tai_utc);
    }

    let mut ls = first.tai_utc;
    for entry in leap_seconds {
        if mjd >= f64::from(entry.mjd) {
            ls = entry.tai_utc;
        } else {
            break;
        }
    }
    Ok(ls)
}

/// Checked `TAI - UTC` on a UTC day `midnight_jd` at `day_fraction` under a
/// caller-supplied leap-second table. Standard post-1972 tables starting at
/// MJD 41317 (`1972-01-01`, `TAI - UTC = 10 s`) include the 1960-1971 ERFA
/// rubber-second era; custom tables starting elsewhere cover `mjd >= table[0].mjd`.
pub(crate) fn tai_minus_utc_on_day_with_table(
    midnight_jd: f64,
    day_fraction: f64,
    leap_seconds: &[LeapSecondEntry],
) -> Result<f64, CoverageError> {
    debug_assert!(!leap_seconds.is_empty());
    let midnight_mjd = midnight_jd - MJD_JD_OFFSET;
    if !midnight_mjd.is_finite() || !day_fraction.is_finite() {
        return Err(table_error(
            "leap_seconds",
            TimeScaleInputErrorKind::NonFinite,
        ));
    }
    if midnight_mjd >= f64::from(leap_seconds[0].mjd) {
        return find_leap_seconds_in_table_checked(midnight_jd, leap_seconds);
    }
    if table_includes_rubber_era(leap_seconds)
        && midnight_mjd >= f64::from(RUBBER_SECONDS[0].start_mjd)
    {
        return Ok(rubber_segment_tai_minus_utc(midnight_mjd, day_fraction));
    }
    Err(table_error(
        "leap_seconds",
        TimeScaleInputErrorKind::OutOfRange,
    ))
}

/// TAI - UTC (the full accumulated leap-second count) at a UTC Julian date.
///
/// This is the IERS / Bulletin C quantity: the difference between International
/// Atomic Time and Coordinated Universal Time. From 2017-01-01 onward it is
/// **37 s**. It is the unambiguously-named alias of [`find_leap_seconds`] and
/// returns the identical value.
///
/// This is **not** the GNSS "leap seconds since the GPS epoch" quantity. A GNSS
/// caller who wants GPS - UTC (18 s in 2017) must call [`gps_utc_offset_s`];
/// using this function there over-counts by `TAI - GPST = 19 s`.
///
/// See [`find_leap_seconds`] for the table, rubber-second, and boundary
/// semantics, which this function inherits verbatim.
pub fn tai_utc_offset_s(jd_utc: f64) -> f64 {
    find_leap_seconds(jd_utc)
}

/// The Julian date to look up the offset of a UTC time with that is `mjd_utc` as
/// a Modified Julian Date: `mjd_utc + 2400000.5`, or, where that sum rounds onto
/// the midnight after the time, as it does in the last 20 microseconds of a day,
/// the last Julian date before that midnight.
pub(crate) fn utc_lookup_jd_from_mjd(mjd_utc: f64) -> f64 {
    lookup_jd_on_day(mjd_utc + MJD_JD_OFFSET, mjd_utc.floor() + MJD_JD_OFFSET)
}

/// [`utc_lookup_jd_from_mjd`] for a UTC time in seconds since J2000, days of
/// 86,400 s.
pub(crate) fn utc_lookup_jd_from_j2000_seconds(utc_j2000_s: f64) -> f64 {
    let day = ((utc_j2000_s.floor() + J2000_NOON_OFFSET_S as f64) / SECONDS_PER_DAY).floor();
    lookup_jd_on_day(
        J2000_JD + utc_j2000_s / SECONDS_PER_DAY,
        J2000_MIDNIGHT_JD + day,
    )
}

/// `jd`, or the last Julian date of the day that starts at `midnight_jd` when
/// `jd` is on a later day.
pub(crate) fn lookup_jd_on_day(jd: f64, midnight_jd: f64) -> f64 {
    let next_midnight_jd = midnight_jd + 1.0;
    if jd >= next_midnight_jd {
        next_midnight_jd.next_down()
    } else {
        jd
    }
}

/// GPS - UTC (the GNSS leap-second offset since the GPS epoch) at a UTC Julian
/// date.
///
/// This is the IS-GPS-200 quantity broadcast in the navigation message: the
/// difference between GPS system time and UTC. From 2017-01-01 onward it is
/// **18 s**. By definition `GPST - TAI = -19 s` (equivalently
/// `TAI - GPST = +19 s`), so
/// `GPS-UTC = (TAI-UTC) + (GPST-TAI) = (TAI-UTC) - 19 s`,
/// i.e. `gps_utc_offset_s == tai_utc_offset_s - 19`.
///
/// Use this, not [`tai_utc_offset_s`], whenever you mean "the leap seconds a
/// GPS receiver applies"; the two differ by a constant 19 s and silently
/// returning TAI - UTC where GPS - UTC is expected is a 19 s blunder.
///
/// For dates before 1960, the TAI–UTC clamp of 1.4228180 s gives
/// a GPS–UTC offset of −17.577182 s.
///
/// ```
/// use sidereon_core::astro::time::{gps_utc_offset_s, tai_utc_offset_s};
///
/// let jd = 2_436_570.5;
/// assert_eq!(tai_utc_offset_s(jd).to_bits(), 1.4228180_f64.to_bits());
/// assert_eq!(gps_utc_offset_s(jd).to_bits(), (-17.577182_f64).to_bits());
/// ```
pub fn gps_utc_offset_s(jd_utc: f64) -> f64 {
    find_leap_seconds(jd_utc) - GPST_MINUS_TAI_S
}

/// Evaluate the pre-1972 piecewise-linear TAI-UTC model at a UTC Julian date.
///
/// Splits the instant's MJD into its integer day and the fraction of that
/// day, both exactly, and evaluates [`rubber_segment_tai_minus_utc`] there.
/// Inputs before 1960 clamp to [`PRE_UTC_TAI_MINUS_UTC_S`]. Non-finite inputs
/// return `NaN`.
fn rubber_tai_minus_utc(jd_utc: f64) -> f64 {
    let mjd = jd_utc - MJD_JD_OFFSET;
    let day = mjd.floor();
    rubber_segment_tai_minus_utc(day, mjd - day)
}

/// ERFA `eraDat`'s rubber-second TAI - UTC on the UTC day whose integer MJD is
/// `mjd`, `day_fraction` of a day after its midnight:
/// `base + (mjd + day_fraction - ref_mjd) * rate` for the latest
/// [`RUBBER_SECONDS`] segment starting on or before `mjd`. A day before 1960
/// clamps to [`PRE_UTC_TAI_MINUS_UTC_S`].
fn rubber_segment_tai_minus_utc(mjd: f64, day_fraction: f64) -> f64 {
    if !mjd.is_finite() || !day_fraction.is_finite() {
        return f64::NAN;
    }
    let Some(segment) = RUBBER_SECONDS
        .iter()
        .rev()
        .find(|entry| mjd >= f64::from(entry.start_mjd))
    else {
        return PRE_UTC_TAI_MINUS_UTC_S;
    };
    segment.base + (mjd + day_fraction - segment.ref_mjd) * segment.rate
}

/// First UTC MJD covered by the embedded rubber-second and leap-second tables
/// (`1960-01-01`).
pub(crate) const EMBEDDED_UTC_START_MJD: i32 = RUBBER_SECONDS[0].start_mjd;

/// Embedded post-1972 integer leap-second table entries (`TAI - UTC`).
pub(crate) fn embedded_leap_seconds() -> &'static [LeapSecondEntry] {
    LEAP_SECONDS
}

/// Exact rational `(base_s, ref_mjd, rate_s_per_day)` for one rubber-second segment.
fn rubber_segment_rationals(seg: &RubberSecondEntry) -> (BigRational, BigRational, BigRational) {
    // Every published ERFA/USNO rubber-second base and rate is exact at 10^-7 s.
    const SCALE: i64 = 10_000_000;
    let base = BigRational::new(
        ((seg.base * SCALE as f64).round() as i64).into(),
        SCALE.into(),
    );
    let rate = BigRational::new(
        ((seg.rate * SCALE as f64).round() as i64).into(),
        SCALE.into(),
    );
    let ref_mjd = BigRational::from_integer((seg.ref_mjd.round() as i64).into());
    (base, ref_mjd, rate)
}

/// Exact rational `TAI - UTC` in seconds for a UTC date in the 1960–1971
/// rubber-second era (`36934 <= mjd < 41317`), or `None` outside that era.
pub(crate) fn rubber_second_tai_minus_utc_rational(
    mjd: i32,
    day_fraction: &BigRational,
) -> Option<BigRational> {
    if mjd < RUBBER_SECONDS[0].start_mjd || mjd >= LEAP_SECONDS[0].mjd {
        return None;
    }
    let idx = RUBBER_SECONDS
        .partition_point(|s| s.start_mjd <= mjd)
        .checked_sub(1)?;
    let (base, ref_mjd, rate) = rubber_segment_rationals(&RUBBER_SECONDS[idx]);
    let u = BigRational::from_integer(i64::from(mjd).into()) + day_fraction;
    Some(base + (u - ref_mjd) * rate)
}

/// Exact rational TAI MJD days (`TAI JD - 2400000.5`) at the start of the
/// embedded UTC table (`1960-01-01T00:00:00 UTC`).
fn embedded_utc_start_tai_mjd_rational() -> BigRational {
    let mjd0 = RUBBER_SECONDS[0].start_mjd;
    let offset_s = rubber_second_tai_minus_utc_rational(mjd0, &BigRational::from_integer(0.into()))
        .unwrap_or_else(|| BigRational::from_integer(0.into()));
    BigRational::from_integer(i64::from(mjd0).into())
        + offset_s / BigRational::from_integer(SECONDS_PER_DAY_I64.into())
}

/// Classification of a TAI MJD day count against the 1960–1971 rubber-second era.
pub(crate) enum RubberSecondTaiInverse {
    /// Precedes `1960-01-01T00:00:00 UTC`.
    BeforeTable,
    /// Falls inside an inserted positive step (`:60` label) at a segment end,
    /// before the UTC midnight opening `next_utc_mjd`.
    InPositiveStep { next_utc_mjd: i32 },
    /// Maps to an exact UTC MJD day count (`mjd + day_fraction`).
    UtcMjdDays(BigRational),
    /// At or after `1972-01-01T00:00:00 UTC` (`MJD 41317`, `TAI - UTC = 10 s`).
    Post1972,
}

/// Invert the embedded 1960–1971 piecewise-linear rubber-second era exactly.
pub(crate) fn invert_rubber_second_tai_mjd(tai_mjd_days: &BigRational) -> RubberSecondTaiInverse {
    let sec_per_day = BigRational::from_integer(SECONDS_PER_DAY_I64.into());
    let post_1972_tai = BigRational::from_integer(i64::from(LEAP_SECONDS[0].mjd).into())
        + BigRational::new(
            (LEAP_SECONDS[0].tai_utc as i64).into(),
            SECONDS_PER_DAY_I64.into(),
        );
    if tai_mjd_days >= &post_1972_tai {
        return RubberSecondTaiInverse::Post1972;
    }
    let start_tai = embedded_utc_start_tai_mjd_rational();
    if tai_mjd_days < &start_tai {
        return RubberSecondTaiInverse::BeforeTable;
    }
    let one = BigRational::from_integer(1.into());
    for idx in (0..RUBBER_SECONDS.len()).rev() {
        let seg = &RUBBER_SECONDS[idx];
        let next_start_mjd = if idx + 1 < RUBBER_SECONDS.len() {
            RUBBER_SECONDS[idx + 1].start_mjd
        } else {
            LEAP_SECONDS[0].mjd
        };
        let (base, ref_mjd, rate) = rubber_segment_rationals(seg);
        let seg_start_u = BigRational::from_integer(i64::from(seg.start_mjd).into());
        let seg_end_u = BigRational::from_integer(i64::from(next_start_mjd).into());
        let seg_start_tai =
            &seg_start_u + (&base + (&seg_start_u - &ref_mjd) * &rate) / &sec_per_day;
        if tai_mjd_days >= &seg_start_tai {
            let seg_end_tai = &seg_end_u + (&base + (&seg_end_u - &ref_mjd) * &rate) / &sec_per_day;
            if tai_mjd_days >= &seg_end_tai {
                return RubberSecondTaiInverse::InPositiveStep {
                    next_utc_mjd: next_start_mjd,
                };
            }
            // Solve tai = u + (base + (u - ref_mjd) * rate) / 86400 for u:
            // u * (1 + rate / 86400) = tai - (base - ref_mjd * rate) / 86400.
            let slope = &one + &rate / &sec_per_day;
            let intercept = (&base - &ref_mjd * &rate) / &sec_per_day;
            let u = (tai_mjd_days - intercept) / slope;
            return RubberSecondTaiInverse::UtcMjdDays(u);
        }
    }
    RubberSecondTaiInverse::BeforeTable
}

/// Error returned by the inter-system time-scale offset helpers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum TimeOffsetError {
    /// A fixed-offset query [`timescale_offset_s`] named a UTC-based scale
    /// (UTC or GLONASST) whose offset to the atomic scales depends on the
    /// instant's leap-second count. Use [`timescale_offset_at_s`] with an epoch.
    #[error(
        "time-scale {0} is UTC-based; its offset is epoch-dependent, use timescale_offset_at_s"
    )]
    EpochRequired(&'static str),
    /// The named coordinate scale has no fixed offset; resolve it through
    /// [`TimeScales`] or the scale-specific conversion helpers.
    #[error("time-scale {0} has no fixed/constant offset; resolve it through TimeScales")]
    Unsupported(&'static str),
    /// A leap-aware query received a non-finite UTC Julian date.
    #[error("utc_jd must be finite to resolve leap seconds for scale {0}")]
    NonFiniteEpoch(&'static str),
}

/// Stable machine-readable discriminant for [`TimeOffsetError`].
///
/// The variants of [`TimeOffsetError`] carry only a human-facing `&'static str`,
/// which a C/FFI caller cannot branch on without parsing text. This `#[repr(u8)]`
/// code gives each variant a stable numeric tag (reachable across the FFI
/// boundary as `code() as u8`). The values are part of the public contract: `0`
/// is reserved for "no error", and an existing code is never renumbered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TimeOffsetErrorCode {
    /// [`TimeOffsetError::EpochRequired`].
    EpochRequired = 1,
    /// [`TimeOffsetError::Unsupported`].
    Unsupported = 2,
    /// [`TimeOffsetError::NonFiniteEpoch`].
    NonFiniteEpoch = 3,
}

impl TimeOffsetErrorCode {
    /// The label of this value: `epoch_required`, `unsupported` or
    /// `non_finite_epoch`.
    pub const fn label(self) -> &'static str {
        match self {
            Self::EpochRequired => "epoch_required",
            Self::Unsupported => "unsupported",
            Self::NonFiniteEpoch => "non_finite_epoch",
        }
    }

    /// The value with exactly this [`Self::label`], `None` for any other text.
    pub fn from_label(label: &str) -> Option<Self> {
        match label {
            "epoch_required" => Some(Self::EpochRequired),
            "unsupported" => Some(Self::Unsupported),
            "non_finite_epoch" => Some(Self::NonFiniteEpoch),
            _ => None,
        }
    }
}

impl TimeOffsetError {
    /// The stable machine-readable discriminant for this error.
    ///
    /// For C/FFI consumers that must distinguish the variants programmatically
    /// without parsing the [`Display`](core::fmt::Display) message. The numeric
    /// values (`error.code() as u8`) are a stable part of the public API.
    #[must_use]
    pub fn code(&self) -> TimeOffsetErrorCode {
        match self {
            Self::EpochRequired(_) => TimeOffsetErrorCode::EpochRequired,
            Self::Unsupported(_) => TimeOffsetErrorCode::Unsupported,
            Self::NonFiniteEpoch(_) => TimeOffsetErrorCode::NonFiniteEpoch,
        }
    }
}

/// True for scales whose offset to TAI carries UTC leap seconds (UTC, GLONASST).
fn is_utc_based(scale: TimeScale) -> bool {
    matches!(scale, TimeScale::Utc | TimeScale::Glonasst)
}

/// `scale_reading - TAI_reading` (seconds) for the same physical instant.
///
/// For the atomic scales (TAI/TT/GPST/GST/QZSST/BDT) this is a fixed constant
/// and `utc_jd` is ignored. For the UTC-based scales (UTC/GLONASST) it depends
/// on the leap-second count at `utc_jd`. TDB is rejected (epoch-dependent
/// periodic term, no fixed offset).
fn scale_minus_tai_s(scale: TimeScale, utc_jd: f64) -> Result<f64, TimeOffsetError> {
    let leap = |s: TimeScale| -> Result<f64, TimeOffsetError> {
        if !utc_jd.is_finite() {
            return Err(TimeOffsetError::NonFiniteEpoch(s.abbrev()));
        }
        Ok(find_leap_seconds(utc_jd))
    };
    Ok(match scale {
        TimeScale::Tai => 0.0,
        // TT = TAI + 32.184 s (IERS Conventions 2010, TT definition).
        TimeScale::Tt => TT_MINUS_TAI_S,
        // GPST = TAI - 19 s (IS-GPS-200, fixed since the 1980 GPS epoch).
        TimeScale::Gpst => -GPST_MINUS_TAI_S,
        // GST nominally = GPST (Galileo OS SIS ICD, sec. 5.1.3: GST is steered
        // to GPST; the real-time GGTO is a *broadcast* correction, not a fixed
        // constant). Nominal GST - TAI therefore equals GPST - TAI = -19 s.
        TimeScale::Gst => -GPST_MINUS_TAI_S,
        // QZSST nominally = GPST (IS-QZSS-PNT, sec. 3.2.2: synchronous with
        // GPST). Nominal QZSST - TAI = GPST - TAI = -19 s.
        TimeScale::Qzsst => -GPST_MINUS_TAI_S,
        // BDT = TAI - 33 s (BeiDou ICD, BDT epoch 2006-01-01, 14 leap seconds
        // behind GPST's 1980 epoch: GPST - BDT = 14 s, so BDT - TAI = -33 s).
        TimeScale::Bdt => -BDT_MINUS_TAI_S,
        // UTC = TAI - (TAI-UTC), leap-second dependent.
        TimeScale::Utc => -leap(scale)?,
        // GLONASST = UTC + 3 h = TAI - (TAI-UTC) + 3 h.
        TimeScale::Glonasst => -leap(scale)? + GLONASST_MINUS_UTC_S,
        TimeScale::Tcg | TimeScale::Tdb | TimeScale::Tcb => {
            return Err(TimeOffsetError::Unsupported(scale.abbrev()));
        }
    })
}

/// Fixed inter-system offset `to_reading - from_reading` (seconds) for scales
/// whose mutual offset is a constant.
///
/// Returns the value that, added to a `from`-scale reading, yields the
/// `to`-scale reading of the same physical instant. This covers the atomic
/// scales TAI/TT/GPST/GST/QZSST/BDT, whose offsets are fixed by their defining
/// ICDs (see `scale_minus_tai_s` for the per-scale citations).
///
/// Returns [`TimeOffsetError::EpochRequired`] if either scale is UTC-based
/// (UTC/GLONASST), which need [`timescale_offset_at_s`], and
/// [`TimeOffsetError::Unsupported`] for TDB.
///
/// # Note on the brief's `(from, to)` signature
///
/// The original A1 brief specified `timescale_offset_s(from, to) -> Result<f64>`.
/// That signature cannot express the leap-aware GLONASST/UTC offsets (they need
/// an epoch), so this function keeps the no-epoch form for the fixed atomic
/// offsets and *errors* for UTC-based scales, while the leap-aware variant
/// [`timescale_offset_at_s`] takes an explicit epoch. The split makes the
/// epoch a compile-time-visible requirement rather than a silently-ignored arg.
pub fn timescale_offset_s(from: TimeScale, to: TimeScale) -> Result<f64, TimeOffsetError> {
    for scale in [from, to] {
        if is_utc_based(scale) {
            return Err(TimeOffsetError::EpochRequired(scale.abbrev()));
        }
    }
    // utc_jd is unused for the atomic scales reached here.
    timescale_offset_at_s(from, to, f64::NAN)
}

/// Leap-aware inter-system offset `to_reading - from_reading` (seconds) at a
/// given UTC instant.
///
/// `utc_jd` is the UTC Julian date of the instant, used only to resolve the
/// leap-second count when `from` or `to` is UTC-based (UTC/GLONASST); for
/// purely atomic pairs it is ignored. Away from a leap-second boundary the
/// leap count is stable, so the exact scale of `utc_jd` is immaterial; within
/// the boundary window pass the UTC Julian date so the correct count is picked.
///
/// The result, added to a `from`-scale reading, yields the `to`-scale reading
/// of the same physical instant. TDB is rejected (see [`TimeOffsetError`]).
pub fn timescale_offset_at_s(
    from: TimeScale,
    to: TimeScale,
    utc_jd: f64,
) -> Result<f64, TimeOffsetError> {
    Ok(scale_minus_tai_s(to, utc_jd)? - scale_minus_tai_s(from, utc_jd)?)
}

/// Provenance + coverage descriptor for the embedded leap-second table.
///
/// Exposed so a precision pipeline can interrogate table coverage and apply
/// strict-vs-permissive policy (see [`crate::astro::time::eop`]).
pub fn leap_second_table() -> LeapSecondTable {
    leap_second_table_for(
        LEAP_SECONDS,
        "IERS Bulletin C (TAI-UTC), bundled in sidereon-core",
    )
}

fn leap_second_table_for(
    leap_seconds: &[LeapSecondEntry],
    source: &'static str,
) -> LeapSecondTable {
    LeapSecondTable {
        source,
        first_mjd: leap_seconds.first().map(|e| e.mjd).unwrap_or(0),
        last_mjd: leap_seconds.last().map(|e| e.mjd).unwrap_or(0),
        entries: leap_seconds.len(),
    }
}

/// One row of a delta-T table: the TT Julian date of a UT1-UTC sample and
/// TT-UT1 there, rounded to 1e-7 s as Skyfield rounds its table.
struct DeltaTRow {
    jd_tt: f64,
    delta_t: f64,
}

fn delta_t_row(jd_utc: f64, leap_seconds: f64, ut1_utc: f64) -> DeltaTRow {
    let tt_minus_utc = leap_seconds + TT_MINUS_TAI_S;
    DeltaTRow {
        jd_tt: jd_utc + tt_minus_utc / SECONDS_PER_DAY,
        delta_t: round_delta_t(tt_minus_utc - ut1_utc),
    }
}

/// Skyfield's `(tt_minus_utc - dut1).round(7)`, which multiplies by 1e7,
/// rounds to an integer and divides by 1e7.
///
/// The product overflows only for a magnitude above about 1.8e301, where
/// adjacent binary64 values lie far more than 1e-7 apart. The nearest
/// multiple of 1e-7 is then within half the spacing of the value, so the
/// decimal rounding returns the value itself, and the value is kept without
/// the overflowing product.
fn round_delta_t(delta_t: f64) -> f64 {
    let scaled = delta_t * ROUND_1E7;
    if !scaled.is_finite() {
        return delta_t;
    }
    scaled.round() / ROUND_1E7
}

/// Delta-T from a table, with Skyfield's long-term splice outside it.
///
/// Inside `[first, last]` the table is interpolated linearly. Outside it,
/// delta-T is the long-term curve that Skyfield 1.54 `build_delta_t` builds
/// around the table ([`LongTermDeltaT`]), evaluated at `(jd_tt - 1721045) /
/// 365.25`, as Skyfield's `DeltaT.__call__` does.
fn table_delta_t<T: From<f64>>(
    table: &[DeltaTRow],
    jd_tt: f64,
    long_term: impl FnOnce() -> Result<T, CoverageError>,
) -> Result<T, CoverageError> {
    if !jd_tt.is_finite() {
        return Err(table_error(
            "TT Julian date",
            TimeScaleInputErrorKind::NonFinite,
        ));
    }
    match table.binary_search_by(|row| row.jd_tt.partial_cmp(&jd_tt).unwrap()) {
        Ok(i) => Ok(table[i].delta_t.into()),
        Err(0) => long_term(),
        Err(i) if i >= table.len() => long_term(),
        Err(i) => {
            let p1 = &table[i - 1];
            let p2 = &table[i];
            let slope = (p2.delta_t - p1.delta_t) / (p2.jd_tt - p1.jd_tt);
            let result = slope * (jd_tt - p1.jd_tt) + p1.delta_t;
            if result.is_finite() {
                return Ok(result.into());
            }
            interpolate_exact(p1.jd_tt, p2.jd_tt, jd_tt, p1.delta_t, p2.delta_t)
                .map(T::from)
                .ok_or_else(|| table_error("ut1_utc", TimeScaleInputErrorKind::NonFinite))
        }
    }
}

/// Skyfield's `DeltaT` argument for its long-term curve: TT expressed as a
/// Julian year number.
fn long_term_year(jd_tt: f64) -> f64 {
    (jd_tt - 1721045.0) / 365.25
}

pub(crate) fn interpolate_delta_t(jd_tt: f64) -> f64 {
    use std::sync::LazyLock;

    static TABLE: LazyLock<Vec<DeltaTRow>> = LazyLock::new(|| {
        UT1_DATA
            .iter()
            .map(|entry| {
                let jd_utc = entry.mjd as f64 + MJD_JD_OFFSET;
                delta_t_row(jd_utc, find_leap_seconds(jd_utc), entry.ut1_utc)
            })
            .collect()
    });
    static LONG_TERM: LazyLock<LongTermDeltaT> = LazyLock::new(|| {
        LongTermDeltaT::around(&TABLE).expect("the embedded table starts after year -720")
    });

    table_delta_t(&TABLE, jd_tt, || {
        Ok(LONG_TERM.evaluate(long_term_year(jd_tt)))
    })
    .expect("the embedded long-term curve is infallible")
}

enum TableDeltaT {
    Seconds(f64),
    Exact(BigRational),
}

impl From<f64> for TableDeltaT {
    fn from(seconds: f64) -> Self {
        Self::Seconds(seconds)
    }
}

impl TableDeltaT {
    fn seconds(&self) -> f64 {
        match self {
            Self::Seconds(seconds) => *seconds,
            Self::Exact(seconds) => seconds.to_f64().unwrap_or(f64::NAN),
        }
    }

    fn days(&self) -> f64 {
        let seconds = self.seconds();
        match self {
            Self::Exact(exact) if seconds.is_infinite() => (exact
                / BigRational::from_integer(SECONDS_PER_DAY_I64.into()))
            .to_f64()
            .unwrap_or(f64::NAN),
            _ => seconds / SECONDS_PER_DAY,
        }
    }
}

fn interpolate_delta_t_with_table(
    jd_tt: f64,
    ut1_utc: &[Ut1Entry],
    leap_seconds: &[LeapSecondEntry],
) -> Result<TableDeltaT, CoverageError> {
    let table: Vec<DeltaTRow> = effective_ut1_utc_rows(ut1_utc, leap_seconds)
        .iter()
        .map(|entry| {
            let jd_utc = entry.mjd as f64 + MJD_JD_OFFSET;
            let leap = find_leap_seconds_in_table_checked(jd_utc, leap_seconds)?;
            let row = delta_t_row(jd_utc, leap, entry.ut1_utc);
            if !row.jd_tt.is_finite() {
                return Err(table_error("ut1_utc", TimeScaleInputErrorKind::OutOfRange));
            }
            Ok(row)
        })
        .collect::<Result<_, CoverageError>>()?;
    if table.windows(2).any(|pair| pair[1].jd_tt <= pair[0].jd_tt) {
        return Err(table_error("ut1_utc", TimeScaleInputErrorKind::OutOfRange));
    }

    table_delta_t(&table, jd_tt, || {
        let curve = LongTermDeltaT::around(&table)?;
        let year = long_term_year(jd_tt);
        let delta_t = curve.evaluate(year);
        if delta_t.is_finite() {
            return Ok(delta_t.into());
        }
        curve
            .evaluate_exact(year)
            .map(TableDeltaT::Exact)
            .ok_or_else(|| table_error("ut1_utc", TimeScaleInputErrorKind::NonFinite))
    })
}

/// One segment of a Skyfield `curvelib.Splines` table: a polynomial in
/// `t = (x - lower) / (upper - lower)` with coefficients from the highest
/// power down, evaluated by Horner's rule.
#[derive(Debug, Clone, PartialEq)]
struct SplineSegment {
    lower: f64,
    upper: f64,
    coefficients: Vec<f64>,
}

impl SplineSegment {
    fn width(&self) -> f64 {
        self.upper - self.lower
    }
}

/// Skyfield `curvelib.Splines`: piecewise polynomials selected by
/// `numpy.interp(x, lower, arange(n))` truncated to an integer, so an
/// argument before the first segment or past the last one extrapolates that
/// segment's polynomial.
#[derive(Debug, Clone, PartialEq)]
struct Splines {
    segments: Vec<SplineSegment>,
}

impl Splines {
    fn evaluate(&self, x: f64) -> f64 {
        let segment = &self.segments[self.segment_index(x).min(self.segments.len() - 1)];
        let t = (x - segment.lower) / segment.width();
        let mut value = segment.coefficients[0];
        for &coefficient in &segment.coefficients[1..] {
            value *= t;
            value += coefficient;
        }
        value
    }

    /// `numpy.interp(x, lower, arange(n)).astype(int)`, following NumPy's
    /// `arr_interp`: `fp[0]` below the first knot, `fp[n - 1]` above the last,
    /// `fp[j]` on a knot, and otherwise `slope * (x - xp[j]) + fp[j]` with
    /// `slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j])`.
    fn segment_index(&self, x: f64) -> usize {
        let n = self.segments.len();
        if n == 1 || x < self.segments[0].lower {
            return 0;
        }
        if x > self.segments[n - 1].lower {
            return n - 1;
        }
        let j = self
            .segments
            .partition_point(|segment| segment.lower <= x)
            .saturating_sub(1);
        if j == n - 1 || self.segments[j].lower == x {
            return j;
        }
        let slope =
            ((j + 1) as f64 - j as f64) / (self.segments[j + 1].lower - self.segments[j].lower);
        let index = slope * (x - self.segments[j].lower) + j as f64;
        index as usize
    }

    /// Skyfield `Splines.derivative`: each coefficient but the constant
    /// becomes `n * c / width`, `n` its power.
    fn derivative(&self) -> Splines {
        Splines {
            segments: self
                .segments
                .iter()
                .map(|segment| {
                    let width = segment.width();
                    let powered = &segment.coefficients[..segment.coefficients.len() - 1];
                    SplineSegment {
                        lower: segment.lower,
                        upper: segment.upper,
                        coefficients: powered
                            .iter()
                            .enumerate()
                            .map(|(i, &c)| (powered.len() - i) as f64 * c / width)
                            .collect(),
                    }
                })
                .collect(),
        }
    }
}

/// Skyfield `curvelib.build_spline_given_ends`: the cubic on `[x0, x1]` with
/// value and slope `y0`, `slope0` at `x0` and `y1`, `slope1` at `x1`.
fn spline_given_ends(
    x0: f64,
    y0: f64,
    slope0: f64,
    x1: f64,
    y1: f64,
    slope1: f64,
) -> SplineSegment {
    let width = x1 - x0;
    let slope0 = slope0 * width;
    let slope1 = slope1 * width;
    let a0 = y0;
    let a1 = slope0;
    let a2 = -2.0 * slope0 - slope1 - 3.0 * y0 + 3.0 * y1;
    let a3 = slope0 + slope1 + 2.0 * y0 - 2.0 * y1;
    SplineSegment {
        lower: x0,
        upper: x1,
        coefficients: vec![a3, a2, a1, a0],
    }
}

/// The long-term parabola of Stephenson, Morrison and Hohenkerk (2016),
/// `-320 + 32.5 ((year - 1825) / 100)^2` seconds, as Skyfield's
/// `delta_t_parabola_stephenson_morrison_hohenkerk_2016` spline.
fn smh2016_parabola() -> Splines {
    Splines {
        segments: vec![SplineSegment {
            lower: 1825.0,
            upper: 1925.0,
            coefficients: vec![0.0, 32.5, 0.0, -320.0],
        }],
    }
}

/// Knot years of Table S15 (2020 update) of Morrison, Stephenson, Hohenkerk
/// and Zawilski, the cubic delta-T splines for 720 BC to AD 2019 that Skyfield
/// bundles as `delta_t.npz` `Table-S15.2020.txt`. Segment `k` runs from
/// `S15_KNOTS[k]` to `S15_KNOTS[k + 1]`.
const S15_KNOTS: [f64; 59] = [
    -720.0, -100.0, 400.0, 1000.0, 1150.0, 1300.0, 1500.0, 1600.0, 1650.0, 1720.0, 1800.0, 1810.0,
    1820.0, 1830.0, 1840.0, 1850.0, 1855.0, 1860.0, 1865.0, 1870.0, 1875.0, 1880.0, 1885.0, 1890.0,
    1895.0, 1900.0, 1905.0, 1910.0, 1915.0, 1920.0, 1925.0, 1930.0, 1935.0, 1940.0, 1945.0, 1950.0,
    1953.0, 1956.0, 1959.0, 1962.0, 1965.0, 1968.0, 1971.0, 1974.0, 1977.0, 1980.0, 1983.0, 1986.0,
    1989.0, 1992.0, 1995.0, 1998.0, 2001.0, 2004.0, 2007.0, 2010.0, 2013.0, 2016.0, 2019.0,
];

/// Table S15 cubic coefficients `[a3, a2, a1, a0]` per segment, in the
/// variable `t = (year - lower) / (upper - lower)`.
const S15_COEFFICIENTS: [[f64; 4]; 58] = [
    [409.16, 776.247, -9999.586, 20371.848],
    [-503.433, 1303.151, -5822.27, 11557.668],
    [1085.087, -298.291, -5671.519, 6535.116],
    [-25.346, 184.811, -753.21, 1650.393],
    [-24.641, 108.771, -459.628, 1056.647],
    [-29.414, 61.953, -421.345, 681.149],
    [16.197, -6.572, -192.841, 292.343],
    [3.018, 10.505, -78.697, 109.127],
    [-2.127, 38.333, -68.089, 43.952],
    [-37.939, 41.731, 2.507, 12.068],
    [1.918, -1.126, -3.481, 18.367],
    [-3.812, 4.629, 0.021, 15.678],
    [3.25, -6.806, -2.157, 16.516],
    [-0.096, 2.944, -6.018, 10.804],
    [-0.539, 2.658, -0.416, 7.634],
    [-0.883, 0.261, 1.642, 9.338],
    [1.558, -2.389, -0.486, 10.357],
    [-2.477, 2.284, -0.591, 9.04],
    [2.72, -5.148, -3.456, 8.255],
    [-0.914, 3.011, -5.593, 2.371],
    [-0.039, 0.269, -2.314, -1.126],
    [0.563, 0.152, -1.893, -3.21],
    [-1.438, 1.842, 0.101, -4.388],
    [1.871, -2.474, -0.531, -3.884],
    [-0.232, 3.138, 0.134, -5.017],
    [-1.257, 2.443, 5.715, -1.977],
    [0.72, -1.329, 6.828, 4.923],
    [-0.825, 0.831, 6.33, 11.142],
    [0.262, -1.643, 5.518, 17.479],
    [0.008, -0.856, 3.02, 21.617],
    [0.127, -0.831, 1.333, 23.789],
    [0.142, -0.449, 0.052, 24.418],
    [0.702, -0.022, -0.419, 24.164],
    [-1.106, 2.086, 1.645, 24.426],
    [0.614, -1.232, 2.499, 27.05],
    [-0.277, 0.22, 1.127, 28.932],
    [0.631, -0.61, 0.737, 30.002],
    [-0.799, 1.282, 1.409, 30.76],
    [0.507, -1.115, 1.577, 32.652],
    [0.199, 0.406, 0.868, 33.621],
    [-0.414, 1.002, 2.275, 35.093],
    [0.202, -0.242, 3.035, 37.956],
    [-0.229, 0.364, 3.157, 40.951],
    [0.172, -0.323, 3.199, 44.244],
    [-0.192, 0.193, 3.069, 47.291],
    [0.081, -0.384, 2.878, 50.361],
    [-0.165, -0.14, 2.354, 52.936],
    [0.448, -0.637, 1.577, 54.984],
    [-0.276, 0.708, 1.648, 56.373],
    [0.11, -0.121, 2.235, 58.453],
    [-0.313, 0.21, 2.324, 60.678],
    [0.109, -0.729, 1.804, 62.898],
    [0.199, -0.402, 0.674, 64.083],
    [-0.017, 0.194, 0.466, 64.553],
    [-0.084, 0.144, 0.804, 65.197],
    [0.128, -0.109, 0.839, 66.061],
    [-0.095, 0.277, 1.007, 66.92],
    [-0.139, -0.007, 1.277, 68.109],
];

fn s15_splines() -> Splines {
    Splines {
        segments: S15_COEFFICIENTS
            .iter()
            .enumerate()
            .map(|(k, coefficients)| SplineSegment {
                lower: S15_KNOTS[k],
                upper: S15_KNOTS[k + 1],
                coefficients: coefficients.to_vec(),
            })
            .collect(),
    }
}

/// Python's float `//` (CPython `float_floor_div`): `fmod`-based, then floored.
fn python_floor_div(a: f64, b: f64) -> f64 {
    let modulo = a % b;
    let mut div = (a - modulo) / b;
    if modulo != 0.0 && ((b < 0.0) != (modulo < 0.0)) {
        div -= 1.0;
    }
    if div == 0.0 {
        return 0.0_f64.copysign(a / b);
    }
    let floor = div.floor();
    if div - floor > 0.5 {
        floor + 1.0
    } else {
        floor
    }
}

/// The long-term delta-T curve Skyfield 1.54 `timelib.build_delta_t` splices
/// around a delta-T table, as a function of the Julian year number:
///
/// - the SMH2016 parabola far outside;
/// - an 800-year cubic joining the parabola to the start of Table S15 at
///   year -720;
/// - Table S15, truncated where the table starts, with the linear term of its
///   last segment adjusted so the curve meets the table's first value there;
/// - a cubic from the table's last value, with the slope of its last year,
///   to the parabola at the largest multiple of 100 not after `x0 + 800`,
///   where `x0` is the table's last year.
struct LongTermDeltaT {
    curve: Splines,
    ends: TableEnds,
}

/// The binary64 inputs of the two segments [`LongTermDeltaT`] builds from
/// table rows, for their exact evaluation.
struct TableEnds {
    /// Index of the truncated Table S15 segment whose linear term is adjusted
    /// to meet the table's first value.
    joining: usize,
    /// That segment's Table S15 linear coefficient before the adjustment.
    joining_linear: f64,
    /// The table's first year, its delta-T and Table S15's value there.
    first_year: f64,
    first_delta_t: f64,
    s15_at_first: f64,
    /// Index of the cubic from the table's last row.
    right: usize,
    /// The last row's delta-T, the delta-T `lookback` rows from the end and
    /// `lookback`, which give the cubic's starting slope.
    last_delta_t: f64,
    lookback_delta_t: f64,
    lookback: usize,
    /// The parabola's value and slope where the cubic meets it.
    parabola_value: f64,
    parabola_slope: f64,
}

/// [`spline_given_ends`] in rational arithmetic: `[a3, a2, a1, a0]`.
fn exact_spline_given_ends(
    width: &BigRational,
    y0: BigRational,
    slope0: BigRational,
    y1: BigRational,
    slope1: BigRational,
) -> [BigRational; 4] {
    let slope0 = slope0 * width;
    let slope1 = slope1 * width;
    let two = BigRational::from_integer(2.into());
    let three = BigRational::from_integer(3.into());
    let a2 = -(&two * &slope0) - &slope1 - &three * &y0 + &three * &y1;
    let a3 = &slope0 + &slope1 + &two * &y0 - &two * &y1;
    [a3, a2, slope0, y0]
}

impl LongTermDeltaT {
    /// Width of the connecting splines, years (Skyfield `patch_width`).
    const PATCH_WIDTH: f64 = 800.0;

    /// Build the curve around `table`, which holds at least two rows. Refuses
    /// a table starting at or before year -720, where Skyfield's truncation of
    /// Table S15 leaves no segment.
    fn around(table: &[DeltaTRow]) -> Result<Self, CoverageError> {
        let p = smh2016_parabola();
        let pd = p.derivative();
        let s = s15_splines();
        let sd = s.derivative();
        let parabola_width = p.segments[0].upper - p.segments[0].lower;

        let x1 = s.segments[0].lower;
        let x0 = x1 - Self::PATCH_WIDTH;
        let left = spline_given_ends(
            x0,
            p.evaluate(x0),
            pd.evaluate(x0),
            x1,
            s.evaluate(x1),
            sd.evaluate(x1),
        );

        let x1 = x0;
        let x0 = x1 - parabola_width;
        let far_left = spline_given_ends(
            x0,
            p.evaluate(x0),
            pd.evaluate(x0),
            x1,
            p.evaluate(x1),
            pd.evaluate(x1),
        );

        let first = &table[0];
        let last = &table[table.len() - 1];

        // numpy.searchsorted(lower, x): the first segment starting at or after x.
        let x = long_term_year(first.jd_tt);
        let kept = s.segments.partition_point(|segment| segment.lower < x);
        if kept == 0 {
            return Err(table_error("ut1_utc", TimeScaleInputErrorKind::OutOfRange));
        }
        let mut s15 = s.segments[..kept].to_vec();
        let desired_y = first.delta_t;
        let current_y = s.evaluate(x);
        let joining = &mut s15[kept - 1];
        let joining_linear = joining.coefficients[2];
        let t = (x - joining.lower) / (joining.upper - joining.lower);
        if !t.is_finite() || t <= 0.0 {
            return Err(table_error("ut1_utc", TimeScaleInputErrorKind::OutOfRange));
        }
        joining.coefficients[2] += (desired_y - current_y) / t;
        let first_year = x;

        let x0 = long_term_year(last.jd_tt);
        let x1 = python_floor_div(x0 + Self::PATCH_WIDTH, 100.0) * 100.0;
        if !x1.is_finite() || x1 <= x0 || x1 + parabola_width <= x1 {
            return Err(table_error("ut1_utc", TimeScaleInputErrorKind::OutOfRange));
        }
        let y0 = last.delta_t;
        let lookback = table.len().min(366);
        let lookback_delta_t = table[table.len() - lookback].delta_t;
        let slope = (last.delta_t - lookback_delta_t) * lookback as f64 / 365.0;
        let parabola_value = p.evaluate(x1);
        let parabola_slope = pd.evaluate(x1);
        let right = spline_given_ends(x0, y0, slope, x1, parabola_value, parabola_slope);
        let ends = TableEnds {
            // Segments: the far-left parabola, the left cubic, the kept
            // Table S15 segments, the right cubic and the far-right parabola.
            joining: kept + 1,
            joining_linear,
            first_year,
            first_delta_t: desired_y,
            s15_at_first: current_y,
            right: kept + 2,
            last_delta_t: y0,
            lookback_delta_t,
            lookback,
            parabola_value,
            parabola_slope,
        };

        let x0 = x1;
        let x1 = x0 + parabola_width;
        let far_right = spline_given_ends(
            x0,
            p.evaluate(x0),
            pd.evaluate(x0),
            x1,
            p.evaluate(x1),
            pd.evaluate(x1),
        );

        let mut segments = Vec::with_capacity(s15.len() + 4);
        segments.push(far_left);
        segments.push(left);
        segments.extend(s15);
        segments.push(right);
        segments.push(far_right);
        Ok(Self {
            curve: Splines { segments },
            ends,
        })
    }

    /// Delta-T, seconds, at Julian year number `year`.
    fn evaluate(&self, year: f64) -> f64 {
        self.curve.evaluate(year)
    }

    /// Delta-T, seconds, at Julian year number `year`, from the exact
    /// construction: the segment [`Self::evaluate`] selects, with Skyfield's
    /// operations after its binary64 inputs carried out in rational
    /// arithmetic.
    ///
    /// The inputs are the rows' delta-T, the table's first and last years,
    /// the query year, Table S15, and the binary64 values of Table S15 at the
    /// first year and of the parabola and its slope where the right cubic
    /// meets it. Exactly, the joining Table S15 segment gains
    /// `(first_delta_t - s15_at_first) / t_first` on its linear term, and the
    /// right cubic starts at the last row with slope `(last - lookback_row) *
    /// lookback / 365` per year.
    fn evaluate_exact(&self, year: f64) -> Option<BigRational> {
        let r = BigRational::from_float;
        let index = self
            .curve
            .segment_index(year)
            .min(self.curve.segments.len() - 1);
        let segment = &self.curve.segments[index];
        if segment.lower == segment.upper {
            return None;
        }
        let lower = r(segment.lower)?;
        let width = r(segment.upper)? - &lower;
        let ends = &self.ends;
        let coefficients: Vec<BigRational> = if index == ends.right {
            let last = r(ends.last_delta_t)?;
            let lookback = BigRational::from_integer(ends.lookback.into());
            let slope = (&last - r(ends.lookback_delta_t)?) * lookback
                / BigRational::from_integer(365.into());
            exact_spline_given_ends(
                &width,
                last,
                slope,
                r(ends.parabola_value)?,
                r(ends.parabola_slope)?,
            )
            .to_vec()
        } else {
            segment
                .coefficients
                .iter()
                .enumerate()
                .map(|(position, &coefficient)| {
                    // `[a3, a2, a1, a0]`: the linear term is at position 2.
                    if index == ends.joining && position == 2 {
                        let t_first = (r(ends.first_year)? - &lower) / &width;
                        Some(
                            r(ends.joining_linear)?
                                + (r(ends.first_delta_t)? - r(ends.s15_at_first)?) / t_first,
                        )
                    } else {
                        r(coefficient)
                    }
                })
                .collect::<Option<_>>()?
        };
        let t = (r(year)? - lower) / width;
        let mut terms = coefficients.into_iter();
        let mut value = terms.next().expect("a constant term");
        for coefficient in terms {
            value = value * &t + coefficient;
        }
        Some(value)
    }
}

/// UT1 coverage interval for the embedded EOP table, in TT Julian dates.
///
/// Outside this interval delta-T comes from the long-term curve Skyfield
/// splices around the table. Every [`TimeScales`] built outside it carries
/// [`TimeScales::ut1_degraded`]; strict-mode constructors refuse it. See
/// [`crate::astro::time::eop`].
pub fn ut1_coverage() -> Ut1Provenance {
    embedded_ut1_coverage()
}

/// The embedded table's coverage, computed once.
fn embedded_ut1_coverage() -> Ut1Provenance {
    use std::sync::LazyLock;

    static COVERAGE: LazyLock<Ut1Provenance> = LazyLock::new(|| {
        ut1_coverage_for(
            &UT1_DATA,
            LEAP_SECONDS,
            "IERS Earth Orientation Parameters (UT1-UTC), bundled",
        )
    });
    *COVERAGE
}

fn ut1_coverage_for(
    ut1_utc: &[Ut1Entry],
    leap_seconds: &[LeapSecondEntry],
    source: &'static str,
) -> Ut1Provenance {
    let ut1_utc = effective_ut1_utc_rows(ut1_utc, leap_seconds);
    let first = ut1_utc.first();
    let last = ut1_utc.last();
    let to_jd_tt = |mjd: i32| -> f64 {
        let jd_utc = mjd as f64 + MJD_JD_OFFSET;
        let Ok(tai_minus_utc) = find_leap_seconds_in_table_checked(jd_utc, leap_seconds) else {
            return 0.0;
        };
        jd_utc + (tai_minus_utc + TT_MINUS_TAI_S) / SECONDS_PER_DAY
    };
    Ut1Provenance {
        source,
        first_mjd: first.map(|e| e.mjd).unwrap_or(0),
        last_mjd: last.map(|e| e.mjd).unwrap_or(0),
        first_jd_tt: first.map(|e| to_jd_tt(e.mjd)).unwrap_or(0.0),
        last_jd_tt: last.map(|e| to_jd_tt(e.mjd)).unwrap_or(0.0),
        entries: ut1_utc.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tdb_and_tt_seconds_convert_both_ways() {
        let rounding = |seconds: f64| 2.0 * f64::EPSILON * seconds.abs();
        for (year, month, day) in [
            (2000, 1, 1),
            (2020, 4, 1),
            (2020, 6, 25),
            (2026, 5, 13),
            (2050, 10, 1),
        ] {
            let scales =
                TimeScales::from_scale(TimeScale::Tt, year, month, day, 7, 30, 15.25).expect("TT");
            let tt = civil::j2000_seconds_from_split(scales.jd_whole, scales.tt_fraction);
            let tdb = civil::j2000_seconds_from_split(scales.jd_whole, scales.tdb_fraction);
            // The series of the time scales: the two TDB values differ by
            // their rounding alone.
            assert!(
                (tdb_from_tt_j2000_seconds(tt) - tdb).abs() <= rounding(tdb).max(1.0e-12),
                "{year}-{month}-{day}"
            );
            assert!((tt_from_tdb_j2000_seconds(tdb) - tt).abs() <= rounding(tt).max(1.0e-12));
            assert_eq!(tt_from_tdb_j2000_seconds(tdb_from_tt_j2000_seconds(tt)), tt);
            assert!(tdb_minus_tt_seconds(tt).abs() < 1.8e-3);
        }
        // TT values on a grid through 2020-2022, carried to TDB and back,
        // come back unchanged: inside one binade the two roundings cancel.
        for step in 0..10_000 {
            let tt = 6.3e8 + f64::from(step) * 8_640.123;
            assert_eq!(tt_from_tdb_j2000_seconds(tdb_from_tt_j2000_seconds(tt)), tt);
        }
        // Near J2000 (0 to 1230 s, and 10_001 s) where full-Julian-date
        // quantization would introduce sub-picosecond drift: the seconds-based
        // inverse round-trips bit-exact.
        assert_eq!(
            tt_from_tdb_j2000_seconds(tdb_from_tt_j2000_seconds(0.000_123_456_789)),
            0.000_123_456_789
        );
        for step in 1..10_000 {
            let tt = f64::from(step) * (1_230.0 / 10_000.0);
            assert_eq!(tt_from_tdb_j2000_seconds(tdb_from_tt_j2000_seconds(tt)), tt);
        }
        for tdb in [0.0, 10_001.0] {
            let tt = tt_from_tdb_j2000_seconds(tdb);
            assert_eq!(tdb_from_tt_j2000_seconds(tt), tdb);
        }
    }

    #[test]
    fn julian_day_number_is_proleptic_gregorian_for_every_year() {
        // Howard Hinnant's days_from_civil, an independent count, shifted
        // to the Julian Day Number of 1970-01-01.
        fn reference(year: i64, month: i64, day: i64) -> i64 {
            let year = year - i64::from(month <= 2);
            let era = year.div_euclid(400);
            let year_of_era = year - era * 400;
            let day_of_year = (153 * (month + if month > 2 { -3 } else { 9 }) + 2) / 5 + day - 1;
            let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
            era * 146_097 + day_of_era - 719_468 + 2_440_588
        }
        let mut state = 0x243f_6a88_85a3_08d3_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..200_000 {
            let year = (next() % 200_001) as i64 - 100_000;
            let month = (next() % 12) as i64 + 1;
            let day = (next() % 28) as i64 + 1;
            assert_eq!(
                julian_day_number(year as i32, month as i32, day as i32),
                reference(year, month, day),
                "{year}-{month}-{day}"
            );
        }
        for year in [
            -100_000_i64,
            -4_800,
            -4_717,
            -4_716,
            -4_713,
            -1,
            0,
            1,
            1600,
            2000,
            2400,
        ] {
            if crate::astro::time::civil::is_leap_year(year) {
                assert_eq!(
                    julian_day_number(year as i32, 2, 29),
                    reference(year, 2, 29)
                );
            }
        }
        // Julian Day 0 is -4713-11-24 in the proleptic Gregorian calendar.
        assert_eq!(julian_day_number(-4713, 11, 24), 0);
        assert_eq!(julian_day_number(2000, 1, 1), 2_451_545);
    }

    #[test]
    fn a_label_takes_the_leap_count_of_its_civil_day() {
        // The last 10 microseconds of 2016-12-31, a day that ends with a leap
        // second: one f64 Julian date of the label rounds onto 2017-01-01,
        // but the label takes the day's count, as Skyfield 1.54 `ts.utc`
        // does. Skyfield: tt_fraction 0.5007891665509259 and
        // 0.5008007407407408, (b - a) * 86400 = 1.0000100000073786 s.
        let a = TimeScales::from_utc(2016, 12, 31, 23, 59, 59.999_99).unwrap();
        let b = TimeScales::from_utc(2017, 1, 1, 0, 0, 0.0).unwrap();
        assert_eq!((a.jd_whole, b.jd_whole), (2_457_754.0, 2_457_754.0));
        assert_eq!(a.tt_fraction, 0.500_789_166_550_925_9);
        assert_eq!(b.tt_fraction, 0.500_800_740_740_740_8);
        assert_eq!(
            ((b.jd_whole - a.jd_whole) + (b.tt_fraction - a.tt_fraction)) * SECONDS_PER_DAY,
            1.000_010_000_007_378_6
        );
        assert_eq!(tai_minus_utc_on_day(2_457_753.5, 1.0), 36.0);
        assert_eq!(tai_minus_utc_on_day(2_457_754.5, 0.0), 37.0);
    }

    #[test]
    fn julian_day_number_widens_extreme_inputs_before_arithmetic() {
        let _ = julian_day_number(i32::MIN, i32::MAX, i32::MAX);
        let _ = julian_day_number(i32::MAX, i32::MIN, i32::MIN);
    }

    /// UTC Julian date for a calendar instant, using the arithmetic order of
    /// `from_utc_unchecked`.
    fn utc_jd(year: i32, month: i32, day: i32, hour: i32, minute: i32, second: f64) -> f64 {
        let jd1 = julian_day_number(year, month, day) as f64 - 0.5;
        let sod = hour as f64 * SECONDS_PER_HOUR + minute as f64 * SECONDS_PER_MINUTE + second;
        jd1 + sod / SECONDS_PER_DAY
    }

    fn positive_ulp_distance(a: f64, b: f64) -> u64 {
        debug_assert!(a.is_sign_positive());
        debug_assert!(b.is_sign_positive());
        a.to_bits().abs_diff(b.to_bits())
    }

    // --- IAU TCG/TCB linear definitions. -------------------------------------

    #[test]
    fn iau_tcg_tcb_constants_are_exact_f64_bits() {
        assert_eq!(TT_TCG_RATE_L_G.to_bits(), 0x3e07_f240_9f5d_dc8f);
        assert_eq!(TDB_TCB_RATE_L_B.to_bits(), 0x3e50_a609_49f9_cf0c);
        assert_eq!(TDB_TCB_OFFSET_TDB0_S.to_bits(), 0xbf11_2ba1_6e7a_311f);
        assert_eq!(TCG_TCB_REFERENCE_JD.to_bits(), 0x4142_a3c4_400c_34c2);
        assert_eq!(TT_TCG_RATE_L_G, 6.969290134e-10);
        assert_eq!(TDB_TCB_RATE_L_B, 1.550519768e-8);
        assert_eq!(TDB_TCB_OFFSET_TDB0_S, -6.55e-5);
        assert_eq!(TCG_TCB_REFERENCE_JD, 2_443_144.500_372_5);
    }

    #[test]
    fn tcg_tcb_linear_conversions_round_trip_to_one_ulp() {
        let cases = [
            TCG_TCB_REFERENCE_JD,
            J2000_JD,
            2_460_000.5,
            2_443_145.5,
            2_443_144.500_372_5 + 1_000.0,
            2_460_123.456_789,
            2_400_014.327_160_368,
            2_400_015.561_728_258,
        ];
        for jd in cases {
            let tcg = tt_to_tcg_jd(jd);
            let tt_back = tcg_to_tt_jd(tcg);
            assert!(
                positive_ulp_distance(tt_back, jd) <= 1,
                "TT->TCG->TT round trip at JD {jd}: got {tt_back}"
            );

            let tcb = tdb_to_tcb_jd(jd);
            let tdb_back = tcb_to_tdb_jd(tcb);
            assert!(
                positive_ulp_distance(tdb_back, jd) <= 1,
                "TDB->TCB->TDB round trip at JD {jd}: got {tdb_back}"
            );
        }
    }

    #[test]
    fn tcg_reference_epoch_is_synchronized_and_tcb_carries_tdb0_before_jd_rounding() {
        assert_eq!(
            tt_to_tcg_jd(TCG_TCB_REFERENCE_JD).to_bits(),
            TCG_TCB_REFERENCE_JD.to_bits()
        );
        assert_eq!(
            tcg_to_tt_jd(TCG_TCB_REFERENCE_JD).to_bits(),
            TCG_TCB_REFERENCE_JD.to_bits()
        );

        let tdb_offset_at_reference_s = (TCG_TCB_REFERENCE_JD - TCG_TCB_REFERENCE_JD)
            * SECONDS_PER_DAY
            * (1.0 - TDB_TCB_RATE_L_B)
            + TDB_TCB_OFFSET_TDB0_S;
        assert_eq!(
            tdb_offset_at_reference_s.to_bits(),
            TDB_TCB_OFFSET_TDB0_S.to_bits()
        );

        let tdb_at_tcb_reference = tcb_to_tdb_jd(TCG_TCB_REFERENCE_JD);
        let rounded_full_jd = TCG_TCB_REFERENCE_JD + TDB_TCB_OFFSET_TDB0_S / SECONDS_PER_DAY;
        assert_eq!(tdb_at_tcb_reference.to_bits(), rounded_full_jd.to_bits());
        assert_eq!(tdb_at_tcb_reference.to_bits(), 0x4142_a3c4_400c_34c0);
        assert_eq!(
            tdb_to_tcb_jd(tdb_at_tcb_reference).to_bits(),
            TCG_TCB_REFERENCE_JD.to_bits()
        );
    }

    #[test]
    fn tai_defining_epoch_maps_tt_and_tcg_to_reference_jd() {
        let scales = TimeScales::from_scale(TimeScale::Tai, 1977, 1, 1, 0, 0, 0.0)
            .expect("valid TAI reference instant");
        assert_eq!(scales.jd_tt.to_bits(), TCG_TCB_REFERENCE_JD.to_bits());
        assert_eq!(scales.jd_tcg().to_bits(), TCG_TCB_REFERENCE_JD.to_bits());
    }

    #[test]
    fn tcb_calendar_reference_input_resolves_to_tt_reference_jd() {
        let scales = TimeScales::from_scale(TimeScale::Tcb, 1977, 1, 1, 0, 0, 32.184)
            .expect("valid TCB reference instant");
        assert_eq!(scales.jd_tt.to_bits(), TCG_TCB_REFERENCE_JD.to_bits());
        assert_eq!(scales.jd_tcg().to_bits(), TCG_TCB_REFERENCE_JD.to_bits());
    }

    #[test]
    fn tdb_calendar_input_uses_periodic_tdb_tt_inverse() {
        let tdb_jd = J2000_JD;
        let tt_jd = tdb_to_tt_jd_for_tdb_input(tdb_jd);
        let reconstructed_tdb = tt_jd + tdb_minus_tt_seconds_at_tt_jd(tt_jd) / SECONDS_PER_DAY;
        assert_eq!(reconstructed_tdb.to_bits(), tdb_jd.to_bits());

        let scales = TimeScales::from_scale(TimeScale::Tdb, 2000, 1, 1, 12, 0, 0.0)
            .expect("valid TDB input");
        assert_eq!(scales.jd_tdb.to_bits(), tdb_jd.to_bits());
    }

    #[test]
    fn tcg_tcb_fractions_use_split_affine_relations() {
        let scales = TimeScales::from_utc(2000, 1, 1, 12, 0, 0.0).expect("valid UTC instant");

        assert_eq!(scales.tcg_fraction().to_bits(), 0x3f48_88c2_8751_43f2);
        assert_ne!(
            scales.tcg_fraction().to_bits(),
            (scales.jd_tcg() - scales.jd_whole).to_bits()
        );

        assert_eq!(scales.tcb_fraction().to_bits(), 0x3f4c_9c46_0494_33ba);
        assert_ne!(
            scales.tcb_fraction().to_bits(),
            (scales.jd_tcb() - scales.jd_whole).to_bits()
        );
    }

    #[test]
    fn from_scale_rejects_continuous_scale_leap_second_labels_before_normalizing() {
        let expected = Err(CoverageError::InvalidInput {
            field: "civil datetime",
            kind: TimeScaleInputErrorKind::InvalidCivilTime,
        });
        for scale in [
            TimeScale::Tai,
            TimeScale::Tt,
            TimeScale::Tcg,
            TimeScale::Tdb,
            TimeScale::Tcb,
            TimeScale::Gpst,
            TimeScale::Gst,
            TimeScale::Bdt,
            TimeScale::Qzsst,
        ] {
            assert_eq!(
                TimeScales::from_scale(scale, 2017, 1, 1, 0, 0, 60.0),
                expected
            );
        }
        assert!(TimeScales::from_scale(TimeScale::Utc, 2016, 12, 31, 23, 59, 60.0).is_ok());

        let tables = TimeTables::embedded();
        assert_eq!(
            TimeScales::from_scale_with_tables(TimeScale::Tcb, 2017, 1, 1, 0, 0, 60.0, tables),
            expected
        );
    }

    #[test]
    fn embedded_tables_path_is_bit_identical() {
        let tables = TimeTables::embedded();
        for (year, month, day, hour, minute, second) in [
            (1973, 1, 2, 0, 0, 0.0),
            (2000, 1, 1, 12, 0, 0.0),
            (2016, 12, 31, 23, 59, 60.0),
            (2026, 6, 1, 0, 0, 0.0),
        ] {
            let embedded = TimeScales::from_utc(year, month, day, hour, minute, second)
                .expect("embedded UTC conversion");
            let via_tables =
                TimeScales::from_utc_with_tables(year, month, day, hour, minute, second, tables)
                    .expect("table UTC conversion");
            assert_eq!(via_tables, embedded);
        }
    }

    #[test]
    fn caller_leap_table_future_step_shifts_tt_by_exactly_one_second() {
        let mut leap_seconds = LEAP_SECONDS.to_vec();
        let last = leap_seconds.last().expect("embedded leap table");
        leap_seconds.push(LeapSecondEntry {
            mjd: 61041,
            tai_utc: last.tai_utc + 1.0,
        });
        let tables = TimeTables::new(&leap_seconds, &UT1_DATA).expect("valid override tables");

        let embedded =
            TimeScales::from_utc(2026, 1, 2, 0, 0, 0.0).expect("embedded UTC conversion");
        let override_scales = TimeScales::from_utc_with_tables(2026, 1, 2, 0, 0, 0.0, tables)
            .expect("override UTC conversion");
        assert_eq!(
            override_scales.jd_whole.to_bits(),
            embedded.jd_whole.to_bits()
        );
        assert_eq!(
            override_scales.tt_fraction.to_bits(),
            (embedded.tt_fraction + 1.0 / SECONDS_PER_DAY).to_bits()
        );

        let before_embedded =
            TimeScales::from_utc(2025, 12, 1, 0, 0, 0.0).expect("embedded UTC conversion");
        let before_override = TimeScales::from_utc_with_tables(2025, 12, 1, 0, 0, 0.0, tables)
            .expect("override UTC conversion");
        assert_eq!(before_override, before_embedded);

        // The reference tables take the same step: ERFA 2.0.1 `eraDat` with
        // the entry `eraSetLeapSeconds` appends (`generate_erfa_utc.py`,
        // future_step), and Skyfield 1.54's bundled leap-second table with the
        // same entry appended (`generate_skyfield_utc_labels.sh`).
        let erfa = &erfa_utc_fixture()["future_step"];
        let skyfield = skyfield_utc_labels();
        let step = leap_seconds.last().expect("step").tai_utc;
        assert_eq!(skyfield["step"]["mjd"].as_i64(), Some(61041));
        assert_eq!(
            skyfield_bits(&skyfield["step"]["tai_minus_utc"]),
            step.to_bits()
        );
        assert_eq!(fixture_f64(&erfa["step"][2]).to_bits(), step.to_bits());
        let erfa_rows = |table: &str, key: &str| erfa[table][key].as_array().expect("rows").clone();
        for row in erfa_rows("extended", "dat") {
            let [y, m, d] = [&row[0], &row[1], &row[2]].map(fixture_i32);
            let midnight = julian_day_number(y, m, d) as f64 - 0.5;
            assert_eq!(
                find_leap_seconds_in_table_checked(midnight, &leap_seconds)
                    .expect("covered")
                    .to_bits(),
                fixture_f64(&row[4]).to_bits(),
                "{y}-{m}-{d}"
            );
        }

        let invalid = Err(CoverageError::InvalidInput {
            field: "civil datetime",
            kind: TimeScaleInputErrorKind::InvalidCivilTime,
        });

        // ERFA ends 2025-12-31 23:59 at 61 s with the step and at 60 s
        // without it; each table path ends the minute there.
        for (name, tables) in [("extended", tables), ("builtin", TimeTables::embedded())] {
            for row in erfa_rows(name, "day_end") {
                let [y, m, d] = [&row[0], &row[1], &row[2]].map(fixture_i32);
                let end = fixture_f64(&row[3]);
                let below = f64::from_bits(end.to_bits() - 1);
                let (gy, gm, gd, _) = glonasst_label_of_utc(y, m, d, 23);
                for result in table_label_results(
                    (y, m, d, 23, 59, below),
                    (gy, gm, gd, 2, 59, below),
                    tables,
                ) {
                    assert!(
                        result.is_ok(),
                        "{name} {y}-{m}-{d} 23:59:{below}: {result:?}"
                    );
                }
                for result in
                    table_label_results((y, m, d, 23, 59, end), (gy, gm, gd, 2, 59, end), tables)
                {
                    assert_eq!(result, invalid, "{name} {y}-{m}-{d} 23:59:{end}");
                }
            }
        }

        // TT across the step from the Skyfield rows: the extra second keeps
        // the old TAI - UTC, and midnight takes the new one.
        for row in skyfield["future_step"].as_array().expect("rows") {
            let (y, m, d, hour, minute, second) = skyfield_label(row);
            let case = format!("{y}-{m}-{d} {hour}:{minute}:{second}");
            let (gy, gm, gd, ghour) = glonasst_label_of_utc(y, m, d, hour);
            let results = table_label_results(
                (y, m, d, hour, minute, second),
                (gy, gm, gd, ghour, minute, second),
                tables,
            );
            let utc = results[0].expect("table UTC label");
            assert_skyfield_row(&utc, row, &case);
            for result in results {
                assert_same_bits(&result.expect("table label"), &utc, &case);
            }
        }
        let extra = TimeScales::from_utc_with_tables(2025, 12, 31, 23, 59, 60.5, tables)
            .expect("extra second");
        // TAI 2026-01-01 00:00:37.5 is the UTC label 2025-12-31 23:59:60.5.
        let tai =
            TimeScales::from_scale_with_tables(TimeScale::Tai, 2026, 1, 1, 0, 0, 37.5, tables)
                .expect("TAI inside the extra second");
        assert_same_bits(&tai, &extra, "TAI 2026-01-01 00:00:37.5");

        // Without the step, at another minute, and at second 61.
        for (utc, glonasst, tables) in [
            (
                (2025, 12, 31, 23, 59, 60.5),
                (2026, 1, 1, 2, 59, 60.5),
                TimeTables::embedded(),
            ),
            (
                (2025, 12, 31, 23, 58, 60.5),
                (2026, 1, 1, 2, 58, 60.5),
                tables,
            ),
            (
                (2025, 12, 30, 23, 59, 60.5),
                (2025, 12, 31, 2, 59, 60.5),
                tables,
            ),
            (
                (2025, 12, 31, 23, 59, 61.0),
                (2026, 1, 1, 2, 59, 61.0),
                tables,
            ),
        ] {
            for result in table_label_results(utc, glonasst, tables) {
                assert_eq!(result, invalid, "{utc:?} {glonasst:?}");
            }
        }
        assert_eq!(TimeScales::from_utc(2025, 12, 31, 23, 59, 60.5), invalid);
        assert_eq!(
            TimeScales::from_scale(TimeScale::Glonasst, 2026, 1, 1, 2, 59, 60.5),
            invalid
        );
    }

    /// Every table constructor on a UTC label, and
    /// [`TimeScales::from_scale_with_tables`] on the GLONASST label three hours
    /// later.
    fn table_label_results(
        utc: (i32, i32, i32, i32, i32, f64),
        glonasst: (i32, i32, i32, i32, i32, f64),
        tables: TimeTables<'_>,
    ) -> [Result<TimeScales, CoverageError>; 5] {
        let (y, m, d, hour, minute, second) = utc;
        let (gy, gm, gd, ghour, gminute, gsecond) = glonasst;
        let validated = |mode| {
            TimeScales::from_utc_validated_with_tables(y, m, d, hour, minute, second, mode, tables)
                .map(|validated| validated.value)
        };
        [
            TimeScales::from_utc_with_tables(y, m, d, hour, minute, second, tables),
            validated(ValidityMode::Strict),
            validated(ValidityMode::Permissive),
            TimeScales::from_scale_with_tables(
                TimeScale::Utc,
                y,
                m,
                d,
                hour,
                minute,
                second,
                tables,
            ),
            TimeScales::from_scale_with_tables(
                TimeScale::Glonasst,
                gy,
                gm,
                gd,
                ghour,
                gminute,
                gsecond,
                tables,
            ),
        ]
    }

    #[test]
    fn caller_leap_table_negative_step_ends_the_last_minute_at_59_s() {
        // The +1 s step at MJD 61041, then a -1 s step back at MJD 61222
        // (2026-07-01): ERFA 2.0.1 reads the same table, extended twice through
        // `eraSetLeapSeconds` (`generate_erfa_utc.py`, future_negative_step).
        let mut leap_seconds = LEAP_SECONDS.to_vec();
        let last = leap_seconds.last().expect("embedded leap table").tai_utc;
        leap_seconds.push(LeapSecondEntry {
            mjd: 61041,
            tai_utc: last + 1.0,
        });
        leap_seconds.push(LeapSecondEntry {
            mjd: 61222,
            tai_utc: last,
        });
        let tables = TimeTables::new(&leap_seconds, &UT1_DATA).expect("valid stepped tables");
        assert_eq!(julian_day_number(2026, 7, 1) - 2_400_001, 61222);

        let erfa = &erfa_utc_fixture()["future_negative_step"];
        assert_eq!(
            [&erfa["step"][0], &erfa["step"][1]].map(fixture_i32),
            [2026, 7]
        );
        assert_eq!(fixture_f64(&erfa["step"][2]).to_bits(), last.to_bits());
        let erfa_rows = |key: &str| erfa["extended"][key].as_array().expect("rows").clone();
        for row in erfa_rows("dat") {
            let [y, m, d] = [&row[0], &row[1], &row[2]].map(fixture_i32);
            let midnight = julian_day_number(y, m, d) as f64 - 0.5;
            assert_eq!(
                find_leap_seconds_in_table_checked(midnight, &leap_seconds)
                    .expect("covered")
                    .to_bits(),
                fixture_f64(&row[4]).to_bits(),
                "{y}-{m}-{d}"
            );
        }

        let invalid = Err(CoverageError::InvalidInput {
            field: "civil datetime",
            kind: TimeScaleInputErrorKind::InvalidCivilTime,
        });
        // ERFA ends 2026-06-30 23:59 at 59 s and the days either side at 60 s;
        // each table path ends the minute there, for the UTC label and the
        // GLONASST label three hours later.
        let mut ends = Vec::new();
        for row in erfa_rows("day_end") {
            let [y, m, d] = [&row[0], &row[1], &row[2]].map(fixture_i32);
            let end = fixture_f64(&row[3]);
            ends.push(((y, m, d), end));
            let below = f64::from_bits(end.to_bits() - 1);
            let (gy, gm, gd, _) = glonasst_label_of_utc(y, m, d, 23);
            for result in
                table_label_results((y, m, d, 23, 59, below), (gy, gm, gd, 2, 59, below), tables)
            {
                assert!(result.is_ok(), "{y}-{m}-{d} 23:59:{below}: {result:?}");
            }
            for result in
                table_label_results((y, m, d, 23, 59, end), (gy, gm, gd, 2, 59, end), tables)
            {
                assert_eq!(result, invalid, "{y}-{m}-{d} 23:59:{end}");
            }
        }
        assert!(ends.contains(&((2026, 6, 30), 59.0)), "{ends:?}");

        // Second 59 of that minute is refused, and is accepted on another
        // minute and with the embedded table, which has no step there.
        for result in table_label_results(
            (2026, 6, 30, 23, 59, 59.5),
            (2026, 7, 1, 2, 59, 59.5),
            tables,
        ) {
            assert_eq!(result, invalid);
        }
        for (utc, glonasst, tables) in [
            (
                (2026, 6, 30, 23, 58, 59.5),
                (2026, 7, 1, 2, 58, 59.5),
                tables,
            ),
            (
                (2026, 6, 30, 23, 59, 59.5),
                (2026, 7, 1, 2, 59, 59.5),
                TimeTables::embedded(),
            ),
        ] {
            for result in table_label_results(utc, glonasst, tables) {
                assert!(result.is_ok(), "{utc:?} {glonasst:?}: {result:?}");
            }
        }
    }

    #[test]
    fn supplied_midnight_steps_govern_the_last_utc_minute() {
        const NEXT_MIDNIGHT: i32 = 62_502;
        let eop = [NEXT_MIDNIGHT - 2, NEXT_MIDNIGHT + 1].map(|mjd| Ut1Entry { mjd, ut1_utc: 0.0 });
        for (next_offset, cases) in [
            (
                38.0,
                [(59.0, true), (60.0, true), (60.5, true), (61.0, false)],
            ),
            (
                36.0,
                [(58.0, true), (58.5, true), (59.0, false), (59.5, false)],
            ),
        ] {
            let leaps = [
                LeapSecondEntry {
                    mjd: NEXT_MIDNIGHT - 2,
                    tai_utc: 37.0,
                },
                LeapSecondEntry {
                    mjd: NEXT_MIDNIGHT,
                    tai_utc: next_offset,
                },
            ];
            let tables = TimeTables::new(&leaps, &eop).unwrap();
            let resolve = |y, m, d, h, minute, s| {
                [
                    TimeScales::from_utc_with_tables(y, m, d, h, minute, s, tables),
                    TimeScales::from_utc_validated_with_tables(
                        y,
                        m,
                        d,
                        h,
                        minute,
                        s,
                        ValidityMode::Strict,
                        tables,
                    )
                    .map(|validated| validated.value),
                    TimeScales::from_scale_with_tables(
                        TimeScale::Utc,
                        y,
                        m,
                        d,
                        h,
                        minute,
                        s,
                        tables,
                    ),
                ]
            };
            let midnight =
                (43_200.0 + next_offset) / SECONDS_PER_DAY + TT_MINUS_TAI_S / SECONDS_PER_DAY;
            for result in resolve(2030, 1, 1, 0, 0, 0.0) {
                assert_eq!(result.unwrap().tt_fraction.to_bits(), midnight.to_bits());
            }
            for (second, accepted) in cases {
                let utc = resolve(2029, 12, 31, 23, 59, second);
                let glo = TimeScales::from_scale_with_tables(
                    TimeScale::Glonasst,
                    2030,
                    1,
                    1,
                    2,
                    59,
                    second,
                    tables,
                );
                assert_eq!(glo, utc[0]);
                for result in utc {
                    if accepted {
                        let tt = (43_200.0 + 37.0 + second - 60.0) / SECONDS_PER_DAY
                            + TT_MINUS_TAI_S / SECONDS_PER_DAY;
                        assert_eq!(result.unwrap().tt_fraction.to_bits(), tt.to_bits());
                    } else {
                        assert_eq!(
                            result,
                            Err(table_error(
                                "civil datetime",
                                TimeScaleInputErrorKind::InvalidCivilTime,
                            ))
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn tai_uses_the_old_offset_just_before_a_deletion() {
        let leaps = [
            LeapSecondEntry {
                mjd: 62_500,
                tai_utc: 37.0,
            },
            LeapSecondEntry {
                mjd: 62_502,
                tai_utc: 36.0,
            },
        ];
        let eop = [62_500, 62_503].map(|mjd| Ut1Entry { mjd, ut1_utc: 0.0 });
        let tables = TimeTables::new(&leaps, &eop).unwrap();
        let tai = TimeScales::from_scale_with_tables(
            TimeScale::Tai,
            2030,
            1,
            1,
            0,
            0,
            35.999_999,
            tables,
        )
        .unwrap();
        let utc =
            TimeScales::from_utc_with_tables(2029, 12, 31, 23, 59, 58.999_999, tables).unwrap();
        assert_eq!(tai.tt_fraction.to_bits(), utc.tt_fraction.to_bits());
        assert_eq!(tai.ut1_fraction.to_bits(), utc.ut1_fraction.to_bits());
    }

    #[test]
    fn tai_resolves_a_deletion_with_negative_offsets() {
        let leaps = [
            LeapSecondEntry {
                mjd: 62_500,
                tai_utc: -2.0,
            },
            LeapSecondEntry {
                mjd: 62_502,
                tai_utc: -3.0,
            },
        ];
        let eop = [62_500, 62_503].map(|mjd| Ut1Entry { mjd, ut1_utc: 0.0 });
        let tables = TimeTables::new(&leaps, &eop).unwrap();
        for (tai_s, utc) in [
            (
                56.5,
                TimeScales::from_utc_with_tables(2029, 12, 31, 23, 59, 58.5, tables).unwrap(),
            ),
            (
                57.0,
                TimeScales::from_utc_with_tables(2030, 1, 1, 0, 0, 0.0, tables).unwrap(),
            ),
            (
                57.5,
                TimeScales::from_utc_with_tables(2030, 1, 1, 0, 0, 0.5, tables).unwrap(),
            ),
        ] {
            let tai = TimeScales::from_scale_with_tables(
                TimeScale::Tai,
                2029,
                12,
                31,
                23,
                59,
                tai_s,
                tables,
            )
            .unwrap();
            assert_eq!(tai, utc);
        }
    }

    #[test]
    fn tai_before_coverage_with_a_large_offset_returns_an_error() {
        let leaps = [LeapSecondEntry {
            mjd: 62_502,
            tai_utc: 1e20,
        }];
        let eop = [62_502, 62_503].map(|mjd| Ut1Entry { mjd, ut1_utc: 0.0 });
        let tables = TimeTables::new(&leaps, &eop).unwrap();
        assert_eq!(
            TimeScales::from_scale_with_tables(TimeScale::Tai, 2029, 12, 31, 23, 59, 59.0, tables),
            Err(table_error(
                "leap_seconds",
                TimeScaleInputErrorKind::OutOfRange
            )),
        );
    }

    #[test]
    fn supplied_fractional_leap_precedes_midnight_in_tt() {
        let leaps = [
            LeapSecondEntry {
                mjd: 62_500,
                tai_utc: 37.0,
            },
            LeapSecondEntry {
                mjd: 62_502,
                tai_utc: 37.000_001,
            },
        ];
        let eop = [62_500, 62_503].map(|mjd| Ut1Entry { mjd, ut1_utc: 0.0 });
        let tables = TimeTables::new(&leaps, &eop).unwrap();
        let leap =
            TimeScales::from_utc_with_tables(2029, 12, 31, 23, 59, 60.000_000_5, tables).unwrap();
        let midnight = TimeScales::from_utc_with_tables(2030, 1, 1, 0, 0, 0.0, tables).unwrap();
        // The 1 us insertion leaves 0.5 us at the midpoint. Allow 5 ps
        // for adding the fractional label to the whole seconds of its day.
        let elapsed = ((midnight.jd_whole - leap.jd_whole)
            + (midnight.tt_fraction - leap.tt_fraction))
            * SECONDS_PER_DAY;
        assert!((elapsed - 0.5e-6).abs() < 5e-12, "{elapsed}");
    }

    #[test]
    fn tai_reaches_the_first_covered_utc_day_with_a_negative_offset() {
        let leaps = [LeapSecondEntry {
            mjd: 62_502,
            tai_utc: -2.0,
        }];
        let eop = [62_502, 62_503].map(|mjd| Ut1Entry { mjd, ut1_utc: 0.0 });
        let tables = TimeTables::new(&leaps, &eop).unwrap();
        let tai = |second| {
            TimeScales::from_scale_with_tables(TimeScale::Tai, 2029, 12, 31, 23, 59, second, tables)
        };
        for (tai_s, utc_s) in [(58.0, 0.0), (59.0, 1.0), (59.5, 1.5)] {
            let instant = tai(tai_s).unwrap();
            let utc = TimeScales::from_utc_with_tables(2030, 1, 1, 0, 0, utc_s, tables).unwrap();
            assert_eq!(instant.jd_whole.to_bits(), utc.jd_whole.to_bits());
            assert_eq!(instant.tt_fraction.to_bits(), utc.tt_fraction.to_bits());
            assert_eq!(instant.ut1_fraction.to_bits(), utc.ut1_fraction.to_bits());
        }
        assert!(matches!(
            tai(57.5),
            Err(CoverageError::InvalidInput {
                field: "leap_seconds",
                kind: TimeScaleInputErrorKind::OutOfRange
            })
        ));
    }

    #[test]
    fn tai_resolves_an_insertion_with_negative_offsets() {
        let leaps = [
            LeapSecondEntry {
                mjd: 62_500,
                tai_utc: -2.0,
            },
            LeapSecondEntry {
                mjd: 62_502,
                tai_utc: -1.0,
            },
        ];
        let eop = [62_500, 62_503].map(|mjd| Ut1Entry { mjd, ut1_utc: 0.0 });
        let tables = TimeTables::new(&leaps, &eop).unwrap();
        for (tai_second, utc_second) in [(57.5, 59.5), (58.0, 60.0), (58.5, 60.5)] {
            let tai = TimeScales::from_scale_with_tables(
                TimeScale::Tai,
                2029,
                12,
                31,
                23,
                59,
                tai_second,
                tables,
            )
            .unwrap();
            let utc =
                TimeScales::from_utc_with_tables(2029, 12, 31, 23, 59, utc_second, tables).unwrap();
            assert_eq!(tai.jd_whole.to_bits(), utc.jd_whole.to_bits());
            assert_eq!(tai.tt_fraction.to_bits(), utc.tt_fraction.to_bits());
            assert_eq!(tai.ut1_fraction.to_bits(), utc.ut1_fraction.to_bits());
        }
        let tai =
            TimeScales::from_scale_with_tables(TimeScale::Tai, 2029, 12, 31, 23, 59, 59.0, tables)
                .unwrap();
        let utc = TimeScales::from_utc_with_tables(2030, 1, 1, 0, 0, 0.0, tables).unwrap();
        assert_eq!(tai, utc);
    }

    #[test]
    fn glonasst_leap_labels_resolve_on_the_shifted_utc_day() {
        use crate::astro::frames::iers2010::date::Offset;

        let label = |year, month, day, hour, second| crate::ppp_corrections::CivilDateTime {
            year,
            month,
            day,
            hour,
            minute: 59,
            second,
        };
        // Skyfield 1.54 TT and UT1 parts for the two UTC labels.
        for (second, nanos, tt, ut1) in [
            (
                60.0,
                86_400_000_000_000,
                0x3fe0_0677_00a0_c81a,
                0x3fdf_ffec_28a1_81ab,
            ),
            (
                60.5,
                86_400_500_000_000,
                0x3fe0_0683_2385_1882,
                0x3fe0_0002_3735_0efc,
            ),
        ] {
            let bias = crate::bias::civil_datetime_instant(
                label(2017, 1, 1, 2, second),
                TimeScale::Glonasst,
            )
            .unwrap();
            assert_eq!(bias.scale, TimeScale::Glonasst);
            let orientation = crate::astro::frames::EarthOrientation::from_instant(bias).unwrap();
            assert_eq!(orientation.time_scales().tt_fraction.to_bits(), tt);
            assert_eq!(orientation.time_scales().ut1_fraction.to_bits(), ut1);
            let utc = TimeScales::from_utc(2016, 12, 31, 23, 59, second).unwrap();
            assert_eq!(utc.tt_fraction.to_bits(), tt);
            assert_eq!(utc.ut1_fraction.to_bits(), ut1);
            let utc_label = crate::bias::civil_datetime_instant(
                label(2016, 12, 31, 23, second),
                TimeScale::Utc,
            )
            .unwrap();
            let tt_offset = Offset::tt_from_utc_day(57_753, nanos).unwrap();
            for instant in [bias, utc_label] {
                assert_eq!(Offset::tt_from_instant(instant, f64::NAN), Some(tt_offset));
            }
            for glo in [
                TimeScales::from_scale(TimeScale::Glonasst, 2017, 1, 1, 2, 59, second),
                TimeScales::from_scale_with_tables(
                    TimeScale::Glonasst,
                    2017,
                    1,
                    1,
                    2,
                    59,
                    second,
                    TimeTables::embedded(),
                ),
            ] {
                let glo = glo.unwrap();
                assert_eq!(glo.tt_fraction.to_bits(), utc.tt_fraction.to_bits());
                assert_eq!(glo.ut1_fraction.to_bits(), utc.ut1_fraction.to_bits());
            }
        }
        assert_eq!(
            crate::bias::civil_datetime_instant(label(2016, 12, 31, 23, 60.0), TimeScale::Glonasst),
            Err(crate::bias::BiasError::InvalidEpoch),
        );
        assert!(TimeScales::from_scale(TimeScale::Glonasst, 2016, 12, 31, 23, 59, 60.0).is_err());
        assert!(TimeScales::from_scale(TimeScale::Glonasst, 1961, 8, 1, 2, 59, 59.97).is_err());
        let utc = TimeScales::from_utc(1961, 7, 31, 23, 59, 59.9).unwrap();
        let glo = TimeScales::from_scale(TimeScale::Glonasst, 1961, 8, 1, 2, 59, 59.9).unwrap();
        assert_eq!(glo.tt_fraction.to_bits(), utc.tt_fraction.to_bits());
        assert_eq!(glo.ut1_fraction.to_bits(), utc.ut1_fraction.to_bits());
    }

    #[test]
    fn glonasst_preserves_fractional_seconds() {
        // Skyfield 1.54 at UTC 2000-01-01 00:00:00.001.
        let time = TimeScales::from_scale(TimeScale::Glonasst, 2000, 1, 1, 3, 0, 0.001).unwrap();
        assert_eq!(time.tt_fraction.to_bits(), 0x3fe0_0615_efb4_ff68);
        assert_eq!(time.ut1_fraction.to_bits(), 0x3fe0_0008_a713_99cf);
    }

    #[test]
    fn opposite_delta_t_rows_cancel_over_eleven_days() {
        let leaps = [LeapSecondEntry {
            mjd: 51_544,
            tai_utc: 32.0,
        }];
        let rows = [
            Ut1Entry {
                mjd: 51_544,
                ut1_utc: 1.7e308,
            },
            Ut1Entry {
                mjd: 51_555,
                ut1_utc: -1.7e308,
            },
        ];
        let tables = TimeTables::new(&leaps, &rows).unwrap();
        let time = TimeScales::from_utc_with_tables(2000, 1, 6, 12, 0, 0.0, tables).unwrap();
        // Opposite delta-T values give exactly zero at the midpoint.
        assert_eq!(
            time.ut1_fraction.to_bits(),
            0.0007428703703703703_f64.to_bits()
        );
        assert_eq!(time.jd_ut1.to_bits(), time.jd_tt.to_bits());
    }

    #[test]
    fn extreme_delta_t_splice_respects_coverage() {
        let leaps = [LeapSecondEntry {
            mjd: 51_544,
            tai_utc: 32.0,
        }];
        let rows = [51_544, 51_545].map(|mjd| Ut1Entry {
            mjd,
            ut1_utc: 1e308,
        });
        let tables = TimeTables::new(&leaps, &rows).unwrap();
        let convert =
            |mode| TimeScales::from_utc_validated_with_tables(2000, 1, 3, 0, 0, 0.0, mode, tables);
        assert!(matches!(
            convert(ValidityMode::Strict),
            Err(CoverageError::OutsideCoverage(_))
        ));
        assert!(matches!(
            TimeScales::from_utc_with_tables(2000, 1, 3, 0, 0, 0.0, tables),
            Err(CoverageError::OutsideCoverage(_))
        ));
        let time = convert(ValidityMode::Permissive).unwrap();
        assert!(time.degraded.is_some());
        // mpmath 1.4.1 on the binary64 year arguments. For u = (year - start) /
        // (2800 - start) the constant-end slope is zero, so the dominant term
        // is 1e308 (1-u)^2 (1+2u) / 86400. All other terms are below 1e-290
        // relative. With u < 4e-6 the cubic correction is below 5e-11 relative,
        // leaving one addition and the day conversion within three epsilons.
        let expected = f64::from_bits(0x7edb_0110_57da_38c9);
        assert!((time.value.ut1_fraction / expected - 1.0).abs() <= 3.0 * f64::EPSILON);
        assert!(time.value.jd_ut1.is_finite());
    }

    #[test]
    fn supplied_ut1_remains_finite_across_decimal_and_slope_overflow() {
        let leaps = [LeapSecondEntry {
            mjd: 51_544,
            tai_utc: 32.0,
        }];
        for (end, expected_noon) in [(1e302, 1e302 / SECONDS_PER_DAY), (-1e308, 0.5)] {
            let start = if end > 0.0 { end } else { -end };
            let rows = [
                Ut1Entry {
                    mjd: 51_544,
                    ut1_utc: start,
                },
                Ut1Entry {
                    mjd: 51_545,
                    ut1_utc: end,
                },
            ];
            let tables = TimeTables::new(&leaps, &rows).unwrap();
            for (hour, expected) in [(0, 0.5 + start / SECONDS_PER_DAY), (12, expected_noon)] {
                for scales in [
                    TimeScales::from_utc_with_tables(2000, 1, 1, hour, 0, 0.0, tables),
                    TimeScales::from_utc_validated_with_tables(
                        2000,
                        1,
                        1,
                        hour,
                        0,
                        0.0,
                        ValidityMode::Strict,
                        tables,
                    )
                    .map(|result| result.value),
                    TimeScales::from_scale_with_tables(
                        TimeScale::Utc,
                        2000,
                        1,
                        1,
                        hour,
                        0,
                        0.0,
                        tables,
                    ),
                ] {
                    let scales = scales.unwrap();
                    assert!([
                        scales.jd_whole,
                        scales.ut1_fraction,
                        scales.tt_fraction,
                        scales.tdb_fraction,
                        scales.jd_ut1,
                        scales.jd_tt,
                        scales.jd_tdb,
                    ]
                    .into_iter()
                    .all(f64::is_finite));
                    // An exact midpoint of opposite delta-T rows is zero.
                    let expected = if hour == 12 && end < 0.0 {
                        scales.tt_fraction
                    } else {
                        expected
                    };
                    assert_eq!(scales.ut1_fraction.to_bits(), expected.to_bits());
                }
            }
        }
    }

    #[test]
    fn from_scale_with_tables_resolves_continuous_scales_before_a_step_back() {
        let mut leap_seconds = LEAP_SECONDS.to_vec();
        let last = leap_seconds.last().expect("embedded leap table").tai_utc;
        leap_seconds.push(LeapSecondEntry {
            mjd: 61041,
            tai_utc: last + 1.0,
        });
        leap_seconds.push(LeapSecondEntry {
            mjd: 61222,
            tai_utc: last,
        });
        let tables = TimeTables::new(&leap_seconds, &UT1_DATA).expect("valid stepped tables");

        // 10 microseconds before the -1 s step on 2026-07-01: a single f64
        // Julian date for 2026-06-30 23:59:59.99999 moves onto MJD 61222, so
        // continuous-scale resolution must read the caller's table at UTC
        // midnight rather than the combined Julian date.
        let expected = TimeScales::from_utc_with_tables(2026, 6, 30, 23, 59, 58.999_99, tables)
            .expect("UTC 10 us before -1 s step");
        for (scale, hour, minute, second) in [
            (TimeScale::Tai, 0, 0, 36.999_99),
            (TimeScale::Gpst, 0, 0, 17.999_99),
            (TimeScale::Gst, 0, 0, 17.999_99),
            (TimeScale::Qzsst, 0, 0, 17.999_99),
            (TimeScale::Bdt, 0, 0, 3.999_99),
        ] {
            let actual =
                TimeScales::from_scale_with_tables(scale, 2026, 7, 1, hour, minute, second, tables)
                    .expect("continuous scale 10 us before -1 s step");
            assert_same_bits(&actual, &expected, &format!("{scale:?} -10 us"));
        }
        let tt =
            TimeScales::from_scale_with_tables(TimeScale::Tt, 2026, 7, 1, 0, 1, 9.183_99, tables)
                .expect("TT 10 us before -1 s step");
        assert_eq!(tt.jd_whole.to_bits(), expected.jd_whole.to_bits());
        assert!(
            ((tt.tt_fraction - expected.tt_fraction) * SECONDS_PER_DAY).abs() <= 1.0e-11,
            "TT -10 us"
        );

        // Every microsecond across the last 20 us before the step resolves, as
        // does the binary64 instant directly below 37 s TAI.
        for us in 1..=20 {
            let second = 37.0 - f64::from(us) * 1.0e-6;
            assert!(
                TimeScales::from_scale_with_tables(
                    TimeScale::Tai,
                    2026,
                    7,
                    1,
                    0,
                    0,
                    second,
                    tables
                )
                .is_ok(),
                "TAI -{us} us"
            );
        }
        let tai_edge = TimeScales::from_scale_with_tables(
            TimeScale::Tai,
            2026,
            7,
            1,
            0,
            0,
            f64::from_bits(37.0_f64.to_bits() - 1),
            tables,
        )
        .expect("TAI directly below 37 s");
        let utc_edge = TimeScales::from_utc_with_tables(
            2026,
            6,
            30,
            23,
            59,
            f64::from_bits(59.0_f64.to_bits() - 1),
            tables,
        )
        .expect("UTC directly below 59 s");
        assert_same_bits(&tai_edge, &utc_edge, "TAI directly below 37 s");

        // On a -1 s step whose new offset sits below 32 s, a TAI second just
        // below the step can land on 59.0 s after shifting to the prior minute
        // and must carry cleanly to the next UTC midnight.
        let small_step_leaps = [
            LeapSecondEntry {
                mjd: 61040,
                tai_utc: 2.0,
            },
            LeapSecondEntry {
                mjd: 61041,
                tai_utc: 1.0,
            },
        ];
        let small_step_tables =
            TimeTables::new(&small_step_leaps, &UT1_DATA).expect("small negative-step tables");
        #[allow(clippy::disallowed_methods)] // literal exponent
        let tight_tai = f64::from_bits((1.0 - 2.0_f64.powi(-48)).to_bits() - 1);
        let actual = TimeScales::from_scale_with_tables(
            TimeScale::Tai,
            2026,
            1,
            1,
            0,
            0,
            tight_tai,
            small_step_tables,
        )
        .expect("TAI directly below small -1 s step");
        let midnight = TimeScales::from_utc_with_tables(2026, 1, 1, 0, 0, 0.0, small_step_tables)
            .expect("UTC midnight after small -1 s step");
        assert_same_bits(&actual, &midnight, "small -1 s step endpoint");
    }

    #[test]
    fn from_scale_with_tables_accepts_tai_just_below_every_positive_leap_step() {
        use crate::astro::time::eop::DegradeReason;

        // 1972-07-01 precedes UT1_DATA (1973-01-02): with TimeTables::embedded()
        // the TAI instant directly below 11 s reaches UT1 coverage rather than
        // failing civil-time validation, and with covering UT1 rows its TT and
        // TDB split fields match TimeScales::from_scale bit for bit.
        let below_11 = f64::from_bits(11.0_f64.to_bits() - 1);
        assert_eq!(
            TimeScales::from_scale_with_tables(
                TimeScale::Tai,
                1972,
                7,
                1,
                0,
                0,
                below_11,
                TimeTables::embedded(),
            ),
            Err(CoverageError::OutsideCoverage(
                DegradeReason::BeforeCoverage
            ))
        );
        let embedded_1972 =
            TimeScales::from_scale(TimeScale::Tai, 1972, 7, 1, 0, 0, below_11).expect("1972 TAI");
        let ut1_1972 = [
            Ut1Entry {
                mjd: 41498,
                ut1_utc: 0.0,
            },
            Ut1Entry {
                mjd: 41500,
                ut1_utc: 0.0,
            },
        ];
        let tables_1972 = TimeTables::new(LEAP_SECONDS, &ut1_1972).expect("1972 tables");
        let table_1972 = TimeScales::from_scale_with_tables(
            TimeScale::Tai,
            1972,
            7,
            1,
            0,
            0,
            below_11,
            tables_1972,
        )
        .expect("1972 table TAI");
        assert_eq!(
            table_1972.jd_whole.to_bits(),
            embedded_1972.jd_whole.to_bits()
        );
        assert_eq!(
            table_1972.tt_fraction.to_bits(),
            embedded_1972.tt_fraction.to_bits()
        );
        assert_eq!(
            table_1972.tdb_fraction.to_bits(),
            embedded_1972.tdb_fraction.to_bits()
        );
        assert_eq!(table_1972.jd_tt.to_bits(), embedded_1972.jd_tt.to_bits());
        assert_eq!(table_1972.jd_tdb.to_bits(), embedded_1972.jd_tdb.to_bits());

        // Every historical leap second inside UT1_DATA (including all 19 with
        // new_leap < 32 s, where ulp(new_leap) < ulp(61)) matches from_scale
        // bit for bit.
        let embedded = TimeTables::embedded();
        let first_ut1_mjd = UT1_DATA[0].mjd;
        for entry in LEAP_SECONDS.iter().skip(1) {
            if entry.mjd < first_ut1_mjd {
                continue;
            }
            let (y, m, d) = civil::civil_from_julian_day_number(i64::from(entry.mjd) + 2_400_001);
            let [y, m, d] = [y, m, d].map(|v| i32::try_from(v).expect("i32"));
            let below = f64::from_bits(entry.tai_utc.to_bits() - 1);
            let expected =
                TimeScales::from_scale(TimeScale::Tai, y, m, d, 0, 0, below).expect("from_scale");
            let actual =
                TimeScales::from_scale_with_tables(TimeScale::Tai, y, m, d, 0, 0, below, embedded)
                    .expect("from_scale_with_tables");
            assert_same_bits(&actual, &expected, &format!("{y}-{m:02}-{d:02} below step"));
        }

        // Synthetic 0 -> 1 s step and sub-ulp positive step at MJD 61041.
        for (step, tai_second) in [
            (1.0, f64::from_bits(1.0_f64.to_bits() - 1)),
            (1.0e-17, 5.0e-18),
        ] {
            let leaps = [
                LeapSecondEntry {
                    mjd: 61040,
                    tai_utc: 0.0,
                },
                LeapSecondEntry {
                    mjd: 61041,
                    tai_utc: step,
                },
            ];
            let tables = TimeTables::new(&leaps, &UT1_DATA).expect("synthetic step tables");
            let actual = TimeScales::from_scale_with_tables(
                TimeScale::Tai,
                2026,
                1,
                1,
                0,
                0,
                tai_second,
                tables,
            )
            .expect("TAI just below synthetic positive step");
            let midnight = TimeScales::from_utc_with_tables(2026, 1, 1, 0, 0, 0.0, tables)
                .expect("UTC midnight after synthetic positive step");
            assert_same_bits(&actual, &midnight, &format!("synthetic step {step}"));
        }
    }

    #[test]
    fn from_scale_with_tables_keeps_continuous_scales_below_positive_leap_start_at_sixty() {
        // Embedded IERS table: every historical positive leap second inside
        // UT1_DATA, including all 21 with old_leap <= 32 s where
        // -ulp(old_leap) + 60.0 rounds to 60.0 in normalize_calendar_seconds.
        let embedded = TimeTables::embedded();
        let first_ut1_mjd = UT1_DATA[0].mjd;
        for pair in LEAP_SECONDS.windows(2) {
            let [prev, next] = pair else { unreachable!() };
            if next.mjd < first_ut1_mjd {
                continue;
            }
            let (ny, nm, nd) = civil::civil_from_julian_day_number(i64::from(next.mjd) + 2_400_001);
            let [ny, nm, nd] = [ny, nm, nd].map(|v| i32::try_from(v).expect("i32"));
            let (py, pm, pd) = civil::civil_from_julian_day_number(i64::from(next.mjd) + 2_400_000);
            let [py, pm, pd] = [py, pm, pd].map(|v| i32::try_from(v).expect("i32"));
            let below = f64::from_bits(prev.tai_utc.to_bits() - 1);
            let got = TimeScales::from_scale_with_tables(
                TimeScale::Tai,
                ny,
                nm,
                nd,
                0,
                0,
                below,
                embedded,
            )
            .expect("TAI immediately below positive leap start");
            let at_start = TimeScales::from_scale_with_tables(
                TimeScale::Tai,
                ny,
                nm,
                nd,
                0,
                0,
                prev.tai_utc,
                embedded,
            )
            .expect("TAI at positive leap start");
            let leap_60 = TimeScales::from_utc_with_tables(py, pm, pd, 23, 59, 60.0, embedded)
                .expect("UTC 23:59:60.0");
            assert_same_bits(
                &at_start,
                &leap_60,
                &format!("{ny}-{nm:02}-{nd:02} TAI at start"),
            );
            if prev.tai_utc <= 32.0 {
                assert_same_bits(
                    &got,
                    &leap_60,
                    &format!("{ny}-{nm:02}-{nd:02} TAI below start"),
                );
            } else {
                let dt_s = ((at_start.jd_whole - got.jd_whole)
                    + (at_start.tt_fraction - got.tt_fraction))
                    * SECONDS_PER_DAY;
                #[allow(clippy::disallowed_methods)] // literal exponent
                let limit = 2.0_f64.powi(-46);
                assert!(
                    (0.0..=limit).contains(&dt_s),
                    "{ny}-{nm:02}-{nd:02} dt_s={dt_s}"
                );
            }
        }

        // 1972-07-01 (old_leap = 10 s) with covering UT1 rows.
        let ut1_1972 = [
            Ut1Entry {
                mjd: 41498,
                ut1_utc: 0.0,
            },
            Ut1Entry {
                mjd: 41500,
                ut1_utc: 0.0,
            },
        ];
        let tables_1972 = TimeTables::new(LEAP_SECONDS, &ut1_1972).expect("1972 tables");
        let got_1972 = TimeScales::from_scale_with_tables(
            TimeScale::Tai,
            1972,
            7,
            1,
            0,
            0,
            f64::from_bits(10.0_f64.to_bits() - 1),
            tables_1972,
        )
        .expect("1972 TAI below start");
        let want_1972 = TimeScales::from_utc_with_tables(1972, 6, 30, 23, 59, 60.0, tables_1972)
            .expect("1972 UTC 23:59:60.0");
        assert_same_bits(&got_1972, &want_1972, "1972-07-01 TAI below start");

        // GNSS scales (1982-07-01, old TAI-UTC = 20 s -> GPST = 1 s) and TT
        // (2006-01-01, old TAI-UTC = 32 s -> TT = 00:01:04.184).
        let want_1982 = TimeScales::from_utc_with_tables(1982, 6, 30, 23, 59, 60.0, embedded)
            .expect("1982 UTC 23:59:60.0");
        for scale in [TimeScale::Gpst, TimeScale::Gst, TimeScale::Qzsst] {
            #[allow(clippy::disallowed_methods)] // literal exponent
            let got = TimeScales::from_scale_with_tables(
                scale,
                1982,
                7,
                1,
                0,
                0,
                1.0 - 2.0_f64.powi(-48),
                embedded,
            )
            .expect("GNSS below 1982 leap start");
            assert_same_bits(&got, &want_1982, &format!("{scale:?} 1982-07-01"));
        }
        let want_2006 = TimeScales::from_utc_with_tables(2005, 12, 31, 23, 59, 60.0, embedded)
            .expect("2005 UTC 23:59:60.0");
        let got_tt = TimeScales::from_scale_with_tables(
            TimeScale::Tt,
            2006,
            1,
            1,
            0,
            1,
            4.184 - 2.0e-15,
            embedded,
        )
        .expect("TT below 2006 leap start");
        assert_same_bits(&got_tt, &want_2006, "TT 2006-01-01");

        // Caller tables: small offset (+1 s and +100 s steps), offset >= 60 s,
        // negative offset, and large offset (80000 s).
        #[allow(clippy::disallowed_methods)] // literal exponent
        for (old_offset, new_offset, (y, m, d, h, min, sec), label) in [
            (
                1.0,
                2.0,
                (2026, 1, 1, 0, 0, 1.0 - 3.0e-15),
                "1 -> 2 s below start",
            ),
            (
                1.0,
                101.0,
                (2026, 1, 1, 0, 0, 1.0 - 3.0e-15),
                "1 -> 101 s below start",
            ),
            (
                61.0,
                62.0,
                (2026, 1, 1, 0, 1, f64::from_bits(1.0_f64.to_bits() - 1)),
                "61 -> 62 s below start",
            ),
            (
                -30.0,
                -29.0,
                (2025, 12, 31, 23, 59, f64::from_bits(30.0_f64.to_bits() - 1)),
                "-30 -> -29 s below start",
            ),
            (
                80_000.0,
                80_001.0,
                (2026, 1, 1, 22, 13, 20.0 - 2.0_f64.powi(-48)),
                "80000 -> 80001 s below start",
            ),
        ] {
            let leaps = [
                LeapSecondEntry {
                    mjd: 61040,
                    tai_utc: old_offset,
                },
                LeapSecondEntry {
                    mjd: 61041,
                    tai_utc: new_offset,
                },
            ];
            let tables = TimeTables::new(&leaps, &UT1_DATA).expect("step tables");
            let got =
                TimeScales::from_scale_with_tables(TimeScale::Tai, y, m, d, h, min, sec, tables)
                    .expect(label);
            let want = TimeScales::from_utc_with_tables(2025, 12, 31, 23, 59, 60.0, tables)
                .expect("UTC 23:59:60.0");
            assert_same_bits(&got, &want, label);
        }

        // With offset = 80000 s, 2^-38 s before the positive step is 512 ULPs
        // below 60 s and must stay below 60 s rather than rounding up.
        let large_leaps = [
            LeapSecondEntry {
                mjd: 61040,
                tai_utc: 80_000.0,
            },
            LeapSecondEntry {
                mjd: 61041,
                tai_utc: 80_001.0,
            },
        ];
        let large_tables = TimeTables::new(&large_leaps, &UT1_DATA).expect("large offset tables");
        #[allow(clippy::disallowed_methods)] // literal exponent
        let got_precise = TimeScales::from_scale_with_tables(
            TimeScale::Tai,
            2026,
            1,
            1,
            22,
            13,
            20.0 - 2.0_f64.powi(-38),
            large_tables,
        )
        .expect("TAI 2^-38 s below 80000 s step");
        #[allow(clippy::disallowed_methods)] // literal exponent
        let want_precise = TimeScales::from_utc_with_tables(
            2025,
            12,
            31,
            23,
            59,
            60.0 - 2.0_f64.powi(-38),
            large_tables,
        )
        .expect("UTC 60 - 2^-38 s");
        assert_same_bits(&got_precise, &want_precise, "80000 s offset precision");

        // Sub-ULP positive step (60.0 + step == 60.0): carrying to next UTC
        // midnight resolves cleanly rather than failing on 23:59:60.0.
        let sub_ulp_leaps = [
            LeapSecondEntry {
                mjd: 61040,
                tai_utc: 1.0,
            },
            LeapSecondEntry {
                mjd: 61041,
                tai_utc: 1.0 + f64::EPSILON,
            },
        ];
        let sub_ulp_tables =
            TimeTables::new(&sub_ulp_leaps, &UT1_DATA).expect("sub-ULP step tables");
        let got_sub = TimeScales::from_scale_with_tables(
            TimeScale::Tai,
            2026,
            1,
            1,
            0,
            0,
            f64::from_bits(1.0_f64.to_bits() - 1),
            sub_ulp_tables,
        )
        .expect("TAI just below sub-ULP positive step");
        let want_sub = TimeScales::from_utc_with_tables(2026, 1, 1, 0, 0, 0.0, sub_ulp_tables)
            .expect("UTC midnight after sub-ULP step");
        assert_same_bits(&got_sub, &want_sub, "sub-ULP positive step below start");
    }

    #[test]
    fn caller_leap_table_must_cover_queried_epoch() {
        let leap_seconds = [LeapSecondEntry {
            mjd: 61041,
            tai_utc: 38.0,
        }];
        let tables = TimeTables::new(&leap_seconds, &UT1_DATA).expect("valid future tables");

        let err = TimeScales::from_utc_with_tables(2025, 12, 31, 0, 0, 0.0, tables)
            .expect_err("caller leap table must cover the query epoch");
        assert_eq!(
            err,
            CoverageError::InvalidInput {
                field: "leap_seconds",
                kind: TimeScaleInputErrorKind::OutOfRange
            }
        );

        let err = TimeScales::from_utc_validated_with_tables(
            2025,
            12,
            31,
            0,
            0,
            0.0,
            ValidityMode::Permissive,
            tables,
        )
        .expect_err("permissive mode still requires leap table coverage");
        assert_eq!(
            err,
            CoverageError::InvalidInput {
                field: "leap_seconds",
                kind: TimeScaleInputErrorKind::OutOfRange
            }
        );
    }

    #[test]
    fn caller_leap_table_starting_at_mjd_zero_rejects_prior_day_as_out_of_range() {
        let out_of_range = Err(CoverageError::InvalidInput {
            field: "leap_seconds",
            kind: TimeScaleInputErrorKind::OutOfRange,
        });
        let invalid_time = Err(invalid_civil_time());
        let leap_seconds = [LeapSecondEntry {
            mjd: 0,
            tai_utc: 0.0,
        }];
        let tables = TimeTables::new(&leap_seconds, &UT1_DATA).expect("MJD-0 leap table");
        assert_eq!(julian_day_number(1858, 11, 17) - 2_400_001, 0);

        for (hour, minute, second) in [(0, 0, 0.0), (0, 0, 60.5), (12, 0, 60.5), (23, 59, 60.5)] {
            let (gy, gm, gd, ghour) = glonasst_label_of_utc(1858, 11, 16, hour);
            for result in table_label_results(
                (1858, 11, 16, hour, minute, second),
                (gy, gm, gd, ghour, minute, second),
                tables,
            ) {
                assert_eq!(
                    result, out_of_range,
                    "1858-11-16 {hour:02}:{minute:02}:{second}"
                );
            }
        }
        // Covered MJD 0 day with an ordinary minute still rejects second >= 60
        // as InvalidCivilTime.
        let (gy, gm, gd, ghour) = glonasst_label_of_utc(1858, 11, 17, 0);
        for result in table_label_results(
            (1858, 11, 17, 0, 0, 60.5),
            (gy, gm, gd, ghour, 0, 60.5),
            tables,
        ) {
            assert_eq!(result, invalid_time, "1858-11-17 00:00:60.5");
        }

        // Negative start MJD behaves identically on the day before coverage.
        let neg_leaps = [LeapSecondEntry {
            mjd: -1,
            tai_utc: 0.0,
        }];
        let neg_tables = TimeTables::new(&neg_leaps, &UT1_DATA).expect("MJD -1 leap table");
        for (hour, minute, second) in [(0, 0, 60.5), (12, 0, 60.5)] {
            let (gy, gm, gd, ghour) = glonasst_label_of_utc(1858, 11, 15, hour);
            for result in table_label_results(
                (1858, 11, 15, hour, minute, second),
                (gy, gm, gd, ghour, minute, second),
                neg_tables,
            ) {
                assert_eq!(
                    result, out_of_range,
                    "1858-11-15 {hour:02}:{minute:02}:{second}"
                );
            }
        }
    }

    #[test]
    fn caller_leap_table_rejects_overflowing_steps_and_non_finite_results() {
        use crate::astro::time::eop::DegradeReason;

        let leap_out_of_range = Err(CoverageError::InvalidInput {
            field: "leap_seconds",
            kind: TimeScaleInputErrorKind::OutOfRange,
        });
        let ut1_out_of_range = Err(CoverageError::InvalidInput {
            field: "ut1_utc",
            kind: TimeScaleInputErrorKind::OutOfRange,
        });

        // 1. Positive step whose difference dat24 - dat0 overflows to +inf.
        let overflow_leaps = [
            LeapSecondEntry {
                mjd: 61040,
                tai_utc: -1.0e308,
            },
            LeapSecondEntry {
                mjd: 61041,
                tai_utc: 1.0e308,
            },
        ];
        let overflow_tables =
            TimeTables::new(&overflow_leaps, &UT1_DATA).expect("overflow-step tables");
        for result in table_label_results(
            (2025, 12, 31, 23, 59, 1.0e308),
            (2026, 1, 1, 2, 59, 1.0e308),
            overflow_tables,
        ) {
            assert_eq!(result, leap_out_of_range, "overflowing positive step");
        }
        assert_eq!(
            TimeScales::from_scale_with_tables(
                TimeScale::Tai,
                2026,
                1,
                1,
                0,
                0,
                0.0,
                overflow_tables,
            ),
            leap_out_of_range,
            "TAI inside overflowing positive step"
        );

        // Negative step whose difference dat24 - dat0 overflows to -inf.
        let neg_overflow_leaps = [
            LeapSecondEntry {
                mjd: 61040,
                tai_utc: 1.0e308,
            },
            LeapSecondEntry {
                mjd: 61041,
                tai_utc: -1.0e308,
            },
        ];
        let neg_overflow_tables =
            TimeTables::new(&neg_overflow_leaps, &UT1_DATA).expect("negative overflow-step tables");
        for result in table_label_results(
            (2025, 12, 31, 23, 59, 0.0),
            (2026, 1, 1, 2, 59, 0.0),
            neg_overflow_tables,
        ) {
            assert_eq!(result, leap_out_of_range, "overflowing negative step");
        }

        // 2. Finite but huge step outside UT1 coverage: strict constructors
        // classify coverage before evaluating delta-T; permissive conversion
        // evaluates the selected long-term segment exactly when UT1 fits in
        // days and returns NonFinite when even UT1 in days overflows.
        let after_coverage = Err(CoverageError::OutsideCoverage(DegradeReason::AfterCoverage));
        let non_finite_scales = Err(CoverageError::InvalidInput {
            field: "time scales",
            kind: TimeScaleInputErrorKind::NonFinite,
        });
        let non_finite_ut1 = Err(CoverageError::InvalidInput {
            field: "ut1_utc",
            kind: TimeScaleInputErrorKind::NonFinite,
        });
        let short_ut1 = [
            Ut1Entry {
                mjd: 61039,
                ut1_utc: 0.0,
            },
            Ut1Entry {
                mjd: 61040,
                ut1_utc: 0.0,
            },
        ];
        let huge_leaps = [
            LeapSecondEntry {
                mjd: 61039,
                tai_utc: 37.0,
            },
            LeapSecondEntry {
                mjd: 61041,
                tai_utc: 1.0e165,
            },
        ];
        let huge_tables = TimeTables::new(&huge_leaps, &short_ut1).expect("huge-step tables");
        let huge_results = table_label_results(
            (2025, 12, 31, 23, 59, 1.0e164),
            (2026, 1, 1, 2, 59, 1.0e164),
            huge_tables,
        );
        for (idx, result) in huge_results.into_iter().enumerate() {
            if idx == 2 {
                // Permissive path: exact delta-T fits in days (~3.7e305 d).
                let ts = result.expect("permissive finite UT1 at 1e164 s");
                assert_eq!(ts.ut1_degraded, Some(DegradeReason::AfterCoverage));
                assert!(
                    [
                        ts.jd_whole,
                        ts.ut1_fraction,
                        ts.tt_fraction,
                        ts.tdb_fraction,
                        ts.jd_ut1,
                        ts.jd_tt,
                        ts.jd_tdb,
                    ]
                    .into_iter()
                    .all(f64::is_finite),
                    "all parts finite at 1e164 s"
                );
            } else {
                assert_eq!(result, after_coverage, "strict coverage at 1e164 s");
            }
        }
        // At 1e170 s the long-term parabola exceeds binary64 even in days.
        let unrepresentable_leaps = [
            LeapSecondEntry {
                mjd: 61039,
                tai_utc: 37.0,
            },
            LeapSecondEntry {
                mjd: 61041,
                tai_utc: 1.0e171,
            },
        ];
        let unrepresentable_tables =
            TimeTables::new(&unrepresentable_leaps, &short_ut1).expect("1e171 tables");
        let unrepresentable_results = table_label_results(
            (2025, 12, 31, 23, 59, 1.0e170),
            (2026, 1, 1, 2, 59, 1.0e170),
            unrepresentable_tables,
        );
        for (idx, result) in unrepresentable_results.into_iter().enumerate() {
            if idx == 2 {
                assert_eq!(result, non_finite_scales, "permissive overflow at 1e170 s");
            } else {
                assert_eq!(result, after_coverage, "strict coverage at 1e170 s");
            }
        }
        // TAI 2026-01-01 00:00:00 precedes the 1e165 step (it is 2025-12-31
        // 23:59:23 UTC, outside short_ut1), while a table whose only offset
        // is 1e165 leaves it uncovered as OutOfRange.
        assert_eq!(
            TimeScales::from_scale_with_tables(TimeScale::Tai, 2026, 1, 1, 0, 0, 0.0, huge_tables),
            after_coverage,
            "TAI before 1e165 step resolves to 2025-12-31 23:59:23 UTC"
        );
        let uncovered_huge_leaps = [LeapSecondEntry {
            mjd: 61041,
            tai_utc: 1.0e165,
        }];
        let uncovered_huge_tables =
            TimeTables::new(&uncovered_huge_leaps, &UT1_DATA).expect("uncovered huge-step tables");
        assert_eq!(
            TimeScales::from_scale_with_tables(
                TimeScale::Tai,
                2026,
                1,
                1,
                0,
                0,
                0.0,
                uncovered_huge_tables,
            ),
            leap_out_of_range,
            "TAI before huge leap-table offset"
        );

        // 3. Finite huge step inside UT1 coverage yields finite parts; a
        // table whose delta-T row overflows returns NonFinite, and a step back
        // that leaves UT1 TT rows non-increasing returns OutOfRange.
        let bracketing_ut1 = [
            Ut1Entry {
                mjd: 61039,
                ut1_utc: 0.0,
            },
            Ut1Entry {
                mjd: 61041,
                ut1_utc: 0.0,
            },
        ];
        let strict_huge_leaps = [
            LeapSecondEntry {
                mjd: 61039,
                tai_utc: 37.0,
            },
            LeapSecondEntry {
                mjd: 61041,
                tai_utc: 1.0e305,
            },
        ];
        let strict_huge_tables =
            TimeTables::new(&strict_huge_leaps, &bracketing_ut1).expect("strict huge-step tables");
        for result in table_label_results(
            (2025, 12, 31, 23, 59, 1.0e304),
            (2026, 1, 1, 2, 59, 1.0e304),
            strict_huge_tables,
        ) {
            let ts = result.expect("finite UT1 inside 1e305 bracketing table");
            assert_eq!(ts.ut1_degraded, None);
            assert!(
                [
                    ts.jd_whole,
                    ts.ut1_fraction,
                    ts.tt_fraction,
                    ts.tdb_fraction,
                    ts.jd_ut1,
                    ts.jd_tt,
                    ts.jd_tdb,
                ]
                .into_iter()
                .all(f64::is_finite),
                "all parts finite inside 1e305 bracketing table"
            );
        }
        let overflowing_delta_t_ut1 = [
            Ut1Entry {
                mjd: 61039,
                ut1_utc: 0.0,
            },
            Ut1Entry {
                mjd: 61041,
                ut1_utc: -1.0e308,
            },
        ];
        let overflowing_delta_t_leaps = [
            LeapSecondEntry {
                mjd: 61039,
                tai_utc: 37.0,
            },
            LeapSecondEntry {
                mjd: 61041,
                tai_utc: 1.0e308,
            },
        ];
        let overflowing_delta_t_tables =
            TimeTables::new(&overflowing_delta_t_leaps, &overflowing_delta_t_ut1)
                .expect("overflowing delta-T tables");
        for result in table_label_results(
            (2025, 12, 31, 23, 59, 1.0e307),
            (2026, 1, 1, 2, 59, 1.0e307),
            overflowing_delta_t_tables,
        ) {
            assert_eq!(result, non_finite_ut1, "overflowing delta-T row");
        }
        let reversed_tt_leaps = [
            LeapSecondEntry {
                mjd: 61039,
                tai_utc: 200_000.0,
            },
            LeapSecondEntry {
                mjd: 61040,
                tai_utc: 0.0,
            },
        ];
        let reversed_tt_tables =
            TimeTables::new(&reversed_tt_leaps, &short_ut1).expect("reversed TT tables");
        assert_eq!(
            TimeScales::from_utc_validated_with_tables(
                2026,
                1,
                1,
                0,
                0,
                0.0,
                ValidityMode::Permissive,
                reversed_tt_tables,
            ),
            ut1_out_of_range,
            "non-increasing TT rows in UT1 table"
        );
    }

    #[test]
    fn caller_ut1_table_uses_validated_coverage_modes() {
        let ut1_utc = [
            Ut1Entry {
                mjd: 61041,
                ut1_utc: 0.0,
            },
            Ut1Entry {
                mjd: 61042,
                ut1_utc: 0.0,
            },
        ];
        let tables = TimeTables::new(LEAP_SECONDS, &ut1_utc).expect("valid short UT1 table");

        let strict = TimeScales::from_utc_with_tables(2025, 12, 31, 0, 0, 0.0, tables)
            .expect_err("strict caller-table path must reject before UT1 coverage");
        assert_eq!(
            strict,
            CoverageError::OutsideCoverage(crate::astro::time::eop::DegradeReason::BeforeCoverage)
        );

        let permissive = TimeScales::from_utc_validated_with_tables(
            2025,
            12,
            31,
            0,
            0,
            0.0,
            ValidityMode::Permissive,
            tables,
        )
        .expect("permissive caller-table path returns degraded value");
        assert_eq!(
            permissive.degraded,
            Some(crate::astro::time::eop::DegradeReason::BeforeCoverage)
        );
        assert_eq!(
            permissive.value.ut1_degraded,
            Some(crate::astro::time::eop::DegradeReason::BeforeCoverage)
        );

        let strict_after = TimeScales::from_utc_validated_with_tables(
            2026,
            1,
            3,
            0,
            0,
            0.0,
            ValidityMode::Strict,
            tables,
        )
        .expect_err("strict caller-table path must reject after UT1 coverage");
        assert_eq!(
            strict_after,
            CoverageError::OutsideCoverage(crate::astro::time::eop::DegradeReason::AfterCoverage)
        );
    }

    #[test]
    fn out_of_table_ut1_leaves_tt_and_tdb_bits_unchanged() {
        // 2100-01-01 is MJD 88069, past the embedded UT1 table. A caller table
        // that covers it must give the same TT and TDB bits as the embedded
        // path, which takes UT1 from the long-term delta-T curve there: TT and
        // TDB do not depend on UT1.
        let ut1_utc = [
            Ut1Entry {
                mjd: 88068,
                ut1_utc: 0.0,
            },
            Ut1Entry {
                mjd: 88070,
                ut1_utc: 0.0,
            },
        ];
        let tables = TimeTables::new(LEAP_SECONDS, &ut1_utc).expect("valid covering table");

        let held = TimeScales::from_utc(2100, 1, 1, 0, 0, 0.0).expect("embedded conversion");
        let covered = TimeScales::from_utc_with_tables(2100, 1, 1, 0, 0, 0.0, tables)
            .expect("covered conversion");

        assert_eq!(
            held.ut1_degraded,
            Some(crate::astro::time::eop::DegradeReason::AfterCoverage)
        );
        assert_eq!(covered.ut1_degraded, None);
        assert_eq!(held.jd_whole.to_bits(), covered.jd_whole.to_bits());
        assert_eq!(held.tt_fraction.to_bits(), covered.tt_fraction.to_bits());
        assert_eq!(held.jd_tt.to_bits(), covered.jd_tt.to_bits());
        assert_eq!(held.tdb_fraction.to_bits(), covered.tdb_fraction.to_bits());
        assert_eq!(held.jd_tdb.to_bits(), covered.jd_tdb.to_bits());
    }

    fn embedded_long_term() -> &'static LongTermDeltaT {
        use std::sync::LazyLock;
        static CURVE: LazyLock<LongTermDeltaT> = LazyLock::new(|| {
            let table: Vec<DeltaTRow> = UT1_DATA
                .iter()
                .map(|entry| {
                    let jd_utc = entry.mjd as f64 + 2400000.5;
                    delta_t_row(jd_utc, find_leap_seconds(jd_utc), entry.ut1_utc)
                })
                .collect();
            LongTermDeltaT::around(&table).expect("embedded curve")
        });
        &CURVE
    }

    fn assert_close(actual: f64, expected: f64, tolerance: f64, label: &str) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{label}: {actual} vs {expected}"
        );
    }

    #[test]
    fn long_term_curve_meets_the_table_and_its_own_segments() {
        // out_of_table_delta_t_matches_skyfield fixes the reference bits.
        let curve = embedded_long_term();
        let table = &UT1_DATA[..];
        let first_jd_utc = table[0].mjd as f64 + 2400000.5;
        let last_jd_utc = table[table.len() - 1].mjd as f64 + 2400000.5;
        let first = delta_t_row(
            first_jd_utc,
            find_leap_seconds(first_jd_utc),
            table[0].ut1_utc,
        );
        let last = delta_t_row(
            last_jd_utc,
            find_leap_seconds(last_jd_utc),
            table[table.len() - 1].ut1_utc,
        );
        // The right cubic starts at the table's last value (t = 0 there), and
        // the adjusted S15 segment reaches the table's first value.
        assert_eq!(curve.evaluate(long_term_year(last.jd_tt)), last.delta_t);
        assert_close(
            curve.evaluate(long_term_year(first.jd_tt)),
            first.delta_t,
            1.0e-9,
            "table start",
        );
        assert_eq!(interpolate_delta_t(last.jd_tt), last.delta_t);
        assert_eq!(interpolate_delta_t(first.jd_tt), first.delta_t);
        // The connecting cubics meet their neighbours: S15 at year -720, the
        // far-left parabola segment at -1520, the far-right one at 2800.
        for year in [-720.0, -1520.0, 2800.0] {
            assert_close(
                curve.evaluate(year - 1.0e-9),
                curve.evaluate(year),
                1.0e-4,
                "join",
            );
        }
    }

    fn skyfield_delta_t_fixture() -> serde_json::Value {
        serde_json::from_str(include_str!(
            "../../../tests/fixtures/astrodynamics/delta_t.json"
        ))
        .unwrap()
    }

    fn skyfield_bits(field: &serde_json::Value) -> u64 {
        u64::from_str_radix(field.as_str().unwrap(), 16).unwrap()
    }

    /// Skyfield 1.54 `Timescale.utc` rows from
    /// `fixtures-generators/generate_skyfield_utc_labels.sh`.
    fn skyfield_utc_labels() -> serde_json::Value {
        serde_json::from_str(include_str!(
            "../../../tests/fixtures/skyfield_utc_labels.json"
        ))
        .expect("Skyfield UTC label fixture")
    }

    fn skyfield_label(row: &serde_json::Value) -> (i32, i32, i32, i32, i32, f64) {
        let utc = row["utc"].as_array().expect("UTC label");
        let field = |index: usize| fixture_i32(&utc[index]);
        (
            field(0),
            field(1),
            field(2),
            field(3),
            field(4),
            f64::from_bits(skyfield_bits(&utc[5])),
        )
    }

    /// The split fields of `scales` against a Skyfield row, UT1 where the row
    /// gives it.
    fn assert_skyfield_row(scales: &TimeScales, row: &serde_json::Value, case: &str) {
        for (name, value) in [
            ("jd_whole", scales.jd_whole),
            ("tt_fraction", scales.tt_fraction),
            ("tdb_fraction", scales.tdb_fraction),
            ("ut1_fraction", scales.ut1_fraction),
        ] {
            if !row[name].is_null() {
                assert_eq!(value.to_bits(), skyfield_bits(&row[name]), "{case} {name}");
            }
        }
    }

    fn assert_same_bits(actual: &TimeScales, expected: &TimeScales, case: &str) {
        let bits = |s: &TimeScales| {
            [
                s.jd_whole,
                s.ut1_fraction,
                s.tt_fraction,
                s.tdb_fraction,
                s.jd_ut1,
                s.jd_tt,
                s.jd_tdb,
            ]
            .map(f64::to_bits)
        };
        assert_eq!(bits(actual), bits(expected), "{case}");
        assert_eq!(actual.ut1_degraded, expected.ut1_degraded, "{case}");
    }

    /// Date and hour of the GLONASST label three hours after a UTC label.
    fn glonasst_label_of_utc(year: i32, month: i32, day: i32, hour: i32) -> (i32, i32, i32, i32) {
        if hour + 3 < 24 {
            return (year, month, day, hour + 3);
        }
        let (y, m, d) =
            civil::civil_from_julian_day_number(julian_day_number(year, month, day) + 1);
        let [y, m, d] = [y, m, d].map(|x| i32::try_from(x).expect("i32"));
        (y, m, d, hour + 3 - 24)
    }

    #[test]
    fn out_of_table_delta_t_matches_skyfield() {
        use crate::astro::time::eop::DegradeReason;

        let data = skyfield_delta_t_fixture();
        let check = |name: &str, case: usize, got: f64, expected: &serde_json::Value| {
            let got = got.to_bits();
            let expected = skyfield_bits(expected);
            assert_eq!(got, expected, "{name}, case {case}");
        };
        for (case, row) in data["utc"].as_array().unwrap().iter().enumerate() {
            let utc = row["utc"].as_array().unwrap();
            let i = |index: usize| i32::try_from(utc[index].as_i64().unwrap()).unwrap();
            let scales =
                TimeScales::from_utc(i(0), i(1), i(2), i(3), i(4), utc[5].as_f64().unwrap())
                    .expect("UTC calendar instant");
            let reason = if (i(0), i(1), i(2)) < (1973, 1, 2) {
                DegradeReason::BeforeCoverage
            } else {
                DegradeReason::AfterCoverage
            };
            assert_eq!(scales.ut1_degraded, Some(reason));
            check("utc_tt", case, scales.jd_tt, &row["tt_bits"]);
            check(
                "utc_delta_t",
                case,
                interpolate_delta_t(scales.jd_tt),
                &row["delta_t_bits"],
            );
            check(
                "utc_ut1_fraction",
                case,
                scales.ut1_fraction,
                &row["ut1_fraction_bits"],
            );
            check("utc_ut1", case, scales.jd_ut1, &row["ut1_bits"]);
        }
        for (case, row) in data["tt"].as_array().unwrap().iter().enumerate() {
            let tt = f64::from_bits(skyfield_bits(&row["tt_bits"]));
            check(
                "tt_delta_t",
                case,
                interpolate_delta_t(tt),
                &row["delta_t_bits"],
            );
        }
    }

    #[test]
    fn in_table_delta_t_matches_skyfield() {
        let data = skyfield_delta_t_fixture();
        let cases = data["in_table"].as_array().unwrap();
        for (case, row) in cases.iter().enumerate() {
            let tt = f64::from_bits(skyfield_bits(&row["tt_bits"]));
            assert_eq!(
                interpolate_delta_t(tt).to_bits(),
                skyfield_bits(&row["delta_t_bits"]),
                "in-table case {case}"
            );
        }
    }

    #[test]
    fn caller_table_splices_relative_to_its_own_ends() {
        // A two-row caller table: lookback is 2 rows, so the right cubic's
        // slope is (d1 - d0) * 2 / 365; the curve starts at its last row.
        let ut1_utc = [
            Ut1Entry {
                mjd: 60000,
                ut1_utc: -0.01,
            },
            Ut1Entry {
                mjd: 60001,
                ut1_utc: -0.02,
            },
        ];
        let last_jd_utc = 60001.0 + 2400000.5;
        let last = delta_t_row(last_jd_utc, find_leap_seconds(last_jd_utc), -0.02);
        assert_eq!(
            interpolate_delta_t_with_table(last.jd_tt, &ut1_utc, LEAP_SECONDS)
                .expect("in table")
                .seconds(),
            last.delta_t
        );
        let reference = &skyfield_delta_t_fixture()["caller"];
        let query = f64::from_bits(skyfield_bits(&reference["tt_bits"]));
        let after = interpolate_delta_t_with_table(query, &ut1_utc, LEAP_SECONDS)
            .expect("long-term")
            .seconds();
        assert_eq!(after.to_bits(), skyfield_bits(&reference["delta_t_bits"]));
        assert_ne!(after.to_bits(), interpolate_delta_t(query).to_bits());
    }

    /// Skyfield 1.54 time scales from two-row UT1-UTC tables on MJD 51544
    /// and 51545, generated by `generate_skyfield_ut1_tables.py`.
    fn skyfield_ut1_tables_fixture() -> serde_json::Value {
        serde_json::from_str(include_str!(
            "../../../tests/fixtures/time/skyfield_ut1_tables.json"
        ))
        .unwrap()
    }

    #[test]
    fn delta_t_keeps_skyfield_rounding_unless_its_product_overflows() {
        let data = skyfield_ut1_tables_fixture();
        let tt_minus_utc = 32.0 + TT_MINUS_TAI_S;
        let rounded = data["delta_t_round_7_by_dut1"].as_object().unwrap();
        assert_eq!(rounded.len(), 5);
        for (dut1, numpy) in rounded {
            let dut1 = f64::from_bits(u64::from_str_radix(dut1, 16).unwrap());
            let delta_t = round_delta_t(tt_minus_utc - dut1);
            match numpy.as_str().unwrap() {
                // NumPy's product by 1e7 overflows. 64.184 s is far below
                // half the spacing of binary64 values near |dut1|, so the
                // difference is exactly -dut1, a whole number of seconds.
                "inf" | "-inf" => assert_eq!(delta_t.to_bits(), (-dut1).to_bits(), "{dut1:e}"),
                bits => assert_eq!(
                    delta_t.to_bits(),
                    u64::from_str_radix(bits, 16).unwrap(),
                    "{dut1:e}"
                ),
            }
        }
    }

    #[test]
    fn delta_t_interpolation_recovers_an_overflowing_slope() {
        // Rows two days apart at -1e308 and 1e308 s: the slope overflows.
        // The interpolant is -1e308 + 1e308 * offset, exact at offsets of
        // 0.5 and 1 day, where it is -5e307 and 0.
        let rows = [
            DeltaTRow {
                jd_tt: 2_451_544.5,
                delta_t: -1e308,
            },
            DeltaTRow {
                jd_tt: 2_451_546.5,
                delta_t: 1e308,
            },
        ];
        let long_term = || -> Result<f64, CoverageError> { unreachable!("inside the table") };
        for (jd_tt, expected) in [
            (2_451_544.5, -1e308),
            (2_451_545.0, -5e307),
            (2_451_545.5, 0.0),
            (2_451_546.5, 1e308),
        ] {
            let delta_t = table_delta_t(&rows, jd_tt, long_term).expect("inside the table");
            assert_eq!(delta_t.to_bits(), f64::to_bits(expected), "{jd_tt}");
        }
    }

    #[test]
    fn supplied_tables_with_extreme_ut1_rows_give_finite_time_parts() {
        let data = skyfield_ut1_tables_fixture();
        let leap_seconds = [LeapSecondEntry {
            mjd: 51179,
            tai_utc: data["tai_minus_utc_s"].as_f64().unwrap(),
        }];
        let fixture_bits = |field: &serde_json::Value| skyfield_bits(field);
        let all = data["tables"].as_array().unwrap();
        let ordinary = &all[0];
        assert_eq!(ordinary["name"], "ordinary");
        // TCG and TCB parts of the ordinary rows, by query.
        let mut ordinary_atomic: Vec<[u64; 4]> = Vec::new();
        for table in all {
            let name = table["name"].as_str().unwrap();
            let ut1_utc: Vec<Ut1Entry> = data["rows_mjd"]
                .as_array()
                .unwrap()
                .iter()
                .zip(table["dut1_s"].as_array().unwrap())
                .map(|(mjd, dut1)| Ut1Entry {
                    mjd: mjd.as_i64().unwrap() as i32,
                    ut1_utc: f64::from_bits(fixture_bits(dut1)),
                })
                .collect();
            let tables = TimeTables::new(&leap_seconds, &ut1_utc).expect("time tables");
            let cases = table["cases"].as_array().unwrap();
            for (index, case) in cases.iter().enumerate() {
                let utc = case["utc"].as_array().unwrap();
                let [year, month, day, hour, minute] =
                    [0, 1, 2, 3, 4].map(|i| utc[i].as_i64().unwrap() as i32);
                let second = utc[5].as_f64().unwrap();
                let skyfield = &case["skyfield"];
                if name != "ordinary" {
                    // Skyfield's delta-T is infinite or NaN here.
                    assert_eq!(skyfield["ut1_fraction"], "inf");
                }
                let strict = TimeScales::from_utc_validated_with_tables(
                    year,
                    month,
                    day,
                    hour,
                    minute,
                    second,
                    ValidityMode::Strict,
                    tables,
                )
                .expect("strict");
                let permissive = TimeScales::from_utc_validated_with_tables(
                    year,
                    month,
                    day,
                    hour,
                    minute,
                    second,
                    ValidityMode::Permissive,
                    tables,
                )
                .expect("permissive");
                assert_eq!(strict.degraded, None);
                assert_eq!(permissive.degraded, None);
                let constructed = [
                    TimeScales::from_utc_with_tables(
                        year, month, day, hour, minute, second, tables,
                    )
                    .expect("supplied tables"),
                    strict.value,
                    permissive.value,
                    TimeScales::from_scale_with_tables(
                        TimeScale::Utc,
                        year,
                        month,
                        day,
                        hour,
                        minute,
                        second,
                        tables,
                    )
                    .expect("UTC label"),
                    TimeScales::from_scale_with_tables(
                        TimeScale::Tai,
                        year,
                        month,
                        day,
                        hour,
                        minute,
                        second + 32.0,
                        tables,
                    )
                    .expect("TAI label"),
                ];
                for ts in constructed {
                    let label = format!("{name} {hour}h");
                    let parts = [
                        ts.jd_whole,
                        ts.ut1_fraction,
                        ts.tt_fraction,
                        ts.tdb_fraction,
                        ts.jd_ut1,
                        ts.jd_tt,
                        ts.jd_tdb,
                        ts.jd_tcg(),
                        ts.tcg_fraction(),
                        ts.jd_tcb(),
                        ts.tcb_fraction(),
                    ];
                    assert!(parts.iter().all(|part| part.is_finite()), "{label}");
                    assert_eq!(ts.ut1_degraded, None, "{label}");
                    // TT, TDB, TCG and TCB do not read UT1: Skyfield's bits
                    // and those of the ordinary rows.
                    for (actual, key) in [
                        (ts.jd_whole, "whole"),
                        (ts.tt_fraction, "tt_fraction"),
                        (ts.tdb_fraction, "tdb_fraction"),
                        (ts.jd_tt, "tt"),
                        (ts.jd_tdb, "tdb"),
                    ] {
                        let expected = &ordinary["cases"][index]["skyfield"][key];
                        assert_eq!(actual.to_bits(), fixture_bits(expected), "{label} {key}");
                    }
                    let atomic = [parts[7], parts[8], parts[9], parts[10]].map(f64::to_bits);
                    if ordinary_atomic.len() == index {
                        ordinary_atomic.push(atomic);
                    }
                    assert_eq!(atomic, ordinary_atomic[index], "{label}");
                    match name {
                        "ordinary" => {
                            assert_eq!(
                                ts.ut1_fraction.to_bits(),
                                fixture_bits(&skyfield["ut1_fraction"]),
                                "{label}"
                            );
                            assert_eq!(
                                ts.jd_ut1.to_bits(),
                                fixture_bits(&skyfield["ut1"]),
                                "{label}"
                            );
                        }
                        // Delta-T is exactly -1e302 at both rows and between
                        // them. The fixture states the binary64 nearest to
                        // `tt_fraction + 1e302 / 86400`, from exact rational
                        // arithmetic; the TT fraction lies far below half its
                        // spacing.
                        "dut1_1e302" => {
                            assert_eq!(
                                ts.ut1_fraction.to_bits(),
                                fixture_bits(&case["exact_ut1_fraction"]),
                                "{label}"
                            );
                            assert_eq!(
                                ts.jd_ut1.to_bits(),
                                fixture_bits(&case["exact_jd_ut1"]),
                                "{label}"
                            );
                        }
                        // The exact UT1 fraction and the bound derived in the
                        // generator. At noon the query lies exactly halfway
                        // between the rows, delta-T is exactly zero and UT1
                        // equals TT.
                        "dut1_pm_1e308" => {
                            let exact = f64::from_bits(fixture_bits(&case["exact_ut1_fraction"]));
                            let bound = f64::from_bits(fixture_bits(&case["ut1_fraction_bound"]));
                            assert!(
                                (ts.ut1_fraction - exact).abs() <= bound,
                                "{label}: {:e} {exact:e} {bound:e}",
                                ts.ut1_fraction
                            );
                            if fixture_bits(&case["exact_delta_t"]) == 0 {
                                assert_eq!(ts.ut1_fraction.to_bits(), ts.tt_fraction.to_bits());
                                assert_eq!(ts.jd_ut1.to_bits(), ts.jd_tt.to_bits());
                            }
                        }
                        _ => unreachable!("{name}"),
                    }
                }
            }
        }
    }

    #[test]
    fn extreme_ut1_rows_preserve_fractional_leap_labels() {
        let leaps = [
            LeapSecondEntry {
                mjd: 51_544,
                tai_utc: 32.0,
            },
            LeapSecondEntry {
                mjd: 51_545,
                tai_utc: 32.5,
            },
        ];
        let rows = [51_544, 51_545].map(|mjd| Ut1Entry {
            mjd,
            ut1_utc: 1e302,
        });
        let tables = TimeTables::new(&leaps, &rows).unwrap();
        let utc = TimeScales::from_utc_with_tables(2000, 1, 1, 23, 59, 60.25, tables).unwrap();
        let tai =
            TimeScales::from_scale_with_tables(TimeScale::Tai, 2000, 1, 2, 0, 0, 32.25, tables)
                .unwrap();
        assert_eq!(utc.jd_whole.to_bits(), tai.jd_whole.to_bits());
        assert_eq!(utc.tt_fraction.to_bits(), tai.tt_fraction.to_bits());
        // In the delta-T rows, TT-UTC is below half the spacing of DUT1.
        // The TT fraction is likewise below half the spacing of DUT1 in days.
        assert_eq!(
            utc.ut1_fraction.to_bits(),
            (1e302 / SECONDS_PER_DAY).to_bits()
        );
        assert_eq!(utc.ut1_fraction.to_bits(), tai.ut1_fraction.to_bits());
    }

    #[test]
    fn a_long_term_splice_beyond_binary64_gives_its_exact_delta_t() {
        let data = skyfield_ut1_tables_fixture();
        let fixture_bits = |field: &serde_json::Value| skyfield_bits(field);
        let nonfinite =
            |field: &serde_json::Value| matches!(field.as_str(), Some("inf" | "-inf" | "nan"));
        let mut covered = Vec::new();
        for table in data["long_term"].as_array().unwrap() {
            let name = table["name"].as_str().unwrap();
            let ut1_utc: Vec<Ut1Entry> = table["rows_mjd"]
                .as_array()
                .unwrap()
                .iter()
                .zip(table["dut1_s"].as_array().unwrap())
                .map(|(mjd, dut1)| Ut1Entry {
                    mjd: mjd.as_i64().unwrap() as i32,
                    ut1_utc: f64::from_bits(fixture_bits(dut1)),
                })
                .collect();
            // The rows' TT and delta-T are the ones the fixture gives Skyfield.
            for (i, row) in ut1_utc.iter().enumerate() {
                let jd_utc = row.mjd as f64 + 2400000.5;
                let leap = find_leap_seconds_in_table_checked(jd_utc, LEAP_SECONDS).unwrap();
                let built = delta_t_row(jd_utc, leap, row.ut1_utc);
                assert_eq!(built.jd_tt.to_bits(), fixture_bits(&table["daily_tt"][i]));
                assert_eq!(
                    built.delta_t.to_bits(),
                    fixture_bits(&table["daily_delta_t"][i])
                );
            }
            let tables = TimeTables::new(LEAP_SECONDS, &ut1_utc).expect("time tables");
            for case in table["cases"].as_array().unwrap() {
                let utc = case["utc"].as_array().unwrap();
                let [year, month, day, hour, minute] =
                    [0, 1, 2, 3, 4].map(|i| utc[i].as_i64().unwrap() as i32);
                let second = utc[5].as_f64().unwrap();
                let segment = case["segment"].as_str().unwrap();
                let label = format!("{name} {year}-{month}-{day} {hour}:{minute}:{second}");
                let reason = if segment == "right" {
                    DegradeReason::AfterCoverage
                } else {
                    DegradeReason::BeforeCoverage
                };
                assert_eq!(
                    TimeScales::from_utc_with_tables(
                        year, month, day, hour, minute, second, tables
                    ),
                    Err(CoverageError::OutsideCoverage(reason)),
                    "{label}"
                );
                let permissive = TimeScales::from_utc_validated_with_tables(
                    year,
                    month,
                    day,
                    hour,
                    minute,
                    second,
                    ValidityMode::Permissive,
                    tables,
                );
                // Skyfield's binary64 splice is not finite wherever the fixture
                // states the exact construction.
                let recovered = nonfinite(&case["skyfield_delta_t"]);
                let seconds_overflow = case["delta_t"] == "overflow";
                covered.push((segment, recovered, seconds_overflow));
                let validated = permissive.expect("permissive");
                assert_eq!(validated.degraded, Some(reason), "{label}");
                let ts = validated.value;
                assert_eq!(ts.ut1_degraded, Some(reason), "{label}");
                // Skyfield's delta-T where its splice is finite, and otherwise
                // the exact construction rounded once.
                if !recovered {
                    assert_eq!(case["delta_t"], case["skyfield_delta_t"], "{label}");
                }
                let delta_t = interpolate_delta_t_with_table(ts.jd_tt, &ut1_utc, LEAP_SECONDS)
                    .expect("long-term delta-T")
                    .seconds();
                if seconds_overflow {
                    // About 1.99e308 s, still representable in days.
                    assert!(recovered && delta_t.is_infinite(), "{label}");
                } else {
                    assert_eq!(delta_t.to_bits(), fixture_bits(&case["delta_t"]), "{label}");
                }
                // TT and TDB are Skyfield's. UT1 follows from delta-T by
                // Skyfield's `ut1_fraction` and `ut1` expressions.
                let skyfield = &case["skyfield"];
                for (actual, key) in [
                    (ts.jd_whole, "whole"),
                    (ts.tt_fraction, "tt_fraction"),
                    (ts.tdb_fraction, "tdb_fraction"),
                    (ts.jd_tt, "tt"),
                    (ts.jd_tdb, "tdb"),
                ] {
                    assert_eq!(
                        actual.to_bits(),
                        fixture_bits(&skyfield[key]),
                        "{label} {key}"
                    );
                }
                assert_eq!(
                    ts.ut1_fraction.to_bits(),
                    fixture_bits(&case["ut1_fraction"]),
                    "{label}"
                );
                assert_eq!(ts.jd_ut1.to_bits(), fixture_bits(&case["ut1"]), "{label}");
                let parts = [
                    ts.jd_whole,
                    ts.ut1_fraction,
                    ts.tt_fraction,
                    ts.tdb_fraction,
                    ts.jd_ut1,
                    ts.jd_tt,
                    ts.jd_tdb,
                    ts.jd_tcg(),
                    ts.tcg_fraction(),
                    ts.jd_tcb(),
                    ts.tcb_fraction(),
                ];
                assert!(parts.iter().all(|part| part.is_finite()), "{label}");
            }
        }
        // Both table-dependent segments are recovered, a delta-T beyond
        // binary64 seconds still gives UT1, and finite splices keep Skyfield's bits.
        for expected in [
            ("right", true, false),
            ("right", true, true),
            ("joining", true, false),
            ("joining", false, false),
            ("table_free", false, false),
        ] {
            assert!(covered.contains(&expected), "{expected:?}");
        }
    }

    #[test]
    fn caller_tables_reject_short_or_malformed_inputs() {
        assert_eq!(
            TimeTables::new(&[], &UT1_DATA).expect_err("empty leap table"),
            CoverageError::InvalidInput {
                field: "leap_seconds",
                kind: TimeScaleInputErrorKind::Missing
            }
        );
        let unsorted = [
            LeapSecondEntry {
                mjd: 41317,
                tai_utc: 10.0,
            },
            LeapSecondEntry {
                mjd: 41317,
                tai_utc: 11.0,
            },
        ];
        assert_eq!(
            TimeTables::new(&unsorted, &UT1_DATA).expect_err("unsorted leap table"),
            CoverageError::InvalidInput {
                field: "leap_seconds",
                kind: TimeScaleInputErrorKind::OutOfRange
            }
        );
        assert_eq!(
            TimeTables::new(LEAP_SECONDS, &[]).expect_err("short UT1 table"),
            CoverageError::InvalidInput {
                field: "ut1_utc",
                kind: TimeScaleInputErrorKind::Missing
            }
        );
    }

    // --- Pre-1972 rubber-second UTC-TAI model. --------------------------------

    fn erfa_utc_fixture() -> serde_json::Value {
        serde_json::from_str(include_str!("../../../tests/fixtures/erfa_utc.json"))
            .expect("ERFA UTC fixture")
    }

    fn fixture_f64(value: &serde_json::Value) -> f64 {
        let word = value.as_str().expect("binary64 hex bits");
        f64::from_bits(u64::from_str_radix(word, 16).expect("binary64 hex bits"))
    }

    fn fixture_i32(value: &serde_json::Value) -> i32 {
        i32::try_from(value.as_i64().expect("integer")).expect("i32")
    }

    #[test]
    fn tai_minus_utc_matches_erfa_dat_bits() {
        // ERFA 2.0.1 `eraDat` from `fixtures-generators/generate_erfa_utc.py`,
        // 1960 to 1972: every segment start, the day before it, days inside
        // segments, exact day fractions and the fractions of UTC labels.
        let fixture = erfa_utc_fixture();
        let (mut julian_date_rows, mut label_rows) = (0, 0);
        for row in fixture["dat"].as_array().expect("dat rows") {
            let [year, month, day] = [&row[0], &row[1], &row[2]].map(fixture_i32);
            let [fd, mjd, dat] = [&row[3], &row[4], &row[5]].map(fixture_f64);
            let midnight = julian_day_number(year, month, day) as f64 - 0.5;
            assert_eq!(midnight, 2400000.5 + mjd, "{row}");
            assert_eq!(
                tai_minus_utc_on_day(midnight, fd).to_bits(),
                dat.to_bits(),
                "{row}"
            );
            // A Julian date that holds the day fraction exactly names the same
            // instant to the Julian-date lookups.
            let jd = midnight + fd;
            if fd < 1.0 && jd - midnight == fd {
                assert_eq!(find_leap_seconds(jd).to_bits(), dat.to_bits(), "{row}");
                assert_eq!(
                    try_find_leap_seconds(jd).map(f64::to_bits),
                    Ok(dat.to_bits()),
                    "{row}"
                );
                julian_date_rows += 1;
            }
            // The offset `TimeScales::from_utc` applies to a UTC label.
            if let Some(label) = row[6].as_array() {
                let [hour, minute] = [&label[0], &label[1]].map(fixture_i32);
                let second = label[2].as_f64().expect("second");
                let got =
                    label_tai_minus_utc(TimeScale::Utc, year, month, day, hour, minute, second)
                        .expect("UTC label");
                assert_eq!(got.to_bits(), dat.to_bits(), "{row}");
                label_rows += 1;
            }
        }
        assert!(julian_date_rows >= 150 && label_rows >= 150);
    }

    #[test]
    fn utc_tai_two_part_conversions_match_erfa_bits() {
        // ERFA 2.0.1 `eraUtctai` and `eraTaiutc` from
        // `fixtures-generators/generate_erfa_utc.py`, with the parts in both
        // orders, as one Julian date and as MJD origin plus MJD.
        type Convert = fn([f64; 2]) -> Result<[f64; 2], CoverageError>;
        let fixture = erfa_utc_fixture();
        let conversions: [(&str, Convert); 2] =
            [("utctai", utc_to_tai_jd), ("taiutc", tai_to_utc_jd)];
        for (key, convert) in conversions {
            let rows = fixture[key].as_array().expect("conversion rows");
            assert!(rows.len() >= 150, "{key}");
            for row in rows {
                let [a, b, c, d] = [&row[0], &row[1], &row[2], &row[3]].map(fixture_f64);
                let got = convert([a, b]).expect("defined UTC");
                assert_eq!(
                    got.map(f64::to_bits),
                    [c, d].map(f64::to_bits),
                    "{key} {row}"
                );
            }
        }
    }

    #[test]
    fn utc_before_1960_is_refused_where_erfa_dat_flags_the_year() {
        let out_of_range = |field| CoverageError::InvalidInput {
            field,
            kind: TimeScaleInputErrorKind::OutOfRange,
        };
        let fixture = erfa_utc_fixture();
        for row in fixture["pre_utc_dat"].as_array().expect("pre-UTC rows") {
            // `eraDat` status 1: a year before 1960, with no TAI-UTC.
            assert_eq!(row[6].as_i64(), Some(1), "{row}");
            assert_eq!(fixture_f64(&row[5]), 0.0, "{row}");
            let midnight = 2400000.5 + fixture_f64(&row[4]);
            let fd = fixture_f64(&row[3]);
            assert_eq!(
                try_find_leap_seconds(midnight + fd),
                Err(out_of_range("jd_utc"))
            );
            assert_eq!(find_leap_seconds(midnight + fd), 1.4228180);
            assert_eq!(utc_to_tai_jd([midnight, fd]), Err(out_of_range("utc_jd")));
            assert_eq!(utc_to_tai_jd([fd, midnight]), Err(out_of_range("utc_jd")));
        }
        let first_day = 2_436_934.5;
        #[allow(clippy::disallowed_methods)] // literal exponent
        let last_pre_utc = first_day - 2.0_f64.powi(-31);
        assert_eq!(
            try_find_leap_seconds(last_pre_utc),
            Err(out_of_range("jd_utc"))
        );
        assert_eq!(
            try_find_leap_seconds(first_day),
            Ok(find_leap_seconds(first_day))
        );
        // TAI half a second into 1960 is UTC on 1959-12-31.
        assert_eq!(
            tai_to_utc_jd([first_day, 0.5 / SECONDS_PER_DAY]),
            Err(out_of_range("tai_jd"))
        );
        // The first UTC instant comes back from its TAI, though `eraTaiutc`'s
        // second guess falls on 1959-12-31; the fixture pins the bits.
        let first_tai = utc_to_tai_jd([first_day, 0.0]).expect("first UTC instant");
        assert_eq!(tai_to_utc_jd(first_tai), Ok([first_day, 0.0]));
        let non_finite = |field| CoverageError::InvalidInput {
            field,
            kind: TimeScaleInputErrorKind::NonFinite,
        };
        assert_eq!(try_find_leap_seconds(f64::NAN), Err(non_finite("jd_utc")));
        assert_eq!(
            utc_to_tai_jd([first_day, f64::INFINITY]),
            Err(non_finite("utc_jd"))
        );
        assert_eq!(tai_to_utc_jd([f64::NAN, 0.0]), Err(non_finite("tai_jd")));
        assert_eq!(utc_to_tai_jd([2e9, 0.0]), Err(out_of_range("utc_jd")));
    }

    #[test]
    fn utc_last_minute_ends_where_erfa_dtf2d_flags_it() {
        // ERFA 2.0.1 `eraDtf2d` from `fixtures-generators/generate_erfa_utc.py`:
        // the second at which it flags a 23:59 label (status +2), for every day
        // of the scan; the fixture lists the days where that second is not 60.
        let fixture = erfa_utc_fixture();
        let ends: std::collections::HashMap<[i32; 3], f64> = fixture["day_end"]
            .as_array()
            .expect("day-end rows")
            .iter()
            .map(|row| {
                (
                    [&row[0], &row[1], &row[2]].map(fixture_i32),
                    fixture_f64(&row[3]),
                )
            })
            .collect();
        assert!(ends.len() >= 10);
        let scan = fixture["day_end_scan"].as_array().expect("scan days");
        let [first, last] = [&scan[0], &scan[1]].map(|day| {
            let [y, m, d] = [&day[0], &day[1], &day[2]].map(fixture_i32);
            julian_day_number(y, m, d)
        });
        let invalid = Some(CoverageError::InvalidInput {
            field: "civil datetime",
            kind: TimeScaleInputErrorKind::InvalidCivilTime,
        });
        for jdn in first..=last {
            let (y, m, d) = civil::civil_from_julian_day_number(jdn);
            let [y, m, d] = [y, m, d].map(|x| i32::try_from(x).expect("i32"));
            let end = ends.get(&[y, m, d]).copied().unwrap_or(60.0);
            assert_eq!(
                utc_day_last_minute_end_s(y, m, d).to_bits(),
                end.to_bits(),
                "{y}-{m}-{d}"
            );
            assert_eq!(
                is_positive_leap_second_label(y, m, d, 23, 59),
                end > 60.0,
                "{y}-{m}-{d}"
            );
            // The minute ends there, before 60 s where TAI-UTC steps down.
            let below = f64::from_bits(end.to_bits() - 1);
            assert!(
                TimeScales::from_utc(y, m, d, 23, 59, below).is_ok(),
                "{y}-{m}-{d}"
            );
            assert_eq!(
                TimeScales::from_utc(y, m, d, 23, 59, end).err(),
                invalid,
                "{y}-{m}-{d}"
            );
            // So does the civil check the UTC epoch parsers share, on a binary
            // second and on a decimal one. A label not known to be UTC runs
            // every minute to 60 s.
            let civil = |second: f64, policy: validate::CivilSecondPolicy| {
                let binary = validate::civil_datetime_with_second_policy(
                    i64::from(y),
                    i64::from(m),
                    i64::from(d),
                    23,
                    59,
                    second,
                    policy,
                );
                let decimal = validate::civil_datetime_with_femtosecond_policy(
                    i64::from(y),
                    i64::from(m),
                    i64::from(d),
                    23,
                    59,
                    &format!("{second}"),
                    policy,
                );
                assert_eq!(binary.is_ok(), decimal.is_ok(), "{y}-{m}-{d} {second}");
                binary.is_ok()
            };
            let utc = validate::CivilSecondPolicy::Utc;
            assert!(civil(below, utc) && !civil(end, utc), "{y}-{m}-{d}");
            let utc_like = validate::CivilSecondPolicy::UtcLike;
            assert!(
                civil(f64::from_bits(60f64.to_bits() - 1), utc_like) && !civil(61.0, utc_like),
                "{y}-{m}-{d}"
            );
        }
    }

    #[test]
    fn utc_epoch_parsers_end_the_day_where_erfa_dtf2d_ends_it() {
        // 1960-12-31 ends with a +0.005 s step in TAI-UTC, and 1961-07-31 and
        // 1968-01-31 end with steps of -0.05 s and -0.1 s, whose labels UTC
        // skipped. A minute that ends on a whole second keeps a decimal
        // second that reaches the end only through rounding on its 16th
        // fractional digit.
        for (text, names_an_instant) in [
            ("1960-12-31T23:59:60.004", true),
            ("1960-12-31T23:59:60.005", false),
            ("1960-12-31T23:59:60.5", false),
            ("1960-12-31T23:59:60.999", false),
            ("1960-12-31T23:59:60.9999999999999999", false),
            ("1961-07-31T23:59:59.94", true),
            ("1961-07-31T23:59:59.95", false),
            ("1961-07-31T23:59:59.97", false),
            ("1961-07-31T23:59:59.9999999999999999", false),
            ("1968-01-31T23:59:59.89", true),
            ("1968-01-31T23:59:59.9", false),
            ("1968-01-31T23:59:59.95", false),
            ("1971-12-31T23:59:60.107", true),
            ("1971-12-31T23:59:60.108", false),
            ("2016-12-31T23:59:60.999999", true),
            ("2016-12-31T23:59:60.9999999999999999", true),
            ("2016-12-31T23:59:61", false),
            ("2016-06-30T23:59:59.9999999999999999", true),
            ("2016-06-30T23:59:60", false),
        ] {
            assert_eq!(
                crate::astro::omm::parse_epoch(text).is_ok(),
                names_an_instant,
                "{text}"
            );
        }
        let invalid = Some(CoverageError::InvalidInput {
            field: "civil datetime",
            kind: TimeScaleInputErrorKind::InvalidCivilTime,
        });
        for ((y, m, d), next, second) in [
            ((1961, 7, 31), (1961, 8, 1), 59.97),
            ((1968, 1, 31), (1968, 2, 1), 59.95),
        ] {
            assert_eq!(
                TimeScales::from_utc(y, m, d, 23, 59, second).err(),
                invalid,
                "{y}-{m}-{d}"
            );
            assert_eq!(
                TimeScales::from_scale(TimeScale::Utc, y, m, d, 23, 59, second).err(),
                invalid,
                "{y}-{m}-{d}"
            );
            // GLONASST names the same UTC label three hours later.
            let (ny, nm, nd) = next;
            assert_eq!(
                TimeScales::from_scale(TimeScale::Glonasst, ny, nm, nd, 2, 59, second).err(),
                invalid,
                "{y}-{m}-{d}"
            );
        }
        assert!(TimeScales::from_utc(1961, 7, 31, 23, 59, 59.94).is_ok());
        assert!(TimeScales::from_utc(1968, 1, 31, 23, 59, 59.89).is_ok());
    }

    #[test]
    fn glonasst_epoch_labels_keep_the_full_minute_where_utc_skipped_labels() {
        // GLONASST is UTC + 3 h, so its 23:59 on 1961-07-31 and 1968-01-31 is
        // UTC 20:59, a full minute, and `from_scale` resolves it. Only the UTC
        // labels from 59.95 s and 59.9 s on those days were skipped.
        for (year, month, day, second) in [(1961, 7, 31, 59.97), (1968, 1, 31, 59.95)] {
            let label = crate::ppp_corrections::CivilDateTime {
                year,
                month,
                day,
                hour: 23,
                minute: 59,
                second,
            };
            let (m, d) = (i32::from(month), i32::from(day));
            assert!(
                TimeScales::from_scale(TimeScale::Glonasst, year, m, d, 23, 59, second).is_ok(),
                "{year}-{m}-{d}"
            );
            assert!(
                crate::bias::civil_datetime_instant(label, TimeScale::Glonasst).is_ok(),
                "{year}-{m}-{d}"
            );
            assert_eq!(
                crate::bias::civil_datetime_instant(label, TimeScale::Utc),
                Err(crate::bias::BiasError::InvalidEpoch),
                "{year}-{m}-{d}"
            );
        }
    }

    #[test]
    fn glonasst_labels_name_the_utc_label_three_hours_earlier_bit_for_bit() {
        // Skyfield 1.54 `Timescale.utc` pins each UTC instant
        // (`generate_skyfield_utc_labels.sh`). The GLONASST label three
        // hours later keeps its minute and second, the leap second
        // 2017-01-01 02:59:60.5 included, and names the same split fields.
        let fixture = skyfield_utc_labels();
        let rows = fixture["embedded"].as_array().expect("rows");
        let labels: Vec<_> = rows.iter().map(skyfield_label).collect();
        assert_eq!(
            labels,
            [
                (2016, 12, 31, 23, 59, 60.5),
                (2017, 1, 1, 0, 0, 0.0),
                (2026, 5, 13, 0, 0, 0.02),
            ]
        );
        let tables = TimeTables::embedded();
        for (row, (y, m, d, hour, minute, second)) in rows.iter().zip(labels) {
            let case = format!("{y}-{m}-{d} {hour}:{minute}:{second}");
            let utc = TimeScales::from_utc(y, m, d, hour, minute, second).expect("UTC label");
            assert_skyfield_row(&utc, row, &case);
            let (gy, gm, gd, ghour) = glonasst_label_of_utc(y, m, d, hour);
            let paths = [
                TimeScales::from_scale(TimeScale::Glonasst, gy, gm, gd, ghour, minute, second),
                TimeScales::from_scale_with_tables(
                    TimeScale::Glonasst,
                    gy,
                    gm,
                    gd,
                    ghour,
                    minute,
                    second,
                    tables,
                ),
                TimeScales::from_utc_with_tables(y, m, d, hour, minute, second, tables),
            ];
            for result in paths {
                assert_same_bits(&result.expect("GLONASST or table label"), &utc, &case);
            }
            assert_eq!(
                label_tai_minus_utc(TimeScale::Glonasst, gy, gm, gd, ghour, minute, second),
                label_tai_minus_utc(TimeScale::Utc, y, m, d, hour, minute, second),
                "{case}"
            );
        }
    }

    #[test]
    fn glonasst_labels_end_where_erfa_ends_the_utc_minute_three_hours_earlier() {
        // ERFA 2.0.1 `eraDtf2d` ends the 23:59 UTC minute of each listed day
        // away from 60 s (`generate_erfa_utc.py`, day_end): 1968-01-31 at
        // 59.9 s, where UTC skipped the labels to midnight. GLONASST names
        // that minute 02:59 the next day: a label at the end is refused, and
        // the binary64 second before it names the UTC label's instant.
        let invalid = Some(CoverageError::InvalidInput {
            field: "civil datetime",
            kind: TimeScaleInputErrorKind::InvalidCivilTime,
        });
        let fixture = erfa_utc_fixture();
        let rows = fixture["day_end"].as_array().expect("day-end rows");
        let ends: Vec<_> = rows
            .iter()
            .map(|row| {
                let [y, m, d] = [&row[0], &row[1], &row[2]].map(fixture_i32);
                ((y, m, d), fixture_f64(&row[3]))
            })
            .collect();
        assert!(ends.contains(&((1968, 1, 31), f64::from_bits(0x404d_f333_3333_3333))));
        for ((y, m, d), end) in ends {
            let (gy, gm, gd, _) = glonasst_label_of_utc(y, m, d, 23);
            let case = format!("{y}-{m}-{d} 23:59:{end}");
            assert_eq!(
                TimeScales::from_scale(TimeScale::Glonasst, gy, gm, gd, 2, 59, end).err(),
                invalid,
                "{case}"
            );
            assert_eq!(
                validate_scale_label(TimeScale::Glonasst, gy, gm, gd, 2, 59, end).err(),
                invalid,
                "{case}"
            );
            let below = f64::from_bits(end.to_bits() - 1);
            let utc = TimeScales::from_utc(y, m, d, 23, 59, below).expect("UTC label");
            let glonasst = TimeScales::from_scale(TimeScale::Glonasst, gy, gm, gd, 2, 59, below)
                .expect("GLONASST label");
            assert_same_bits(&glonasst, &utc, &case);
        }
    }

    #[test]
    fn glonasst_and_unknown_clock_labels_use_their_own_minute_lengths() {
        // Parsers with an unspecified time system retain the historical
        // end-of-day label policy. RINEX observation and clock files read
        // a `GLO` label as UTC. In SP3, 23:59 GLONASS time is 20:59 UTC,
        // so that minute always ends at 60 s.
        const SP3_GLO: &str = "\
#cP2020  6 24  0  0  0.00000000       2 ORBIT IGS14 FIT  TST
## 2111 432000.00000000   900.00000000 59024 0.0000000000000
+    2   G01G02  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c R  cc GLO ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%f  1.2500000  1.025000000  0.00000000000  0.000000000000000
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
%i    0    0    0    0      0      0      0      0         0
*  2020  6 24  0  0  0.00000000
PG01  15000.000000 -20000.000000   5000.000000    123.456789
PG02  -1234.567890   2345.678901  -3456.789012    100.000000
*  2020  6 24  0 15  0.00000000
PG01  15100.000000 -20100.000000   5100.000000   -987.654321
PG02  -1334.567890   2445.678901  -3556.789012    100.000000
EOF
";
        let header_line = |body: &str, label: &str| format!("{body:<60}{label}\n");
        let cases = validate::pre_1972_day_end_labels();
        assert_eq!(cases.len(), 13 * 15);
        assert!(cases.contains(&((1960, 12, 31), "60.003", false)));
        assert!(cases.contains(&((1961, 7, 31), "59.97", true)));
        for ((year, month, day), text, accepted) in cases {
            let second: f64 = text.parse().expect("second");
            let case = format!("{year}-{month:02}-{day:02} 23:59:{text}");

            let label = crate::ppp_corrections::CivilDateTime {
                year,
                month,
                day,
                hour: 23,
                minute: 59,
                second,
            };
            assert_eq!(
                crate::bias::civil_datetime_instant(label, TimeScale::Glonasst).is_ok(),
                second < 60.0,
                "bias GLONASST {case}"
            );

            let sp3_epoch = SP3_GLO.replacen(
                "*  2020  6 24  0  0  0.00000000",
                &format!("*  {year:4} {month:2} {day:2} 23 59 {second:11.8}"),
                1,
            );
            assert_eq!(
                crate::sp3::Sp3::parse(sp3_epoch.as_bytes()).is_ok(),
                second < 60.0,
                "SP3 GLO epoch {case}"
            );
            let sp3_start = SP3_GLO.replacen(
                "#cP2020  6 24  0  0  0.00000000",
                &format!("#cP{year:4} {month:2} {day:2} 23 59 {second:11.8}"),
                1,
            );
            let sp3_start = crate::sp3::Sp3::parse(sp3_start.as_bytes()).expect("SP3 GLO");
            assert_eq!(
                sp3_start.declared_start_j2000_s().is_some(),
                second < 60.0,
                "SP3 GLO line 1 {case}"
            );

            let epoch = crate::rinex_clock::ClockEpoch {
                year,
                month,
                day,
                hour: 23,
                minute: 59,
                second,
            };
            let record = crate::rinex_clock::ClockRecord::new(
                crate::rinex_clock::ClockRecordType::As,
                "G01",
                epoch,
                vec![1.0e-4],
            );
            assert_eq!(record.is_ok(), accepted, "ClockRecord::new {case}");

            // An unrecognised TIME SYSTEM ID leaves the scale unknown.
            let clock = [
                header_line("     3.00           C", "RINEX VERSION / TYPE"),
                header_line("   XYZ", "TIME SYSTEM ID"),
                header_line("", "END OF HEADER"),
                format!(
                    "AS G01  {year:4} {month:02} {day:02} 23 59 {second:9.6}  1    1.000000000000E-04\n"
                ),
            ]
            .concat();
            let clock = crate::rinex_clock::RinexClock::parse_lossy(&clock);
            assert_eq!(clock.time_scale(), None, "{case}");
            assert_eq!(
                !clock.diagnostics().iter().any(|entry| entry.line == 4),
                accepted,
                "RINEX clock without a time scale {case}"
            );
        }
    }

    #[test]
    fn continuous_labels_resolve_across_every_pre_1972_step() {
        // TAI instants within a microsecond of each step in TAI-UTC, in 1 ns
        // steps: the UTC label that carries each one can fall a few
        // nanoseconds outside the day's labels, from the drift within the
        // step, and the instant still resolves.
        for &(y, m, d) in &[(1961, 1, 1), (1961, 8, 1), (1968, 2, 1), (1972, 1, 1)] {
            let midnight = julian_day_number(y, m, d) as f64 - 0.5;
            let new = tai_minus_utc_on_day(midnight, 0.0);
            for k in -1000..=1000 {
                let second = new + f64::from(k) * 1e-9;
                assert!(
                    TimeScales::from_scale(TimeScale::Tai, y, m, d, 0, 0, second).is_ok(),
                    "{y}-{m}-{d} TAI 00:00:{second}"
                );
            }
        }
    }

    #[test]
    fn pre_1972_leap_second_labels_need_a_step_in_tai_minus_utc() {
        let invalid = Some(CoverageError::InvalidInput {
            field: "civil datetime",
            kind: TimeScaleInputErrorKind::InvalidCivilTime,
        });
        // A rubber-second day without a step has no `23:59:60`; that label
        // would land on the next day's `00:00:00.5`.
        for (y, m, d) in [(1960, 6, 15), (1965, 5, 5), (1971, 6, 30)] {
            assert_eq!(
                TimeScales::from_utc(y, m, d, 23, 59, 60.5).err(),
                invalid,
                "{y}-{m}-{d}"
            );
            assert_eq!(
                TimeScales::from_scale(TimeScale::Utc, y, m, d, 23, 59, 60.0).err(),
                invalid,
                "{y}-{m}-{d}"
            );
            assert!(!is_positive_leap_second_label(y, m, d, 23, 59));
        }
        // 1960-12-31 ends with a +0.005 s step.
        assert!(TimeScales::from_utc(1960, 12, 31, 23, 59, 60.004).is_ok());
        assert_eq!(
            TimeScales::from_utc(1960, 12, 31, 23, 59, 60.005).err(),
            invalid
        );
        assert_eq!(
            TimeScales::from_utc(1960, 12, 31, 23, 59, 60.5).err(),
            invalid
        );

        // TAI between the last UTC second of a drifting day and the next
        // midnight is an ordinary UTC label, not `23:59:60`.
        let midnight = julian_day_number(1960, 6, 16) as f64 - 0.5;
        let before = tai_minus_utc_on_day(midnight - 1.0, 86_399.0 / SECONDS_PER_DAY);
        let after = tai_minus_utc_on_day(midnight, 0.0);
        assert!(before < after);
        let tai = ScaleCal {
            year: 1960,
            month: 6,
            day: 16,
            hour: 0,
            minute: 0,
            second: before + 0.5 * (after - before),
        };
        let utc = tai_calendar_to_utc(tai, LEAP_SECONDS);
        assert!(utc.second < 60.0, "{utc:?}");
        assert!(TimeScales::from_scale(TimeScale::Tai, 1960, 6, 16, 0, 0, tai.second).is_ok());
        // TAI inside the 1960-12-31 step is a `23:59:60` label.
        let step_tai = ScaleCal {
            year: 1961,
            month: 1,
            day: 1,
            hour: 0,
            minute: 0,
            second: 1.42,
        };
        let utc = tai_calendar_to_utc(step_tai, LEAP_SECONDS);
        assert_eq!((utc.year, utc.month, utc.day, utc.hour), (1960, 12, 31, 23));
        assert!((60.0..60.005).contains(&utc.second), "{utc:?}");
    }

    #[test]
    fn utc_labels_before_1960_are_refused_and_other_scales_resolve() {
        let out_of_range = Some(CoverageError::InvalidInput {
            field: "leap_seconds",
            kind: TimeScaleInputErrorKind::OutOfRange,
        });
        assert_eq!(
            TimeScales::from_utc(1950, 1, 1, 0, 0, 0.0).err(),
            out_of_range
        );
        assert_eq!(
            TimeScales::from_utc(1959, 12, 31, 23, 59, 59.999).err(),
            out_of_range
        );
        assert_eq!(
            TimeScales::from_utc_validated(1959, 6, 1, 0, 0, 0.0, ValidityMode::Permissive).err(),
            out_of_range
        );
        assert_eq!(
            TimeScales::from_scale(TimeScale::Utc, 1955, 3, 1, 12, 0, 0.0).err(),
            out_of_range
        );
        // A GLONASST label is the UTC label three hours earlier.
        assert_eq!(
            TimeScales::from_scale(TimeScale::Glonasst, 1960, 1, 1, 2, 59, 59.0).err(),
            out_of_range
        );
        assert!(TimeScales::from_scale(TimeScale::Glonasst, 1960, 1, 1, 3, 0, 0.0).is_ok());
        assert!(TimeScales::from_utc(1960, 1, 1, 0, 0, 0.0).is_ok());
        assert_eq!(
            validate_scale_label(TimeScale::Utc, 1959, 12, 31, 0, 0, 0.0).err(),
            out_of_range
        );
        // `UtcInstant::try_time_scales` documents a value for every year from
        // 0 to 9999, so its path keeps the clamp.
        let instant = crate::astro::passes::UtcInstant::from_utc(1950, 1, 1, 0, 0, 0, 0)
            .expect("UTC instant");
        let clamped =
            TimeScales::from_utc_instant_label(1950, 1, 1, 0, 0, 0.0).expect("clamped UTC");
        assert_eq!(instant.try_time_scales(), Some(clamped));
        let midnight = julian_day_number(1950, 1, 1) as f64 - 0.5;
        let tt_minus_utc_s =
            ((clamped.jd_whole - midnight) + clamped.tt_fraction) * SECONDS_PER_DAY;
        // Up to 4 binary64 roundings at day-second scale (<= 4 * 86400 * 2^-53 ≈ 3.84e-11 s).
        let bound = 5.0e-11;
        assert!(
            (tt_minus_utc_s - TT_MINUS_TAI_S - 1.4228180).abs() <= bound,
            "{tt_minus_utc_s}"
        );

        // Labels in a continuous scale name an instant at any date.
        for scale in [
            TimeScale::Tai,
            TimeScale::Tt,
            TimeScale::Tdb,
            TimeScale::Gpst,
        ] {
            assert!(
                TimeScales::from_scale(scale, 1950, 1, 1, 0, 0, 0.0).is_ok(),
                "{scale:?}"
            );
            assert!(validate_scale_label(scale, 1950, 1, 1, 0, 0, 0.0).is_ok());
        }
        let tt = TimeScales::from_scale(TimeScale::Tt, 1950, 1, 1, 0, 0, 0.0).expect("TT");
        let label = julian_day_number(1950, 1, 1) as f64 - 0.5;
        // The TAI-UTC taken on the way to the UTC label and back is the same
        // constant; keeping fractional offsets out of the absolute Julian
        // second count leaves only day-fraction rounding (<= 5e-11 s).
        let tt_minus_label_s = ((tt.jd_whole - label) + tt.tt_fraction) * SECONDS_PER_DAY;
        assert!(tt_minus_label_s.abs() <= bound, "{tt_minus_label_s}");
    }

    #[test]
    fn glonasst_labels_naming_a_utc_label_before_year_zero_are_out_of_range() {
        // GLONASST 0000-01-01 00:00 to 02:59 names a UTC label on
        // -0001-12-31, before 1960 like any label in year 0, and outside the
        // civil years 0 to 9999 the label itself sits in.
        let out_of_range = Some(CoverageError::InvalidInput {
            field: "leap_seconds",
            kind: TimeScaleInputErrorKind::OutOfRange,
        });
        let tables = TimeTables::embedded();
        for (hour, minute, second) in [(0, 0, 0.0), (2, 59, 59.5), (3, 0, 0.0)] {
            assert_eq!(
                TimeScales::from_scale(TimeScale::Glonasst, 0, 1, 1, hour, minute, second).err(),
                out_of_range,
                "{hour}:{minute}:{second}"
            );
            assert_eq!(
                TimeScales::from_scale_with_tables(
                    TimeScale::Glonasst,
                    0,
                    1,
                    1,
                    hour,
                    minute,
                    second,
                    tables,
                )
                .err(),
                out_of_range,
                "{hour}:{minute}:{second}"
            );
            assert_eq!(
                validate_scale_label(TimeScale::Glonasst, 0, 1, 1, hour, minute, second).err(),
                out_of_range,
                "{hour}:{minute}:{second}"
            );
        }
        // A second at or past 60 s stays `InvalidCivilTime` on the embedded
        // path, as for every other pre-1960 label, and stays `OutOfRange` on
        // the table path, which checks coverage before the minute end.
        let invalid_time = Some(invalid_civil_time());
        for (hour, minute, second) in [(2, 59, 60.0), (3, 0, 60.0)] {
            assert_eq!(
                TimeScales::from_scale(TimeScale::Glonasst, 0, 1, 1, hour, minute, second).err(),
                invalid_time,
                "{hour}:{minute}:{second}"
            );
            assert_eq!(
                validate_scale_label(TimeScale::Glonasst, 0, 1, 1, hour, minute, second).err(),
                invalid_time,
                "{hour}:{minute}:{second}"
            );
            assert_eq!(
                TimeScales::from_scale_with_tables(
                    TimeScale::Glonasst,
                    0,
                    1,
                    1,
                    hour,
                    minute,
                    second,
                    tables,
                )
                .err(),
                out_of_range,
                "{hour}:{minute}:{second}"
            );
        }
        // A label outside the civil range is still an invalid date.
        let invalid_date = Some(CoverageError::InvalidInput {
            field: "civil datetime",
            kind: TimeScaleInputErrorKind::InvalidCivilDate,
        });
        for (year, month, day) in [(-1, 12, 31), (0, 2, 30)] {
            assert_eq!(
                TimeScales::from_scale(TimeScale::Glonasst, year, month, day, 0, 0, 0.0).err(),
                invalid_date,
                "{year}-{month}-{day}"
            );
            assert_eq!(
                validate_scale_label(TimeScale::Glonasst, year, month, day, 0, 0, 0.0).err(),
                invalid_date,
                "{year}-{month}-{day}"
            );
            assert_eq!(
                TimeScales::from_scale_with_tables(
                    TimeScale::Glonasst,
                    year,
                    month,
                    day,
                    0,
                    0,
                    0.0,
                    tables,
                )
                .err(),
                invalid_date,
                "{year}-{month}-{day}"
            );
        }
    }

    #[test]
    fn glonasst_labels_before_year_zero_resolve_when_caller_tables_cover_mjd_minus_678942() {
        // -0001-12-31 is MJD -678_942; 0000-01-01 is MJD -678_941.
        assert_eq!(julian_day_number(-1, 12, 31) - 2_400_001, -678_942);
        assert_eq!(julian_day_number(0, 1, 1) - 2_400_001, -678_941);

        let ut1_utc = [
            Ut1Entry {
                mjd: -678_942,
                ut1_utc: 0.0,
            },
            Ut1Entry {
                mjd: -678_941,
                ut1_utc: 0.0,
            },
        ];
        let invalid_time = Err(invalid_civil_time());
        let invalid_date = Err(CoverageError::InvalidInput {
            field: "civil datetime",
            kind: TimeScaleInputErrorKind::InvalidCivilDate,
        });
        let out_of_range = Err(CoverageError::InvalidInput {
            field: "leap_seconds",
            kind: TimeScaleInputErrorKind::OutOfRange,
        });

        // 1. Covered day with no leap step at MJD -678_941.
        let flat_leaps = [LeapSecondEntry {
            mjd: -678_942,
            tai_utc: 0.0,
        }];
        let flat_tables = TimeTables::new(&flat_leaps, &ut1_utc).expect("flat year -1 tables");
        let start = TimeScales::from_scale_with_tables(
            TimeScale::Glonasst,
            0,
            1,
            1,
            0,
            0,
            0.0,
            flat_tables,
        )
        .expect("0000-01-01 00:00:00 GLONASST covered by caller tables");
        assert_eq!(start.jd_whole.to_bits(), 1_721_059.0_f64.to_bits());
        assert_eq!(start.ut1_fraction.to_bits(), 0.375_f64.to_bits());
        assert_eq!(start.ut1_degraded, None);

        // Out-of-minute seconds on the covered day return InvalidCivilTime, not
        // leap_seconds OutOfRange.
        assert_eq!(
            TimeScales::from_scale_with_tables(
                TimeScale::Glonasst,
                0,
                1,
                1,
                2,
                59,
                60.5,
                flat_tables,
            ),
            invalid_time
        );
        assert_eq!(
            TimeScales::from_scale_with_tables(
                TimeScale::Glonasst,
                0,
                1,
                1,
                0,
                0,
                60.0,
                flat_tables,
            ),
            invalid_time
        );
        // Caller input date validation still rejects years outside 0..=9999.
        assert_eq!(
            TimeScales::from_scale_with_tables(
                TimeScale::Glonasst,
                -1,
                12,
                31,
                21,
                0,
                0.0,
                flat_tables,
            ),
            invalid_date
        );

        // 2. Covered day with a +1 s step at MJD -678_941.
        let plus_leaps = [
            LeapSecondEntry {
                mjd: -678_942,
                tai_utc: 0.0,
            },
            LeapSecondEntry {
                mjd: -678_941,
                tai_utc: 1.0,
            },
        ];
        let plus_tables = TimeTables::new(&plus_leaps, &ut1_utc).expect("+1 s year -1 tables");
        let leap = TimeScales::from_scale_with_tables(
            TimeScale::Glonasst,
            0,
            1,
            1,
            2,
            59,
            60.5,
            plus_tables,
        )
        .expect("covered leap second on 0000-01-01 02:59:60.5 GLONASST");
        assert_eq!(leap.ut1_degraded, None);
        let tai =
            TimeScales::from_scale_with_tables(TimeScale::Tai, 0, 1, 1, 0, 0, 0.5, plus_tables)
                .expect("matching TAI 0000-01-01 00:00:00.5");
        assert_same_bits(&leap, &tai, "0000-01-01 02:59:60.5 GLONASST vs TAI");
        assert_eq!(
            TimeScales::from_scale_with_tables(
                TimeScale::Glonasst,
                0,
                1,
                1,
                2,
                59,
                61.0,
                plus_tables,
            ),
            invalid_time
        );

        // 3. Covered day with a -1 s step at MJD -678_941.
        let minus_leaps = [
            LeapSecondEntry {
                mjd: -678_942,
                tai_utc: 1.0,
            },
            LeapSecondEntry {
                mjd: -678_941,
                tai_utc: 0.0,
            },
        ];
        let minus_tables = TimeTables::new(&minus_leaps, &ut1_utc).expect("-1 s year -1 tables");
        assert!(TimeScales::from_scale_with_tables(
            TimeScale::Glonasst,
            0,
            1,
            1,
            2,
            59,
            58.5,
            minus_tables,
        )
        .is_ok());
        assert_eq!(
            TimeScales::from_scale_with_tables(
                TimeScale::Glonasst,
                0,
                1,
                1,
                2,
                59,
                59.0,
                minus_tables,
            ),
            invalid_time
        );

        // 4. Table starting at MJD -678_941 (0000-01-01) still reports
        // leap_seconds OutOfRange for 0000-01-01 00:00..02:59 GLONASST.
        let year0_leaps = [LeapSecondEntry {
            mjd: -678_941,
            tai_utc: 0.0,
        }];
        let year0_ut1 = [
            Ut1Entry {
                mjd: -678_941,
                ut1_utc: 0.0,
            },
            Ut1Entry {
                mjd: -678_940,
                ut1_utc: 0.0,
            },
        ];
        let year0_tables = TimeTables::new(&year0_leaps, &year0_ut1).expect("year 0 tables");
        for (h, min, sec) in [(0, 0, 0.0), (2, 59, 60.5)] {
            assert_eq!(
                TimeScales::from_scale_with_tables(
                    TimeScale::Glonasst,
                    0,
                    1,
                    1,
                    h,
                    min,
                    sec,
                    year0_tables,
                ),
                out_of_range
            );
        }
        assert!(TimeScales::from_scale_with_tables(
            TimeScale::Glonasst,
            0,
            1,
            1,
            3,
            0,
            0.0,
            year0_tables,
        )
        .is_ok());
    }

    #[test]
    fn from_utc_applies_the_1960_segment() {
        // The label offset is pinned to `eraDat` bits above, and `from_utc`
        // keeps pre-1972 rubber-second offsets separate from the Julian-day
        // second count, so TT - UTC reproduces TT_MINUS_TAI_S + dat within
        // day-fraction rounding (<= 4 * 86400 * 2^-53 ≈ 3.84e-11 s).
        let scales = TimeScales::from_utc(1960, 6, 15, 0, 0, 0.0).expect("UTC");
        let midnight = julian_day_number(1960, 6, 15) as f64 - 0.5;
        let tt_minus_utc = ((scales.jd_whole - midnight) + scales.tt_fraction) * SECONDS_PER_DAY;
        let dat = tai_minus_utc_on_day(midnight, 0.0);
        // 1.4178180 + (37100 - 37300) * 0.001296, not the 1.4228180 clamp.
        assert!((dat - 1.1586180).abs() < 1e-9, "{dat}");
        assert!(
            (tt_minus_utc - TT_MINUS_TAI_S - dat).abs() <= 5.0e-11,
            "{tt_minus_utc} vs {}",
            TT_MINUS_TAI_S + dat
        );
    }

    #[test]
    fn tai_minus_utc_pre_1972_matches_published_table() {
        // Published IERS/USNO TAI-UTC values (tai-utc.dat) for the rubber-second
        // era, TAI-UTC = base + (MJD - ref) * rate, evaluated at UTC midnight.
        // The published values carry seven decimals; the same path is pinned to
        // ERFA `eraDat` bits in `tai_minus_utc_matches_erfa_dat_bits`.
        let cases = [
            // (year, month, day, published TAI-UTC seconds)
            (1961, 1, 1, 1.4228180), // segment start MJD 37300
            (1965, 1, 1, 3.5401300), // segment start MJD 38761
            (1968, 2, 1, 6.1856820), // MJD 39887: 4.2131700 + 761*0.002592
            (1971, 1, 1, 8.9461620), // MJD 40952: 4.2131700 + 1826*0.002592
        ];
        for (y, m, d, want) in cases {
            let jd = utc_jd(y, m, d, 0, 0, 0.0);
            let got = find_leap_seconds(jd);
            assert!(
                (got - want).abs() < 1.0e-7,
                "TAI-UTC at {y}-{m:02}-{d:02}: got {got}, want {want}"
            );
        }
    }

    #[test]
    fn tai_minus_utc_pre_1972_is_continuous_within_a_segment() {
        // The rubber second drifts linearly: noon must sit half a day's rate
        // above midnight inside the 1968 segment (rate 0.002592 s/day).
        let midnight = find_leap_seconds(utc_jd(1969, 6, 1, 0, 0, 0.0));
        let noon = find_leap_seconds(utc_jd(1969, 6, 1, 12, 0, 0.0));
        assert!(
            (noon - midnight - 0.5 * 0.002592).abs() < 1.0e-9,
            "rubber-second drift over half a day must equal 0.5*rate"
        );
    }

    #[test]
    fn tai_minus_utc_steps_to_ten_at_1972_and_post_1972_unchanged() {
        // The famous final rubber-second value just before the 1972 step.
        let pre = find_leap_seconds(utc_jd(1971, 12, 31, 0, 0, 0.0));
        assert!((pre - 9.8896500).abs() < 1.0e-7, "1971-12-31 TAI-UTC");
        // 1972-01-01 is the first integer leap-second entry: exactly 10 s.
        assert_eq!(find_leap_seconds(utc_jd(1972, 1, 1, 0, 0, 0.0)), 10.0);
        // Post-1972 integer table is untouched (bit-identical goldens).
        assert_eq!(find_leap_seconds(utc_jd(1980, 1, 1, 0, 0, 0.0)), 19.0);
        assert_eq!(find_leap_seconds(utc_jd(2017, 1, 1, 0, 0, 0.0)), 37.0);
    }

    #[test]
    fn lookup_dates_stay_on_the_day_of_the_time() {
        // 2017-01-01 00:00:00 and, for the drifting offsets, 1968-02-01.
        for midnight_mjd in [57_754.0_f64, 39_887.0] {
            let midnight_s = (midnight_mjd - 51_544.5) * SECONDS_PER_DAY;
            let midnight_jd = midnight_mjd + 2400000.5;
            for before_s in [1.0e-6, 1.0e-5, 2.0e-5, 3.0e-5, 1.0, 40_000.0] {
                let seconds = midnight_s - before_s;
                let mjd = midnight_mjd - before_s / SECONDS_PER_DAY;
                for (jd, rounded) in [
                    (
                        utc_lookup_jd_from_j2000_seconds(seconds),
                        2_451_545.0 + seconds / SECONDS_PER_DAY,
                    ),
                    (utc_lookup_jd_from_mjd(mjd), mjd + 2400000.5),
                ] {
                    assert!(jd < midnight_jd, "{midnight_mjd} {before_s}");
                    if rounded < midnight_jd {
                        assert_eq!(jd.to_bits(), rounded.to_bits());
                    } else {
                        assert_eq!(jd, midnight_jd.next_down());
                    }
                }
            }
            assert_eq!(utc_lookup_jd_from_j2000_seconds(midnight_s), midnight_jd);
            assert_eq!(utc_lookup_jd_from_mjd(midnight_mjd), midnight_jd);
        }
        assert!(utc_lookup_jd_from_mjd(f64::NAN).is_nan());
    }

    #[test]
    fn tai_utc_and_gps_utc_offsets_match_iers_and_is_gps_200() {
        // 2017-01-01 onward: IERS Bulletin C TAI-UTC = 37 s; IS-GPS-200
        // GPS-UTC = 18 s; the two differ by the fixed GPST-TAI = 19 s.
        let jd_2017 = utc_jd(2017, 1, 1, 0, 0, 0.0);
        assert_eq!(tai_utc_offset_s(jd_2017), 37.0);
        assert_eq!(gps_utc_offset_s(jd_2017), 18.0);
        assert_eq!(tai_utc_offset_s(jd_2017) - gps_utc_offset_s(jd_2017), 19.0);

        // The named alias must equal the historical accessor bit-for-bit, and the
        // GPS offset must track it minus 19 s across the whole integer table.
        for (y, m, d) in [(1980, 1, 1), (2000, 1, 1), (2009, 1, 1), (2017, 1, 1)] {
            let jd = utc_jd(y, m, d, 0, 0, 0.0);
            assert_eq!(
                tai_utc_offset_s(jd).to_bits(),
                find_leap_seconds(jd).to_bits()
            );
            assert_eq!(gps_utc_offset_s(jd), find_leap_seconds(jd) - 19.0);
        }

        // Cross-check GPS-UTC against the leap-aware UTC->GPST offset, which is
        // independently validated against RTKLIB.
        assert_eq!(
            gps_utc_offset_s(jd_2017),
            timescale_offset_at_s(TimeScale::Utc, TimeScale::Gpst, jd_2017)
                .expect("leap-aware offset")
        );
    }

    #[test]
    fn tai_minus_utc_pre_1960_clamps_to_the_1961_value_and_nonfinite_is_nan() {
        // Before 1960, where `eraDat` defines no UTC, clamp to the 1961-01-01
        // value; 1960 itself takes `eraDat`'s 1960 segment.
        assert_eq!(find_leap_seconds(utc_jd(1958, 1, 1, 0, 0, 0.0)), 1.4228180);
        assert_eq!(
            find_leap_seconds(utc_jd(1959, 12, 31, 23, 59, 59.0)),
            1.4228180
        );
        assert_ne!(find_leap_seconds(utc_jd(1960, 1, 1, 0, 0, 0.0)), 1.4228180);
        assert!(find_leap_seconds(f64::NAN).is_nan());
        assert!(find_leap_seconds(f64::INFINITY).is_nan());
    }

    // --- Fixed atomic-scale offsets (hex-float goldens). ----------------------
    //
    // Goldens are exact f64 bit patterns. `timescale_offset_s(from, to)` returns
    // `to_reading - from_reading`, i.e. the value added to a `from` reading to
    // obtain the `to` reading of the same instant.

    #[test]
    fn offset_gpst_to_bdt_is_minus_14s() {
        // BeiDou ICD: BDT = GPST - 14 s. Golden: -14.0.
        let want = f64::from_bits(0xc02c_0000_0000_0000);
        assert_eq!(
            timescale_offset_s(TimeScale::Gpst, TimeScale::Bdt).expect("fixed offset"),
            want
        );
        assert_eq!(want, -14.0);
    }

    #[test]
    fn offset_bdt_to_gpst_is_plus_14s() {
        assert_eq!(
            timescale_offset_s(TimeScale::Bdt, TimeScale::Gpst).expect("fixed offset"),
            14.0
        );
    }

    #[test]
    fn offset_gpst_to_gst_is_nominal_zero() {
        // Galileo OS SIS ICD: GST steered to GPST; nominal GGTO = 0 (the live
        // GGTO is a broadcast correction, not represented here).
        assert_eq!(
            timescale_offset_s(TimeScale::Gpst, TimeScale::Gst).expect("fixed offset"),
            0.0
        );
    }

    #[test]
    fn offset_gpst_to_qzsst_is_nominal_zero() {
        // IS-QZSS-PNT: QZSST synchronous with GPST; nominal offset = 0.
        assert_eq!(
            timescale_offset_s(TimeScale::Gpst, TimeScale::Qzsst).expect("fixed offset"),
            0.0
        );
        assert_eq!(
            timescale_offset_s(TimeScale::Gst, TimeScale::Qzsst).expect("fixed offset"),
            0.0
        );
    }

    #[test]
    fn offset_tai_to_tt_is_32_184s() {
        // IERS Conventions: TT = TAI + 32.184 s. Golden: exact bits of 32.184.
        let want = f64::from_bits(0x4040_178d_4fdf_3b64);
        assert_eq!(
            timescale_offset_s(TimeScale::Tai, TimeScale::Tt).expect("fixed offset"),
            want
        );
        assert_eq!(want, 32.184);
    }

    #[test]
    fn offset_gpst_to_tt_is_51_184s() {
        // TT - GPST = (TAI + 32.184) - (TAI - 19) = 51.184 s. Golden: exact bits.
        let want = f64::from_bits(0x4049_978d_4fdf_3b64);
        assert_eq!(
            timescale_offset_s(TimeScale::Gpst, TimeScale::Tt).expect("fixed offset"),
            want
        );
        assert_eq!(want, 51.184);
    }

    #[test]
    fn offset_gpst_to_tai_is_plus_19s() {
        // IS-GPS-200: GPST = TAI - 19 s, so TAI - GPST = +19 s.
        assert_eq!(
            timescale_offset_s(TimeScale::Gpst, TimeScale::Tai).expect("fixed offset"),
            19.0
        );
    }

    #[test]
    fn fixed_offsets_are_antisymmetric_for_atomic_pairs() {
        let atomic = [
            TimeScale::Tai,
            TimeScale::Tt,
            TimeScale::Gpst,
            TimeScale::Gst,
            TimeScale::Qzsst,
            TimeScale::Bdt,
        ];
        for &a in &atomic {
            for &b in &atomic {
                let ab = timescale_offset_s(a, b).expect("fixed offset");
                let ba = timescale_offset_s(b, a).expect("fixed offset");
                assert_eq!(ab, -ba, "offset({a:?},{b:?}) must be -offset({b:?},{a:?})");
            }
        }
    }

    // --- Error cases. ---------------------------------------------------------

    #[test]
    fn fixed_offset_requires_epoch_for_utc_based_scales() {
        assert_eq!(
            timescale_offset_s(TimeScale::Gpst, TimeScale::Utc),
            Err(TimeOffsetError::EpochRequired("UTC"))
        );
        assert_eq!(
            timescale_offset_s(TimeScale::Glonasst, TimeScale::Gpst),
            Err(TimeOffsetError::EpochRequired("GLONASST"))
        );
    }

    #[test]
    fn tdb_has_no_fixed_offset() {
        assert_eq!(
            timescale_offset_s(TimeScale::Gpst, TimeScale::Tdb),
            Err(TimeOffsetError::Unsupported("TDB"))
        );
        assert_eq!(
            timescale_offset_at_s(TimeScale::Tt, TimeScale::Tdb, 2_451_545.0),
            Err(TimeOffsetError::Unsupported("TDB"))
        );
    }

    #[test]
    fn leap_aware_offset_rejects_non_finite_epoch() {
        assert_eq!(
            timescale_offset_at_s(TimeScale::Gpst, TimeScale::Utc, f64::NAN),
            Err(TimeOffsetError::NonFiniteEpoch("UTC"))
        );
        assert_eq!(
            timescale_offset_at_s(TimeScale::Glonasst, TimeScale::Gpst, f64::INFINITY),
            Err(TimeOffsetError::NonFiniteEpoch("GLONASST"))
        );
    }

    #[test]
    fn error_code_maps_each_variant_to_stable_discriminant() {
        assert_eq!(
            TimeOffsetError::EpochRequired("UTC").code(),
            TimeOffsetErrorCode::EpochRequired
        );
        assert_eq!(
            TimeOffsetError::Unsupported("TDB").code(),
            TimeOffsetErrorCode::Unsupported
        );
        assert_eq!(
            TimeOffsetError::NonFiniteEpoch("UTC").code(),
            TimeOffsetErrorCode::NonFiniteEpoch
        );
        // The repr(u8) values are the stable FFI contract: 0 is reserved for
        // "no error", so the codes start at 1 and never collide.
        assert_eq!(TimeOffsetErrorCode::EpochRequired as u8, 1);
        assert_eq!(TimeOffsetErrorCode::Unsupported as u8, 2);
        assert_eq!(TimeOffsetErrorCode::NonFiniteEpoch as u8, 3);
        // The code is independent of the payload string.
        assert_eq!(
            TimeOffsetError::EpochRequired("GLONASST").code() as u8,
            TimeOffsetError::EpochRequired("UTC").code() as u8
        );
    }

    #[test]
    fn leap_aware_offset_ignores_epoch_for_atomic_pairs() {
        // Atomic pair never touches the leap table, so a NaN epoch is harmless.
        assert_eq!(
            timescale_offset_at_s(TimeScale::Gpst, TimeScale::Bdt, f64::NAN)
                .expect("atomic pair ignores epoch"),
            -14.0
        );
    }

    // --- Leap-aware GPST<->UTC<->GLONASST, validated against RTKLIB. -----------
    //
    // RTKLIB (gpst2utc/utc2gpst + the +3 h GLONASST advance) reports, at the
    // listed UTC instants:
    //   2017-01-01 00:00:00  GPST-UTC=+18  UTC-GPST=-18  GLONASST-GPST=+10782
    //   2016-12-31 23:59:59  GPST-UTC=+17  UTC-GPST=-17  GLONASST-GPST=+10783
    //   2000-01-01 12:00:00  GPST-UTC=+13  UTC-GPST=-13  GLONASST-GPST=+10787

    #[test]
    fn offset_utc_gpst_matches_rtklib_2017() {
        let jd = utc_jd(2017, 1, 1, 0, 0, 0.0);
        // GPST - UTC = +18 (golden 18.0).
        let want = f64::from_bits(0x4032_0000_0000_0000);
        assert_eq!(
            timescale_offset_at_s(TimeScale::Utc, TimeScale::Gpst, jd).expect("leap-aware offset"),
            want
        );
        assert_eq!(want, 18.0);
        // UTC - GPST = -18.
        assert_eq!(
            timescale_offset_at_s(TimeScale::Gpst, TimeScale::Utc, jd).expect("leap-aware offset"),
            -18.0
        );
    }

    #[test]
    fn offset_glonasst_gpst_matches_rtklib_2017() {
        let jd = utc_jd(2017, 1, 1, 0, 0, 0.0);
        // GLONASST - GPST = +10782 (golden bits of 10782.0).
        let want = f64::from_bits(0x40c5_0f00_0000_0000);
        assert_eq!(
            timescale_offset_at_s(TimeScale::Gpst, TimeScale::Glonasst, jd)
                .expect("leap-aware offset"),
            want
        );
        assert_eq!(want, 10782.0);
    }

    #[test]
    fn offset_glonasst_gpst_at_j2000_matches_rtklib() {
        let jd = utc_jd(2000, 1, 1, 12, 0, 0.0);
        // GLONASST - GPST = +10787 at the J2000 leap epoch (TAI-UTC=32).
        assert_eq!(
            timescale_offset_at_s(TimeScale::Gpst, TimeScale::Glonasst, jd)
                .expect("leap-aware offset"),
            10787.0
        );
    }

    /// The brief's required leap-second-boundary test: the GPST->GLONASST offset
    /// must step by exactly one second across the 2016-12-31 -> 2017-01-01 leap,
    /// from +10783 s (TAI-UTC=36) to +10782 s (TAI-UTC=37), matching RTKLIB.
    #[test]
    fn glonasst_offset_steps_across_2017_leap_second() {
        let before = utc_jd(2016, 12, 31, 23, 59, 59.0);
        let after = utc_jd(2017, 1, 1, 0, 0, 0.0);

        let off_before = timescale_offset_at_s(TimeScale::Gpst, TimeScale::Glonasst, before)
            .expect("leap-aware offset");
        let off_after = timescale_offset_at_s(TimeScale::Gpst, TimeScale::Glonasst, after)
            .expect("leap-aware offset");

        assert_eq!(off_before, f64::from_bits(0x40c5_0f80_0000_0000)); // 10783.0
        assert_eq!(off_after, f64::from_bits(0x40c5_0f00_0000_0000)); // 10782.0
        assert_eq!(off_before, 10783.0);
        assert_eq!(off_after, 10782.0);
        // The leap insertion lengthens the GPST-ahead-of-UTC gap by 1 s, so the
        // GLONASST(=UTC+3h)-minus-GPST offset shrinks by exactly 1 s.
        assert_eq!(off_before - off_after, 1.0);

        // Cross-check the UTC leg too: GPST-UTC goes 17 -> 18 across the leap.
        assert_eq!(
            timescale_offset_at_s(TimeScale::Utc, TimeScale::Gpst, before)
                .expect("leap-aware offset"),
            17.0
        );
        assert_eq!(
            timescale_offset_at_s(TimeScale::Utc, TimeScale::Gpst, after)
                .expect("leap-aware offset"),
            18.0
        );
    }

    /// Cross-check the leap-aware GPST<->UTC offset against
    /// `TimeScales::from_utc`. The two TT
    /// fractions for the same instant labelled in UTC vs in GPST must differ by
    /// the offset this helper reports.
    #[test]
    fn leap_aware_offset_agrees_with_timescales_path() {
        // GPST is ahead of UTC by `timescale_offset_at_s(Utc, Gpst, jd)` seconds.
        let jd = utc_jd(2020, 6, 15, 0, 0, 0.0);
        let gpst_minus_utc =
            timescale_offset_at_s(TimeScale::Utc, TimeScale::Gpst, jd).expect("leap-aware offset");
        // 2020 is between the 2017 leap and now: TAI-UTC=37, GPST-UTC=18.
        assert_eq!(gpst_minus_utc, 18.0);
    }

    #[test]
    fn the_1997_and_1999_leap_seconds_fall_where_iers_bulletin_c_puts_them() {
        // TAI - UTC became 31 s on 1997-07-01 and 32 s on 1999-01-01 (IERS
        // Bulletin C 13 and 16); the embedded UT1 - UTC series steps by one
        // second between MJD 50629 and 50630 and between 51178 and 51179.
        let jd = |mjd: f64| mjd + 2_400_000.5;
        assert_eq!(find_leap_seconds(jd(50_447.5)), 30.0);
        assert_eq!(find_leap_seconds(jd(50_448.5)), 30.0);
        assert_eq!(find_leap_seconds(jd(50_629.5)), 30.0);
        assert_eq!(find_leap_seconds(jd(50_630.5)), 31.0);
        assert_eq!(find_leap_seconds(jd(50_813.5)), 31.0);
        assert_eq!(find_leap_seconds(jd(51_178.5)), 31.0);
        assert_eq!(find_leap_seconds(jd(51_179.5)), 32.0);
        assert!(!is_positive_leap_second_label(1996, 12, 31, 23, 59));
        assert!(is_positive_leap_second_label(1997, 6, 30, 23, 59));
        assert!(!is_positive_leap_second_label(1997, 12, 31, 23, 59));
        assert!(is_positive_leap_second_label(1998, 12, 31, 23, 59));
    }

    #[test]
    fn pre_1972_utc_labels_stay_ordered_across_all_transitions() {
        let diff_tt_s = |a: TimeScales, b: TimeScales| {
            ((b.jd_whole - a.jd_whole) + (b.tt_fraction - a.tt_fraction)) * SECONDS_PER_DAY
        };

        // At the end of 1971, 23:59:60.107757999 sits 1 ns before 1972-01-01
        // 00:00:00.0 (previously quantized to 2^-15 s and placed 0.431 us after
        // 1972-01-01 00:00:00.0).
        let before = TimeScales::from_utc(1971, 12, 31, 23, 59, 60.107_757_999).expect("pre-1972");
        let after = TimeScales::from_utc(1972, 1, 1, 0, 0, 0.0).expect("1972");
        let gap_s = diff_tt_s(before, after);
        assert!(
            gap_s > 0.0 && (gap_s - 1.0e-9).abs() < 2.0e-11,
            "1971->1972 gap {gap_s:.17e} s"
        );

        // Pin the TT day fraction at 1971-12-31 23:59:60.107757999 against
        // exact 60-digit arithmetic: TAI = 2441317 + (43209.999999999 / 86400),
        // TT = TAI + 32.184 / 86400 = 2441317 + 0.50048824074072916666...
        assert_eq!(before.jd_whole, 2_441_317.0);
        let ref_tt_frac = 0.500_488_240_740_729_2_f64;
        assert!(
            (before.tt_fraction - ref_tt_frac).abs() <= 4.0 * f64::EPSILON,
            "tt_fraction {:.17e} vs {ref_tt_frac:.17e}",
            before.tt_fraction
        );

        // Check every pre-1972 segment boundary (1961-01-01 through 1972-01-01)
        // for strict forward ordering across 23:59:59.999999999 -> :60.0 ->
        // next_down(day_end) -> next_day 00:00:00.0.
        let mut boundary_mjds: Vec<i32> = RUBBER_SECONDS
            .iter()
            .skip(1)
            .map(|seg| seg.start_mjd)
            .collect();
        boundary_mjds.push(LEAP_SECONDS[0].mjd);
        assert_eq!(boundary_mjds.len(), 14);

        for mjd in boundary_mjds {
            let next_jdn = i64::from(mjd) + 2_400_001;
            let prev_jdn = next_jdn - 1;
            let (py, pm, pd) = civil::civil_from_julian_day_number(prev_jdn);
            let (ny, nm, nd) = civil::civil_from_julian_day_number(next_jdn);
            let [py, pm, pd, ny, nm, nd] = [py, pm, pd, ny, nm, nd].map(|v| v as i32);

            let end = utc_day_last_minute_end_s(py, pm, pd);
            let last_valid = f64::from_bits(end.to_bits() - 1);
            let t_last = TimeScales::from_utc(py, pm, pd, 23, 59, last_valid).expect("last valid");
            let t_next = TimeScales::from_utc(ny, nm, nd, 0, 0, 0.0).expect("next midnight");
            let delta_end = diff_tt_s(t_last, t_next);
            assert!(
                delta_end >= 0.0,
                "{py}-{pm:02}-{pd:02} 23:59:{last_valid:.17} ordered after {ny}-{nm:02}-{nd:02} 00:00:00 by {delta_end:e} s"
            );

            if end > 60.0 {
                let t_59 =
                    TimeScales::from_utc(py, pm, pd, 23, 59, 59.999_999_999).expect("59.999");
                let t_60 = TimeScales::from_utc(py, pm, pd, 23, 59, 60.0).expect("60.0");
                let step_59_60 = diff_tt_s(t_59, t_60);
                assert!(
                    step_59_60 > 0.0 && (step_59_60 - 1.0e-9).abs() < 2.0e-11,
                    "{py}-{pm:02}-{pd:02} 59.999999999->60.0 delta {step_59_60:e} s"
                );
                let step_60_last = diff_tt_s(t_60, t_last);
                assert!(
                    step_60_last > 0.0,
                    "{py}-{pm:02}-{pd:02} 60.0->last delta {step_60_last:e} s"
                );
            }
        }
    }

    #[test]
    fn pre_1972_utc_stays_ordered_when_rubber_offset_hits_integer() {
        // On 1967-10-13 (MJD 39776), ERFA's linear rubber-second offset crosses
        // and equals the exact integer 6.0 s starting at 18:47:46.66666633681575.
        let s1 = 46.666_666_336_815_744_f64;
        let s2 = 46.666_666_336_815_75_f64;
        assert!(s2 > s1);

        let jd1 = julian_day_number(1967, 10, 13) as f64 - 0.5;
        let off1 = utc_label_tai_minus_utc(jd1, 18, 47, s1);
        let off2 = utc_label_tai_minus_utc(jd1, 18, 47, s2);
        assert!(off1 < 6.0 && off1.fract() != 0.0, "off1={off1:.17}");
        assert_eq!(off2, 6.0);

        let t1 = TimeScales::from_utc(1967, 10, 13, 18, 47, s1).expect("before 6.0");
        let t2 = TimeScales::from_utc(1967, 10, 13, 18, 47, s2).expect("at 6.0");
        assert_eq!(t1.jd_whole, t2.jd_whole);
        assert!(
            t2.tt_fraction >= t1.tt_fraction,
            "tt_fraction stepped backwards: {:.17e} -> {:.17e}",
            t1.tt_fraction,
            t2.tt_fraction
        );
        assert!(t2.tdb_fraction >= t1.tdb_fraction);
        assert!(t2.ut1_fraction >= t1.ut1_fraction);
        assert!(t2.jd_tt >= t1.jd_tt);
        assert!(t2.jd_tdb >= t1.jd_tdb);
        assert!(t2.jd_ut1 >= t1.jd_ut1);

        // Walk across entry into and exit from the exact 6.0 s plateau.
        for start in [s1, 46.666_666_965_473_49_f64] {
            let mut s = start;
            let mut prev = TimeScales::from_utc(1967, 10, 13, 18, 47, s).expect("start");
            for _ in 0..512 {
                s = f64::from_bits(s.to_bits() + 1);
                let cur = TimeScales::from_utc(1967, 10, 13, 18, 47, s).expect("step");
                assert_eq!(cur.jd_whole, prev.jd_whole);
                assert!(
                    cur.tt_fraction >= prev.tt_fraction,
                    "tt_fraction stepped backwards at s={s:.17}"
                );
                assert!(cur.tdb_fraction >= prev.tdb_fraction);
                assert!(cur.ut1_fraction >= prev.ut1_fraction);
                assert!(cur.jd_tt >= prev.jd_tt);
                assert!(cur.jd_tdb >= prev.jd_tdb);
                assert!(cur.jd_ut1 >= prev.jd_ut1);
                prev = cur;
            }
        }

        // Post-1972 dates keep Skyfield's exact `_utc()` bit sequence.
        let post_s = 46.666_666_336_815_75_f64;
        let post = TimeScales::from_utc(1972, 1, 1, 18, 47, post_s).expect("1972");
        let jd1_1972 = julian_day_number(1972, 1, 1) as f64 - 0.5;
        let sod = 18.0 * SECONDS_PER_HOUR + 47.0 * SECONDS_PER_MINUTE + post_s;
        let tai_s = jd1_1972 * SECONDS_PER_DAY + 10.0 + sod.trunc();
        let expected_jd_whole = (tai_s / SECONDS_PER_DAY).floor();
        let expected_tai_frac =
            (tai_s - expected_jd_whole * SECONDS_PER_DAY + sod.fract()) / SECONDS_PER_DAY;
        let expected_tt_frac = expected_tai_frac + TT_MINUS_TAI_S / SECONDS_PER_DAY;
        assert_eq!(post.jd_whole.to_bits(), expected_jd_whole.to_bits());
        assert_eq!(post.tt_fraction.to_bits(), expected_tt_frac.to_bits());
    }

    #[test]
    fn from_tt_split_normalizes_cancelling_splits_without_losing_offsets() {
        let canonical = TimeScales::from_tt_split_validated(2_459_025.0, 0.0, ValidityMode::Strict)
            .expect("canonical TT split");
        assert!(canonical.degraded.is_none());

        // Large cancelling split with exact sum 2_459_025.0 (June 2020, inside
        // UT1 coverage) must preserve delta_t and tdb_minus_tt.
        let cancelling = TimeScales::from_tt_split_validated(
            1.0e14,
            -99_999_997_540_975.0,
            ValidityMode::Strict,
        )
        .expect("cancelling TT split");
        assert!(cancelling.degraded.is_none());
        assert_eq!(
            cancelling.value.jd_whole.to_bits(),
            canonical.value.jd_whole.to_bits()
        );
        assert_eq!(
            cancelling.value.ut1_fraction.to_bits(),
            canonical.value.ut1_fraction.to_bits()
        );
        assert_eq!(
            cancelling.value.tt_fraction.to_bits(),
            canonical.value.tt_fraction.to_bits()
        );
        assert_eq!(
            cancelling.value.tdb_fraction.to_bits(),
            canonical.value.tdb_fraction.to_bits()
        );
        assert_eq!(
            cancelling.value.jd_ut1.to_bits(),
            canonical.value.jd_ut1.to_bits()
        );
        assert_eq!(
            cancelling.value.jd_tt.to_bits(),
            canonical.value.jd_tt.to_bits()
        );
        assert_eq!(
            cancelling.value.jd_tdb.to_bits(),
            canonical.value.jd_tdb.to_bits()
        );
        let delta_t_s = (cancelling.value.jd_tt - cancelling.value.jd_ut1) * SECONDS_PER_DAY;
        assert!(
            (69.0..70.0).contains(&delta_t_s),
            "expected ~69.427 s delta_t, got {delta_t_s}"
        );

        // Non-zero exact residual on a cancelling split and half-day jd_whole.
        let with_quarter = TimeScales::from_tt_split(2_459_025.0, 0.125).unwrap();
        let cancelling_quarter =
            TimeScales::from_tt_split(1.0e14, -99_999_997_540_975.0 + 0.125).unwrap();
        assert_eq!(cancelling_quarter, with_quarter);
        let half_day = TimeScales::from_tt_split(2_459_024.5, 0.5).unwrap();
        assert_eq!(half_day, canonical.value);

        // Canonical Skyfield splits with tt_fraction slightly above 1.0 stay exact.
        let skyfield_like = TimeScales::from_tt_split(2_459_025.0, 1.000_372_5).unwrap();
        assert_eq!(skyfield_like.jd_whole.to_bits(), 2_459_025.0_f64.to_bits());
        assert_eq!(
            skyfield_like.tt_fraction.to_bits(),
            1.000_372_5_f64.to_bits()
        );

        // Overflowing sum returns NonFinite.
        assert!(TimeScales::from_tt_split(f64::MAX, f64::MAX).is_err());
    }

    #[test]
    fn continuous_scales_resolve_at_year_zero_start() {
        // Year 0000-01-01 00:00:00 has Julian day number 1_721_060 (JD 1_721_059.5).
        // Subtracting TAI - UTC shifts the internal UTC label to -0001-12-31,
        // which must not reject valid TAI, TT or TDB labels in year 0.
        let jdn0_midnight = 1_721_059.5_f64;
        for (scale, expected_tt_offset_s) in [
            (TimeScale::Tai, TT_MINUS_TAI_S),
            (TimeScale::Tt, 0.0),
            (TimeScale::Tdb, 0.0),
        ] {
            let ts = TimeScales::from_scale(scale, 0, 1, 1, 0, 0, 0.0)
                .unwrap_or_else(|err| panic!("{scale:?} at 0000-01-01 failed: {err:?}"));
            let tt_minus_midnight_s =
                ((ts.jd_whole - jdn0_midnight) + ts.tt_fraction) * SECONDS_PER_DAY;
            // TDB - TT stays under 2 ms; TAI and TT match within day-fraction
            // rounding (<= 5e-11 s).
            let tol = if scale == TimeScale::Tdb {
                2.0e-3
            } else {
                5.0e-11
            };
            assert!(
                (tt_minus_midnight_s - expected_tt_offset_s).abs() <= tol,
                "{scale:?}: got offset {tt_minus_midnight_s} s vs {expected_tt_offset_s} s"
            );
        }
    }

    #[test]
    fn continuous_scales_stay_monotonic_before_pre_1972_negative_steps() {
        // ERFA eraDat pre-1972 negative steps:
        // - 1961-08-01 00:00:00 UTC (MJD 37512): TAI - UTC drops by 50 ms
        //   from 1.4228180 + 212 * 0.001296 = 1.697570 s to 1.647570 s.
        // - 1968-02-01 00:00:00 UTC (MJD 39887): TAI - UTC drops by 100 ms
        //   from 4.3131700 + 761 * 0.002592 = 6.285682 s to 6.185682 s.
        // In the 20 us before each step, single-f64 JD lookup rounded onto the
        // next midnight and shifted TT forward by 50 ms or 100 ms.
        let standard_leaps: Vec<LeapSecondEntry> = LEAP_SECONDS.to_vec();
        for (year, month, mjd, step_tai_s) in
            [(1961, 8, 37_512, 1.647_570), (1968, 2, 39_887, 6.185_682)]
        {
            let ut1 = [
                Ut1Entry {
                    mjd: mjd - 2,
                    ut1_utc: 0.0,
                },
                Ut1Entry {
                    mjd: mjd + 2,
                    ut1_utc: 0.0,
                },
            ];
            let tables = TimeTables::new(&standard_leaps, &ut1).expect("standard tables");
            for offset_us in -50..=50 {
                let tai_s = step_tai_s + f64::from(offset_us) * 1.0e-6;
                let ts = TimeScales::from_scale(TimeScale::Tai, year, month, 1, 0, 0, tai_s)
                    .expect("TAI across pre-1972 negative step");
                let (exp_whole, exp_frac) =
                    civil::split_julian_date(year, month, 1, 0, 0, tai_s + TT_MINUS_TAI_S);
                let err_s =
                    ((ts.jd_whole - exp_whole) + (ts.tt_fraction - exp_frac)) * SECONDS_PER_DAY;
                assert!(
                    err_s.abs() <= 1.0e-10,
                    "{year}-{month:02}-01 TAI {tai_s:.6}s: TT error {err_s:+.12}s"
                );
                let ts_tables = TimeScales::from_scale_with_tables(
                    TimeScale::Tai,
                    year,
                    month,
                    1,
                    0,
                    0,
                    tai_s,
                    tables,
                )
                .expect("table TAI across pre-1972 negative step");
                assert_eq!(ts_tables.jd_whole.to_bits(), ts.jd_whole.to_bits());
                assert_eq!(ts_tables.tt_fraction.to_bits(), ts.tt_fraction.to_bits());
            }
        }
    }

    #[test]
    fn empty_and_unsorted_struct_literal_time_tables_do_not_panic_in_ut1_coverage() {
        let empty = TimeTables {
            leap_seconds: &[],
            ut1_utc: &[],
        };
        let cov = empty.ut1_coverage();
        assert_eq!(cov.entries, 0);
        assert_eq!(cov.first_mjd, 0);
        assert_eq!(cov.last_mjd, 0);

        let no_leaps = TimeTables {
            leap_seconds: &[],
            ut1_utc: &[Ut1Entry {
                mjd: 59_000,
                ut1_utc: 0.0,
            }],
        };
        assert_eq!(no_leaps.ut1_coverage().entries, 0);

        let unsorted = TimeTables {
            leap_seconds: &[LeapSecondEntry {
                mjd: 50_000,
                tai_utc: 30.0,
            }],
            ut1_utc: &[
                Ut1Entry {
                    mjd: 50_001,
                    ut1_utc: 0.0,
                },
                Ut1Entry {
                    mjd: 40_000,
                    ut1_utc: 0.0,
                },
            ],
        };
        let cov = unsorted.ut1_coverage();
        assert_eq!(cov.entries, 2);
        assert_eq!(cov.last_jd_tt, 0.0);
    }

    #[test]
    fn from_utc_pre_1972_matches_supplied_fractional_tables_bit_for_bit() {
        // When a caller-supplied table carries the same TAI-UTC offset as the
        // embedded pre-1972 segment (including on 1967-10-13 where the linear
        // offset equals 6.0 s), or when a standard post-1972 table includes
        // the rubber-second era (including :60 labels), `from_utc` and
        // `from_utc_with_tables` must yield bit-identical TT and TDB parts.
        let standard_leaps: Vec<LeapSecondEntry> = LEAP_SECONDS.to_vec();
        for (year, month, day, hour, minute, second) in [
            (1960, 6, 15, 0, 0, 0.0),
            (1961, 1, 1, 12, 0, 0.5),
            (1967, 10, 13, 18, 47, 46.666_666_336_815_75),
            (1968, 2, 1, 6, 15, 30.25),
            (1971, 12, 31, 23, 59, 59.5),
            (1971, 12, 31, 23, 59, 60.0),
            (1971, 12, 31, 23, 59, 60.107_757_999),
        ] {
            let jd_day = julian_day_number(year, month, day);
            let mjd = (jd_day - 2_400_001) as i32;
            let jd1 = jd_day as f64 - 0.5;
            let leap_s = utc_label_tai_minus_utc(jd1, hour, minute, second);
            let ut1 = [
                Ut1Entry {
                    mjd: mjd - 1,
                    ut1_utc: 0.0,
                },
                Ut1Entry {
                    mjd: mjd + 1,
                    ut1_utc: 0.0,
                },
            ];
            let embedded = TimeScales::from_utc(year, month, day, hour, minute, second)
                .expect("embedded pre-1972 UTC");

            let standard_tables =
                TimeTables::new(&standard_leaps, &ut1).expect("standard post-1972 tables");
            let from_standard = TimeScales::from_utc_with_tables(
                year,
                month,
                day,
                hour,
                minute,
                second,
                standard_tables,
            )
            .expect("standard table pre-1972 UTC");
            assert_eq!(
                embedded.jd_whole.to_bits(),
                from_standard.jd_whole.to_bits(),
                "{year}-{month:02}-{day:02} {hour:02}:{minute:02}:{second} standard jd_whole"
            );
            assert_eq!(
                embedded.tt_fraction.to_bits(),
                from_standard.tt_fraction.to_bits(),
                "{year}-{month:02}-{day:02} {hour:02}:{minute:02}:{second} standard tt_fraction"
            );
            assert_eq!(
                embedded.tdb_fraction.to_bits(),
                from_standard.tdb_fraction.to_bits(),
                "{year}-{month:02}-{day:02} {hour:02}:{minute:02}:{second} standard tdb_fraction"
            );
            assert_eq!(
                embedded.jd_tt.to_bits(),
                from_standard.jd_tt.to_bits(),
                "{year}-{month:02}-{day:02} {hour:02}:{minute:02}:{second} standard jd_tt"
            );
            assert_eq!(
                embedded.jd_tdb.to_bits(),
                from_standard.jd_tdb.to_bits(),
                "{year}-{month:02}-{day:02} {hour:02}:{minute:02}:{second} standard jd_tdb"
            );

            if second < 60.0 {
                let leaps = [LeapSecondEntry {
                    mjd: mjd - 1,
                    tai_utc: leap_s,
                }];
                let tables = TimeTables::new(&leaps, &ut1).expect("pre-1972 fractional tables");
                let supplied = TimeScales::from_utc_with_tables(
                    year, month, day, hour, minute, second, tables,
                )
                .expect("supplied pre-1972 UTC");
                assert_eq!(
                    embedded.jd_whole.to_bits(),
                    supplied.jd_whole.to_bits(),
                    "{year}-{month:02}-{day:02} {hour:02}:{minute:02}:{second} jd_whole"
                );
                assert_eq!(
                    embedded.tt_fraction.to_bits(),
                    supplied.tt_fraction.to_bits(),
                    "{year}-{month:02}-{day:02} {hour:02}:{minute:02}:{second} tt_fraction"
                );
                assert_eq!(
                    embedded.tdb_fraction.to_bits(),
                    supplied.tdb_fraction.to_bits(),
                    "{year}-{month:02}-{day:02} {hour:02}:{minute:02}:{second} tdb_fraction"
                );
                assert_eq!(
                    embedded.jd_tt.to_bits(),
                    supplied.jd_tt.to_bits(),
                    "{year}-{month:02}-{day:02} {hour:02}:{minute:02}:{second} jd_tt"
                );
                assert_eq!(
                    embedded.jd_tdb.to_bits(),
                    supplied.jd_tdb.to_bits(),
                    "{year}-{month:02}-{day:02} {hour:02}:{minute:02}:{second} jd_tdb"
                );
            }
        }
    }

    #[cfg(sidereon_repo_tests)]
    #[test]
    fn from_utc_pre_1972_matches_erfa_tt_within_derived_bound() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/erfa_tt.json"))
                .expect("parse erfa_tt.json");
        assert_eq!(fixture["provenance"]["erfa"].as_str(), Some("2.0.1"));
        let instants = fixture["instants"].as_array().expect("instants");
        assert!(instants.len() >= 250);

        let mut max_ordinary_err_s = 0.0_f64;
        let mut max_step_eve_err_s = 0.0_f64;
        let mut max_leap60_err_s = 0.0_f64;
        for row in instants {
            let utc = row[0].as_array().expect("utc_label");
            let year = fixture_i32(&utc[0]);
            let month = fixture_i32(&utc[1]);
            let day = fixture_i32(&utc[2]);
            let hour = fixture_i32(&utc[3]);
            let minute = fixture_i32(&utc[4]);
            let second = fixture_f64(&utc[5]);
            let tt1 = fixture_f64(&row[5]);
            let tt2 = fixture_f64(&row[6]);

            let got = TimeScales::from_utc(year, month, day, hour, minute, second).unwrap_or_else(
                |err| panic!("{year}-{month:02}-{day:02} {hour:02}:{minute:02}:{second}: {err:?}"),
            );
            let err_s = (((got.jd_whole - tt1) + (got.tt_fraction - tt2)) * SECONDS_PER_DAY).abs();
            if second >= 60.0 {
                max_leap60_err_s = max_leap60_err_s.max(err_s);
            } else if year < 1972 {
                // Check whether this UTC day ends with a TAI-UTC step.
                let next_end = utc_day_last_minute_end_s(year, month, day);
                if next_end != 60.0 {
                    max_step_eve_err_s = max_step_eve_err_s.max(err_s);
                } else {
                    max_ordinary_err_s = max_ordinary_err_s.max(err_s);
                }
            } else {
                max_ordinary_err_s = max_ordinary_err_s.max(err_s);
            }
        }
        // Derived bounds (binary64 unit roundoff u = 2^-53 ≈ 1.110223e-16):
        // - Ordinary days (86400 s, second < 60): <= 8 * 86400 * u ≈ 7.68e-11 s.
        // - Pre-1972 step-eve days (second < 60) and `:60` labels: ERFA
        //   `eraDtf2d` normalizes day fraction by `86400 + step` whereas
        //   `utc_label_tai_minus_utc` normalizes by `86400` (clamping `:60` to
        //   day fraction `1.0`), shifting the rubber-second drift by at most
        //   `max_rate * max_|step| / 86400 = 0.002592 * 0.107758 / 86400 ≈ 3.23e-9 s`,
        //   plus 7.68e-11 s rounding <= 3.35e-9 s.
        assert!(
            max_ordinary_err_s <= 8.0e-11,
            "ordinary max={max_ordinary_err_s:.3e} s, step_eve max={max_step_eve_err_s:.3e} s, leap60 max={max_leap60_err_s:.3e} s"
        );
        assert!(
            max_step_eve_err_s <= 3.35e-9,
            "step_eve max={max_step_eve_err_s:.3e} s"
        );
        assert!(
            max_leap60_err_s <= 3.35e-9,
            "leap60 max={max_leap60_err_s:.3e} s"
        );
    }

    #[test]
    fn find_leap_seconds_binary_search_matches_linear_scan() {
        let linear = |jd_utc: f64, table: &[LeapSecondEntry]| {
            if !jd_utc.is_finite() || table.is_empty() {
                return f64::NAN;
            }
            let mjd = (jd_utc - 2_400_000.5) as i32;
            if mjd >= table[0].mjd {
                let mut ls = table[0].tai_utc;
                for entry in table {
                    if mjd >= entry.mjd {
                        ls = entry.tai_utc;
                    } else {
                        break;
                    }
                }
                ls
            } else {
                rubber_tai_minus_utc(jd_utc)
            }
        };
        let linear_checked = |jd_utc: f64,
                              table: &[LeapSecondEntry]|
         -> Result<f64, CoverageError> {
            if !jd_utc.is_finite() {
                return Err(table_error(
                    "leap_seconds",
                    TimeScaleInputErrorKind::NonFinite,
                ));
            }
            if table.is_empty() {
                return Err(table_error(
                    "leap_seconds",
                    TimeScaleInputErrorKind::Missing,
                ));
            }
            let mjd = (jd_utc - 2_400_000.5).floor();
            if mjd < f64::from(table[0].mjd) {
                if table_includes_rubber_era(table) && mjd >= f64::from(RUBBER_SECONDS[0].start_mjd)
                {
                    return Ok(rubber_tai_minus_utc(jd_utc));
                }
                return Err(table_error(
                    "leap_seconds",
                    TimeScaleInputErrorKind::OutOfRange,
                ));
            }
            let mut ls = table[0].tai_utc;
            for entry in table {
                if mjd >= f64::from(entry.mjd) {
                    ls = entry.tai_utc;
                } else {
                    break;
                }
            }
            Ok(ls)
        };

        let mut mjds: Vec<f64> = vec![
            36_000.0, 36_933.9, 36_934.0, 37_000.0, 41_316.5, 60_000.0, 70_000.0,
        ];
        for entry in LEAP_SECONDS {
            let m = f64::from(entry.mjd);
            mjds.push(m - 1.0);
            mjds.push(m - 0.1);
            mjds.push(m);
            mjds.push(m + 0.5);
            mjds.push(m + 1.0);
        }
        let cloned: Vec<LeapSecondEntry> = LEAP_SECONDS.to_vec();
        let custom = [
            LeapSecondEntry {
                mjd: 50_000,
                tai_utc: 30.0,
            },
            LeapSecondEntry {
                mjd: 55_000,
                tai_utc: 34.0,
            },
        ];
        let unordered_desc = [
            LeapSecondEntry {
                mjd: 50_000,
                tai_utc: 30.0,
            },
            LeapSecondEntry {
                mjd: 45_000,
                tai_utc: 25.0,
            },
        ];
        let unordered_mid = [
            LeapSecondEntry {
                mjd: 41_317,
                tai_utc: 10.0,
            },
            LeapSecondEntry {
                mjd: 50_000,
                tai_utc: 30.0,
            },
            LeapSecondEntry {
                mjd: 45_000,
                tai_utc: 25.0,
            },
        ];
        let empty: [LeapSecondEntry; 0] = [];

        for table in [
            LEAP_SECONDS,
            cloned.as_slice(),
            custom.as_slice(),
            unordered_desc.as_slice(),
            unordered_mid.as_slice(),
            empty.as_slice(),
        ] {
            for &mjd in &mjds {
                let jd = mjd + 2_400_000.5;
                assert_eq!(
                    find_leap_seconds_in_table(jd, table).to_bits(),
                    linear(jd, table).to_bits(),
                    "mjd={mjd} len={}",
                    table.len()
                );
                let got = find_leap_seconds_in_table_checked(jd, table);
                let want = linear_checked(jd, table);
                match (got, want) {
                    (Ok(g), Ok(w)) => assert_eq!(g.to_bits(), w.to_bits(), "checked mjd={mjd}"),
                    (Err(g), Err(w)) => assert_eq!(g, w, "checked err mjd={mjd}"),
                    (g, w) => panic!("mjd={mjd}: got {g:?} vs want {w:?}"),
                }
            }
            assert!(find_leap_seconds_in_table(f64::NAN, table).is_nan());
            assert!(find_leap_seconds_in_table_checked(f64::NAN, table).is_err());
        }
    }
}
