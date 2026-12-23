//! Scale-dependent GPS coordinate time and split day counts.
//!
//! Unlike a scale-locked GPS format that forces every conversion through TAI or
//! GPST, [`GpsCoordSeconds`], [`GpsCoordDays`], and [`ModifiedJulianDateSplit`]
//! measure continuous coordinates in the [`Instant`]'s own [`TimeScale`],
//! analogous to Julian Date and Modified Julian Date:
//!
//! - [`GpsCoordSeconds`]: continuous seconds elapsed since `1980-01-06T00:00:00`
//!   (`JD 2444244.5`, `MJD 44244.0`) in `scale`, split into integer `whole_s`
//!   and sub-second `frac_s` in `[0, 1)` to avoid `f64` cancellation (~240 ns
//!   ULP near `1.45e9 s`).
//! - [`GpsCoordDays`]: continuous days elapsed since `1980-01-06T00:00:00` in
//!   `scale`, split into integer `days` and day `fraction` in `[0, 1)`.
//! - [`ModifiedJulianDateSplit`]: Modified Julian Date (`MJD = JD - 2400000.5`)
//!   in `scale`, split into `mjd_whole` and residual day `fraction`.
//!
//! GNSS week and time-of-week conversions already live in
//! [`crate::astro::time::gnss`] and [`crate::astro::time::GnssWeekTow`] and are
//! not duplicated here.
//!
//! Because these coordinates use uniform 86,400-second days in each instant's
//! own scale, stored UTC or GLONASST `:60` leap-second labels have no unique
//! continuous coordinate and return [`TimeModelError::InvalidInput`]. Convert a
//! UTC leap-second instant to an atomic scale such as [`TimeScale::Gpst`] or
//! [`TimeScale::Tai`] first to read its continuous GPS coordinate.

use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};

use super::civil::{utc_leap_label, J2000_NOON_OFFSET_S, MJD_JD_OFFSET};
use super::exact::{nearest_ratio, ExactSeconds};
use super::iso8601::{f64_to_rational, rational_to_f64_nearest};
use super::model::{Instant, InstantRepr, JulianDateSplit, TimeModelError, TimeScale};
use crate::astro::constants::time::SECONDS_PER_DAY_I64;

/// Julian Date of the GPS epoch (`1980-01-06T00:00:00`).
pub const GPS_EPOCH_JD: f64 = 2_444_244.5;

/// Modified Julian Date of the GPS epoch (`1980-01-06T00:00:00`).
pub const GPS_EPOCH_MJD: i32 = 44_244;

/// Integer Julian Day Number of the GPS epoch calendar day (`1980-01-06`).
pub const GPS_EPOCH_JDN: i64 = 2_444_245;

/// Continuous seconds from the GPS epoch (`1980-01-06T00:00:00`) to J2000
/// (`2000-01-01T12:00:00`).
const GPS_EPOCH_TO_J2000_S: i128 = 630_763_200;

/// Integer MJD of the J2000 civil day (`2000-01-01`).
const J2000_MJD: i128 = 51_544;

/// Nanoseconds in one second.
const NANOS_PER_SECOND: i128 = 1_000_000_000;

/// Nanoseconds in one 86,400-second day.
const NANOS_PER_DAY: i128 = SECONDS_PER_DAY_I64 as i128 * NANOS_PER_SECOND;

/// Maximum whole-day magnitude that keeps `jd_whole` exact on the `*.5`
/// half-integer grid (`2^50` days ≈ 3 × 10^12 years).
const MAX_EXACT_DAYS: i64 = 1_i64 << 50;

/// Maximum whole-second magnitude corresponding to [`MAX_EXACT_DAYS`].
const MAX_EXACT_SECONDS: i64 = (1_i64 << 45) * SECONDS_PER_DAY_I64;

/// Twice [`GPS_EPOCH_JD`] (`2 * 2_444_244.5`) for exact rational arithmetic.
const GPS_EPOCH_TWICE_JD: i64 = 4_888_489;

/// Twice [`MJD_JD_OFFSET`] (`2 * 2_400_000.5`) for exact rational arithmetic.
const MJD_EPOCH_TWICE_JD: i64 = 4_800_001;

fn invalid_input(field: &'static str, reason: &'static str) -> TimeModelError {
    TimeModelError::InvalidInput { field, reason }
}

/// Scale-dependent continuous seconds elapsed since `1980-01-06T00:00:00`
/// (`JD 2444244.5`, `MJD 44244.0`) in [`Self::scale`], split into whole seconds
/// and a sub-second fraction in `[0, 1)`.
///
/// # Example
///
/// ```
/// use sidereon_core::astro::time::{GpsCoordSeconds, Instant, TimeScale};
///
/// let coord = GpsCoordSeconds::new(TimeScale::Tt, 1_234_567_890, 0.123_456_789).unwrap();
/// let instant = Instant::from_gps_coord_seconds_split(coord).unwrap();
/// assert_eq!(instant.scale, TimeScale::Tt);
/// let back = instant.gps_coord_seconds_split().unwrap();
/// assert_eq!(back.whole_s, 1_234_567_890);
/// assert!((back.frac_s - 0.123_456_789).abs() < 1e-11);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct GpsCoordSeconds {
    /// Time scale in which this coordinate is expressed.
    pub scale: TimeScale,
    /// Whole continuous seconds elapsed since `1980-01-06T00:00:00` in `scale`.
    pub whole_s: i64,
    /// Sub-second residual in `[0.0, 1.0)`.
    pub frac_s: f64,
}

impl GpsCoordSeconds {
    /// Construct a split GPS coordinate seconds value.
    ///
    /// Rejects non-finite `frac_s`, `frac_s` outside `[0.0, 1.0)`, and
    /// `whole_s` whose day count cannot be held exactly on a split Julian date.
    pub fn new(scale: TimeScale, whole_s: i64, frac_s: f64) -> Result<Self, TimeModelError> {
        if !frac_s.is_finite() {
            return Err(invalid_input("frac_s", "must be finite"));
        }
        if !(0.0..1.0).contains(&frac_s) {
            return Err(invalid_input("frac_s", "must lie in [0.0, 1.0)"));
        }
        if whole_s.unsigned_abs() > MAX_EXACT_SECONDS as u64 {
            return Err(invalid_input("whole_s", "out of split-Julian-date range"));
        }
        Ok(Self {
            scale,
            whole_s,
            frac_s: if frac_s == 0.0 { 0.0 } else { frac_s },
        })
    }

    /// Split a finite floating-point GPS coordinate seconds value into whole
    /// and fractional seconds without intermediate cancellation.
    pub fn from_seconds(scale: TimeScale, seconds: f64) -> Result<Self, TimeModelError> {
        if !seconds.is_finite() {
            return Err(invalid_input("seconds", "must be finite"));
        }
        let floored = seconds.floor();
        if floored.abs() > MAX_EXACT_SECONDS as f64 {
            return Err(invalid_input("seconds", "out of split-Julian-date range"));
        }
        let exact = f64_to_rational(seconds);
        let whole_bi = exact.floor().to_integer();
        let mut whole_s = whole_bi
            .to_i64()
            .ok_or_else(|| invalid_input("seconds", "out of split-Julian-date range"))?;
        let rem = exact - BigRational::from_integer(whole_bi);
        let mut frac_s = rational_to_f64_nearest(&rem);
        if frac_s >= 1.0 {
            whole_s = whole_s
                .checked_add(1)
                .ok_or_else(|| invalid_input("seconds", "out of split-Julian-date range"))?;
            frac_s = 0.0;
        }
        Self::new(scale, whole_s, frac_s)
    }

    /// Recombine into a single `f64`, rounded once to nearest (ties to even).
    #[must_use]
    pub fn to_seconds(self) -> f64 {
        if self.frac_s == 0.0 {
            return self.whole_s as f64;
        }
        match ExactSeconds::from_f64(self.frac_s) {
            Some(frac) => ExactSeconds::from_integer(i128::from(self.whole_s))
                .add(&frac)
                .to_f64(),
            None => self.whole_s as f64 + self.frac_s,
        }
    }

    /// Convert to a scale-tagged [`Instant`] at full split-Julian-date precision.
    pub fn to_instant(self) -> Result<Instant, TimeModelError> {
        let valid = Self::new(self.scale, self.whole_s, self.frac_s)?;
        let days = valid.whole_s.div_euclid(SECONDS_PER_DAY_I64);
        let rem_s = valid.whole_s.rem_euclid(SECONDS_PER_DAY_I64);
        let mut jd_whole = GPS_EPOCH_JD + days as f64;
        let frac = ExactSeconds::from_f64(valid.frac_s)
            .ok_or_else(|| invalid_input("frac_s", "must be finite"))?;
        let mut day_fraction = ExactSeconds::from_integer(i128::from(rem_s))
            .add(&frac)
            .div_to_f64(SECONDS_PER_DAY_I64 as u64);
        if day_fraction >= 1.0 {
            jd_whole += 1.0;
            day_fraction = 0.0;
        }
        let split = JulianDateSplit::new(jd_whole, day_fraction)?;
        Ok(Instant::from_julian_date(valid.scale, split))
    }

    /// Extract scale-dependent split GPS coordinate seconds from an [`Instant`].
    ///
    /// Returns [`TimeModelError::InvalidInput`] for non-finite splits, instants
    /// outside the representable range, or UTC/GLONASST `:60` leap-second labels.
    ///
    /// Only a `:60` label stored past the boundary it precedes is refused. One that
    /// an SP3 or RINEX clock epoch stores, on the boundary after it with a negative
    /// fraction, is read as the sum of its two parts, one second before the label.
    pub fn from_instant(instant: Instant) -> Result<Self, TimeModelError> {
        match instant.repr {
            InstantRepr::Nanos(nanos) => {
                let gps_nanos = nanos
                    .checked_add(GPS_EPOCH_TO_J2000_S * NANOS_PER_SECOND)
                    .ok_or_else(|| {
                        invalid_input("instant", "nanosecond instant out of GPS coordinate range")
                    })?;
                let whole_s =
                    i64::try_from(gps_nanos.div_euclid(NANOS_PER_SECOND)).map_err(|_| {
                        invalid_input("instant", "nanosecond instant out of GPS coordinate range")
                    })?;
                let sub_ns = gps_nanos.rem_euclid(NANOS_PER_SECOND);
                let frac_s = nearest_ratio(sub_ns, NANOS_PER_SECOND as u128);
                Self::new(instant.scale, whole_s, frac_s)
            }
            InstantRepr::JulianDate(split) => {
                let (days, sec_rat, canonical_frac) = decompose_split_from_epoch(
                    instant.scale,
                    split,
                    GPS_EPOCH_JD,
                    GPS_EPOCH_TWICE_JD,
                )?;
                if let Some(whole_of_day) = canonical_frac.and_then(exact_whole_second_of_day) {
                    let whole_s = days
                        .checked_mul(SECONDS_PER_DAY_I64)
                        .and_then(|s| s.checked_add(whole_of_day))
                        .ok_or_else(|| {
                            invalid_input("instant", "out of GPS coordinate second range")
                        })?;
                    return Self::new(instant.scale, whole_s, 0.0);
                }
                let whole_day_bi = sec_rat.floor().to_integer();
                let whole_of_day = whole_day_bi.to_i64().ok_or_else(|| {
                    invalid_input("instant", "out of GPS coordinate second range")
                })?;
                let rem = sec_rat - BigRational::from_integer(whole_day_bi);
                let mut frac_s = rational_to_f64_nearest(&rem);
                let mut whole_s = days
                    .checked_mul(SECONDS_PER_DAY_I64)
                    .and_then(|s| s.checked_add(whole_of_day))
                    .ok_or_else(|| {
                        invalid_input("instant", "out of GPS coordinate second range")
                    })?;
                if frac_s >= 1.0 {
                    whole_s = whole_s.checked_add(1).ok_or_else(|| {
                        invalid_input("instant", "out of GPS coordinate second range")
                    })?;
                    frac_s = 0.0;
                }
                Self::new(instant.scale, whole_s, frac_s)
            }
        }
    }
}

/// Scale-dependent continuous days elapsed since `1980-01-06T00:00:00`
/// (`JD 2444244.5`, `MJD 44244.0`) in [`Self::scale`], split into whole days
/// and a day fraction in `[0, 1)`.
///
/// # Example
///
/// ```
/// use sidereon_core::astro::time::{GpsCoordDays, Instant, Iso8601Options, TimeScale};
///
/// let j2000 = Instant::parse_iso8601(
///     "2000-01-01T12:00:00",
///     TimeScale::Gpst,
///     Iso8601Options::default(),
/// )
/// .unwrap();
/// let gps_days = j2000.gps_coord_days().unwrap();
/// assert_eq!(gps_days.days, 7_300);
/// assert_eq!(gps_days.fraction, 0.5);
/// assert_eq!(Instant::from_gps_coord_days(gps_days).unwrap(), j2000);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct GpsCoordDays {
    /// Time scale in which this day count is expressed.
    pub scale: TimeScale,
    /// Whole days elapsed since `1980-01-06T00:00:00` in `scale`.
    pub days: i64,
    /// Within-day fraction in `[0.0, 1.0)`.
    pub fraction: f64,
}

impl GpsCoordDays {
    /// Construct a split GPS coordinate day count.
    pub fn new(scale: TimeScale, days: i64, fraction: f64) -> Result<Self, TimeModelError> {
        if !fraction.is_finite() {
            return Err(invalid_input("fraction", "must be finite"));
        }
        if !(0.0..1.0).contains(&fraction) {
            return Err(invalid_input("fraction", "must lie in [0.0, 1.0)"));
        }
        if days.unsigned_abs() > MAX_EXACT_DAYS as u64 {
            return Err(invalid_input("days", "out of split-Julian-date range"));
        }
        Ok(Self {
            scale,
            days,
            fraction: if fraction == 0.0 { 0.0 } else { fraction },
        })
    }

    /// Recombine into a single `f64` day count, rounded once to nearest (ties to even).
    #[must_use]
    pub fn to_days(self) -> f64 {
        if self.fraction == 0.0 {
            return self.days as f64;
        }
        match ExactSeconds::from_f64(self.fraction) {
            Some(frac) => ExactSeconds::from_integer(i128::from(self.days))
                .add(&frac)
                .to_f64(),
            None => self.days as f64 + self.fraction,
        }
    }

    /// Convert to a scale-tagged [`Instant`] at full split-Julian-date precision.
    pub fn to_instant(self) -> Result<Instant, TimeModelError> {
        let valid = Self::new(self.scale, self.days, self.fraction)?;
        let jd_whole = GPS_EPOCH_JD + valid.days as f64;
        let split = JulianDateSplit::new(jd_whole, valid.fraction)?;
        Ok(Instant::from_julian_date(valid.scale, split))
    }

    /// Extract scale-dependent split GPS coordinate days from an [`Instant`].
    ///
    /// Refuses and reads `:60` labels as [`GpsCoordSeconds::from_instant`] does.
    pub fn from_instant(instant: Instant) -> Result<Self, TimeModelError> {
        match instant.repr {
            InstantRepr::Nanos(nanos) => {
                let gps_nanos = nanos
                    .checked_add(GPS_EPOCH_TO_J2000_S * NANOS_PER_SECOND)
                    .ok_or_else(|| {
                        invalid_input("instant", "nanosecond instant out of GPS day range")
                    })?;
                let mut days =
                    i64::try_from(gps_nanos.div_euclid(NANOS_PER_DAY)).map_err(|_| {
                        invalid_input("instant", "nanosecond instant out of GPS day range")
                    })?;
                let rem_ns = gps_nanos.rem_euclid(NANOS_PER_DAY);
                let mut fraction = nearest_ratio(rem_ns, NANOS_PER_DAY as u128);
                if fraction >= 1.0 {
                    days = days
                        .checked_add(1)
                        .ok_or_else(|| invalid_input("instant", "out of GPS day range"))?;
                    fraction = 0.0;
                }
                Self::new(instant.scale, days, fraction)
            }
            InstantRepr::JulianDate(split) => {
                let (mut days, sec_rat, canonical_frac) = decompose_split_from_epoch(
                    instant.scale,
                    split,
                    GPS_EPOCH_JD,
                    GPS_EPOCH_TWICE_JD,
                )?;
                let fraction = if let Some(frac) = canonical_frac {
                    frac
                } else {
                    let day_rat = sec_rat / BigRational::from_integer(SECONDS_PER_DAY_I64.into());
                    let mut f = rational_to_f64_nearest(&day_rat);
                    if f >= 1.0 {
                        days = days
                            .checked_add(1)
                            .ok_or_else(|| invalid_input("instant", "out of GPS day range"))?;
                        f = 0.0;
                    }
                    f
                };
                Self::new(instant.scale, days, fraction)
            }
        }
    }
}

/// Scale-dependent two-part Modified Julian Date (`MJD = JD - 2_400_000.5`)
/// preserving full split-Julian-date precision.
///
/// # Example
///
/// ```
/// use sidereon_core::astro::time::{
///     Instant, Iso8601Options, ModifiedJulianDateSplit, TimeScale,
/// };
///
/// let epoch = Instant::parse_iso8601(
///     "1980-01-06T00:00:00",
///     TimeScale::Gpst,
///     Iso8601Options::default(),
/// )
/// .unwrap();
/// let mjd = epoch.mjd_split().unwrap();
/// assert_eq!(mjd.mjd_whole, 44_244.0);
/// assert_eq!(mjd.fraction, 0.0);
/// assert_eq!(Instant::from_mjd_split(mjd).unwrap(), epoch);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ModifiedJulianDateSplit {
    /// Time scale in which this Modified Julian Date is expressed.
    pub scale: TimeScale,
    /// Whole Modified Julian Day (`0.0` is `1858-11-17T00:00:00`).
    pub mjd_whole: f64,
    /// Residual day fraction relative to `mjd_whole` in `[-1.0, 1.0]`.
    pub fraction: f64,
}

impl ModifiedJulianDateSplit {
    /// Construct a split Modified Julian Date.
    pub fn new(scale: TimeScale, mjd_whole: f64, fraction: f64) -> Result<Self, TimeModelError> {
        if !mjd_whole.is_finite() {
            return Err(invalid_input("mjd_whole", "must be finite"));
        }
        if !fraction.is_finite() {
            return Err(invalid_input("fraction", "must be finite"));
        }
        if !(-1.0..=1.0).contains(&fraction) {
            return Err(invalid_input("fraction", "must be within one residual day"));
        }
        if mjd_whole.abs() > MAX_EXACT_DAYS as f64 {
            return Err(invalid_input("mjd_whole", "out of split-Julian-date range"));
        }
        Ok(Self {
            scale,
            mjd_whole,
            fraction,
        })
    }

    /// Recombine into a single `f64` Modified Julian Date.
    #[must_use]
    pub fn to_mjd(self) -> f64 {
        self.mjd_whole + self.fraction
    }

    /// Convert to a scale-tagged [`Instant`].
    ///
    /// A whole `mjd_whole` keeps a negative `fraction` above -1 as it is. In UTC a
    /// fraction of at most one second below the midnight after an inserted second
    /// then has the bits of the `:60` label of an SP3 or RINEX clock epoch, and
    /// functions that know that form read it as the label.
    /// [`crate::astro::time::instant_from_mjd_split`] carries the fraction into
    /// `[0.0, 1.0)`.
    pub fn to_instant(self) -> Result<Instant, TimeModelError> {
        let valid = Self::new(self.scale, self.mjd_whole, self.fraction)?;
        if valid.mjd_whole.fract() == 0.0 {
            let (jd_whole, fraction) = if valid.fraction == 1.0 {
                // Carry +1.0 day onto the next midnight so UTC integer leap-second
                // MJDs never collide with the internal (day_jd, 1.0) `:60` sentinel.
                (valid.mjd_whole + MJD_JD_OFFSET + 1.0, 0.0)
            } else if valid.fraction == -1.0 {
                (valid.mjd_whole + MJD_JD_OFFSET - 1.0, 0.0)
            } else {
                (
                    valid.mjd_whole + MJD_JD_OFFSET,
                    if valid.fraction == 0.0 {
                        0.0
                    } else {
                        valid.fraction
                    },
                )
            };
            let split = JulianDateSplit::new(jd_whole, fraction)?;
            return Ok(Instant::from_julian_date(valid.scale, split));
        }
        let exact_mjd = f64_to_rational(valid.mjd_whole) + f64_to_rational(valid.fraction);
        let floored = exact_mjd.floor();
        let mut whole_days = floored
            .to_integer()
            .to_i64()
            .ok_or_else(|| invalid_input("mjd_whole", "out of split-Julian-date range"))?;
        let rem = exact_mjd - floored;
        let mut day_fraction = rational_to_f64_nearest(&rem);
        if day_fraction >= 1.0 {
            whole_days = whole_days
                .checked_add(1)
                .ok_or_else(|| invalid_input("mjd_whole", "out of split-Julian-date range"))?;
            day_fraction = 0.0;
        } else if day_fraction == 0.0 {
            day_fraction = 0.0;
        }
        let jd_whole = MJD_JD_OFFSET + whole_days as f64;
        let split = JulianDateSplit::new(jd_whole, day_fraction)?;
        Ok(Instant::from_julian_date(valid.scale, split))
    }

    /// Extract a split Modified Julian Date from an [`Instant`].
    ///
    /// Only a `:60` label stored past the boundary it precedes is refused. One that
    /// an SP3 or RINEX clock epoch stores, on the boundary after it with a negative
    /// fraction, is read as the sum of its two parts, one second before the label.
    /// [`crate::astro::time::instant_to_mjd_split`] refuses both.
    pub fn from_instant(instant: Instant) -> Result<Self, TimeModelError> {
        match instant.repr {
            InstantRepr::Nanos(nanos) => {
                let shifted_ns = nanos
                    .checked_add(i128::from(J2000_NOON_OFFSET_S) * NANOS_PER_SECOND)
                    .ok_or_else(|| {
                        invalid_input("instant", "nanosecond instant out of MJD range")
                    })?;
                let mut mjd_days = J2000_MJD + shifted_ns.div_euclid(NANOS_PER_DAY);
                let rem_ns = shifted_ns.rem_euclid(NANOS_PER_DAY);
                let mut fraction = nearest_ratio(rem_ns, NANOS_PER_DAY as u128);
                if fraction >= 1.0 {
                    mjd_days += 1;
                    fraction = 0.0;
                }
                let mjd_i64 = i64::try_from(mjd_days)
                    .map_err(|_| invalid_input("instant", "out of MJD range"))?;
                Self::new(instant.scale, mjd_i64 as f64, fraction)
            }
            InstantRepr::JulianDate(split) => {
                let (mut mjd_days, sec_rat, canonical_frac) = decompose_split_from_epoch(
                    instant.scale,
                    split,
                    MJD_JD_OFFSET,
                    MJD_EPOCH_TWICE_JD,
                )?;
                let fraction = if let Some(frac) = canonical_frac {
                    frac
                } else {
                    let day_rat = sec_rat / BigRational::from_integer(SECONDS_PER_DAY_I64.into());
                    let mut f = rational_to_f64_nearest(&day_rat);
                    if f >= 1.0 {
                        mjd_days = mjd_days
                            .checked_add(1)
                            .ok_or_else(|| invalid_input("instant", "out of MJD range"))?;
                        f = 0.0;
                    }
                    f
                };
                Self::new(instant.scale, mjd_days as f64, fraction)
            }
        }
    }
}

impl Instant {
    /// Construct an [`Instant`] in `scale` from continuous coordinate seconds
    /// elapsed since `1980-01-06T00:00:00` (`JD 2444244.5`) in `scale`.
    ///
    /// Unlike a scale-locked GPS format, the resulting instant keeps `scale`
    /// unchanged. For sub-microsecond precision at modern epochs (where a
    /// single `f64` near `1.45e9 s` has `~240 ns` ULP), use
    /// [`Self::from_gps_coord_seconds_split`].
    ///
    /// # Example
    ///
    /// ```
    /// use sidereon_core::astro::time::{Instant, TimeScale};
    ///
    /// let t = Instant::from_gps_coord_seconds(TimeScale::Gpst, 1_126_259_462.0).unwrap();
    /// assert_eq!(t.gps_coord_seconds().unwrap().to_bits(), 1_126_259_462.0_f64.to_bits());
    /// ```
    pub fn from_gps_coord_seconds(scale: TimeScale, seconds: f64) -> Result<Self, TimeModelError> {
        GpsCoordSeconds::from_seconds(scale, seconds)?.to_instant()
    }

    /// Continuous coordinate seconds elapsed since `1980-01-06T00:00:00`
    /// (`JD 2444244.5`) in `self.scale`, rounded once to nearest `f64` (ties
    /// to even).
    ///
    /// For full split precision without `f64` cancellation, use
    /// [`Self::gps_coord_seconds_split`]. Refuses non-finite splits and stored
    /// UTC/GLONASST `:60` leap-second labels as [`GpsCoordSeconds::from_instant`]
    /// does.
    pub fn gps_coord_seconds(&self) -> Result<f64, TimeModelError> {
        match self.repr {
            InstantRepr::Nanos(nanos) => {
                let gps_nanos = num_bigint::BigInt::from(nanos)
                    + num_bigint::BigInt::from(GPS_EPOCH_TO_J2000_S)
                        * num_bigint::BigInt::from(NANOS_PER_SECOND);
                let exact = BigRational::new(gps_nanos, num_bigint::BigInt::from(NANOS_PER_SECOND));
                Ok(rational_to_f64_nearest(&exact))
            }
            InstantRepr::JulianDate(split) => {
                let (days, sec_rat, _) = decompose_split_from_epoch(
                    self.scale,
                    split,
                    GPS_EPOCH_JD,
                    GPS_EPOCH_TWICE_JD,
                )?;
                let total = BigRational::from_integer(
                    num_bigint::BigInt::from(days) * num_bigint::BigInt::from(SECONDS_PER_DAY_I64),
                ) + sec_rat;
                Ok(rational_to_f64_nearest(&total))
            }
        }
    }

    /// Construct an [`Instant`] from split [`GpsCoordSeconds`] at full
    /// split-Julian-date precision.
    pub fn from_gps_coord_seconds_split(coord: GpsCoordSeconds) -> Result<Self, TimeModelError> {
        coord.to_instant()
    }

    /// Return this instant's scale-dependent GPS coordinate seconds at full
    /// split precision. See [`GpsCoordSeconds::from_instant`] for `:60` labels.
    pub fn gps_coord_seconds_split(&self) -> Result<GpsCoordSeconds, TimeModelError> {
        GpsCoordSeconds::from_instant(*self)
    }

    /// Construct an [`Instant`] from split [`GpsCoordDays`] at full
    /// split-Julian-date precision.
    pub fn from_gps_coord_days(gps_days: GpsCoordDays) -> Result<Self, TimeModelError> {
        gps_days.to_instant()
    }

    /// Return this instant's scale-dependent days since `1980-01-06T00:00:00`
    /// at full split precision. See [`GpsCoordSeconds::from_instant`] for `:60`
    /// labels.
    pub fn gps_coord_days(&self) -> Result<GpsCoordDays, TimeModelError> {
        GpsCoordDays::from_instant(*self)
    }

    /// Construct an [`Instant`] from a scale-dependent
    /// [`ModifiedJulianDateSplit`], as [`ModifiedJulianDateSplit::to_instant`]
    /// does.
    pub fn from_mjd_split(mjd: ModifiedJulianDateSplit) -> Result<Self, TimeModelError> {
        mjd.to_instant()
    }

    /// Return this instant's scale-dependent [`ModifiedJulianDateSplit`] at
    /// full split precision. See [`ModifiedJulianDateSplit::from_instant`] for
    /// `:60` labels.
    pub fn mjd_split(&self) -> Result<ModifiedJulianDateSplit, TimeModelError> {
        ModifiedJulianDateSplit::from_instant(*self)
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// Decompose a finite, non-leap `JulianDateSplit` into whole days elapsed since
/// `epoch_jd` (a `*.5` civil-midnight anchor represented exactly as
/// `epoch_twice_jd / 2`), exact within-day seconds in `[0, 86400)`, and the
/// canonical `f64` fraction when `split` is already a `*.5` civil-midnight
/// anchor with `fraction in [0, 1)`.
fn decompose_split_from_epoch(
    scale: TimeScale,
    split: JulianDateSplit,
    epoch_jd: f64,
    epoch_twice_jd: i64,
) -> Result<(i64, BigRational, Option<f64>), TimeModelError> {
    if !(split.jd_whole.is_finite() && split.fraction.is_finite()) {
        return Err(invalid_input("instant", "Julian date split must be finite"));
    }
    if utc_leap_label(scale, split).is_some() {
        return Err(invalid_input(
            "instant",
            "leap-second label has no continuous 86400-second coordinate",
        ));
    }
    // Allow a small margin before exact rational decomposition so boundary days
    // at ±MAX_EXACT_DAYS with a non-zero day fraction pass to the exact integer check.
    let approx_days = (split.jd_whole - epoch_jd) + split.fraction;
    if !approx_days.is_finite() || approx_days.abs() > MAX_EXACT_DAYS as f64 + 2.0 {
        return Err(invalid_input("instant", "out of split-Julian-date range"));
    }

    let delta_whole = split.jd_whole - epoch_jd;
    if split.jd_whole.fract().abs() == 0.5
        && delta_whole.fract() == 0.0
        && delta_whole + epoch_jd == split.jd_whole
        && delta_whole.abs() <= MAX_EXACT_DAYS as f64
        && (0.0..1.0).contains(&split.fraction)
    {
        let days = delta_whole as i64;
        let frac = if split.fraction == 0.0 {
            0.0
        } else {
            split.fraction
        };
        let sec_rat = f64_to_rational(frac) * BigRational::from_integer(SECONDS_PER_DAY_I64.into());
        return Ok((days, sec_rat, Some(frac)));
    }

    let epoch_rat = BigRational::new(epoch_twice_jd.into(), 2.into());
    let total_days = f64_to_rational(split.jd_whole) + f64_to_rational(split.fraction) - epoch_rat;
    let floored = total_days.floor();
    let days = floored
        .to_integer()
        .to_i64()
        .ok_or_else(|| invalid_input("instant", "out of split-Julian-date range"))?;
    if days.unsigned_abs() > MAX_EXACT_DAYS as u64 {
        return Err(invalid_input("instant", "out of split-Julian-date range"));
    }
    let rem_days = total_days - floored;
    let sec_rat = rem_days * BigRational::from_integer(SECONDS_PER_DAY_I64.into());
    if sec_rat.is_zero() {
        Ok((days, sec_rat, Some(0.0)))
    } else {
        Ok((days, sec_rat, None))
    }
}

fn exact_whole_second_of_day(fraction: f64) -> Option<i64> {
    if !(0.0..1.0).contains(&fraction) {
        return None;
    }
    let estimate = (fraction * SECONDS_PER_DAY_I64 as f64).round() as i64;
    for delta in [0_i64, -1, 1] {
        let candidate = estimate + delta;
        if (0..SECONDS_PER_DAY_I64).contains(&candidate)
            && nearest_ratio(i128::from(candidate), SECONDS_PER_DAY_I64 as u128).to_bits()
                == fraction.to_bits()
        {
            return Some(candidate);
        }
    }
    None
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::astro::time::Iso8601Options;

    #[test]
    fn gps_coord_origin_and_scale_independence() {
        for scale in [
            TimeScale::Gpst,
            TimeScale::Utc,
            TimeScale::Tai,
            TimeScale::Tt,
            TimeScale::Tdb,
        ] {
            let epoch = Instant::from_gps_coord_seconds(scale, 0.0).unwrap();
            assert_eq!(epoch.scale, scale);
            assert_eq!(
                epoch.gps_coord_seconds().unwrap().to_bits(),
                0.0_f64.to_bits()
            );
            let split = epoch.gps_coord_seconds_split().unwrap();
            assert_eq!(split.scale, scale);
            assert_eq!(split.whole_s, 0);
            assert_eq!(split.frac_s, 0.0);
            let days = epoch.gps_coord_days().unwrap();
            assert_eq!(days.scale, scale);
            assert_eq!(days.days, 0);
            assert_eq!(days.fraction, 0.0);
            let mjd = epoch.mjd_split().unwrap();
            assert_eq!(mjd.scale, scale);
            assert_eq!(mjd.mjd_whole, 44_244.0);
            assert_eq!(mjd.fraction, 0.0);
        }
    }

    #[test]
    fn gps_coord_preserves_exact_integer_seconds_and_sub_nanosecond_split() {
        // Exact integer round-trip at modern epochs (~1.1e9 - 1.5e9 s).
        for secs in [
            0.0,
            -86_400.0,
            630_763_200.0,
            1_126_259_462.0,
            1_234_567_890.0,
            1_450_000_000.0,
        ] {
            let inst = Instant::from_gps_coord_seconds(TimeScale::Gpst, secs).unwrap();
            assert_eq!(
                inst.gps_coord_seconds().unwrap().to_bits(),
                secs.to_bits(),
                "secs={secs}"
            );
        }

        // Split seconds preserve sub-microsecond precision where scalar f64 has ~240 ns ULP.
        let coord = GpsCoordSeconds::new(TimeScale::Tdb, 1_450_000_000, 0.123_456_789_01).unwrap();
        let inst = Instant::from_gps_coord_seconds_split(coord).unwrap();
        let back = inst.gps_coord_seconds_split().unwrap();
        assert_eq!(back.scale, TimeScale::Tdb);
        assert_eq!(back.whole_s, 1_450_000_000);
        assert!((back.frac_s - 0.123_456_789_01).abs() < 5.0e-12);
        assert_eq!(Instant::from_gps_coord_seconds_split(back).unwrap(), inst);
    }

    #[test]
    fn gps_coord_seconds_single_rounding_and_sub_10ps_fidelity() {
        // At |s| >= 65_536.0 (1 ULP >= 2^-36 ≈ 14.552 ps, half-ULP >= 7.276 ps > 4.796 ps),
        // from_gps_coord_seconds -> gps_coord_seconds must recover every f64 bit-for-bit.
        let s = f64::from_bits(0x40f0_0000_0000_0004);
        let inst = Instant::from_gps_coord_seconds(TimeScale::Gpst, s).unwrap();
        assert_eq!(inst.gps_coord_seconds().unwrap().to_bits(), s.to_bits());
        let split = inst.gps_coord_seconds_split().unwrap();
        assert_eq!(split.whole_s, 65_536);
        assert_eq!(split.to_seconds().to_bits(), s.to_bits());
        assert_eq!(Instant::from_gps_coord_seconds_split(split).unwrap(), inst);

        for offset in 0_u64..=16 {
            let pos = f64::from_bits(0x40f0_0000_0000_0000 + offset);
            let pos_inst = Instant::from_gps_coord_seconds(TimeScale::Gpst, pos).unwrap();
            assert_eq!(
                pos_inst.gps_coord_seconds().unwrap().to_bits(),
                pos.to_bits(),
                "pos offset={offset}"
            );
            let neg = -pos;
            let neg_inst = Instant::from_gps_coord_seconds(TimeScale::Gpst, neg).unwrap();
            assert_eq!(
                neg_inst.gps_coord_seconds().unwrap().to_bits(),
                neg.to_bits(),
                "neg offset={offset}"
            );
        }

        // 1961-07-31T23:59:59.949999999997274Z must not snap frac_s up to 0.95.
        let inst_1961 = Instant::from_julian_date(
            TimeScale::Utc,
            JulianDateSplit::new(2_437_511.5, f64::from_bits(0x3feffffec94f918f)).unwrap(),
        );
        let split_1961 = inst_1961.gps_coord_seconds_split().unwrap();
        assert_eq!(split_1961.whole_s, -6_733 * SECONDS_PER_DAY_I64 + 86_399);
        assert!(
            split_1961.frac_s < 0.95,
            "expected frac_s < 0.95, got {}",
            split_1961.frac_s
        );
        assert!((split_1961.frac_s - 0.949_999_999_997_274).abs() < 1.0e-14);
        assert_eq!(
            Instant::from_gps_coord_seconds_split(split_1961).unwrap(),
            inst_1961
        );
    }

    #[test]
    fn mjd_split_and_gps_days_extreme_domain_round_trip() {
        for mjd_whole in [
            -(MAX_EXACT_DAYS as f64),
            (-(MAX_EXACT_DAYS - 1)) as f64,
            (-(MAX_EXACT_DAYS - i64::from(GPS_EPOCH_MJD) + 1)) as f64,
            MAX_EXACT_DAYS as f64,
        ] {
            for fraction in [0.0, 0.5] {
                let mjd = ModifiedJulianDateSplit::new(TimeScale::Tt, mjd_whole, fraction).unwrap();
                let inst = mjd.to_instant().unwrap();
                let back = inst.mjd_split().unwrap();
                assert_eq!(back.scale, TimeScale::Tt);
                assert_eq!(back.mjd_whole.to_bits(), mjd_whole.to_bits());
                assert_eq!(back.fraction.to_bits(), fraction.to_bits());
                assert_eq!(Instant::from_mjd_split(back).unwrap(), inst);
            }
        }

        for days in [-MAX_EXACT_DAYS, MAX_EXACT_DAYS] {
            for fraction in [0.0, 0.5] {
                let gps_days = GpsCoordDays::new(TimeScale::Gpst, days, fraction).unwrap();
                let inst = gps_days.to_instant().unwrap();
                let back = inst.gps_coord_days().unwrap();
                assert_eq!(back.scale, TimeScale::Gpst);
                assert_eq!(back.days, days);
                assert_eq!(back.fraction.to_bits(), fraction.to_bits());
                assert_eq!(Instant::from_gps_coord_days(back).unwrap(), inst);
            }
        }
    }

    #[test]
    fn rejects_nonfinite_and_leap_second_labels() {
        assert!(Instant::from_gps_coord_seconds(TimeScale::Gpst, f64::NAN).is_err());
        assert!(Instant::from_gps_coord_seconds(TimeScale::Gpst, f64::INFINITY).is_err());
        assert!(GpsCoordSeconds::new(TimeScale::Tt, 0, -0.1).is_err());
        assert!(GpsCoordSeconds::new(TimeScale::Tt, 0, 1.0).is_err());
        assert!(GpsCoordDays::new(TimeScale::Tt, 0, 1.0).is_err());

        let leap = Instant::parse_iso8601(
            "2016-12-31T23:59:60Z",
            TimeScale::Utc,
            Iso8601Options::default(),
        )
        .unwrap();
        assert!(leap.gps_coord_seconds().is_err());
        assert!(leap.gps_coord_seconds_split().is_err());
        assert!(leap.gps_coord_days().is_err());
        assert!(leap.mjd_split().is_err());
    }

    #[test]
    fn non_canonical_splits_near_zero_and_negative_binades_preserve_exact_offset() {
        // Near JD 0.5: (0.5 + 1e-10) - 2_444_244.5 == -2_444_244.0 in binary64,
        // so an unguarded fast path would drop the 8.640 us sub-day offset.
        let near_zero = Instant::from_julian_date(
            TimeScale::Gpst,
            JulianDateSplit::new(0.5 + 1.0e-10, 0.0).unwrap(),
        );
        let expected_frac_day = (0.5_f64 + 1.0e-10) - 0.5;
        let expected_frac_s = expected_frac_day * SECONDS_PER_DAY_I64 as f64;
        let gps_days = near_zero.gps_coord_days().unwrap();
        assert_eq!(gps_days.days, -2_444_244);
        assert_eq!(gps_days.fraction.to_bits(), expected_frac_day.to_bits());
        let gps_sec_split = near_zero.gps_coord_seconds_split().unwrap();
        assert_eq!(gps_sec_split.whole_s, -2_444_244 * SECONDS_PER_DAY_I64);
        assert!((gps_sec_split.frac_s - expected_frac_s).abs() < 1.0e-15);
        let mjd = near_zero.mjd_split().unwrap();
        assert_eq!(mjd.mjd_whole.to_bits(), (-2_400_000.0_f64).to_bits());
        assert_eq!(mjd.fraction.to_bits(), expected_frac_day.to_bits());

        // 0.5 + 2e-10 still collapses under subtraction by 2_444_244.5, yet its
        // +17.28 us offset exceeds half an ULP (15.26 us) of scalar -211_182_681_600.0.
        let near_zero_2 = Instant::from_julian_date(
            TimeScale::Gpst,
            JulianDateSplit::new(0.5 + 2.0e-10, 0.0).unwrap(),
        );
        let base_s = (-2_444_244 * SECONDS_PER_DAY_I64) as f64;
        assert_eq!(
            near_zero_2.gps_coord_seconds().unwrap().to_bits(),
            base_s.next_up().to_bits()
        );

        // Extreme negative binade boundary: (-2^50 + epoch_jd - 0.125) - epoch_jd
        // ties to even -2^50 in binary64. With fraction = 0.5 the true offset is
        // -2^50 + 0.375 (not 0.5); with fraction = 0.0 the true offset is
        // -2^50 - 0.125, which lies outside [-MAX_EXACT_DAYS, +MAX_EXACT_DAYS].
        let gps_edge_in = Instant::from_julian_date(
            TimeScale::Gpst,
            JulianDateSplit::new(-(MAX_EXACT_DAYS as f64) + 2_444_244.375, 0.5).unwrap(),
        );
        let gps_edge_days = gps_edge_in.gps_coord_days().unwrap();
        assert_eq!(gps_edge_days.days, -MAX_EXACT_DAYS);
        assert_eq!(gps_edge_days.fraction.to_bits(), 0.375_f64.to_bits());

        let gps_edge_out = Instant::from_julian_date(
            TimeScale::Gpst,
            JulianDateSplit::new(-(MAX_EXACT_DAYS as f64) + 2_444_244.375, 0.0).unwrap(),
        );
        assert!(gps_edge_out.gps_coord_days().is_err());

        let mjd_edge_in = Instant::from_julian_date(
            TimeScale::Tt,
            JulianDateSplit::new(-(MAX_EXACT_DAYS as f64) + 2_400_000.375, 0.5).unwrap(),
        );
        let mjd_edge = mjd_edge_in.mjd_split().unwrap();
        assert_eq!(
            mjd_edge.mjd_whole.to_bits(),
            (-(MAX_EXACT_DAYS as f64)).to_bits()
        );
        assert_eq!(mjd_edge.fraction.to_bits(), 0.375_f64.to_bits());

        let mjd_edge_out = Instant::from_julian_date(
            TimeScale::Tt,
            JulianDateSplit::new(-(MAX_EXACT_DAYS as f64) + 2_400_000.375, 0.0).unwrap(),
        );
        assert!(mjd_edge_out.mjd_split().is_err());

        // Negative binade -2^30: (-1_073_741_823.5).next_up() = -1_073_741_823.5 + 2^-23.
        let neg_binade = Instant::from_julian_date(
            TimeScale::Tt,
            JulianDateSplit::new((-1_073_741_823.5_f64).next_up(), 0.0).unwrap(),
        );
        let expected_2m23 = 1.0_f64 / (1_u64 << 23) as f64;
        let neg_mjd = neg_binade.mjd_split().unwrap();
        assert_eq!(
            neg_mjd.mjd_whole.to_bits(),
            (-1_076_141_824.0_f64).to_bits()
        );
        assert_eq!(neg_mjd.fraction.to_bits(), expected_2m23.to_bits());
        let neg_gps = neg_binade.gps_coord_days().unwrap();
        assert_eq!(neg_gps.days, -1_076_186_068);
        assert_eq!(neg_gps.fraction.to_bits(), expected_2m23.to_bits());
    }

    #[test]
    fn mjd_split_non_integer_to_instant_preserves_subday_and_binade_offsets() {
        // Near MJD 0: 1e-10 + 2_400_000.5 == 2_400_000.5 in binary64, so direct
        // addition would discard the 8.640 us sub-day offset.
        let near_zero = ModifiedJulianDateSplit::new(TimeScale::Tt, 1.0e-10, 0.0).unwrap();
        let near_zero_inst = near_zero.to_instant().unwrap();
        let near_zero_jd = near_zero_inst.julian_date().unwrap();
        assert_eq!(near_zero_jd.jd_whole.to_bits(), MJD_JD_OFFSET.to_bits());
        assert_eq!(near_zero_jd.fraction.to_bits(), 1.0e-10_f64.to_bits());
        let near_zero_back = near_zero_inst.mjd_split().unwrap();
        assert_eq!(near_zero_back.scale, TimeScale::Tt);
        assert_eq!(near_zero_back.mjd_whole.to_bits(), 0.0_f64.to_bits());
        assert_eq!(near_zero_back.fraction.to_bits(), 1.0e-10_f64.to_bits());

        // Near J2000 (MJD 51_544): (51_544 + 1e-10) + 2_400_000.5 == 2_451_544.5
        // in binary64, so direct addition would discard 8.801 us (14 ULPs).
        let j2000_non_int = 51_544.0_f64 + 1.0e-10;
        let expected_j2000_frac = j2000_non_int - 51_544.0;
        let j2000_back = ModifiedJulianDateSplit::new(TimeScale::Tt, j2000_non_int, 0.0)
            .unwrap()
            .to_instant()
            .unwrap()
            .mjd_split()
            .unwrap();
        assert_eq!(j2000_back.mjd_whole.to_bits(), 51_544.0_f64.to_bits());
        assert_eq!(j2000_back.fraction.to_bits(), expected_j2000_frac.to_bits());

        let j2000_plus_quarter = ModifiedJulianDateSplit::new(TimeScale::Tt, j2000_non_int, 0.25)
            .unwrap()
            .to_instant()
            .unwrap()
            .mjd_split()
            .unwrap();
        assert_eq!(
            j2000_plus_quarter.mjd_whole.to_bits(),
            51_544.0_f64.to_bits()
        );
        assert_eq!(
            j2000_plus_quarter.fraction.to_bits(),
            (0.25 + expected_j2000_frac).to_bits()
        );

        // Positive binade boundary: (2^50 - 0.125) + 2_400_000.5 ties to even
        // 2^50 + 2_400_000.5 (+3 hours shift). With fraction = 1.0 (exact MJD
        // 2^50 + 0.875), direct addition shifts to 2^50 + 1.0 and fails mjd_split().
        let edge = (MAX_EXACT_DAYS as f64) - 0.125;
        let edge_zero = ModifiedJulianDateSplit::new(TimeScale::Tt, edge, 0.0)
            .unwrap()
            .to_instant()
            .unwrap()
            .mjd_split()
            .unwrap();
        assert_eq!(
            edge_zero.mjd_whole.to_bits(),
            ((MAX_EXACT_DAYS - 1) as f64).to_bits()
        );
        assert_eq!(edge_zero.fraction.to_bits(), 0.875_f64.to_bits());

        let edge_one = ModifiedJulianDateSplit::new(TimeScale::Tt, edge, 1.0)
            .unwrap()
            .to_instant()
            .unwrap()
            .mjd_split()
            .unwrap();
        assert_eq!(
            edge_one.mjd_whole.to_bits(),
            (MAX_EXACT_DAYS as f64).to_bits()
        );
        assert_eq!(edge_one.fraction.to_bits(), 0.875_f64.to_bits());

        // Negative binade boundary and exact day-carry / cancellation cases.
        let neg_edge = -(MAX_EXACT_DAYS as f64) + 0.125;
        let neg_back = ModifiedJulianDateSplit::new(TimeScale::Tt, neg_edge, 0.0)
            .unwrap()
            .to_instant()
            .unwrap()
            .mjd_split()
            .unwrap();
        assert_eq!(
            neg_back.mjd_whole.to_bits(),
            (-(MAX_EXACT_DAYS as f64)).to_bits()
        );
        assert_eq!(neg_back.fraction.to_bits(), 0.125_f64.to_bits());

        let carry_day = ModifiedJulianDateSplit::new(TimeScale::Tt, 0.5, 0.5_f64.next_down())
            .unwrap()
            .to_instant()
            .unwrap()
            .mjd_split()
            .unwrap();
        assert_eq!(carry_day.mjd_whole.to_bits(), 1.0_f64.to_bits());
        assert_eq!(carry_day.fraction.to_bits(), 0.0_f64.to_bits());

        let cancel_half = ModifiedJulianDateSplit::new(TimeScale::Tt, 51_544.5, -0.5)
            .unwrap()
            .to_instant()
            .unwrap()
            .mjd_split()
            .unwrap();
        assert_eq!(cancel_half.mjd_whole.to_bits(), 51_544.0_f64.to_bits());
        assert_eq!(cancel_half.fraction.to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn mjd_split_integer_unit_fraction_carries_across_utc_leap_days() {
        use crate::astro::time::{CdsDayWidth, CdsEpoch, CdsSubmillis, CdsSubmillisResolution};

        // Integer UTC leap-second and pre-1972 positive-step MJDs with fraction = 1.0
        // represent the following midnight, never a stored `:60` leap-second sentinel.
        for (mjd_day, expected_iso, expected_gps_days, expected_cds_days) in [
            (57_753.0, "2017-01-01T00:00:00Z", 13_510_i64, 21_550_u32),
            (37_299.0, "1961-01-01T00:00:00Z", -6_944, 1_096),
            (41_316.0, "1972-01-01T00:00:00Z", -2_927, 5_113),
            (41_498.0, "1972-07-01T00:00:00Z", -2_745, 5_295),
        ] {
            let inst = ModifiedJulianDateSplit::new(TimeScale::Utc, mjd_day, 1.0)
                .unwrap()
                .to_instant()
                .unwrap();
            let equiv_half = ModifiedJulianDateSplit::new(TimeScale::Utc, mjd_day + 0.5, 0.5)
                .unwrap()
                .to_instant()
                .unwrap();
            let equiv_next = ModifiedJulianDateSplit::new(TimeScale::Utc, mjd_day + 1.0, 0.0)
                .unwrap()
                .to_instant()
                .unwrap();
            assert_eq!(inst, equiv_half, "mjd_day={mjd_day}");
            assert_eq!(inst, equiv_next, "mjd_day={mjd_day}");
            assert_eq!(
                inst.to_iso8601(0).unwrap(),
                expected_iso,
                "mjd_day={mjd_day}"
            );

            let mjd_back = inst.mjd_split().unwrap();
            assert_eq!(mjd_back.scale, TimeScale::Utc);
            assert_eq!(mjd_back.mjd_whole.to_bits(), (mjd_day + 1.0).to_bits());
            assert_eq!(mjd_back.fraction.to_bits(), 0.0_f64.to_bits());

            let gps_days = inst.gps_coord_days().unwrap();
            assert_eq!(gps_days.scale, TimeScale::Utc);
            assert_eq!(gps_days.days, expected_gps_days);
            assert_eq!(gps_days.fraction.to_bits(), 0.0_f64.to_bits());

            let gps_sec_split = inst.gps_coord_seconds_split().unwrap();
            assert_eq!(
                gps_sec_split.whole_s,
                expected_gps_days * SECONDS_PER_DAY_I64
            );
            assert_eq!(gps_sec_split.frac_s.to_bits(), 0.0_f64.to_bits());
            assert_eq!(
                inst.gps_coord_seconds().unwrap().to_bits(),
                ((expected_gps_days * SECONDS_PER_DAY_I64) as f64).to_bits()
            );

            let cds = inst
                .to_ccsds_cds(
                    CdsEpoch::Standard1958,
                    CdsDayWidth::Bits16,
                    CdsSubmillisResolution::None,
                )
                .unwrap();
            assert_eq!(cds.days, expected_cds_days);
            assert_eq!(cds.millis_of_day, 0);
            assert_eq!(cds.sub_millis, CdsSubmillis::None);
        }

        // Negative unit fraction normalizes onto the preceding midnight.
        let prev_day = ModifiedJulianDateSplit::new(TimeScale::Utc, 57_754.0, -1.0)
            .unwrap()
            .to_instant()
            .unwrap();
        assert_eq!(prev_day.to_iso8601(0).unwrap(), "2016-12-31T00:00:00Z");
        let prev_mjd = prev_day.mjd_split().unwrap();
        assert_eq!(prev_mjd.mjd_whole.to_bits(), 57_753.0_f64.to_bits());
        assert_eq!(prev_mjd.fraction.to_bits(), 0.0_f64.to_bits());

        // Extreme integer carries stay exact on the *.5 Julian-date grid.
        let max_carry =
            ModifiedJulianDateSplit::new(TimeScale::Tt, (MAX_EXACT_DAYS - 1) as f64, 1.0)
                .unwrap()
                .to_instant()
                .unwrap()
                .mjd_split()
                .unwrap();
        assert_eq!(
            max_carry.mjd_whole.to_bits(),
            (MAX_EXACT_DAYS as f64).to_bits()
        );
        assert_eq!(max_carry.fraction.to_bits(), 0.0_f64.to_bits());

        let min_carry =
            ModifiedJulianDateSplit::new(TimeScale::Tt, (-(MAX_EXACT_DAYS - 1)) as f64, -1.0)
                .unwrap()
                .to_instant()
                .unwrap()
                .mjd_split()
                .unwrap();
        assert_eq!(
            min_carry.mjd_whole.to_bits(),
            (-(MAX_EXACT_DAYS as f64)).to_bits()
        );
        assert_eq!(min_carry.fraction.to_bits(), 0.0_f64.to_bits());

        // Small negative residual on an integer MJD keeps full split precision.
        let tiny_neg = ModifiedJulianDateSplit::new(TimeScale::Tt, 51_544.0, -1.0e-18)
            .unwrap()
            .to_instant()
            .unwrap();
        assert_eq!(
            tiny_neg.to_iso8601(15).unwrap(),
            "1999-12-31T23:59:59.999999999999914"
        );
    }
}
