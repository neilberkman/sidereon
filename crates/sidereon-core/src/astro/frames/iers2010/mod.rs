//! IERS 2010 Earth orientation from a caller-supplied daily EOP series.
//!
//! The reference is Orekit 13.1.10's raw CIRF, TIRF and ITRF providers and
//! Hipparchus 4.0.3. The IAU 2006/2000A celestial pole and CIO series are IERS
//! tables 5.2a, 5.2b and 5.2d. Table 5.2e supplies the GMST polynomial used
//! with TT in the subdaily EOP model (tables 8.2 and 8.3). The accompanying
//! term order preserves the compiled Poisson series' accumulation order.
//! The Orekit and Hipparchus notices are in the crate's third-party notices.
//!
//! Raw evaluation is date-deterministic. Orekit's factory frames interpolate
//! and shift CIRF rotations, and interpolate tidal corrections on a separate
//! grid. Each cache slot anchors its grid to the epoch that initializes it.
//! Across the reference epochs the factory and raw orientations differ by at
//! most 1.36e-13 rad in rotation and 7.17e-12 rad/s in rotation rate.
//!
//! Strict validity requires the epoch to lie in the closed EOP interval.
//! Permissive evaluation uses Orekit's direct subdaily pole, UT1 and LOD
//! corrections with a zero daily baseline and zero celestial pole offsets.
//! An empty series uses that fallback at every epoch and reports
//! [`DegradeReason::BeforeCoverage`]. With one to three entries, interpolation uses the
//! available samples. At the origin and on the negative X axis, the CIRF
//! quaternion is the continuous limit of Orekit's formula. The CIP must lie
//! on the visible unit hemisphere. State transforms use exponent-separated
//! arithmetic if an intermediate overflows. TAI, TT, UT1 and TDB dates must
//! fit in the signed 64-bit whole seconds of Orekit's date representation.
//! The TDB entry point uses the crate's TT–TDB convention. UTC MJD with
//! seconds of day preserves precision across distant epochs and leap seconds.
//! Leap labels in a positive UTC step are measured as elapsed TAI seconds
//! from 23:59:59, including during the pre-1972 UTC drifts.

pub(crate) mod date;
pub(crate) mod rotation;
mod series;
pub(crate) use series::solid_tide_arguments;

use self::date::Offset;
use self::rotation::{Rotation, Transform};
use super::orientation::{invalid_input, EarthOrientation, EarthOrientationProvider};
use super::transforms::{FrameTransformError, PolarMotion};
use crate::astro::constants::time::{
    DAYS_PER_JULIAN_CENTURY, J2000_JD, SECONDS_PER_DAY, SECONDS_PER_DAY_I64,
};
use crate::astro::math::fast_math::linear_combination_3;
use crate::astro::time::model::{Instant, TimeScale};
use crate::astro::time::scales::{tdb_minus_tt_seconds, LeapSecondEntry, TimeScales};
use crate::astro::time::{DegradeReason, ValidityMode};

const DAY: f64 = SECONDS_PER_DAY;
const CENTURY: f64 = DAYS_PER_JULIAN_CENTURY * DAY;
const ARCSEC_TO_RAD: f64 = std::f64::consts::TAU / 1_296_000.0;
const TT_MINUS_TAI: Offset = Offset::millis(32_184);
const ERA_0: f64 = std::f64::consts::TAU * 0.7790572732640;
const ERA_1A: f64 = std::f64::consts::TAU / DAY;
const ERA_1B: f64 = ERA_1A * 0.00273781191135448;

fn earth_rotation_angle(tai: f64, scale_minus_tai: f64) -> f64 {
    let whole_days =
        (tai as i128 / i128::from(SECONDS_PER_DAY_I64) * i128::from(SECONDS_PER_DAY_I64)) as f64;
    let remainder = (tai - whole_days) + scale_minus_tai;
    ERA_0 + ERA_1A * remainder + ERA_1B * (whole_days + remainder)
}

fn date_range(field: &'static str) -> FrameTransformError {
    invalid_input(field, "outside the representable date range")
}

/// Daily Earth orientation at midnight UTC, with IAU 2006/2000A corrections.
///
/// `lod_s`, `dx_arcsec` and `dy_arcsec` can be missing, as they are in the
/// predicted rows of IERS files: the field then holds [`Self::MISSING`].
/// [`Self::lod`] and [`Self::celestial_pole_offsets`] read them as `Option`. A
/// sample with a missing value is not equal to itself, because NaN is not.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Iers2010EopSample {
    /// UTC Modified Julian Date.
    pub mjd_utc: i32,
    /// Pole x coordinate, arcseconds.
    pub xp_arcsec: f64,
    /// Pole y coordinate, arcseconds.
    pub yp_arcsec: f64,
    /// UT1 minus UTC, seconds.
    pub ut1_minus_utc_s: f64,
    /// Excess length of day, seconds, or [`Self::MISSING`].
    pub lod_s: f64,
    /// Celestial intermediate pole X correction, arcseconds, or
    /// [`Self::MISSING`].
    pub dx_arcsec: f64,
    /// Celestial intermediate pole Y correction, arcseconds, or
    /// [`Self::MISSING`].
    pub dy_arcsec: f64,
    /// Optional pole x and y rates in radians per second. Missing rates are
    /// differentiated from the neighboring daily pole coordinates.
    pub pole_rates_rad_s: Option<[f64; 2]>,
}

impl Iers2010EopSample {
    /// The mark of a missing `lod_s`, `dx_arcsec` or `dy_arcsec`: NaN, never
    /// zero. Any NaN in these fields counts as missing.
    pub const MISSING: f64 = f64::NAN;

    /// Excess length of day, seconds, or `None` if it is missing.
    #[must_use]
    pub fn lod(&self) -> Option<f64> {
        (!self.lod_s.is_nan()).then_some(self.lod_s)
    }

    /// Celestial intermediate pole corrections `[dX, dY]`, arcseconds, or `None`
    /// if either is missing.
    #[must_use]
    pub fn celestial_pole_offsets(&self) -> Option<[f64; 2]> {
        let offsets = [self.dx_arcsec, self.dy_arcsec];
        (!offsets.iter().any(|v| v.is_nan())).then_some(offsets)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Sample {
    epoch: Offset,
    values: [f64; 6],
    /// `false` if the row lacks its celestial pole offsets; `values` then holds
    /// zeros for them, which no evaluation reads.
    has_pole_offsets: bool,
    pole_rates: Option<[f64; 2]>,
}

/// CIO-based GCRF to ITRF provider using IERS 2010 daily EOP and subdaily tides.
///
/// An input or derived date outside the signed 64-bit whole-second range
/// returns [`FrameTransformError::InvalidInput`].
///
/// A row may lack its length of day or its celestial pole offsets, see
/// [`Iers2010EopSample::MISSING`]. A missing length of day is
/// `-86400 s * d(UT1 - TAI)/dt` of the cubic through the neighbouring daily
/// `UT1 - UTC` values, as missing pole rates come from the neighbouring pole
/// coordinates. Missing pole offsets have no such source: an epoch on a row
/// without them, or next to one, is refused with
/// [`FrameTransformError::InvalidInput`] and the field `dx_arcsec, dy_arcsec`.
/// [`MissingFieldPolicy::Zero`](crate::astro::time::eop::MissingFieldPolicy::Zero)
/// in the conversion of the file reads them as 0 instead.
/// The offsets of a refused epoch are a few tenths of a milliarcsecond;
/// [`crate::astro::frames::iau2006::Iau2006Rotation`] reads `UT1 - UTC` and the
/// pole of such rows without them.
#[derive(Debug, Clone, PartialEq)]
pub struct Iers2010EarthOrientationProvider {
    samples: Box<[Sample]>,
    validity: ValidityMode,
    leap_seconds: Option<Box<[LeapSecondEntry]>>,
}

struct Evaluation {
    #[cfg(all(test, sidereon_repo_tests))]
    daily: [f64; 6],
    corrected: [f64; 6],
    #[cfg(all(test, sidereon_repo_tests))]
    xys: [f64; 3],
    corrected_xys: [f64; 3],
    era: f64,
    sp: f64,
    ut1_minus_tai: f64,
    degraded: Option<DegradeReason>,
}

impl Evaluation {
    fn transform(&self) -> Result<Transform, FrameTransformError> {
        let [x, y, _] = self.corrected_xys;
        if x.abs().max(y.abs()) > 1.0 || linear_combination_3(x, x, y, y, -1.0, 1.0) > 0.0 {
            return Err(invalid_input(
                "celestial pole",
                "X and Y must lie in the unit disc",
            ));
        }
        let rotation = Rotation::celestial(self.corrected_xys);
        let transform = Transform::new(rotation, self.era, self.sp, self.corrected);
        if transform
            .rotation
            .0
            .into_iter()
            .chain(transform.rate)
            .any(|v| !v.is_finite())
        {
            return Err(invalid_input(
                "orientation",
                "rotation and rate must be finite",
            ));
        }
        Ok(transform)
    }
}

impl Iers2010EarthOrientationProvider {
    /// Build a strict provider from finite daily EOP values, or
    /// [`Iers2010EopSample::MISSING`] where the sample allows it, with strictly
    /// increasing MJDs. An empty series can be queried in permissive mode.
    pub fn new(samples: Vec<Iers2010EopSample>) -> Result<Self, FrameTransformError> {
        Self::build(samples, None)
    }

    /// [`Self::new`] together with a
    /// caller-supplied leap-second table (for example loaded from
    /// `leap-seconds.list` or `Leap_Second.dat`).
    ///
    /// Leap-second entries must be non-empty, finite, representable in Orekit's
    /// signed 64-bit whole-second range, and strictly increasing in both UTC
    /// MJD and resulting TAI transition instant. Standard tables starting at
    /// MJD 41317 (`1972-01-01`, `TAI - UTC = 10 s`) include the historical
    /// 1961–1971 UTC drift segments; custom tables starting elsewhere cover
    /// epochs on or after `leap_seconds[0].mjd`.
    pub fn new_with_leap_seconds(
        samples: Vec<Iers2010EopSample>,
        leap_seconds: Vec<LeapSecondEntry>,
    ) -> Result<Self, FrameTransformError> {
        if leap_seconds.is_empty() {
            return Err(invalid_input(
                "leap_seconds",
                "leap-second table must not be empty",
            ));
        }
        let mut prev_midnight_tai: Option<Offset> = None;
        for (idx, entry) in leap_seconds.iter().enumerate() {
            if !entry.tai_utc.is_finite() {
                return Err(invalid_input(
                    "leap_seconds",
                    "TAI-UTC offsets must be finite and in range",
                ));
            }
            let Some(offset) = Offset::from_seconds(entry.tai_utc)
                .filter(|offset| offset.whole_seconds().is_some())
            else {
                return Err(invalid_input(
                    "leap_seconds",
                    "TAI-UTC offsets must be finite and in range",
                ));
            };
            let Some(midnight_tai) = date::tai_midnight_with_offset(i64::from(entry.mjd), offset)
                .filter(|tai| {
                    tai.whole_seconds().is_some()
                        && tai
                            .checked_plus(TT_MINUS_TAI)
                            .and_then(Offset::whole_seconds)
                            .is_some()
                })
            else {
                return Err(invalid_input(
                    "leap_seconds",
                    "TAI-UTC offsets must be finite and in range",
                ));
            };
            if idx > 0 && entry.mjd <= leap_seconds[idx - 1].mjd {
                return Err(invalid_input(
                    "leap_seconds",
                    "leap-second MJDs must be strictly increasing",
                ));
            }
            if prev_midnight_tai.is_some_and(|prev| midnight_tai <= prev) {
                return Err(invalid_input(
                    "leap_seconds",
                    "leap-second TAI transition instants must be strictly increasing",
                ));
            }
            prev_midnight_tai = Some(midnight_tai);
        }
        Self::build(samples, Some(leap_seconds.into_boxed_slice()))
    }

    fn build(
        samples: Vec<Iers2010EopSample>,
        leap_seconds: Option<Box<[LeapSecondEntry]>>,
    ) -> Result<Self, FrameTransformError> {
        if samples
            .windows(2)
            .any(|pair| pair[0].mjd_utc >= pair[1].mjd_utc)
        {
            return Err(invalid_input("samples", "MJDs must be strictly increasing"));
        }
        let leaps_ref = leap_seconds.as_deref();
        if let Some(table) = leaps_ref {
            if !date::table_includes_pre_1972(table)
                && samples.iter().any(|sample| sample.mjd_utc < table[0].mjd)
            {
                return Err(invalid_input(
                    "samples",
                    "sample MJD precedes leap-second table coverage",
                ));
            }
        }
        let mut converted = Vec::with_capacity(samples.len());
        for sample in samples {
            let pole_offsets = sample.celestial_pole_offsets();
            let [dx_arcsec, dy_arcsec] = pole_offsets.unwrap_or([0.0; 2]);
            let epoch = date::checked_utc_with_leaps(
                i64::from(sample.mjd_utc),
                Offset::seconds(0),
                leaps_ref,
            )
            .filter(|tai| {
                tai.whole_seconds().is_some()
                    && tai
                        .checked_plus(TT_MINUS_TAI)
                        .and_then(Offset::whole_seconds)
                        .is_some()
            })
            .ok_or_else(|| date_range("samples"))?;
            converted.push(Sample {
                epoch,
                values: [
                    ARCSEC_TO_RAD * sample.xp_arcsec,
                    ARCSEC_TO_RAD * sample.yp_arcsec,
                    sample.ut1_minus_utc_s,
                    sample.lod_s,
                    ARCSEC_TO_RAD * dx_arcsec,
                    ARCSEC_TO_RAD * dy_arcsec,
                ],
                has_pole_offsets: pole_offsets.is_some(),
                pole_rates: sample.pole_rates_rad_s,
            });
        }
        let mut samples = converted;
        if samples
            .windows(2)
            .any(|pair| pair[0].epoch >= pair[1].epoch)
        {
            return Err(invalid_input(
                "samples",
                "sample TAI epochs must be strictly increasing",
            ));
        }
        if samples.iter().any(|sample| {
            let (required, optional) = sample.values.split_at(3);
            required
                .iter()
                .chain(sample.pole_rates.iter().flatten())
                .any(|v| !v.is_finite())
                || optional.iter().any(|v| v.is_infinite())
        }) {
            return Err(invalid_input(
                "samples",
                "EOP and supplied pole rates must be finite",
            ));
        }
        for index in 0..samples.len() {
            if samples[index].values[3].is_nan() {
                samples[index].values[3] = lod_from_ut1(&samples, index, leaps_ref)?;
            }
            if samples[index].pole_rates.is_none() {
                let epoch = samples[index].epoch;
                let mut cubic = Hermite::<2>::default();
                for neighbor in neighbors(&samples, epoch, 4) {
                    let [x, y, ..] = neighbor.values;
                    cubic.add(neighbor.epoch.minus(epoch).as_seconds(), [x, y], None);
                }
                let rates = cubic.evaluate().1;
                if !rates.into_iter().all(f64::is_finite) {
                    return Err(invalid_input(
                        "samples",
                        "differentiated pole rates must be finite",
                    ));
                }
                samples[index].pole_rates = Some(rates);
            }
        }
        Ok(Self {
            samples: samples.into_boxed_slice(),
            validity: ValidityMode::Strict,
            leap_seconds,
        })
    }

    /// Select the validity policy for epochs outside the daily EOP series.
    pub const fn with_validity(mut self, validity: ValidityMode) -> Self {
        self.validity = validity;
        self
    }

    /// Evaluate at a UTC MJD and seconds within that UTC day.
    ///
    /// On a positive leap day, values starting at 86400 address the leap
    /// second or fractional step. This entry point preserves subsecond
    /// precision independently of the number of elapsed days since J2000.
    pub fn orientation_at_utc_mjd(
        &self,
        mjd_utc: i32,
        seconds_in_day: f64,
    ) -> Result<EarthOrientation, FrameTransformError> {
        let leaps = self.leap_seconds.as_deref();
        if let Some(table) = leaps {
            if !date::table_includes_pre_1972(table) && mjd_utc < table[0].mjd {
                return Err(invalid_input(
                    "mjd_utc",
                    "UTC date precedes leap-second table coverage",
                ));
            }
        }
        let day_end = date::checked_end_of_utc_day_with_leaps(mjd_utc, leaps)
            .ok_or_else(|| date_range("mjd_utc"))?;
        if !(0.0..day_end).contains(&seconds_in_day) {
            return Err(invalid_input("seconds_in_day", "outside the UTC day"));
        }
        let seconds = Offset::from_seconds(seconds_in_day)
            .ok_or_else(|| invalid_input("seconds_in_day", "outside the UTC day"))?;
        let epoch = date::checked_utc_with_leaps(i64::from(mjd_utc), seconds, leaps)
            .ok_or_else(|| date_range("mjd_utc"))?;
        self.orientation(epoch)
    }

    /// Evaluate at a scale-tagged instant whose seconds since J2000 in its own
    /// scale are `t_j2000_s`. For UTC and GLONASS time, `tt` preserves the
    /// civil label, including an inserted second.
    pub(crate) fn orientation_at_instant(
        &self,
        instant: Instant,
        t_j2000_s: f64,
        tt: Option<Offset>,
    ) -> Result<EarthOrientation, FrameTransformError> {
        let offset = |seconds: f64| -> Result<Offset, FrameTransformError> {
            Offset::from_seconds(seconds).ok_or_else(|| date_range("epoch"))
        };
        let tai = match instant.scale {
            TimeScale::Tai => offset(t_j2000_s)?,
            TimeScale::Tt => offset(t_j2000_s)?
                .checked_minus(TT_MINUS_TAI)
                .ok_or_else(|| date_range("TAI"))?,
            TimeScale::Gpst | TimeScale::Gst | TimeScale::Qzsst => offset(t_j2000_s)?
                .checked_plus(Offset::seconds(19))
                .ok_or_else(|| date_range("TAI"))?,
            TimeScale::Bdt => offset(t_j2000_s)?
                .checked_plus(Offset::seconds(33))
                .ok_or_else(|| date_range("TAI"))?,
            TimeScale::Utc | TimeScale::Glonasst => tt
                .and_then(|tt| tt.checked_minus(TT_MINUS_TAI))
                .ok_or_else(|| date_range("UTC"))?,
            TimeScale::Tdb => return self.orientation_at_tdb_seconds(t_j2000_s),
            TimeScale::Tcg | TimeScale::Tcb => {
                let (year, month, day, hour, minute, second) =
                    crate::astro::time::civil::civil_fields_from_j2000_seconds(t_j2000_s)
                        .ok_or_else(|| date_range("epoch"))?;
                let ts =
                    TimeScales::from_scale(instant.scale, year, month, day, hour, minute, second)
                        .map_err(|_| date_range("epoch"))?;
                let tdb_s = crate::astro::time::civil::j2000_seconds_from_split(
                    ts.jd_whole,
                    ts.tdb_fraction,
                );
                return self.orientation_at_tdb_seconds(tdb_s);
            }
        };
        self.orientation(tai)
    }

    fn orientation(&self, epoch: Offset) -> Result<EarthOrientation, FrameTransformError> {
        epoch.whole_seconds().ok_or_else(|| date_range("TAI"))?;
        let tt = epoch.plus(TT_MINUS_TAI);
        let (day, day_start) = tt.day_and_start().ok_or_else(|| date_range("TT"))?;
        let tdb_minus_tt = tdb_minus_tt_seconds(tt.as_seconds());
        Offset::from_seconds(tdb_minus_tt)
            .and_then(|offset| tt.checked_plus(offset))
            .and_then(Offset::whole_seconds)
            .ok_or_else(|| date_range("TDB"))?;
        let evaluation = self.evaluate(epoch)?;
        let transform = evaluation.transform()?;
        let tt_fraction = tt.minus(day_start).as_seconds() / DAY;
        let jd_whole = J2000_JD + day as f64;
        let ut1_fraction = (epoch.minus(day_start).as_seconds() + evaluation.ut1_minus_tai) / DAY;
        let tdb_fraction = tt_fraction + tdb_minus_tt / DAY;
        let scales = TimeScales {
            jd_whole,
            ut1_fraction,
            tt_fraction,
            tdb_fraction,
            jd_ut1: jd_whole + ut1_fraction,
            jd_tt: jd_whole + tt_fraction,
            jd_tdb: jd_whole + tdb_fraction,
            ut1_degraded: evaluation.degraded,
        };
        let [xp, yp, ..] = evaluation.corrected;
        Ok(EarthOrientation::from_iers2010(
            scales,
            PolarMotion::from_radians(xp, yp)?,
            transform.rotation,
            transform.rotation.matrix(),
            transform.rate,
        ))
    }

    fn evaluate(&self, epoch: Offset) -> Result<Evaluation, FrameTransformError> {
        let degraded = match self.samples.first().zip(self.samples.last()) {
            Some((first, last)) if (first.epoch..=last.epoch).contains(&epoch) => None,
            Some((_, last)) if epoch > last.epoch => Some(DegradeReason::AfterCoverage),
            _ => Some(DegradeReason::BeforeCoverage),
        };
        if let (ValidityMode::Strict, Some(reason)) = (self.validity, degraded) {
            return Err(FrameTransformError::Ut1OutsideCoverage { reason });
        }

        let tai = epoch.as_seconds();
        let tt = epoch.plus(TT_MINUS_TAI).as_seconds();
        let (xys_plus_xy, tide) = series::evaluate(tt, tai);
        let daily = if degraded.is_some() {
            [0.0; 6]
        } else {
            self.interpolate(epoch)?
        };
        let mut corrected = daily;
        if degraded.is_some() {
            corrected[..4].copy_from_slice(&tide);
        } else {
            for (value, correction) in corrected.iter_mut().zip(tide) {
                *value += correction;
            }
        }
        let [x, y, s_plus_xy] = xys_plus_xy;
        let corrected_x = x + corrected[4];
        let corrected_y = y + corrected[5];
        if corrected.iter().any(|value| !value.is_finite()) {
            return Err(invalid_input("EOP", "interpolated values must be finite"));
        }
        let tai_minus_utc =
            date::checked_tai_minus_utc_with_leaps(epoch, self.leap_seconds.as_deref())
                .ok_or_else(|| {
                    invalid_input("epoch", "epoch precedes leap-second table coverage")
                })?;
        let ut1_offset = Offset::from_seconds(corrected[2])
            .and_then(|offset| offset.checked_minus(tai_minus_utc))
            .ok_or_else(|| date_range("UT1"))?;
        epoch
            .checked_plus(ut1_offset)
            .and_then(Offset::whole_seconds)
            .ok_or_else(|| date_range("UT1"))?;
        let ut1_minus_tai = if corrected[2].abs() < i64::MAX as f64 {
            ut1_offset.as_seconds()
        } else {
            corrected[2] - tai_minus_utc.as_seconds()
        };
        Ok(Evaluation {
            #[cfg(all(test, sidereon_repo_tests))]
            daily,
            corrected,
            #[cfg(all(test, sidereon_repo_tests))]
            xys: [x, y, s_plus_xy - x * y / 2.0],
            corrected_xys: [
                corrected_x,
                corrected_y,
                s_plus_xy - corrected_x * corrected_y / 2.0,
            ],
            era: earth_rotation_angle(tai, ut1_minus_tai),
            sp: (-47e-6 * ARCSEC_TO_RAD) * (tt / CENTURY),
            ut1_minus_tai,
            degraded,
        })
    }

    fn interpolate(&self, epoch: Offset) -> Result<[f64; 6], FrameTransformError> {
        let daily = neighbors(&self.samples, epoch, 4);
        let mut values = Hermite::<4>::default();
        let mut before_leap = true;
        for sample in daily {
            let [_, _, mut dut1, lod, dx, dy] = sample.values;
            if dut1 - daily[0].values[2] > 0.9 {
                dut1 -= 1.0;
                before_leap &= epoch < sample.epoch.minus(Offset::seconds(1));
            }
            values.add(
                sample.epoch.minus(epoch).as_seconds(),
                [dut1, lod, dx, dy],
                None,
            );
        }
        let [mut dut1, lod, mut dx, mut dy] = values.evaluate().0;
        if daily.iter().any(|sample| !sample.has_pole_offsets) {
            [dx, dy] = pole_offsets_from_present_rows(daily, epoch)?;
        }
        if !before_leap {
            dut1 += 1.0;
        }

        let mut pole = Hermite::<2>::default();
        for sample in neighbors(&self.samples, epoch, 2) {
            let [x, y, ..] = sample.values;
            pole.add(
                sample.epoch.minus(epoch).as_seconds(),
                [x, y],
                sample.pole_rates,
            );
        }
        let [x, y] = pole.evaluate().0;
        Ok([x, y, dut1, lod, dx, dy])
    }
}

/// The celestial pole offsets at `epoch` from the rows of `daily` that have
/// them. The rows on both sides of the epoch must.
fn pole_offsets_from_present_rows(
    daily: &[Sample],
    epoch: Offset,
) -> Result<[f64; 2], FrameTransformError> {
    let before = daily.iter().rfind(|sample| sample.epoch <= epoch);
    let after = daily.iter().find(|sample| sample.epoch >= epoch);
    if before
        .into_iter()
        .chain(after)
        .any(|sample| !sample.has_pole_offsets)
    {
        return Err(invalid_input(
            "dx_arcsec, dy_arcsec",
            "missing in the EOP rows at this epoch; MissingFieldPolicy::Zero reads them as 0",
        ));
    }
    let mut offsets = Hermite::<2>::default();
    for sample in daily.iter().filter(|sample| sample.has_pole_offsets) {
        let [.., dx, dy] = sample.values;
        offsets.add(sample.epoch.minus(epoch).as_seconds(), [dx, dy], None);
    }
    Ok(offsets.evaluate().0)
}

/// The excess length of day at a row, from the slope of `UT1 - TAI` through the
/// neighbouring rows.
fn lod_from_ut1(
    samples: &[Sample],
    index: usize,
    leaps: Option<&[LeapSecondEntry]>,
) -> Result<f64, FrameTransformError> {
    if samples.len() < 2 {
        return Err(invalid_input(
            "lod_s",
            "missing, and one row has no slope of UT1",
        ));
    }
    let epoch = samples[index].epoch;
    let mut cubic = Hermite::<1>::default();
    for neighbor in neighbors(samples, epoch, 4) {
        let tai_minus_utc = date::checked_tai_minus_utc_with_leaps(neighbor.epoch, leaps)
            .ok_or_else(|| date_range("samples"))?;
        cubic.add(
            neighbor.epoch.minus(epoch).as_seconds(),
            [neighbor.values[2] - tai_minus_utc.as_seconds()],
            None,
        );
    }
    let [slope] = cubic.evaluate().1;
    let lod = -DAY * slope;
    if !lod.is_finite() {
        return Err(invalid_input(
            "samples",
            "differentiated UT1 must be finite",
        ));
    }
    Ok(lod)
}

impl EarthOrientationProvider for Iers2010EarthOrientationProvider {
    fn orientation_at_tdb_seconds(
        &self,
        epoch: f64,
    ) -> Result<EarthOrientation, FrameTransformError> {
        let tdb = Offset::from_seconds(epoch).ok_or_else(|| date_range("epoch_tdb_seconds"))?;
        tdb.whole_seconds()
            .ok_or_else(|| date_range("epoch_tdb_seconds"))?;
        let first = epoch - tdb_minus_tt_seconds(epoch);
        let tt = Offset::from_seconds(tdb_minus_tt_seconds(first))
            .and_then(|offset| tdb.checked_minus(offset))
            .ok_or_else(|| date_range("TT"))?;
        tt.whole_seconds().ok_or_else(|| date_range("TT"))?;
        let tai = tt.minus(TT_MINUS_TAI);
        // A rounded absolute TDB second can represent the endpoint even when
        // its inverse is just outside the closed interval.
        for endpoint in self.samples.first().into_iter().chain(self.samples.last()) {
            let tt = endpoint.epoch.plus(TT_MINUS_TAI).as_seconds();
            if epoch == tt + tdb_minus_tt_seconds(tt) {
                return self.orientation(endpoint.epoch);
            }
        }
        self.orientation(tai)
    }

    fn orientation_at_tt(
        &self,
        tt: Offset,
        epoch_tdb_seconds: f64,
    ) -> Result<EarthOrientation, FrameTransformError> {
        let tai = tt
            .checked_minus(TT_MINUS_TAI)
            .ok_or_else(|| date_range("TAI"))?;
        if let Some((first, last)) = self.samples.first().zip(self.samples.last()) {
            let boundary = if tai < first.epoch {
                first
            } else if tai > last.epoch {
                last
            } else {
                return self.orientation(tai);
            };
            // An endpoint represented by absolute binary64 TDB can map
            // just outside the exact TT coverage.
            let boundary_tt = boundary.epoch.plus(TT_MINUS_TAI).as_seconds();
            let boundary_tdb = boundary_tt + tdb_minus_tt_seconds(boundary_tt);
            let rounding = boundary_tdb.next_up() - boundary_tdb;
            if epoch_tdb_seconds == boundary_tdb
                && tai
                    .checked_minus(boundary.epoch)
                    .is_some_and(|delta| delta.as_seconds().abs() <= rounding)
            {
                return self.orientation(boundary.epoch);
            }
        }
        self.orientation(tai)
    }

    fn ut1_validity(&self) -> ValidityMode {
        self.validity
    }
}

fn neighbors(samples: &[Sample], date: Offset, count: usize) -> &[Sample] {
    let count = count.min(samples.len());
    let lower = samples
        .partition_point(|sample| sample.epoch <= date)
        .saturating_sub(1);
    let start = lower
        .saturating_sub((count - 1) / 2)
        .min(samples.len() - count);
    &samples[start..start + count]
}

/// Newton-form Hermite interpolation, with insertion and evaluation in the
/// order of Hipparchus HermiteInterpolator.
pub(crate) struct Hermite<const N: usize, const CAPACITY: usize = 4> {
    len: usize,
    x: [f64; CAPACITY],
    top: [[f64; N]; CAPACITY],
    bottom: [[f64; N]; CAPACITY],
}

impl<const N: usize, const CAPACITY: usize> Default for Hermite<N, CAPACITY> {
    fn default() -> Self {
        Self {
            len: 0,
            x: [0.0; CAPACITY],
            top: [[0.0; N]; CAPACITY],
            bottom: [[0.0; N]; CAPACITY],
        }
    }
}

impl<const N: usize, const CAPACITY: usize> Hermite<N, CAPACITY> {
    pub(crate) fn add(&mut self, x: f64, value: [f64; N], rate: Option<[f64; N]>) {
        for (i, values) in [Some(value), rate].into_iter().flatten().enumerate() {
            let n = self.len;
            self.bottom.copy_within(n - i..n, n - i + 1);
            self.bottom[n - i] = values;
            let mut bottom = values;
            for j in (0..n - i).rev() {
                let inv = 1.0 / (x - self.x[j]);
                for (current, previous) in bottom.iter_mut().zip(&mut self.bottom[j]) {
                    *previous = inv * (*current - *previous);
                    *current = *previous;
                }
            }
            self.top[n] = bottom;
            self.x[n] = x;
            self.len += 1;
        }
    }

    pub(crate) fn evaluate(&self) -> ([f64; N], [f64; N]) {
        let mut value = [0.0; N];
        let mut derivative = [0.0; N];
        let mut factor = 1.0;
        let mut derivative_factor = 0.0;
        for (&x, divided_difference) in self.x[..self.len].iter().zip(&self.top) {
            let delta = 0.0 - x;
            for (i, &difference) in divided_difference.iter().enumerate() {
                value[i] += difference * factor;
                derivative[i] += difference * derivative_factor;
            }
            derivative_factor *= delta;
            derivative_factor += factor;
            factor *= delta;
        }
        (value, derivative)
    }
}

#[cfg(all(test, sidereon_repo_tests))]
mod tests;
