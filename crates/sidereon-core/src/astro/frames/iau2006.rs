//! IAU 2006 celestial and terrestrial intermediate rotations.

use super::iau2006_data::{CIO, LUNISOLAR, PLANETARY};
use super::transforms::{mat3_vec3_mul_unchecked, FrameTransformError, PolarMotion};
use super::Iers2010EopSample;
use crate::astro::constants::time::{
    DAYS_PER_JULIAN_CENTURY, J2000_JD, SECONDS_PER_DAY, TT_MINUS_TAI_S,
};
use crate::astro::math::mat3::{inline_rxr, inline_tr, Mat3};
use crate::astro::time::civil::MJD_JD_OFFSET as MJD_ORIGIN;
use crate::astro::time::scales::{
    erfa_utc_day, table_includes_rubber_era, tai_minus_utc_on_day, tai_minus_utc_on_day_with_table,
    utc_to_tai_second_part, LeapSecondEntry,
};
use num_rational::BigRational;
use num_traits::ToPrimitive;
use std::f64::consts::TAU;

const ARCSECOND: f64 = 4.848_136_811_095_36e-6;
const FIRST_UTC_MJD: f64 = 36_934.0; // 1960-01-01
const FIRST_LEAP_SECOND_MJD: f64 = 41_317.0; // 1972-01-01
const IDENTITY: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

// ERFA `eraDat` TAI-UTC on the UTC day `mjd`, `day_fraction` of a day after
// its midnight, optionally using a caller-supplied leap-second table.
fn dat_on_day(
    mjd: f64,
    day_fraction: f64,
    leap_seconds: Option<&[LeapSecondEntry]>,
) -> Result<f64, FrameTransformError> {
    if let Some(table) = leap_seconds {
        return tai_minus_utc_on_day_with_table(MJD_ORIGIN + mjd, day_fraction, table).map_err(
            |_| FrameTransformError::InvalidInput {
                field: "leap_seconds",
                reason: "UTC date precedes leap-second table coverage",
            },
        );
    }
    Ok(tai_minus_utc_on_day(MJD_ORIGIN + mjd, day_fraction))
}

fn validate_custom_leap_table(leap_seconds: &[LeapSecondEntry]) -> Result<(), FrameTransformError> {
    if leap_seconds.is_empty() {
        return Err(FrameTransformError::InvalidInput {
            field: "leap_seconds",
            reason: "leap-second table must not be empty",
        });
    }
    for (idx, entry) in leap_seconds.iter().enumerate() {
        if !entry.tai_utc.is_finite() {
            return Err(FrameTransformError::InvalidInput {
                field: "leap_seconds",
                reason: "TAI-UTC offsets must be finite",
            });
        }
        if idx > 0 && entry.mjd <= leap_seconds[idx - 1].mjd {
            return Err(FrameTransformError::InvalidInput {
                field: "leap_seconds",
                reason: "leap-second MJDs must be strictly increasing",
            });
        }
    }
    Ok(())
}

fn utc_to_tai_second_part_with_leaps(
    big: f64,
    mjd: f64,
    fraction: f64,
    leap_seconds: Option<&[LeapSecondEntry]>,
) -> Result<f64, FrameTransformError> {
    let Some(table) = leap_seconds else {
        return Ok(utc_to_tai_second_part(big, mjd, fraction));
    };
    let dat0 = dat_on_day(mjd, 0.0, Some(table))?;
    let dat24 = dat_on_day(mjd + 1.0, 0.0, Some(table))?;
    let tai_fraction = if mjd < f64::from(table[0].mjd) {
        let dat12 = dat_on_day(mjd, 0.5, Some(table))?;
        let dlod = 2.0 * (dat12 - dat0);
        let dleap = dat24 - (dat0 + dlod);
        if !(dlod.is_finite() && dleap.is_finite()) {
            return Err(FrameTransformError::InvalidInput {
                field: "leap_seconds",
                reason: "non-finite TAI-UTC step",
            });
        }
        let mut frac = fraction * ((SECONDS_PER_DAY + dleap) / SECONDS_PER_DAY);
        frac *= (SECONDS_PER_DAY + dlod) / SECONDS_PER_DAY;
        frac
    } else {
        let dleap = dat24 - dat0;
        let tai_fraction = fraction * ((SECONDS_PER_DAY + dleap) / SECONDS_PER_DAY);
        let value = ((MJD_ORIGIN - big) + mjd) + (tai_fraction + dat0 / SECONDS_PER_DAY);
        if value.is_finite() {
            return Ok(value);
        }
        let r = BigRational::from_float;
        let exact_tai = (|| {
            let offset_s = r(fraction)? * (r(dat24)? - r(dat0)?) + r(dat0)?;
            (r(MJD_ORIGIN)? - r(big)? + r(mjd)? + r(fraction)? + offset_s / r(SECONDS_PER_DAY)?)
                .to_f64()
        })();
        return match exact_tai {
            Some(tai) if tai.is_finite() => Ok(tai),
            _ => Err(FrameTransformError::InvalidInput {
                field: "leap_seconds",
                reason: "non-finite TAI-UTC step",
            }),
        };
    };
    Ok(((MJD_ORIGIN - big) + mjd) + (tai_fraction + dat0 / SECONDS_PER_DAY))
}

struct InterpolatedIau2006Eop {
    big_first: bool,
    parts: [f64; 2],
    mjd: f64,
    utc_fraction: f64,
    dat0: f64,
    dut1: f64,
    xp: f64,
    yp: f64,
}

fn interpolate_eop_parts(
    utc: [f64; 2],
    before: Iers2010EopSample,
    after: Iers2010EopSample,
    leap_seconds: Option<&[LeapSecondEntry]>,
) -> Result<InterpolatedIau2006Eop, FrameTransformError> {
    if let Some(table) = leap_seconds {
        validate_custom_leap_table(table)?;
    }
    let mut parts = utc;
    let big_first = parts[0].abs() >= parts[1].abs();
    if !big_first {
        parts.swap(0, 1);
    }
    let (mjd, utc_fraction) = erfa_utc_day(parts).ok_or(FrameTransformError::InvalidInput {
        field: "UTC",
        reason: "invalid Julian date",
    })?;
    let start = f64::from(before.mjd_utc);
    let end = f64::from(after.mjd_utc);
    let at_upper_midnight = mjd == end && utc_fraction == 0.0;
    if mjd < FIRST_UTC_MJD || start > end || mjd < start || (mjd >= end && !at_upper_midnight) {
        return Err(FrameTransformError::InvalidInput {
            field: "UTC",
            reason: "outside the Earth orientation interval",
        });
    }
    if let Some(table) = leap_seconds {
        if !table_includes_rubber_era(table)
            && (start < f64::from(table[0].mjd) || mjd < f64::from(table[0].mjd))
        {
            return Err(FrameTransformError::InvalidInput {
                field: "leap_seconds",
                reason: "UTC date precedes leap-second table coverage",
            });
        }
    }
    let dat0 = dat_on_day(mjd, 0.0, leap_seconds)?;
    let (dut1, xp, yp) = if at_upper_midnight {
        (
            after.ut1_minus_utc_s,
            after.xp_arcsec * ARCSECOND,
            after.yp_arcsec * ARCSECOND,
        )
    } else {
        let weight = (mjd - start + utc_fraction) / (end - start);
        let exact_interpolation = |lo, hi, start_dat, end_dat, query_dat, scale| {
            let r = BigRational::from_float;
            let elapsed = r(mjd - start)? + r(utc_fraction)?;
            let leap_change = r(end_dat)? - r(start_dat)?;
            let restoration = r(query_dat)? - r(start_dat)?;
            let change = r(hi)? - r(lo)? - leap_change;
            ((r(lo)? + elapsed * change / r(end - start)? + restoration) * r(scale)?).to_f64()
        };
        let polar_motion = |lo: f64, hi: f64| {
            let value = (lo + weight * (hi - lo)) * ARCSECOND;
            if value.is_finite() {
                value
            } else {
                exact_interpolation(lo, hi, 0.0, 0.0, 0.0, ARCSECOND).unwrap_or(value)
            }
        };
        let lo = before.ut1_minus_utc_s;
        let hi = after.ut1_minus_utc_s;
        let step_floor = match leap_seconds {
            None => FIRST_LEAP_SECOND_MJD,
            Some(table) if table_includes_rubber_era(table) => FIRST_LEAP_SECOND_MJD,
            Some(table) => f64::from(table[0].mjd),
        };
        let dut1 = if start >= step_floor {
            let start_dat = dat_on_day(start, 0.0, leap_seconds)?;
            let end_dat = dat_on_day(end, 0.0, leap_seconds)?;
            let leap_change = end_dat - start_dat;
            let dut1_change = (hi - lo) - leap_change;
            let restoration = dat0 - start_dat;
            let value = (lo + weight * dut1_change) + restoration;
            if value.is_finite() || !(lo.is_finite() && hi.is_finite()) {
                value
            } else {
                // Keep the day fraction, leap correction and the
                // ratio of day counts exact through cancellation.
                exact_interpolation(lo, hi, start_dat, end_dat, dat0, 1.0).unwrap_or(value)
            }
        } else {
            let d_dut1 = hi - lo;
            if !d_dut1.is_finite() && lo.is_finite() && hi.is_finite() {
                // Both endpoints have integer spacing here, so the
                // pre-1972 rule removes their entire difference.
                lo
            } else {
                lo + weight * (d_dut1 - d_dut1.round_ties_even())
            }
        };
        let xp = polar_motion(before.xp_arcsec, after.xp_arcsec);
        let yp = polar_motion(before.yp_arcsec, after.yp_arcsec);
        (dut1, xp, yp)
    };
    Ok(InterpolatedIau2006Eop {
        big_first,
        parts,
        mjd,
        utc_fraction,
        dat0,
        dut1,
        xp,
        yp,
    })
}

/// IAU 2006 orientation with separate celestial and terrestrial rotations
/// through the celestial intermediate reference system.
#[derive(Clone, Copy, Debug)]
pub struct Iau2006Rotation {
    gcrs_to_cirs: Mat3,
    cirs_to_itrs: Mat3,
}

impl Iau2006Rotation {
    /// Evaluate orientation from a two-part UTC quasi-Julian date on or after
    /// 1960-01-01 and the IERS rows bracketing its UTC day (including exact
    /// midnight at the later row). Interpolation follows Astropy's IERS
    /// linear interpolation with integer leap steps removed from UT1−UTC, and
    /// polar motion in arcseconds. UTC-to-TAI applies ERFA's drift and leap
    /// scaling for 1960–1971 and integer leap seconds from 1972 onward. This
    /// rotation uses the uncorrected IAU 2006 pole.
    ///
    /// Where the change between finite rows exceeds the binary64 range,
    /// UT1−UTC and polar motion use the exact day-count ratio. From 1972,
    /// the leap step is removed before interpolating UT1−UTC and restored
    /// before converting the result to binary64. Before 1972 an
    /// overflowing change is a whole number of seconds, so UT1−UTC is the
    /// earlier row's value.
    ///
    /// Invalid UTC dates, dates outside the supplied EOP interval, and
    /// non-finite rotation inputs or results return a [`FrameTransformError`].
    pub fn from_utc(
        utc: [f64; 2],
        before: Iers2010EopSample,
        after: Iers2010EopSample,
    ) -> Result<Self, FrameTransformError> {
        Self::from_utc_inner(utc, before, after, None)
    }

    /// Evaluate [`Self::from_utc`] using a caller-supplied post-1972
    /// leap-second table (for example parsed from `leap-seconds.list` or
    /// `Leap_Second.dat`).
    pub fn from_utc_with_leap_seconds(
        utc: [f64; 2],
        before: Iers2010EopSample,
        after: Iers2010EopSample,
        leap_seconds: &[LeapSecondEntry],
    ) -> Result<Self, FrameTransformError> {
        Self::from_utc_inner(utc, before, after, Some(leap_seconds))
    }

    /// Interpolate `(ut1_minus_utc_s, PolarMotion)` between two daily EOP rows
    /// at a two-part UTC quasi-Julian date using Astropy's IERS linear
    /// interpolation with leap-second steps removed from `UT1 - UTC`.
    pub fn interpolate_eop_utc(
        utc: [f64; 2],
        before: Iers2010EopSample,
        after: Iers2010EopSample,
    ) -> Result<(f64, PolarMotion), FrameTransformError> {
        Self::interpolate_eop_utc_inner(utc, before, after, None)
    }

    /// [`Self::interpolate_eop_utc`] with a caller-supplied leap-second table.
    pub fn interpolate_eop_utc_with_leap_seconds(
        utc: [f64; 2],
        before: Iers2010EopSample,
        after: Iers2010EopSample,
        leap_seconds: &[LeapSecondEntry],
    ) -> Result<(f64, PolarMotion), FrameTransformError> {
        Self::interpolate_eop_utc_inner(utc, before, after, Some(leap_seconds))
    }

    fn interpolate_eop_utc_inner(
        utc: [f64; 2],
        before: Iers2010EopSample,
        after: Iers2010EopSample,
        leap_seconds: Option<&[LeapSecondEntry]>,
    ) -> Result<(f64, PolarMotion), FrameTransformError> {
        let interp = interpolate_eop_parts(utc, before, after, leap_seconds)?;
        if !(interp.dut1.is_finite() && interp.xp.is_finite() && interp.yp.is_finite()) {
            return Err(FrameTransformError::InvalidInput {
                field: "earth orientation",
                reason: "non-finite",
            });
        }
        Ok((
            interp.dut1,
            PolarMotion::from_radians(interp.xp, interp.yp)?,
        ))
    }

    fn from_utc_inner(
        utc: [f64; 2],
        before: Iers2010EopSample,
        after: Iers2010EopSample,
        leap_seconds: Option<&[LeapSecondEntry]>,
    ) -> Result<Self, FrameTransformError> {
        let interp = interpolate_eop_parts(utc, before, after, leap_seconds)?;
        let tai = utc_to_tai_second_part_with_leaps(
            interp.parts[0],
            interp.mjd,
            interp.utc_fraction,
            leap_seconds,
        )?;
        let split = |small| {
            if interp.big_first {
                [interp.parts[0], small]
            } else {
                [small, interp.parts[0]]
            }
        };
        let tt = split(tai + TT_MINUS_TAI_S / SECONDS_PER_DAY);
        let dut1_minus_dat0_days = {
            let diff = interp.dut1 - interp.dat0;
            if diff.is_finite() || !(interp.dut1.is_finite() && interp.dat0.is_finite()) {
                diff / SECONDS_PER_DAY
            } else {
                let r = BigRational::from_float;
                (|| ((r(interp.dut1)? - r(interp.dat0)?) / r(SECONDS_PER_DAY)?).to_f64())()
                    .unwrap_or(diff)
            }
        };
        let ut1 = split(tai + dut1_minus_dat0_days);
        Self::new(tt, ut1, [interp.xp, interp.yp])
    }

    /// Evaluate the orientation at two-part TT and UT1 Julian dates. The
    /// polar motion coordinates `[x, y]` are in radians.
    /// Non-finite date parts, polar motion coordinates, or rotation entries
    /// return a [`FrameTransformError`].
    pub fn new(
        tt: [f64; 2],
        ut1: [f64; 2],
        polar_motion_rad: [f64; 2],
    ) -> Result<Self, FrameTransformError> {
        if tt
            .iter()
            .chain(&ut1)
            .chain(&polar_motion_rad)
            .any(|x| !x.is_finite())
        {
            return Err(FrameTransformError::InvalidInput {
                field: "earth orientation",
                reason: "non-finite",
            });
        }
        let t = ((tt[0] - J2000_JD) + tt[1]) / DAYS_PER_JULIAN_CENTURY;
        let (x, y) = celestial_pole(t);
        let s = cio_locator(t, x, y);
        let r2 = x * x + y * y;
        let e = if r2 > 0.0 { libm::atan2(y, x) } else { 0.0 };
        let d = libm::atan((r2 / (1.0 - r2)).sqrt());
        let gcrs_to_cirs = rotate(rotate(rotate(IDENTITY, 2, e), 1, d), 2, -(e + s));

        let [xp, yp] = polar_motion_rad;
        let sp = (-47e-6 * t) * ARCSECOND;
        let pole = rotate(rotate(rotate(IDENTITY, 2, sp), 1, -xp), 0, -yp);
        let cirs_to_itrs = inline_rxr(&pole, &rotate(IDENTITY, 2, earth_rotation(ut1)));
        if gcrs_to_cirs
            .iter()
            .chain(&cirs_to_itrs)
            .flatten()
            .any(|x| !x.is_finite())
        {
            return Err(FrameTransformError::InvalidInput {
                field: "earth orientation",
                reason: "non-finite rotation",
            });
        }
        Ok(Self {
            gcrs_to_cirs,
            cirs_to_itrs,
        })
    }

    /// GCRS-to-CIRS rotation, stored by rows.
    pub fn gcrs_to_cirs_matrix(&self) -> &Mat3 {
        &self.gcrs_to_cirs
    }

    /// CIRS-to-ITRS rotation, stored by rows.
    pub fn cirs_to_itrs_matrix(&self) -> &Mat3 {
        &self.cirs_to_itrs
    }

    /// Rotate a geocentric vector from GCRS to ITRS, preserving its units.
    pub fn to_itrs(&self, position: [f64; 3]) -> [f64; 3] {
        mat3_vec3_mul_unchecked(
            &self.cirs_to_itrs,
            &mat3_vec3_mul_unchecked(&self.gcrs_to_cirs, &position),
        )
    }

    /// Rotate a geocentric vector from ITRS to GCRS, preserving its units.
    pub fn to_gcrs(&self, position: [f64; 3]) -> [f64; 3] {
        mat3_vec3_mul_unchecked(
            &inline_tr(&self.gcrs_to_cirs),
            &mat3_vec3_mul_unchecked(&inline_tr(&self.cirs_to_itrs), &position),
        )
    }
}

fn earth_rotation([a, b]: [f64; 2]) -> f64 {
    let (first, second) = if a < b { (a, b) } else { (b, a) };
    let t = first + (second - J2000_JD);
    let f = first % 1.0 + second % 1.0;
    let angle = (TAU * (f + 0.779_057_273_264 + 0.002_737_811_911_354_48 * t)) % TAU;
    if angle < 0.0 {
        angle + TAU
    } else {
        angle
    }
}

fn rotate(mut r: Mat3, axis: usize, angle: f64) -> Mat3 {
    let s = libm::sin(angle);
    let c = libm::cos(angle);
    let i = (axis + 1) % 3;
    let j = (axis + 2) % 3;
    for k in 0..3 {
        let a = r[i][k];
        let b = r[j][k];
        if axis == 1 {
            r[i][k] = s * b + c * a;
            r[j][k] = c * b - s * a;
        } else {
            r[i][k] = c * a + s * b;
            r[j][k] = -s * a + c * b;
        }
    }
    r
}

fn polynomial<const N: usize>(coefficients: [f64; N], t: f64) -> f64 {
    coefficients
        .into_iter()
        .rev()
        .reduce(|p, c| c + t * p)
        .unwrap_or(0.0)
}

fn delaunay(t: f64, sun: f64, elongation: f64) -> [f64; 5] {
    [
        [
            485_868.249_036,
            1_717_915_923.217_8,
            31.8792,
            0.051635,
            -0.00024470,
        ],
        [sun, 129_596_581.048_1, -0.5532, 0.000136, -0.00001149],
        [
            335_779.526_232,
            1_739_527_262.847_8,
            -12.7512,
            -0.001037,
            0.00000417,
        ],
        [
            elongation,
            1_602_961_601.209,
            -6.3706,
            0.006593,
            -0.00003169,
        ],
        [
            450_160.398_036,
            -6_962_890.543_1,
            7.4722,
            0.007702,
            -0.00005939,
        ],
    ]
    .map(|c| (polynomial(c, t) % 1_296_000.0) * ARCSECOND)
}

fn accumulated_precession(t: f64) -> f64 {
    (0.024_381_750 + 0.000_005_386_91 * t) * t
}

fn nutation(t: f64) -> (f64, f64) {
    let lunar = delaunay(t, 1_287_104.793_05, 1_072_260.703_69);
    let mut dp = 0.0;
    let mut de = 0.0;
    for (row, [sp, spt, cp, ce, cet, se]) in LUNISOLAR.iter().rev() {
        let arg = argument(row, &lunar) % TAU;
        let sine = libm::sin(arg);
        let cosine = libm::cos(arg);
        dp += (sp + spt * t) * sine + cp * cosine;
        de += (ce + cet * t) * cosine + se * sine;
    }
    let units = ARCSECOND / 1e7;
    let dpsils = dp * units;
    let depsls = de * units;

    let planetary = [
        (2.355_555_98 + 8_328.691_426_955_4 * t) % TAU,
        (1.627_905_234 + 8_433.466_158_131 * t) % TAU,
        (5.198_466_741 + 7_771.377_146_812_1 * t) % TAU,
        (2.182_439_20 - 33.757_045 * t) % TAU,
        (4.402_608_842 + 2_608.790_314_157_4 * t) % TAU,
        (3.176_146_697 + 1_021.328_554_621_1 * t) % TAU,
        (1.753_470_314 + 628.307_584_999_1 * t) % TAU,
        (6.203_480_913 + 334.061_242_670 * t) % TAU,
        (0.599_546_497 + 52.969_096_264_1 * t) % TAU,
        (0.874_016_757 + 21.329_910_496 * t) % TAU,
        (5.481_293_872 + 7.478_159_856_7 * t) % TAU,
        (5.321_159 + 3.812_777_4 * t) % TAU,
        accumulated_precession(t),
    ];
    dp = 0.0;
    de = 0.0;
    for (row, coefficients) in PLANETARY.iter().rev() {
        let arg = argument(row, &planetary) % TAU;
        let sine = libm::sin(arg);
        let cosine = libm::cos(arg);
        let [sp, cp, se, ce] = coefficients.map(f64::from);
        dp += sp * sine + cp * cosine;
        de += se * sine + ce * cosine;
    }
    let dpsi = dpsils + dp * units;
    let deps = depsls + de * units;
    let fj2 = -2.7774e-6 * t;
    (dpsi + dpsi * (0.4697e-6 + fj2), deps + deps * fj2)
}

fn argument(multipliers: &[i8], values: &[f64]) -> f64 {
    multipliers
        .iter()
        .zip(values)
        .map(|(&m, &v)| f64::from(m) * v)
        .reduce(|total, product| total + product)
        .expect("nonempty nutation series")
}

fn celestial_pole(t: f64) -> (f64, f64) {
    let gamma = polynomial(
        [
            -0.052928,
            10.556378,
            0.4932044,
            -0.00031238,
            -0.000002788,
            0.0000000260,
        ],
        t,
    ) * ARCSECOND;
    let phi = polynomial(
        [
            84_381.412_819,
            -46.811016,
            0.0511268,
            0.00053289,
            -0.000000440,
            -0.0000000176,
        ],
        t,
    ) * ARCSECOND;
    let psi = polynomial(
        [
            -0.041775,
            5038.481484,
            1.5584175,
            -0.00018522,
            -0.000026452,
            -0.0000000148,
        ],
        t,
    ) * ARCSECOND;
    let eps = polynomial(
        [
            84_381.406,
            -46.836769,
            -0.0001831,
            0.00200340,
            -0.000000576,
            -0.0000000434,
        ],
        t,
    ) * ARCSECOND;
    let (dp, de) = nutation(t);
    let rbpn = rotate(
        rotate(rotate(rotate(IDENTITY, 2, gamma), 0, phi), 2, -(psi + dp)),
        0,
        -(eps + de),
    );
    (rbpn[2][0], rbpn[2][1])
}

fn cio_locator(t: f64, x: f64, y: f64) -> f64 {
    let [l, lp, f, d, om] = delaunay(t, 1_287_104.793_048, 1_072_260.703_692);
    let ve = (3.176_146_697 + 1_021.328_554_621_1 * t) % TAU;
    let ea = (1.753_470_314 + 628.307_584_999_1 * t) % TAU;
    let arguments = [l, lp, f, d, om, ve, ea, accumulated_precession(t)];
    let mut w = [
        94.00e-6,
        3808.65e-6,
        -122.68e-6,
        -72574.11e-6,
        27.98e-6,
        15.62e-6,
    ];
    for (degree, multipliers, [s, c]) in CIO.iter().rev() {
        let a = multipliers
            .iter()
            .zip(arguments)
            .fold(0.0, |sum, (&m, v)| sum + f64::from(m) * v);
        w[*degree] += s * libm::sin(a) + c * libm::cos(a);
    }
    polynomial(w, t) * ARCSECOND - x * y / 2.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(mjd_utc: i32, xp_arcsec: f64, ut1_minus_utc_s: f64) -> Iers2010EopSample {
        Iers2010EopSample {
            mjd_utc,
            xp_arcsec,
            ut1_minus_utc_s,
            yp_arcsec: 0.0,
            lod_s: 0.0,
            dx_arcsec: 0.0,
            dy_arcsec: 0.0,
            pole_rates_rad_s: None,
        }
    }

    fn rotation_bits(rotation: Iau2006Rotation) -> [[[u64; 3]; 3]; 2] {
        [rotation.gcrs_to_cirs, rotation.cirs_to_itrs].map(|r| r.map(|row| row.map(f64::to_bits)))
    }

    #[test]
    fn polar_motion_interpolates_opposite_extreme_endpoints() {
        let utc = [MJD_ORIGIN + 51544.0, 0.5];
        let actual =
            Iau2006Rotation::from_utc(utc, row(51544, f64::MAX, 0.0), row(51545, -f64::MAX, 0.0))
                .unwrap();
        let expected =
            Iau2006Rotation::from_utc(utc, row(51544, 0.0, 0.0), row(51545, 0.0, 0.0)).unwrap();
        assert_eq!(rotation_bits(actual), rotation_bits(expected));
    }

    fn pinned_rotation(reference: &serde_json::Value) -> [[[u64; 3]; 3]; 2] {
        let expected: [[[String; 3]; 3]; 2] =
            serde_json::from_value(reference["rotation_bits"].clone()).unwrap();
        expected.map(|matrix| {
            matrix.map(|row| row.map(|value| u64::from_str_radix(&value, 16).unwrap()))
        })
    }

    fn reference() -> serde_json::Value {
        serde_json::from_str(include_str!("../../../tests/fixtures/iau2006_ut1_tie.json")).unwrap()
    }

    #[test]
    fn opposite_extreme_ut1_rows_give_the_zero_ut1_rotation_at_their_midpoint() {
        let reference = reference();
        let zero_dut1 = &reference["zero_dut1_noon_51544"];
        // Astropy's interpolation of +-1e308 s rows overflows to NaN.
        assert_eq!(zero_dut1["astropy_dut1_s_for_rows_pm_1e308"], "nan");
        let expected = pinned_rotation(zero_dut1);
        let utc = [MJD_ORIGIN + 51544.0, 0.5];
        let zero = Iau2006Rotation::from_utc(utc, row(51544, 0.0, 0.0), row(51545, 0.0, 0.0));
        assert_eq!(rotation_bits(zero.unwrap()), expected);
        // The exact interpolant halfway between opposite rows is zero.
        for (lo, hi) in [(1e308, -1e308), (-1e308, 1e308), (f64::MAX, -f64::MAX)] {
            let actual =
                Iau2006Rotation::from_utc(utc, row(51544, 0.0, lo), row(51545, 0.0, hi)).unwrap();
            assert_eq!(rotation_bits(actual), expected, "{lo:e} {hi:e}");
        }
    }

    #[test]
    fn extreme_ut1_rows_remove_and_restore_the_leap_step_exactly() {
        let at = |utc: [f64; 2], mjd: [i32; 2], dut1: [f64; 2]| {
            rotation_bits(
                Iau2006Rotation::from_utc(
                    utc,
                    row(mjd[0], 0.0, dut1[0]),
                    row(mjd[1], 0.0, dut1[1]),
                )
                .unwrap(),
            )
        };
        // Rows on 2016-12-31 and 2017-01-02 bracket the 2017 leap second.
        // At 2017-01-01 0h the weight is 1/2, the leap step of 1 s is removed
        // from the change and restored, and the exact UT1-UTC is
        // (lo + hi) / 2 + 1/2: 0.5 s, as for rows of zero.
        let mjd = [57753, 57755];
        let utc = [MJD_ORIGIN + 57754.0, 0.0];
        let expected = at(utc, mjd, [0.0, 0.0]);
        assert_eq!(at(utc, mjd, [1e308, -1e308]), expected);
        assert_eq!(at(utc, mjd, [-f64::MAX, f64::MAX]), expected);
        // Noon before the leap: (lo + hi) / 2 - 1/2, -0.5 s.
        let utc = [MJD_ORIGIN + 57753.0, 0.5];
        let expected = at(utc, [57753, 57754], [0.0, 0.0]);
        assert_eq!(at(utc, [57753, 57754], [1e308, -1e308]), expected);

        // The extreme rows cancel at 6/17 of this interval, which spans
        // the same insertion. Removing and restoring 1 s leaves 11/17 s.
        let utc = [MJD_ORIGIN + 57754.0, 0.0];
        #[allow(clippy::disallowed_methods)] // literal exponent
        let unit = 2.0_f64.powi(1018);
        assert_eq!(
            at(utc, [57748, 57765], [30.0 * unit, -55.0 * unit]),
            at(utc, [57754, 57755], [11.0 / 17.0; 2])
        );

        // The earlier row's midnight keeps its value exactly.
        let utc = [MJD_ORIGIN + 51544.0, 0.0];
        assert_eq!(
            at(utc, [51544, 51545], [1e308, -1e308]),
            at(utc, [51544, 51545], [1e308, 1e308])
        );
        // Before 1972 an overflowing change has no fraction to interpolate.
        let utc = [MJD_ORIGIN + 40000.0, 0.5];
        assert_eq!(
            at(utc, [40000, 40001], [1e308, -1e308]),
            at(utc, [40000, 40001], [1e308, 1e308])
        );
    }

    #[test]
    fn dut1_cancels_at_six_seventeenths() {
        let utc = [MJD_ORIGIN + 51_550.0, 0.0];
        let rotation = |a, b| {
            rotation_bits(
                Iau2006Rotation::from_utc(utc, row(51_544, 0.0, a), row(51_561, 0.0, b)).unwrap(),
            )
        };
        // Exact identity: 11 * 30 - 6 * 55 = 0, with no intervening leap.
        #[allow(clippy::disallowed_methods)] // literal exponent
        let unit = 2.0_f64.powi(1018);
        assert_eq!(rotation(30.0 * unit, -55.0 * unit), rotation(0.0, 0.0));
    }

    #[test]
    fn pole_and_dut1_cancel_in_the_same_interval() {
        let utc = [MJD_ORIGIN + 51_550.0, 0.0];
        let rotation = |a, b| {
            rotation_bits(
                Iau2006Rotation::from_utc(utc, row(51_544, a, a), row(51_561, b, b)).unwrap(),
            )
        };
        // Both interpolated coordinates satisfy 11 * 30 - 6 * 55 = 0.
        #[allow(clippy::disallowed_methods)] // literal exponent
        let unit = 2.0_f64.powi(1018);
        assert_eq!(rotation(30.0 * unit, -55.0 * unit), rotation(0.0, 0.0));
    }

    // ERFA 2.0.1 at UTC noon with zero DUT1 and pole.
    fn erfa_noon_rotation_bits() -> [[[u64; 3]; 3]; 2] {
        [
            [
                [
                    0x3fef_ffff_ffce_1a62,
                    0x3e44_f3c7_9400_0000,
                    0x3efc_414e_dbbf_a723,
                ],
                [
                    0xbe46_92a3_2e00_0000,
                    0x3fef_ffff_ffca_1b00,
                    0x3efd_5d7a_d911_71ca,
                ],
                [
                    0xbefc_414e_d6c1_8853,
                    0xbefd_5d7a_dddf_4001,
                    0x3fef_ffff_ff98_3562,
                ],
            ],
            [
                [0x3fc7_3d58_c206_8366, 0xbfef_77d9_3168_5961, 0],
                [0x3fef_77d9_3168_5961, 0x3fc7_3d58_c206_8366, 0],
                [0, 0, 0x3ff0_0000_0000_0000],
            ],
        ]
    }

    #[test]
    fn ordinary_noon_rotation_matches_erfa_bits() {
        let utc = [MJD_ORIGIN + 51_544.0, 0.5];
        let rotation =
            Iau2006Rotation::from_utc(utc, row(51_544, 0.0, 0.0), row(51_545, 0.0, 0.0)).unwrap();
        assert_eq!(rotation_bits(rotation), erfa_noon_rotation_bits());
    }

    #[test]
    fn ut1_interpolates_opposite_extreme_endpoints() {
        let utc = [MJD_ORIGIN + 51_544.0, 0.5];
        let actual =
            Iau2006Rotation::from_utc(utc, row(51_544, 0.0, -1e308), row(51_545, 0.0, 1e308))
                .unwrap();
        // The exact midpoint DUT1 is zero.
        assert_eq!(rotation_bits(actual), erfa_noon_rotation_bits());
    }

    #[test]
    fn non_finite_ut1_rows_return_invalid_input() {
        let finite = 0.25;
        for mjd in [40000, 51544] {
            for fraction in [0.5, 0.0] {
                let utc = [MJD_ORIGIN + f64::from(mjd), fraction];
                for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                    for (lo, hi) in [(finite, bad), (bad, finite)] {
                        let result = Iau2006Rotation::from_utc(
                            utc,
                            row(mjd, 0.0, lo),
                            row(mjd + 1, 0.0, hi),
                        );
                        assert!(
                            matches!(
                                result,
                                Err(FrameTransformError::InvalidInput {
                                    field: "earth orientation",
                                    reason: "non-finite",
                                })
                            ),
                            "{mjd} {fraction} {lo} {hi}: {result:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn pre_1972_half_second_ut1_change_rounds_to_even() {
        let utc = [MJD_ORIGIN + 40000.0, 0.5];
        let actual =
            Iau2006Rotation::from_utc(utc, row(40000, 0.0, 0.0), row(40001, 0.0, 0.5)).unwrap();
        assert_eq!(rotation_bits(actual), pinned_rotation(&reference()));
    }
}
