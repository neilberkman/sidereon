//! IAU 2006 celestial and terrestrial intermediate rotations.

use super::iau2006_data::{CIO, LUNISOLAR, PLANETARY};
use super::transforms::{mat3_vec3_mul_unchecked, FrameTransformError};
use super::Iers2010EopSample;
use crate::astro::math::dyadic::{round_binary64, scale_exact, BINARY64_SHIFT};
use crate::astro::math::mat3::{inline_rxr, inline_tr, Mat3};
use crate::astro::time::scales::tai_minus_utc_on_day;
use num_bigint::BigInt;
use std::f64::consts::TAU;

const ARCSECOND: f64 = 4.848_136_811_095_36e-6;
const MJD_ORIGIN: f64 = 2_400_000.5;
const FIRST_UTC_MJD: f64 = 36_934.0; // 1960-01-01
const FIRST_LEAP_SECOND_MJD: f64 = 41_317.0; // 1972-01-01
const SECONDS_PER_DAY: f64 = 86_400.0;
const IDENTITY: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

// ERFA `eraDat` pre-1972 UTC segments: `(start_mjd, base_s, ref_mjd, rate_s_per_day)`.
const PRE_1972_DAT: [(f64, f64, f64, f64); 14] = [
    (36_934.0, 1.417_818_0, 37_300.0, 0.001_296_0),
    (37_300.0, 1.422_818_0, 37_300.0, 0.001_296_0),
    (37_512.0, 1.372_818_0, 37_300.0, 0.001_296_0),
    (37_665.0, 1.845_858_0, 37_665.0, 0.001_123_2),
    (38_334.0, 1.945_858_0, 37_665.0, 0.001_123_2),
    (38_395.0, 3.240_130_0, 38_761.0, 0.001_296_0),
    (38_486.0, 3.340_130_0, 38_761.0, 0.001_296_0),
    (38_639.0, 3.440_130_0, 38_761.0, 0.001_296_0),
    (38_761.0, 3.540_130_0, 38_761.0, 0.001_296_0),
    (38_820.0, 3.640_130_0, 38_761.0, 0.001_296_0),
    (38_942.0, 3.740_130_0, 38_761.0, 0.001_296_0),
    (39_004.0, 3.840_130_0, 38_761.0, 0.001_296_0),
    (39_126.0, 4.313_170_0, 39_126.0, 0.002_592_0),
    (39_887.0, 4.213_170_0, 39_126.0, 0.002_592_0),
];

fn erfa_dat(mjd: f64, day_fraction: f64) -> f64 {
    if mjd >= FIRST_LEAP_SECOND_MJD {
        let midnight = MJD_ORIGIN + mjd;
        return tai_minus_utc_on_day(midnight, midnight);
    }
    let mut selected = PRE_1972_DAT[0];
    for entry in PRE_1972_DAT {
        if mjd >= entry.0 {
            selected = entry;
        } else {
            break;
        }
    }
    selected.1 + (mjd + day_fraction - selected.2) * selected.3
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
    /// Invalid UTC dates, dates outside the supplied EOP interval, and
    /// non-finite rotation inputs or results return a [`FrameTransformError`].
    pub fn from_utc(
        utc: [f64; 2],
        before: Iers2010EopSample,
        after: Iers2010EopSample,
    ) -> Result<Self, FrameTransformError> {
        let mut parts = utc;
        let big_first = parts[0].abs() >= parts[1].abs();
        if !big_first {
            parts.swap(0, 1);
        }
        let (mjd, utc_fraction) = utc_day(parts).ok_or(FrameTransformError::InvalidInput {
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
        let dat0 = erfa_dat(mjd, 0.0);
        let dat12 = erfa_dat(mjd, 0.5);
        let dat24 = erfa_dat(mjd + 1.0, 0.0);
        let (dut1, xp, yp) = if at_upper_midnight {
            (
                after.ut1_minus_utc_s,
                after.xp_arcsec * ARCSECOND,
                after.yp_arcsec * ARCSECOND,
            )
        } else {
            let weight = (mjd - start + utc_fraction) / (end - start);
            let polar_motion = |lo: f64, hi: f64| {
                let value = (lo + weight * (hi - lo)) * ARCSECOND;
                if value.is_finite() {
                    return value;
                }
                let exact = |x| scale_exact(BigInt::from(1), x);
                let scaled = || {
                    let lo = exact(lo)?;
                    let hi = exact(hi)?;
                    let offset = scale_exact(hi - &lo, weight)?;
                    let angle = (lo << BINARY64_SHIFT) + offset;
                    scale_exact(angle, ARCSECOND)
                };
                scaled().map_or(value, |angle| round_binary64(&angle, 3 * BINARY64_SHIFT))
            };
            let dut1 = if start >= FIRST_LEAP_SECOND_MJD {
                let start_dat = erfa_dat(start, 0.0);
                let leap_change = erfa_dat(end, 0.0) - start_dat;
                let dut1_change = (after.ut1_minus_utc_s - before.ut1_minus_utc_s) - leap_change;
                (before.ut1_minus_utc_s + weight * dut1_change) + (dat0 - start_dat)
            } else {
                let d_dut1 = after.ut1_minus_utc_s - before.ut1_minus_utc_s;
                before.ut1_minus_utc_s + weight * (d_dut1 - d_dut1.round_ties_even())
            };
            let xp = polar_motion(before.xp_arcsec, after.xp_arcsec);
            let yp = polar_motion(before.yp_arcsec, after.yp_arcsec);
            (dut1, xp, yp)
        };
        let dlod = 2.0 * (dat12 - dat0);
        let dleap = dat24 - (dat0 + dlod);
        let mut tai_fraction = utc_fraction * ((SECONDS_PER_DAY + dleap) / SECONDS_PER_DAY);
        tai_fraction *= (SECONDS_PER_DAY + dlod) / SECONDS_PER_DAY;
        let tai = ((MJD_ORIGIN - parts[0]) + mjd) + (tai_fraction + dat0 / SECONDS_PER_DAY);
        let split = |small| {
            if big_first {
                [parts[0], small]
            } else {
                [small, parts[0]]
            }
        };
        let tt = split(tai + 32.184 / SECONDS_PER_DAY);
        let ut1 = split(tai + (dut1 - dat0) / SECONDS_PER_DAY);
        Self::new(tt, ut1, [xp, yp])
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
        let t = ((tt[0] - 2_451_545.0) + tt[1]) / 36_525.0;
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

// ERFA jd2cal separates the two date parts before recovering the civil day.
fn utc_day([a, b]: [f64; 2]) -> Option<(f64, f64)> {
    if !(MJD_ORIGIN..=1e9).contains(&(a + b)) {
        return None;
    }
    let nearest = |x: f64| {
        if x < 0.0 {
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
    Some((day - (MJD_ORIGIN + 0.5), fraction))
}

fn earth_rotation([a, b]: [f64; 2]) -> f64 {
    let (first, second) = if a < b { (a, b) } else { (b, a) };
    let t = first + (second - 2_451_545.0);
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

    #[test]
    fn pre_1972_half_second_ut1_change_rounds_to_even() {
        let utc = [MJD_ORIGIN + 40000.0, 0.5];
        let actual =
            Iau2006Rotation::from_utc(utc, row(40000, 0.0, 0.0), row(40001, 0.0, 0.5)).unwrap();
        let reference: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/iau2006_ut1_tie.json"))
                .unwrap();
        let expected: [[[String; 3]; 3]; 2] =
            serde_json::from_value(reference["rotation_bits"].clone()).unwrap();
        let expected = expected.map(|matrix| {
            matrix.map(|row| row.map(|value| u64::from_str_radix(&value, 16).unwrap()))
        });
        assert_eq!(rotation_bits(actual), expected);
    }
}
