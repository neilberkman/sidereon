//! Ocean tide loading station displacement (IERS Conventions (2010)
//! `HARDISP.F`, via RTKLIB `tides.c`).
//!
//! This module is a derived work of the IERS Conventions (2010) ocean tide
//! loading reference software `HARDISP.F` (and its companion admittance
//! interpolation routine `SPLINE`), translated to Rust via RTKLIB `tides.c`.
//!
//! How this derived work is based upon and differs from the original Software:
//!
//! * It translates RTKLIB's single-epoch HARDISP evaluation (342
//!   Cartwright–Tayler–Edden constituents, cubic-spline complex admittance
//!   interpolation across the three tidal bands, and Doodson arguments evaluated
//!   at each requested epoch) into Rust for calendar years `1970..=2099`.
//! * It adds input-domain validation (`validate_ocean_loading_domain` and the
//!   `1970..=2099` year guard), power-of-two rescaling via `ScaledF64` when
//!   large BLQ amplitudes would overflow binary64, subnormal-safe `hypot`
//!   magnitude evaluation, and portable `libm` trigonometric routines.
//! * All routine names have been changed from the IERS originals per clause
//!   3(c) of the IERS Conventions Software License (including renaming `SPLINE`
//!   to `evaluate_admittance_spline`).
//!
//! This Sidereon derived work is neither distributed by nor endorsed by the
//! IERS Conventions Center.
//!
//! IERS Conventions Software License: permission is granted to use this
//! software for any purpose, including commercial applications, free of charge,
//! and to distribute derived works subject to its conditions. The intact
//! notice ships as `IERS-CONVENTIONS-SOFTWARE-LICENSE.txt`. Results obtained
//! with this software acknowledge use of the IERS Conventions software.

use super::ocean::validate_ocean_loading_domain;
use super::{OceanLoadingBlq, TideError};
use crate::astro::constants::time::{DAYS_PER_JULIAN_CENTURY, SECONDS_PER_DAY};
use crate::astro::constants::units::{DEG_TO_RAD, RAD_TO_DEG};
use crate::astro::math::ad::ScaledF64;
use crate::astro::time::civil::J2000_JULIAN_DAY_NUMBER;
use crate::astro::time::scales::{find_leap_seconds, julian_day_number};
use crate::dop::ecef_to_enu_rotation;
use crate::estimation::substrate::frames::rtklib_ecef2pos;

/// WGS84 ECEF ocean loading displacement (m) using RTKLIB's HARDISP model.
///
/// The UTC date and fractional hour specify the epoch, with UT1 equal to UTC.
/// The 11 BLQ constituents supply complex admittance for 342 harmonics,
/// including the nodal sidebands. The Doodson arguments are evaluated at each
/// requested epoch. The supported calendar range is 1970 through 2099.
///
/// # Errors
///
/// Returns a tide input error for an unsupported date, invalid station
/// position, fractional hour or BLQ coefficients.
pub fn ocean_tide_loading_rtklib(
    xsta: &[f64; 3],
    year: i32,
    month: i32,
    day: i32,
    fhr: f64,
    blq: &OceanLoadingBlq,
) -> Result<[f64; 3], TideError> {
    validate_ocean_loading_domain(xsta, year, month, day, fhr, blq)?;
    crate::validate::finite_in_range(f64::from(year), 1970.0, 2099.0, "year")
        .map_err(super::invalid_tide_input)?;
    ocean_tide_loading_hardisp_at_hour(xsta, [year, month, day], fhr, blq)
}

/// HARDISP at a UTC fractional hour, split into RTKLIB's hour, minute and
/// second fields.
pub(super) fn ocean_tide_loading_hardisp_at_hour(
    xsta: &[f64; 3],
    date: [i32; 3],
    fhr: f64,
    blq: &OceanLoadingBlq,
) -> Result<[f64; 3], TideError> {
    let seconds = fhr * 3600.0;
    let hour = (seconds / 3600.0).floor();
    let minute = ((seconds - hour * 3600.0) / 60.0).floor();
    let second = seconds - hour * 3600.0 - minute * 60.0;
    ocean_tide_loading_hardisp(xsta, date, [hour, minute, second], blq)
}

pub(super) fn ocean_tide_loading_hardisp(
    xsta: &[f64; 3],
    date: [i32; 3],
    clock: [f64; 3],
    blq: &OceanLoadingBlq,
) -> Result<[f64; 3], TideError> {
    let (frequency, phase) = doodson_arguments(date, clock);
    let geo = rtklib_ecef2pos(*xsta);
    let [x, y, _] = *xsta;
    let longitude = if x * x + y * y <= 1.0e-12 {
        libm::atan2(y, x)
    } else {
        geo.lon_rad
    };
    let rotation = ecef_to_enu_rotation(geo.lat_rad, longitude);
    let evaluate = |i: usize, amplitude: &[f64; 11]| {
        displacement(&frequency, &phase, amplitude, &blq.phase_deg[i])
    };
    if let [Some(up), Some(west), Some(south)] =
        core::array::from_fn(|i| evaluate(i, &blq.amplitude_m[i]))
    {
        let local = [-west, -south, up];
        let result = core::array::from_fn(|i| {
            let mut sum = 0.0;
            for (row, value) in rotation.iter().zip(local) {
                sum += row[i] * value;
            }
            0.0 + sum
        });
        if result.iter().all(|v: &f64| v.is_finite()) {
            return Ok(result);
        }
    }
    let [up, west, south] = core::array::from_fn(|i| {
        let amplitude = blq.amplitude_m[i];
        let largest = amplitude.iter().map(|v| v.abs()).fold(0.0, f64::max);
        let (_, exponent) = libm::frexp(largest);
        let scaled = amplitude.map(|v| libm::scalbn(v, -exponent));
        ScaledF64::from_scaled(evaluate(i, &scaled).unwrap_or(f64::NAN), exponent)
    });
    let local = [west.negate(), south.negate(), up];
    let result = core::array::from_fn(|i| {
        ScaledF64::lincomb_slice(core::array::from_fn::<_, 3, _>(|j| {
            (ScaledF64::from_f64(rotation[j][i]), local[j])
        }))
        .to_f64()
            + 0.0
    });
    crate::validate::finite_slice(&result, "displacement").map_err(super::invalid_tide_input)?;
    Ok(result)
}

fn doodson_arguments(
    [year, month, day]: [i32; 3],
    [hour, minute, second]: [f64; 3],
) -> ([f64; 6], [f64; 6]) {
    let jdn = julian_day_number(year, month, day);
    let gps_utc = (find_leap_seconds(jdn as f64 - 0.5) - 19.0).max(0.0);
    let day_fraction = hour / 24.0 + minute / 1440.0 + second / SECONDS_PER_DAY;
    // J2000.0 in GPST is 2000-01-01 11:59:08.816.
    let reference_second: f64 = 8.816;
    let whole_seconds = hour * 3600.0 + minute * 60.0 + second.floor();
    let whole = (jdn - J2000_JULIAN_DAY_NUMBER) as f64 * SECONDS_PER_DAY + whole_seconds - 43148.0;
    let fraction = second.fract() + gps_utc;
    let t = ((whole + fraction.floor()) + fraction.fract() - reference_second.fract())
        / SECONDS_PER_DAY
        / DAYS_PER_JULIAN_CENTURY;

    let f1 =
        t * (t * (t * (t * -6.8e-8 + 1.43431e-5) + 0.0088553333) + 477198.8675605) + 134.96340251;
    let f2 =
        t * (t * (t * (t * -3.2e-9 + 3.78e-8) - 1.536667e-4) + 35999.0502911389) + 357.5291091806;
    let f3 = t * (t * (t * (t * 1.2e-9 - 2.881e-7) - 0.003542) + 483202.0174577222) + 93.27209062;
    let f4 = t * (t * (t * (t * -8.8e-9 + 1.8314e-6) - 0.0017696111) + 445267.1114469445)
        + 297.8501954694;
    let f5 =
        t * (t * (t * (t * -1.65e-8 + 2.1394e-6) + 0.0020756111) - 1934.1362619722) + 125.04455501;
    let s = f3 + f5;
    let h = s - f4;
    let phase = [day_fraction * 360.0 - f4, s, h, s - f1, -f5, h - f2];

    let fd1 = t * 1.3e-9 + 0.0362916471;
    let fd2 = 0.0027377786;
    let fd3 = 0.0367481951 - t * 5e-10;
    let fd4 = 0.033863192 - t * 3e-10;
    let fd5 = t * 3e-10 - 1.470938e-4;
    let ds = fd3 + fd5;
    let dh = ds - fd4;
    ([1.0 - fd4, ds, dh, ds - fd1, -fd5, dh - fd2], phase)
}

fn harmonic_argument(id: [i8; 6], fundamentals: &[f64; 6]) -> f64 {
    id.into_iter()
        .zip(fundamentals)
        .fold(0.0, |sum, (n, argument)| sum + f64::from(n) * argument)
}

fn displacement(
    frequency: &[f64; 6],
    phase: &[f64; 6],
    amplitudes: &[f64; 11],
    phases: &[f64; 11],
) -> Option<f64> {
    let mut frequencies =
        MAIN_CONSTITUENTS.map(|i| harmonic_argument(CONSTITUENTS[i].0, frequency));
    let mut order: [usize; 11] = core::array::from_fn(|i| i);
    order.sort_by(|&i, &j| frequencies[i].total_cmp(&frequencies[j]));
    frequencies = order.map(|i| frequencies[i]);
    let (real, imaginary): ([f64; 11], [f64; 11]) = (
        order.map(|i| {
            amplitudes[i] * libm::cos(-phases[i] * DEG_TO_RAD)
                / CONSTITUENTS[MAIN_CONSTITUENTS[i]].1.abs()
        }),
        order.map(|i| {
            amplitudes[i] * libm::sin(-phases[i] * DEG_TO_RAD)
                / CONSTITUENTS[MAIN_CONSTITUENTS[i]].1.abs()
        }),
    );
    let bands = [0..3, 3..7, 7..11];
    let real_curvature = bands
        .clone()
        .map(|band| curvature(&frequencies[band.clone()], &real[band]));
    let imag_curvature = bands
        .clone()
        .map(|band| curvature(&frequencies[band.clone()], &imaginary[band]));
    let mut result = 0.0;
    for (id, amplitude) in CONSTITUENTS {
        let band_index = id[0] as usize;
        let band = bands[band_index].clone();
        let x = &frequencies[band.clone()];
        let freq = harmonic_argument(id, frequency);
        let mut degrees = harmonic_argument(id, phase) % 360.0;
        if degrees < 0.0 {
            degrees += 360.0;
        }
        degrees += [180.0, 90.0, 0.0][band_index];
        let re =
            evaluate_admittance_spline(freq, x, &real[band.clone()], &real_curvature[band_index]);
        let im = evaluate_admittance_spline(freq, x, &imaginary[band], &imag_curvature[band_index]);
        let norm_sq = re * re + im * im;
        let magnitude = amplitude
            * if norm_sq > 0.0 && norm_sq < f64::MIN_POSITIVE
                || norm_sq == 0.0 && (re != 0.0 || im != 0.0)
            {
                libm::hypot(re, im)
            } else {
                norm_sq.sqrt()
            };
        degrees += libm::atan2(im, re) * RAD_TO_DEG;
        if degrees > 180.0 {
            degrees -= 360.0;
        }
        result += magnitude * libm::cos(DEG_TO_RAD * degrees);
    }
    result.is_finite().then_some(result)
}

fn curvature(x: &[f64], u: &[f64]) -> [f64; 4] {
    let mut s = [0.0; 4];
    if x.len() == 3 {
        return s;
    }
    let q = |u1: f64, x1: f64, u2: f64, x2: f64| {
        (u1 / (x1 * x1) - u2 / (x2 * x2)) / (1.0 / x1 - 1.0 / x2)
    };
    let q_first = q(u[1] - u[0], x[1] - x[0], u[2] - u[0], x[2] - x[0]);
    let q_last = q(u[2] - u[3], x[2] - x[3], u[1] - u[3], x[1] - x[3]);
    s[0] = ((u[1] - u[0]) / (x[1] - x[0]) - q_first) * 6.0;
    for i in 1..3 {
        s[i] = (u[i - 1] / (x[i] - x[i - 1])
            - u[i] * (1.0 / (x[i] - x[i - 1]) + 1.0 / (x[i + 1] - x[i]))
            + u[i + 1] / (x[i + 1] - x[i]))
            * 6.0;
    }
    s[3] = (q_last + (u[2] - u[3]) / (x[3] - x[2])) * 6.0;
    let mut a = [0.0; 4];
    a[0] = (x[1] - x[0]) * 2.0;
    a[1] = (x[1] - x[0]) * 1.5 + (x[2] - x[1]) * 2.0;
    s[1] -= s[0] * 0.5;
    let c = (x[2] - x[1]) / a[1];
    a[2] = (x[3] - x[1]) * 2.0 - c * (x[2] - x[1]);
    s[2] -= c * s[1];
    let c = (x[3] - x[2]) / a[2];
    a[3] = (2.0 - c) * (x[3] - x[2]);
    s[3] -= c * s[2];
    s[3] /= a[3];
    for i in (0..3).rev() {
        s[i] = (s[i] - (x[i + 1] - x[i]) * s[i + 1]) / a[i];
    }
    s
}

fn evaluate_admittance_spline(y: f64, x: &[f64], u: &[f64], s: &[f64]) -> f64 {
    let last = x.len() - 1;
    if y <= x[0] {
        return u[0];
    }
    if y >= x[last] {
        return u[last];
    }
    let hi = x.partition_point(|&v| v < y);
    let lo = hi - 1;
    let dy = x[hi] - y;
    let dy1 = y - x[lo];
    let dk = x[hi] - x[lo];
    let f1 = (s[lo] * dy * dy * dy + s[hi] * dy1 * dy1 * dy1) / (dk * 6.0);
    let f2 = dy1 * (u[hi] / dk - s[hi] * dk / 6.0);
    let f3 = dy * (u[lo] / dk - s[lo] * dk / 6.0);
    f1 + f2 + f3
}

// Cartwright–Tayler–Edden equilibrium amplitudes and Doodson multipliers.
// RTKLIB tides.c, Copyright (C) 2015–2017 T. Takasu.
const CONSTITUENTS: [([i8; 6], f64); 342] = [
    ([2, 0, 0, 0, 0, 0], 0.632208),
    ([2, 2, -2, 0, 0, 0], 0.294107),
    ([2, -1, 0, 1, 0, 0], 0.121046),
    ([2, 2, 0, 0, 0, 0], 0.079915),
    ([2, 2, 0, 0, 1, 0], 0.023818),
    ([2, 0, 0, 0, -1, 0], -0.023589),
    ([2, -1, 2, -1, 0, 0], 0.022994),
    ([2, -2, 2, 0, 0, 0], 0.019333),
    ([2, 1, 0, -1, 0, 0], -0.017871),
    ([2, 2, -3, 0, 0, 1], 0.017192),
    ([2, -2, 0, 2, 0, 0], 0.016018),
    ([2, -3, 2, 1, 0, 0], 0.004671),
    ([2, 1, -2, 1, 0, 0], -0.004662),
    ([2, -1, 0, 1, -1, 0], -0.004519),
    ([2, 3, 0, -1, 0, 0], 0.00447),
    ([2, 1, 0, 1, 0, 0], 0.004467),
    ([2, 2, 0, 0, 2, 0], 0.002589),
    ([2, 2, -1, 0, 0, -1], -0.002455),
    ([2, 0, -1, 0, 0, 1], -0.002172),
    ([2, 1, 0, 1, 1, 0], 0.001972),
    ([2, 3, 0, -1, 1, 0], 0.001947),
    ([2, 0, 1, 0, 0, -1], 0.001914),
    ([2, 0, -2, 2, 0, 0], -0.001898),
    ([2, -3, 0, 3, 0, 0], 0.001802),
    ([2, -2, 3, 0, 0, -1], 0.001304),
    ([2, 4, 0, 0, 0, 0], 0.00117),
    ([2, -1, 1, 1, 0, -1], 0.00113),
    ([2, -1, 3, -1, 0, -1], 0.001061),
    ([2, 2, 0, 0, -1, 0], -0.001022),
    ([2, -1, -1, 1, 0, 1], -0.001017),
    ([2, 4, 0, 0, 1, 0], 0.001014),
    ([2, -3, 4, -1, 0, 0], 9.01e-4),
    ([2, -1, 2, -1, -1, 0], -8.57e-4),
    ([2, 3, -2, 1, 0, 0], 8.55e-4),
    ([2, 1, 2, -1, 0, 0], 8.55e-4),
    ([2, -4, 2, 2, 0, 0], 7.72e-4),
    ([2, 4, -2, 0, 0, 0], 7.41e-4),
    ([2, 0, 2, 0, 0, 0], 7.41e-4),
    ([2, -2, 2, 0, -1, 0], -7.21e-4),
    ([2, 2, -4, 0, 0, 2], 6.98e-4),
    ([2, 2, -2, 0, -1, 0], 6.58e-4),
    ([2, 1, 0, -1, -1, 0], 6.54e-4),
    ([2, -1, 1, 0, 0, 0], -6.53e-4),
    ([2, 2, -1, 0, 0, 1], 6.33e-4),
    ([2, 2, 1, 0, 0, -1], 6.26e-4),
    ([2, -2, 0, 2, -1, 0], -5.98e-4),
    ([2, -2, 4, -2, 0, 0], 5.9e-4),
    ([2, 2, 2, 0, 0, 0], 5.44e-4),
    ([2, -4, 4, 0, 0, 0], 4.79e-4),
    ([2, -1, 0, -1, -2, 0], -4.64e-4),
    ([2, 1, 2, -1, 1, 0], 4.13e-4),
    ([2, -1, -2, 3, 0, 0], -3.9e-4),
    ([2, 3, -2, 1, 1, 0], 3.73e-4),
    ([2, 4, 0, -2, 0, 0], 3.66e-4),
    ([2, 0, 0, 2, 0, 0], 3.66e-4),
    ([2, 0, 2, -2, 0, 0], -3.6e-4),
    ([2, 0, 2, 0, 1, 0], -3.55e-4),
    ([2, -3, 3, 1, 0, -1], 3.54e-4),
    ([2, 0, 0, 0, -2, 0], 3.29e-4),
    ([2, 4, 0, 0, 2, 0], 3.28e-4),
    ([2, 4, -2, 0, 1, 0], 3.19e-4),
    ([2, 0, 0, 0, 0, 2], 3.02e-4),
    ([2, 1, 0, 1, 2, 0], 2.79e-4),
    ([2, 0, -2, 0, -2, 0], -2.74e-4),
    ([2, -2, 1, 0, 0, 1], -2.72e-4),
    ([2, -2, 1, 2, 0, -1], 2.48e-4),
    ([2, -1, 1, -1, 0, 1], -2.25e-4),
    ([2, 5, 0, -1, 0, 0], 2.24e-4),
    ([2, 1, -3, 1, 0, 1], -2.23e-4),
    ([2, -2, -1, 2, 0, 1], -2.16e-4),
    ([2, 3, 0, -1, 2, 0], 2.11e-4),
    ([2, 1, -2, 1, -1, 0], 2.09e-4),
    ([2, 5, 0, -1, 1, 0], 1.94e-4),
    ([2, -4, 0, 4, 0, 0], 1.85e-4),
    ([2, -3, 2, 1, -1, 0], -1.74e-4),
    ([2, -2, 1, 1, 0, 0], -1.71e-4),
    ([2, 4, 0, -2, 1, 0], 1.59e-4),
    ([2, 0, 0, 2, 1, 0], 1.31e-4),
    ([2, -5, 4, 1, 0, 0], 1.27e-4),
    ([2, 0, 2, 0, 2, 0], 1.2e-4),
    ([2, -1, 2, 1, 0, 0], 1.18e-4),
    ([2, 5, -2, -1, 0, 0], 1.17e-4),
    ([2, 1, -1, 0, 0, 0], 1.08e-4),
    ([2, 2, -2, 0, 0, 2], 1.07e-4),
    ([2, -5, 2, 3, 0, 0], 1.05e-4),
    ([2, -1, -2, 1, -2, 0], -1.02e-4),
    ([2, -3, 5, -1, 0, -1], 1.02e-4),
    ([2, -1, 0, 0, 0, 1], 9.9e-5),
    ([2, -2, 0, 0, -2, 0], -9.6e-5),
    ([2, 0, -1, 1, 0, 0], 9.5e-5),
    ([2, -3, 1, 1, 0, 1], -8.9e-5),
    ([2, 3, 0, -1, -1, 0], -8.5e-5),
    ([2, 1, 0, 1, -1, 0], -8.4e-5),
    ([2, -1, 2, 1, 1, 0], -8.1e-5),
    ([2, 0, -3, 2, 0, 1], -7.7e-5),
    ([2, 1, -1, -1, 0, 1], -7.2e-5),
    ([2, -3, 0, 3, -1, 0], -6.7e-5),
    ([2, 0, -2, 2, -1, 0], 6.6e-5),
    ([2, -4, 3, 2, 0, -1], 6.4e-5),
    ([2, -1, 0, 1, -2, 0], 6.3e-5),
    ([2, 5, 0, -1, 2, 0], 6.3e-5),
    ([2, -4, 5, 0, 0, -1], 6.3e-5),
    ([2, -2, 4, 0, 0, -2], 6.2e-5),
    ([2, -1, 0, 1, 0, 2], 6.2e-5),
    ([2, -2, -2, 4, 0, 0], -6e-5),
    ([2, 3, -2, -1, -1, 0], 5.6e-5),
    ([2, -2, 5, -2, 0, -1], 5.3e-5),
    ([2, 0, -1, 0, -1, 1], 5.1e-5),
    ([2, 5, -2, -1, 1, 0], 5e-5),
    ([1, 1, 0, 0, 0, 0], 0.368645),
    ([1, -1, 0, 0, 0, 0], -0.262232),
    ([1, 1, -2, 0, 0, 0], -0.121995),
    ([1, -2, 0, 1, 0, 0], -0.050208),
    ([1, 1, 0, 0, 1, 0], 0.050031),
    ([1, -1, 0, 0, -1, 0], -0.04947),
    ([1, 2, 0, -1, 0, 0], 0.02062),
    ([1, 0, 0, 1, 0, 0], 0.020613),
    ([1, 3, 0, 0, 0, 0], 0.011279),
    ([1, -2, 2, -1, 0, 0], -0.00953),
    ([1, -2, 0, 1, -1, 0], -0.009469),
    ([1, -3, 2, 0, 0, 0], -0.008012),
    ([1, 0, 0, -1, 0, 0], 0.007414),
    ([1, 1, 0, 0, -1, 0], -0.0073),
    ([1, 3, 0, 0, 1, 0], 0.007227),
    ([1, 1, -3, 0, 0, 1], -0.007131),
    ([1, -3, 0, 2, 0, 0], -0.006644),
    ([1, 1, 2, 0, 0, 0], 0.005249),
    ([1, 0, 0, 1, 1, 0], 0.004137),
    ([1, 2, 0, -1, 1, 0], 0.004087),
    ([1, 0, 2, -1, 0, 0], 0.003944),
    ([1, 2, -2, 1, 0, 0], 0.003943),
    ([1, 3, -2, 0, 0, 0], 0.00342),
    ([1, -1, 2, 0, 0, 0], 0.003418),
    ([1, 1, 1, 0, 0, -1], 0.002885),
    ([1, 1, -1, 0, 0, 1], 0.002884),
    ([1, 4, 0, -1, 0, 0], 0.00216),
    ([1, -4, 2, 1, 0, 0], -0.001936),
    ([1, 0, -2, 1, 0, 0], 0.001934),
    ([1, -2, 2, -1, -1, 0], -0.001798),
    ([1, 3, 0, -2, 0, 0], 0.00169),
    ([1, -1, 0, 2, 0, 0], 0.001689),
    ([1, -1, 0, 0, -2, 0], 0.001516),
    ([1, 3, 0, 0, 2, 0], 0.001514),
    ([1, -3, 2, 0, -1, 0], -0.001511),
    ([1, 4, 0, -1, 1, 0], 0.001383),
    ([1, 0, 0, -1, -1, 0], 0.001372),
    ([1, 1, -2, 0, -1, 0], 0.001371),
    ([1, -3, 0, 2, -1, 0], -0.001253),
    ([1, 1, 0, 0, 2, 0], -0.001075),
    ([1, 1, -1, 0, 0, -1], 0.00102),
    ([1, -1, -1, 0, 0, 1], 9.01e-4),
    ([1, 0, 2, -1, 1, 0], 8.65e-4),
    ([1, -1, 1, 0, 0, -1], -7.94e-4),
    ([1, -1, -2, 2, 0, 0], 7.88e-4),
    ([1, 2, -2, 1, 1, 0], 7.82e-4),
    ([1, -4, 0, 3, 0, 0], -7.47e-4),
    ([1, -1, 2, 0, 1, 0], -7.45e-4),
    ([1, 3, -2, 0, 1, 0], 6.7e-4),
    ([1, 2, 0, -1, -1, 0], -6.03e-4),
    ([1, 0, 0, 1, -1, 0], -5.97e-4),
    ([1, -2, 2, 1, 0, 0], 5.42e-4),
    ([1, 4, -2, -1, 0, 0], 5.42e-4),
    ([1, -3, 3, 0, 0, -1], -5.41e-4),
    ([1, -2, 1, 1, 0, -1], -4.69e-4),
    ([1, -2, 3, -1, 0, -1], -4.4e-4),
    ([1, 0, -2, 1, -1, 0], 4.38e-4),
    ([1, -2, -1, 1, 0, 1], 4.22e-4),
    ([1, 4, -2, 1, 0, 0], 4.1e-4),
    ([1, -4, 4, -1, 0, 0], -3.74e-4),
    ([1, -4, 2, 1, -1, 0], -3.65e-4),
    ([1, 5, -2, 0, 0, 0], 3.45e-4),
    ([1, 3, 0, -2, 1, 0], 3.35e-4),
    ([1, -5, 2, 2, 0, 0], -3.21e-4),
    ([1, 2, 0, 1, 0, 0], -3.19e-4),
    ([1, 1, 3, 0, 0, -1], 3.07e-4),
    ([1, -2, 0, 1, -2, 0], 2.91e-4),
    ([1, 4, 0, -1, 2, 0], 2.9e-4),
    ([1, 1, -4, 0, 0, 2], -2.89e-4),
    ([1, 5, 0, -2, 0, 0], 2.86e-4),
    ([1, -1, 0, 2, 1, 0], 2.75e-4),
    ([1, -2, 1, 0, 0, 0], 2.71e-4),
    ([1, 4, -2, 1, 1, 0], 2.63e-4),
    ([1, -3, 4, -2, 0, 0], -2.45e-4),
    ([1, -1, 3, 0, 0, -1], 2.25e-4),
    ([1, 3, -3, 0, 0, 1], 2.25e-4),
    ([1, 5, -2, 0, 1, 0], 2.21e-4),
    ([1, 1, 2, 0, 1, 0], -2.02e-4),
    ([1, 2, 0, 1, 1, 0], -2e-4),
    ([1, -5, 4, 0, 0, 0], -1.99e-4),
    ([1, -2, 0, -1, -2, 0], 1.92e-4),
    ([1, 5, 0, -2, 1, 0], 1.83e-4),
    ([1, 1, 2, -2, 0, 0], 1.83e-4),
    ([1, 1, -2, 2, 0, 0], 1.83e-4),
    ([1, -2, 2, 1, 1, 0], -1.7e-4),
    ([1, 0, 3, -1, 0, -1], 1.69e-4),
    ([1, 2, -3, 1, 0, 1], 1.68e-4),
    ([1, -2, -2, 3, 0, 0], 1.62e-4),
    ([1, -1, 2, -2, 0, 0], 1.49e-4),
    ([1, -4, 3, 1, 0, -1], -1.47e-4),
    ([1, -4, 0, 3, -1, 0], -1.41e-4),
    ([1, -1, -2, 2, -1, 0], 1.38e-4),
    ([1, -2, 0, 3, 0, 0], 1.36e-4),
    ([1, 4, 0, -3, 0, 0], 1.36e-4),
    ([1, 0, 1, 1, 0, -1], 1.27e-4),
    ([1, 2, -1, -1, 0, 1], 1.27e-4),
    ([1, 2, -2, 1, -1, 0], -1.26e-4),
    ([1, 0, 0, -1, -2, 0], -1.21e-4),
    ([1, 2, 0, 1, 2, 0], -1.21e-4),
    ([1, 2, -2, -1, -1, 0], 1.17e-4),
    ([1, 0, 0, 1, 2, 0], -1.16e-4),
    ([1, 0, 1, 0, 0, 0], -1.14e-4),
    ([1, 2, -1, 0, 0, 0], -1.14e-4),
    ([1, 0, 2, -1, -1, 0], -1.14e-4),
    ([1, -1, -2, 0, -2, 0], 1.14e-4),
    ([1, -3, 1, 0, 0, 1], 1.13e-4),
    ([1, 3, -2, 0, -1, 0], 1.09e-4),
    ([1, -1, -1, 0, -1, 1], 1.08e-4),
    ([1, 4, -2, -1, 1, 0], 1.06e-4),
    ([1, 2, 1, -1, 0, -1], -1.06e-4),
    ([1, 0, -1, 1, 0, 1], -1.06e-4),
    ([1, -2, 4, -1, 0, 0], 1.05e-4),
    ([1, 4, -4, 1, 0, 0], 1.04e-4),
    ([1, -3, 1, 2, 0, -1], -1.03e-4),
    ([1, -3, 3, 0, -1, -1], -1e-4),
    ([1, 1, 2, 0, 2, 0], -1e-4),
    ([1, 1, -2, 0, -2, 0], -1e-4),
    ([1, 3, 0, 0, 3, 0], 9.9e-5),
    ([1, -1, 2, 0, -1, 0], -9.8e-5),
    ([1, -2, 1, -1, 0, 1], 9.3e-5),
    ([1, 0, -3, 1, 0, 1], 9.3e-5),
    ([1, -3, -1, 2, 0, 1], 9e-5),
    ([1, 2, 0, -1, 2, 0], -8.8e-5),
    ([1, 6, -2, -1, 0, 0], 8.3e-5),
    ([1, 2, 2, -1, 0, 0], -8.3e-5),
    ([1, -1, 1, 0, -1, -1], -8.2e-5),
    ([1, -2, 3, -1, -1, -1], -8.1e-5),
    ([1, -1, 0, 0, 0, 2], -7.9e-5),
    ([1, -5, 0, 4, 0, 0], -7.7e-5),
    ([1, 1, 0, 0, 0, -2], -7.5e-5),
    ([1, -2, 1, 1, -1, -1], -7.5e-5),
    ([1, 1, -1, 0, 1, 1], -7.5e-5),
    ([1, 1, 2, 0, 0, -2], 7.1e-5),
    ([1, -3, 1, 1, 0, 0], 7.1e-5),
    ([1, -4, 4, -1, -1, 0], -7.1e-5),
    ([1, 1, 0, -2, -1, 0], 6.8e-5),
    ([1, -2, -1, 1, -1, 1], 6.8e-5),
    ([1, -3, 2, 2, 0, 0], 6.5e-5),
    ([1, 5, -2, -2, 0, 0], 6.5e-5),
    ([1, 3, -4, 2, 0, 0], 6.4e-5),
    ([1, 1, -2, 0, 0, 2], 6.4e-5),
    ([1, -1, 4, -2, 0, 0], 6.4e-5),
    ([1, 2, 2, -1, 1, 0], -6.4e-5),
    ([1, -5, 2, 2, -1, 0], -6e-5),
    ([1, 1, -3, 0, -1, 1], 5.6e-5),
    ([1, 1, 1, 0, 1, -1], 5.6e-5),
    ([1, 6, -2, -1, 1, 0], 5.3e-5),
    ([1, -2, 2, -1, -2, 0], 5.3e-5),
    ([1, 4, -2, 1, 2, 0], 5.3e-5),
    ([1, -6, 4, 1, 0, 0], -5.3e-5),
    ([1, 5, -4, 0, 0, 0], 5.3e-5),
    ([1, -3, 4, 0, 0, 0], 5.3e-5),
    ([1, 1, 2, -2, 1, 0], 5.2e-5),
    ([1, -2, 1, 0, -1, 0], 5e-5),
    ([0, 2, 0, 0, 0, 0], -0.066607),
    ([0, 1, 0, -1, 0, 0], -0.035184),
    ([0, 0, 2, 0, 0, 0], -0.030988),
    ([0, 0, 0, 0, 1, 0], 0.027929),
    ([0, 2, 0, 0, 1, 0], -0.027616),
    ([0, 3, 0, -1, 0, 0], -0.012753),
    ([0, 1, -2, 1, 0, 0], -0.006728),
    ([0, 2, -2, 0, 0, 0], -0.005837),
    ([0, 3, 0, -1, 1, 0], -0.005286),
    ([0, 0, 1, 0, 0, -1], -0.004921),
    ([0, 2, 0, -2, 0, 0], -0.002884),
    ([0, 2, 0, 0, 2, 0], -0.002583),
    ([0, 3, -2, 1, 0, 0], -0.002422),
    ([0, 1, 0, -1, -1, 0], 0.00231),
    ([0, 1, 0, -1, 1, 0], 0.002283),
    ([0, 4, -2, 0, 0, 0], -0.002037),
    ([0, 1, 0, 1, 0, 0], 0.001883),
    ([0, 0, 3, 0, 0, -1], -0.001811),
    ([0, 4, 0, -2, 0, 0], -0.001687),
    ([0, 3, -2, 1, 1, 0], -0.001004),
    ([0, 3, -2, -1, 0, 0], -9.25e-4),
    ([0, 4, -2, 0, 1, 0], -8.44e-4),
    ([0, 0, 2, 0, 1, 0], 7.66e-4),
    ([0, 1, 0, 1, 1, 0], 7.66e-4),
    ([0, 4, 0, -2, 1, 0], -7e-4),
    ([0, 3, 0, -1, 2, 0], -4.95e-4),
    ([0, 5, -2, -1, 0, 0], -4.92e-4),
    ([0, 1, 2, -1, 0, 0], 4.91e-4),
    ([0, 1, -2, 1, -1, 0], 4.83e-4),
    ([0, 1, -2, 1, 1, 0], 4.37e-4),
    ([0, 2, -2, 0, -1, 0], -4.16e-4),
    ([0, 2, -3, 0, 0, 1], -3.84e-4),
    ([0, 2, -2, 0, 1, 0], 3.74e-4),
    ([0, 0, 2, -2, 0, 0], -3.12e-4),
    ([0, 1, -3, 1, 0, 1], -2.88e-4),
    ([0, 0, 0, 0, 2, 0], -2.73e-4),
    ([0, 0, 1, 0, 0, 1], 2.59e-4),
    ([0, 1, 2, -1, 1, 0], 2.45e-4),
    ([0, 3, 0, -3, 0, 0], -2.32e-4),
    ([0, 2, 1, 0, 0, -1], 2.29e-4),
    ([0, 1, -1, -1, 0, 1], -2.16e-4),
    ([0, 1, 0, 1, 2, 0], 2.06e-4),
    ([0, 5, -2, -1, 1, 0], -2.04e-4),
    ([0, 2, -1, 0, 0, 1], -2.02e-4),
    ([0, 2, 2, -2, 0, 0], 2e-4),
    ([0, 1, -1, 0, 0, 0], 1.95e-4),
    ([0, 5, 0, -3, 0, 0], -1.9e-4),
    ([0, 2, 0, -2, 1, 0], 1.87e-4),
    ([0, 1, 1, -1, 0, -1], 1.8e-4),
    ([0, 3, -4, 1, 0, 0], -1.79e-4),
    ([0, 0, 2, 0, 2, 0], 1.7e-4),
    ([0, 2, 0, -2, -1, 0], 1.53e-4),
    ([0, 4, -3, 0, 0, 1], -1.37e-4),
    ([0, 3, -1, -1, 0, 1], -1.19e-4),
    ([0, 0, 2, 0, 0, -2], -1.19e-4),
    ([0, 3, -3, 1, 0, 1], -1.12e-4),
    ([0, 2, -4, 2, 0, 0], -1.1e-4),
    ([0, 4, -2, -2, 0, 0], -1.1e-4),
    ([0, 3, 1, -1, 0, -1], 1.07e-4),
    ([0, 5, -4, 1, 0, 0], -9.5e-5),
    ([0, 3, -2, -1, -1, 0], -9.5e-5),
    ([0, 3, -2, 1, 2, 0], -9.1e-5),
    ([0, 4, -4, 0, 0, 0], -9e-5),
    ([0, 6, -2, -2, 0, 0], -8.1e-5),
    ([0, 5, 0, -3, 1, 0], -7.9e-5),
    ([0, 4, -2, 0, 2, 0], -7.9e-5),
    ([0, 2, 2, -2, 1, 0], 7.7e-5),
    ([0, 0, 4, 0, 0, -2], -7.3e-5),
    ([0, 3, -1, 0, 0, 0], 6.9e-5),
    ([0, 3, -3, -1, 0, 1], -6.7e-5),
    ([0, 4, 0, -2, 2, 0], -6.6e-5),
    ([0, 1, -2, -1, -1, 0], 6.5e-5),
    ([0, 2, -1, 0, 0, -1], 6.4e-5),
    ([0, 4, -4, 2, 0, 0], -6.2e-5),
    ([0, 2, 1, 0, 1, -1], 6e-5),
    ([0, 3, -2, -1, 1, 0], 5.9e-5),
    ([0, 4, -3, 0, 1, 1], -5.6e-5),
    ([0, 2, 0, 0, 3, 0], 5.5e-5),
    ([0, 6, -4, 0, 0, 0], -5.1e-5),
];

const MAIN_CONSTITUENTS: [usize; 11] = [0, 1, 2, 3, 109, 110, 111, 112, 263, 264, 265];
