//! Vienna Mapping Function 1 (VMF1) tropospheric mapping.
//!
//! Site-wise VMF1 (Böhm, Werl, and Schuh, "Troposphere mapping functions for
//! GPS and very long baseline interferometry from European Centre for
//! Medium-Range Weather Forecasts operational analysis data", 2006; Petit and
//! Luzum, eds., *IERS Conventions (2010)*, tropospheric mapping function
//! equations) maps zenith hydrostatic and wet delays through the Herring
//! ("Modeling atmospheric delays in the analysis of space geodetic data",
//! 1992) three-term continued fraction:
//!
//! ```text
//! m(e) = (1 + a / (1 + b / (1 + c))) / (sin e + a / (sin e + b / (sin e + c)))
//! ```
//!
//! The caller supplies the site-wise `a` coefficients (`ah`, `aw`) at the
//! station and epoch; no Niell height correction is applied because site-wise
//! `a` coefficients are already evaluated at the station altitude. The
//! empirical `b` and `c` parameters use the published decimal constants in
//! binary64:
//!
//! - hydrostatic: `bh = 0.0029`, `c0 = 0.062`,
//!   `ch = c0 + ((cos((d - 28) / 365.25 * 2π + ψ) + 1) * c11 / 2 + c10) * (1 - cos φ)`,
//!   with `(c10, c11, ψ) = (0.001, 0.005, 0)` for `φ >= 0` (Northern
//!   hemisphere) and `(0.002, 0.007, π)` for `φ < 0` (Southern hemisphere);
//! - wet: `bw = 0.00146`, `cw = 0.04391`.
//!
//! The seasonal day count `d = MJD - 44238` counts days continuously without
//! calendar-year resets from 1980-01-01 00:00:00 (`MJD 44239`, day `1.0`) over
//! a `365.25`-day Julian year, so `d - 28 = MJD - 44266` vanishes at
//! 1980-01-28 00:00:00 (`MJD 44266`). The published VMF1 `a` coefficients are
//! produced against this continuous 1980-referenced seasonal phase rather than
//! resetting on each calendar 1 January, so using `d = MJD - 44238` keeps the
//! hydrostatic `c` coefficient consistent with the published `a` series.

use crate::astro::constants::time::{DAYS_PER_JULIAN_YEAR, SECONDS_PER_DAY};
use crate::astro::time::civil::civil_clock_instant;
use crate::astro::time::model::{Instant, InstantRepr};
use crate::astro::time::RtklibEpoch;

use super::saastamoinen::mapf_from_sine;

/// Published VMF1 hydrostatic `b` coefficient (Böhm, Werl, and Schuh 2006).
const BH: f64 = 0.0029;
/// Published VMF1 hydrostatic base `c0` coefficient (Böhm, Werl, and Schuh 2006).
const C0H: f64 = 0.062;
/// Northern hemisphere `c10` coefficient (Böhm, Werl, and Schuh 2006).
const C10H_NORTH: f64 = 0.001;
/// Northern hemisphere `c11` coefficient (Böhm, Werl, and Schuh 2006).
const C11H_NORTH: f64 = 0.005;
/// Southern hemisphere `c10` coefficient (Böhm, Werl, and Schuh 2006).
const C10H_SOUTH: f64 = 0.002;
/// Southern hemisphere `c11` coefficient (Böhm, Werl, and Schuh 2006).
const C11H_SOUTH: f64 = 0.007;
/// Published VMF1 wet `b` coefficient (Böhm, Werl, and Schuh 2006).
const BW: f64 = 0.00146;
/// Published VMF1 wet `c` coefficient (Böhm, Werl, and Schuh 2006).
const CW: f64 = 0.04391;
/// Half of a 365.25-day Julian year (exact in binary64).
const HALF_JULIAN_YEAR_DAYS: f64 = 182.625;
/// Quarter of a 365.25-day Julian year (exact in binary64).
const QUARTER_JULIAN_YEAR_DAYS: f64 = 91.3125;
/// Exact seconds in one 365.25-day Julian year (`365.25 * 86_400`).
const JULIAN_YEAR_SECONDS: i128 = 31_557_600;
/// Exact nanoseconds in one 365.25-day Julian year.
const JULIAN_YEAR_NANOS: i128 = JULIAN_YEAR_SECONDS * 1_000_000_000;
/// Elapsed seconds from the VMF1 phase origin 1980-01-28 00:00:00 (`MJD 44266`,
/// `d = 28`) to J2000.0 (`MJD 51544.5`), reduced modulo one Julian year:
/// `(51544.5 - 44266.0) mod 365.25 = 338.75` days = `29_268_000` seconds.
const J2000_PHASE_OFFSET_SECONDS: i128 = 29_268_000;
/// Same J2000 phase offset in nanoseconds.
const J2000_PHASE_OFFSET_NANOS: i128 = J2000_PHASE_OFFSET_SECONDS * 1_000_000_000;
/// Julian date of the VMF1 phase origin 1980-01-28 00:00:00 (`JD 2444266.5`),
/// reduced modulo `365.25` days (`2444266.5 = 6692 * 365.25 + 13.5`).
const PHASE_ORIGIN_JD_MOD_JULIAN_YEAR: f64 = 13.5;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Vmf1Components {
    /// Hydrostatic mapping factor (dimensionless), no height correction.
    pub mh: f64,
    /// Wet mapping factor (dimensionless).
    pub mw: f64,
}

/// Reduced VMF1 seasonal day offset `(MJD - 44266) mod 365.25` in `[0, 365.25)`
/// from an [`Instant`].
///
/// Reducing modulo the exact binary64 period `365.25` days (or exact integer
/// seconds / nanoseconds) before multiplying by `pi` preserves full phase
/// precision for epochs arbitrarily far from 1980.
#[inline]
pub(crate) fn vmf1_phase_days_from_instant(epoch: Instant) -> f64 {
    match civil_clock_instant(epoch).repr {
        InstantRepr::Nanos(nanos) => {
            let rem_ns = (nanos.rem_euclid(JULIAN_YEAR_NANOS) + J2000_PHASE_OFFSET_NANOS)
                .rem_euclid(JULIAN_YEAR_NANOS);
            let whole_s = (rem_ns / 1_000_000_000) as f64;
            let frac_s = (rem_ns % 1_000_000_000) as f64 / 1.0e9;
            ((whole_s + frac_s) / SECONDS_PER_DAY).rem_euclid(DAYS_PER_JULIAN_YEAR)
        }
        InstantRepr::JulianDate(split) => {
            let jd_mod = libm::fmod(split.jd_whole, DAYS_PER_JULIAN_YEAR);
            let frac_mod = libm::fmod(split.fraction, DAYS_PER_JULIAN_YEAR);
            ((jd_mod - PHASE_ORIGIN_JD_MOD_JULIAN_YEAR) + frac_mod).rem_euclid(DAYS_PER_JULIAN_YEAR)
        }
    }
}

/// Reduced VMF1 seasonal day offset `(MJD - 44266) mod 365.25` in `[0, 365.25)`
/// from an [`RtklibEpoch`].
#[inline]
pub(crate) fn vmf1_phase_days_from_rtklib_epoch(epoch: RtklibEpoch) -> f64 {
    let (whole_j2000_s, fraction_s) = epoch.parts();
    let rem_s = (i128::from(whole_j2000_s).rem_euclid(JULIAN_YEAR_SECONDS)
        + J2000_PHASE_OFFSET_SECONDS)
        .rem_euclid(JULIAN_YEAR_SECONDS);
    ((rem_s as f64 + fraction_s) / SECONDS_PER_DAY).rem_euclid(DAYS_PER_JULIAN_YEAR)
}

/// Hydrostatic `c` coefficient (Böhm, Werl, and Schuh 2006, seasonal
/// latitude-dependent model), given geodetic latitude `lat_rad` and
/// `phase_days = (d - 28) mod 365.25` where `d = MJD - 44238`.
#[inline]
pub(crate) fn vmf1_hydrostatic_c(lat_rad: f64, phase_days: f64) -> f64 {
    let r = phase_days.rem_euclid(DAYS_PER_JULIAN_YEAR);
    let dist_from_zero = r.min(DAYS_PER_JULIAN_YEAR - r);
    let dist_from_half = (HALF_JULIAN_YEAR_DAYS - r).abs();
    let is_south = lat_rad < 0.0;

    // (cos(2π r / 365.25 + ψ) + 1) / 2 equals cos²(π r / 365.25) in the North
    // (ψ = 0) and sin²(π r / 365.25) in the South (ψ = π). Folding onto
    // [0, π/4] avoids cancellation near the seasonal minima.
    let seasonal = if dist_from_zero <= QUARTER_JULIAN_YEAR_DAYS {
        let angle = core::f64::consts::PI * (dist_from_zero / DAYS_PER_JULIAN_YEAR);
        let trig = if is_south {
            libm::sin(angle)
        } else {
            libm::cos(angle)
        };
        trig * trig
    } else {
        let angle = core::f64::consts::PI * (dist_from_half / DAYS_PER_JULIAN_YEAR);
        let trig = if is_south {
            libm::cos(angle)
        } else {
            libm::sin(angle)
        };
        trig * trig
    };

    let (c10, c11) = if is_south {
        (C10H_SOUTH, C11H_SOUTH)
    } else {
        (C10H_NORTH, C11H_NORTH)
    };
    let half_lat_sin = libm::sin(0.5 * lat_rad);
    let one_minus_cos_lat = 2.0 * half_lat_sin * half_lat_sin;
    C0H + (seasonal * c11 + c10) * one_minus_cos_lat
}

/// Evaluates the Herring (1992) continued fraction with overflow recovery for
/// extreme `a` near `f64::MAX`.
#[inline]
fn continued_fraction(sin_el: f64, a: f64, b: f64, c: f64) -> f64 {
    let direct = mapf_from_sine(sin_el, a, b, c);
    if direct.is_finite() && direct > 0.0 {
        return direct;
    }
    let d1 = 1.0 + b / (1.0 + c);
    let ds = sin_el + b / (sin_el + c);
    (ds / d1) * ((d1 / a + 1.0) / (ds * sin_el / a + 1.0))
}

/// Site-wise VMF1 hydrostatic and wet mapping factors.
///
/// `elevation_rad` is the satellite elevation angle in radians, `lat_rad` is
/// the receiver geodetic latitude in radians, `phase_days` is the continuous
/// 1980-referenced seasonal day offset `(MJD - 44266) mod 365.25` (where
/// `d = MJD - 44238` is `1.0` on 1980-01-01 00:00:00 and `d - 28` vanishes on
/// 1980-01-28 00:00:00), and `ah`, `aw` are the positive site-wise VMF1 `a`
/// coefficients.
pub(crate) fn vmf1_mapping(
    elevation_rad: f64,
    lat_rad: f64,
    phase_days: f64,
    ah: f64,
    aw: f64,
) -> Vmf1Components {
    let ch = vmf1_hydrostatic_c(lat_rad, phase_days);
    let sin_el = libm::sin(elevation_rad);
    let mh = continued_fraction(sin_el, ah, BH, ch);
    let mw = continued_fraction(sin_el, aw, BW, CW);
    Vmf1Components { mh, mw }
}
