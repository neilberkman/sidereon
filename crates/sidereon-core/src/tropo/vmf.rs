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
//! empirical `b` and `c` parameters use the published constants:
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
//!
//! # Rounding
//!
//! Both factors are the exact values of these equations, each rounded once to
//! the nearest double, ties to even. The published constants are read as exact
//! decimals. Elevation, latitude, `ah` and `aw` are the doubles they are, and
//! the epoch is the exact sum of its parts: whole seconds and a fraction,
//! nanoseconds, or the two parts of a Julian date. An epoch inside an inserted
//! leap second counts as the one that
//! [`civil_clock_instant`](crate::astro::time::civil::civil_clock_instant) gives.

use crate::astro::math::exact::{nearest, Decimal, Formula, Real, Undecided};
use crate::astro::time::civil::civil_clock_instant;
use crate::astro::time::model::{Instant, InstantRepr};
use crate::astro::time::RtklibEpoch;

/// Seconds in a year of 365.25 days.
const YEAR_S: i128 = 31_557_600;
/// Nanoseconds in a year of 365.25 days.
const YEAR_NS: i128 = YEAR_S * 1_000_000_000;
/// Days in the year.
const YEAR_D: f64 = 365.25;
/// Seconds from the phase origin, 1980-01-28 00:00:00 (`MJD 44266`), to J2000.0
/// (`MJD 51544.5`), modulo one year: `7278.5 mod 365.25 = 338.75` days.
const J2000_PHASE_S: i128 = 29_268_000;
/// The Julian date of the phase origin, `2444266.5`, modulo `365.25` days.
const PHASE_ORIGIN_JD: f64 = 13.5;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Vmf1Components {
    /// Hydrostatic mapping factor (dimensionless), no height correction.
    pub mh: f64,
    /// Wet mapping factor (dimensionless).
    pub mw: f64,
}

/// The seasonal phase `(MJD - 44266)/365.25`, less a whole number of years, as
/// the sum of `parts` over `year`. Nothing is rounded.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SeasonalPhase {
    parts: [f64; 3],
    year: f64,
}

impl From<Instant> for SeasonalPhase {
    fn from(epoch: Instant) -> Self {
        match civil_clock_instant(epoch).repr {
            InstantRepr::Nanos(nanos) => {
                let origin = J2000_PHASE_S * 1_000_000_000;
                let rest = (nanos.rem_euclid(YEAR_NS) + origin).rem_euclid(YEAR_NS);
                // Fewer than 2^55 nanoseconds.
                let high = rest as f64;
                Self {
                    parts: [high, (rest - high as i128) as f64, 0.0],
                    year: YEAR_NS as f64,
                }
            }
            InstantRepr::JulianDate(split) => Self {
                parts: [
                    libm::fmod(split.jd_whole, YEAR_D),
                    libm::fmod(split.fraction, YEAR_D),
                    -PHASE_ORIGIN_JD,
                ],
                year: YEAR_D,
            },
        }
    }
}

impl From<RtklibEpoch> for SeasonalPhase {
    fn from(epoch: RtklibEpoch) -> Self {
        let (whole_j2000_s, fraction_s) = epoch.parts();
        let whole = (i128::from(whole_j2000_s) + J2000_PHASE_S).rem_euclid(YEAR_S);
        Self {
            parts: [whole as f64, fraction_s, 0.0],
            year: YEAR_S as f64,
        }
    }
}

struct Mapping {
    elevation_rad: f64,
    lat_rad: f64,
    phase: SeasonalPhase,
    ah: f64,
    aw: f64,
}

impl Formula<2> for Mapping {
    #[inline(always)]
    fn evaluate<T: Real>(&self) -> [T; 2] {
        const BH: Decimal = Decimal::new("0.0029");
        const C0H: Decimal = Decimal::new("0.062");
        // `c10` and `c11 / 2`.
        const NORTH: [Decimal; 2] = [Decimal::new("0.001"), Decimal::new("0.0025")];
        const SOUTH: [Decimal; 2] = [Decimal::new("0.002"), Decimal::new("0.0035")];
        const BW: Decimal = Decimal::new("0.00146");
        const CW: Decimal = Decimal::new("0.04391");

        let [a, b, c] = self.phase.parts;
        let angle = (T::from(a) + b + c) * (T::pi().scale(1) / self.phase.year);
        let seasonal = angle.cos();
        // cos(x + pi) = -cos x.
        let (seasonal, [c10, half_c11]) = if self.lat_rad < 0.0 {
            (-seasonal, SOUTH)
        } else {
            (seasonal, NORTH)
        };
        let variation = (seasonal + 1.0) * T::from(half_c11) + T::from(c10);
        let ch = variation * (-T::from(self.lat_rad).cos() + 1.0) + T::from(C0H);

        let sine = T::from(self.elevation_rad).sin();
        [
            continued_fraction(sine, self.ah.into(), BH.into(), ch),
            continued_fraction(sine, self.aw.into(), BW.into(), CW.into()),
        ]
    }
}

/// The mapping factor as a single quotient. With `s = sin e`,
/// `p = 1 + c + b` and `q = s (s + c) + b` it is
/// `(p + a (1 + c)) q / (p (s q + a (s + c)))`.
#[inline(always)]
fn continued_fraction<T: Real>(sine: T, a: T, b: T, c: T) -> T {
    let (one_c, sine_c) = (c + 1.0, sine + c);
    let p = one_c + b;
    let q = sine * sine_c + b;
    (p + one_c * a) * q / (p * (sine * q + sine_c * a))
}

/// Site-wise VMF1 hydrostatic and wet mapping factors.
///
/// `elevation_rad` is the satellite elevation angle in radians, `lat_rad` is
/// the receiver geodetic latitude in radians, and `ah`, `aw` are the positive
/// site-wise VMF1 `a` coefficients.
///
/// A factor is never a tie between two doubles: it is an algebraic function of
/// `exp(i t)` for a rational number `t` that is not zero, so by Lindemann's
/// theorem it is transcendental or that function is constant, and it is 1 where
/// the elevation is `pi/2`. Should a factor agree with a tie in some 2,200 bits,
/// it is rounded as that tie.
///
/// Arguments that are not finite give NaN.
pub(crate) fn vmf1_mapping(
    elevation_rad: f64,
    lat_rad: f64,
    phase: SeasonalPhase,
    ah: f64,
    aw: f64,
) -> Vmf1Components {
    let [mh, mw] = nearest(&Mapping {
        elevation_rad,
        lat_rad,
        phase,
        ah,
        aw,
    })
    .or_else(Undecided::assume)
    .unwrap_or([f64::NAN; 2]);
    Vmf1Components { mh, mw }
}
