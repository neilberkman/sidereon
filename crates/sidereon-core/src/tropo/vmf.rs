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

use crate::astro::math::exact::{quickly, BoundedLanes, Decimal, Formula, Real, Undecided};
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
                // A division of 64 bits is faster, and three centuries fit into it.
                let within_year = i64::try_from(nanos).map_or_else(
                    |_| nanos.rem_euclid(YEAR_NS),
                    |nanos| nanos.rem_euclid(YEAR_NS as i64).into(),
                );
                let rest = (within_year + origin) % YEAR_NS;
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

/// `2^-80`: the bound of [`Mapping::quick`], relative to a factor.
const QUICK_ERROR: f64 = f64::from_bits(0x3af0_0000_0000_0000);

impl Mapping {
    /// The factors, for ordinary arguments and if one bound for the whole formula
    /// tells their rounding.
    ///
    /// Then every sum that depends on the elevation or the coefficients has terms of
    /// one sign, so relative errors do not grow in it. In `variation` at least `c10`
    /// is left where the seasonal term cancels, and the errors there are absolute.
    ///
    /// The seasonal angle has at most three parts of up to a year and is off by `2^-92`,
    /// which is below `2^-94` of `ch`. The sine of the elevation is at least `2^-9` and
    /// off by `2^-95`, or `2^-86` of itself. The numerator has two factors that contain
    /// it and the denominator three: `5 * 2^-86`.
    ///
    /// An operation rounds by at most `2^-98` of its result and `2^-51` of the low
    /// parts. The low part of a sine or cosine is below `2^-46`, or `2^-37` of the sine of
    /// the elevation. Relative to their numbers, the low parts of two factors add up in
    /// the product, and a sum of terms of one sign has at most the larger one. `s + c` and
    /// `q` stay below `2^-41`, since `c` is at least 0.04 and `b` at least 0.0014, so with
    /// `s` as a factor once, `s q` and what contains it stay below `2^-36`. The twelve
    /// operations on numbers that contain the sine add at most `12 * 2^-87`. The others,
    /// fewer than 40, add `2^-95` each. Together that is below `2^-82`.
    #[inline(always)]
    fn quick(&self) -> Option<[f64; 2]> {
        let coefficients = 1.0e-9..0.5;
        let is_ordinary = (0.002..1.6).contains(&self.elevation_rad)
            && self.lat_rad.abs() < 1.6
            && coefficients.contains(&self.ah)
            && coefficients.contains(&self.aw);
        if !is_ordinary {
            return None;
        }
        let factors = self.evaluate::<BoundedLanes>();
        BoundedLanes::round_all(factors.map(|factor| factor.with_relative_error(QUICK_ERROR)))
    }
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
    let mapping = Mapping {
        elevation_rad,
        lat_rad,
        phase,
        ah,
        aw,
    };
    let [mh, mw] = mapping
        .quick()
        .map_or_else(|| quickly(&mapping), Ok)
        .or_else(Undecided::assume)
        .unwrap_or([f64::NAN; 2]);
    Vmf1Components { mh, mw }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::astro::math::exact::{nearest, Wide};

    /// The quick form at the ends of its range and inside, against 256 bits.
    #[test]
    fn quick_factors_keep_their_bound() {
        type Exact = Wide<4>;
        let mut largest = 0.0_f64;
        let mut decided = 0;
        for index in 0..6_000_u32 {
            // Multiples of irrational numbers.
            let part = |k: f64| (f64::from(index) * k).fract();
            let elevation_rad = match index % 4 {
                0 => 0.002 + 0.02 * part(0.618_033_988_7),
                1 => std::f64::consts::PI / 512.0 * (0.5 + (256.0 * part(0.618_033_988_7)).floor()),
                _ => 0.002 + 1.597 * part(0.618_033_988_7),
            };
            let size = |k: f64| libm::pow(10.0, -0.31 - 8.6 * part(k));
            let days = part(0.324_717_957_2);
            let mapping = Mapping {
                elevation_rad,
                lat_rad: 1.599 * (2.0 * part(0.754_877_666_2) - 1.0),
                phase: if index % 2 == 0 {
                    SeasonalPhase {
                        parts: [(YEAR_NS as f64 * days).floor(), part(0.41), 0.0],
                        year: YEAR_NS as f64,
                    }
                } else {
                    SeasonalPhase {
                        parts: [(366.0 * days).floor(), part(0.41), -PHASE_ORIGIN_JD],
                        year: YEAR_D,
                    }
                },
                ah: size(0.569_840_290_9),
                aw: size(0.430_159_709_1),
            };
            let exact = mapping.evaluate::<Exact>();
            let results = mapping.evaluate::<BoundedLanes>();
            for (result, exact) in results.into_iter().zip(exact) {
                let distance = exact - result.hi[0] - result.lo[0];
                largest = largest.max((distance / exact).to_f64().abs());
            }
            if let Some(results) = mapping.quick() {
                assert_eq!(Some(results), nearest(&mapping).ok());
                decided += 1;
            }
        }
        println!("2^{}, {decided} decided", libm::log2(largest));
        assert!(largest <= QUICK_ERROR, "{largest:e}");
        assert!(largest >= QUICK_ERROR / 4096.0, "{largest:e}");
        assert!(decided > 5_990);
    }

    /// The bound is derived for arguments in these ranges only.
    #[test]
    fn the_quick_form_takes_ordinary_arguments_only() {
        let is_taken = |elevation_rad: f64, lat_rad: f64, ah: f64, aw: f64| {
            let phase = SeasonalPhase {
                parts: [0.3 * YEAR_D, 0.0, 0.0],
                year: YEAR_D,
            };
            let mapping = Mapping {
                elevation_rad,
                lat_rad,
                phase,
                ah,
                aw,
            };
            mapping.quick().is_some()
        };
        let (e, lat, a) = (0.7, 0.8, 0.001);
        for (inside, outside) in [
            (0.002, 0.002_f64.next_down()),
            (1.6_f64.next_down(), 1.6),
            (e, -e),
            (e, f64::NAN),
        ] {
            assert!(is_taken(inside, lat, a, a), "{inside}");
            assert!(!is_taken(outside, lat, a, a), "{outside}");
        }
        for sign in [1.0, -1.0] {
            assert!(is_taken(e, sign * 1.6_f64.next_down(), a, a));
            assert!(!is_taken(e, sign * 1.6, a, a));
        }
        for (inside, outside) in [(1.0e-9, 1.0e-9_f64.next_down()), (0.5_f64.next_down(), 0.5)] {
            assert!(is_taken(e, lat, inside, a) && is_taken(e, lat, a, inside));
            assert!(!is_taken(e, lat, outside, a) && !is_taken(e, lat, a, outside));
        }
    }

    /// Instants before and after the range of the faster division.
    #[test]
    fn a_year_has_one_phase() {
        use crate::astro::time::model::{InstantRepr, TimeScale};
        let phase = |nanos: i128| {
            let phase = SeasonalPhase::from(Instant {
                scale: TimeScale::Utc,
                repr: InstantRepr::Nanos(nanos),
            });
            phase.parts.map(f64::to_bits)
        };
        for years in [-400, -293, -292, -1, 1, 291, 292, 400] {
            for start in [0, 1, YEAR_NS - 1, 12_345_678_901_234_567] {
                assert_eq!(phase(start), phase(start + years * YEAR_NS));
            }
        }
    }
}
