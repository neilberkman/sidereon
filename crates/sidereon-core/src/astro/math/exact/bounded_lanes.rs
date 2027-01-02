//! A first step with less accuracy: double-doubles whose functions are good for
//! some 74 bits and whose bounds take few operations.
//!
//! The bound is an absolute error that every operation carries along, in every lane;
//! it is not one constant for a whole formula, relative to the size of its terms.
//!
//! [`quickly`] evaluates a [`Formula`] with [`BoundedLanes`] numbers. Where that decides
//! every rounding, the results are those of [`nearest`], which it calls
//! otherwise. That is seldom: a result has at least 10 bits more than a double.
//!
//! # The bound
//!
//! A [`BoundedLanes`] is `hi + lo` with a plain double `error`. The exact number differs from
//! `hi + lo` by at most `2 error`. The two parts are not normalized: after a sum that
//! cancels, `lo` may be of any size against `hi`. A function that needs a small low part
//! normalizes its argument first, which is exact.
//!
//! The formulas in the comments bound the distance by `error` itself, and are
//! evaluated in doubles without rounding upward. All of them are sums, products
//! and quotients of nonnegative numbers, so each rounding makes a bound too small
//! by the factor `1 - u` at most, with `u = 2^-53`. An operation has fewer than 40. The
//! factor 2 covers them for `2^53 ln 2 / 40 > 2^46` operations in a row, days of
//! computing. What underflows is covered by [`TINY`].
//!
//! A number that is not finite has a bound that is not finite, or a `hi` that is
//! NaN, and both stay in every later result. The comparisons are written so that
//! they are false then: such a number decides nothing.
//!
//! # Errors of an operation
//!
//! An operation has at most `2^-98 = 256 u^2` of its high part ([`ROUNDING`]) and `4u` of
//! its low parts ([`LOW_ROUNDING`]):
//!
//! - Sum: `a.hi + b.hi = s + t` exactly, with `|t| <= u |s|`. The sum of the low parts,
//!   at most `|lo| + |t|`, and the one with `t` round by `2u |lo| + u^2 |s|`.
//! - Product: `a.hi b.hi = p + t` exactly. The three products `c`, `d` and `e` with a low
//!   part round once and pass three sums, the last with `t`:
//!   `4u (|c| + |d| + |e|) + u^2 |p|`.
//! - Quotient: `b` is normalized, `r` is the rounded reciprocal of `b.hi`, and
//!   `q = a.hi r` is off by `2u`, so `a.hi - q b.hi` is exact up to one rounding of a
//!   number below `2u |a.hi|`. The rest `(a.hi - q b.hi) + (a.lo - q b.lo)` rounds by
//!   `7u^2 |a.hi| + 2u |a.lo|`. It is at most `3u |a.hi| + |a.lo|`, and its product with
//!   `r` for `1/b` is off by `3u` of it. In all `16u^2 |q| + 5u |a.lo r|`, for which `8u`
//!   of the second is taken.
//! - Root `s` of a normalized number: the correction is below `1.5u s` and off by
//!   `6u^2 s`. The next one, left out, is half of its square over `s`: less than
//!   `8u^2 s`.

use std::cmp::Ordering;
use std::ops::{Add, Div, Mul, Neg, Sub};

use super::bound::{times_power_of_two, UpperBound};
use super::bounded::{Bounded, Kernel, Rounding};
use super::dd::{self, Dd};
use super::elementary::{power_of_two, tail_interval};
use super::lane::{fast_two_sum, nearest_integer, two_prod, two_sum, Lane};
use super::tables::*;
use super::{nearest, Decimal, Formula, Real, Undecided};

/// `2^-98`: the rounding error of an operation, relative to its result.
const ROUNDING: f64 = f64::from_bits(0x39d0_0000_0000_0000);
/// `2^-51 = 4u`
const LOW_ROUNDING: f64 = f64::from_bits(0x3cc0_0000_0000_0000);
/// `2^-1000`: more than what an operation loses to underflow.
const TINY: f64 = f64::from_bits(0x0170_0000_0000_0000);
/// `2^-75`: the relative error of [`BoundedLanes::exp`].
const EXP_ERROR: f64 = f64::from_bits(0x3b40_0000_0000_0000);
/// `2^-74`: the absolute error of [`BoundedLanes::ln`].
const LN_ERROR: f64 = f64::from_bits(0x3b50_0000_0000_0000);
/// `2^-95`: the absolute error of a sine or cosine.
const SINE_ERROR: f64 = f64::from_bits(0x3a00_0000_0000_0000);
/// `2^-95`: the absolute error of an angle.
const ANGLE_ERROR: f64 = f64::from_bits(0x3a00_0000_0000_0000);
/// `2^-75`: the relative error of [`BoundedLanes::scaled_tail`].
const TAIL_ERROR: f64 = f64::from_bits(0x3b40_0000_0000_0000);
/// `2^-20`: the largest error, relative to an argument, for the short forms.
const SMALL_ERROR: f64 = f64::from_bits(0x3eb0_0000_0000_0000);
/// More than `1 + 2 SMALL_ERROR` to any power that occurs.
const BEND: f64 = 1.0001;

/// The results of `formula`, each rounded once to the nearest double, ties to
/// even: [`nearest`] with a cheaper step before the others.
#[inline(always)]
pub(crate) fn quickly<const M: usize>(formula: &impl Formula<M>) -> Result<[f64; M], Undecided<M>> {
    match BoundedLanes::<1>::round_all(formula.evaluate()) {
        Some(results) => Ok(results),
        None => slowly(formula),
    }
}

#[cold]
#[inline(never)]
fn slowly<const M: usize>(formula: &impl Formula<M>) -> Result<[f64; M], Undecided<M>> {
    nearest(formula)
}

/// Double-doubles with bounds, one in each of `N` lanes; see the module text.
///
/// The lanes hold the numbers of `N` evaluations of one formula at different
/// places. They take the same branches: a comparison that does not have one
/// certain result for all lanes has none.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BoundedLanes<const N: usize = 1> {
    pub(crate) hi: Lane<N>,
    pub(crate) lo: Lane<N>,
    pub(crate) error: Lane<N>,
}

impl BoundedLanes {
    /// The doubles nearest to the exact numbers, if the bounds tell all of them.
    #[inline(always)]
    pub(crate) fn round_all<const M: usize>(values: [Self; M]) -> Option<[f64; M]> {
        let mut results = [0.0; M];
        for (result, value) in results.iter_mut().zip(values) {
            let Self { hi, lo, error } = value.settled();
            *result = Rounding::Nearest.decide(Dd::new(hi[0], lo[0]), 2.0 * error[0])?;
        }
        Some(results)
    }

    /// The same number with a bound relative to it, for a formula whose own analysis
    /// gives one. The bounds of its operations are not evaluated then.
    #[inline(always)]
    pub(crate) fn with_relative_error(self, error: f64) -> Self {
        Self {
            error: self.hi.abs() * error,
            ..self
        }
    }

    fn to_bounded(self) -> Bounded<Dd> {
        let Self { hi, lo, error } = self;
        if !(hi[0].is_finite() && lo[0].is_finite() && error[0].is_finite()) {
            return Bounded::undecided();
        }
        let bound = <Dd as Kernel>::Bound::of(2.0 * error[0]);
        Bounded::new((Dd::sum(hi[0], lo[0]), bound))
    }

    fn from_bounded(x: Bounded<Dd>) -> Self {
        Self {
            hi: Lane([x.value().hi]),
            lo: Lane([x.value().lo]),
            error: Lane([x.error().get()]),
        }
    }

    /// The same number in every lane.
    #[inline(always)]
    pub(crate) fn spread<const N: usize>(self) -> BoundedLanes<N> {
        BoundedLanes::from_lanes([self; N])
    }
}

impl<const N: usize> BoundedLanes<N> {
    #[inline(always)]
    pub(crate) fn from_lanes(numbers: [BoundedLanes; N]) -> Self {
        Self {
            hi: Lane(numbers.map(|x| x.hi[0])),
            lo: Lane(numbers.map(|x| x.lo[0])),
            error: Lane(numbers.map(|x| x.error[0])),
        }
    }

    #[inline(always)]
    pub(crate) fn lanes(self) -> [BoundedLanes; N] {
        std::array::from_fn(|i| BoundedLanes {
            hi: Lane([self.hi[i]]),
            lo: Lane([self.lo[i]]),
            error: Lane([self.error[i]]),
        })
    }

    /// The same number with `|lo| <= u |hi|`.
    #[inline(always)]
    pub(crate) fn settled(self) -> Self {
        let (hi, lo) = two_sum(self.hi, self.lo);
        Self { hi, lo, ..self }
    }

    /// The same number with `|lo| <= limit` for a limit that this ensures. Most
    /// numbers are so already, and a branch is faster than the sum.
    #[inline(always)]
    fn with_low_below(self, limit: Lane<N>) -> Self {
        if self.lo.abs().all_at_most(limit) {
            self
        } else {
            self.settled()
        }
    }

    /// The number, or its negative in the lanes where `sign` is below zero.
    #[inline(always)]
    fn with_sign_of(self, sign: Lane<N>) -> Self {
        let turned = |x: Lane<N>| {
            Lane(std::array::from_fn(|i| {
                if sign[i] < 0.0 {
                    -x[i]
                } else {
                    x[i]
                }
            }))
        };
        Self {
            hi: turned(self.hi),
            lo: turned(self.lo),
            ..self
        }
    }

    /// `R(x) = exp(x^2/2) Q(x)` for `0 <= x <= 35`, without the error of the argument.
    ///
    /// The polynomials of [`super::elementary`] in `t`, the offset from the center of an
    /// interval in units of its half width. Each term is below 0.0303 of the one
    /// before, so the result is at least 0.97 of the first one, and those from `t^16`
    /// on, left out, are below `2^-80.8` of that. Those from `t^5` on are below
    /// `2^-25.2` and evaluated in doubles: `u` for the first coefficient, `3u` for the
    /// sums after it and 0.2u for all that is in the smaller terms, or `2^-76.1`. The
    /// others are formed as in Horner's scheme with the exact errors of the high
    /// parts, and the rounding of the low ones is below `2^-100`. Together that is below
    /// `2^-75.9` of the result.
    #[inline(always)]
    pub(super) fn scaled_tail(self) -> Self {
        let [center, inverse, c0, c0_low, c1, c1_low, c2, c2_low, c3, c3_low, c4, c4_low] =
            Lane::columns(self.hi.0.map(|x| {
                let (index, center, inverse) = tail_interval(x);
                let c = &TAIL_LEADING[index];
                [
                    center, inverse, c[0].hi, c[0].lo, c[1].hi, c[1].lo, c[2].hi, c[2].lo, c[3].hi,
                    c[3].lo, c[4].hi, c[4].lo,
                ]
            }));
        let [c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15] =
            Lane::columns(self.hi.0.map(|x| {
                let (index, ..) = tail_interval(x);
                let (c, d) = (&TAIL_LEADING[index], &TAIL_TRAILING[index]);
                [
                    c[5].hi, c[6].hi, c[7].hi, c[8].hi, c[9].hi, c[10].hi, d[0], d[1], d[2], d[3],
                    d[4],
                ]
            }));
        let (offset, rest) = two_sum(self.hi, -center);
        let (t, t_low) = fast_two_sum(offset * inverse, (rest + self.lo) * inverse);
        let (t2, t3) = (t * t, t * t * t);
        let t4 = t2 * t2;
        let low = (c5 + t * c6) + (t2 * c7 + t3 * c8);
        let middle = (c9 + t * c10) + (t2 * c11 + t3 * c12);
        let high = c13 + t * c14 + t2 * c15;
        let mut sum = (low + t4 * (middle + t4 * high), Lane::of(0.0));
        for (c, c_low) in [
            (c4, c4_low),
            (c3, c3_low),
            (c2, c2_low),
            (c1, c1_low),
            (c0, c0_low),
        ] {
            let (p, p2) = two_prod(sum.0, t);
            let (s, e) = fast_two_sum(c, p);
            sum = (s, (e + p2) + (c_low + (sum.0 * t_low + sum.1 * t)));
        }
        Self {
            hi: sum.0,
            lo: sum.1,
            error: sum.0 * TAIL_ERROR,
        }
    }

    /// Whether the bound is small against the number.
    #[inline(always)]
    fn is_close(self) -> bool {
        self.error.all_below(self.hi.abs() * SMALL_ERROR)
    }

    /// The same angle for [`Turn`], if it takes it. A low part may be as large as the
    /// high one, so the limit is one for the high part of the normalized angle.
    #[inline(always)]
    fn short_angle(self) -> Option<Self> {
        // 2^-48
        let x = self.with_low_below(Lane::of(f64::from_bits(0x3cf0_0000_0000_0000)));
        let is_short =
            x.hi.abs().all_at_most(Lane::of(64.0)) && x.error.all_below(Lane::of(SMALL_ERROR));
        is_short.then_some(x)
    }

    /// A function by its form for double-doubles, for arguments outside of the
    /// range of the short one.
    #[cold]
    #[inline(never)]
    fn slow(self, function: fn(Bounded<Dd>) -> Bounded<Dd>) -> Self {
        let lanes = self.lanes();
        Self::from_lanes(lanes.map(|x| BoundedLanes::from_bounded(function(x.to_bounded()))))
    }

    #[cold]
    #[inline(never)]
    fn slow_pair(self, rhs: Self, function: fn(Bounded<Dd>, Bounded<Dd>) -> Bounded<Dd>) -> Self {
        let (a, b) = (self.lanes(), rhs.lanes());
        Self::from_lanes(std::array::from_fn(|i| {
            BoundedLanes::from_bounded(function(a[i].to_bounded(), b[i].to_bounded()))
        }))
    }

    /// Sine and cosine as accurate as those of the next step.
    #[inline(never)]
    pub(crate) fn slow_sin_cos(self) -> (Self, Self) {
        let both = self.lanes().map(|x| x.to_bounded().sin_cos());
        (
            Self::from_lanes(both.map(|(sine, _)| BoundedLanes::from_bounded(sine))),
            Self::from_lanes(both.map(|(_, cosine)| BoundedLanes::from_bounded(cosine))),
        )
    }
}

/// The angle `n pi/512 + r` with `|r| <= 2^-8.3`, and functions of `r`.
struct Turn<const N: usize> {
    n: [i64; N],
    /// `r = a + b`, where `a` is exact (see [`super::elementary`]) and `b` holds three
    /// numbers: the low part of the angle, at most `2^-47`, which it reaches only for a
    /// high part of 64; that of `n` times the first part of `pi/512`, a product below 64,
    /// at most `2^-48`; and `n` times the second part, below `2^-48.5`. So `b` is below
    /// `2^-46.1`. Its roundings and the rest of `pi/512` add up to less than `2^-98`.
    a: Lane<N>,
    /// `sin r - a` as the sum of these.
    sine: [Lane<N>; 2],
    /// `cos r - 1` as the sum of these.
    cosine: [Lane<N>; 3],
    error: Lane<N>,
}

impl<const N: usize> Turn<N> {
    /// For an angle from [`BoundedLanes::short_angle`].
    ///
    /// `1 - cos r` is `z/2 - z^2/24` for the double `z` next to `a^2`, both in two
    /// doubles, and a rest below `2^-54.3`: what `b` and the rounding of `z` add, and the
    /// terms from `r^6/720` on. `r - sin r` is `a^3/6` in two doubles and a rest below
    /// `2^-45.8`, which is mostly `-b`. It rounds by `u` of itself and `6u` of the terms
    /// from `r^5/120` on, below `2^-48.6`: `2^-97.9`. Of the series less than `2^-102` is
    /// left out, `b` in second order and the terms from `r^11` on.
    #[inline(always)]
    fn new(x: BoundedLanes<N>) -> Self {
        let k = nearest_integer(x.hi * SIN_INVERSE_STEP);
        let (p, p2) = two_prod(k, Lane::of(SIN_STEP_1));
        let a = x.hi - p;
        let b = (x.lo - p2) - k * SIN_STEP_2;
        let r = a + b;
        let (z, z2) = two_prod(a, a);
        let w = r * r;

        let (c, c2) = two_prod(a, z);
        let (d, d2) = two_prod(c, Lane::of(ONE_OVER_6.hi));
        let d2 = d2 + (c * ONE_OVER_6.lo + (c2 + a * z2 + z * b * 3.0) * ONE_OVER_6.hi);
        let fifth = w * w * r * (w * (w * (1.0 / 362_880.0) - 1.0 / 5_040.0) + 1.0 / 120.0);

        let (f, f2) = two_prod(z, z);
        let (g, g2) = two_prod(f, Lane::of(ONE_OVER_24.hi));
        let change = z2 + (a * 2.0 + b) * b;
        let g2 = g2 + (f * ONE_OVER_24.lo + (f2 + z * change * 2.0) * ONE_OVER_24.hi);
        let sixth = w * w * w * (w * (w * (1.0 / 3_628_800.0) - 1.0 / 40_320.0) + 1.0 / 720.0);
        Self {
            n: k.0.map(|k| k as i64),
            a,
            sine: [-d, b + (fifth - d2)],
            cosine: [z * -0.5, g, (g2 - sixth) - change * 0.5],
            error: x.error,
        }
    }

    /// The sine of the angle and `quarters` right angles, for 0 or 1.
    ///
    /// With `S` and `C` the sine and cosine of the multiple of `pi/512` from a
    /// table, it is `S + C sin r + S (cos r - 1)`. The products of the high parts and
    /// their sums with `S` are exact in two doubles. The low parts add up to less than
    /// `2^-45.7`, and the largest of them passes five roundings: `5u 2^-45.7 = 2^-96.4`.
    /// With `2^-98` and `2^-97.9` for `r`, what is left out of the series and `2^-108` for
    /// the table that is below `2^-95.6`.
    #[inline(always)]
    fn sine(&self, quarters: i64) -> BoundedLanes<N> {
        // The high and low parts of `S` and `C`.
        let entry = |n: i64| {
            let j = (n & 255) as usize;
            let (s, c) = (SIN_TABLE[j], SIN_TABLE[256 - j]);
            let (start, slope) = match ((n >> 8) + quarters) & 3 {
                0 => (s, c),
                1 => (c, -s),
                2 => (-s, -c),
                _ => (-c, s),
            };
            [start.hi, start.lo, slope.hi, slope.lo]
        };
        let [start, start_low, slope, slope_low] = Lane::columns(self.n.map(entry));
        let [sine, sine_low] = self.sine;
        let [cosine, cosine_2, cosine_low] = self.cosine;
        let (p, p2) = two_prod(slope, self.a);
        let (q, q2) = two_prod(start, cosine);
        let (r, r2) = two_prod(slope, sine);
        let (v, v2) = two_prod(start, cosine_2);
        let (t, e) = two_sum(start, p);
        let (t, f) = two_sum(t, q);
        let (t, g) = two_sum(t, r);
        let (t, h) = two_sum(t, v);
        let by_slope = slope_low * (self.a + sine) + slope * sine_low;
        let by_start = (start_low + start_low * (cosine + cosine_2)) + start * cosine_low;
        let low = ((e + f) + (g + h)) + (((p2 + q2) + (r2 + v2)) + (by_slope + by_start));
        BoundedLanes {
            hi: t,
            lo: low,
            error: self.error + SINE_ERROR,
        }
    }
}

impl<const N: usize> From<f64> for BoundedLanes<N> {
    #[inline(always)]
    fn from(x: f64) -> Self {
        // Zero for a finite number, and NaN otherwise.
        Self {
            hi: Lane::of(x),
            lo: Lane::of(0.0),
            error: Lane::of(x * 0.0),
        }
    }
}

impl<const N: usize> From<Decimal> for BoundedLanes<N> {
    #[inline(always)]
    fn from(decimal: Decimal) -> Self {
        let Dd { hi, lo } = decimal.value;
        let error = if decimal.exact {
            0.0
        } else {
            ROUNDING * hi.abs() + TINY
        };
        Self {
            hi: Lane::of(hi),
            lo: Lane::of(lo),
            error: Lane::of(error),
        }
    }
}

impl<const N: usize> Neg for BoundedLanes<N> {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self {
        Self {
            hi: -self.hi,
            lo: -self.lo,
            error: self.error,
        }
    }
}

impl<const N: usize> Add for BoundedLanes<N> {
    type Output = Self;

    /// The error of a sum of doubles is a multiple of the least double, so the
    /// bound may be rounded to zero where it is below that.
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        let (hi, t) = two_sum(self.hi, rhs.hi);
        let lo = t + (self.lo + rhs.lo);
        let own = hi.abs() * ROUNDING + lo.abs() * LOW_ROUNDING;
        Self {
            hi,
            lo,
            error: (self.error + rhs.error) + own,
        }
    }
}

impl<const N: usize> Add<f64> for BoundedLanes<N> {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: f64) -> Self {
        let (hi, t) = two_sum(self.hi, Lane::of(rhs));
        let lo = t + self.lo;
        Self {
            hi,
            lo,
            error: self.error + lo.abs() * LOW_ROUNDING,
        }
    }
}

impl<const N: usize> Sub for BoundedLanes<N> {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self + -rhs
    }
}

impl<const N: usize> Sub<f64> for BoundedLanes<N> {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: f64) -> Self {
        self + -rhs
    }
}

impl<const N: usize> Mul for BoundedLanes<N> {
    type Output = Self;

    /// The errors change the product by `|a| db + |b| da + da db`. The first rule
    /// doubles each of them, and their product twice.
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        let (hi, t) = two_prod(self.hi, rhs.hi);
        let (c, d, e) = (self.hi * rhs.lo, self.lo * rhs.hi, self.lo * rhs.lo);
        let inherited = (self.hi.abs() + self.lo.abs() + self.error * 2.0) * rhs.error
            + (rhs.hi.abs() + rhs.lo.abs()) * self.error;
        let own = hi.abs() * ROUNDING + (c.abs() + d.abs() + e.abs()) * LOW_ROUNDING;
        Self {
            hi,
            lo: t + (c + (d + e)),
            error: inherited + (own + TINY),
        }
    }
}

impl<const N: usize> Mul<f64> for BoundedLanes<N> {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: f64) -> Self {
        let (hi, t) = two_prod(self.hi, Lane::of(rhs));
        let c = self.lo * rhs;
        let own = hi.abs() * ROUNDING + c.abs() * LOW_ROUNDING;
        Self {
            hi,
            lo: t + c,
            error: self.error * rhs.abs() + (own + TINY),
        }
    }
}

impl<const N: usize> Div for BoundedLanes<N> {
    type Output = Self;

    /// The errors change the quotient by `(da + |q| db)/(|b| - db)`. The divisor
    /// has to be close, and below `2^1000`, where its reciprocal is a normal
    /// number.
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        let rhs = rhs.settled();
        let reciprocal = Lane::of(1.0) / rhs.hi;
        let hi = self.hi * reciprocal;
        let (p, t) = two_prod(hi, rhs.hi);
        let rest = ((self.hi - p) - t) + (self.lo - hi * rhs.lo);
        let size = hi.abs() + (self.lo * reciprocal).abs();
        let inherited = (self.error + TINY + size * rhs.error) * (reciprocal.abs() * BEND);
        let own = hi.abs() * ROUNDING + (self.lo * reciprocal).abs() * (2.0 * LOW_ROUNDING);
        let known = rhs.is_close()
            && rhs
                .hi
                .abs()
                .all_below(Lane::of(f64::from_bits(0x7e70_0000_0000_0000)));
        Self {
            hi,
            lo: rest * reciprocal,
            error: if known {
                inherited + (own + TINY)
            } else {
                Lane::of(f64::INFINITY)
            },
        }
    }
}

impl<const N: usize> Div<f64> for BoundedLanes<N> {
    type Output = Self;

    #[inline(always)]
    fn div(self, rhs: f64) -> Self {
        self / Self::from(rhs)
    }
}

impl<const N: usize> Real for BoundedLanes<N> {
    const BITS: i32 = 74;

    #[inline(always)]
    fn product(a: f64, b: f64) -> Self {
        let (hi, lo) = dd::two_prod(a, b);
        // Infinite or NaN for a product that is.
        let error = if hi.abs() > f64::from_bits(0x07b0_0000_0000_0000) {
            hi * 0.0
        } else {
            TINY
        };
        Self {
            hi: Lane::of(hi),
            lo: Lane::of(lo),
            error: Lane::of(error),
        }
    }

    #[inline(always)]
    fn pi() -> Self {
        Self {
            hi: Lane::of(PI.hi),
            lo: Lane::of(PI.lo),
            error: Lane::of(4.0 * ROUNDING),
        }
    }

    #[inline(always)]
    fn undecided() -> Self {
        Self {
            hi: Lane::of(f64::NAN),
            lo: Lane::of(f64::NAN),
            error: Lane::of(f64::INFINITY),
        }
    }

    #[inline(always)]
    fn with_remainder(self, bound: Self) -> Self {
        Self {
            error: self.error + (bound.hi.abs() + bound.lo.abs() + bound.error),
            ..self
        }
    }

    /// Only for one lane.
    #[inline(always)]
    fn to_f64(self) -> f64 {
        const { assert!(N == 1) };
        self.hi[0] + self.lo[0]
    }

    /// Only for one lane.
    #[inline(always)]
    fn is_negative(self) -> bool {
        const { assert!(N == 1) };
        self.hi[0] + self.lo[0] < 0.0
    }

    /// Two doubles are compared as they are. Otherwise the order is certain if the
    /// difference exceeds the distance that its bound allows, twice the error. The
    /// second factor of 2 is a margin.
    #[inline(always)]
    fn compare(self, rhs: Self) -> Option<Ordering> {
        let zero = Lane::of(0.0);
        let low = (self.lo.abs() + rhs.lo.abs()) + (self.error + rhs.error);
        if low.all_at_most(zero) {
            return self.hi.order(rhs.hi);
        }
        let Self { hi, lo, error } = self - rhs;
        let difference = hi + lo;
        if (error * 4.0).all_below(difference.abs()) {
            difference.order(zero)
        } else {
            None
        }
    }

    #[inline(always)]
    fn max(self, rhs: Self) -> Self {
        // With the values `a >= b` and errors `da` and `db`, the larger number is from
        // `a - 2 da` to `a + 2 max(da, db)`. The bound of the difference holds both
        // errors, and also the case that its sign is wrong.
        let Self { hi, lo, error } = self - rhs;
        let difference = hi + lo;
        Self::from_lanes(std::array::from_fn(|i| {
            let larger = if difference[i] < 0.0 { rhs } else { self };
            let open = if difference[i].abs() > 4.0 * error[i] {
                larger.error[i]
            } else {
                error[i]
            };
            BoundedLanes {
                hi: Lane([larger.hi[i]]),
                lo: Lane([larger.lo[i]]),
                error: Lane([open]),
            }
        }))
    }

    #[inline(always)]
    fn min(self, rhs: Self) -> Self {
        -Real::max(-self, -rhs)
    }

    #[inline(always)]
    fn abs(self) -> Self {
        self.with_sign_of(self.hi + self.lo)
    }

    #[inline(always)]
    fn scale(self, power: i32) -> Self {
        let scaled = |x: Lane<N>| Lane(x.0.map(|x| times_power_of_two(x, power)));
        Self {
            hi: scaled(self.hi),
            lo: scaled(self.lo),
            error: scaled(self.error) + TINY,
        }
    }

    /// The error `d` of the argument changes the root `s` by at most `d/(s + s')`, where
    /// `s'` is the exact one.
    #[inline(always)]
    fn sqrt(self) -> Self {
        let x = self.settled();
        // From 2^-900 on.
        if !(x.is_close() && Lane::of(f64::from_bits(0x07b0_0000_0000_0000)).all_below(x.hi)) {
            return self.slow(Real::sqrt);
        }
        let s = x.hi.sqrt();
        let half = Lane::of(0.5) / s;
        let (p, t) = two_prod(s, s);
        let rest = ((x.hi - p) - t) + x.lo;
        Self {
            hi: s,
            lo: rest * half,
            error: x.error * half * BEND + s * ROUNDING,
        }
    }

    /// With `x = k ln2/128 + r`, `|r| <= 2^-8.5`, and `T = 2^(k/128)` from a table,
    /// the result is `T (1 + r + r^2/2 + ... + r^7/5040)`.
    ///
    /// `r = a + b`, where `a` is exact (see [`super::elementary`]) and `b`, at most
    /// `2^-26.3`, holds the low parts with an error below `2^-78.6`. `T a` and
    /// `T a^2/2` are exact in two doubles each, and so are the sums of their high
    /// parts with `T`. The rest is evaluated in doubles, in units of `T`:
    ///
    /// - The terms from `r^3/6` on are below `2^-28.1`. The rounding of `r`, by
    ///   `2^-62`, changes them by `2^-80`; their own is `4.6u 2^-28.1 = 2^-78.9`; and
    ///   `2^-83` is left out.
    /// - With `b` they are below `2^-25.9`, and round in at most seven sums and
    ///   products from there on: `7u 2^-25.9 = 2^-76.1`.
    ///
    /// Together that is below `2^-75.6`.
    #[inline(always)]
    fn exp(self) -> Self {
        // The limit is one for the normalized argument. 2^-40
        let x = self.with_low_below(Lane::of(f64::from_bits(0x3d70_0000_0000_0000)));
        let in_range =
            x.hi.abs().all_at_most(Lane::of(620.0)) && x.error.all_below(Lane::of(SMALL_ERROR));
        if !in_range {
            return self.slow(Real::exp);
        }
        let k = nearest_integer(x.hi * EXP_INVERSE_STEP);
        let a = x.hi - k * EXP_STEP_1;
        let b = x.lo - k * EXP_STEP_2;
        let r = a + b;
        let (z, z2) = two_prod(a, a);
        let series = r * (r * (1.0 / 5_040.0) + 1.0 / 720.0) + 1.0 / 120.0;
        let series = r * r * r * (r * (r * series + 1.0 / 24.0) + 1.0 / 6.0);
        let rest = z2 * 0.5 + (b * (a + b * 0.5) + (b + series));

        let [t, t_low, power] = Lane::columns(k.0.map(|k| {
            let k = k as i64;
            let Dd { hi, lo } = EXP_TABLE[(k & 127) as usize];
            [hi, lo, power_of_two(k >> 7)]
        }));
        let (p, p2) = two_prod(t, a);
        let (q, q2) = two_prod(t, z * 0.5);
        let (s, e) = fast_two_sum(t, p);
        let (s, f) = fast_two_sum(s, q);
        let low = ((e + f) + (p2 + q2)) + ((t_low + t_low * (r + z * 0.5)) + t * rest);
        let size = s * power;
        Self {
            hi: size,
            lo: low * power,
            error: size * (self.error * BEND + EXP_ERROR) + TINY,
        }
    }

    #[inline(always)]
    #[cfg(test)]
    fn exp_m1(self) -> Self {
        self.slow(Real::exp_m1)
    }

    /// With `x = 2^e m` and `c` from a table near `1/m`, `r = c m - 1` is at most
    /// `2^-8`, and the result is `e ln2 - ln c + r - r^2/2 + ... + r^9/9`.
    ///
    /// `r = a + b` with `a` exact and `b`, below `2^-41.9` with the low part of `x`, off by
    /// less than `2^-93`. The first part of `e ln2 - ln c` is exact, its sums with `a` and
    /// `a^2/2` are exact in two doubles, and what is left out of its other parts and of
    /// `b^2/2` is below `2^-84`. The rest is evaluated in doubles. The terms from `r^3/3` on
    /// are below `2^-25.5`: `2^-77` for the rounding of `r`, `4.6u 2^-25.5 = 2^-76.3` for
    /// their own and `2^-83` for what is left out. The sums that they pass, four at most,
    /// round by `2^-76.5`. Together that is below `2^-74.9`.
    ///
    /// The error `d` of the argument changes the result by `d/x`, and `1/m` is at
    /// most `1.005 c`.
    #[inline(always)]
    fn ln(self) -> Self {
        // 2^-900 and 2^900.
        let x = self.with_low_below(self.hi.abs() * f64::from_bits(0x3d50_0000_0000_0000));
        let in_range = Lane::of(f64::from_bits(0x07b0_0000_0000_0000)).all_below(x.hi)
            && x.hi
                .all_below(Lane::of(f64::from_bits(0x7830_0000_0000_0000)));
        if !(in_range && x.is_close()) {
            return self.slow(Real::ln);
        }
        // The largest double below sqrt(1/2).
        const START: u64 = 0x3fe6_a09e_667f_3bcc;
        let [e, scale, c, l1, l2] = Lane::columns(x.hi.0.map(|x| {
            let e = (x.to_bits().wrapping_sub(START) as i64) >> 52;
            let scale = power_of_two(-e);
            let [c, l1, l2, _] = LN_TABLE[(x * scale * 256.0) as usize - 181];
            [e as f64, scale, c, l1, l2]
        }));
        let m = x.hi * scale;
        let (p, p2) = two_prod(c, m);
        let a = p - 1.0;
        let b = p2 + c * (x.lo * scale);
        let r = a + b;
        let (z, z2) = two_prod(a, a);
        let series = r * (r * (1.0 / 9.0) - 1.0 / 8.0) + 1.0 / 7.0;
        let series = r * (r * series - 1.0 / 6.0) + 1.0 / 5.0;
        let series = r * r * r * (r * (r * series - 0.25) + 1.0 / 3.0);
        let (s, f) = two_sum(e * LN2_1 + l1, a);
        let (s, g) = two_sum(s, z * -0.5);
        let low = (f + g) + ((e * LN2_2 + l2) + ((b - z2 * 0.5 - a * b) + series));
        let inherited = self.error * scale * c * 1.01;
        // The sum may cancel only next to 1, where both parts are small.
        Self {
            hi: s,
            lo: low,
            error: inherited + LN_ERROR + s.abs() * ROUNDING,
        }
    }

    #[inline(always)]
    fn ln_1p(self) -> Self {
        self.slow(Real::ln_1p)
    }

    #[inline(always)]
    #[cfg(test)]
    fn pow(self, y: Self) -> Self {
        self.slow_pair(y, Real::pow)
    }

    #[inline(always)]
    #[cfg(test)]
    fn powi(self, n: i32) -> Self {
        let lanes = self.lanes();
        Self::from_lanes(lanes.map(|x| BoundedLanes::from_bounded(x.to_bounded().powi(n))))
    }

    #[inline(always)]
    fn sin_cos(self) -> (Self, Self) {
        let Some(x) = self.short_angle() else {
            return self.slow_sin_cos();
        };
        let turn = Turn::new(x);
        (turn.sine(0), turn.sine(1))
    }

    #[inline(always)]
    fn sin(self) -> Self {
        let Some(x) = self.short_angle() else {
            return self.slow_sin_cos().0;
        };
        Turn::new(x).sine(0)
    }

    #[inline(always)]
    fn cos(self) -> Self {
        let Some(x) = self.short_angle() else {
            return self.slow_sin_cos().1;
        };
        Turn::new(x).sine(1)
    }

    /// With `q <= 1` the ratio of the smaller coordinate to the larger one, `t` the
    /// multiple of `1/256` next to it and `z = (q - t)/(1 + q t)`, `|z| <= 2^-9`,
    /// the angle is `atan t + z - z^3/3 + ... + z^9/9`, or that taken from `pi/2` or
    /// `pi`, up to the sign.
    ///
    /// `z = a + b`, where `a` is a rounded quotient and `b`, below `2^-52`, its
    /// correction from the exact remainder, off by less than `2^-102`. `z^3/3` is held
    /// in two doubles, and `2^-102` of the series is left out. The terms from `z^5/5` on are
    /// below `2^-47.3` and doubles, off by at most `12u` of that. The sums of the high
    /// parts are exact, and the low parts, all below `2^-47.1`, pass six more sums. That is
    /// less than `18u 2^-47.1`, and with the entries of the tables less than `2^-95.8`.
    ///
    /// Errors `dx` and `dy` turn the angle by `|x dy - y dx|/(r r')` for the distances
    /// `r` and `r'` of both points from the origin. With `r^2 = large^2 + small^2`, which
    /// is `large` times the denominator, that is at most `(dx + dy)` over the denominator,
    /// and `r/r'` is below 1.001.
    #[inline(always)]
    fn atan2(self, x: Self) -> Self {
        // The signs of both coordinates are those of their high parts then.
        let (y, x) = (self.settled(), x.settled());
        // For each lane the smaller coordinate, the larger one, the multiple of 1/256
        // next to their ratio, the angle that the other one is added to, and its sign.
        let [small, small_low, large, large_low, t, entry, entry_low, start, start_low, sign] =
            Lane::columns(std::array::from_fn(|i| {
                let size = |x: Self| match x.hi[i] < 0.0 {
                    true => (-x.hi[i], -x.lo[i]),
                    false => (x.hi[i], x.lo[i]),
                };
                let swapped = y.hi[i].abs() > x.hi[i].abs();
                let (small, large) = if swapped {
                    (size(x), size(y))
                } else {
                    (size(y), size(x))
                };
                let nearest = ((small.0 / large.0 * 256.0 + 0.5) as usize).min(256);
                let (start, sign) = match (swapped, x.hi[i] < 0.0) {
                    (false, false) => (Dd::ZERO, 1.0),
                    (true, false) => (HALF_PI, -1.0),
                    (true, true) => (HALF_PI, 1.0),
                    (false, true) => (PI, -1.0),
                };
                let entry = ATAN_TABLE[nearest];
                [
                    small.0,
                    small.1,
                    large.0,
                    large.1,
                    nearest as f64 / 256.0,
                    entry.hi,
                    entry.lo,
                    start.hi,
                    start.lo,
                    sign,
                ]
            }));
        let moved = y.error + x.error;
        // 2^-400 and 2^400. Next to the negative x-axis the angle jumps from pi to -pi,
        // so the sign of `y` has to be certain there.
        let known = Lane::of(f64::from_bits(0x26f0_0000_0000_0000)).all_below(large)
            && large.all_below(Lane::of(f64::from_bits(0x58f0_0000_0000_0000)))
            && moved.all_below(large * SMALL_ERROR)
            && (0..N).all(|i| x.hi[i] > 0.0 || y.hi[i].abs() > 4.0 * y.error[i]);
        if !known {
            return self.slow_pair(x, Real::atan2);
        }
        let (p, p2) = two_prod(large, t);
        let top = small - p;
        let top_low = small_low - (p2 + large_low * t);
        let (p, p2) = two_prod(small, t);
        let (bottom, f) = fast_two_sum(large, p);
        let bottom_low = f + (p2 + (large_low + small_low * t));
        let reciprocal = Lane::of(1.0) / bottom;
        let a = top * reciprocal;
        let (p, p2) = two_prod(a, bottom);
        let b = (((top - p) - p2) + (top_low - a * bottom_low)) * reciprocal;
        let (w, w2) = two_prod(a, a);
        let (c, c2) = two_prod(a, w);
        let (d, d2) = two_prod(c, Lane::of(ONE_OVER_3.hi));
        let d2 = d2 + (c * ONE_OVER_3.lo + (c2 + a * w2 + w * b * 3.0) * ONE_OVER_3.hi);
        let r = a + b;
        let r2 = r * r;
        let series = r2 * r2 * r * (r2 * (r2 * (1.0 / 9.0) - 1.0 / 7.0) + 1.0 / 5.0);
        let low = entry_low + (b + (series - d2));

        let (s, e) = fast_two_sum(entry, a);
        let (s, e2) = two_sum(s, -d);
        let (s, f) = two_sum(start, sign * s);
        Self {
            hi: s,
            lo: f + (start_low + sign * ((e + e2) + low)),
            error: moved * reciprocal * 1.01 + ANGLE_ERROR,
        }
        .with_sign_of(y.hi)
    }

    #[inline(always)]
    fn normal_tail(self) -> Self {
        let x = self.settled();
        // For more, the argument of the exponential is too large.
        let known =
            x.hi.abs().all_at_most(Lane::of(35.0)) && x.error.all_below(Lane::of(SMALL_ERROR));
        if !known {
            return self.slow(Real::normal_tail);
        }
        let magnitude = x.with_sign_of(x.hi);
        let (h, h2) = two_prod(x.hi, x.hi);
        let half_square = Self {
            hi: h * -0.5,
            lo: h2 * -0.5 - x.hi * x.lo,
            // 2^-94: the square of the low part, up to `u^2 x^2/2`, is left out, and `lo`,
            // below `1.5u x^2`, rounds by `2.5u^2 x^2`.
            error: Lane::of(f64::from_bits(0x3a10_0000_0000_0000)),
        };
        let density = half_square.exp();
        let mut tail = density * magnitude.scaled_tail();
        // The derivative is at most exp(-x^2/2)/sqrt(2 pi).
        tail.error = tail.error + density.hi * x.error * 0.4;
        let from_one = -tail + 1.0;
        let mut result = tail;
        for i in 0..N {
            if x.hi[i] < 0.0 {
                result.hi.0[i] = from_one.hi[i];
                result.lo.0[i] = from_one.lo[i];
                result.error.0[i] = from_one.error[i];
            }
        }
        result
    }

    #[inline(always)]
    #[cfg(test)]
    fn ln_normal_tail(self) -> Self {
        self.slow(Real::ln_normal_tail)
    }

    #[inline(always)]
    fn normal_tail_inverse(self) -> Self {
        self.slow(Real::normal_tail_inverse)
    }
}
