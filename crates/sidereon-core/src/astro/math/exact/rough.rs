//! Doubles with a bound, for a question that has a clear answer.
//!
//! A [`Rough`] is a double `value` with the bound `error`, as in [`BoundedLanes`]: the exact
//! number differs from `value` by at most `2 error`, the comments bound it by `error`,
//! and the factor covers the rounding of the bounds. No result is a [`Rough`] number.
//! Where one decides an order, the order is that of the exact numbers.
//!
//! `u = 2^-53` is the rounding error of an operation relative to its result.

use std::cmp::Ordering;
use std::ops::{Add, Div, Mul, Neg, Sub};

use super::bound::times_power_of_two;
use super::dd::Dd;
use super::elementary::power_of_two;
use super::lane::{nearest_integer, two_prod, Lane};
use super::tables::*;
use super::{BoundedLanes, Decimal, Real};

/// `u`
const UNIT: f64 = f64::EPSILON / 2.0;
/// `2^-1000`: more than what an operation loses to underflow.
const TINY: f64 = f64::from_bits(0x0170_0000_0000_0000);
/// `2^-20`: the largest error, relative to an argument, for the short forms.
const SMALL_ERROR: f64 = f64::from_bits(0x3eb0_0000_0000_0000);
/// More than `1 + 2 SMALL_ERROR` to any power that occurs.
const BEND: f64 = 1.0001;

/// Doubles with bounds, one in each of `N` lanes; see [`BoundedLanes`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct Rough<const N: usize = 1> {
    pub(crate) value: Lane<N>,
    pub(crate) error: Lane<N>,
}

impl<const N: usize> From<BoundedLanes<N>> for Rough<N> {
    #[inline(always)]
    fn from(x: BoundedLanes<N>) -> Self {
        let value = x.hi + x.lo;
        Self {
            value,
            error: x.error + value.abs() * UNIT,
        }
    }
}

impl<const N: usize> From<Rough<N>> for BoundedLanes<N> {
    fn from(x: Rough<N>) -> Self {
        Self {
            hi: x.value,
            lo: Lane::of(0.0),
            error: x.error,
        }
    }
}

impl Rough {
    /// The same number in every lane.
    #[inline(always)]
    pub(crate) fn spread<const N: usize>(self) -> Rough<N> {
        Rough::from_lanes([self; N])
    }
}

impl<const N: usize> Rough<N> {
    #[inline(always)]
    pub(crate) fn from_lanes(numbers: [Rough; N]) -> Self {
        Self {
            value: Lane(numbers.map(|x| x.value.0[0])),
            error: Lane(numbers.map(|x| x.error.0[0])),
        }
    }

    #[inline(always)]
    pub(crate) fn lanes(self) -> [Rough; N] {
        std::array::from_fn(|i| Rough {
            value: Lane([self.value[i]]),
            error: Lane([self.error[i]]),
        })
    }

    /// Whether the bound is small against the number.
    #[inline(always)]
    fn is_close(self) -> bool {
        self.error.all_below(self.value.abs() * SMALL_ERROR)
    }

    /// A function by its form for [`BoundedLanes`] numbers.
    #[cold]
    #[inline(never)]
    fn slow(self, function: fn(BoundedLanes<N>) -> BoundedLanes<N>) -> Self {
        function(self.into()).into()
    }

    /// `x = n pi/512 + r` with `|r| <= 2^-8.35`: `n`, `sin r` and `cos r - 1`, for
    /// `|x| <= 64`.
    ///
    /// `r` is off by a few roundings of numbers below `2^-8`, and of the series
    /// less than `2^-60` is left out.
    #[inline(always)]
    fn turn(self) -> ([i64; N], Lane<N>, Lane<N>) {
        let k = nearest_integer(self.value * SIN_INVERSE_STEP);
        let (p, p2) = two_prod(k, Lane::of(SIN_STEP_1));
        let r = (self.value - p) - (p2 + k * SIN_STEP_2);
        let w = r * r;
        let sine = r + r * w * (w * (1.0 / 120.0) - 1.0 / 6.0);
        let cosine = w * (w * (w * (-1.0 / 720.0) + 1.0 / 24.0) - 0.5);
        (k.0.map(|k| k as i64), sine, cosine)
    }

    /// The sine of an angle of [`Rough::turn`] and `quarters` right angles, for 0 or 1.
    ///
    /// `S + (C sin r + S (cos r - 1))` for the sine `S` and cosine `C` of the multiple of
    /// `pi/512`. The table and the sum have `u` each, and all else is below
    /// `2^-8.3` and has a few `u` of that: less than `4u`.
    #[inline(always)]
    fn sine(
        (n, sine, cosine): ([i64; N], Lane<N>, Lane<N>),
        quarters: i64,
        error: Lane<N>,
    ) -> Self {
        let [start, slope] = Lane::columns(n.map(|n| {
            let j = (n & 255) as usize;
            let (s, c) = (SIN_TABLE[j].hi, SIN_TABLE[256 - j].hi);
            match ((n >> 8) + quarters) & 3 {
                0 => [s, c],
                1 => [c, -s],
                2 => [-s, -c],
                _ => [-c, s],
            }
        }));
        Self {
            value: start + (slope * sine + start * cosine),
            error: error + 4.0 * UNIT,
        }
    }

    /// Whether [`Rough::turn`] takes this angle.
    #[inline(always)]
    fn is_short_angle(self) -> bool {
        self.value.abs().all_at_most(Lane::of(64.0)) && self.error.all_below(Lane::of(SMALL_ERROR))
    }
}

impl<const N: usize> From<f64> for Rough<N> {
    #[inline(always)]
    fn from(x: f64) -> Self {
        // Zero for a finite number, and NaN otherwise.
        Self {
            value: Lane::of(x),
            error: Lane::of(x * 0.0),
        }
    }
}

impl<const N: usize> From<Decimal> for Rough<N> {
    #[inline(always)]
    fn from(decimal: Decimal) -> Self {
        let Dd { hi, lo } = decimal.value;
        let error = if decimal.exact && lo == 0.0 {
            0.0
        } else {
            UNIT * hi.abs() + TINY
        };
        Self {
            value: Lane::of(hi),
            error: Lane::of(error),
        }
    }
}

impl<const N: usize> Neg for Rough<N> {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self {
        Self {
            value: -self.value,
            ..self
        }
    }
}

impl<const N: usize> Add for Rough<N> {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        let value = self.value + rhs.value;
        Self {
            value,
            error: self.error + rhs.error + value.abs() * UNIT,
        }
    }
}

impl<const N: usize> Sub for Rough<N> {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self + -rhs
    }
}

impl<const N: usize> Mul for Rough<N> {
    type Output = Self;

    /// The errors change the product by `|a| db + |b| da + da db`. The first rule
    /// doubles each of them, and their product twice.
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        let value = self.value * rhs.value;
        let inherited =
            (self.value.abs() + self.error * 2.0) * rhs.error + rhs.value.abs() * self.error;
        Self {
            value,
            error: inherited + (value.abs() * UNIT + TINY),
        }
    }
}

impl<const N: usize> Div for Rough<N> {
    type Output = Self;

    /// The errors change the quotient by `(da + |q| db)/(|b| - db)`, for a divisor
    /// that is close. Its reciprocal is a normal number.
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        let value = self.value / rhs.value;
        let size = Lane::of(BEND) / rhs.value.abs();
        let known = rhs.is_close()
            && rhs
                .value
                .abs()
                .all_below(Lane::of(f64::from_bits(0x7e70_0000_0000_0000)));
        let error = (self.error + value.abs() * rhs.error) * size + (value.abs() * UNIT + TINY);
        Self {
            value,
            error: if known {
                error
            } else {
                Lane::of(f64::INFINITY)
            },
        }
    }
}

/// An operation with a double.
macro_rules! with_double {
    ($($trait:ident, $name:ident;)*) => {$(
        impl<const N: usize> $trait<f64> for Rough<N> {
            type Output = Self;

            #[inline(always)]
            fn $name(self, rhs: f64) -> Self {
                self.$name(Self::from(rhs))
            }
        }
    )*};
}
with_double! {
    Add, add;
    Sub, sub;
    Mul, mul;
    Div, div;
}

impl<const N: usize> Real for Rough<N> {
    const BITS: i32 = 50;

    #[inline(always)]
    fn product(a: f64, b: f64) -> Self {
        Self::from(a) * b
    }

    #[inline(always)]
    fn pi() -> Self {
        Self {
            value: Lane::of(PI.hi),
            error: Lane::of(4.0 * UNIT),
        }
    }

    #[inline(always)]
    fn undecided() -> Self {
        Self {
            value: Lane::of(f64::NAN),
            error: Lane::of(f64::INFINITY),
        }
    }

    #[inline(always)]
    fn with_remainder(self, bound: Self) -> Self {
        Self {
            error: self.error + (bound.value.abs() + bound.error),
            ..self
        }
    }

    /// Only for one lane.
    #[inline(always)]
    fn to_f64(self) -> f64 {
        const { assert!(N == 1) };
        self.value[0]
    }

    /// Only for one lane.
    #[inline(always)]
    fn is_negative(self) -> bool {
        const { assert!(N == 1) };
        self.value[0] < 0.0
    }

    /// Two doubles are compared as they are. Otherwise the difference is
    /// certain if it is larger than twice its error.
    #[inline(always)]
    fn compare(self, rhs: Self) -> Option<Ordering> {
        if (self.error + rhs.error).all_at_most(Lane::of(0.0)) {
            return self.value.order(rhs.value);
        }
        let Self { value, error } = self - rhs;
        if (error * 4.0).all_below(value.abs()) {
            value.order(Lane::of(0.0))
        } else {
            None
        }
    }

    /// The larger double is nearer to the larger number than the larger of the
    /// two errors, whichever that number is. A number that is not finite stays
    /// undecided.
    #[inline(always)]
    fn max(self, rhs: Self) -> Self {
        // Zero, or NaN.
        let doubt = (self.value + self.error + rhs.value + rhs.error) * 0.0;
        Self {
            value: self.value.larger(rhs.value),
            error: self.error.larger(rhs.error) + doubt,
        }
    }

    #[inline(always)]
    fn min(self, rhs: Self) -> Self {
        -Real::max(-self, -rhs)
    }

    #[inline(always)]
    fn abs(self) -> Self {
        Self {
            value: self.value.abs(),
            ..self
        }
    }

    #[inline(always)]
    fn scale(self, power: i32) -> Self {
        let scaled = |x: Lane<N>| Lane(x.0.map(|x| times_power_of_two(x, power)));
        Self {
            value: scaled(self.value),
            error: scaled(self.error) + TINY,
        }
    }

    /// The errors are those of [`BoundedLanes`].
    #[inline(always)]
    fn sqrt(self) -> Self {
        if !(self.is_close() && Lane::of(TINY).all_below(self.value)) {
            return self.slow(Real::sqrt);
        }
        let value = self.value.sqrt();
        Self {
            value,
            error: self.error * (0.5 * BEND) / value + value * UNIT,
        }
    }

    /// With `x = k ln2/128 + r`, `|r| <= 2^-8.5`, and `T = 2^(k/128)` from a table,
    /// `T + T (r + r^2/2 + ... + r^5/120)`. The table and the sum have `u` each, the
    /// second term a few `u` of `2^-8.4`, and `2^-60` is left out: less than `4u`.
    #[inline(always)]
    fn exp(self) -> Self {
        let in_range = self.value.abs().all_at_most(Lane::of(620.0))
            && self.error.all_below(Lane::of(SMALL_ERROR));
        if !in_range {
            return self.slow(Real::exp);
        }
        let k = nearest_integer(self.value * EXP_INVERSE_STEP);
        let r = (self.value - k * EXP_STEP_1) - k * EXP_STEP_2;
        let series = r * (r * (1.0 / 120.0) + 1.0 / 24.0) + 1.0 / 6.0;
        let series = r + r * r * (r * series + 0.5);
        let [t, power] = Lane::columns(k.0.map(|k| {
            let k = k as i64;
            [EXP_TABLE[(k & 127) as usize].hi, power_of_two(k >> 7)]
        }));
        let value = (t + t * series) * power;
        Self {
            value,
            error: value * (self.error * BEND + 4.0 * UNIT) + TINY,
        }
    }

    #[cfg(test)]
    fn exp_m1(self) -> Self {
        self.slow(Real::exp_m1)
    }

    /// With `x = 2^e m`, `c` from a table near `1/m` and `r = c m - 1`, at most `2^-8`
    /// in magnitude and off by `u`: `(e ln2 - ln c) + (r - r^2/2 + ... + r^7/7)`. Less
    /// than `2^-67` of the series is left out, and its rounding and that of the
    /// small parts are far below `u`. The three sums of the large parts have `u` of
    /// the result, or `u` where they cancel.
    #[inline(always)]
    fn ln(self) -> Self {
        // 2^-900 and 2^900.
        let in_range = Lane::of(f64::from_bits(0x07b0_0000_0000_0000)).all_below(self.value)
            && self
                .value
                .all_below(Lane::of(f64::from_bits(0x7830_0000_0000_0000)));
        if !(in_range && self.is_close()) {
            return self.slow(Real::ln);
        }
        // The largest double below sqrt(1/2).
        const START: u64 = 0x3fe6_a09e_667f_3bcc;
        let [e, scale, c, l1, l2] = Lane::columns(self.value.0.map(|x| {
            let e = (x.to_bits().wrapping_sub(START) as i64) >> 52;
            let scale = power_of_two(-e);
            let [c, l1, l2, _] = LN_TABLE[(x * scale * 256.0) as usize - 181];
            [e as f64, scale, c, l1, l2]
        }));
        let r = c * (self.value * scale) - 1.0;
        let series = r * (r * (1.0 / 7.0) - 1.0 / 6.0) + 1.0 / 5.0;
        let series = r * (r * (r * series - 0.25) + 1.0 / 3.0) - 0.5;
        let large = e * LN2_1 + l1;
        let value = large + (r + (r * r * series + (e * LN2_2 + l2)));
        Self {
            value,
            error: self.error * scale * c * 1.01 + (value.abs() * (2.0 * UNIT) + 4.0 * UNIT),
        }
    }

    fn ln_1p(self) -> Self {
        self.slow(Real::ln_1p)
    }

    #[cfg(test)]
    fn pow(self, y: Self) -> Self {
        BoundedLanes::from(self).pow(y.into()).into()
    }

    #[cfg(test)]
    fn powi(self, n: i32) -> Self {
        BoundedLanes::from(self).powi(n).into()
    }

    #[inline(always)]
    fn sin_cos(self) -> (Self, Self) {
        if !self.is_short_angle() {
            return (self.slow(Real::sin), self.slow(Real::cos));
        }
        let turn = self.turn();
        (
            Self::sine(turn, 0, self.error),
            Self::sine(turn, 1, self.error),
        )
    }

    #[inline(always)]
    fn sin(self) -> Self {
        if !self.is_short_angle() {
            return self.slow(Real::sin);
        }
        Self::sine(self.turn(), 0, self.error)
    }

    #[inline(always)]
    fn cos(self) -> Self {
        if !self.is_short_angle() {
            return self.slow(Real::cos);
        }
        Self::sine(self.turn(), 1, self.error)
    }

    /// As [`BoundedLanes::atan2`], with `atan t + (z - z^3/3 + z^5/5)` for the multiple `t` of
    /// `1/256` next to the ratio, and `|z| <= 2^-9`.
    ///
    /// The numerator of `z` is off by `2u` of the larger coordinate and `z` by less than
    /// `2.1u`. The entry of the table has `u/2`, `pi` or its half `1.2u`, and the last two
    /// sums round by `u` and `2u`: less than `8u`.
    #[inline(always)]
    fn atan2(self, x: Self) -> Self {
        let (a, b) = (self.value.abs(), x.value.abs());
        let large = a.larger(b);
        let moved = self.error + x.error;
        // 2^-400 and 2^400. Next to the negative x-axis the angle jumps from pi to -pi,
        // so the sign of `self` has to be certain there.
        let known = Lane::of(f64::from_bits(0x26f0_0000_0000_0000)).all_below(large)
            && large.all_below(Lane::of(f64::from_bits(0x58f0_0000_0000_0000)))
            && moved.all_below(large * SMALL_ERROR)
            && (0..N).all(|i| x.value[i] > 0.0 || a[i] > 4.0 * self.error[i]);
        if !known {
            return BoundedLanes::from(self).atan2(x.into()).into();
        }
        let [small, t, entry, start, sign, turned] = Lane::columns(std::array::from_fn(|i| {
            let swapped = a[i] > b[i];
            let small = if swapped { b[i] } else { a[i] };
            let nearest = ((small / large[i] * 256.0 + 0.5) as usize).min(256);
            let (start, sign) = match (swapped, x.value[i] < 0.0) {
                (false, false) => (0.0, 1.0),
                (true, false) => (HALF_PI.hi, -1.0),
                (true, true) => (HALF_PI.hi, 1.0),
                (false, true) => (PI.hi, -1.0),
            };
            let turned = if self.value[i] < 0.0 { -1.0 } else { 1.0 };
            let entry = ATAN_TABLE[nearest].hi;
            [small, nearest as f64 / 256.0, entry, start, sign, turned]
        }));
        let reciprocal = Lane::of(1.0) / (large + small * t);
        let z = (small - large * t) * reciprocal;
        let w = z * z;
        let angle = entry + (z + z * w * (w * (1.0 / 5.0) - 1.0 / 3.0));
        Self {
            value: (start + sign * angle) * turned,
            error: moved * reciprocal * 1.01 + 8.0 * UNIT,
        }
    }

    fn normal_tail(self) -> Self {
        self.slow(Real::normal_tail)
    }

    #[cfg(test)]
    fn ln_normal_tail(self) -> Self {
        self.slow(Real::ln_normal_tail)
    }

    fn normal_tail_inverse(self) -> Self {
        self.slow(Real::normal_tail_inverse)
    }
}
