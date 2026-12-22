//! Lambert's problem: the two-body orbit between two positions in a given time.
//!
//! [`battin`] takes two geocentric positions `r1` and `r2` in kilometers and a
//! time of flight in seconds and returns the velocities at both ends in
//! kilometers per second. The gravitational parameter is the EGM96 / JGM-3
//! value, exactly the decimal `398600.4415` km^3/s^2.
//!
//! # Results
//!
//! Every velocity component is the exact solution for the given doubles,
//! rounded once to the nearest double, ties to even. A component that is exactly
//! zero is a positive zero.
//!
//! # Equations
//!
//! With `c = |r2 - r1|`, `s = (|r1| + |r2| + c)/2`, the transfer angle `theta`
//! and
//!
//! ```text
//! lambda = +-sqrt(|r1| |r2|) cos(theta/2) / s      (minus for the long way)
//! 1 - lambda^2 = c/s
//! T = sqrt(2 GM/s^3) dt
//! ```
//!
//! an orbit is given by `x`, where `1 - x^2 = s/(2 a)` for the semi-major axis
//! `a`: elliptic for `-1 < x < 1`, parabolic for 1 and hyperbolic above. With
//! `z = 1 - x^2` and `y = sqrt(1 - lambda^2 z)` its time of flight after `n`
//! full revolutions is
//!
//! ```text
//! T(x) = ((psi + pi n)/sqrt|z| - (x - lambda y))/z
//! psi  = angle of (x y + lambda z, sqrt(z) (y - lambda x))    for z > 0
//! psi  = asinh(sqrt(-z) (y - lambda x))                       for z < 0
//! ```
//!
//! This is the form of Lancaster and Blanchard, *A Unified Form of Lambert's
//! Theorem* (1969), in the variables of Izzo, *Revisiting Lambert's Problem*
//! (2015). With `e1 = c + |r1| - |r2|`, `e2 = c - |r1| + |r2|` and
//! `w = r1 x r2` the velocities are
//!
//! ```text
//! v1 = k/|r1|^2 ((lambda y e2 - x e1) r1 + (y + lambda x) w x r1/(lambda s))
//! v2 = k/|r2|^2 ((x e2 - lambda y e1) r2 + (y + lambda x) w x r2/(lambda s))
//! k  = sqrt(GM s/2)/c
//! ```
//!
//! # Which root
//!
//! Without a full revolution `T` decreases from infinity to zero, so there is
//! one root. For `x <= 0` this follows from
//!
//! ```text
//! (1 - x^2) T' = 3 x T - 2 + 2 lambda^3 x/y,      lambda^3 x/y < 1
//! ```
//!
//! and for `x > 0` from `T = 2 int_lambda^1 q^2/sqrt(1 - z q^2) dq`.
//!
//! With revolutions `T` goes to infinity at both ends of `(-1, 1)`. It
//! decreases for `x <= 0`, and where `T' = 0`,
//!
//! ```text
//! (1 - x^2) T'' = 3 T + 2 (1 - lambda^2) lambda^3/y^3 > 0
//! ```
//!
//! because there `3 T = 2/x - 2 lambda^3/y` and `1 - lambda^2 <= y^2`. So there
//! is one minimum, with one root on each side of it: the low-energy one, with
//! the smaller semi-major axis, where `T' < 0`, and the high-energy one where
//! `T' > 0`.
//!
//! # Computation
//!
//! The root is searched in ordinary doubles. From there the equations are
//! evaluated with numbers of about 106 bits that carry a bound of their error.
//! If a component has more than one possible rounding within its bound, or a
//! decision is open, this is repeated with 256 and then with 2,304 bits.
//!
//! The bound includes the distance to the exact root. Let `D` be the difference
//! between `T(x0)` at a point `x0` and the given `T`. If a radius is larger than
//! <code>&#124;D&#124;</code> divided by the least <code>&#124;T'&#124;</code>
//! within it, the root lies within that radius, at `x0 - D/T'(xi)` for a `xi`
//! between them, where `T(xi)` is between `T(x0)` and `T`. The sign of `T'` tells
//! which root it is. Whether a transfer with revolutions exists is decided in
//! the same way, with a bound of the distance to the minimum.
//!
//! The search only gives a starting point. From 256 bits on, if the root cannot
//! be proved from there, an interval that contains it for certain is halved until
//! Newton's iteration converges, so that no input ends without a decision for
//! want of a start.
//!
//! With 2,304 bits a decision would then stay open only for numbers that are
//! equal, or that differ by less than some `2^-1800` of their size. Equality is
//! excluded: for given doubles `lambda` and `T` are algebraic numbers. If `x`
//! were algebraic and not 1, `psi + pi n` would be a logarithm of an algebraic
//! number, up to the imaginary unit, hence transcendental, and `T` as well. So
//! `x` is transcendental unless the orbit is a parabola, and `T` is never equal
//! to the minimum, where `T' = 0` would make `x` algebraic.
//!
//! For the same reason a component is a double, or the midpoint of two doubles,
//! only on a parabola, or where it does not depend on the time: if it is zero,
//! and across the line of a 180-degree transfer. Such a midpoint remains as the
//! only one within the bound of the last step and is rounded to even. A value
//! closer than some `2^-1800` to a midpoint would be taken for it. A time as close
//! to the least one is an error of its own.
//!
//! Across the line of a 180-degree transfer there is no midpoint. If the
//! component is `m 2^k` with an odd integer `m`, its square is rational, and with
//! it both lengths. They are `g a` and `g b` for integers `a` and `b` without a
//! common divisor, and the direction is `t/sqrt(t.t)` for such integers `t`,
//! where `t.t` is not divisible by 4. With `2 GM = q/1000`, `q = 797200883`,
//!
//! ```text
//! 125 g a (a + b) (t.t) m^2 = q b t_i^2,
//! ```
//!
//! up to powers of two. Here `a` or `a + b` is odd and `b <= 1e9 a`, so
//! `m^2 <= 2e9 q/125` and `m < 2^27`, where a midpoint has 54 bits. On a
//! parabola a midpoint is not excluded.

use std::cmp::Ordering;
use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::astro::iod::{
    all_finite3, MAX_LENGTH_KM, MAX_LENGTH_RATIO, MAX_SPEED_KM_S, MAX_TIME_S, MIN_LENGTH_KM,
    MIN_SPEED_KM_S, MIN_TIME_S,
};
use crate::astro::math::exact::{nearest, Dd, Decimal, Formula, Real, Undecided};

/// EGM96 / JGM-3 geocentric gravitational parameter in km^3/s^2, exactly this
/// decimal.
const GM: Decimal = Decimal::new("398600.4415");

/// Direction of motion for the Lambert transfer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DirectionOfMotion {
    /// Short-way transfer (transfer angle < 180 degrees).
    Short,
    /// Long-way transfer (transfer angle > 180 degrees).
    Long,
}

/// Direction of energy for the Lambert transfer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DirectionOfEnergy {
    /// Low-energy branch (smaller semi-major axis / shorter orbital period on
    /// multi-revolution transfers).
    Low,
    /// High-energy branch (larger semi-major axis / longer orbital period on
    /// multi-revolution transfers).
    High,
}

/// Error returned when the Lambert solver cannot produce a valid transfer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum LambertError {
    /// No transfer exists for the requested revolution count and time of flight:
    /// the time is below the least one.
    #[error("Lambert solver did not converge")]
    NoConvergence,
    /// A supplied position vector has (near) zero magnitude.
    #[error("position vector has near-zero magnitude")]
    ZeroVector,
    /// The time of flight is not strictly positive (or not finite).
    #[error("time of flight must be strictly positive")]
    NonPositiveTimeOfFlight,
    /// The revolution count is negative or the collinear endpoints do not
    /// define a transfer plane, including with `v1` for a 180-degree transfer.
    #[error("transfer-plane geometry is degenerate or the revolution count is negative")]
    DegenerateGeometry,
    /// An argument is not finite (NaN or infinity), or 2,304 bits do not tell
    /// whether an orbit exists. No input is known for the second case.
    #[error("non-finite value encountered")]
    NonFiniteValue,
}

/// What the time equation needs of a number: a [`Real`] for the result, or a
/// double for the search.
trait Scalar:
    Copy
    + From<f64>
    + Neg<Output = Self>
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Add<f64, Output = Self>
    + Sub<f64, Output = Self>
    + Mul<f64, Output = Self>
    + Div<f64, Output = Self>
{
    const BITS: i32;
    fn to_f64(self) -> f64;
    fn sqrt(self) -> Self;
    fn atan2(self, x: Self) -> Self;
    fn asinh(self) -> Self;
    /// See [`Real::with_remainder`]. A double has no bound.
    fn with_remainder(self, bound: Self) -> Self;
}

impl Scalar for f64 {
    const BITS: i32 = 53;

    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
    #[inline(always)]
    fn atan2(self, x: Self) -> Self {
        libm::atan2(self, x)
    }
    #[inline(always)]
    fn asinh(self) -> Self {
        libm::asinh(self)
    }
    #[inline(always)]
    fn with_remainder(self, _: Self) -> Self {
        self
    }
}

impl<T: Real> Scalar for T {
    const BITS: i32 = <T as Real>::BITS;

    #[inline(always)]
    fn to_f64(self) -> f64 {
        Real::to_f64(self)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        Real::sqrt(self)
    }
    #[inline(always)]
    fn atan2(self, x: Self) -> Self {
        Real::atan2(self, x)
    }
    #[inline(always)]
    fn asinh(self) -> Self {
        Real::asinh(self)
    }
    #[inline(always)]
    fn with_remainder(self, bound: Self) -> Self {
        Real::with_remainder(self, bound)
    }
}

/// The time of flight `T(x)` for one geometry and number of revolutions.
#[derive(Clone, Copy)]
struct Curve<S> {
    lambda: S,
    /// `1 - lambda^2`.
    gap: S,
    /// `pi n`.
    turns: S,
    /// Whether `n` is zero.
    direct: bool,
}

/// A point of a [`Curve`].
#[derive(Clone, Copy)]
struct Point<S> {
    x: S,
    /// `1 - x^2`.
    z: S,
    y: S,
    /// `lambda x`.
    slant: S,
    /// `y - lambda x`.
    less: S,
}

impl<S: Scalar> Curve<S> {
    /// The point `x = base + offset` for a `base` of -1, 0 or 1. Next to an end
    /// of the interval the offset from it keeps the digits of `1 - x^2`.
    #[inline(always)]
    fn point(&self, base: f64, offset: S) -> Point<S> {
        let (x, z) = if base == 0.0 {
            (offset, (offset + 1.0) * (-offset + 1.0))
        } else if base < 0.0 {
            (offset + base, offset * (-offset + 2.0))
        } else {
            (offset + base, -offset * (offset + 2.0))
        };
        let slant = self.lambda * x;
        let y = (slant * slant + self.gap).sqrt();
        // (y - lambda x)(y + lambda x) = 1 - lambda^2.
        let less = if slant.to_f64() > 0.0 {
            self.gap / (y + slant)
        } else {
            y - slant
        };
        Point {
            x,
            z,
            y,
            slant,
            less,
        }
    }

    /// Whether the series in `z` is used, which has no cancellation at the
    /// parabola. Beyond, no more than a ninth of the bits cancels.
    #[inline(always)]
    fn is_near_parabola(&self, point: &Point<S>) -> bool {
        self.direct
            && point.x.to_f64() > 0.0
            && point.z.to_f64().abs() < power_of_two(-(S::BITS / 9))
    }

    /// `T`.
    #[inline(always)]
    fn time(&self, point: &Point<S>) -> S {
        if self.is_near_parabola(point) {
            return self.series(point.z)[0];
        }
        let Point { x, z, y, .. } = *point;
        let (root, psi);
        if z.to_f64() > 0.0 {
            root = z.sqrt();
            psi = (root * point.less).atan2(x * y + self.lambda * z);
        } else {
            root = (-z).sqrt();
            psi = (root * point.less).asinh();
        }
        // x - lambda y, whose product with x + lambda y is
        // (1 - lambda^2)(x^2 - lambda^2 z).
        let across = self.lambda * y;
        let rest = if point.slant.to_f64() > 0.0 {
            self.gap * (x * x - self.lambda * self.lambda * z) / (x + across)
        } else {
            x - across
        };
        let angle = if self.direct { psi } else { psi + self.turns };
        (angle / root - rest) / z
    }

    /// `T'` for the value `time` of `T`.
    #[inline(always)]
    fn slope(&self, point: &Point<S>, time: S) -> S {
        if self.is_near_parabola(point) {
            return -(point.x * self.series(point.z)[1] * 2.0);
        }
        // y - lambda^3 x = (y - lambda x) + lambda x (1 - lambda^2).
        let rest = (point.less + point.slant * self.gap) / point.y;
        (point.x * time * 3.0 - rest * 2.0) / point.z
    }

    /// `T''` for the values `time` of `T` and `slope` of `T'`.
    #[inline(always)]
    fn curvature(&self, point: &Point<S>, time: S, slope: S) -> S {
        let Point { x, z, y, .. } = *point;
        if self.is_near_parabola(point) {
            let [_, first, second] = self.series(z);
            return x * x * second * 4.0 - first * 2.0;
        }
        let ratio = self.lambda / y;
        let rest = self.gap * ratio * ratio * ratio;
        (time * 3.0 + x * slope * 5.0 + rest * 2.0) / z
    }

    /// `1 - lambda^3`.
    #[inline(always)]
    fn cubic_gap(&self) -> S {
        let lambda = self.lambda;
        let square = lambda * lambda;
        if lambda.to_f64() > 0.0 {
            self.gap * (square + lambda + 1.0) / (lambda + 1.0)
        } else {
            -(square * lambda) + 1.0
        }
    }

    /// `T` without revolutions and its first two derivatives by `z`, for
    /// `|z| < 1/32`:
    ///
    /// `T = sum 2 c_n (1 - lambda^(2 n + 3)) z^n/(2 n + 3)` with `c_0 = 1` and
    /// `c_n = c_(n-1) (2 n - 1)/(2 n)`, from the integral in the text of the
    /// module.
    ///
    /// `(1 - lambda^m)/m` for `lambda >= 0` and `1 - lambda^m` for
    /// `lambda < 0` and odd `m` do not grow with `m`. So with
    /// `h = 2/3 (1 - lambda^3)` the terms are below `h c_n |z|^n`, and
    /// `c_n <= 1/2`. The terms from `k` on, and those of the derivatives, are at
    /// most `h |z|^k`, `h k |z|^(k-1)` and `h k^2 |z|^(k-2)` together.
    fn series(&self, z: S) -> [S; 3] {
        let size = z.to_f64().abs();
        let bits_per_term = if size == 0.0 {
            1000
        } else {
            -1 - exponent(size)
        };
        let count = S::BITS / bits_per_term + 3;
        let square = self.lambda * self.lambda;
        let mut odd_gap = self.cubic_gap();
        let lead = odd_gap * 2.0 / 3.0;
        let mut odd_power = square * self.lambda;
        let mut c = S::from(1.0);
        let mut sums = [lead, S::from(0.0), S::from(0.0)];
        // z^(n-2), z^(n-1), z^n.
        let mut powers = [S::from(0.0), S::from(0.0), S::from(1.0)];
        for n in 1..=count {
            powers = [powers[1], powers[2], powers[2] * z];
            let n = f64::from(n);
            if n == f64::from(count) {
                return [
                    sums[0].with_remainder(lead * powers[2]),
                    sums[1].with_remainder(lead * powers[1] * n),
                    sums[2].with_remainder(lead * powers[0] * (n * n)),
                ];
            }
            odd_gap = odd_gap + odd_power * self.gap;
            odd_power = odd_power * square;
            c = c * (2.0 * n - 1.0) / (2.0 * n);
            let coefficient = c * odd_gap * 2.0 / (2.0 * n + 3.0);
            sums[0] = sums[0] + coefficient * powers[2];
            sums[1] = sums[1] + coefficient * powers[1] * n;
            sums[2] = sums[2] + coefficient * powers[0] * (n * (n - 1.0));
        }
        sums
    }
}

/// `2^power` for a normal result.
#[inline(always)]
fn power_of_two(power: i32) -> f64 {
    f64::from_bits(((1023 + power) as u64) << 52)
}

/// The `e` with `2^e <= |x| < 2^(e+1)`, limited to `+-1100`.
#[inline(always)]
fn exponent(x: f64) -> i32 {
    if x == 0.0 {
        return -1100;
    }
    libm::ilogb(x).clamp(-1100, 1100)
}

/// Where the search ended: a point to start from. What it leads to is proved
/// afterwards, and [`bisect`] replaces it where nothing can be proved from it.
#[derive(Clone, Copy, Debug)]
enum Found {
    /// Next to the root.
    Root {
        base: f64,
        offset: f64,
        /// The exponent of `|T/T'|`.
        reach: i32,
        /// The exponent of `|T''/T'|`.
        bend: i32,
    },
    /// Next to the minimum, which may lie above or just below the target.
    Minimum { x: f64 },
}

/// `1 - x^2`, `T`, `T - target`, `T'` and `T''` as doubles.
struct Look {
    room: f64,
    /// The distance over which `lambda/y`, and with it `T'` and `T''`, changes.
    /// It is `y/|lambda|`, that is `sqrt(x^2 + (1 - lambda^2)/lambda^2)`: for a
    /// small chord and `x` next to 0 only about `sqrt(c/s)`, down to `2e-8`. This
    /// is the larger of `|x|` and `y`, which is not above it.
    turn: f64,
    time: f64,
    miss: f64,
    slope: f64,
    curvature: f64,
}

impl Look {
    fn at<S: Scalar>(curve: &Curve<S>, target: S, base: f64, offset: f64) -> Self {
        let point = curve.point(base, S::from(offset));
        let time = curve.time(&point);
        let slope = curve.slope(&point, time);
        Self {
            room: point.z.to_f64(),
            turn: point.x.to_f64().abs().max(point.y.to_f64()),
            time: time.to_f64(),
            miss: (time - target).to_f64(),
            slope: slope.to_f64(),
            curvature: curve.curvature(&point, time, slope).to_f64(),
        }
    }

    fn root(&self, base: f64, offset: f64) -> Found {
        Found::Root {
            base,
            offset,
            reach: exponent(self.time / self.slope),
            bend: exponent(self.curvature / self.slope).max(-exponent(self.turn)),
        }
    }

    /// Whether `step`, of a method with an error of third order, leaves less
    /// than about `2^-51` of the distance over which `T` changes.
    fn is_last(&self, step: f64) -> bool {
        const SMALL: f64 = 1.0 / 131_072.0;
        (step * self.curvature / self.slope).abs() < SMALL
            && (step * self.slope / self.time).abs() < SMALL
            && step.abs() < SMALL * self.turn
    }
}

const SEARCH_STEPS: usize = 300;

/// The root without a full revolution: Halley's iteration for `1/T`, which is
/// nearly linear for `x > 0`, inside an interval that is halved where a step
/// leaves it.
fn search_direct<S: Scalar>(curve: &Curve<S>, target: S) -> Option<Found> {
    let goal = target.to_f64();
    let (lambda, gap) = (curve.lambda.to_f64(), curve.gap.to_f64());
    let root_gap = gap.sqrt();
    // T at x = 0 and x = 1.
    let at_zero = libm::atan2(root_gap, lambda) + lambda * root_gap;
    let at_one = curve.cubic_gap().to_f64() * (2.0 / 3.0);
    let (base, mut offset);
    if goal >= at_zero {
        // T is pi/sqrt(8) (1 + x)^(-3/2) next to x = -1.
        let excess = (goal - at_zero) * (8.0_f64.sqrt() / std::f64::consts::PI) + 1.0;
        let near = 1.0 / libm::cbrt(excess * excess);
        (base, offset) = if near < 0.5 {
            (-1.0, near)
        } else {
            (0.0, near - 1.0)
        };
    } else {
        base = 0.0;
        offset = if goal > at_one {
            (1.0 / goal - 1.0 / at_zero) / (1.0 / at_one - 1.0 / at_zero)
        } else {
            1.0 + (1.0 / goal - 1.0 / at_one) * (1.0 - lambda * lambda.abs())
        };
    }
    let (mut low, mut high) = (-1.0 - base, f64::INFINITY);
    for _ in 0..SEARCH_STEPS {
        let look = Look::at(curve, target, base, offset);
        if look.miss > 0.0 {
            low = offset;
        } else {
            high = offset;
        }
        // f = 1/T - 1/target and its derivatives, times T^2.
        let f = -look.miss * (look.time / goal);
        let first = -look.slope;
        let second = 2.0 * look.slope * (look.slope / look.time) - look.curvature;
        let step = -2.0 * f * first / (2.0 * first * first - f * second);
        let next = offset + step;
        if look.is_last(step) {
            return Some(look.root(base, next));
        }
        offset = if next > low && next < high {
            next
        } else if high == f64::INFINITY {
            2.0 * offset.abs() + 1.0
        } else {
            0.5 * (low + high)
        };
        if !(offset > low && offset < high) {
            return Some(look.root(base, offset));
        }
    }
    None
}

/// The root with full revolutions: Halley's iteration for `T` from the outer
/// side of the root. Where there is none, or where it is next to the minimum,
/// it ends at the minimum.
///
/// Next to the ends `|T'/T''|` is about `(1 - x^2)/5`. Elsewhere `T''` changes
/// over the distance [`Look::turn`]: at the minimum, with `u = lambda x/y`,
///
/// ```text
/// (1 - x^2) T''' = 7 x T'' - 6 lambda^5 (1 - lambda^2) x/y^5
/// ```
///
/// and `(1 - x^2) T''` is `3 T + 2 (1 - lambda^2) lambda^3/y^3` for `lambda > 0`
/// and at least `2/x` for `lambda < 0`, so that the last term is at most 3 times
/// `(1 - x^2) T''/turn`. A step of Newton's method for `T' = 0` much smaller than
/// both distances therefore leads to the minimum.
fn search_with_revolutions<S: Scalar>(curve: &Curve<S>, target: S, rising: bool) -> Option<Found> {
    let goal = target.to_f64();
    let turns = curve.turns.to_f64();
    // T is (psi + pi n) (1 - x^2)^(-3/2) next to the ends, with psi = pi at -1
    // and 0 at 1.
    let angle = if rising {
        turns
    } else {
        turns + std::f64::consts::PI
    };
    let ratio = angle / (8.0 * goal);
    let ratio = libm::cbrt(ratio * ratio);
    let near = 2.0 * ratio / (1.0 + ratio);
    let end = if rising { 1.0 } else { -1.0 };
    let (base, mut offset) = if near < 0.5 {
        (end, -end * near)
    } else {
        (0.0, end * (1.0 - near))
    };
    let (mut low, mut high) = (-1.0 - base, 1.0 - base);
    for _ in 0..SEARCH_STEPS {
        let look = Look::at(curve, target, base, offset);
        let on_branch = (look.slope > 0.0) == rising;
        let outside = on_branch && look.miss >= 0.0;
        if outside == rising {
            high = offset;
        } else {
            low = offset;
        }
        let to_minimum = -look.slope / look.curvature;
        let convex = look.curvature > 0.0;
        let scale = look.room.min(look.turn);
        if convex && to_minimum.abs() < scale * power_of_two(-20) {
            // The squared distance of the root from the minimum.
            let square = to_minimum * to_minimum - 2.0 * look.miss / look.curvature;
            if square < scale * scale * power_of_two(-20) {
                let x = base + offset + to_minimum;
                return Some(Found::Minimum { x });
            }
        }
        let next = if on_branch {
            let divisor = 2.0 * look.slope * look.slope - look.miss * look.curvature;
            let step = -2.0 * look.miss * look.slope / divisor;
            if divisor > 0.0 && look.is_last(step) {
                return Some(look.root(base, offset + step));
            }
            if divisor > 0.0 {
                offset + step
            } else {
                f64::NAN
            }
        } else if convex && look.miss < 0.0 {
            // The root of the parabola through this point, on the other side.
            let depth = look.slope * look.slope / (2.0 * look.curvature) - look.miss;
            offset + to_minimum + end * (2.0 * depth / look.curvature).sqrt()
        } else {
            f64::NAN
        };
        offset = if next > low && next < high {
            next
        } else if convex && offset + to_minimum > low && offset + to_minimum < high {
            offset + to_minimum
        } else {
            0.5 * (low + high)
        };
        if !(offset > low && offset < high) {
            return Some(Found::Minimum { x: base + offset });
        }
    }
    None
}

/// Why there are no velocities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stop {
    /// The bounds leave a decision open.
    Undecided,
    /// The positions, or `r1` and `v1`, do not define a plane.
    NoPlane,
    /// The time is below the least time for this number of revolutions.
    TooShort,
}

/// An exact point next to the root, with what is known about its distance.
struct Start<T> {
    base: f64,
    offset: T,
    /// The root is expected within `2^-size`. A wrong value costs a repetition.
    size: i32,
    reach: i32,
    bend: i32,
}

/// A sum of doubles that agrees with `value`, below `2^-size`, to about
/// `2^-until`. It carries no error where sums are exact.
fn doubles<T: Real>(value: T, size: i32, until: i32) -> T {
    let mut sum = T::from(0.0);
    let mut shift = size;
    loop {
        let part = (value - sum).scale(shift).to_f64();
        sum = sum + T::from(part).scale(-shift);
        shift += 50;
        if shift >= until {
            return sum;
        }
    }
}

/// The exact root as a number with a bound, by Newton's iteration with the
/// remainder of the last step.
fn refine<T: Real>(curve: &Curve<T>, target: T, start: Start<T>, rising: bool) -> Option<T> {
    let Start {
        base,
        mut offset,
        size,
        reach,
        bend,
    } = start;
    // Below this the errors of T exceed the step.
    let limit = <T as Real>::BITS - 16 - reach;
    let mut size = size.min(limit);
    let side = if rising {
        Ordering::Greater
    } else {
        Ordering::Less
    };
    for _ in 0..24 {
        let point = curve.point(base, offset);
        let time = curve.time(&point);
        let miss = time - target;
        let radius = T::from(1.0).scale(-size);
        let around = curve.point(base, Real::with_remainder(offset, radius));
        let slope = curve.slope(&around, Real::with_remainder(time, miss));
        let step = miss / slope;
        let extent = exponent(point.x.to_f64().abs() + point.y.to_f64());
        if 2 * size - bend + extent >= <T as Real>::BITS / 5 * 4
            && step.abs().compare(radius) == Some(Ordering::Less)
            && slope.compare(T::from(0.0)) == Some(side)
        {
            return Some(point.x - step);
        }
        let scaled = step.scale(size).to_f64();
        if !scaled.is_finite() {
            return None;
        }
        let actual = size - exponent(scaled) - 1;
        let next = (2 * actual - bend - 3).max(actual + 1).min(limit);
        offset = offset - doubles(step, actual, next);
        size = next;
    }
    None
}

/// The least time of flight.
struct Minimum<T> {
    x: T,
    time: T,
    curvature: T,
    /// The exponent of the distance over which `T''` changes, negated.
    bend: i32,
}

/// The minimum next to `x`, by Newton's iteration for `T' = 0`.
fn minimum<T: Real>(curve: &Curve<T>, x: f64) -> Option<Minimum<T>> {
    let bits = <T as Real>::BITS;
    let mut x = T::from(x);
    let mut size = 30;
    for _ in 0..16 {
        let point = curve.point(0.0, x);
        let time = curve.time(&point);
        let slope = curve.slope(&point, time);
        let curvature = curve.curvature(&point, time, slope);
        let step = slope / curvature;
        let scaled = step.scale(size).to_f64();
        if !scaled.is_finite() {
            return None;
        }
        let turn = point.x.to_f64().abs().max(point.y.to_f64());
        let bend = -exponent(turn.min(point.z.to_f64()));
        let actual = size - exponent(scaled) - 1;
        // T'' is up to about T/2^-bend, so this leaves 2^-(bits - 26) of T.
        if 2 * actual - bend < bits - 20 {
            size = (2 * actual - bend - 4).max(actual + 1).min(bits - 16);
            x = x - doubles(step, actual, size);
            continue;
        }
        // The minimum lies within this radius if T'' stays positive in it and
        // |T'|/T'' is smaller, and T changes by less than |T'| times the radius.
        let radius = T::from(1.0).scale(3 - actual.min(bits - 16));
        let around = curve.point(0.0, Real::with_remainder(x, radius));
        let time_around = curve.time(&around);
        let slope_around = curve.slope(&around, time_around);
        let curvature_around = curve.curvature(&around, time_around, slope_around);
        if curvature_around.compare(T::from(0.0)) != Some(Ordering::Greater)
            || (slope / curvature_around).abs().compare(radius) != Some(Ordering::Less)
        {
            return None;
        }
        return Some(Minimum {
            x,
            time: Real::with_remainder(time, slope * radius),
            curvature,
            bend,
        });
    }
    None
}

impl<T: Real> Minimum<T> {
    /// A start on the way to the root, if the root is so near that `T''` hardly
    /// changes. Without a root this is an error.
    fn toward_root(&self, target: T, rising: bool) -> Result<Option<Start<T>>, Stop> {
        let excess = target - self.time;
        match excess.compare(T::from(0.0)) {
            Some(Ordering::Greater) => {}
            Some(Ordering::Less) => return Err(Stop::TooShort),
            _ => return Err(Stop::Undecided),
        }
        // The roots of T + T'' h^2/2 = target.
        let h = (excess * 2.0 / self.curvature).sqrt().to_f64();
        let bend = -exponent(h);
        if bend < self.bend + 8 {
            return Ok(None);
        }
        Ok(Some(Start {
            base: 0.0,
            offset: self.x + if rising { h } else { -h },
            size: (2 * bend - self.bend).min(bend + 40) - 4,
            reach: exponent(self.time.to_f64() / self.curvature.to_f64()) + bend,
            bend,
        }))
    }
}

/// Halves the interval from `low` to `high` until it is shorter than
/// `is_short(middle, length)` asks for, and returns its middle. `is_below` tells
/// whether the middle is below the point in search, or nothing if the two are
/// not told apart.
fn halve(
    mut low: f64,
    mut high: f64,
    is_below: impl Fn(f64) -> Option<bool>,
    is_short: impl Fn(f64, f64) -> bool,
) -> f64 {
    loop {
        let middle = 0.5 * (low + high);
        // Doubles next to each other end this in any case.
        if middle <= low || middle >= high || is_short(middle, high - low) {
            return middle;
        }
        match is_below(middle) {
            Some(true) => low = middle,
            Some(false) => high = middle,
            None => return middle,
        }
    }
}

/// A start for the root without a guess, from certain signs alone.
///
/// The minimum lies between 0, where `T' = -2`, and 1/2: there
/// `3/4 T >= 1.15 pi - 3/2 > 2.1` and `(1 - x^2) T' > 3/2 T - 4 > 0`. On each side
/// of it, and without revolutions everywhere, `T` is monotonic. So every step
/// halves an interval around the point in search.
///
/// `sqrt(c/s)` is above `2^-27`, and for the time limits, lengths and numbers of
/// revolutions of the input range `1 - |x|` is above `2^-80`. So the first
/// interval is halved less than 60 times and the second less than 110.
///
/// What remains is below `L/4096`, where `L` is the least of the distances to the
/// ends of the range of `x`, to the minimum, and of the bend ([`Look::turn`]). From
/// there Newton's iteration converges if `L |T''/T'|` has a bound `C` below about
/// 4,000: within `L/4096` of the root `T'` changes by a factor below
/// `exp(1.001 C/4096)`, and a step turns the error `e` into at most about
/// `C e^2/(2 L)`. The largest value in 900,000 points over all branches is 2.79.
/// This is a sample and not a proof of `C`. Without convergence the result would
/// be [`LambertError::NonFiniteValue`], never a wrong velocity.
#[cold]
fn bisect<T: Real>(curve: &Curve<T>, target: T, rising: bool) -> Result<Start<T>, Stop> {
    const SHORT: f64 = 1.0 / 4096.0;
    let turn = |x: f64| {
        let lambda = curve.lambda.to_f64();
        (lambda * lambda * x * x + curve.gap.to_f64())
            .sqrt()
            .max(x.abs())
    };
    let is_early = |base: f64, offset: f64| {
        let time = curve.time(&curve.point(base, T::from(offset)));
        time.compare(target).map(|order| order == Ordering::Greater)
    };
    let (base, offset, length);
    if curve.direct {
        let mut high = 2.0;
        while high < 1.0e60 && is_early(-1.0, high) == Some(true) {
            high *= 2.0;
        }
        base = -1.0;
        let is_short = |u: f64, length: f64| length < SHORT * u.min(turn(u - 1.0));
        offset = halve(0.0, high, |u| is_early(base, u), is_short);
        length = SHORT * offset.min(turn(offset - 1.0));
    } else {
        let is_falling = |x: f64| {
            let point = curve.point(0.0, T::from(x));
            let slope = curve.slope(&point, curve.time(&point));
            slope
                .compare(T::from(0.0))
                .map(|order| order == Ordering::Less)
        };
        let x = halve(0.0, 0.5, is_falling, |x, length| length < SHORT * turn(x));
        let minimum = minimum(curve, x).ok_or(Stop::Undecided)?;
        if let Some(start) = minimum.toward_root(target, rising)? {
            return Ok(start);
        }
        // The root is further than 2^-9 of `turn` from the minimum, which a
        // double is near enough to.
        let least = minimum.x.to_f64();
        let sign = if rising { 1.0 } else { -1.0 };
        base = sign;
        let scale = |distance: f64| {
            let x = sign * (1.0 - distance);
            distance.min(turn(x)).min((x - least).abs())
        };
        let distance = halve(
            0.0,
            1.0 - sign * least,
            |distance| is_early(base, -sign * distance),
            |distance, length| length < SHORT * scale(distance),
        );
        offset = -sign * distance;
        length = SHORT * scale(distance);
    }
    let look = Look::at(curve, target, base, offset);
    let Found::Root { reach, bend, .. } = look.root(base, offset) else {
        return Err(Stop::Undecided);
    };
    Ok(Start {
        base,
        offset: T::from(offset),
        size: -exponent(length) - 1,
        reach,
        bend,
    })
}

/// The geometry of a transfer.
struct Triangle<T> {
    curve: Curve<T>,
    /// `s`.
    semiperimeter: T,
    /// `|r1|^2` and `|r2|^2`.
    squares: [T; 2],
    /// `e1` and `e2`.
    excesses: [T; 2],
    ends: [[T; 3]; 2],
    /// `w x r1/(lambda s)` and `w x r2/(lambda s)`.
    across: [[T; 3]; 2],
}

/// The product of doubles, each term exact.
#[inline(always)]
fn dot<T: Real>(a: &[f64; 3], b: &[f64; 3]) -> T {
    T::product(a[0], b[0]) + T::product(a[1], b[1]) + T::product(a[2], b[2])
}

#[inline(always)]
fn cross<T: Real>(a: &[f64; 3], b: &[f64; 3]) -> [T; 3] {
    let minor = |i: usize, j: usize| T::product(a[i], b[j]) - T::product(a[j], b[i]);
    [minor(1, 2), minor(2, 0), minor(0, 1)]
}

/// `a x b` times `factor`.
#[inline(always)]
fn cross_scaled<T: Real>(a: &[T; 3], b: &[T; 3], factor: T) -> [T; 3] {
    let minor = |i: usize, j: usize| (a[i] * b[j] - a[j] * b[i]) * factor;
    [minor(1, 2), minor(2, 0), minor(0, 1)]
}

#[inline(always)]
fn sum_of_squares<T: Real>(a: &[T; 3]) -> T {
    a[0] * a[0] + a[1] * a[1] + a[2] * a[2]
}

/// Whether the sine of the angle between two directions is below `1e-15`: from
/// the square of their vector product and those of their lengths, where every
/// step is exact in 2,304 bits.
#[inline(always)]
fn is_same_line<T: Real>(product: T, first: T, second: T) -> Result<bool, Stop> {
    const INVERSE_SQUARE: Decimal = Decimal::new("1e30");
    (product * T::from(INVERSE_SQUARE))
        .compare(first * second)
        .map(|order| order == Ordering::Less)
        .ok_or(Stop::Undecided)
}

/// The arguments of [`battin`] after its checks.
struct Transfer {
    r1: [f64; 3],
    r2: [f64; 3],
    /// As given. Only [`Transfer::opposite`] looks at it.
    v1: [f64; 3],
    long: bool,
    rising: bool,
    revolutions: u32,
    time: f64,
}

impl Transfer {
    fn curve<T: Real>(&self, lambda: T, gap: T) -> Curve<T> {
        Curve {
            lambda,
            gap,
            turns: T::pi() * f64::from(self.revolutions),
            direct: self.revolutions == 0,
        }
    }

    #[inline(always)]
    fn triangle<T: Real>(&self) -> Result<Triangle<T>, Stop> {
        let (r1, r2) = (&self.r1, &self.r2);
        let squares: [T; 2] = [dot(r1, r1), dot(r2, r2)];
        let normal: [T; 3] = cross(r1, r2);
        let area = sum_of_squares(&normal);
        let along: T = dot(r1, r2);
        if is_same_line(area, squares[0], squares[1])? {
            return if along.to_f64() < 0.0 {
                self.opposite(squares)
            } else {
                Err(Stop::NoPlane)
            };
        }
        let lengths = squares.map(Real::sqrt);
        let product = lengths[0] * lengths[1];
        // |r1||r2| cos^2(theta/2) and 4 |r1||r2| sin^2(theta/2), whose product
        // is |r1 x r2|^2.
        let (cosine, sine);
        if along.to_f64() >= 0.0 {
            cosine = (product + along).scale(-1);
            sine = area / cosine;
        } else {
            sine = (product - along).scale(1);
            cosine = area / sine;
        }
        let change: [T; 3] = std::array::from_fn(|i| T::from(r2[i]) - r1[i]);
        let chord = sum_of_squares(&change).sqrt();
        let sum = lengths[0] + lengths[1];
        // |r1| - |r2|, next to zero as the quotient of (r1 - r2).(r1 + r2) and
        // the sum.
        let difference = if chord.to_f64() * 1024.0 < lengths[0].to_f64() {
            let middle: [T; 3] = std::array::from_fn(|i| T::from(r1[i]) + r2[i]);
            -(change[0] * middle[0] + change[1] * middle[1] + change[2] * middle[2]) / sum
        } else {
            lengths[0] - lengths[1]
        };
        // (c + d)(c - d) = 4 |r1||r2| sin^2(theta/2).
        let excesses = if difference.to_f64() >= 0.0 {
            let larger = chord + difference;
            [larger, sine / larger]
        } else {
            let larger = chord - difference;
            [sine / larger, larger]
        };
        let semiperimeter = (sum + chord).scale(-1);
        let half = if self.long {
            -cosine.sqrt()
        } else {
            cosine.sqrt()
        };
        let ends = [r1.map(T::from), r2.map(T::from)];
        let inverse = T::from(1.0) / half;
        Ok(Triangle {
            curve: self.curve(half / semiperimeter, chord / semiperimeter),
            semiperimeter,
            squares,
            excesses,
            across: [
                cross_scaled(&normal, &ends[0], inverse),
                cross_scaled(&normal, &ends[1], inverse),
            ],
            ends,
        })
    }

    /// The transfer to `-|r2| r1/|r1|` in the plane of `r1` and `v1`: `lambda`
    /// is 0, and `w x r1/(lambda s)` becomes `2 sqrt(|r1||r2|)` times the
    /// vector `w x r1/|w|` with `w = r1 x v1`.
    #[cold]
    fn opposite<T: Real>(&self, squares: [T; 2]) -> Result<Triangle<T>, Stop> {
        if !is_speed_in_range(self.v1) {
            return Err(Stop::NoPlane);
        }
        let (r1, v1) = (&self.r1, &without_negligible(self.v1));
        let normal: [T; 3] = cross(r1, v1);
        let area = sum_of_squares(&normal);
        if is_same_line(area, squares[0], dot(v1, v1))? {
            return Err(Stop::NoPlane);
        }
        let lengths = squares.map(Real::sqrt);
        let ratio = -(squares[1] / squares[0]).sqrt();
        let first = r1.map(T::from);
        let ends = [first, first.map(|x| x * ratio)];
        let factor = ((lengths[0] * lengths[1]).scale(2) / area).sqrt();
        Ok(Triangle {
            curve: self.curve(T::from(0.0), T::from(1.0)),
            semiperimeter: lengths[0] + lengths[1],
            squares,
            excesses: lengths.map(|length| length.scale(1)),
            across: [
                cross_scaled(&normal, &ends[0], factor),
                cross_scaled(&normal, &ends[1], factor),
            ],
            ends,
        })
    }

    /// The `x` of the orbit.
    #[inline(always)]
    fn root<T: Real>(&self, curve: &Curve<T>, target: T) -> Result<T, Stop> {
        let rising = self.rising && !curve.direct;
        // Doubles find a start for a root in double-double. With more digits
        // the search uses more, so that a failure of the first does not repeat.
        let found = if <T as Real>::BITS <= <Dd as Real>::BITS {
            search(&curve.map(Real::to_f64), target.to_f64(), rising)
        } else {
            let part = |value: T| {
                let high = value.to_f64();
                Dd::sum(high, (value - high).to_f64())
            };
            search(&curve.map(part), part(target), rising)
        };
        let start = match found {
            Some(Found::Root {
                base,
                offset,
                reach,
                bend,
            }) => Some(Start {
                base,
                offset: T::from(offset),
                size: 45 - reach,
                reach,
                bend,
            }),
            Some(Found::Minimum { x }) => match minimum(curve, x) {
                Some(minimum) => minimum.toward_root(target, rising)?,
                None => None,
            },
            None => None,
        };
        if let Some(x) = start.and_then(|start| refine(curve, target, start, rising)) {
            return Ok(x);
        }
        if <T as Real>::BITS <= <Dd as Real>::BITS {
            return Err(Stop::Undecided);
        }
        refine(curve, target, bisect(curve, target, rising)?, rising).ok_or(Stop::Undecided)
    }

    #[inline(always)]
    fn velocities<T: Real>(&self) -> Result<[T; 6], Stop> {
        let Triangle {
            curve,
            semiperimeter,
            squares,
            excesses: [e1, e2],
            ends,
            across,
        } = self.triangle::<T>()?;
        // sqrt(2 GM/s).
        let speed = (T::from(GM).scale(1) / semiperimeter).sqrt();
        let target = speed * self.time / semiperimeter;
        let x = self.root(&curve, target)?;
        let slant = curve.lambda * x;
        let y = (slant * slant + curve.gap).sqrt();
        let more = if slant.to_f64() < 0.0 {
            curve.gap / (y - slant)
        } else {
            y + slant
        };
        let along = curve.lambda * y;
        let radial = [along * e2 - x * e1, x * e2 - along * e1];
        let factor = speed.scale(-1) / curve.gap;
        let factors = squares.map(|square| factor / square);
        Ok(std::array::from_fn(|i| {
            let (end, axis) = (i / 3, i % 3);
            (radial[end] * ends[end][axis] + more * across[end][axis]) * factors[end]
        }))
    }
}

impl<T: Real> Curve<T> {
    fn map<S>(&self, convert: impl Fn(T) -> S) -> Curve<S> {
        Curve {
            lambda: convert(self.lambda),
            gap: convert(self.gap),
            turns: convert(self.turns),
            direct: self.direct,
        }
    }
}

fn search<S: Scalar>(curve: &Curve<S>, target: S, rising: bool) -> Option<Found> {
    if curve.direct {
        search_direct(curve, target)
    } else {
        search_with_revolutions(curve, target, rising)
    }
}

const SOLVED: f64 = 0.0;
const NO_PLANE: f64 = 1.0;
const TOO_SHORT: f64 = 2.0;

/// `v1`, `v2` and one of the numbers above.
impl Formula<7> for Transfer {
    fn evaluate<T: Real>(&self) -> [T; 7] {
        let status = match self.velocities::<T>() {
            Ok([a, b, c, d, e, f]) => return [a, b, c, d, e, f, T::from(SOLVED)],
            Err(Stop::Undecided) => return [T::undecided(); 7],
            Err(Stop::NoPlane) => NO_PLANE,
            Err(Stop::TooShort) => TOO_SHORT,
        };
        let mut results = [T::from(0.0); 7];
        results[6] = T::from(status);
        results
    }
}

/// `|v|^2 - 1e40 c^2`, positive where the component `c` is below `1e-20` of the
/// length of `v`.
struct Margin {
    vector: [f64; 3],
    component: f64,
}

impl Formula<1> for Margin {
    fn evaluate<T: Real>(&self) -> [T; 1] {
        const INVERSE_SQUARE: Decimal = Decimal::new("1e40");
        let square = T::product(self.component, self.component);
        [dot::<T>(&self.vector, &self.vector) - square * T::from(INVERSE_SQUARE)]
    }
}

/// The vector with components below `1e-20` of its length set to zero.
fn without_negligible(vector: [f64; 3]) -> [f64; 3] {
    let clearly_above = 1.1e-20 * (vector[0].abs() + vector[1].abs() + vector[2].abs());
    vector.map(|component| {
        if component == 0.0 || component.abs() > clearly_above {
            return component;
        }
        match nearest(&Margin { vector, component }).or_else(Undecided::assume) {
            Ok([margin]) if margin > 0.0 => 0.0,
            _ => component,
        }
    })
}

/// The length of a vector.
struct Length([f64; 3]);

impl Formula<1> for Length {
    fn evaluate<T: Real>(&self) -> [T; 1] {
        [dot::<T>(&self.0, &self.0).sqrt()]
    }
}

/// The input range of [`battin`] for finite positions and times.
fn check_range(positions: [[f64; 3]; 2], time: f64) -> Result<(), LambertError> {
    // Away from the limits, lengths with an error of a few roundings decide.
    let estimate = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let is_inside = |x: f64, least: f64, most: f64| x > 1.001 * least && x < 0.999 * most;
    let [first, second] = positions.map(estimate);
    if !(is_inside(first, MIN_LENGTH_KM, MAX_LENGTH_KM)
        && is_inside(second, MIN_LENGTH_KM, MAX_LENGTH_KM)
        && is_inside(first / second, 1.0 / MAX_LENGTH_RATIO, MAX_LENGTH_RATIO))
    {
        check_rounded_lengths(positions)?;
    }
    if time <= 0.0 {
        return Err(LambertError::NonPositiveTimeOfFlight);
    }
    if !(MIN_TIME_S..=MAX_TIME_S).contains(&time) {
        return Err(LambertError::DegenerateGeometry);
    }
    Ok(())
}

/// The length rounded once, or nothing if it is above `most`.
fn rounded_length(v: [f64; 3], most: f64) -> Option<f64> {
    // A length is not below its components. The others have no overflow.
    if v.iter().any(|component| component.abs() > most) {
        return None;
    }
    let [length] = nearest(&Length(v)).or_else(Undecided::assume).ok()?;
    (length <= most).then_some(length)
}

/// Whether `v1` may define the plane of a 180-degree transfer.
fn is_speed_in_range(v1: [f64; 3]) -> bool {
    rounded_length(v1, MAX_SPEED_KM_S).is_some_and(|speed| speed >= MIN_SPEED_KM_S)
}

/// The limits for the lengths of the positions, each rounded once.
#[cold]
fn check_rounded_lengths(positions: [[f64; 3]; 2]) -> Result<(), LambertError> {
    let mut lengths = [0.0; 2];
    for (rounded, position) in lengths.iter_mut().zip(positions) {
        *rounded =
            rounded_length(position, MAX_LENGTH_KM).ok_or(LambertError::DegenerateGeometry)?;
        if *rounded < MIN_LENGTH_KM {
            return Err(LambertError::ZeroVector);
        }
    }
    let most = Dd::product(lengths[0].min(lengths[1]), MAX_LENGTH_RATIO);
    let is_ratio_too_large =
        most.compare(Dd::from(lengths[0].max(lengths[1]))) == Some(Ordering::Less);
    if is_ratio_too_large {
        return Err(LambertError::DegenerateGeometry);
    }
    Ok(())
}

/// Solves Lambert's problem: the velocities `(v1, v2)` in km/s of the two-body
/// orbit from `r1` to `r2`, in km, in `dtsec` seconds.
///
/// Each component is the exact solution for the given doubles, rounded once to
/// the nearest double, ties to even. The gravitational parameter is exactly
/// `398600.4415` km^3/s^2 (EGM96 / JGM-3). The equations and the choice of the
/// root are in the documentation of the [module](self).
///
/// - `dm` selects the short way (transfer angle below 180 degrees, in the
///   direction of `r1 x r2`) or the long way (above 180 degrees, in the opposite
///   direction).
/// - `nrev` is the number of full revolutions before arrival.
/// - `de` selects between the two orbits that exist for `nrev > 0`: the low
///   one has the smaller, the high one the larger semi-major axis. Without
///   revolutions it is ignored.
/// - `v1` is used only for a 180-degree transfer, where `r1 x v1` gives the
///   direction of the orbit normal. `dm` is then ignored. For every other
///   transfer any finite `v1` gives the same result.
///
/// # Directions and small components
///
/// These rules are decided on exact values as well:
///
/// - A component of `r1`, `r2` or `v1` below `1e-20` of the length of its vector
///   is treated as zero.
/// - Two directions are the same if the sine of the angle between them is below
///   `1e-15`, and opposite if this holds for an angle next to 180 degrees. If
///   `r1` and `r2` have opposite directions, the transfer ends at
///   <code>-&#124;r2&#124; r1/&#124;r1&#124;</code>.
///
/// # Input range
///
/// The limits are the doubles nearest to these numbers and belong to the range.
/// Each length is rounded once to the nearest double before it is compared.
///
/// - Lengths of `r1` and `r2` from `1e-9` to `1e15` km, with a ratio of at most
///   `1e9`.
/// - Length of `v1` from `1e-9` to `1e9` km/s for a 180-degree transfer. It is not
///   checked for others.
/// - `dtsec` from `1e-9` to `1e15` s.
///
/// # Errors
///
/// - [`LambertError::NonFiniteValue`]: an argument is not finite, also a `v1` that
///   is not used.
/// - [`LambertError::ZeroVector`]: `r1` or `r2` is shorter than `1e-9` km.
/// - [`LambertError::NonPositiveTimeOfFlight`]: `dtsec` is not positive.
/// - [`LambertError::DegenerateGeometry`]: `r1`, `r2` or `dtsec` is out of range
///   in another way, `nrev` is negative, `r1` and `r2` have the same direction, or
///   for a 180-degree transfer `v1` is out of range or on the line of `r1`.
/// - [`LambertError::NoConvergence`]: no orbit with `nrev` revolutions is as
///   fast as `dtsec`.
/// - [`LambertError::NonFiniteValue`], also: 2,304 bits do not tell whether such
///   an orbit exists. No such input is known; `dtsec` would have to agree with
///   the least time in some 1,800 bits.
pub fn battin(
    r1: &[f64; 3],
    r2: &[f64; 3],
    v1: &[f64; 3],
    dm: DirectionOfMotion,
    de: DirectionOfEnergy,
    nrev: i32,
    dtsec: f64,
) -> Result<([f64; 3], [f64; 3]), LambertError> {
    if ![r1, r2, v1].into_iter().all(all_finite3) || !dtsec.is_finite() {
        return Err(LambertError::NonFiniteValue);
    }
    check_range([*r1, *r2], dtsec)?;
    let revolutions = u32::try_from(nrev).map_err(|_| LambertError::DegenerateGeometry)?;
    let transfer = Transfer {
        r1: without_negligible(*r1),
        r2: without_negligible(*r2),
        v1: *v1,
        long: dm == DirectionOfMotion::Long,
        rising: de == DirectionOfEnergy::High,
        revolutions,
        time: dtsec,
    };
    // See the text of the module for results and decisions left open.
    let Ok(results) = nearest(&transfer).or_else(Undecided::assume) else {
        return Err(LambertError::NonFiniteValue);
    };
    let [ax, ay, az, bx, by, bz, status] = results;
    if status == NO_PLANE {
        Err(LambertError::DegenerateGeometry)
    } else if status == TOO_SHORT {
        Err(LambertError::NoConvergence)
    } else {
        Ok(([ax, ay, az], [bx, by, bz]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::astro::math::exact::{Bounded, Wide};

    /// The transfers of `tests/fixtures/lambert_exact_mpmath.json` and the
    /// words of their results.
    fn transfers() -> Vec<(Transfer, String)> {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/lambert_exact_mpmath.json"
        ))
        .expect("valid fixture");
        let rows = fixture["rows"].as_array().expect("rows");
        rows.iter()
            .map(|row| {
                let field = |i: usize| row[i].as_str().expect("text");
                let inputs: Vec<f64> = field(1)
                    .split(' ')
                    .map(|word| f64::from_bits(u64::from_str_radix(word, 16).expect("word")))
                    .collect();
                let way: Vec<&str> = field(2).split(' ').collect();
                let vector =
                    |i: usize| without_negligible([inputs[i], inputs[i + 1], inputs[i + 2]]);
                let transfer = Transfer {
                    r1: vector(0),
                    r2: vector(3),
                    v1: vector(6),
                    long: way[0] == "long",
                    rising: way[1] == "high",
                    revolutions: way[2].parse().expect("revolutions"),
                    time: inputs[9],
                };
                (transfer, field(3).to_owned())
            })
            .collect()
    }

    fn check<const N: usize>(step: usize) {
        for (i, (transfer, expected)) in transfers().iter().enumerate().step_by(step) {
            let results = transfer.evaluate::<Bounded<Wide<N>>>().map(Real::to_f64);
            let result = match results[6] {
                SOLVED => results[..6]
                    .iter()
                    .map(|x| format!("{:016x}", (x + 0.0).to_bits()))
                    .collect::<Vec<_>>()
                    .join(" "),
                NO_PLANE => "DegenerateGeometry".to_owned(),
                TOO_SHORT => "NoConvergence".to_owned(),
                _ => "undecided".to_owned(),
            };
            assert_eq!(&result, expected, "row {i} with {N} limbs");
        }
    }

    /// Ordinary calls end in double-double arithmetic. The same formula with
    /// more digits gives the same velocities and decisions.
    #[test]
    fn wide_numbers_give_the_same_results() {
        check::<4>(1);
        check::<36>(12);
    }

    /// Halving an interval leads to the same root without a guess, and to the
    /// same answer where there is none.
    #[test]
    fn every_root_is_found_without_a_guess() {
        type Number = Bounded<Wide<4>>;
        for (i, (transfer, expected)) in transfers().iter().enumerate() {
            let Ok(triangle) = transfer.triangle::<Number>() else {
                continue;
            };
            let (curve, s) = (triangle.curve, triangle.semiperimeter);
            let target = Real::sqrt(Number::from(GM).scale(1) / s) * transfer.time / s;
            let rising = transfer.rising && !curve.direct;
            let start = bisect(&curve, target, rising);
            if expected == "NoConvergence" {
                assert_eq!(start.err(), Some(Stop::TooShort), "row {i}");
                continue;
            }
            let start = start.unwrap_or_else(|stop| panic!("row {i}: {stop:?}"));
            let x =
                refine(&curve, target, start, rising).unwrap_or_else(|| panic!("row {i}: no root"));
            let other = transfer.root(&curve, target).expect("a root");
            assert_eq!(Real::to_f64(x), Real::to_f64(other), "row {i}");
        }
    }

    /// The search in doubles ends next to the root, so that one Newton step
    /// with the bound of its remainder is enough for ordinary transfers.
    #[test]
    fn search_ends_next_to_the_root() {
        for lambda in [-0.999, -0.9, -0.5, 0.0, 0.3, 0.7, 0.999] {
            let gap = 1.0 - lambda * lambda;
            for x in [
                -0.99, -0.6, -0.1, 0.0, 0.2, 0.8, 0.999, 1.0, 1.01, 1.7, 40.0,
            ] {
                let curve = Curve {
                    lambda,
                    gap,
                    turns: 0.0,
                    direct: true,
                };
                let target = curve.time(&curve.point(0.0, x));
                let Some(Found::Root { base, offset, .. }) = search(&curve, target, false) else {
                    panic!("no root for lambda {lambda} x {x}");
                };
                let found = base + offset;
                assert!(
                    (found - x).abs() < 1.0e-12 * x.abs().max(1.0),
                    "lambda {lambda} x {x}: {found}"
                );
            }
        }
    }
}
