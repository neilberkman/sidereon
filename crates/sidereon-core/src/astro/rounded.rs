//! Correctly rounded evaluation of real formulas.
//!
//! A formula is written once, generic over [`Real`], a number that carries a
//! bound of its own error. The [`rounded!`] macro evaluates it first with
//! [`Quick`], a double-word number with a short low word and a bound of about
//! `2^-78`. When the bound leaves two doubles possible for a result, or the sign
//! of a compared number open, it evaluates the formula again in full double-word
//! arithmetic ([`Dd`]) and then with 384 and 1280 bits ([`Mp`]). Every result is
//! therefore the double nearest to the exact value of the formula, ties to even,
//! whichever arithmetic gives it.
//!
//! Magnitudes stay between `1e-300` and `1e300`: the callers check their inputs
//! against the range documented in [`crate::astro::anomaly`].

use core::cmp::Ordering;
use core::f64::consts::{FRAC_2_PI, TAU};
use core::ops::{Add, Div, Mul, Neg, Sub};
use std::sync::LazyLock;

use crate::astro::math::portable::fma_exact;

/// The error bound leaves a rounding or a sign open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Undecided;

/// Why an evaluation stopped: too few digits, or an input that is refused.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Halt<E> {
    Undecided,
    Refused(E),
}

impl<E> From<Undecided> for Halt<E> {
    fn from(_: Undecided) -> Self {
        Self::Undecided
    }
}

impl<E> Halt<E> {
    /// The refusal left after the widest arithmetic. That decides every value with
    /// a finite error bound, and no input in range is known to leave one without.
    pub(crate) fn refusal(self) -> E {
        match self {
            Self::Refused(error) => error,
            Self::Undecided => unreachable!("a value without an error bound"),
        }
    }
}

/// `f::<R>(args)` in [`Quick`] arithmetic and, unless that gives a result, as
/// [`rounded_from_dd!`] does.
macro_rules! rounded {
    ($f:ident($($arg:expr),* $(,)?)) => {
        match $f::<$crate::astro::rounded::Quick>($($arg),*) {
            Ok(out) => Ok(out),
            Err(_) => $crate::astro::rounded::more_digits(|| {
                $crate::astro::rounded::rounded_from_dd!($f($($arg),*))
            }),
        }
    };
}
pub(crate) use rounded;

/// `f::<R>(args)` in double-word arithmetic, repeated with more digits while the
/// result is [`Halt::Undecided`].
macro_rules! rounded_from_dd {
    ($f:ident($($arg:expr),* $(,)?)) => {{
        use $crate::astro::rounded::{more_digits, Dd, Halt, Mp};
        let mut out = $f::<Dd>($($arg),*);
        if matches!(out, Err(Halt::Undecided)) {
            out = more_digits(|| match $f::<Mp<6>>($($arg),*) {
                Err(Halt::Undecided) => $f::<Mp<{ $crate::astro::rounded::WIDEST }>>($($arg),*),
                decided => decided,
            });
        }
        out.map_err(Halt::refusal)
    }};
}
pub(crate) use rounded_from_dd;

/// Keeps the rarely needed evaluations out of the callers' code.
#[cold]
#[inline(never)]
pub(crate) fn more_digits<T>(f: impl FnOnce() -> T) -> T {
    f()
}

/// A real number known to within an error bound that every operation carries on.
///
/// The attributes fix which operations are inlined in the formulas that start in
/// [`Quick`]: all of them but the series and `asinh`. Their code then does not depend
/// on how the compiler divides the crate into units. For some operations of [`Dd`]
/// and for those of [`Mp`] the compiler chooses.
pub(crate) trait Real:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// Relative truncation error of [`Real::series`] and of [`Real::atan2`].
    const EPS: f64;
    /// Relative error at which [`newton`] stops.
    const NEWTON_EPS: f64;
    /// Relative size of the last step of a start value in double precision, which
    /// leaves an error of about its cube, from which one step of [`newton`] mostly
    /// reaches `NEWTON_EPS`.
    const START_TOLERANCE: f64 = 2.0e-3;
    /// Largest argument of the Taylor series and the number of its terms.
    const SERIES: (f64, u32);

    /// The double `x`, exactly.
    fn from_f64(x: f64) -> Self;
    /// `pi`.
    fn pi() -> Self;
    /// A double within a few units in the last place of the value.
    fn approx(self) -> f64;
    /// Bound of the absolute error.
    fn error(self) -> f64;
    /// The same value with `error` added to its error bound.
    fn widen(self, error: f64) -> Self;
    /// The same value taken as exact.
    fn center(self) -> Self;
    /// Product with a power of two, exactly.
    fn scale(self, power_of_two: f64) -> Self;
    fn sqrt(self) -> Self;
    /// The sign, if the error bound decides it.
    fn sign(self) -> Result<Ordering, Undecided>;
    /// The nearest double, ties to even, if the error bound decides it.
    fn round(self) -> Result<f64, Undecided>;

    /// `a * b`, exactly in double-word arithmetic.
    #[inline(always)]
    fn product(a: f64, b: f64) -> Self {
        Self::from_f64(a) * Self::from_f64(b)
    }

    /// Product with a double.
    #[inline(always)]
    fn times(self, x: f64) -> Self {
        self * Self::from_f64(x)
    }

    /// `a + b + c`, exactly when the sum has few enough digits.
    #[inline(always)]
    fn sum3(a: f64, b: f64, c: f64) -> Self {
        Self::from_f64(a) + Self::from_f64(b) + Self::from_f64(c)
    }

    #[inline(always)]
    fn zero() -> Self {
        Self::from_f64(0.0)
    }

    #[inline(always)]
    fn one() -> Self {
        Self::from_f64(1.0)
    }

    #[inline(always)]
    fn double(self) -> Self {
        self.scale(2.0)
    }

    #[inline(always)]
    fn half(self) -> Self {
        self.scale(0.5)
    }

    /// Quotient by a small integer.
    #[inline(always)]
    fn div_int(self, n: u32) -> Self {
        self / Self::from_f64(f64::from(n))
    }

    /// Bound of the absolute value.
    #[inline(always)]
    fn magnitude(self) -> f64 {
        (self.approx().abs() + self.error()) * (1.0 + 1.0e-12)
    }

    /// Whether the value is below the double `x`.
    #[inline(always)]
    fn less_than(self, x: f64) -> Result<bool, Undecided> {
        Ok((self - Self::from_f64(x)).sign()? == Ordering::Less)
    }

    /// Whether the value is exactly zero.
    #[inline(always)]
    fn is_zero(self) -> bool {
        self.sign() == Ok(Ordering::Equal)
    }

    /// `self - k pi / 2` for an integer `k`.
    #[inline(always)]
    fn minus_quarter_turns(self, k: f64) -> Self {
        self - Self::pi().half() * Self::from_f64(k)
    }

    /// `(sin(x), 1 - cos(x), x - sin(x))`, or for `hyperbolic`
    /// `(sinh(x), cosh(x) - 1, sinh(x) - x)`, each without cancellation: Taylor
    /// series of `x / 2^k` and `k` doublings.
    #[inline(never)]
    fn series(self, hyperbolic: bool) -> (Self, Self, Self) {
        let (limit, terms) = Self::SERIES;
        let mut x = self;
        let mut doublings = 0;
        while x.approx().abs() > limit && doublings < 64 {
            x = x.half();
            doublings += 1;
        }
        let x2 = x * x;
        let q = if hyperbolic { x2 } else { -x2 };
        // a = 6 (q^0 / 3! + q / 5! + ...) and b = 2 (q^0 / 2! + q / 4! + ...).
        let mut a = Self::one();
        let mut b = Self::one();
        for i in (1..=terms).rev() {
            a = Self::one() + (q * a).div_int((2 * i + 2) * (2 * i + 3));
            b = Self::one() + (q * b).div_int((2 * i + 1) * (2 * i + 2));
        }
        let mut d = (x * x2 * a.widen(Self::EPS)).div_int(6);
        let mut u = (x2 * b.widen(Self::EPS)).half();
        let mut s = if hyperbolic { x + d } else { x - d };
        for _ in 0..doublings {
            let signed_u = if hyperbolic { u } else { -u };
            d = (d + s * u).double();
            s = (s * (Self::one() + signed_u)).double();
            u = (u * (Self::from_f64(2.0) + signed_u)).double();
        }
        (s, u, d)
    }

    /// `(sin(x), cos(x))`.
    fn sin_cos(self) -> (Self, Self) {
        let k = nearest_integer(self.approx() * FRAC_2_PI);
        let (s, u, _) = self.minus_quarter_turns(k).series(false);
        rotate_quadrant(k, s, Self::one() - u)
    }

    /// `(sin(x), cos(x))` from their values at `x0`.
    #[inline(always)]
    fn sin_cos_near(self, _x0: Self, _sin_cos: (Self, Self)) -> (Self, Self) {
        self.sin_cos()
    }

    /// `(sin(x), cos(x))` in double precision, for start values.
    #[inline(always)]
    fn sin_cos_f64(x: f64) -> (f64, f64) {
        libm::sincos(x)
    }

    /// `atan2(self, x)` in `[-pi, pi]`, zero for `atan2(0, 0)`.
    fn atan2(self, x: Self) -> Self {
        let y = self;
        match y.sign() {
            Err(Undecided) => return Self::zero().widen(f64::INFINITY),
            Ok(Ordering::Equal) if x.approx() < 0.0 => return Self::pi(),
            Ok(Ordering::Equal) => return Self::zero(),
            Ok(_) => {}
        }
        // t = tan(atan2(y, x) - a) and |atan(t) - t| <= |t|^3 / 3, so each step
        // triples the number of digits.
        let mut a = Self::from_f64(libm::atan2(y.approx(), x.approx()));
        loop {
            let (s, c) = a.sin_cos();
            let t = (y * c - x * s) / (x * c + y * s);
            let cubic = t.approx().abs() * t.approx().abs() * t.approx().abs();
            let next = a + t;
            if cubic > Self::EPS * next.approx().abs() {
                a = next.center();
                continue;
            }
            let m = t.magnitude();
            return next.widen(m * m * m);
        }
    }

    /// `asinh(x)`.
    #[inline(never)]
    fn asinh(self) -> Self {
        if self.is_zero() {
            return self;
        }
        newton(libm::asinh(self.approx()), |h: Self| {
            let (s, u, _) = h.series(true);
            let c = Self::one() + u;
            ((s - self, c, s.approx(), 1.2 * c.approx()), ())
        })
        .0
    }

    /// The same angle within `[-pi, pi]`, up to the error of a comparison.
    #[inline(always)]
    fn centered(self) -> Self {
        let k = nearest_integer(self.approx() / TAU);
        if k == 0.0 {
            self
        } else {
            self.minus_quarter_turns(4.0 * k)
        }
    }

    /// The same angle within `[-pi, pi]`.
    #[inline(always)]
    fn principal(self) -> Result<Self, Undecided> {
        let a = self.centered();
        if a.approx() > 3.0 && (a - Self::pi()).sign()?.is_gt() {
            Ok(a.minus_quarter_turns(4.0))
        } else if a.approx() < -3.0 && (a + Self::pi()).sign()?.is_lt() {
            Ok(a.minus_quarter_turns(-4.0))
        } else {
            Ok(a)
        }
    }

    /// The angle modulo `2 pi` as the nearest double in `[0, 2 pi)`; what rounds
    /// to the double `2 pi` is zero.
    fn round_turn(self) -> Result<f64, Undecided> {
        let mut a = self;
        if !(-6.0..TAU).contains(&a.approx()) {
            a = a.minus_quarter_turns(4.0 * (a.approx() / TAU).floor());
        }
        let turn = Self::pi().double();
        if a.sign()? == Ordering::Less {
            a = a + turn;
        } else if a.approx() > 6.0 && (a - turn).sign()? != Ordering::Less {
            a = a - turn;
        }
        let x = a.round()?;
        Ok(if x >= TAU { 0.0 } else { x })
    }
}

/// `(sin, cos)` of an angle `k pi / 2 + x` from `(sin(x), cos(x))`.
#[inline(always)]
fn rotate_quadrant<R: Real>(k: f64, s: R, c: R) -> (R, R) {
    match k as i64 & 3 {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

/// The integer nearest to `x`, ties to even, for `|x| < 2^51`.
#[inline(always)]
fn nearest_integer(x: f64) -> f64 {
    (x + SHIFT) - SHIFT
}

/// `1.5 * 2^52`: the last bit of a sum of it and a smaller number is the unit.
const SHIFT: f64 = 6_755_399_441_055_744.0;

/// Steps after which [`newton`] gives up.
const MAX_NEWTON_STEPS: usize = 16;

/// A function, its first derivative, its second derivative as a double, and a bound
/// of its third derivative close by.
pub(crate) type Expansion<R> = (R, R, f64, f64);

/// The root of a monotone function near `x0`, the number of steps to it, and what
/// else the last evaluation returned. `f(x)` returns the function, its first
/// derivative `f1`, its second derivative `f2` as a double, and a bound `f3` of its
/// third derivative within 0.1 of `x`.
///
/// With `s = f / f1`, `k >= |f2 / f1|` within `2 |s|` of `x`, and `k |s| <= 1/8`,
/// the root lies within `1.1 |s|` of `x` (Kantorovich). Taylor's formula then
/// bounds its distance from the next iterate `x - s - (f2 / f1) s^2 / 2` by
/// `|s|^3 (k^2 + |f3 / f1| / 4)` and the error of the correction.
#[inline(always)]
pub(crate) fn newton<R: Real, T>(x0: f64, f: impl Fn(R) -> (Expansion<R>, T)) -> (R, usize, T) {
    let mut x = R::from_f64(x0);
    let mut steps = 1;
    loop {
        let ((value, slope, second, third), rest) = f(x);
        let step = value / slope;
        let s = step.approx();
        let (second, third) = (second / slope.approx(), third / slope.approx());
        let next = x - (step + R::from_f64(0.5 * second * s * s));
        let d = step.magnitude();
        let k = second.abs() + 2.0 * third * d;
        let taylor = d * d * (k * k + 0.25 * third) + k * (step.error() + 1.0e-14 * d);
        let bound = 1.01 * d * taylor;
        let tolerance = step.error() + R::NEWTON_EPS * next.approx().abs();
        if d <= 0.05 && k * d <= 0.125 && bound <= tolerance {
            return (next.widen(bound), steps, rest);
        }
        if steps == MAX_NEWTON_STEPS || d.is_nan() || d > 1.0 + x0.abs() {
            return (x.widen(f64::INFINITY), MAX_NEWTON_STEPS, rest);
        }
        x = next.center();
        steps += 1;
    }
}

// ---------------------------------------------------------------------------
// Double-word arithmetic
// ---------------------------------------------------------------------------

/// Half the distance from 1 to the next double, `2^-53`.
const U: f64 = 0.5 * f64::EPSILON;

/// Double-word number: the unevaluated sum `hi + lo` with `|lo|` at most half a
/// unit in the last place of `hi`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Dd {
    hi: f64,
    lo: f64,
    error: f64,
}

/// `a + b` rounded, and its rounding error.
#[inline(always)]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    (s, (a - (s - v)) + (b - v))
}

/// [`two_sum`] for `|a| >= |b|` or `a = 0`.
#[inline(always)]
fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    (s, b - (s - a))
}

/// `a * b` rounded, and its rounding error. A fused operation is one instruction on
/// aarch64 and a slower call elsewhere; both ways are exact.
#[inline(always)]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let error = if cfg!(target_arch = "aarch64") {
        fma_exact(a, b, -p)
    } else {
        split_product_error(a, b, p)
    };
    (p, error)
}

/// `a * b - p` for the rounded product `p`, from the halves of the factors.
#[inline(always)]
fn split_product_error(a: f64, b: f64, p: f64) -> f64 {
    #[inline(always)]
    fn split(a: f64) -> (f64, f64) {
        let c = 134_217_729.0 * a; // 2^27 + 1
        let hi = c - (c - a);
        (hi, a - hi)
    }
    let ((ah, al), (bh, bl)) = (split(a), split(b));
    ((ah * bh - p) + ah * bl + al * bh) + al * bl
}

impl Dd {
    #[inline(always)]
    fn sum(hi: f64, lo: f64, error: f64) -> Self {
        let (hi, lo) = quick_two_sum(hi, lo);
        Self { hi, lo, error }
    }
}

impl Add for Dd {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        // The roundings of the low words are the only errors.
        let (s, s_err) = two_sum(self.hi, rhs.hi);
        let t = self.lo + rhs.lo;
        let w = s_err + t;
        let rounding = U * (t.abs() + w.abs());
        Self::sum(s, w, self.error + rhs.error + rounding)
    }
}

impl Neg for Dd {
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

impl Sub for Dd {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self + -rhs
    }
}

impl Mul for Dd {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        let (p, p_err) = two_prod(self.hi, rhs.hi);
        let cross = self.hi * rhs.lo + self.lo * rhs.hi;
        let error = self.error * (rhs.hi.abs() + rhs.error) + self.hi.abs() * rhs.error;
        Self::sum(p, p_err + cross, error + 8.0 * U * U * p.abs())
    }
}

impl Div for Dd {
    type Output = Self;

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        let inverse = 1.0 / rhs.hi;
        let q = self.hi * inverse;
        let (p, p_err) = two_prod(q, rhs.hi);
        let r = ((self.hi - p) - p_err) + (self.lo - q * rhs.lo);
        // 1 / (1 - x) <= 1 + 2 x for the relative error x <= 1/2 of the divisor.
        let x = rhs.error * inverse.abs();
        let growth = if x <= 0.5 {
            1.0 + 2.0 * x
        } else {
            f64::INFINITY
        };
        let error = (self.error + q.abs() * rhs.error) * inverse.abs() * growth;
        Self::sum(q, r * inverse, error + 24.0 * U * U * q.abs())
    }
}

impl Real for Dd {
    const EPS: f64 = U * U / 16.0;
    // 2^-80
    const NEWTON_EPS: f64 = U * U * 67_108_864.0;
    // 2^-12 and q^4 6 / 11! < 2^-110.
    const SERIES: (f64, u32) = (1.0 / 4096.0, 3);

    #[inline(always)]
    fn from_f64(x: f64) -> Self {
        Self {
            hi: x,
            lo: 0.0,
            error: 0.0,
        }
    }

    #[inline(always)]
    fn product(a: f64, b: f64) -> Self {
        let (hi, lo) = two_prod(a, b);
        Self { hi, lo, error: 0.0 }
    }

    #[inline(always)]
    fn times(self, x: f64) -> Self {
        let (p, p_err) = two_prod(self.hi, x);
        let rounding = 4.0 * U * U * p.abs();
        Self::sum(p, p_err + self.lo * x, self.error * x.abs() + rounding)
    }

    #[inline]
    fn sum3(a: f64, b: f64, c: f64) -> Self {
        let (s, e1) = two_sum(a, b);
        let (s, e2) = two_sum(s, c);
        let (e, e3) = two_sum(e1, e2);
        Self::sum(s, e, e3.abs())
    }

    #[inline(always)]
    fn pi() -> Self {
        Self {
            hi: QUARTER_TURN[0] * 2.0,
            lo: QUARTER_TURN[1] * 2.0,
            error: U * U,
        }
    }

    #[inline(always)]
    fn approx(self) -> f64 {
        self.hi
    }

    #[inline(always)]
    fn error(self) -> f64 {
        self.error
    }

    #[inline(always)]
    fn widen(self, error: f64) -> Self {
        Self {
            error: self.error + error,
            ..self
        }
    }

    #[inline(always)]
    fn center(self) -> Self {
        Self { error: 0.0, ..self }
    }

    #[inline(always)]
    fn scale(self, power_of_two: f64) -> Self {
        Self {
            hi: self.hi * power_of_two,
            lo: self.lo * power_of_two,
            error: self.error * power_of_two,
        }
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        if self.hi == 0.0 && self.error == 0.0 {
            return self;
        }
        if self.hi <= self.error {
            return self.widen(f64::INFINITY);
        }
        let s = self.hi.sqrt();
        let (p, p_err) = two_prod(s, s);
        let r = ((self.hi - p) - p_err) + self.lo;
        let inverse = 1.0 / s;
        Self::sum(s, 0.5 * r * inverse, self.error * inverse + 6.0 * U * U * s)
    }

    #[inline(always)]
    fn sign(self) -> Result<Ordering, Undecided> {
        if self.hi.abs() > 1.001 * self.error {
            Ok(self.hi.total_cmp(&0.0))
        } else if self.hi == 0.0 && self.error == 0.0 {
            Ok(Ordering::Equal)
        } else {
            Err(Undecided)
        }
    }

    #[inline(always)]
    fn round(self) -> Result<f64, Undecided> {
        // The sum of two doubles is rounded correctly, so the nearest double is
        // certain when both ends of the enclosure round to it.
        let e = if self.error == 0.0 {
            0.0
        } else {
            1.001 * self.error + 2.0 * U * self.lo.abs()
        };
        let low = self.hi + (self.lo - e);
        let high = self.hi + (self.lo + e);
        if low == high {
            Ok(low + 0.0)
        } else {
            Err(Undecided)
        }
    }

    #[inline]
    fn minus_quarter_turns(self, k: f64) -> Self {
        // k times the three words, exact but for the last product, and exact sums
        // but for the last words.
        let (p0, e0) = two_prod(k, QUARTER_TURN[0]);
        let (p1, e1) = two_prod(k, QUARTER_TURN[1]);
        let (h, h_err) = two_sum(self.hi, -p0);
        let (v, v_err) = two_sum(self.lo, -e0);
        let (w, w_err) = two_sum(v, -p1);
        let (t, t_err) = two_sum(h_err, w);
        let (r, r_err) = two_sum(h, t);
        let last = t_err + (w_err + (v_err - (e1 + k * QUARTER_TURN[2])));
        let rounding = 8.0 * U * U * U * k.abs() + 2.0 * U * U * r.abs();
        Self::sum(r, r_err + last, self.error + rounding)
    }

    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        let k = nearest_integer(self.hi * FRAC_2_PI);
        let r = if k == 0.0 {
            self
        } else {
            self.minus_quarter_turns(k)
        };
        // r = j / 128 + x with |x| <= 2^-8 from the tabulated sine and cosine of
        // j / 128 and the Taylor series of sin(x) and cos(x) - 1, whose terms
        // after the first are small enough for doubles.
        let j = nearest_integer(r.hi * STEPS);
        let x = Self::sum(r.hi - j / STEPS, r.lo, r.error);
        let (q, q_err) = two_prod(x.hi, x.hi);
        let s3 = -x.hi * q * (1.0 / 6.0 - q * (1.0 / 120.0 - q / 5_040.0));
        let c4 = q * q * (1.0 / 24.0 - q * (1.0 / 720.0 - q / 40_320.0));
        let sin_x = Self::sum(
            x.hi,
            x.lo + s3,
            x.error + 10.0 * U * s3.abs() + 2.0 * U * U * x.hi.abs(),
        );
        let cos_x_m1 = Self::sum(
            -0.5 * q,
            c4 - (0.5 * q_err + x.hi * x.lo),
            x.error * (x.hi.abs() + x.error) + 10.0 * U * c4 + 8.0 * U * U * q,
        );
        let (sin_j, cos_j) = TABLES.sin_cos[j.abs() as usize];
        let sin_j = if j < 0.0 { -sin_j } else { sin_j };
        let s = dot2_add(sin_j, (cos_j, sin_x), (sin_j, cos_x_m1));
        let c = dot2_add(cos_j, (cos_j, cos_x_m1), (-sin_j, sin_x));
        rotate_quadrant(k, s, c)
    }

    #[inline]
    fn atan2(self, x: Self) -> Self {
        let y = self;
        let quarter = match y.sign() {
            Err(Undecided) => return y.widen(f64::INFINITY),
            Ok(Ordering::Equal) if x.hi >= 0.0 => return y,
            Ok(Ordering::Less) => -Self::pi().half(),
            Ok(_) => Self::pi().half(),
        };
        if y.hi.abs() > x.hi.abs() {
            quarter - atan_ratio(x, y)
        } else if x.hi > 0.0 {
            atan_ratio(y, x)
        } else {
            quarter.double() + atan_ratio(y, x)
        }
    }
}

/// `c + a x + b y` for `|c| >= |a x + b y|` or `c = 0`, with the low words in
/// double arithmetic.
#[inline(always)]
fn dot2_add(c: Dd, (a, x): (Dd, Dd), (b, y): (Dd, Dd)) -> Dd {
    let (p, p_err) = two_prod(a.hi, x.hi);
    let (q, q_err) = two_prod(b.hi, y.hi);
    let (s, s_err) = two_sum(p, q);
    let (h, h_err) = quick_two_sum(c.hi, s);
    let low = (a.hi * x.lo + a.lo * x.hi + p_err) + (b.hi * y.lo + b.lo * y.hi + q_err);
    // The errors of a, b, and c are below U^2 times their size.
    let rounding = 12.0 * U * U * (p.abs() + q.abs() + c.hi.abs());
    Dd::sum(
        h,
        h_err + (c.lo + (s_err + low)),
        a.hi.abs() * x.error + b.hi.abs() * y.error + rounding,
    )
}

/// `atan(n / d)` for `|n| <= |d|`: with `t = j / 128` nearest to `n / d`, the
/// tabulated `atan(t)` plus `atan(u)` for `u = (n - d t) / (d + n t)`, whose
/// series terms after the first are small enough for doubles.
#[inline]
fn atan_ratio(n: Dd, d: Dd) -> Dd {
    let j = nearest_integer(n.hi / d.hi * STEPS);
    let t = j / STEPS;
    // d t is within a factor of two of n, or zero, so the difference is exact.
    let (p, p_err) = two_prod(d.hi, t);
    let top = Dd::sum(
        n.hi - p,
        (n.lo - d.lo * t) - p_err,
        n.error + d.error * t.abs() + 8.0 * U * U * n.hi.abs(),
    );
    let u = top / (d + n.times(t));
    let q = u.hi * u.hi;
    let u3 = -u.hi * q * (1.0 / 3.0 - q * (1.0 / 5.0 - q * (1.0 / 7.0 - q / 9.0)));
    let atan_u = Dd::sum(
        u.hi,
        u.lo + u3,
        u.error + 12.0 * U * u3.abs() + 2.0 * U * U * u.hi.abs(),
    );
    let atan_t = TABLES.atan[j.abs() as usize];
    atan_u + if j < 0.0 { -atan_t } else { atan_t }
}

/// `pi / 2` in three words.
const QUARTER_TURN: [f64; 3] = [
    f64::from_bits(0x3ff9_21fb_5444_2d18),
    f64::from_bits(0x3c91_a626_3314_5c07),
    f64::from_bits(0xb91f_1976_b7ed_8fbc),
];

/// Table steps per radian, and per unit of the tangent.
const STEPS: f64 = 128.0;

/// `pi / 256` in two words.
const STEP: [f64; 2] = [QUARTER_TURN[0] / 128.0, QUARTER_TURN[1] / 128.0];

/// The integer `k` nearest to `x / (pi / 256)`, and the tabulated sine and cosine
/// of `k pi / 256`, for `|x| < 2^40`.
#[inline(always)]
fn circle_step(x: f64) -> (f64, [f64; 2], [f64; 2]) {
    let shifted = x * (128.0 * FRAC_2_PI) + SHIFT;
    // The last bits of the shifted number are those of the integer.
    let j = shifted.to_bits() as usize;
    let sin = &TABLES.circle;
    (shifted - SHIFT, sin[j % 512], sin[(j + 128) % 512])
}

/// The two-word tables come first and start on a cache line, so that none of their
/// entries crosses one wherever the linker puts the tables.
#[repr(C, align(64))]
struct Tables {
    /// `sin(j pi / 256)` in two words.
    circle: [[f64; 2]; 512],
    /// `atan(j / 128)` in two words for `|j| <= 128`, at `j` modulo 512.
    arc: [[f64; 2]; 512],
    /// `(sin(j / 128), cos(j / 128))` up to `pi / 4`.
    sin_cos: [(Dd, Dd); 102],
    /// `atan(j / 128)` up to 1.
    atan: [Dd; 129],
}

static TABLES: LazyLock<Tables> = LazyLock::new(|| {
    type Wide = Mp<6>;
    let one = Wide::one();
    let (s1, u1, _) = Wide::from_f64(1.0 / STEPS).series(false);
    let c1 = one - u1;
    let (mut s, mut c) = (Wide::zero(), one);
    let sin_cos = core::array::from_fn(|_| {
        let entry = (s.to_dd(), c.to_dd());
        (s, c) = (s * c1 + c * s1, c * c1 - s * s1);
        entry
    });
    // atan((j + 1) / 128) - atan(j / 128) = atan(128 / (128^2 + j (j + 1))), an
    // argument whose series gains 14 bits per term.
    let mut a = Wide::zero();
    let atan: [Dd; 129] = core::array::from_fn(|j| {
        let entry = a.to_dd();
        let n = 16_384 + j as u32 * (j as u32 + 1);
        let q = Wide::from_f64(STEPS).div_int(n);
        let q2 = q * q;
        let sum = (0..11)
            .rev()
            .fold(Wide::zero(), |sum, i| one.div_int(2 * i + 1) - q2 * sum);
        a = a + q * sum.widen(1.0e-45);
        entry
    });
    let (s1, u1, _) = Wide::pi().scale(1.0 / 256.0).series(false);
    let c1 = one - u1;
    let (mut s, mut c) = (Wide::zero(), one);
    let mut circle = [[0.0; 2]; 512];
    for j in 0..128 {
        // The sines of j, j + 128, j + 256, and j + 384 steps.
        for (i, x) in [(j, s), (j + 128, c), (j + 256, -s), (j + 384, -c)] {
            let Dd { hi, lo, .. } = x.to_dd();
            circle[i] = [hi, lo];
        }
        (s, c) = (s * c1 + c * s1, c * c1 - s * s1);
    }
    let mut arc = [[0.0; 2]; 512];
    for (j, &Dd { hi, lo, .. }) in atan.iter().enumerate() {
        arc[j] = [hi, lo];
        arc[(512 - j) % 512] = [-hi, -lo];
    }
    arc[0] = [0.0; 2];
    Tables {
        sin_cos,
        atan,
        circle,
        arc,
    }
});

// ---------------------------------------------------------------------------
// Double-word arithmetic with a short low word
// ---------------------------------------------------------------------------

/// Double-word number `hi + lo` whose low word is computed in plain doubles and
/// normalized only by sums. It is the cheapest arithmetic that decides nearly
/// every rounding.
///
/// `error` bounds the error to first order: the distance from the exact value is
/// at most `error (1 + 2^-16)^n` after a chain of `n` operations. The longest
/// chains of our formulas, those of `propagate_kepler` on a hyperbola, have about
/// 110, and `1.004 error` holds up to 250. The exponents `n` of two factors add up
/// in the product of their errors, which counts only where both relative errors are
/// near 1. Only the doublings of [`Real::series`] repeat such products, and there
/// the argument has an error near its size of more than `2^-9`, which no result
/// survives. Two properties hold for every number, so that the rounding errors of
/// an operation need no term of their own:
///
/// - `error >= QUICK_FLOOR |hi|` up to the roundings of `error`, and `error = 0`
///   only for an exact zero and for an exact [`Real::sum3`], which gets the floor
///   before any other operation in [`Real::round_turn`];
/// - `|lo| <= QUICK_LOW |hi|`, and the ratios `|lo / hi|` of two factors, or of a
///   dividend and its divisor, add up to at most `QUICK_LOW = 128 U`. A sum leaves
///   at most `U`, a root adds `U` to half the ratio of its operand, and a product
///   or quotient adds at most `1.1 U` or `2.1 U` to the ratios of its operands.
///   The longest way without a sum is that of the 17 doublings in
///   [`Real::series`] up to a hyperbolic anomaly of 140. Each adds `2.1 U` to the
///   ratios of `s` and `u`, which start at `U` and `5.2 U`, so that those add up to
///   at most `78 U`. Every other way between two sums is shorter. A divisor is a
///   double, a sum, or a product of a few of them and stays below `8 U`. Builds
///   with debug assertions check the ratios in every operation.
///
/// The rounding errors are stated in the operations, relative to the size of the
/// result, or for a sum to the sizes of its terms. The floor of the operands puts
/// at least `2^-78` of that size into `error`, `2^-77` for a product or quotient of
/// two numbers, and the rounding errors are below `2^-16.6` of that. The terms of
/// second order that the operations leave out come from relative errors below
/// [`QUICK_LARGE`] and are below `2^-19` of it. Together that is less than `2^-16`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Quick {
    hi: f64,
    lo: f64,
    error: f64,
}

/// `2^-78`.
const QUICK_FLOOR: f64 = f64::from_bits((1023 - 78) << 52);
/// `2^-46 = 128 U`.
const QUICK_LOW: f64 = f64::from_bits((1023 - 46) << 52);
/// Relative error `2^-21` of an operand from which on the first order no longer
/// bounds the error of a function.
const QUICK_LARGE: f64 = f64::from_bits((1023 - 21) << 52);

/// `a b + c` with one rounding on aarch64 and two elsewhere. Only for terms whose
/// error bound counts both.
#[inline(always)]
fn mul_add(a: f64, b: f64, c: f64) -> f64 {
    if cfg!(target_arch = "aarch64") {
        fma_exact(a, b, c)
    } else {
        a * b + c
    }
}

/// `a - q b` for a `q` within a few units in the last place of `a / b`: exact but
/// for the rounding of a number of that size.
#[inline(always)]
fn remainder(a: f64, q: f64, b: f64) -> f64 {
    if cfg!(target_arch = "aarch64") {
        fma_exact(-q, b, a)
    } else {
        let (p, p_err) = two_prod(q, b);
        (a - p) - p_err
    }
}

impl Quick {
    #[inline(always)]
    fn new(hi: f64, lo: f64, error: f64) -> Self {
        let number = Self { hi, lo, error };
        debug_assert!(number.low_ratio() <= QUICK_LOW, "{number:?}");
        number
    }

    /// `|lo / hi|`, zero for zero and for what is not a number.
    fn low_ratio(self) -> f64 {
        let ratio = (self.lo / self.hi).abs();
        if ratio.is_nan() {
            0.0
        } else {
            ratio
        }
    }

    /// `hi + lo` normalized. That is exact for `|hi| >= |lo|` or `hi = 0` and
    /// otherwise off by less than `3 U |lo|`.
    #[inline(always)]
    fn sum(hi: f64, lo: f64, error: f64) -> Self {
        let (hi, lo) = quick_two_sum(hi, lo);
        Self::new(hi, lo, error)
    }

    /// `error`, or infinity if the relative error `x` of an operand is large.
    #[inline(always)]
    fn first_order(error: f64, x: f64) -> f64 {
        if x <= QUICK_LARGE {
            error
        } else {
            f64::INFINITY
        }
    }
}

impl Add for Quick {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        // The low words are below 2^-46 of the terms: two roundings of 2^-99 and
        // 3 U 2^-46 < 2^-97 for the normalization, together below 2^-96.
        let (s, s_err) = two_sum(self.hi, rhs.hi);
        Self::sum(s, s_err + (self.lo + rhs.lo), self.error + rhs.error)
    }
}

impl Neg for Quick {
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

impl Sub for Quick {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self + -rhs
    }
}

impl Mul for Quick {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        // The product of the low words is left out. Their ratios add up to 128 U at
        // most, so it is below (64 U)^2 = 2^-94. With four roundings of 2^-99 that
        // is below 2^-93.8.
        debug_assert!(self.low_ratio() + rhs.low_ratio() <= QUICK_LOW);
        let (p, p_err) = two_prod(self.hi, rhs.hi);
        let lo = mul_add(self.hi, rhs.lo, mul_add(self.lo, rhs.hi, p_err));
        let error = mul_add(
            self.error,
            rhs.hi.abs() + rhs.error,
            self.hi.abs() * rhs.error,
        );
        Self::new(p, lo, error)
    }
}

impl Div for Quick {
    type Output = Self;

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        // The remainder is divided by the high word instead of the sum: at most
        // 131 U times 8 U < 2^-95.9. With four roundings of 2^-99 that is below
        // 2^-95.
        debug_assert!(self.low_ratio() + rhs.low_ratio() <= QUICK_LOW);
        debug_assert!(rhs.low_ratio() <= 8.0 * U, "{rhs:?}");
        let inverse = 1.0 / rhs.hi;
        let q = self.hi * inverse;
        let r = remainder(self.hi, q, rhs.hi) + mul_add(-q, rhs.lo, self.lo);
        let size = inverse.abs();
        let error = mul_add(q.abs(), rhs.error, self.error) * size;
        Self::new(q, r * inverse, Self::first_order(error, rhs.error * size))
    }
}

impl Real for Quick {
    // 2^-90
    const EPS: f64 = QUICK_FLOOR / 4096.0;
    // 2^-72
    const NEWTON_EPS: f64 = QUICK_FLOOR * 64.0;
    const START_TOLERANCE: f64 = 1.0e-2;
    // 2^-9 and q^4 2 / 10! < 2^-92.
    const SERIES: (f64, u32) = (1.0 / 512.0, 3);

    #[inline(always)]
    fn from_f64(x: f64) -> Self {
        Self {
            hi: x,
            lo: 0.0,
            error: QUICK_FLOOR * x.abs(),
        }
    }

    #[inline(always)]
    fn product(a: f64, b: f64) -> Self {
        let (hi, lo) = two_prod(a, b);
        let error = QUICK_FLOOR * hi.abs();
        Self { hi, lo, error }
    }

    #[inline(always)]
    fn times(self, x: f64) -> Self {
        // Two roundings of 2^-99.
        let (p, p_err) = two_prod(self.hi, x);
        Self::new(p, mul_add(self.lo, x, p_err), self.error * x.abs())
    }

    #[inline(always)]
    fn pi() -> Self {
        Self::quarters(2.0)
    }

    #[inline(always)]
    fn approx(self) -> f64 {
        self.hi
    }

    #[inline(always)]
    fn error(self) -> f64 {
        self.error
    }

    #[inline(always)]
    fn widen(self, error: f64) -> Self {
        Self {
            error: self.error + error,
            ..self
        }
    }

    #[inline(always)]
    fn center(self) -> Self {
        Self {
            error: QUICK_FLOOR * self.hi.abs(),
            ..self
        }
    }

    #[inline(always)]
    fn scale(self, power_of_two: f64) -> Self {
        Self {
            hi: self.hi * power_of_two,
            lo: self.lo * power_of_two,
            error: self.error * power_of_two,
        }
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        if self.hi == 0.0 && self.error == 0.0 {
            return self;
        }
        // The error of the root is error / (2 s) to first order. Twice that keeps the
        // floor. Left out is r^2 / (8 s^3) <= (130 U)^2 / 8 < 2^-94.9, and the roundings
        // are below 2^-97.
        let s = self.hi.sqrt();
        let r = remainder(self.hi, s, s) + self.lo;
        let half_inverse = 0.5 / s;
        let error = 2.0 * self.error * half_inverse;
        // Also infinite for a negative number, whose root is not a number.
        let error = Self::first_order(error, error * half_inverse);
        Self::new(s, r * half_inverse, error)
    }

    #[inline(always)]
    fn sign(self) -> Result<Ordering, Undecided> {
        // The factor is that of the chain and more than the low word.
        if self.hi.abs() > 1.005 * self.error {
            Ok(self.hi.total_cmp(&0.0))
        } else if self.hi == 0.0 && self.error == 0.0 {
            Ok(Ordering::Equal)
        } else {
            Err(Undecided)
        }
    }

    #[inline(always)]
    fn round(self) -> Result<f64, Undecided> {
        // As in double-word arithmetic with full low words, with the factor of the
        // chain.
        let e = if self.error == 0.0 {
            0.0
        } else {
            1.004 * self.error + 2.0 * U * self.lo.abs()
        };
        let low = self.hi + (self.lo - e);
        let high = self.hi + (self.lo + e);
        if low == high {
            Ok(low + 0.0)
        } else {
            Err(Undecided)
        }
    }

    #[inline(always)]
    fn minus_quarter_turns(self, k: f64) -> Self {
        // The callers take a multiple within a factor of about two of the number,
        // which makes the difference of the high words exact. The rounding errors of
        // the rest are as those of a sum, and the third word of pi / 2 is below 2^-108
        // of the number.
        let (p, p_err) = two_prod(k, QUARTER_TURN[0]);
        let lo = self.lo - mul_add(k, QUARTER_TURN[1], p_err);
        Self::sum(self.hi - p, lo, self.error)
    }

    #[inline(always)]
    fn sin_cos(self) -> (Self, Self) {
        // The number is k pi / 256 + r with |r| <= R = pi / 512, and the sine and
        // cosine of the first part are tabulated. sin(r) - r and cos(r) - 1 are
        // small enough for doubles.
        let (k, sin_k, cos_k) = circle_step(self.hi);
        let (p, p_err) = two_prod(k, STEP[0]);
        // Sterbenz: the first difference is exact.
        let (r, r_lo) = quick_two_sum(self.hi - p, self.lo - mul_add(k, STEP[1], p_err));
        let q = r * r;
        // Off by less than two roundings of R^2 / 2, of 2^-68.7 each, and R^8 / 8! <
        // 2^-74.
        let q2_24 = q * q * mul_add(q, -1.0 / 720.0, 1.0 / 24.0);
        let cos_m1 = mul_add(-r, r_lo, q2_24) - 0.5 * q;
        // sin(r) - r is off by less than 5 U R^2 / 6 |r| < 2^-67.9 |r|.
        let poly = mul_add(q, mul_add(q, -1.0 / 5_040.0, 1.0 / 120.0), -1.0 / 6.0);
        let sin_lo = mul_add(r * q, poly, mul_add(r_lo, cos_m1, r_lo));
        // b + a sin(r) + b (cos(r) - 1) for the tabulated a and b.
        let turned = |a: [f64; 2], b: [f64; 2]| {
            let (p, p_err) = two_prod(a[0], r);
            // |b| is 0 or at least 2 R.
            let (s, s_err) = quick_two_sum(b[0], p);
            let tiny = (s_err + p_err) + mul_add(a[1], r, b[1]);
            let lo = tiny + mul_add(b[0], cos_m1, a[0] * sin_lo);
            // Of b, the error of cos(r) - 1, three roundings of numbers below
            // R^2 / 2, and the product of its low word and cos(r) - 1, which is left
            // out, are six times 2^-68.7 and R^8 / 8!, below 0.96 2^-66 |b|. The terms
            // with a are off by 2^-67.9 |p| from sin(r) - r and together less than that
            // from the roundings and the low word of a, all with numbers below
            // R^2 / 6 |p| < 2^-17.2 |p|.
            let error = f64::from_bits((1023 - 66) << 52) * (b[0].abs() + p.abs());
            Self::sum(s, lo, self.error + error)
        };
        (turned(cos_k, sin_k), turned([-sin_k[0], -sin_k[1]], cos_k))
    }

    #[inline(always)]
    fn sin_cos_near(self, x0: Self, (s, c): (Self, Self)) -> (Self, Self) {
        // Taylor's formula. The change is below 2^-20 of either result, and its
        // rounding errors and the term d^4 / 24 are below 2^-70 of them.
        let d = (self.hi - x0.hi) + (self.lo - x0.lo);
        if d.abs() > 9.0e-7 * s.hi.abs().min(c.hi.abs()) {
            return self.sin_cos();
        }
        let moved = |a: Self, slope: f64| {
            let change = d * (slope - 0.5 * d * (a.hi + d * slope * (1.0 / 3.0)));
            let error = a.error + self.error + 256.0 * QUICK_FLOOR * a.hi.abs();
            Self::sum(a.hi, a.lo + change, error)
        };
        (moved(s, c.hi), moved(c, -s.hi))
    }

    #[inline(always)]
    fn sin_cos_f64(x: f64) -> (f64, f64) {
        let (k, [sin_k, _], [cos_k, _]) = circle_step(x);
        let r = x - k * STEP[0];
        let q = r * r;
        let cos_m1 = q * (q * (1.0 / 24.0) - 0.5);
        let sin_r = r - r * q * (1.0 / 6.0 - q * (1.0 / 120.0));
        (
            sin_k + (sin_k * cos_m1 + cos_k * sin_r),
            cos_k + (cos_k * cos_m1 - sin_k * sin_r),
        )
    }

    #[inline(always)]
    fn atan2(self, x: Self) -> Self {
        let y = self;
        match (y.sign(), x.sign()) {
            // The angle may be next to pi or to -pi. The callers use the difference.
            (Err(Undecided), _) => return y.widen(f64::INFINITY),
            (Ok(Ordering::Equal), Ok(Ordering::Less)) => return Self::pi(),
            (Ok(Ordering::Equal), Ok(_)) => return y,
            (Ok(Ordering::Equal), Err(Undecided)) => return y.widen(f64::INFINITY),
            (Ok(_), _) => {}
        }
        // atan(y / x) + (0 or pi), or pi / 2 - atan(x / y), with the sign of y.
        let steep = y.hi.abs() > x.hi.abs();
        let (n, d) = (Self::select(steep, -x, y), Self::select(steep, y, x));
        let quarters: f64 = if steep {
            1.0
        } else if x.hi < 0.0 {
            2.0
        } else {
            0.0
        };
        let base = Self::quarters(quarters.copysign(y.hi));
        // As in double-word arithmetic with full low words: with t = j / 128
        // nearest to n / d, atan(t) + atan(u) for u = (n - d t) / (d + n t).
        let shifted = n.hi / d.hi + SHIFT / STEPS;
        let t = shifted - SHIFT / STEPS;
        let [atan_t, atan_t_lo] = TABLES.arc[shifted.to_bits() as usize % 512];
        let (p, p_err) = two_prod(d.hi, t);
        let top = n.hi - p;
        let top_lo = mul_add(-d.lo, t, n.lo) - p_err;
        let (p, p_err) = two_prod(n.hi, t);
        let (bottom, bottom_err) = quick_two_sum(d.hi, p);
        let bottom_lo = bottom_err + (p_err + mul_add(n.lo, t, d.lo));
        let inverse = 1.0 / bottom;
        let u = top * inverse;
        let u_lo = (remainder(top, u, bottom) + mul_add(-u, bottom_lo, top_lo)) * inverse;
        let q = u * u;
        let poly = mul_add(q, mul_add(q, -1.0 / 9.0, 1.0 / 7.0), -1.0 / 5.0);
        let poly = mul_add(q, -poly, -1.0 / 3.0);
        let u3 = u * q * poly;
        let (a, a_err) = quick_two_sum(atan_t, u);
        let a_lo = a_err + (atan_t_lo + (u3 + mul_add(-u_lo, q, u_lo)));
        let (s, s_err) = two_sum(base.hi, a);
        // The derivatives of the angle are at most |d| / (d^2 + n^2), and |bottom| is
        // within 2^-8 of (d^2 + n^2) / |d|. Off u^3 / 3 <= 2^-17.6 |u|, five
        // roundings within u3 and five of sums with it are below 2^-67 |s|.
        let error = 1.01 * (n.error + d.error) * inverse.abs();
        let rounding = f64::from_bits((1023 - 67) << 52) * s.abs();
        let error = Self::first_order(error, error) + rounding;
        Self::sum(s, s_err + (base.lo + a_lo), error)
    }

    #[inline(always)]
    fn sum3(a: f64, b: f64, c: f64) -> Self {
        let Dd { hi, lo, error } = Dd::sum3(a, b, c);
        let floor = QUICK_FLOOR * hi.abs();
        Self {
            hi,
            lo,
            error: if error == 0.0 { 0.0 } else { error + floor },
        }
    }

    #[inline(always)]
    fn round_turn(self) -> Result<f64, Undecided> {
        if self.error == 0.0 && (0.0..6.0).contains(&self.hi) {
            return self.round();
        }
        // An exact sum gets the floor.
        let a = self.widen(QUICK_FLOOR * self.hi.abs());
        let a = if a.hi.abs() < 6.0 {
            a
        } else {
            // Within [-pi, pi] up to the error of a comparison.
            a.centered()
        };
        let quarters = if a.sign()?.is_lt() { 4.0 } else { 0.0 };
        let x = (a + Self::quarters(quarters)).round()?;
        Ok(if x >= TAU { 0.0 } else { x })
    }
}

impl Quick {
    #[inline(always)]
    fn select(condition: bool, a: Self, b: Self) -> Self {
        Self {
            hi: core::hint::select_unpredictable(condition, a.hi, b.hi),
            lo: core::hint::select_unpredictable(condition, a.lo, b.lo),
            error: core::hint::select_unpredictable(condition, a.error, b.error),
        }
    }

    /// `k pi / 2` for a power of two or zero `k`.
    #[inline(always)]
    fn quarters(k: f64) -> Self {
        let hi = k * QUARTER_TURN[0];
        Self {
            hi,
            lo: k * QUARTER_TURN[1],
            error: QUICK_FLOOR * hi.abs(),
        }
    }
}

// ---------------------------------------------------------------------------
// Multi-word arithmetic
// ---------------------------------------------------------------------------

/// Words of the widest arithmetic. It takes a number within its error bound of
/// zero as zero, and rounds every value that has a finite error bound.
pub(crate) const WIDEST: usize = 20;

/// Binary floating-point number `±0.words * 2^exponent` of `N` 64-bit words,
/// least significant first, with the top bit set unless the number is zero.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Mp<const N: usize> {
    negative: bool,
    exponent: i32,
    words: [u64; N],
    error: f64,
}

/// `2^exponent`, not below the smallest normal double.
fn power_of_two(exponent: i32) -> f64 {
    libm::scalbn(1.0, exponent.max(f64::MIN_EXP - 1))
}

fn shift_left(words: &mut [u64], bits: usize) {
    let (skip, bits) = (bits / 64, bits % 64);
    for i in (0..words.len()).rev() {
        let word = |k: usize| if i >= k { words[i - k] } else { 0 };
        words[i] = match bits {
            0 => word(skip),
            _ => word(skip) << bits | word(skip + 1) >> (64 - bits),
        };
    }
}

/// Shifts right and returns whether a set bit was lost.
fn shift_right(words: &mut [u64], bits: usize) -> bool {
    let len = words.len();
    let (skip, bits) = ((bits / 64).min(len), bits % 64);
    let mut lost = words[..skip].iter().any(|&w| w != 0);
    if skip < len && bits > 0 {
        lost |= words[skip] << (64 - bits) != 0;
    }
    for i in 0..len {
        let word = |k: usize| words.get(i + k).copied().unwrap_or(0);
        words[i] = match bits {
            0 => word(skip),
            _ => word(skip) >> bits | word(skip + 1) << (64 - bits),
        };
    }
    lost
}

impl<const N: usize> Mp<N> {
    /// The number `±0.wide * 2^exponent` cut to `N` words, with `error` and, unless
    /// every bit that is cut or already `lost` is zero, the unit of the last word.
    fn cut(negative: bool, exponent: i32, mut wide: [[u64; N]; 2], lost: bool, error: f64) -> Self {
        let words = wide.as_flattened_mut();
        let top = words.iter().rposition(|&w| w != 0).unwrap_or(0);
        let zeros = 64 * (2 * N - 1 - top) + words[top].leading_zeros() as usize;
        shift_left(words, zeros);
        let exponent = exponent - zeros as i32;
        let exact = !lost && wide[0].iter().all(|&w| w == 0);
        let unit = power_of_two(exponent - 64 * N as i32);
        Self {
            negative,
            exponent,
            words: wide[1],
            error: if exact { error } else { error + unit },
        }
    }

    fn has_no_words(&self) -> bool {
        self.words[N - 1] == 0
    }

    /// The nearest double, ties to even.
    fn nearest(self) -> f64 {
        let top = self.words[N - 1];
        let below = self.words[..N - 1].iter().any(|&w| w != 0);
        let (mantissa, rest) = (top >> 11, top & 0x7ff);
        let up = rest > 0x400 || (rest == 0x400 && (below || mantissa & 1 == 1));
        let x = libm::scalbn((mantissa + u64::from(up)) as f64, self.exponent - 53);
        if self.negative {
            -x
        } else {
            x
        }
    }

    /// The value rounded to 32 bits less than the full precision.
    fn shortened(self) -> Self {
        let mut wide = [[0; N], self.words];
        let words = wide.as_flattened_mut();
        shift_right(words, 1);
        let mut carry = 1 << 32;
        for w in &mut wide[1] {
            let t = u128::from(*w) + carry;
            *w = t as u64;
            carry = t >> 64;
        }
        wide[0] = [0; N];
        wide[1][0] &= !((1 << 33) - 1);
        Self::cut(self.negative, self.exponent + 1, wide, false, 0.0)
    }

    /// `short` if its `difference` from the exact value is zero, or else `value`
    /// with the error that the Newton steps leave in the last bits.
    fn exact_or(value: Self, short: Self, difference: Self) -> Self {
        if difference.has_no_words() && difference.error == 0.0 {
            short
        } else {
            value.widen(power_of_two(value.exponent - 64 * N as i32 + 10))
        }
    }

    /// Newton steps that reach full precision from a double.
    const fn newton_steps() -> usize {
        // 50 bits doubled in each step.
        let (mut steps, mut bits) = (0, 50);
        while bits < 64 * N {
            bits *= 2;
            steps += 1;
        }
        steps
    }

    /// The nearest double-word number.
    fn to_dd(self) -> Dd {
        let hi = self.nearest();
        let lo = (self - Self::from_f64(hi)).nearest();
        Dd {
            hi,
            lo,
            error: 2.0 * U * lo.abs(),
        }
    }
}

impl<const N: usize> Add for Mp<N> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        if self.has_no_words() {
            return rhs.widen(self.error);
        }
        if rhs.has_no_words() {
            return self.widen(rhs.error);
        }
        let (a, b) = if self.exponent >= rhs.exponent {
            (self, rhs)
        } else {
            (rhs, self)
        };
        // One free bit above both for the carry.
        let mut x = [[0; N], a.words];
        let mut y = [[0; N], b.words];
        shift_right(x.as_flattened_mut(), 1);
        let distance = (a.exponent - b.exponent) as usize;
        let lost = shift_right(y.as_flattened_mut(), distance + 1);
        let subtract = a.negative != b.negative;
        let mut negative = a.negative;
        let words = |z: [[u64; N]; 2]| z.into_iter().rev().flat_map(|w| w.into_iter().rev());
        if subtract && words(x).lt(words(y)) {
            core::mem::swap(&mut x, &mut y);
            negative = b.negative;
        }
        // A difference adds the complement and one.
        let mut carry = u128::from(subtract);
        for (p, &q) in x.as_flattened_mut().iter_mut().zip(y.as_flattened()) {
            let t = u128::from(*p) + u128::from(if subtract { !q } else { q }) + carry;
            *p = t as u64;
            carry = t >> 64;
        }
        Self::cut(negative, a.exponent + 1, x, lost, a.error + b.error)
    }
}

impl<const N: usize> Neg for Mp<N> {
    type Output = Self;

    fn neg(self) -> Self {
        Self {
            negative: !self.negative,
            ..self
        }
    }
}

impl<const N: usize> Sub for Mp<N> {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        self + -rhs
    }
}

impl<const N: usize> Mul for Mp<N> {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        let mut wide = [[0; N]; 2];
        let out = wide.as_flattened_mut();
        for (i, &a) in self.words.iter().enumerate() {
            let mut carry = 0;
            for (j, &b) in rhs.words.iter().enumerate() {
                let t = u128::from(a) * u128::from(b) + u128::from(out[i + j]) + carry;
                out[i + j] = t as u64;
                carry = t >> 64;
            }
            out[i + N] = carry as u64;
        }
        let error = self.error * rhs.magnitude() + self.magnitude() * rhs.error;
        Self::cut(
            self.negative != rhs.negative,
            self.exponent + rhs.exponent,
            wide,
            false,
            error,
        )
    }
}

impl<const N: usize> Div for Mp<N> {
    type Output = Self;

    fn div(self, rhs: Self) -> Self {
        let (a, b) = (self.center(), rhs.center());
        let room = b.approx().abs() * (1.0 - 1.0e-12) - rhs.error;
        if room <= 0.0 {
            return Self::zero().widen(f64::INFINITY);
        }
        let mut inverse = Self::from_f64(1.0 / b.approx());
        for _ in 0..Self::newton_steps() {
            inverse = (inverse + inverse * (Self::one() - b * inverse)).center();
        }
        let q = (a * inverse).center();
        let short = q.shortened();
        let q = Self::exact_or(q, short, short * b - a);
        q.widen((self.error + q.magnitude() * rhs.error) / room)
    }
}

impl<const N: usize> Real for Mp<N> {
    // The 384 bits hold exact products and cancelling sums. Functions stop at
    // 2^-150, which one step from a double reaches and which decides a rounding
    // unless the value is zero or a midpoint.
    const EPS: f64 = if N == WIDEST {
        f64::MIN_POSITIVE
    } else {
        f64::from_bits((1023 - 150) << 52)
    };
    const NEWTON_EPS: f64 = if N == WIDEST {
        f64::MIN_POSITIVE
    } else {
        f64::from_bits((1023 - 140) << 52)
    };
    // 2^-12 and q^6 6 / 15! < 2^-181, or 2^-32 and q^15 6 / 33! < 2^-1079.
    const SERIES: (f64, u32) = if N == WIDEST {
        (1.0 / 4_294_967_296.0, 14)
    } else {
        (1.0 / 4096.0, 5)
    };

    fn from_f64(x: f64) -> Self {
        let (fraction, exponent) = libm::frexp(x.abs());
        let mut words = [0; N];
        words[N - 1] = (fraction * 18_446_744_073_709_551_616.0) as u64;
        Self {
            negative: x < 0.0,
            exponent,
            words,
            error: 0.0,
        }
    }

    fn pi() -> Self {
        let mut words = [0; N];
        words.copy_from_slice(&PI_WORDS[PI_WORDS.len() - N..]);
        Self {
            negative: false,
            exponent: 2,
            words,
            error: power_of_two(2 - 64 * N as i32),
        }
    }

    fn approx(self) -> f64 {
        self.nearest()
    }

    fn error(self) -> f64 {
        self.error
    }

    fn widen(self, error: f64) -> Self {
        Self {
            error: self.error + error,
            ..self
        }
    }

    fn center(self) -> Self {
        Self { error: 0.0, ..self }
    }

    fn scale(self, power_of_two: f64) -> Self {
        Self {
            exponent: self.exponent + libm::ilogb(power_of_two),
            error: self.error * power_of_two,
            ..self
        }
    }

    fn div_int(self, n: u32) -> Self {
        let mut wide = [[0; N], self.words];
        let mut rest = 0u128;
        for w in wide.as_flattened_mut().iter_mut().rev() {
            let t = rest << 64 | u128::from(*w);
            *w = (t / u128::from(n)) as u64;
            rest = t % u128::from(n);
        }
        let error = self.error / f64::from(n);
        Self::cut(self.negative, self.exponent, wide, rest != 0, error)
    }

    fn sqrt(self) -> Self {
        if self.is_zero() {
            return Self::zero();
        }
        if self.approx() * (1.0 - 1.0e-12) <= self.error {
            return Self::zero().widen(f64::INFINITY);
        }
        let x = self.center();
        // y approaches 1 / sqrt(x).
        let mut y = Self::from_f64(1.0 / x.approx().sqrt());
        for _ in 0..Self::newton_steps() {
            y = (y + (y * (Self::one() - x * y * y)).half()).center();
        }
        let s = (x * y).center();
        let short = s.shortened();
        let s = Self::exact_or(s, short, short * short - x);
        s.widen(self.error * y.approx() * (1.0 + 1.0e-12))
    }

    fn sign(self) -> Result<Ordering, Undecided> {
        if self.approx().abs() > 2.0 * self.error {
            Ok(self.approx().total_cmp(&0.0))
        } else if !self.error.is_finite() {
            Err(Undecided)
        } else if N == WIDEST || (self.has_no_words() && self.error == 0.0) {
            Ok(Ordering::Equal)
        } else {
            Err(Undecided)
        }
    }

    fn round(self) -> Result<f64, Undecided> {
        if !self.error.is_finite() {
            return Err(Undecided);
        }
        let center = self.center();
        let e = Self::from_f64(2.0 * self.error);
        let (low, high) = ((center - e).nearest(), (center + e).nearest());
        if low == high {
            return Ok(low + 0.0);
        }
        if N != WIDEST {
            return Err(Undecided);
        }
        // Zero, or a midpoint of two doubles, lies within the bound, and no number
        // of digits tells an inexact value from it. The value is taken for that
        // point, so a midpoint goes to the even last bit. Short inputs make exact
        // midpoints often, as 1 - r v^2 / mu at an apsis. The bound is below
        // 2^-900 of results near 1 and below 2^-600 of the smallest results. The
        // closest results known that are not midpoints, those of components near
        // 1e-20, stay farther away than that.
        if self.sign()? == Ordering::Equal {
            Ok(0.0)
        } else if low.to_bits() & 1 == 0 {
            Ok(low)
        } else {
            Ok(high)
        }
    }
}

/// The first 1344 bits of `pi / 4`, least significant word first.
const PI_WORDS: [u64; WIDEST + 1] = [
    0x670c_354e_4abc_9804,
    0x9ed5_2907_7096_966d,
    0x1c62_f356_2085_52bb,
    0x8365_5d23_dca3_ad96,
    0x6916_3fa8_fd24_cf5f,
    0x98da_4836_1c55_d39a,
    0xc200_7cb8_a163_bf05,
    0x4928_6651_ece4_5b3d,
    0xae9f_2411_7c4b_1fe6,
    0xee38_6bfb_5a89_9fa5,
    0x0bff_5cb6_f406_b7ed,
    0xf44c_42e9_a637_ed6b,
    0xe485_b576_625e_7ec6,
    0x4fe1_356d_6d51_c245,
    0x302b_0a6d_f25f_1437,
    0xef95_19b3_cd3a_431b,
    0x514a_0879_8e34_04dd,
    0x020b_bea6_3b13_9b22,
    0x2902_4e08_8a67_cc74,
    0xc4c6_628b_80dc_1cd1,
    0xc90f_daa2_2168_c234,
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic values with random mantissas and exponents.
    struct Values(u64);

    impl Values {
        fn unit(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 * U
        }

        /// A value of either sign with a magnitude in `2^low..2^high`.
        fn wide(&mut self, low: i32, high: i32) -> f64 {
            let exponent = low + (self.unit() * f64::from(high - low)) as i32;
            let sign = if self.unit() < 0.5 { -1.0 } else { 1.0 };
            sign * libm::scalbn(1.0 + self.unit(), exponent)
        }

        /// A double-word number with an error bound, and an exact number inside
        /// the bound.
        fn pair(&mut self, low: i32, high: i32) -> (Dd, Mp<6>) {
            let hi = self.wide(low, high);
            let lo = hi * (self.unit() - 0.5) * 2.0 * U;
            let error = if self.unit() < 0.3 {
                0.0
            } else {
                hi.abs() * libm::scalbn(1.0, -60 - (self.unit() * 50.0) as i32)
            };
            let inside = error * (2.0 * self.unit() - 1.0);
            let sum = Mp::from_f64(hi) + Mp::from_f64(lo) + Mp::from_f64(inside);
            (Dd::sum(hi, lo, error), sum)
        }
    }

    /// The enclosure of `x` holds `exact`, up to the error bound of `exact`.
    fn assert_holds(what: &str, x: impl Into<Dd>, exact: Mp<6>) {
        let x = x.into();
        let difference = exact.center() - Mp::from_f64(x.hi) - Mp::from_f64(x.lo);
        assert!(
            difference.approx().abs() <= 1.001 * x.error + exact.error,
            "{what}: {x:?} is {:e} away",
            difference.approx()
        );
    }

    impl From<Quick> for Dd {
        fn from(Quick { hi, lo, error }: Quick) -> Self {
            Self { hi, lo, error }
        }
    }

    /// The enclosure of `x` holds `exact`, and `x` has the properties that the
    /// error bounds of [`Quick`] rest on.
    fn assert_quick(what: &str, x: Quick, exact: Mp<6>) {
        assert_holds(what, x, exact);
        let floor = QUICK_FLOOR * x.hi.abs() * (1.0 - 1.0e-9);
        assert!(x.error >= floor, "{what}: {x:?}");
        assert!(x.lo.abs() <= QUICK_LOW * x.hi.abs(), "{what}: {x:?}");
    }

    impl Values {
        /// As [`Values::pair`], with a low word of up to `low_units` `U`.
        fn quick_pair(&mut self, low: i32, high: i32, low_units: f64) -> (Quick, Mp<6>) {
            let hi = self.wide(low, high);
            let lo = hi * (self.unit() - 0.5) * 2.0 * U * low_units;
            let mut error = QUICK_FLOOR * hi.abs();
            if self.unit() < 0.7 {
                error *= libm::scalbn(1.0, (self.unit() * 50.0) as i32);
            }
            // Often at the end of the enclosure.
            let inside = error * (4.0 * self.unit() - 2.0).clamp(-1.0, 1.0);
            let sum = Mp::from_f64(hi) + Mp::from_f64(lo) + Mp::from_f64(inside);
            (Quick::new(hi, lo, error), sum)
        }
    }

    #[test]
    fn quick_error_bounds_hold() {
        let mut values = Values(0x0123_4567_89ab_cdef);
        for _ in 0..40_000 {
            let (a, a_mp) = values.quick_pair(-40, 40, 15.0);
            let (b, b_mp) = values.quick_pair(-40, 40, 7.0);
            assert_quick("sum", a + b, a_mp + b_mp);
            assert_quick("difference", a - b, a_mp - b_mp);
            assert_quick("product", a * b, a_mp * b_mp);
            assert_quick("quotient", a / b, a_mp / b_mp);
            assert_quick("times", a.times(b.hi), a_mp.times(b.hi));
            assert_quick("cancelling", b.times(1.0 + 1.0e-13) - b, {
                b_mp.times(1.0 + 1.0e-13) - b_mp
            });
            assert_quick("exact product", Quick::product(a.hi, b.hi), {
                Mp::product(a.hi, b.hi)
            });
            if a.hi > 0.0 {
                assert_quick("root", a.sqrt(), a_mp.sqrt());
            } else {
                assert_eq!(a.sqrt().error, f64::INFINITY);
            }
            let (x, y, z) = (a.hi, b.hi, values.wide(-4, 4));
            let sum3 = Quick::sum3(x, y, z);
            assert_holds("sum3", sum3, Mp::sum3(x, y, z));
            if sum3.error > 0.0 {
                assert_quick("inexact sum3", sum3, Mp::sum3(x, y, z));
            }
            let center = Mp::from_f64(a.hi) + Mp::from_f64(a.lo);
            assert_quick("center", a.center(), center);
            // Ratios of every size, and those next to a tabulated tangent or halfway
            // between two.
            let ratio = match values.unit() {
                u if u < 0.3 => (u * 1_700.0).floor() / 256.0 + values.wide(-60, -8),
                _ => values.wide(-12, 12),
            };
            let (n, n_mp) = (b.times(ratio), b_mp.times(ratio));
            for (y, x, y_mp, x_mp) in [(a, b, a_mp, b_mp), (n, b, n_mp, b_mp)] {
                assert_quick("atan2", Quick::atan2(y, x), Mp::atan2(y_mp, x_mp));
            }
        }
    }

    #[test]
    fn quick_angle_functions_hold() {
        let mut values = Values(0xfeed_f00d_dead_beef);
        for i in 0..40_000 {
            let (mut a, mut a_mp) = values.quick_pair(-30, 4, 15.0);
            if i % 2 == 0 {
                // Close to a tabulated angle or halfway between two, up to the
                // largest angles.
                let limit = if i % 4 == 0 { 2.0e3 } else { 1.6e11 };
                let k = (values.unit() * limit).floor() - 0.5 * limit;
                let near = k * (0.5 * STEP[0]) + values.wide(-60, -20);
                (a, a_mp) = (Quick::from_f64(near), Mp::from_f64(near));
            }
            let ((s, c), (s_mp, c_mp)) = (a.sin_cos(), a_mp.sin_cos());
            assert_quick("sine", s, s_mp);
            assert_quick("cosine", c, c_mp);
            assert_quick("centered", a.centered(), {
                a_mp.minus_quarter_turns(4.0 * nearest_integer(a.hi / TAU))
            });
            if a.hi.abs() < 4.0 {
                let (s, c) = Quick::sin_cos_f64(a.hi);
                let (s_want, c_want) = libm::sincos(a.hi);
                assert!((s - s_want).abs() < 1.0e-15 && (c - c_want).abs() < 1.0e-15);
            }
            // From a number close by, with and without the full computation.
            let x0 = Quick::from_f64(a.hi * (1.0 + values.wide(-52, -16)));
            let (s, c) = a.sin_cos_near(x0, x0.sin_cos());
            assert_quick("moved sine", s, s_mp);
            assert_quick("moved cosine", c, c_mp);
            if a.hi.abs() < 30.0 {
                // The series takes sums.
                let a = Quick::sum(a.hi, a.lo, a.error);
                for hyperbolic in [false, true] {
                    let ((s, u, d), (s_mp, u_mp, d_mp)) =
                        (a.series(hyperbolic), a_mp.series(hyperbolic));
                    assert_quick("series sine", s, s_mp);
                    assert_quick("series versine", u, u_mp);
                    assert_quick("series difference", d, d_mp);
                }
                assert_quick("asinh", a.asinh(), a_mp.asinh());
            }
        }
    }

    /// The largest distance from the exact value over a claimed bound.
    struct Largest(&'static str, f64);

    impl Largest {
        fn take(&mut self, x: Quick, exact: Mp<6>, claim: f64) {
            let difference = exact.center() - Mp::from_f64(x.hi) - Mp::from_f64(x.lo);
            let ratio = difference.approx().abs() / claim;
            assert!(ratio <= 1.0, "{}: {ratio} for {x:?}", self.0);
            self.1 = self.1.max(ratio);
        }

        /// The inputs come close enough to the bound for a test of its size.
        fn assert_reaches(&self, ratio: f64) {
            assert!(self.1 > ratio, "{}: at most {}", self.0, self.1);
        }
    }

    impl Values {
        /// An exact operand with a low word of up to `low_units` `U`, often of that
        /// size.
        fn exact_quick(&mut self, low_units: f64) -> (Quick, Mp<6>) {
            let hi = self.wide(-3, 3);
            let part = (4.0 * self.unit() - 2.0).clamp(-1.0, 1.0);
            let lo = hi * part * U * low_units;
            let x = Quick { hi, lo, error: 0.0 };
            (x, Mp::from_f64(hi) + Mp::from_f64(lo))
        }
    }

    /// Angles with a close one before them from which Taylor's formula has the largest
    /// errors of a search, with fused and with split products.
    const NEAR: [(f64, f64); 2] = [
        (-0.14617464341344036, -0.1461747742273145),
        (-2.8462708996982635, -2.846270646167051),
    ];

    /// Exact operands, so that the distances are the rounding errors alone.
    #[test]
    fn quick_rounding_errors_stay_below_their_terms() {
        let unit = |exponent: i32| libm::scalbn(1.0, exponent);
        let mut values = Values(0x1357_9246_80ab_cdef);
        let mut sum = Largest("sum", 0.0);
        let mut product = Largest("product", 0.0);
        let mut quotient = Largest("quotient", 0.0);
        let mut times = Largest("times", 0.0);
        let mut root = Largest("root", 0.0);
        let mut turned = Largest("quarter turns", 0.0);
        let mut angle = Largest("sine and cosine", 0.0);
        let mut near = Largest("sine and cosine from close by", 0.0);
        let mut atan = Largest("atan2", 0.0);
        for i in 0..30_000 {
            let number = |hi: f64, lo: f64| {
                let x = Quick { hi, lo, error: 0.0 };
                (x, Mp::from_f64(hi) + Mp::from_f64(lo))
            };
            let (a, a_mp) = values.exact_quick(63.0);
            let (b, b_mp) = values.exact_quick(63.0);
            let c = a * b;
            product.take(c, a_mp * b_mp, 1.15 * unit(-94) * c.hi.abs());
            let c = a.times(b.hi);
            times.take(c, a_mp.times(b.hi), unit(-98) * c.hi.abs());

            let (a, a_mp) = values.exact_quick(117.0);
            let (b, b_mp) = values.exact_quick(8.0);
            let c = a / b;
            quotient.take(c, a_mp / b_mp, unit(-95) * c.hi.abs());
            if a.hi > 0.0 {
                let c = a.sqrt();
                root.take(c, a_mp.sqrt(), 1.3 * unit(-95) * c.hi);
            }

            // Terms that cancel down to their low words.
            let (mut b, mut b_mp) = values.exact_quick(128.0);
            if i % 2 == 0 {
                let hi = -a.hi * (1.0 + values.wide(-55, -1));
                (b, b_mp) = number(hi, hi * values.wide(-60, -46));
            }
            sum.take(a + b, a_mp + b_mp, unit(-96) * (a.hi.abs() + b.hi.abs()));

            // Next to quarter turns, and to the middle between two tabulated angles.
            let k = f64::copysign((values.unit() * 300.0).ceil(), values.unit() - 0.5);
            let next = |values: &mut Values, x: f64| {
                let hi = x * (1.0 + values.wide(-50, -10));
                number(hi, hi * QUICK_LOW * (2.0 * values.unit() - 1.0))
            };
            let (x, x_mp) = next(&mut values, k * QUARTER_TURN[0]);
            let c = x.minus_quarter_turns(k);
            turned.take(c, x_mp.minus_quarter_turns(k), unit(-96) * x.hi.abs());
            let (x, x_mp) = next(&mut values, (k + 0.5) * STEP[0]);
            let ((s, c), (s_mp, c_mp)) = (x.sin_cos(), x_mp.sin_cos());
            angle.take(s, s_mp, s.error);
            angle.take(c, c_mp, c.error);

            // Up to and beyond the largest change that Taylor's formula takes.
            let x0 = values.unit() * 6.4 - 3.2;
            let (s, c) = Mp::<6>::from_f64(x0).sin_cos();
            let limit = s.approx().abs().min(c.approx().abs());
            let size = 9.0e-7 * libm::scalbn(1.0, 4 - (i % 6));
            let x = x0 + limit * size * (0.9 + 0.2 * values.unit());
            let (x, x0) = NEAR.get(i as usize).copied().unwrap_or((x, x0));
            let (s, c) = Mp::<6>::from_f64(x0).sin_cos();
            let limit = s.approx().abs().min(c.approx().abs());
            let nearest = |x: Mp<6>| {
                let Dd { hi, lo, .. } = x.to_dd();
                number(hi, lo).0
            };
            let (start, end) = (number(x0, 0.0).0, number(x, 0.0).0);
            let (s, c) = end.sin_cos_near(start, (nearest(s), nearest(c)));
            let (s_mp, c_mp) = Mp::from_f64(x).sin_cos();
            let largest = if (x - x0).abs() < 8.9e-7 * limit {
                &mut near
            } else {
                &mut angle
            };
            largest.take(s, s_mp, s.error);
            largest.take(c, c_mp, c.error);

            // Tangents next to the middle between two tabulated ones, more often the
            // small ones, whose series has the largest part in the angle.
            let j = if i % 2 == 0 {
                0.0
            } else {
                (values.unit() * 128.0).floor()
            };
            let ratio = (j + 0.5 + values.wide(-40, -5)) / STEPS;
            let (d, d_mp) = values.exact_quick(128.0);
            let hi = d.hi * ratio;
            let (n, n_mp) = number(hi, hi * QUICK_LOW * (2.0 * values.unit() - 1.0));
            for (y, x, y_mp, x_mp) in [(n, d, n_mp, d_mp), (d, n, d_mp, n_mp)] {
                let c = Quick::atan2(y, x);
                atan.take(c, Mp::atan2(y_mp, x_mp), c.error);
            }
        }
        for (largest, ratio) in [
            (sum, 0.1),
            (product, 0.4),
            (quotient, 0.4),
            (times, 0.15),
            (root, 0.3),
            (turned, 0.08),
            (angle, 0.5),
            (near, 0.26),
            (atan, 0.25),
        ] {
            largest.assert_reaches(ratio);
        }
    }

    /// The part of the series of `6 (x - sin(x)) / x^3` and `2 (1 - cos(x)) / x^2`
    /// after the terms that [`Real::series`] takes is below `EPS`.
    #[test]
    fn series_have_enough_terms() {
        fn check<R: Real>() {
            let (limit, terms) = R::SERIES;
            let q2 = Mp::<6>::product(limit, limit);
            for first in [2, 3] {
                // The sum of the terms after the last one, as they are left out.
                let (mut term, mut rest) = (Mp::<6>::one(), Mp::zero());
                for i in 1..=terms + 8 {
                    term = (term * q2).div_int((2 * i + first - 1) * (2 * i + first));
                    if i > terms {
                        rest = rest + term;
                    }
                }
                let rest = rest.approx();
                assert!(rest <= R::EPS && rest > 1.0e-3 * R::EPS, "{rest:e}");
            }
        }
        check::<Dd>();
        check::<Quick>();
    }

    /// Numbers whose enclosure ends next to a midpoint between two doubles, or next
    /// to zero, on either side.
    #[test]
    fn quick_rounds_and_compares_only_what_the_whole_enclosure_allows() {
        // All of the bound but for its own rounding error.
        let factor = 1.004 * (1.0 - 1.0e-15);
        let mut values = Values(0x0bad_cafe_1234_5678);
        let (mut decided, mut open) = ([0, 0], [0, 0]);
        for i in 0..100_000 {
            let ends = |x: Quick| {
                let center = Mp::<6>::from_f64(x.hi) + Mp::from_f64(x.lo);
                let error = Mp::product(factor, x.error);
                (center - error, center + error)
            };
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            let hi = 1.0 + 2.0 * U * (values.unit() * 1.0e15).floor();
            // The low word is `error` times about 1.004 away from half a unit.
            let error = U * libm::scalbn(1.0 + values.unit(), -2 - (values.unit() * 24.0) as i32);
            let part = match i % 3 {
                0 => 2.0 * values.unit(),
                1 => 1.004 + values.wide(-30, -10),
                _ => 1.004 + values.wide(-52, -28),
            };
            let lo = U - part * error;
            let x = Quick {
                hi: sign * hi,
                lo: sign * lo,
                error,
            };
            let (low, high) = ends(x);
            let same = low.nearest() == high.nearest();
            if let Ok(rounded) = x.round() {
                assert!(same && rounded == low.nearest(), "{x:?}");
                decided[0] += 1;
            } else {
                open[0] += 1;
            }

            let lo = -sign * hi * QUICK_LOW * values.unit();
            let part = match i % 3 {
                0 => 2.0 * values.unit(),
                1 => 1.004 + values.wide(-20, -9),
                _ => 1.004 + values.wide(-50, -42),
            };
            let x = Quick {
                hi: sign * hi,
                lo,
                error: hi / part,
            };
            let (low, high) = ends(x);
            let same = !low.negative && low.approx() > 0.0 || high.negative;
            if let Ok(ordering) = x.sign() {
                assert!(same, "{x:?}");
                assert_eq!(ordering.is_lt(), x.hi < 0.0);
                decided[1] += 1;
            } else {
                open[1] += 1;
            }
        }
        for n in decided.into_iter().chain(open) {
            assert!(n > 10_000, "{decided:?} {open:?}");
        }
    }

    /// An ordinate whose sign is open leaves the angle open next to `pi`, where the
    /// two signs are a turn apart, as in [`Dd`].
    #[test]
    fn quick_atan2_needs_the_sign_of_the_ordinate() {
        let q = Quick::from_f64;
        for y in [0.0, 1.0e-25, -1.0e-25, 1.0e-18, -1.0e-18] {
            for x in [-1.0, 1.0] {
                let angle = Quick::atan2(q(y).widen(1.001 * y.abs() + 1.0e-24), q(x));
                assert_eq!(angle.error, f64::INFINITY, "{y:e} {x}");
                assert_eq!(angle.round(), Err(Undecided));
            }
        }
        // A decided one gives the angle of its side.
        for y in [1.0e-18, -1.0e-18] {
            let angle = Quick::atan2(q(y).widen(0.9 * y.abs()), q(-1.0));
            assert_eq!(angle.round(), Ok(core::f64::consts::PI.copysign(y)));
        }
    }

    /// Terms of the bound that only a few operations need.
    #[test]
    fn quick_keeps_the_rare_terms_of_its_bound() {
        let q = Quick::from_f64;
        // The two words of pi / 2 are off by the third.
        for k in [-4.0, -2.0, -1.0, 1.0, 2.0, 4.0] {
            let exact = Mp::pi().half() * Mp::from_f64(k);
            assert_quick("quarter turns", Quick::quarters(k), exact);
        }
        for y in [1.0e-20, 1.0e-10, 0.1] {
            assert_quick("pi - y", Quick::pi() - q(y), Mp::pi() - Mp::from_f64(y));
        }
        // Both factors at the ends of wide enclosures.
        let wide = q(1.0).widen(0.5);
        assert_quick("wide product", wide * wide, Mp::from_f64(2.25));
        // The turns taken from an exact sum of this size leave an error above the
        // last bit of the result.
        assert_eq!(Quick::sum3(1.0e9, 0.0, 0.0).error, 0.0);
        assert_eq!(Quick::sum3(1.0e9, 0.0, 0.0).round_turn(), Err(Undecided));
    }

    #[test]
    fn quick_decides_only_what_its_bound_shows() {
        let q = Quick::from_f64;
        // Exact sums of three doubles are rounded as they are, midpoints to even.
        assert_eq!(Quick::sum3(1.0, U, 0.0).round_turn(), Ok(1.0));
        assert_eq!(Quick::sum3(1.0, 2.0 * U, U).round_turn(), Ok(1.0 + 4.0 * U));
        assert_eq!((q(1.0) + q(U)).round(), Err(Undecided));
        // The sign of an exact zero, and of a difference that may be zero.
        assert_eq!((q(0.0) * q(3.0)).sign(), Ok(Ordering::Equal));
        assert_eq!((q(3.0) - q(3.0)).sign(), Err(Undecided));
        // Zero ordinates, of either sign, as in the wider arithmetic.
        for y in [0.0, -0.0] {
            for x in [-2.0, 0.0, 2.0] {
                let (quick, wide) = (
                    Quick::atan2(q(y), q(x)),
                    Dd::atan2(Dd::from_f64(y), Dd::from_f64(x)),
                );
                assert_eq!(
                    quick.round().map(f64::to_bits),
                    wide.round().map(f64::to_bits)
                );
            }
            let open = Quick::atan2(q(y), q(3.0) - q(3.0));
            assert_eq!(open.round(), Err(Undecided));
        }
        assert_eq!(
            Quick::atan2(q(1.0) - q(1.0), q(0.0)).round(),
            Err(Undecided)
        );
        // Operands without a digit leave no bound.
        let open = q(1.0).widen(1.0e-5);
        for x in [q(1.0) / open, open.sqrt(), Quick::atan2(open, q(1.0))] {
            assert_eq!(x.error, f64::INFINITY);
        }
        // One turn is undecided, and angles beyond it are reduced.
        let turn = Quick::pi().double();
        assert_eq!(turn.round_turn(), Err(Undecided));
        for (angle, want) in [
            (-turn - q(1.0e-16), 0.0),
            (-turn + q(1.0e-3), 1.0e-3),
            (q(-1.0e-20), 0.0),
            (q(-0.0), 0.0),
            (turn.times(5.0) + q(2.0), 2.0),
        ] {
            assert_eq!(angle.round_turn().map(f64::to_bits), Ok(f64::to_bits(want)));
        }
    }

    #[test]
    fn double_word_error_bounds_hold() {
        let mut values = Values(0x9e37_79b9_7f4a_7c15);
        for _ in 0..20_000 {
            let (a, a_mp) = values.pair(-40, 40);
            let (b, b_mp) = values.pair(-40, 40);
            assert_holds("sum", a + b, a_mp + b_mp);
            assert_holds("difference", a - b, a_mp - b_mp);
            assert_holds("product", a * b, a_mp * b_mp);
            assert_holds("quotient", a / b, a_mp / b_mp);
            let near = b.times(1.0 + 1.0e-13);
            assert_holds("cancelling", near - b, b_mp.times(1.0 + 1.0e-13) - b_mp);
            if a.hi > 0.0 {
                assert_holds("root", a.sqrt(), a_mp.sqrt());
            }
            assert_holds("times", a.times(b.hi), a_mp.times(b.hi));
            let (x, y, z) = (a.hi, b.hi, values.wide(-4, 4));
            assert_holds("sum3", Dd::sum3(x, y, z), Mp::sum3(x, y, z));
            assert_holds("atan2", Dd::atan2(a, b), Mp::atan2(a_mp, b_mp));
        }
    }

    #[test]
    fn double_word_angle_functions_hold() {
        let mut values = Values(0x2545_f491_4f6c_dd1d);
        for i in 0..20_000 {
            let (mut a, mut a_mp) = values.pair(-30, 4);
            if i % 4 == 0 {
                // Close to a multiple of pi / 2, up to the largest angles.
                let k = (values.unit() * 6.0e8).floor();
                let near = k * core::f64::consts::FRAC_PI_2 + values.wide(-60, -20);
                (a, a_mp) = (Dd::from_f64(near), Mp::from_f64(near));
            }
            let k = nearest_integer(a.hi * FRAC_2_PI);
            assert_holds(
                "turned",
                a.minus_quarter_turns(k),
                a_mp.minus_quarter_turns(k),
            );
            let ((s, c), (s_mp, c_mp)) = (a.sin_cos(), a_mp.sin_cos());
            assert_holds("sine", s, s_mp);
            assert_holds("cosine", c, c_mp);
            // The bound is tight enough to decide nearly every rounding.
            if a.error == 0.0 {
                assert!(s.error <= s.hi.abs() * libm::scalbn(1.0, -66), "{s:?}");
                assert!(c.error <= c.hi.abs() * libm::scalbn(1.0, -66), "{c:?}");
            }
            if a.hi.abs() < 30.0 {
                for hyperbolic in [false, true] {
                    let ((s, u, d), (s_mp, u_mp, d_mp)) =
                        (a.series(hyperbolic), a_mp.series(hyperbolic));
                    assert_holds("series sine", s, s_mp);
                    assert_holds("series versine", u, u_mp);
                    assert_holds("series difference", d, d_mp);
                }
                assert_holds("asinh", a.asinh(), a_mp.asinh());
            }
        }
    }

    #[test]
    fn multi_word_error_bounds_hold() {
        fn assert_same(what: &str, a: Mp<6>, b: Mp<WIDEST>) {
            let mut wide = Mp::<WIDEST> {
                negative: a.negative,
                exponent: a.exponent,
                words: [0; WIDEST],
                error: 0.0,
            };
            wide.words[WIDEST - 6..].copy_from_slice(&a.words);
            let difference = (wide - b).approx().abs();
            assert!(difference <= 1.001 * (a.error + b.error), "{what}");
            assert!(a.error <= a.approx().abs() * 1.0e-36, "{what}: {a:?}");
        }
        fn check<const N: usize>(x: f64, y: f64) -> [Mp<N>; 11] {
            let (a, b) = (Mp::from_f64(x), Mp::from_f64(y));
            let (s, c) = a.sin_cos();
            let (sh, u, d) = a.series(true);
            [
                a + b,
                a / b - b,
                a * (b / a) * a,
                (a * a + b * b).sqrt(),
                Mp::atan2(a, b),
                s,
                c,
                sh,
                u,
                d,
                a.asinh(),
            ]
        }
        let mut values = Values(0x1234_5678_9abc_def1);
        for _ in 0..200 {
            let (x, y) = (values.wide(-20, 5), values.wide(-20, 5));
            let (a, b) = (check::<6>(x, y), check::<WIDEST>(x, y));
            for (i, (a, b)) in a.into_iter().zip(b).enumerate() {
                assert_same(&format!("{i} at ({x:e}, {y:e})"), a, b);
            }
        }
    }

    #[test]
    fn exact_operations_have_no_error() {
        type Wide = Mp<6>;
        let f = Wide::from_f64;
        for (x, value) in [
            (f(3.0) / f(8.0), 0.375),
            (f(21.0) / f(7.0), 3.0),
            (f(2.25).sqrt(), 1.5),
            (f(1.0e16) + f(1.0) - f(1.0e16), 1.0),
            (f(1.0e-30) * f(1.0e30) - f(1.0e30) * f(1.0e-30), 0.0),
        ] {
            assert_eq!((x.approx(), x.error), (value, 0.0));
        }
        assert!((f(1.0) / f(3.0)).error > 0.0);
        assert!(f(2.0).sqrt().error > 0.0);
    }

    #[test]
    fn split_product_is_exact() {
        let mut values = Values(0xdead_beef_cafe_f00d);
        for _ in 0..20_000 {
            let (a, b) = (values.wide(-200, 200), values.wide(-200, 200));
            let p = a * b;
            assert_eq!(split_product_error(a, b, p), libm::fma(a, b, -p));
            assert_eq!(two_prod(a, b), (p, libm::fma(a, b, -p)));
        }
    }

    #[test]
    fn midpoints_round_to_even() {
        // 1 + 2^-53 and 1 + 3 2^-53 lie halfway between two doubles.
        let tie = Dd::sum3(1.0, U, 0.0);
        assert_eq!(tie.round(), Ok(1.0));
        assert_eq!(Dd::sum3(1.0, 2.0 * U, U).round(), Ok(1.0 + 4.0 * U));
        assert_eq!(tie.widen(1.0e-40).round(), Err(Undecided));
        let tie = Mp::<6>::from_f64(1.0) + Mp::from_f64(U);
        assert_eq!(tie.round(), Ok(1.0));
        assert_eq!(tie.widen(1.0e-90).round(), Err(Undecided));
        assert_eq!((tie + Mp::from_f64(1.0e-80)).round(), Ok(1.0 + 2.0 * U));
        assert_eq!((-tie).round(), Ok(-1.0));
    }

    #[test]
    fn inexact_midpoints_round_to_even_at_the_widest() {
        fn check(x: f64, half_unit: f64, want: f64) {
            for error in [0.0, 1.0e-290, -1.0e-290] {
                let near = Mp::<WIDEST>::from_f64(error);
                let value = Mp::from_f64(x) + Mp::from_f64(half_unit) + near;
                assert_eq!(value.widen(1.0e-289).round(), Ok(want));
                assert_eq!((-value).widen(1.0e-289).round(), Ok(-want));
                // Farther from the midpoint than the bound, the side decides.
                if error != 0.0 {
                    let side = if error > 0.0 { 2.0 * half_unit } else { 0.0 };
                    assert_eq!(value.widen(1.0e-295).round(), Ok(x + side));
                }
            }
        }
        check(1.0, U, 1.0);
        check(1.0 + 2.0 * U, U, 1.0 + 4.0 * U);
        // A double within the bound is returned, and zero as a positive zero.
        for x in [1.5, 0.0] {
            for error in [1.0e-290, -1.0e-290] {
                let value = Mp::<WIDEST>::from_f64(x) + Mp::from_f64(error);
                let rounded = value.widen(1.0e-289).round().map(f64::to_bits);
                assert_eq!(rounded, Ok(x.to_bits()));
            }
        }
        // An unbounded error decides nothing.
        let open = Mp::<WIDEST>::from_f64(1.5).widen(f64::INFINITY);
        assert_eq!(
            (open.round(), open.sign()),
            (Err(Undecided), Err(Undecided))
        );
        let open = Mp::<6>::from_f64(1.5).widen(f64::INFINITY);
        assert_eq!(
            (open.round(), open.sign()),
            (Err(Undecided), Err(Undecided))
        );
    }

    #[test]
    fn turns_are_removed_before_rounding() {
        let turn = Dd::pi().double();
        for (angle, want) in [
            (-turn - Dd::from_f64(1.0e-16), 0.0),
            (-turn + Dd::from_f64(1.0e-3), 1.0e-3),
            (Dd::from_f64(-1.0e-20), 0.0),
            (Dd::from_f64(-0.0), 0.0),
            (turn.times(5.0) + Dd::from_f64(2.0), 2.0),
            (-turn.times(5.0) + Dd::from_f64(2.0), 2.0),
        ] {
            assert_eq!(angle.round_turn().map(f64::to_bits), Ok(f64::to_bits(want)));
        }
        // Exactly one turn cannot be told from zero in double-word arithmetic.
        assert_eq!(turn.round_turn(), Err(Undecided));
    }
}
