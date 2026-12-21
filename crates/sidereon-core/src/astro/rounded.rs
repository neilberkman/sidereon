//! Correctly rounded evaluation of real formulas.
//!
//! A formula is written once, generic over [`Real`], a number that carries a
//! bound of its own error. The [`rounded!`] macro evaluates it in double-word
//! arithmetic ([`Dd`]) first. When the bound leaves two doubles possible for a
//! result, or the sign of a compared number open, it evaluates the formula
//! again with 384 and then 1280 bits ([`Mp`]). Every result is therefore the
//! double nearest to the exact value of the formula, ties to even.
//!
//! Magnitudes stay between `1e-300` and `1e300`: the callers check their inputs
//! against the range documented in [`crate::astro::anomaly`].

use core::cmp::Ordering;
use core::f64::consts::{FRAC_2_PI, TAU};
use core::ops::{Add, Div, Mul, Neg, Sub};
use std::sync::LazyLock;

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

/// `f::<R>(args)` in double-word arithmetic, repeated with more digits while the
/// result is [`Halt::Undecided`].
macro_rules! rounded {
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
pub(crate) use rounded;

/// Keeps the rarely needed evaluations out of the callers' code.
#[cold]
#[inline(never)]
pub(crate) fn more_digits<T>(f: impl FnOnce() -> T) -> T {
    f()
}

/// A real number known to within an error bound that every operation carries on.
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
    fn product(a: f64, b: f64) -> Self {
        Self::from_f64(a) * Self::from_f64(b)
    }

    /// Product with a double.
    fn times(self, x: f64) -> Self {
        self * Self::from_f64(x)
    }

    /// `a + b + c`, exactly when the sum has few enough digits.
    fn sum3(a: f64, b: f64, c: f64) -> Self {
        Self::from_f64(a) + Self::from_f64(b) + Self::from_f64(c)
    }

    fn zero() -> Self {
        Self::from_f64(0.0)
    }

    fn one() -> Self {
        Self::from_f64(1.0)
    }

    fn double(self) -> Self {
        self.scale(2.0)
    }

    fn half(self) -> Self {
        self.scale(0.5)
    }

    /// Quotient by a small integer.
    fn div_int(self, n: u32) -> Self {
        self / Self::from_f64(f64::from(n))
    }

    /// Bound of the absolute value.
    fn magnitude(self) -> f64 {
        (self.approx().abs() + self.error()) * (1.0 + 1.0e-12)
    }

    /// Whether the value is below the double `x`.
    fn less_than(self, x: f64) -> Result<bool, Undecided> {
        Ok((self - Self::from_f64(x)).sign()? == Ordering::Less)
    }

    /// Whether the value is exactly zero.
    fn is_zero(self) -> bool {
        self.sign() == Ok(Ordering::Equal)
    }

    /// `self - k pi / 2` for an integer `k`.
    fn minus_quarter_turns(self, k: f64) -> Self {
        self - Self::pi().half() * Self::from_f64(k)
    }

    /// `(sin(x), 1 - cos(x), x - sin(x))`, or for `hyperbolic`
    /// `(sinh(x), cosh(x) - 1, sinh(x) - x)`, each without cancellation: Taylor
    /// series of `x / 2^k` and `k` doublings.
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
    fn asinh(self) -> Self {
        if self.is_zero() {
            return self;
        }
        newton(libm::asinh(self.approx()), |h: Self| {
            let (s, u, _) = h.series(true);
            let c = Self::one() + u;
            (s - self, c, s.approx(), 1.2 * c.approx())
        })
        .0
    }

    /// The same angle within `[-pi, pi]`, up to the error of a comparison.
    fn centered(self) -> Self {
        let k = nearest_integer(self.approx() / TAU);
        if k == 0.0 {
            self
        } else {
            self.minus_quarter_turns(4.0 * k)
        }
    }

    /// The same angle within `[-pi, pi]`.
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
#[inline]
fn rotate_quadrant<R: Real>(k: f64, s: R, c: R) -> (R, R) {
    match k as i64 & 3 {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

/// The integer nearest to `x`, ties to even, for `|x| < 2^51`.
#[inline]
fn nearest_integer(x: f64) -> f64 {
    const SHIFT: f64 = 6_755_399_441_055_744.0; // 1.5 * 2^52
    (x + SHIFT) - SHIFT
}

/// Steps after which [`newton`] gives up.
const MAX_NEWTON_STEPS: usize = 16;

/// The root of a monotone function near `x0`, and the number of steps to it.
/// `f(x)` returns the function, its first derivative `f1`, its second derivative
/// `f2` as a double, and a bound `f3` of its third derivative within 0.1 of `x`.
///
/// With `s = f / f1`, `k >= |f2 / f1|` within `2 |s|` of `x`, and `k |s| <= 1/8`,
/// the root lies within `1.1 |s|` of `x` (Kantorovich). Taylor's formula then
/// bounds its distance from the next iterate `x - s - (f2 / f1) s^2 / 2` by
/// `|s|^3 (k^2 + |f3 / f1| / 4)` and the error of the correction.
pub(crate) fn newton<R: Real>(x0: f64, f: impl Fn(R) -> (R, R, f64, f64)) -> (R, usize) {
    let mut x = R::from_f64(x0);
    for steps in 1..=MAX_NEWTON_STEPS {
        let (value, slope, second, third) = f(x);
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
            return (next.widen(bound), steps);
        }
        if d.is_nan() || d > 1.0 + x0.abs() {
            break;
        }
        x = next.center();
    }
    (x.widen(f64::INFINITY), MAX_NEWTON_STEPS)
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
        libm::fma(a, b, -p)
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

struct Tables {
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
    let atan = core::array::from_fn(|j| {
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
    Tables { sin_cos, atan }
});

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
    fn assert_holds(what: &str, x: Dd, exact: Mp<6>) {
        let difference = exact.center() - Mp::from_f64(x.hi) - Mp::from_f64(x.lo);
        assert!(
            difference.approx().abs() <= 1.001 * x.error + exact.error,
            "{what}: {x:?} is {:e} away",
            difference.approx()
        );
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
