//! Elementary functions of double-double numbers.
//!
//! Every function has a relative error below `2^-100 = 64 u^2`, with
//! `u = 2^-53`, over its stated range, and gives NaN outside it. The table
//! states the bound that the analysis in this module gives, in units of `u^2`.
//!
//! | Function | Range | Bound |
//! |---|---|---|
//! | [`Dd::exp`] | -620 to 620 | 5 |
//! | [`Dd::exp_m1`] | -620 to 620 | 21 |
//! | [`Dd::ln`] | `2^-900` to `2^900` | 2 |
//! | [`Dd::ln_1p`] | `1 + x` from `2^-900` to `2^900` | 2 |
//! | [`Dd::pow`] | `x` as `ln`, `y ln x` from -620 to 620 | 31 |
//! | [`Dd::powi`] | result from `2^-900` to `2^900` | 50 |
//! | [`Dd::sin_cos`] | up to `2^30` in magnitude | 28 |
//! | [`Dd::atan2`] | magnitudes and ratio from `2^-900` to `2^900` | 42 |
//! | `asin`, `acos` | -1 to 1 | 50 |
//! | `sinh` | up to 620 in magnitude | 33 |
//! | `cosh` | up to 620 in magnitude | 11 |
//! | `tanh` | up to 310 in magnitude | 38 |
//! | `asinh` | up to `2^400` in magnitude | 20 |
//! | [`Dd::normal_tail`] | -35 to 35 | 22 |
//! | [`Dd::ln_normal_tail`] | -35 to `2^400` | 31 |
//! | [`Dd::normal_tail_inverse`] | `2^-900` to 1, exclusive | 39 |
//!
//! Those without a link are methods of [`super::Real`], made of the others.
//!
//! # Method
//!
//! Each function reduces its argument with a table of 128 to 256 entries, so
//! that a short Taylor polynomial in a small `r` remains (Tang's method:
//! "Table-driven implementation of the exponential function in IEEE
//! floating-point arithmetic", ACM TOMS 15(2), 1989, and its successors for
//! the other functions). The leading terms use double-double coefficients.
//! Terms below `2^-50` of the result use doubles, where a rounding error of a
//! few `u` stays below `2^-100` of the result.
//!
//! The coefficients are the Taylor coefficients rounded to a double-double,
//! with a relative error below `u^2`. The generator of the tables computes the
//! approximation errors quoted here.
//!
//! In the analysis `a (+) b` is [`Dd::plus_smaller`], whose bound is
//! `(1 + (2 + 2s)/(1 - s)) u^2` with `s >= |b/a|`: 3 for tiny `s`, 3.2 for
//! `s = 2^-5`, 7 for `s = 1/2`. For terms of one sign it is 3. An error of a
//! term that is `s` times the result counts `s` times. Numbers without a unit
//! are in units of `u^2`.

use super::dd::{fast_two_sum, two_prod, two_sum, Dd};
use super::tables::*;
use super::wide::Wide;

/// `1.5 * 2^52`: adding and subtracting it rounds to an integer.
const TO_INTEGER: f64 = 6_755_399_441_055_744.0;

#[inline(always)]
pub(super) fn nearest_integer(x: f64) -> f64 {
    (x + TO_INTEGER) - TO_INTEGER
}

/// `2^e` for `e` from -1022 to 1023.
#[inline(always)]
pub(super) fn power_of_two(e: i64) -> f64 {
    f64::from_bits(((1023 + e) as u64) << 52)
}

/// `c0 + x (c1 + x (c2 + ...))` in doubles.
#[inline(always)]
pub(super) fn horner<const N: usize>(x: f64, coefficients: &[f64; N]) -> f64 {
    let mut sum = coefficients[N - 1];
    let mut n = N - 1;
    while n > 0 {
        n -= 1;
        sum = coefficients[n] + x * sum;
    }
    sum
}

/// `x = k ln2/128 + r` for `x = h + l + t`, returning `k` and `r`.
///
/// `h` is a double, `|l| <= u |h|` and `|t| <= 4 u |l|` up to a tiny absolute
/// part. The step `ln2/128` is held in three doubles, the first with 35 bits,
/// so its product with `|k| < 2^18` is exact, and so is its difference from
/// `h`, a multiple of `2^-61` below `2^-8`. The rounding errors that remain
/// are below `2^-114` in total, and there are none for `k = 0` and `t = 0`.
/// `|r| <= 0.00271`.
#[inline(always)]
fn exp_reduce(h: f64, l: f64, t: f64) -> (i64, Dd) {
    let k = nearest_integer(h * EXP_INVERSE_STEP);
    let a = h - k * EXP_STEP_1;
    let (b, b2) = two_prod(k, EXP_STEP_2);
    let (s, s2) = two_sum(a, -b);
    let (c, c2) = two_sum(s2, l);
    let (r, r2) = two_sum(s, c);
    let low = r2 + (c2 + (t - (b2 + k * EXP_STEP_3)));
    (k as i64, Dd::fast_sum(r, low))
}

/// `exp(r) - 1` for `|r| <= 0.00271 = 2^-8.52`, with a bound of 10.5.
///
/// The Taylor polynomial of degree 10 omits `r^11/11!` and more, below
/// `2^-110` of the result, 0.07. The part from `r^6/720` on is at most `1.83 u`
/// of the result and is evaluated in doubles with a relative error below
/// `4.02 u` (one `u` each for the coefficient, the last sum, the product with
/// `r`, and `r` rounded to a double), which gives 7.4. The sum `r (+) r^2 (...)`
/// gives 3.01, and the errors of its second term, `2^-9.5` of the result, 0.02.
#[inline(always)]
fn exp_m1_reduced(r: Dd) -> Dd {
    const TRAILING: [f64; 5] = [
        1.0 / 720.0,
        1.0 / 5_040.0,
        1.0 / 40_320.0,
        1.0 / 362_880.0,
        1.0 / 3_628_800.0,
    ];
    let c5 = ONE_OVER_120.plus_smaller(Dd::from(r.hi * horner(r.hi, &TRAILING)));
    let z = r * r;
    let high = ONE_OVER_24.plus_smaller(r * c5);
    let low = Dd::from(0.5).plus_smaller(r * ONE_OVER_6);
    r.plus_smaller(z * low.plus_smaller(z * high))
}

/// `exp(h + l + t) = 2^e m` with `m` between 0.99 and 2.01, for arguments of
/// [`exp_reduce`].
///
/// `m = T (+) T (exp(r) - 1)`: 3.02 for the sum, 1 for the table entry, 0.05
/// for the product, which is below `2^-8.5` of the result, and 0.01 for the
/// reduction. In total 4.1.
#[inline(always)]
fn exp_scaled(h: f64, l: f64, t: f64) -> (i64, Dd) {
    let (k, r) = exp_reduce(h, l, t);
    let entry = EXP_TABLE[(k & 127) as usize];
    (k >> 7, entry.plus_smaller(entry * exp_m1_reduced(r)))
}

/// `ln(h + l + t)` as an unevaluated sum of a double and a double-double.
///
/// `h` is a normal double, `|l| <= u |h|` and `|t| <= u |l|`. With
/// `h + l + t = 2^e m`, `m` in `[sqrt(1/2), sqrt(2)]`, and `c` the table entry
/// near `1/m`, `r = c m - 1` is at most `2^-8` and
/// `ln x = e ln 2 - ln c + ln(1 + r)`.
///
/// `r` is held in three doubles: `c h` is exact in two, its difference from 1
/// is exact, `c l` is exact in two, and the rounding errors are below `2^-156`.
/// `e ln 2 - ln c` is held in three doubles with an error below `2^-137`, the
/// first being exact because both terms are multiples of `2^-42`. Next to
/// `x = 1` both vanish (`c = 1`), and elsewhere `|ln x| > 2^-8.01`.
///
/// `q = ln(1 + r) - r` is the Taylor polynomial of degree 15 without its
/// first term. It omits `2^-115` of `q`. Terms from `r^9/9` on, `2^-58` of
/// `q`, are doubles. In `q = r^2 (-1/2 (+) r (...))` the products have 5 each
/// and the sum 3.01, and what the sum adds counts `2^-8.5` times: 13.1 in all.
/// `|q|` is below `2^-8.9 |ln x|`: next to 1 that is `|r|/2`, elsewhere the
/// generator of the tables finds `2^-10.9`. So `q`, and 3 for its sum with the
/// other low parts, change `ln x` by less than `17 * 2^-8.9 u^2 = 2^-110.8` in
/// relative terms.
#[inline(always)]
fn ln_parts(h: f64, l: f64, t: f64) -> (f64, Dd) {
    // The largest double below sqrt(1/2).
    const START: u64 = 0x3fe6_a09e_667f_3bcc;
    const TRAILING: [f64; 7] = [
        1.0 / 9.0,
        -1.0 / 10.0,
        1.0 / 11.0,
        -1.0 / 12.0,
        1.0 / 13.0,
        -1.0 / 14.0,
        1.0 / 15.0,
    ];
    let e = (h.to_bits().wrapping_sub(START) as i64) >> 52;
    let scale = power_of_two(-e);
    let (h, l, t) = (h * scale, l * scale, t * scale);
    let [c, l1, l2, l3] = LN_TABLE[(h * 256.0) as usize - 181];
    let e = e as f64;

    let (p, p2) = two_prod(c, h);
    let (d, d2) = two_prod(c, l);
    let (s, s2) = two_sum(p - 1.0, p2);
    let (g, g2) = two_sum(s2, d);
    let (r1, f) = two_sum(s, g);
    let (r2, r3) = two_sum(f, g2 + (d2 + c * t));
    let r = Dd::new(r1, r2);

    let z = r * r;
    let c8 = Dd::from(-0.125).plus_smaller(Dd::from(r1 * horner(r1, &TRAILING)));
    let q = ONE_OVER_7.plus_smaller(r * c8);
    let q = ONE_OVER_5.plus_smaller(r * -ONE_OVER_6).plus_smaller(z * q);
    let q = ONE_OVER_3.plus_smaller(r * -0.25).plus_smaller(z * q);
    let q = z * Dd::from(-0.5).plus_smaller(r * q);

    let (v, v2) = two_prod(e, LN2_2);
    let (v, v3) = two_sum(v, l2);
    let v2 = v3 + (v2 + (e * LN2_3 + l3));

    let (a, a2) = two_sum(e * LN2_1 + l1, r1);
    let (b, b2) = two_sum(a2, v);
    let (b, b3) = two_sum(b, r2);
    (a, q + Dd::fast_sum(b, b2 + b3 + (r3 + v2)))
}

/// `x mod pi/512` for `|x| <= 2^30`: `n` and `r` with `x = n pi/512 + r` and
/// `|r| <= 0.00307`, or `None` next to a multiple of `pi/2`.
///
/// `pi/512` is held in four doubles, with an error below `2^-226`, and
/// `|n| < 2^38`. The product with the first is exact in two doubles, and so is
/// the difference of its high part from `x.hi`, a multiple of `2^-61` below
/// `2^-8`. The three exact sums that follow leave rounding errors below
/// `2^-62` each.
///
/// - `n` is no multiple of 256: these are added in doubles, which changes `r`
///   by less than `2^-112`. Sine and cosine are above `2^-8.36` there, so
///   that is 5.2 of the smaller one.
/// - `n` is a multiple of 256: `sin r` itself is a result. They are added
///   exactly, with an error below `2^-162`, which is 4 of `r` while `r` is
///   above `2^-58`, and 1 for the last sum. Below that, the caller uses more
///   digits.
#[inline(always)]
fn sin_reduce(x: Dd) -> Option<(i64, Dd)> {
    let k = nearest_integer(x.hi * SIN_INVERSE_STEP);
    let n = k as i64;
    if n == 0 {
        return Some((0, x));
    }
    let (a, a2) = two_prod(k, SIN_STEP_1);
    let (b, b2) = two_prod(k, SIN_STEP_2);
    let (s, e1) = two_sum(x.hi - a, -a2);
    let (s, e2) = two_sum(s, -b);
    let (s, e3) = two_sum(s, x.lo);
    if n & 255 != 0 {
        let low = (e1 + e2 + e3) - (b2 + k * SIN_STEP_3);
        return Some((n, Dd::sum(s, low)));
    }
    let (f, g1) = two_sum(e1, e2);
    let (f, g2) = two_sum(f, e3);
    let (f, g3) = two_sum(f, -b2);
    let (c, c2) = two_prod(k, SIN_STEP_3);
    let (f, g4) = two_sum(f, -c);
    let (r, v) = two_sum(s, f);
    let r = Dd::sum(r, v + ((g1 + g2 + g3 + g4) - (c2 + k * SIN_STEP_4)));
    // 2^-58.
    (r.hi.abs() > f64::from_bits(0x3c50_0000_0000_0000)).then_some((n, r))
}

/// The value next to a multiple of `pi/2`. A double-double other than zero
/// stays `2^-146` away from every such multiple (the generator of the tables
/// proves it with continued fractions), so 512 bits leave more than 300.
#[cold]
#[inline(never)]
fn sin_cos_near_quarter_turn(x: Dd) -> (Dd, Dd) {
    let (sine, cosine) = Wide::<8>::from(x).sin_cos();
    (sine.to_dd(), cosine.to_dd())
}

/// `R(x) = Q(x) exp(x^2/2)` for `0 <= x < 64`, with a bound of 11.
///
/// Polynomials of degree 18 in `t`, the offset from the center of one of 112
/// intervals over its half width, so `|t| <= 1`. They are Chebyshev
/// truncations with a relative error below `2^-114`. The terms after the
/// constant one add up to less than 0.032 of it, and each is below 0.03 of
/// the one before. Three sums contain the constant term, with 3.2, 3.01 and 3.
/// The table entry has 1 and the largest other term `0.03 (1 + 2 + 5 + 3)`.
/// Terms from `t^11` on, `2^-56` of the result, are doubles, which gives 0.3.
#[inline(always)]
fn scaled_tail(x: Dd) -> Dd {
    let (index, center, inverse_half_width) = tail_interval(x.hi);
    let c = &TAIL_LEADING[index];
    let t = (x + -center).scale(inverse_half_width);
    let c10 = c[10].plus_smaller(Dd::from(t.hi * horner(t.hi, &TAIL_TRAILING[index])));
    let t2 = t * t;
    let t4 = t2 * t2;
    let low = c[0]
        .plus_smaller(t * c[1])
        .plus_smaller(t2 * c[2].plus_smaller(t * c[3]));
    let middle = c[4]
        .plus_smaller(t * c[5])
        .plus_smaller(t2 * c[6].plus_smaller(t * c[7]));
    let high = c[8].plus_smaller(t * c[9]).plus_smaller(t2 * c10);
    low.plus_smaller(t4 * middle.plus_smaller(t4 * high))
}

/// The interval of [`scaled_tail`] that holds `x`: its index, center and
/// inverse half width.
#[inline(always)]
pub(super) fn tail_interval(x: f64) -> (usize, f64, f64) {
    if x < 1.0 {
        let i = (x * 16.0) as usize;
        (i, (2 * i + 1) as f64 / 32.0, 32.0)
    } else {
        // The exponent and the first four bits of the fraction.
        let i = ((x.to_bits() >> 48) - (1023 << 4)) as usize;
        let half_width = power_of_two((i / 16) as i64 - 5);
        let center = (32 + 2 * (i % 16) + 1) as f64 * half_width;
        (i + 16, center, 1.0 / half_width)
    }
}

/// [`scaled_tail`] in doubles, for starting values.
fn scaled_tail_estimate(x: f64) -> f64 {
    let (index, center, inverse_half_width) = tail_interval(x);
    let t = (x - center) * inverse_half_width;
    TAIL_LEADING[index][..8]
        .iter()
        .rev()
        .fold(0.0, |sum, c| c.hi + t * sum)
}

/// `(1/2 - Q(x)) sqrt(2 pi) / x` for `|x| <= 1/2`, with a bound of 4.
///
/// The Taylor series in `z = x^2/2 <= 1/8`. It omits `2^-111`. Terms from
/// `z^10` on, `2^-56` of the result, are doubles. The terms after the first,
/// which is 1, add up to less than 0.042: 3.2 for the last sum and
/// `0.044 (5 + 5 + 1 + 3.2)` for what it adds.
#[inline(always)]
fn central_ratio(x: Dd) -> Dd {
    let z = (x * x).scale(0.5);
    let mut sum = Dd::from(z.hi * horner(z.hi, &CENTRAL_TRAILING));
    for (n, c) in CENTRAL_LEADING.iter().enumerate().rev() {
        sum = c.plus_smaller(sum);
        if n > 0 {
            sum = z * sum;
        }
    }
    sum
}

/// [`central_ratio`] in doubles, for starting values.
fn central_ratio_estimate(x: f64) -> f64 {
    let z = 0.5 * x * x;
    CENTRAL_LEADING
        .iter()
        .rev()
        .fold(0.0, |sum, c| c.hi + z * sum)
}

/// `x` near `Q(x) = p` for `0 < p < 1/2`, from `ln p` and `1/2 - p`, by
/// Newton steps in doubles. [`Dd::normal_tail_inverse`] and its wide
/// counterpart check how close it is.
pub(super) fn normal_tail_inverse_estimate(ln_p: f64, half_minus_p: f64) -> f64 {
    let step_is_small = |step: f64, x: f64| step.abs() <= 1.0e-9 * x;
    if half_minus_p < 0.19 {
        let y = half_minus_p * SQRT_TWO_PI.hi;
        let mut x = y * (1.0 + y * y * (1.0 / 6.0 + y * y * (7.0 / 120.0)));
        for _ in 0..6 {
            let step = (y - x * central_ratio_estimate(x)) * libm::exp(0.5 * x * x);
            x += step;
            if step_is_small(step, x) {
                break;
            }
        }
        return x;
    }
    // Q(x) is close to exp(-x^2/2) / (x sqrt(2 pi)) for large x.
    let t = libm::sqrt(-2.0 * ln_p);
    let mut x = (t - (libm::log(t) + 0.9) / t).max(0.4);
    for _ in 0..12 {
        // One Newton step on ln Q, whose derivative is -1/(sqrt(2 pi) R).
        let (ln_q, slope) = if x < 64.0 {
            let ratio = scaled_tail_estimate(x);
            (libm::log(ratio) - 0.5 * x * x, ratio * SQRT_TWO_PI.hi)
        } else {
            let ratio = (1.0 - 1.0 / (x * x)) / x;
            (
                libm::log(ratio * INVERSE_SQRT_TWO_PI.hi) - 0.5 * x * x,
                ratio,
            )
        };
        let step = (ln_q - ln_p) * slope;
        x += step;
        if step_is_small(step, x) {
            break;
        }
    }
    x
}

impl Dd {
    #[inline(always)]
    fn in_range(self, low: f64, high: f64) -> bool {
        self.hi >= low && self.hi <= high
    }

    /// `exp(x)` for `-620 <= x <= 620`. See [`exp_scaled`].
    pub(crate) fn exp(self) -> Self {
        if !self.in_range(-620.0, 620.0) {
            return Self::NAN;
        }
        let (e, m) = exp_scaled(self.hi, self.lo, 0.0);
        m.scale(power_of_two(e))
    }

    /// `exp(x) - 1` for `-620 <= x <= 620`.
    ///
    /// For `|x| < 0.35`, with `E = 2^(k/128) - 1` from a table and
    /// `p = exp(r) - 1`, the result is `E + (p (+) E p)`. The worst case is
    /// `k = 1` with `r` close to `-ln2/256`, where `E` is twice the result and
    /// `p` once: 2 for the table entry, 10.5 for `p`, 3.1 and 3 for the sums, and
    /// 1.4 for the reduction. For `k = 0` the result is `p`.
    ///
    /// Elsewhere `exp(x)` is at most 3.42 times the result: `3.42 * 4.1 + 2`.
    #[cfg(test)]
    pub(crate) fn exp_m1(self) -> Self {
        if !self.in_range(-620.0, 620.0) {
            return Self::NAN;
        }
        if self.hi.abs() < 0.3465 {
            let (k, r) = exp_reduce(self.hi, self.lo, 0.0);
            let p = exp_m1_reduced(r);
            if k == 0 {
                return p;
            }
            let entry = EXP_M1_TABLE[(k + 64) as usize];
            return entry + p.plus_smaller(entry * p);
        }
        self.exp() + -1.0
    }

    /// `ln x` for `2^-900 <= x <= 2^900`.
    ///
    /// The leading part of [`ln_parts`] and the high part of the second are added
    /// exactly, and one rounding of the low parts gives 1.01. The parts
    /// themselves have 0.04.
    pub(crate) fn ln(self) -> Self {
        // 2^-900 and 2^900.
        if !self.in_range(
            f64::from_bits(0x07b0_0000_0000_0000),
            f64::from_bits(0x7830_0000_0000_0000),
        ) {
            return Self::NAN;
        }
        let (a, b) = ln_parts(self.hi, self.lo, 0.0);
        let (s, e) = fast_two_sum(a, b.hi);
        Self::fast_sum(s, e + b.lo)
    }

    /// `ln(1 + x)` for `2^-900 - 1 <= x <= 2^900`.
    ///
    /// `1 + x` is exact in three doubles, so this is [`Dd::ln`] with a third
    /// part. Where `c = 1` in [`ln_parts`], the first part of `1 + x`, less 1,
    /// is zero or at least twice the second, so `r` keeps its relative
    /// accuracy down to the smallest `x`.
    pub(crate) fn ln_1p(self) -> Self {
        if !self.in_range(-1.0, f64::from_bits(0x7830_0000_0000_0000)) {
            return Self::NAN;
        }
        let (s, e) = two_sum(1.0, self.hi);
        let (e, t) = two_sum(e, self.lo);
        let (s, e) = fast_two_sum(s, e);
        // 2^-900. False for NaN.
        if !Self::from(s).in_range(f64::from_bits(0x07b0_0000_0000_0000), f64::MAX) {
            return Self::NAN;
        }
        let (a, b) = ln_parts(s, e, t);
        let (s, e) = fast_two_sum(a, b.hi);
        Self::fast_sum(s, e + b.lo)
    }

    /// `x^y` for `x > 0` with `y ln x` from -620 to 620, `0^y` for `y > 0`,
    /// and `x^0 = 1`.
    ///
    /// `ln x` is held in three doubles with a relative error below `2^-110.8`
    /// (see [`ln_parts`]). Its product with `y` is formed with the exact
    /// products of the leading parts, so what is rounded is below `2^-146`.
    /// The exponent has an absolute error below `620 * 2^-110.8`, 22.3, which
    /// is the relative error of the result, and [`exp_scaled`] adds 4.1.
    #[cfg(test)]
    pub(crate) fn pow(self, y: Self) -> Self {
        if y.hi == 0.0 && !self.hi.is_nan() {
            return Self::ONE;
        }
        if self.hi == 0.0 && y.hi > 0.0 {
            return Self::ZERO;
        }
        if !self.in_range(
            f64::from_bits(0x07b0_0000_0000_0000),
            f64::from_bits(0x7830_0000_0000_0000),
        ) {
            return Self::NAN;
        }
        let (a, b) = ln_parts(self.hi, self.lo, 0.0);
        let (l1, e) = fast_two_sum(a, b.hi);
        let (l2, l3) = two_sum(e, b.lo);

        let (p, p2) = two_prod(y.hi, l1);
        let (q, q2) = two_prod(y.hi, l2);
        let (r, r2) = two_prod(y.lo, l1);
        let (s, s2) = two_sum(p2, q);
        let (s, s3) = two_sum(s, r);
        let t = (s2 + s3) + ((q2 + r2) + (y.hi * l3 + y.lo * l2));
        let (h, l) = fast_two_sum(p, s);
        let (l, t) = two_sum(l, t);
        if !Self::from(h).in_range(-620.0, 620.0) {
            return Self::NAN;
        }
        let (e, m) = exp_scaled(h, l, t);
        m.scale(power_of_two(e))
    }

    /// `x^n` for results from `2^-900` to `2^900`, or beyond `|n| = 8` in the range
    /// of `pow`. Up to the eighth power by at most four products with 5 each, so
    /// that `x^n` has `5 (n - 1)`. A reciprocal adds 15. Larger powers are
    /// [`Dd::pow`] of `|x|`.
    #[cfg(test)]
    pub(crate) fn powi(self, n: i32) -> Self {
        let size = n.unsigned_abs();
        if size > 8 {
            let power = self.magnitude().pow(Self::from(f64::from(n)));
            return if n % 2 != 0 && self.hi < 0.0 {
                -power
            } else {
                power
            };
        }
        let x2 = self * self;
        let power = match size {
            0 if self.hi.is_nan() => return Self::NAN,
            0 => return Self::ONE,
            1 => self,
            2 => x2,
            3 => x2 * self,
            4 => x2 * x2,
            5 => x2 * x2 * self,
            6 => x2 * x2 * x2,
            7 => x2 * x2 * x2 * self,
            _ => {
                let x4 = x2 * x2;
                x4 * x4
            }
        };
        // The intermediate powers lie between 1 and this one.
        let (low, high) = (
            f64::from_bits(0x07b0_0000_0000_0000),
            f64::from_bits(0x7830_0000_0000_0000),
        );
        if !power.magnitude().in_range(low, high) && self.hi != 0.0 {
            return Self::NAN;
        }
        if n < 0 {
            Self::ONE / power
        } else {
            power
        }
    }

    /// `sin x` and `cos x` for `|x| <= 2^30`.
    ///
    /// With `S` and `C` the sine and cosine of `(n mod 256) pi/512`, the sine
    /// is `S (+) C sin r (+) S (cos r - 1)`, and the cosine alike.
    ///
    /// `sin r = r (+) r^3 (...)` has 3.01: the second term is below `2^-19` of
    /// the first. The polynomials for `sin r` and `cos r - 1` omit
    /// `2^-132` and `2^-128` of `r` and 1. Their terms from `r^7` and `r^6`
    /// on, `2^-62` and `2^-59`, are doubles.
    ///
    /// The worst case is an angle next to a multiple of `pi/2`, where `S`
    /// is twice the result and `C sin r` once: 2 for the table entry, 7 and 3
    /// for the sums, `5 + 1 + 3.01` for the product, 5.2 for the reduction, and
    /// less than 0.01 for the last term, 26.3 in all. For a multiple of 256
    /// the result is `sin r` itself, with 3.01 and the 5 of the reduction.
    pub(crate) fn sin_cos(self) -> (Self, Self) {
        const SINE: [f64; 3] = [-1.0 / 5_040.0, 1.0 / 362_880.0, -1.0 / 39_916_800.0];
        const COSINE: [f64; 3] = [-1.0 / 720.0, 1.0 / 40_320.0, -1.0 / 3_628_800.0];
        if !self.in_range(-1_073_741_824.0, 1_073_741_824.0) {
            return (Self::NAN, Self::NAN);
        }
        let Some((n, r)) = sin_reduce(self) else {
            return sin_cos_near_quarter_turn(self);
        };
        let z = r * r;
        let sine = ONE_OVER_120.plus_smaller(Self::from(z.hi * horner(z.hi, &SINE)));
        let sine = r.plus_smaller(r * (z * (-ONE_OVER_6).plus_smaller(z * sine)));
        let cosine = ONE_OVER_24.plus_smaller(Self::from(z.hi * horner(z.hi, &COSINE)));
        let cosine_m1 = z * Self::from(-0.5).plus_smaller(z * cosine);

        let j = (n & 255) as usize;
        let (s, c) = (SIN_TABLE[j], SIN_TABLE[256 - j]);
        let sine_sum = s.plus_smaller(c * sine).plus_smaller(s * cosine_m1);
        let cosine_sum = c.plus_smaller(-(s * sine)).plus_smaller(c * cosine_m1);
        match (n >> 8) & 3 {
            0 => (sine_sum, cosine_sum),
            1 => (cosine_sum, -sine_sum),
            2 => (-sine_sum, -cosine_sum),
            _ => (-cosine_sum, sine_sum),
        }
    }

    /// The angle of the point `(x, y)`, with `self` as `y`, in `(-pi, pi]`.
    /// The angle of the origin is 0, and signs of zeros do not matter.
    ///
    /// With `q <= 1` the ratio of the smaller to the larger magnitude, `t` the
    /// multiple of `1/256` nearest to it and `z = (q - t)/(1 + q t)`, the angle
    /// is `atan t (+) atan z`, `|z| <= 2^-9`. `z` needs one division. The
    /// polynomial for `atan z` omits `2^-111`, and its terms from `z^7` on,
    /// `2^-56`, are doubles; its bound is 3.1.
    ///
    /// For `t = 0` the bound is `15 + 3.1`. The worst case is `t = 1/256` with
    /// `z = -1/512`, where `atan t` is twice the angle and `atan z` once:
    /// 2 for the table entry, 6 for `t` times the larger magnitude, 3 for
    /// the difference, 3.1 for the denominator, 15 for the quotient, 3.1 for the
    /// polynomial, 7 for the sum, 39.2 in all. The angle is then subtracted from
    /// or added to `pi/2` or `pi`, of which it is at most half. That adds
    /// at most `2 + 7`. For an angle above 0.1 its own bound is below 12, and a
    /// smaller one counts at most 0.07 times.
    pub(crate) fn atan2(self, x: Self) -> Self {
        const TRAILING: [f64; 3] = [-1.0 / 7.0, 1.0 / 9.0, -1.0 / 11.0];
        let (vertical, horizontal) = (self.magnitude(), x.magnitude());
        let swapped = vertical.hi > horizontal.hi;
        let (small, large) = if swapped {
            (horizontal, vertical)
        } else {
            (vertical, horizontal)
        };
        if small.hi.is_nan() || large.hi == 0.0 {
            return small;
        }
        // 2^-900 and 2^900.
        let (low, high) = (
            f64::from_bits(0x07b0_0000_0000_0000),
            f64::from_bits(0x7830_0000_0000_0000),
        );
        if !(large.in_range(low, high) && (small.hi == 0.0 || small.hi >= low * large.hi.max(1.0)))
        {
            return Self::NAN;
        }
        let i = (small.hi / large.hi * 256.0 + 0.5) as usize;
        let z = if i == 0 {
            small / large
        } else {
            let t = i as f64 / 256.0;
            (small - large * t) / (large + small * t)
        };
        let w = z * z;
        let a = ONE_OVER_5.plus_smaller(Self::from(w.hi * horner(w.hi, &TRAILING)));
        let a = z.plus_smaller(z * (w * (-ONE_OVER_3).plus_smaller(w * a)));
        let angle = if i == 0 {
            a
        } else {
            ATAN_TABLE[i].plus_smaller(a)
        };
        let angle = match (swapped, x.hi < 0.0) {
            (false, false) => angle,
            (true, false) => HALF_PI.plus_smaller(-angle),
            (true, true) => HALF_PI.plus_smaller(angle),
            (false, true) => PI.plus_smaller(-angle),
        };
        if self.hi < 0.0 {
            -angle
        } else {
            angle
        }
    }

    /// `-x^2/2` in three doubles, with an error below `2^-140` for `x < 64`.
    #[inline(always)]
    fn minus_half_square(self) -> (f64, f64, f64) {
        let (a, a2) = two_prod(self.hi, self.hi);
        let (b, b2) = two_prod(2.0 * self.hi, self.lo);
        let (b, b3) = two_sum(a2, b);
        let (h, l) = fast_two_sum(a, b);
        let (l, t) = two_sum(l, b3 + b2 + self.lo * self.lo);
        (-0.5 * h, -0.5 * l, -0.5 * t)
    }

    /// The normal tail `Q(x)`, the integral of the standard normal density
    /// from `x` to infinity, for `|x| <= 35`.
    ///
    /// For `x >= 0`, `exp(-x^2/2) R(x)`: 4.1 for the exponential, whose argument
    /// is held in three doubles, 11 for [`scaled_tail`], 5 for the product.
    /// For `x < 0`, `1 - Q(-x)`, of which the second term is at most the
    /// result, and 2 for the sum.
    pub(crate) fn normal_tail(self) -> Self {
        if !self.in_range(-35.0, 35.0) {
            return Self::NAN;
        }
        let x = self.magnitude();
        let (h, l, t) = x.minus_half_square();
        let (e, m) = exp_scaled(h, l, t);
        let tail = (m * scaled_tail(x)).scale(power_of_two(e));
        if self.hi < 0.0 {
            -tail + 1.0
        } else {
            tail
        }
    }

    /// `ln Q(x)` for `-35 <= x <= 2^400`.
    ///
    /// For `x >= 0`, `ln R(x) - x^2/2`, two negative terms. The error of `R`
    /// becomes an absolute one, and the result is at least `ln 2`: `11/0.69` for
    /// `R`, 5 for the square, 1.1 for the logarithm, 3 for the sum, 25 in all.
    /// From 64 on `R` is its asymptotic series
    /// `(1 - 1/x^2 + 3/x^4 - ...)/(x sqrt(2 pi))`, whose terms bound its
    /// error: 13 terms omit `2^-112`.
    ///
    /// For `x < 0`, `ln(1 - Q(-x))`. A relative change of `Q(-x) <= 1/2`
    /// counts at most `1/ln 2` times: `20.1/0.69`, and 1.1 for the logarithm.
    #[cfg(test)]
    pub(crate) fn ln_normal_tail(self) -> Self {
        if self.hi < 0.0 {
            return (-(-self).normal_tail()).ln_1p();
        }
        // 2^400.
        if !self.in_range(0.0, f64::from_bits(0x58f0_0000_0000_0000)) {
            return Self::NAN;
        }
        let square = self * self;
        let ratio = if self.hi < 64.0 {
            scaled_tail(self)
        } else {
            // 1 - w (1 - 3w (1 - 5w (...))) with w = 1/x^2.
            let w = Self::ONE / square;
            let mut tail = 1.0;
            for odd in [25.0, 23.0, 21.0, 19.0, 17.0, 15.0, 13.0, 11.0] {
                tail = 1.0 - odd * w.hi * tail;
            }
            let mut sum = Self::ONE.plus_smaller(Self::from(-9.0 * w.hi * tail));
            for odd in [7.0, 5.0, 3.0, 1.0] {
                sum = Self::ONE.plus_smaller(w * -odd * sum);
            }
            sum * INVERSE_SQRT_TWO_PI / self
        };
        ratio.ln() - square.scale(0.5)
    }

    /// The `x` with `Q(x) = p`, for `2^-900 <= p < 1`.
    ///
    /// For `p > 1/2` this is `-x(1 - p)`, where `1 - p` is exact because `p.hi`
    /// is at least 1/2. For `p <= 1/2` an estimate `x0` in doubles is
    /// corrected with `d = (Q(x0) - p)/phi(x0)`, `phi` the normal density, by
    /// the Taylor series of the inverse function:
    /// `x = x0 + d + x0 d^2/2 + (2 x0^2 + 1) d^3/6 + ...`. The estimate is
    /// used only if `|d| <= 2^-42 x0`, and then the rest is below `2^-139 x`.
    ///
    /// The error of `d` is that of `Q(x0)/phi(x0)`. For `x0 > 0.495` that ratio
    /// is at most `1.78 x0`: `1.78 * 20.1`, and 3 for the sum. For smaller `x0`,
    /// the form `(1/2 - p) - (1/2 - Q(x0))` keeps relative accuracy: 4 for
    /// [`central_ratio`], `5 + 1 + 3` for its products and 2 for `1/2 - p`,
    /// counted 1.1 times, and 3 for the sum.
    pub(crate) fn normal_tail_inverse(self) -> Self {
        // 2^-900.
        if !(self.hi >= f64::from_bits(0x07b0_0000_0000_0000) && self < Self::ONE) {
            return Self::NAN;
        }
        if self.hi > 0.5 || (self.hi == 0.5 && self.lo > 0.0) {
            return -(-self + 1.0).normal_tail_inverse();
        }
        let half_minus_p = -self + 0.5;
        if half_minus_p.hi == 0.0 {
            return Self::ZERO;
        }
        let mut x = normal_tail_inverse_estimate(libm::log(self.hi), half_minus_p.hi);
        for _ in 0..8 {
            // Not outside of the tables, nor NaN. Q(36) < 2^-900.
            if !(x > 0.0 && x < 36.0) {
                return Self::NAN;
            }
            let start = Self::from(x);
            let (h, l, t) = start.minus_half_square();
            let (e, m) = exp_scaled(h, l, t);
            let scale = power_of_two(e);
            let excess = if half_minus_p.hi < 0.19 {
                half_minus_p - central_ratio(start) * INVERSE_SQRT_TWO_PI * x
            } else {
                (m * scaled_tail(start)).scale(scale) - self
            };
            let d = excess / (m * INVERSE_SQRT_TWO_PI).scale(scale);
            let d2 = d.hi * d.hi;
            let rest = d2 * (0.5 * x + (2.0 * x * x + 1.0) / 6.0 * d.hi);
            let result = Self::sum(x, 0.0) + (d + rest);
            // 2^-42.
            if d.hi.abs() <= f64::from_bits(0x3d50_0000_0000_0000) * x {
                return result;
            }
            x = result.hi;
        }
        Self::NAN
    }
}
