//! The Shapiro-Wilk test with correctly rounded results.
//!
//! The equations are written over [`Real`] and evaluated by
//! [`nearest`](crate::astro::math::exact::nearest): first in double-double
//! arithmetic and, where that leaves a rounding open, with 256 and 2,304 bits.
//!
//! The first evaluation takes the parts that grow with the sample from doubles
//! with their rounding errors ([`Sums`]) and from tables, each with a bound that
//! enters the rounding test. The others evaluate the same sums term by term in
//! wide numbers.

use std::cmp::Ordering;

use super::shapiro_wilk_tables::{SCORES, TRANSFORMATIONS, WEIGHTS};
use super::NormalityError;
use crate::astro::math::exact::{
    nearest, quickly, BoundedLanes, Dd, Decimal, Formula, Real, Undecided,
};

/// Shapiro-Wilk normality test on a residual set.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShapiroWilk {
    /// The Shapiro-Wilk `W` statistic in `(0, 1]`; closer to one is more
    /// Gaussian.
    pub w: f64,
    /// Upper-tail p-value for the null hypothesis of normality.
    pub p_value: f64,
}

/// Shapiro-Wilk `W` test for normality on a residual set.
///
/// With the sample in ascending order, `x_1 <= ... <= x_n`:
///
/// - `W = (sum_i a_i x_i)^2 / sum_i (x_i - xbar)^2`.
/// - For `n = 3` the weights are `a_3 = -a_1 = 1/sqrt(2)` and `a_2 = 0`, and the
///   distribution is known: `p = (6/pi) (asin(sqrt(W)) - pi/3)`, with `W` from
///   3/4 to 1 (Shapiro and Wilk, "An analysis of variance test for normality
///   (complete samples)", 1965).
/// - For `n >= 4` (Royston, "Approximating the Shapiro-Wilk W-test for
///   non-normality", 1992), with the normal scores
///   `m_i = Phi^-1((i - 3/8)/(n + 1/4))`, `m^2 = sum_i m_i^2` and
///   `u = 1/sqrt(n)`:
///
/// ```text
/// a_n     = m_n/m     + 0.221157 u - 0.147981 u^2 - 2.071190 u^3 + 4.434685 u^4 - 2.706056 u^5
/// a_(n-1) = m_(n-1)/m + 0.042981 u - 0.293762 u^2 - 1.752461 u^3 + 5.682633 u^4 - 3.582633 u^5
/// phi     = (m^2 - 2 m_n^2 - 2 m_(n-1)^2) / (1 - 2 a_n^2 - 2 a_(n-1)^2)
/// a_i     = m_i/sqrt(phi)
/// ```
///
///   For `n` of 4 and 5, `a_(n-1)` is one of the `a_i` of the last line and
///   `phi` is formed without it. The weights are antisymmetric,
///   `a_(n+1-i) = -a_i`, and their squares add up to 1. The p-value is the upper
///   normal tail of `(w - mu)/sigma`:
///
/// ```text
/// n <= 11:  w = -ln(0.459 n - 2.273 - ln(1 - W))
///           mu       = 0.5440 - 0.39978 n + 0.025054 n^2 - 0.0006714 n^3
///           ln sigma = 1.3822 - 0.77857 n + 0.062767 n^2 - 0.0020322 n^3
/// n >= 12:  w = ln(1 - W)
///           mu       = -1.5861 - 0.31082 ln n - 0.083751 (ln n)^2 + 0.0038915 (ln n)^3
///           ln sigma = -0.4803 - 0.082676 ln n + 0.0030302 (ln n)^2
/// ```
///
/// Both results are the exact values of these equations for the given doubles,
/// each rounded once to the nearest double, ties to even. The printed
/// coefficients are read as exact decimals. The results therefore do not depend
/// on the order of the sample, its sign or a power of two as its unit.
///
/// They are evaluated for every `n` from 3 on.
///
/// Requires at least three finite residuals with non-zero range.
pub fn shapiro_wilk(x: &[f64]) -> Result<ShapiroWilk, NormalityError> {
    let n = x.len();
    if n < 3 {
        return Err(NormalityError::InsufficientData { need: 3, got: n });
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(NormalityError::NonFinite);
    }
    // Smaller samples are sorted on the stack, the smallest with little to clear.
    match n {
        ..=16 => result(x, &mut [0; 16][..n], &mut [0.0; 16][..n]),
        17..=128 => result(x, &mut [0; 128][..n], &mut [0.0; 128][..n]),
        _ => result(x, &mut vec![0; n], &mut vec![0.0; n]),
    }
}

/// The test on the finite numbers `x`, with space for as many keys and values.
#[inline(never)]
fn result(x: &[f64], keys: &mut [i64], values: &mut [f64]) -> Result<ShapiroWilk, NormalityError> {
    sort(x, keys, values);
    let sample = Sample::new(values)?;
    // For three values no result is a tie between two doubles: W is 3/4, 1 or no
    // binary fraction, and p is 0, 1 or irrational. For more values there is no
    // such proof. Should a result agree with a tie in some 2,200 bits, it is
    // rounded as that tie.
    let [w, p_value] = if x.len() == 3 {
        rounded(&ThreeValues(sample))
    } else {
        rounded(&Royston(sample))
    }
    .or_else(Undecided::assume)
    .map_err(|_| NormalityError::NonFinite)?;
    Ok(ShapiroWilk { w, p_value })
}

/// The results of `formula`, each rounded once. The step of [`quickly`] is left out on
/// `wasm32`, where its code is worth more than its time in a module that is optimized for
/// size. There it saves about a third to a half of the time for 3 to 15 values, which is
/// below half a microsecond, and a tenth to a third for more. That has no effect on the
/// results.
#[inline(always)]
fn rounded(formula: &impl Formula<2>) -> Result<[f64; 2], Undecided<2>> {
    if cfg!(target_arch = "wasm32") {
        nearest(formula)
    } else {
        quickly(formula)
    }
}

/// Writes the numbers `x` to `sorted` in ascending order. The integers `keys`, which
/// are faster to sort, have the same order, with -0 before 0.
fn sort(x: &[f64], keys: &mut [i64], sorted: &mut [f64]) {
    // The bits of a negative number apart from the sign are turned over, twice for
    // the same number.
    let turned = |bits: i64| bits ^ ((bits >> 63) as u64 >> 1) as i64;
    for (key, x) in keys.iter_mut().zip(x) {
        *key = turned(x.to_bits() as i64);
    }
    keys.sort_unstable();
    for (x, &key) in sorted.iter_mut().zip(&*keys) {
        *x = f64::from_bits(turned(key) as u64);
    }
}

/// A sample in ascending order, moved by a constant and scaled with a power of
/// two, neither of which changes the results. The values are those in the slice
/// times `2^exponent`.
struct Sample<'a> {
    values: &'a [f64],
    exponent: i32,
}

impl<'a> Sample<'a> {
    /// Of numbers in ascending order.
    fn new(values: &'a mut [f64]) -> Result<Self, NormalityError> {
        let last = values.len() - 1;
        let (low, high) = (values[0], values[last]);
        if low == high {
            return Err(NormalityError::ZeroRange);
        }
        // Doubles within a factor of two of each other have an exact difference
        // (Sterbenz's lemma). Other samples stay where they are: the sum of their
        // squares is at most 8 n times the spread, so little cancels.
        if (low > 0.0 && high <= 2.0 * low) || (high < 0.0 && low >= 2.0 * high) {
            let middle = values[values.len() / 2];
            for value in values.iter_mut() {
                *value -= middle;
            }
        }
        // The squares of values between these limits stay far inside the doubles.
        // Other samples are scaled at once if no value loses bits, and otherwise
        // in the numbers of the evaluation.
        let size = values[0].abs().max(values[last].abs());
        let mut exponent = 0;
        if !(1e-120..1e120).contains(&size) {
            exponent = -libm::ilogb(size);
            let scaled = |value: f64| libm::scalbn(value, exponent);
            let exact = |&value: &f64| libm::scalbn(scaled(value), -exponent) == value;
            if values.iter().all(exact) {
                for value in values.iter_mut() {
                    *value = scaled(*value);
                }
                exponent = 0;
            }
        }
        Ok(Self { values, exponent })
    }

    /// Whether sums over the values may use [`Sums`].
    #[inline(always)]
    fn in_doubles<T: Real>(&self) -> bool {
        T::BITS <= Dd::BITS && self.exponent == 0
    }

    #[inline(always)]
    fn value<T: Real>(&self, i: usize) -> T {
        T::from(self.values[i]).scale(self.exponent)
    }

    /// The distance between the values with the index `j` from either end.
    #[inline(always)]
    fn gap<T: Real>(&self, j: usize) -> T {
        self.value::<T>(self.values.len() - 1 - j) - self.value::<T>(j)
    }

    /// `sum_i (x_i - xbar)^2`, as `sum_i x_i^2 - (sum_i x_i)^2/n`.
    #[inline(always)]
    fn spread<T: Real>(&self) -> T {
        let (mut sum, mut squares) = (T::from(0.0), T::from(0.0));
        if self.in_doubles::<T>() {
            for block in self.values.chunks(BLOCK) {
                let (mut x_sums, mut square_sums) = (Sums::ZERO, Sums::ZERO);
                let mut add = |x: [f64; LANES]| {
                    let square = x.map(|x| Dd::product(x, x));
                    x_sums.add(x, [0.0; LANES]);
                    square_sums.add(square.map(|s| s.hi), square.map(|s| s.lo));
                };
                let (chunks, rest) = block.as_chunks();
                chunks.iter().for_each(|&chunk| add(chunk));
                if !rest.is_empty() {
                    add(padded(rest));
                }
                let (x_sum, square_sum) = (x_sums.total(), square_sums.total());
                // Not below the sum of the magnitudes (Cauchy and Schwarz).
                let magnitudes = 1.001 * (block.len() as f64 * square_sum.hi).sqrt();
                sum = sum + number::<T>(x_sum, SUM_ERROR * magnitudes);
                squares = squares + number::<T>(square_sum, SUM_ERROR * square_sum.hi);
            }
        } else {
            for i in 0..self.values.len() {
                let x = self.value::<T>(i);
                sum = sum + x;
                squares = squares + x * x;
            }
        }
        squares - sum * sum / self.values.len() as f64
    }
}

/// Three values with the gaps `s <= l`. The spread is `2 (s^2 + s l + l^2)/3`, so
///
/// ```text
/// W = 3 (s + l)^2 / (4 (s^2 + s l + l^2))
/// asin(sqrt(W)) - pi/3 = atan2(sqrt(3) s, s + 2 l)
/// ```
///
/// where nothing cancels.
struct ThreeValues<'a>(Sample<'a>);

impl Formula<2> for ThreeValues<'_> {
    #[inline(always)]
    fn evaluate<T: Real>(&self) -> [T; 2] {
        let [x1, x2, x3] = [0, 1, 2].map(|i| self.0.value::<T>(i));
        let (low, high) = (x2 - x1, x3 - x2);
        let (smaller, sum) = (low.min(high), x3 - x1);
        let square = sum * sum;
        let w = square * 3.0 / (square - low * high).scale(2);
        let angle = (smaller * T::from(3.0).sqrt()).atan2(sum.scale(1) - smaller);
        [w, angle * (T::from(6.0) / T::pi())]
    }
}

/// Four and more values.
///
/// The weights have the length 1, because `sum_i a_i^2` is
/// `2 a_n^2 + 2 a_(n-1)^2 + (m^2 - 2 m_n^2 - 2 m_(n-1)^2)/phi`.
struct Royston<'a>(Sample<'a>);

impl Formula<2> for Royston<'_> {
    #[inline(always)]
    fn evaluate<T: Real>(&self) -> [T; 2] {
        let n = self.0.values.len();
        let b = self.weighted_sum::<T>();
        let w = b * b / self.0.spread::<T>();
        let (mu, inverse_sigma, gamma) = transformation::<T>(n);
        let tail = |complement: T| {
            let logarithm = complement.ln();
            let w = if n <= 11 {
                // Positive. For n = 4 the weighted sum is at least a_4 times the
                // range and the spread at most its square, so 1 - W is below
                // 1 - a_4^2 = 0.53, and exp(gamma) is 0.65. For larger n gamma
                // is positive.
                -(gamma - logarithm).ln()
            } else {
                logarithm
            };
            ((w - mu) * inverse_sigma).normal_tail()
        };

        let complement = -w + 1.0;
        // 2^-40.
        if complement.to_f64() > f64::from_bits(0x3d70_0000_0000_0000) {
            return [w, tail(complement)];
        }
        // The normal tail of -9 is 1 - 2^-62.9. Where 1 - W is below the value
        // that belongs to it, p lies between that and 1, so no logarithm of a
        // difference next to zero is needed.
        let mut limit = mu - T::from(9.0) / inverse_sigma;
        if n <= 11 {
            limit = gamma - (-limit).exp();
        }
        let limit = limit.exp();
        if complement.compare(limit) == Some(Ordering::Greater) {
            return [w, tail(complement)];
        }
        // 2^-62.
        let rest = T::from(f64::from_bits(0x3c10_0000_0000_0000));
        [w, tail(complement.max(limit)).with_remainder(rest)]
    }
}

impl Royston<'_> {
    /// `sum_i a_i x_i`, as the sum of the weights times the gaps.
    #[inline(always)]
    fn weighted_sum<T: Real>(&self) -> T {
        const LAST: [Decimal; 5] = [
            Decimal::new("0.221157"),
            Decimal::new("-0.147981"),
            Decimal::new("-2.071190"),
            Decimal::new("4.434685"),
            Decimal::new("-2.706056"),
        ];
        const LAST_BUT_ONE: [Decimal; 5] = [
            Decimal::new("0.042981"),
            Decimal::new("-0.293762"),
            Decimal::new("-1.752461"),
            Decimal::new("5.682633"),
            Decimal::new("-3.582633"),
        ];
        let n = self.0.values.len();
        if n <= LARGEST_LISTED && self.0.in_doubles::<T>() {
            return self.listed_weighted_sum();
        }

        let own = if n <= 5 { 1 } else { 2 };
        // Of the scores and gaps from `own` on.
        let (squares, products) = self.score_sums::<T>(own);
        let first = [0, 1].map(|j| if j < own { score(j, n) } else { T::from(0.0) });
        let length = squares + first[0] * first[0] + first[1] * first[1];
        let inverse_length = T::from(1.0) / length.scale(1).sqrt();
        let u = T::from(n as f64).sqrt() / n as f64;
        let mut sum = T::from(0.0);
        let mut left = T::from(1.0);
        for (j, coefficients) in [LAST, LAST_BUT_ONE].iter().enumerate().take(own) {
            let polynomial = u * u.polynomial(&coefficients.map(T::from));
            let a = first[j] * inverse_length + polynomial;
            sum = sum + a * self.0.gap::<T>(j);
            left = left - (a * a).scale(1);
        }
        sum + products * (left / squares.scale(1)).sqrt()
    }

    /// `sum_j m_j^2` and the sum of the scores times the gaps, from `first` to the
    /// middle.
    #[inline(always)]
    fn score_sums<T: Real>(&self, first: usize) -> (T, T) {
        let values = self.0.values;
        let n = values.len();
        let half = n / 2;
        let (mut squares, mut products) = (T::from(0.0), T::from(0.0));
        let mut j = first;
        while j < half && !(self.0.in_doubles::<T>() && in_table(j, n)) {
            let m = score::<T>(j, n);
            squares = squares + m * m;
            products = products + m * self.0.gap::<T>(j);
            j += 1;
        }
        let step = Dd::from(1.0) / (8.0 * n as f64 + 2.0);
        while j < half {
            let count = BLOCK.min(half - j);
            let (mut square_sums, mut product_sums) = (Sums::ZERO, Sums::ZERO);
            let mut gaps = [0.0; LANES];
            for start in (j..j + count).step_by(LANES) {
                let live = LANES.min(j + count - start);
                // Lanes past the middle get the score of 1/4 and no gap.
                let (mut p, mut p_low) = ([0.25; LANES], [0.0; LANES]);
                let (mut x_high, mut x_low) = ([0.0; LANES], [0.0; LANES]);
                for i in 0..live {
                    let probability = step * (8.0 * (start + i) as f64 + 5.0);
                    (p[i], p_low[i]) = (probability.hi, probability.lo);
                    (x_low[i], x_high[i]) = (values[start + i], values[n - 1 - start - i]);
                }
                let (mut m, mut m_low) = table_scores::<T, LANES>(p, p_low);
                m[live..].fill(0.0);
                m_low[live..].fill(0.0);
                let (mut square, mut square_low) = ([0.0; LANES], [0.0; LANES]);
                let (mut product, mut product_low) = ([0.0; LANES], [0.0; LANES]);
                for i in 0..LANES {
                    let gap = Dd::sum(x_high[i], -x_low[i]);
                    let s = Dd::product(m[i], m[i]);
                    let p = Dd::product(m[i], gap.hi);
                    square[i] = s.hi;
                    square_low[i] = s.lo + 2.0 * m[i] * m_low[i];
                    product[i] = p.hi;
                    product_low[i] = p.lo + (m[i] * gap.lo + m_low[i] * gap.hi);
                    gaps[i] += gap.hi;
                }
                square_sums.add(square, square_low);
                product_sums.add(product, product_low);
            }
            let gaps: f64 = gaps.iter().sum();
            let (square_sum, product_sum) = (square_sums.total(), product_sums.total());
            // An error e of a score m changes the square by 2 m e + e^2, and 2 m is
            // at most m^2 + 1. The factor 1.1 covers the rounding of the products
            // with the low part of m and their addition, below 2^-94.
            let square_error = 1.1 * score_error::<T>() * (square_sum.hi + count as f64);
            let product_error = 1.1 * score_error::<T>() * gaps;
            squares = squares + number::<T>(square_sum, square_error + SUM_ERROR * square_sum.hi);
            products =
                products + number::<T>(product_sum, product_error + SUM_ERROR * product_sum.hi);
            j += count;
        }
        (squares, products)
    }

    /// The sum with the weights of the table.
    #[inline(always)]
    fn listed_weighted_sum<T: Real>(&self) -> T {
        let values = self.0.values;
        let n = values.len();
        // There are floor(k/2) weights for each k from 4 to n - 1 before these.
        let start = (n - 1) * (n - 1) / 4 - 2;
        let mut sums = Sums::ZERO;
        for (j, weight) in WEIGHTS[start..start + n / 2].iter().enumerate() {
            let [high, low] = weight.map(f64::from_bits);
            let gap = Dd::sum(values[n - 1 - j], -values[j]);
            let product = Dd::product(high, gap.hi);
            sums.add_one(
                j % LANES,
                product.hi,
                product.lo + (high * gap.lo + low * gap.hi),
            );
        }
        let sum = sums.total();
        number(sum, SUM_ERROR * sum.hi)
    }
}

/// `mu`, `1/sigma` and `gamma = 0.459 n - 2.273`. The last is not used from 12
/// values on.
#[inline(always)]
fn transformation<T: Real>(n: usize) -> (T, T, T) {
    const SMALL_GAMMA: [Decimal; 2] = [Decimal::new("-2.273"), Decimal::new("0.459")];
    const SMALL_MU: [Decimal; 4] = [
        Decimal::new("0.5440"),
        Decimal::new("-0.39978"),
        Decimal::new("0.025054"),
        Decimal::new("-0.0006714"),
    ];
    const SMALL_LOG_SIGMA: [Decimal; 4] = [
        Decimal::new("1.3822"),
        Decimal::new("-0.77857"),
        Decimal::new("0.062767"),
        Decimal::new("-0.0020322"),
    ];
    const LARGE_MU: [Decimal; 4] = [
        Decimal::new("-1.5861"),
        Decimal::new("-0.31082"),
        Decimal::new("-0.083751"),
        Decimal::new("0.0038915"),
    ];
    const LARGE_LOG_SIGMA: [Decimal; 3] = [
        Decimal::new("-0.4803"),
        Decimal::new("-0.082676"),
        Decimal::new("0.0030302"),
    ];
    if n <= LARGEST_LISTED && T::BITS <= Dd::BITS {
        let row = TRANSFORMATIONS[n - 4].map(f64::from_bits);
        // 2^-105, twice what the second double leaves out.
        let part = |i: usize| {
            let bound = row[i].abs() * f64::from_bits(0x3960_0000_0000_0000);
            (T::from(row[i]) + row[i + 1]).with_remainder(T::from(bound))
        };
        return (part(0), part(2), part(4));
    }
    let size = T::from(n as f64);
    if n <= 11 {
        let mu = size.polynomial(&SMALL_MU.map(T::from));
        let log_sigma = size.polynomial(&SMALL_LOG_SIGMA.map(T::from));
        let gamma = size.polynomial(&SMALL_GAMMA.map(T::from));
        (mu, (-log_sigma).exp(), gamma)
    } else {
        let logarithm = size.ln();
        let mu = logarithm.polynomial(&LARGE_MU.map(T::from));
        let log_sigma = logarithm.polynomial(&LARGE_LOG_SIGMA.map(T::from));
        (mu, (-log_sigma).exp(), T::from(0.0))
    }
}

/// The largest sample whose constants are in the tables. The tables hold what
/// the equations above give, rounded to two doubles.
const LARGEST_LISTED: usize = 50;

/// Sums are taken in this many interleaved parts.
const LANES: usize = 8;
/// The number of terms after which the parts are put together.
const BLOCK: usize = 64 * LANES;

/// `2^-93`. The error of [`Sums::total`] relative to the sum of the magnitudes.
///
/// The rounding error of every sum of high parts is kept exactly, so an error
/// arises only in `low`. With `u = 2^-53` and `S` the sum of the magnitudes, the
/// low parts of the terms add up to at most `4 u S`, and the errors of the high
/// parts to at most `67 u S`: 64 terms in a lane and three steps in `total`. Each
/// of these numbers passes at most 71 additions, 65 in its lane and two in each
/// step. That gives `71 * 71 u^2 S`, or `2^-93.7 S`; the rest covers the rounding
/// of the terms' own low parts and of the bound.
const SUM_ERROR: f64 = f64::from_bits(0x3a20_0000_0000_0000);

/// Interleaved sums of doubles, each with the sum of its rounding errors and of
/// the low parts of its terms.
struct Sums {
    high: [f64; LANES],
    low: [f64; LANES],
}

impl Sums {
    const ZERO: Self = Self {
        high: [0.0; LANES],
        low: [0.0; LANES],
    };

    /// Adds one term to one lane.
    #[inline(always)]
    fn add_one(&mut self, lane: usize, high: f64, low: f64) {
        let sum = Dd::sum(self.high[lane], high);
        self.high[lane] = sum.hi;
        self.low[lane] += sum.lo + low;
    }

    /// Adds one term to every lane.
    #[inline(always)]
    fn add(&mut self, high: [f64; LANES], low: [f64; LANES]) {
        for i in 0..LANES {
            self.add_one(i, high[i], low[i]);
        }
    }

    #[inline(always)]
    fn total(mut self) -> Dd {
        let mut width = LANES / 2;
        while width > 0 {
            for i in 0..width {
                self.add_one(i, self.high[i + width], self.low[i + width]);
            }
            width /= 2;
        }
        Dd::new(self.high[0], self.low[0])
    }
}

fn padded(x: &[f64]) -> [f64; LANES] {
    let mut out = [0.0; LANES];
    out[..x.len()].copy_from_slice(x);
    out
}

/// A pair of doubles as a number with the bound `error`. `2^-1000` covers
/// products that underflow.
#[inline(always)]
fn number<T: Real>(value: Dd, error: f64) -> T {
    let error = error + f64::from_bits(0x0170_0000_0000_0000);
    (T::from(value.hi) + value.lo).with_remainder(T::from(error))
}

/// Whether [`probability`] is above `2^-10`, where the table begins. It is
/// below 1/2 for every `j` below the middle.
#[inline(always)]
fn in_table(j: usize, n: usize) -> bool {
    1024.0 * (8.0 * j as f64 + 5.0) > 8.0 * n as f64 + 2.0
}

/// The normal score with the index `j` from the top.
#[inline(always)]
fn score<T: Real>(j: usize, n: usize) -> T {
    if T::BITS <= Dd::BITS && in_table(j, n) {
        let p = Dd::from(1.0) / (8.0 * n as f64 + 2.0) * (8.0 * j as f64 + 5.0);
        let ([m], [m_low]) = table_scores::<T, 1>([p.hi], [p.lo]);
        return number(Dd::new(m, m_low), score_error::<T>());
    }
    (T::from(8.0 * j as f64 + 5.0) / (8.0 * n as f64 + 2.0)).normal_tail_inverse()
}

/// Whether the numbers are those of the first step, for which scores with fewer
/// bits are enough.
#[inline(always)]
fn is_quick<T: Real>() -> bool {
    T::BITS <= BoundedLanes::<1>::BITS
}

/// The scores for the numbers `T`, off by at most [`score_error`].
#[inline(always)]
fn table_scores<T: Real, const N: usize>(p: [f64; N], p_low: [f64; N]) -> ([f64; N], [f64; N]) {
    if is_quick::<T>() {
        scores_from_table::<5, N>(p, p_low)
    } else {
        scores_from_table::<9, N>(p, p_low)
    }
}

#[inline(always)]
fn score_error<T: Real>() -> f64 {
    if is_quick::<T>() {
        QUICK_SCORE_ERROR
    } else {
        SCORE_ERROR
    }
}

/// `2^-75`. The absolute error of [`scores_from_table`] with 5 exact terms.
///
/// The coefficients from `t^5` on have a sum below `2^-23.9` in every row. Evaluated in
/// doubles they are off by `u` of every partial sum and product. Their low parts, at
/// most `u` of them, are left out, and so is the low part of `t`, at most `16 u`,
/// which counts `k - 5` times for the coefficient `k`. For the worst row that is
/// `2^-75.4` in all.
const QUICK_SCORE_ERROR: f64 = f64::from_bits(0x3b40_0000_0000_0000);

/// `2^-91`. The absolute error of [`scores_from_table`] with 9 exact terms.
///
/// The generator of the tables adds up, for the worst row: the polynomial
/// against the quantile, `2^-96`; the coefficients from `t^9` on, evaluated in
/// doubles without the low part of `t`, `2^-92.3`; the rounding errors of the
/// low part, five of `u` times itself in each step, and its product with the low
/// part of `t`, which is left out; and the error of `p`. The sum is `2^-92.2`.
const SCORE_ERROR: f64 = f64::from_bits(0x3a40_0000_0000_0000);

/// The `m` with `Q(m) = p` for `p` from `2^-10` to 1/2. The low part of a result
/// is below `16 u`, but may exceed half a unit of the high one.
///
/// Horner's scheme, where the exact rounding errors of the high part are carried
/// along in the low one for the first `EXACT` coefficients, 9 at most. The others
/// are doubles.
#[inline(always)]
fn scores_from_table<const EXACT: usize, const N: usize>(
    p: [f64; N],
    p_low: [f64; N],
) -> ([f64; N], [f64; N]) {
    // The exponent and the first three bits of the fraction, from those of 2^-10.
    let rows = p.map(|p| &SCORES[((p.to_bits() >> 49) - (1013 << 3)) as usize]);
    let coefficients = |k: usize| rows.map(|row| f64::from_bits(row[k]));
    let (mut t, mut t_low) = ([0.0; N], [0.0; N]);
    for i in 0..N {
        let bits = p[i].to_bits();
        let start = f64::from_bits(bits >> 49 << 49);
        // 16/2^e for p in [2^e, 2^(e+1)). All of this is exact.
        let scale = f64::from_bits((2050 - (bits >> 52)) << 52);
        t[i] = (p[i] - start) * scale - 1.0;
        t_low[i] = p_low[i] * scale;
    }
    let mut high = coefficients(26);
    for k in (EXACT..17).rev() {
        // The low parts of the first nine lie between them and the others.
        let c = coefficients(if k < 9 { k } else { k + 9 });
        for i in 0..N {
            high[i] = high[i] * t[i] + c[i];
        }
    }
    let mut low = [0.0; N];
    for k in (0..EXACT).rev() {
        let (c, c_low) = (coefficients(k), coefficients(9 + k));
        for i in 0..N {
            let product = Dd::product(high[i], t[i]);
            let sum = Dd::sum(c[i], product.hi);
            let added = (product.lo + sum.lo) + (c_low[i] + high[i] * t_low[i]);
            low[i] = low[i] * t[i] + added;
            high[i] = sum.hi;
        }
    }
    (high, low)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::astro::math::exact::Wide;

    type W4 = Wide<4>;

    /// `|value - (high + low)|` as a double.
    fn distance(value: W4, held: Dd) -> f64 {
        Real::abs(value - held.hi - held.lo).nearest_f64()
    }

    /// The largest error of [`table_scores`].
    fn largest_score_error<T: Real>() -> f64 {
        let mut largest = 0.0_f64;
        for row in 0..SCORES.len() as u64 {
            let start = f64::from_bits(((1013 << 3) + row) << 49);
            let next = f64::from_bits(((1013 << 3) + row + 1) << 49);
            for i in 0..=16 {
                let p = start + (next.next_down() - start) * f64::from(i) / 16.0;
                // The largest low part of either sign, and none.
                for part in [-0.499, 0.0, 0.499] {
                    let p = Dd::new(p, (p.next_up() - p) * part);
                    let ([m], [m_low]) = table_scores::<T, 1>([p.hi], [p.lo]);
                    let exact = (W4::from_f64(p.hi) + p.lo).normal_tail_inverse();
                    largest = largest.max(distance(exact, Dd::new(m, m_low)));
                    assert!(m_low.abs() <= 8.0 * f64::EPSILON);
                }
            }
        }
        largest
    }

    #[test]
    fn table_scores_keep_their_bound() {
        for (largest, bound) in [
            (largest_score_error::<Dd>(), score_error::<Dd>()),
            (
                largest_score_error::<BoundedLanes>(),
                score_error::<BoundedLanes>(),
            ),
        ] {
            assert!(largest <= bound, "{largest:e}");
            // The bound is not far off.
            assert!(largest >= bound / 64.0, "{largest:e}");
        }
    }

    /// The error of the sums over the table comes nearly all from the scores.
    #[test]
    fn score_sums_keep_their_bounds() {
        let mut largest = [0.0_f64; 2];
        for n in [51, 52, 75, 100, 203] {
            // Gaps that grow to the ends, and ones that do not.
            for power in [1.0, 3.0] {
                let mut values: Vec<f64> = (0..n)
                    .map(|i| 2.0 * f64::from(i) / f64::from(n) - 1.0)
                    .map(|x: f64| x.signum() * libm::pow(x.abs(), power))
                    .collect();
                let sample = Royston(Sample::new(&mut values).unwrap());
                let (squares, products) = sample.score_sums::<BoundedLanes>(2);
                let exact = sample.score_sums::<W4>(2);
                let pairs = [(squares, exact.0), (products, exact.1)];
                for (largest, (sum, exact)) in largest.iter_mut().zip(pairs) {
                    let distance = Real::abs(exact - sum.hi[0] - sum.lo[0]).nearest_f64();
                    let part = distance / (2.0 * sum.error[0]);
                    assert!(part <= 1.0, "{part} for {n}");
                    *largest = largest.max(part);
                }
            }
        }
        println!("{largest:?}");
        assert!(largest.iter().all(|&part| part > 0.0));
    }

    #[test]
    fn samples_are_sorted_by_value() {
        let sorted = [
            f64::MIN,
            -2.0,
            -1.0_f64.next_up(),
            -f64::MIN_POSITIVE,
            -5e-324,
            -0.0,
            0.0,
            5e-324,
            f64::MIN_POSITIVE,
            1.0,
            1.0_f64.next_up(),
            f64::MAX,
        ];
        for shift in 0..sorted.len() {
            let mut x = sorted;
            x.rotate_left(shift);
            x[..6].reverse();
            let mut result = [f64::NAN; 12];
            sort(&x, &mut [0; 12], &mut result);
            assert_eq!(result.map(f64::to_bits), sorted.map(f64::to_bits));
        }
    }

    #[test]
    fn listed_constants_are_the_values_of_the_equations() {
        for n in 4..=LARGEST_LISTED {
            let (mu, inverse_sigma, gamma) = transformation::<W4>(n);
            let row = TRANSFORMATIONS[n - 4].map(f64::from_bits);
            let count = if n <= 11 { 3 } else { 2 };
            for (i, value) in [mu, inverse_sigma, gamma]
                .into_iter()
                .enumerate()
                .take(count)
            {
                assert_eq!(
                    value.to_dd(),
                    Dd::new(row[2 * i], row[2 * i + 1]),
                    "{n} {i}"
                );
            }
            // All values are 0 up to one, and 1 from there: the sum of some weights.
            let start = (n - 1) * (n - 1) / 4 - 2;
            let mut sum = W4::ZERO;
            for j in 0..n / 2 {
                let [high, low] = WEIGHTS[start + j].map(f64::from_bits);
                let weight = Dd::new(high, low);
                let mut values = vec![0.0; n];
                values[n - 1 - j..].fill(1.0);
                let sample = Royston(Sample {
                    values: &values,
                    exponent: 0,
                });
                let next = sample.weighted_sum::<W4>();
                assert!(distance(next - sum, weight) <= weight.hi * f64::EPSILON * f64::EPSILON);
                sum = next;
            }
        }
    }

    #[cfg(sidereon_repo_tests)]
    mod reference {
        use super::super::*;
        use crate::astro::math::exact::Wide;
        use serde_json::Value;

        fn document() -> Value {
            let text = include_str!("../../../tests/fixtures/shapiro_wilk_mpmath.json");
            serde_json::from_str(text).unwrap()
        }

        fn double(value: &Value) -> f64 {
            f64::from_bits(u64::from_str_radix(value.as_str().unwrap(), 16).unwrap())
        }

        fn doubles(values: &Value) -> Vec<f64> {
            values.as_array().unwrap().iter().map(double).collect()
        }

        /// SplitMix64, and doubles made of its output as in the generator.
        struct Stream(u64);

        impl Stream {
            fn uniform(&mut self) -> f64 {
                self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                ((z ^ (z >> 31)) >> 11) as f64 * (f64::EPSILON / 2.0)
            }

            fn bell(&mut self) -> f64 {
                (0..12).fold(0.0, |sum, _| sum + self.uniform()) - 6.0
            }
        }

        fn stream_sample(shape: &str, n: usize) -> Vec<f64> {
            let mut s = Stream(n as u64);
            let mut value = |i: usize| match shape {
                "bell" => s.bell(),
                "uniform" => s.uniform(),
                "heavy" => {
                    let x = s.bell();
                    x * x * x
                }
                "ties" if i == 0 => 9.0,
                "ties" => (4.0 * s.uniform()).floor(),
                "offset" => 1_000_000.0 + s.bell() / 1024.0,
                "outlier" if i == 0 => 1.0,
                "outlier" => s.bell() / 1_048_576.0,
                "subnormal" => libm::scalbn(s.bell(), -1060),
                "huge" => libm::scalbn(s.bell(), 1021),
                _ => panic!("unknown shape {shape}"),
            };
            (0..n).map(&mut value).collect()
        }

        fn check(name: &str, sample: &[f64], expected: [f64; 2]) {
            let result = shapiro_wilk(sample).unwrap();
            let bits = [result.w, result.p_value].map(f64::to_bits);
            assert_eq!(bits, expected.map(f64::to_bits), "{name}: {result:?}");
            // The order and the sign of the values do not matter.
            let turned: Vec<f64> = sample.iter().rev().map(|x| -x).collect();
            assert_eq!(shapiro_wilk(&turned).unwrap(), result, "{name} turned");
        }

        #[test]
        fn results_are_the_exact_values_rounded_once() {
            let doc = document();
            for (i, case) in doc["listed"].as_array().unwrap().iter().enumerate() {
                let expected = doubles(&case["expected"]);
                let sample = doubles(&case["values"]);
                check(&format!("listed {i}"), &sample, [expected[0], expected[1]]);
            }
            for (shape, rows) in doc["streams"].as_object().unwrap() {
                for row in rows.as_array().unwrap() {
                    let n = row[0].as_u64().unwrap() as usize;
                    let expected = [double(&row[1]), double(&row[2])];
                    check(&format!("{shape} {n}"), &stream_sample(shape, n), expected);
                }
            }
            let samples: Value =
                serde_json::from_str(include_str!("../../../tests/fixtures/normality.json"))
                    .unwrap();
            for case in samples["cases"].as_array().unwrap() {
                let name = case["name"].as_str().unwrap();
                let expected = doubles(&doc["normality_json"][name]);
                check(name, &doubles(&case["values"]), [expected[0], expected[1]]);
            }
        }

        /// The sums in wide numbers, which only an open rounding reaches.
        #[test]
        fn wide_evaluation_gives_the_same_results() {
            let doc = document();
            for shape in ["bell", "heavy", "offset", "huge"] {
                for row in doc["streams"][shape].as_array().unwrap() {
                    let n = row[0].as_u64().unwrap() as usize;
                    if n == 3 || n > 75 || n % 8 > 5 {
                        continue;
                    }
                    let mut values = vec![0.0; n];
                    sort(&stream_sample(shape, n), &mut vec![0; n], &mut values);
                    let sample = Royston(Sample::new(&mut values).unwrap());
                    let results = sample.evaluate::<Wide<4>>().map(Wide::nearest_f64);
                    let expected = [double(&row[1]), double(&row[2])];
                    assert_eq!(results, expected, "{shape} {n}");
                }
            }
        }
    }
}
