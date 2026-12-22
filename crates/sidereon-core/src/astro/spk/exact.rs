//! Correctly rounded SPK states for records whose binary64 recurrence leaves
//! the finite range.
//!
//! A state is formed as one fraction with a common denominator, so nothing is
//! divided before the final rounding. Numerator and denominator are integer
//! intervals of a chosen number of bits. When both ends of the quotient round
//! to the same binary64 value, that value is the exact one rounded to nearest;
//! otherwise the number of bits doubles. The intervals become exact once they
//! hold every bit of the fraction, so the doubling ends.
//!
//! One evaluation takes a number of operations proportional to the size of the
//! record (to the square of the window for interpolation and difference
//! arrays), on integers no longer than the current number of bits. A result
//! beyond the binary64 range is recognized with the first number of bits, so
//! coefficients of extreme magnitude do not lengthen the integers.

use super::interpolation::Epochs;
use super::{ChebyshevCoefficients, ChebyshevRecord, LegState, Mat3, SpkError, State6};
use crate::astro::math::dyadic::binary64_integer;
use num_bigint::{BigInt, BigUint, Sign};
use num_traits::{ToPrimitive, Zero};

/// Bits of the first attempt.
const FIRST_PRECISION: usize = 192;

/// Repeat `attempt` with twice as many bits until it returns a result.
fn settle<T>(mut attempt: impl FnMut(usize) -> Option<T>) -> T {
    let mut precision = FIRST_PRECISION;
    loop {
        if let Some(result) = attempt(precision) {
            return result;
        }
        precision *= 2;
    }
}

/// Certified binary interval `[center - rad, center + rad] * 2^exp2`.
#[derive(Clone)]
pub(super) struct BigInterval {
    center: BigInt,
    rad: BigUint,
    exp2: i64,
}

impl BigInterval {
    fn zero() -> Self {
        Self {
            center: BigInt::ZERO,
            rad: BigUint::ZERO,
            exp2: 0,
        }
    }

    fn from_f64(value: f64) -> Self {
        if value == 0.0 {
            return Self::zero();
        }
        let (sig, shift) = binary64_integer(value).expect("finite binary64");
        Self {
            center: BigInt::from(sig),
            rad: BigUint::ZERO,
            exp2: shift as i64 - 1074,
        }
    }

    fn is_exact_zero(&self) -> bool {
        self.center.is_zero() && self.rad.is_zero()
    }

    fn neg(&self) -> Self {
        Self {
            center: -self.center.clone(),
            rad: self.rad.clone(),
            exp2: self.exp2,
        }
    }

    fn top_bits(&self) -> usize {
        self.center.bits().max(self.rad.bits()) as usize
    }

    fn normalize(&mut self, prec: usize) {
        if self.is_exact_zero() {
            self.exp2 = 0;
            return;
        }
        let top = self.top_bits();
        if top > prec {
            let drop = top - prec;
            let c_lost = self
                .center
                .magnitude()
                .trailing_zeros()
                .is_some_and(|tz| tz < drop as u64);
            let r_lost = self.rad.trailing_zeros().is_some_and(|tz| tz < drop as u64);
            self.center >>= drop;
            self.rad = (&self.rad >> drop) + u64::from(r_lost) + u64::from(c_lost);
            self.exp2 += drop as i64;
        }
    }

    fn align_to(&self, target: i64) -> (BigInt, BigUint) {
        if self.exp2 >= target {
            let sh = (self.exp2 - target) as usize;
            (&self.center << sh, &self.rad << sh)
        } else {
            let drop = (target - self.exp2) as usize;
            if self.top_bits() <= drop {
                (BigInt::ZERO, BigUint::from(2u8))
            } else {
                let c_lost = self
                    .center
                    .magnitude()
                    .trailing_zeros()
                    .is_some_and(|tz| tz < drop as u64);
                let r_lost = self.rad.trailing_zeros().is_some_and(|tz| tz < drop as u64);
                (
                    &self.center >> drop,
                    (&self.rad >> drop) + u64::from(r_lost) + u64::from(c_lost),
                )
            }
        }
    }

    fn add(&self, other: &Self, prec: usize) -> Self {
        if self.is_exact_zero() {
            return other.clone();
        }
        if other.is_exact_zero() {
            return self.clone();
        }
        let a_top = self.exp2 + self.top_bits() as i64;
        let b_top = other.exp2 + other.top_bits() as i64;
        let target = (a_top.max(b_top) - prec as i64 - 2).max(self.exp2.min(other.exp2));
        let (ac, ar) = self.align_to(target);
        let (bc, br) = other.align_to(target);
        let mut out = Self {
            center: ac + bc,
            rad: ar + br,
            exp2: target,
        };
        out.normalize(prec);
        out
    }

    fn sub(&self, other: &Self, prec: usize) -> Self {
        self.add(&other.neg(), prec)
    }

    fn mul(&self, other: &Self, prec: usize) -> Self {
        if self.is_exact_zero() || other.is_exact_zero() {
            return Self::zero();
        }
        let center = &self.center * &other.center;
        let rad = self.center.magnitude() * &other.rad
            + other.center.magnitude() * &self.rad
            + &self.rad * &other.rad;
        let mut out = Self {
            center,
            rad,
            exp2: self.exp2 + other.exp2,
        };
        out.normalize(prec);
        out
    }
}

impl BigInterval {
    fn one() -> Self {
        Self::from_f64(1.0)
    }

    fn double(&self) -> Self {
        Self {
            exp2: self.exp2 + i64::from(!self.is_exact_zero()),
            ..self.clone()
        }
    }

    /// The two ends as integers in units of `2^exp2`.
    fn ends(&self) -> (BigInt, BigInt) {
        let rad = BigInt::from(self.rad.clone());
        (&self.center - &rad, &self.center + rad)
    }
}

/// The binary64 value nearest `num / den`, when the intervals determine it.
fn quotient(num: &BigInterval, den: &BigInterval) -> Option<f64> {
    if num.is_exact_zero() {
        return Some(0.0);
    }
    if den.center.sign() == Sign::Minus {
        return quotient(&num.neg(), &den.neg());
    }
    let (den_low, den_high) = den.ends();
    if den_low.sign() != Sign::Plus {
        return None;
    }
    let exp2 = num.exp2 - den.exp2;
    let (low, high) = num.ends();
    let round = |value: &BigInt, smaller: &BigInt, larger: &BigInt| {
        let divisor = if value.sign() == Sign::Minus {
            smaller
        } else {
            larger
        };
        round_quotient(value, divisor.magnitude(), exp2)
    };
    let low = round(&low, &den_low, &den_high);
    let high = round(&high, &den_high, &den_low);
    if low.to_bits() == high.to_bits() {
        Some(low)
    } else {
        (low == 0.0 && high == 0.0).then_some(0.0)
    }
}

/// Correctly rounded binary64 value of `num / den * 2^exp2`.
fn round_quotient(num: &BigInt, den: &BigUint, exp2: i64) -> f64 {
    // At least 64 quotient bits and one bit for a nonzero remainder.
    let shift = (den.bits() + 65).saturating_sub(num.bits());
    let scaled = num.magnitude() << shift;
    let whole = &scaled / den;
    let inexact = &whole * den != scaled;
    let digits = (whole << 1u32) + u8::from(inexact);
    round_bigint_pow2(
        &BigInt::from_biguint(num.sign(), digits),
        exp2 - shift as i64 - 1,
    )
}

/// A state vector with one common denominator.
pub(super) struct ExactState {
    num: [BigInterval; 6],
    den: BigInterval,
    precision: usize,
}

impl ExactState {
    fn combine(
        &self,
        other: &Self,
        op: fn(&BigInterval, &BigInterval, usize) -> BigInterval,
    ) -> Self {
        let bits = self.precision;
        Self {
            num: std::array::from_fn(|i| {
                op(
                    &self.num[i].mul(&other.den, bits),
                    &other.num[i].mul(&self.den, bits),
                    bits,
                )
            }),
            den: self.den.mul(&other.den, bits),
            precision: bits,
        }
    }

    /// Chebyshev expansions sharing one record scale, by component. Expansion
    /// `i` gives component `i`, and its derivative component `i + 3`.
    pub(super) fn chebyshev<C: ChebyshevCoefficients + ?Sized>(
        expansions: &[(usize, &C)],
        mid: f64,
        radius: f64,
        et: f64,
        velocity: bool,
        precision: usize,
    ) -> Result<Self, SpkError> {
        let offset = BigInterval::from_f64(et).sub(&BigInterval::from_f64(mid), precision);
        let radius = BigInterval::from_f64(radius);
        let mut num = std::array::from_fn(|_| BigInterval::zero());
        let mut den = BigInterval::one();
        for &(component, coefficients) in expansions {
            let (value, derivative, scale) =
                chebyshev_fraction(coefficients, &offset, &radius, velocity, precision)?;
            num[component] = value;
            if velocity {
                num[component + 3] = derivative;
            }
            den = scale;
        }
        Ok(Self {
            num,
            den,
            precision,
        })
    }
}

impl LegState for ExactState {
    type Precision = usize;

    fn from_state(state: State6<f64>, precision: usize) -> Self {
        Self {
            num: state.map(BigInterval::from_f64),
            den: BigInterval::one(),
            precision,
        }
    }

    fn from_chebyshev(
        record: &ChebyshevRecord<'_>,
        et: f64,
        velocity: bool,
        precision: usize,
    ) -> Result<Self, SpkError> {
        let axes = if record.type2 { 3 } else { 6 };
        let coefficients: Vec<_> = (0..axes).map(|axis| record.coefficients(axis)).collect();
        let expansions: Vec<_> = coefficients.iter().enumerate().collect();
        Self::chebyshev(
            &expansions,
            record.mid,
            record.radius,
            et,
            record.type2 && velocity,
            precision,
        )
    }

    fn add(&self, other: &Self) -> Self {
        self.combine(other, BigInterval::add)
    }

    fn sub(&self, other: &Self) -> Self {
        self.combine(other, BigInterval::sub)
    }

    fn rotate(&self, rotation: &Mat3) -> Self {
        let bits = self.precision;
        Self {
            num: std::array::from_fn(|i| {
                let row = rotation[i % 3].map(BigInterval::from_f64);
                let vector = &self.num[i / 3 * 3..];
                row.iter()
                    .zip(vector)
                    .fold(BigInterval::zero(), |sum, (a, b)| {
                        sum.add(&a.mul(b, bits), bits)
                    })
            }),
            den: self.den.clone(),
            precision: bits,
        }
    }
}

/// Replace the components of `native` that are not `ok` or not finite by the
/// exact ones, rounded to nearest.
pub(super) fn recover_components(
    mut native: State6<f64>,
    ok: [bool; 6],
    field: &'static str,
    exact: impl Fn(usize) -> Result<ExactState, SpkError>,
) -> Result<State6<f64>, SpkError> {
    let mut missing: Vec<_> = (0..6)
        .filter(|&i| !ok[i] || !native[i].is_finite())
        .collect();
    if missing.is_empty() {
        return Ok(native);
    }
    settle(|precision| {
        let state = match exact(precision) {
            Ok(state) => state,
            Err(error) => return Some(Err(error)),
        };
        while let Some(&i) = missing.first() {
            let value = quotient(&state.num[i], &state.den)?;
            if !value.is_finite() {
                return Some(Err(SpkError::InvalidDoubleField { field, value }));
            }
            native[i] = value;
            missing.remove(0);
        }
        Some(Ok(native))
    })
}

/// Value and derivative of a Chebyshev expansion at `s = offset / radius`, as
/// numerators over the returned power of `radius`.
///
/// This is the Clenshaw recurrence `w = c + 2 s w' - w''` with each `w`
/// multiplied by the power of `radius` in its denominator.
fn chebyshev_fraction<C: ChebyshevCoefficients + ?Sized>(
    cp: &C,
    offset: &BigInterval,
    radius: &BigInterval,
    differentiate: bool,
    bits: usize,
) -> Result<(BigInterval, BigInterval, BigInterval), SpkError> {
    let twice = offset.double();
    let square = radius.mul(radius, bits);
    let zero = BigInterval::zero;
    let (mut w0, mut w1) = (zero(), zero());
    let (mut dw0, mut dw1) = (zero(), zero());
    let mut scale = BigInterval::one();
    for index in (1..cp.len()).rev() {
        if differentiate {
            let next = w0
                .double()
                .add(&twice.mul(&dw0, bits), bits)
                .sub(&square.mul(&dw1, bits), bits);
            (dw0, dw1) = (next, dw0);
        }
        let next = BigInterval::from_f64(cp.get(index)?)
            .mul(&scale, bits)
            .add(&twice.mul(&w0, bits), bits)
            .sub(&square.mul(&w1, bits), bits);
        (w0, w1) = (next, w0);
        scale = scale.mul(radius, bits);
    }
    let value = BigInterval::from_f64(cp.get(0)?)
        .mul(&scale, bits)
        .add(&offset.mul(&w0, bits), bits)
        .sub(&square.mul(&w1, bits), bits);
    let derivative = if differentiate {
        w0.add(&offset.mul(&dw0, bits), bits)
            .sub(&square.mul(&dw1, bits), bits)
    } else {
        zero()
    };
    Ok((value, derivative, scale))
}

/// A modified difference array record (types 1 and 21).
pub(super) struct DifferenceLine<'a> {
    pub epoch: f64,
    /// Nonzero finite step sizes, at least `max_order - 2` of them.
    pub steps: &'a [f64],
    pub position: [f64; 3],
    pub velocity: [f64; 3],
    pub differences: &'a [[f64; 3]],
    /// `KQMAX1`.
    pub max_order: usize,
    /// `KQ`, each below `max_order`.
    pub orders: [usize; 3],
    pub field: &'static str,
}

impl DifferenceLine<'_> {
    /// The `SPKE21` recurrence without divisions.
    ///
    /// `SPKE21` divides both terms of an update of `W` by the same step size,
    /// so `W` at the slot that enters with difference `j` is a numerator over
    /// `steps[0] * ... * steps[j - 2]`. The initial `1 / k` become integers
    /// over their least common multiple.
    pub(super) fn evaluate(&self, et: f64, bits: usize) -> Result<ExactState, SpkError> {
        let number = |value: f64| {
            if value.is_finite() {
                Ok(BigInterval::from_f64(value))
            } else {
                Err(SpkError::InvalidDoubleField {
                    field: self.field,
                    value,
                })
            }
        };
        let order = self.max_order;
        let delta = number(et)?.sub(&number(self.epoch)?, bits);
        let count = order.saturating_sub(2);
        let mut steps = Vec::with_capacity(count);
        for &step in &self.steps[..count] {
            steps.push(number(step)?);
        }
        // Step products from entry `j` to the last one.
        let mut products = vec![BigInterval::one(); count + 2];
        for j in (0..count).rev() {
            products[j] = products[j + 1].mul(&steps[j], bits);
        }
        let multiple = (1..=order as u64).fold(1, least_common_multiple);
        // One-based, as in SPKE21.
        let mut w = vec![BigInterval::zero(); order + 1];
        for (k, slot) in w.iter_mut().enumerate().skip(1) {
            *slot = BigInterval::from_f64((multiple / k as u64) as f64);
        }
        let update = |w: &mut [BigInterval], shift: usize, last: usize| {
            for j in 1..=last {
                let factor = if j == 1 {
                    delta.clone()
                } else {
                    delta.add(&steps[j - 2], bits)
                };
                w[j + shift] = factor
                    .mul(&w[j + shift - 1], bits)
                    .sub(&delta.mul(&w[j + shift], bits), bits);
            }
        };
        let sum = |w: &[BigInterval], shift: usize, axis: usize| {
            let mut sum = BigInterval::zero();
            for j in (1..=self.orders[axis]).rev() {
                let term = number(self.differences[j - 1][axis])?
                    .mul(&w[j + shift], bits)
                    .mul(&products[j - 1], bits);
                sum = sum.add(&term, bits);
            }
            Ok::<_, SpkError>(sum)
        };
        let den = products[0].mul(&BigInterval::from_f64(multiple as f64), bits);
        let mut num: State6<BigInterval> = std::array::from_fn(|_| BigInterval::zero());
        for shift in (2..order).rev() {
            update(&mut w, shift, order - shift);
        }
        for axis in 0..3 {
            let position = number(self.position[axis])?.mul(&den, bits);
            let velocity = number(self.velocity[axis])?.mul(&den, bits);
            let slope = velocity.add(&delta.mul(&sum(&w, 1, axis)?, bits), bits);
            num[axis] = position.add(&delta.mul(&slope, bits), bits);
        }
        update(&mut w, 1, count);
        for axis in 0..3 {
            let velocity = number(self.velocity[axis])?.mul(&den, bits);
            num[axis + 3] = velocity.add(&delta.mul(&sum(&w, 0, axis)?, bits), bits);
        }
        Ok(ExactState {
            num,
            den,
            precision: bits,
        })
    }
}

fn least_common_multiple(a: u64, b: u64) -> u64 {
    let (mut x, mut y) = (a, b);
    while y != 0 {
        (x, y) = (y, x % y);
    }
    a / x * b
}

/// Distances from the request to the nodes, and between the nodes.
struct Nodes<'a> {
    epochs: Epochs<'a>,
    et: f64,
    bits: usize,
}

impl Nodes<'_> {
    fn offset(&self, i: usize) -> BigInterval {
        let et = BigInterval::from_f64(self.et);
        match self.epochs {
            Epochs::Equal {
                start,
                first_index,
                step,
                ..
            } => {
                let node = BigInterval::from_f64((first_index + i) as f64)
                    .mul(&BigInterval::from_f64(step), self.bits);
                et.sub(&BigInterval::from_f64(start), self.bits)
                    .sub(&node, self.bits)
            }
            Epochs::Unequal(times) => et.sub(&BigInterval::from_f64(times[i]), self.bits),
        }
    }

    fn gap(&self, i: usize, j: usize) -> BigInterval {
        match self.epochs {
            Epochs::Equal { step, .. } => BigInterval::from_f64(i as f64 - j as f64)
                .mul(&BigInterval::from_f64(step), self.bits),
            Epochs::Unequal(times) => {
                BigInterval::from_f64(times[i]).sub(&BigInterval::from_f64(times[j]), self.bits)
            }
        }
    }
}

/// The product of all factors except the one at each index, and of all.
fn products_except(factors: &[BigInterval], bits: usize) -> (Vec<BigInterval>, BigInterval) {
    let mut out = Vec::with_capacity(factors.len());
    let mut before = BigInterval::one();
    for factor in factors {
        out.push(before.clone());
        before = before.mul(factor, bits);
    }
    let mut after = BigInterval::one();
    for (slot, factor) in out.iter_mut().zip(factors).rev() {
        *slot = slot.mul(&after, bits);
        after = after.mul(factor, bits);
    }
    (out, before)
}

/// A product and its derivative when every factor has derivative one.
fn product_rule(
    factors: impl Iterator<Item = BigInterval>,
    bits: usize,
) -> (BigInterval, BigInterval) {
    factors.fold(
        (BigInterval::one(), BigInterval::zero()),
        |(product, derivative), factor| {
            (
                product.mul(&factor, bits),
                derivative.mul(&factor, bits).add(&product, bits),
            )
        },
    )
}

/// The Lagrange interpolant of distinct nodes, rounded once.
pub(super) fn lagrange_exact(epochs: Epochs<'_>, values: &[f64], et: f64) -> f64 {
    if let Epochs::Unequal(times) = epochs {
        if let Some(i) = times.iter().position(|&t| t == et) {
            return values[i];
        }
    }
    let n = values.len();
    settle(|bits| {
        let nodes = Nodes { epochs, et, bits };
        let offsets: Vec<_> = (0..n).map(|i| nodes.offset(i)).collect();
        let gaps: Vec<_> = (0..n)
            .map(|i| {
                (0..n)
                    .filter(|&j| j != i)
                    .fold(BigInterval::one(), |p, j| p.mul(&nodes.gap(i, j), bits))
            })
            .collect();
        let (basis, _) = products_except(&offsets, bits);
        let (weights, den) = products_except(&gaps, bits);
        let mut num = BigInterval::zero();
        for i in 0..n {
            let term = BigInterval::from_f64(values[i])
                .mul(&basis[i], bits)
                .mul(&weights[i], bits);
            num = num.add(&term, bits);
        }
        quotient(&num, &den)
    })
}

/// The Hermite interpolant of distinct nodes and its derivative, each rounded
/// once. The derivative is zero when it is not needed.
///
/// With `L` the product of the offsets from the other nodes, `g` that of the
/// gaps to them and `h` the derivative of `g`, node `i` contributes
/// `L^2 a / g^3`, where `a = y (g - 2 u h) + y' u g` and `u` is its offset.
pub(super) fn hermite_exact(
    epochs: Epochs<'_>,
    values: &[[f64; 2]],
    et: f64,
    need_derivative: bool,
) -> (f64, f64) {
    if let Epochs::Unequal(times) = epochs {
        if let Some(i) = times.iter().position(|&t| t == et) {
            return (values[i][0], values[i][1]);
        }
    }
    let n = values.len();
    settle(|bits| {
        let nodes = Nodes { epochs, et, bits };
        let offsets: Vec<_> = (0..n).map(|i| nodes.offset(i)).collect();
        let others = |i: usize| (0..n).filter(move |&j| j != i);
        let gaps: Vec<_> = (0..n)
            .map(|i| product_rule(others(i).map(|j| nodes.gap(i, j)), bits))
            .collect();
        let cubes: Vec<_> = gaps
            .iter()
            .map(|(g, _)| g.mul(g, bits).mul(g, bits))
            .collect();
        let (weights, den) = products_except(&cubes, bits);
        let (mut value, mut slope) = (BigInterval::zero(), BigInterval::zero());
        for (i, &[y, dy]) in values.iter().enumerate() {
            let (y, dy) = (BigInterval::from_f64(y), BigInterval::from_f64(dy));
            let u = &offsets[i];
            let (g, h) = &gaps[i];
            let (basis, basis_slope) = product_rule(others(i).map(|j| offsets[j].clone()), bits);
            let a = y
                .mul(&g.sub(&u.mul(h, bits).double(), bits), bits)
                .add(&dy.mul(u, bits).mul(g, bits), bits);
            let term = basis.mul(&basis, bits).mul(&a, bits);
            value = value.add(&term.mul(&weights[i], bits), bits);
            if need_derivative {
                let a_slope = dy.mul(g, bits).sub(&y.mul(h, bits).double(), bits);
                let term = basis_slope
                    .mul(&a, bits)
                    .double()
                    .add(&basis.mul(&a_slope, bits), bits)
                    .mul(&basis, bits);
                slope = slope.add(&term.mul(&weights[i], bits), bits);
            }
        }
        let value = quotient(&value, &den)?;
        if !need_derivative || !value.is_finite() {
            return Some((value, 0.0));
        }
        Some((value, quotient(&slope, &den)?))
    })
}

/// Correctly rounded IEEE 754 binary64 (ties to even) of `value * 2^exp2`.
pub(super) fn round_bigint_pow2(value: &BigInt, exp2: i64) -> f64 {
    if value.is_zero() {
        return 0.0;
    }
    let neg = value.sign() == Sign::Minus;
    let mag = value.magnitude();
    let bits = mag.bits() as i64;
    let msb_exp = exp2 + bits - 1;
    if msb_exp < -1075 {
        return if neg { -0.0 } else { 0.0 };
    }
    if msb_exp > 1023 {
        return if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    let target_exp = (msb_exp - 52).max(-1074);
    let shift = target_exp - exp2;
    let mut sig = if shift <= 0 {
        (mag << (-shift) as usize).to_u64().unwrap()
    } else {
        let d = shift as usize;
        let mut s = (mag >> d).to_u64().unwrap();
        let half_bit = (d - 1) as u64;
        if mag.bit(half_bit) {
            let sticky = mag.trailing_zeros().is_some_and(|tz| tz < half_bit);
            if sticky || (s & 1) != 0 {
                s += 1;
            }
        }
        s
    };
    let mut out_exp = target_exp;
    if sig == (1u64 << 53) {
        sig >>= 1;
        out_exp += 1;
    }
    let rounded = libm::ldexp(sig as f64, out_exp as i32);
    if neg {
        -rounded
    } else {
        rounded
    }
}
