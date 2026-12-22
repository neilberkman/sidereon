//! Exact decisions in arithmetic of fixed size, for active-set solves.
//!
//! A [`Wide`] carries `64 L` significant bits, a bound of its error, and the
//! residue of its exact value modulo a prime that follows from the data. The
//! bound decides every sign that is not zero. A value whose residue vanishes and
//! whose bound admits zero is taken as zero, which settles ties and linear
//! dependence without growing fractions. This is no proof, so the callers prove
//! each result that follows. Whatever neither of them decides, or what proves
//! wrong, is [`Lost`], and the solve is repeated with more limbs and another
//! prime.

use std::cell::Cell;
use std::cmp::Ordering;

use num_bigint::{BigInt, Sign};
use num_rational::BigRational;

use crate::modular::Field;

/// The error bound does not decide a sign or a rounding at this precision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Lost;

/// Run a solver, generic over the number of limbs and with a prime as its first
/// argument, until its precision suffices. `work` is the number of
/// multiplications that it takes, near enough, and no precision is tried whose
/// products of limbs exceed [`WORK`](crate::lifting::WORK). The later steps are
/// for numbers that differ by hundreds of orders of magnitude, and fractions are
/// only taken with few unknowns, where they are short. Evaluates to `Err(Lost)`
/// where that is not enough.
macro_rules! with_enough_limbs {
    ($unknowns:expr, $work:expr, $primes:expr, $solve:ident($($argument:expr),* $(,)?)) => {{
        use $crate::exact::{within_work, Fraction, Wide, FEWEST};
        use $crate::long::Long;
        let work: f64 = $work;
        let mut primes: $crate::modular::Primes = $primes;
        within_work::<4>(work)
            .and_then(|()| $solve::<Wide<4>>(primes.field(), $($argument),*))
            .or_else(|_| {
                within_work::<8>(work)?;
                $solve::<Wide<8>>(primes.field(), $($argument),*)
            })
            .or_else(|_| {
                within_work::<16>(work)?;
                $solve::<Wide<16>>(primes.field(), $($argument),*)
            })
            .or_else(|_| {
                within_work::<30>(work)?;
                $solve::<Wide<30>>(primes.field(), $($argument),*)
            })
            .or_else(|_| {
                within_work::<128>(work)?;
                $solve::<Long<8192>>(primes.field(), $($argument),*)
            })
            .or_else(|_| {
                within_work::<512>(work)?;
                $solve::<Long<32768>>(primes.field(), $($argument),*)
            })
            .or_else(|lost| {
                if $unknowns <= FEWEST {
                    $solve::<Fraction>(primes.field(), $($argument),*)
                } else {
                    Err(lost)
                }
            })
    }};
}
pub(crate) use with_enough_limbs;

/// Whether so many multiplications of numbers with `L` limbs stay within the
/// limit of work.
pub(crate) fn within_work<const L: usize>(multiplications: f64) -> Result<(), Lost> {
    if multiplications * (L * L) as f64 <= crate::lifting::WORK {
        Ok(())
    } else {
        Err(Lost)
    }
}

thread_local! {
    static PRODUCTS: Cell<u64> = const { Cell::new(0) };
}

/// Counts products of limbs in the numbers of this thread.
#[inline]
pub(crate) fn count_products(products: u64) {
    PRODUCTS.with(|count| count.set(count.get().wrapping_add(products)));
}

/// A limit for the products of limbs from now on. It ends a solve whose number
/// of steps is not known before.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Meter {
    start: u64,
    limit: u64,
}

impl Meter {
    pub(crate) fn new(limit: u64) -> Self {
        let start = PRODUCTS.with(Cell::get);
        Self { start, limit }
    }

    pub(crate) fn spent(&self) -> u64 {
        PRODUCTS.with(Cell::get).wrapping_sub(self.start)
    }

    pub(crate) fn check(&self) -> Result<(), Lost> {
        if self.spent() <= self.limit {
            Ok(())
        } else {
            Err(Lost)
        }
    }
}

/// The number of unknowns up to which a solve in fractions is short.
pub(crate) const FEWEST: usize = 6;

/// `2^exponent`, raised to `2^-1000` where it is smaller.
#[inline]
fn power(exponent: i64) -> f64 {
    if exponent > 1023 {
        f64::INFINITY
    } else {
        f64::from_bits(((exponent.max(-1000) + 1023) as u64) << 52)
    }
}

/// `value * 2^exponent` for a power that can be out of range alone.
fn scale(value: f64, exponent: i64) -> f64 {
    value * power(exponent / 2) * power(exponent - exponent / 2)
}

/// Covers the rounding of the few operations that compute an error bound.
const OUTWARD: f64 = 1.0 + 16.0 * f64::EPSILON;

/// The number `± m 2^exponent` with `m` in `[1/2, 1)` held in `limbs`, least
/// significant first, or a number that is not told from zero, with no limb set.
/// Without `TRUST` no residue counts as a proof of zero.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Wide<const L: usize, const TRUST: bool = true> {
    limbs: [u64; L],
    exponent: i64,
    /// Bound of the distance to the exact value, in units of
    /// `2^(exponent - 32 L)`, which keeps it in the range of `f64`.
    error: f64,
    /// The exact value modulo the prime of the field.
    residue: u64,
    field: Field,
    negative: bool,
}

impl<const L: usize, const TRUST: bool> Wide<L, TRUST> {
    pub(crate) const ZERO: Self = Self {
        limbs: [0; L],
        exponent: 0,
        error: 0.0,
        residue: 0,
        field: Field::NONE,
        negative: false,
    };

    const BITS: i64 = 64 * L as i64;
    /// Exponent of the unit of the error bound.
    const UNIT: i64 = 32 * L as i64;

    /// One unit in the last place of a normalized number.
    #[inline]
    fn ulp() -> f64 {
        power(Self::UNIT - Self::BITS)
    }

    /// The error bound in units of `2^exponent`.
    #[inline]
    fn relative_error(&self) -> f64 {
        self.error * power(-Self::UNIT)
    }

    /// `value * 2^shift`, exactly.
    fn from_integer(value: u64, shift: i64, field: &Field) -> Self {
        if value == 0 {
            return Self::ZERO;
        }
        let zeros = value.leading_zeros();
        let mut limbs = [0; L];
        limbs[L - 1] = value << zeros;
        Self {
            limbs,
            exponent: shift + 64 - i64::from(zeros),
            error: 0.0,
            residue: field.mul(field.encode(value), field.power_of_two(shift)),
            field: *field,
            negative: false,
        }
    }

    /// A finite binary64 number, exactly.
    fn from_f64(value: f64, field: &Field) -> Self {
        let bits = value.to_bits();
        let biased = ((bits >> 52) & 0x7ff) as i64;
        let significand = (bits & ((1 << 52) - 1)) | (u64::from(biased != 0) << 52);
        let number = Self::from_integer(significand, biased.max(1) - 1075, field);
        if value < 0.0 {
            number.neg()
        } else {
            number
        }
    }

    /// The leading bits of `m`.
    #[inline]
    fn leading(&self) -> f64 {
        self.limbs[L - 1] as f64 * power(-64)
    }

    /// Shift the leading bit into place. A value that the error bound and the
    /// residue both admit as zero becomes zero.
    #[inline]
    fn normalized(mut self) -> Self {
        if self.limbs[L - 1] >> 63 == 0 {
            let Some(top) = self.limbs.iter().rposition(|&limb| limb != 0) else {
                return if TRUST && self.residue == 0 {
                    Self::ZERO
                } else {
                    self
                };
            };
            let (words, bits) = (L - 1 - top, self.limbs[top].leading_zeros());
            for i in (0..L).rev() {
                let limb = |k: usize| if i >= k { self.limbs[i - k] } else { 0 };
                let low = if bits == 0 {
                    0
                } else {
                    limb(words + 1) >> (64 - bits)
                };
                self.limbs[i] = (limb(words) << bits) | low;
            }
            let shift = 64 * words as i64 + i64::from(bits);
            self.exponent -= shift;
            self.error = scale(self.error, shift);
        }
        if TRUST && self.residue == 0 && self.leading() <= self.relative_error() {
            return Self::ZERO;
        }
        self
    }
}

impl<const L: usize, const TRUST: bool> Number for Wide<L, TRUST> {
    type Proven = Wide<L, false>;

    fn zero() -> Self {
        Self::ZERO
    }

    fn new(value: f64, field: &Field) -> Self {
        Self::from_f64(value, field)
    }

    /// Whether this is the number zero, without a sign decision.
    #[inline]
    fn is_exact_zero(&self) -> bool {
        self.error == 0.0 && self.limbs[L - 1] == 0
    }

    #[inline]
    fn neg(mut self) -> Self {
        self.negative = !self.negative;
        self.residue = self.field.neg(self.residue);
        self
    }

    fn add(&self, other: &Self) -> Self {
        if self.is_exact_zero() {
            return *other;
        }
        if other.is_exact_zero() {
            return *self;
        }
        let (a, b) = if self.exponent >= other.exponent {
            (self, other)
        } else {
            (other, self)
        };
        let shift = a.exponent - b.exponent;
        let residue = self.field.add(self.residue, other.residue);
        if shift >= Self::BITS {
            return Self {
                error: (a.error + (1.0 + b.relative_error()) * power(Self::UNIT - shift)) * OUTWARD,
                residue,
                ..*a
            }
            .normalized();
        }
        let (words, bits) = ((shift / 64) as usize, (shift % 64) as u32);
        let limb = |i: usize| if i < L { b.limbs[i] } else { 0 };
        let mut small = [0; L];
        for (i, out) in small.iter_mut().enumerate() {
            let high = if bits == 0 {
                0
            } else {
                limb(i + words + 1) << (64 - bits)
            };
            *out = (limb(i + words) >> bits) | high;
        }
        let mut error = a.error + b.error * power(-shift);
        if shift > 0 {
            error += Self::ulp();
        }
        let mut limbs = a.limbs;
        let (mut exponent, mut negative) = (a.exponent, a.negative);
        if a.negative == b.negative {
            let mut carry = false;
            for (x, y) in limbs.iter_mut().zip(small) {
                let (sum, first) = x.overflowing_add(y);
                let (sum, second) = sum.overflowing_add(u64::from(carry));
                (*x, carry) = (sum, first | second);
            }
            if carry {
                for i in 0..L {
                    let high = if i + 1 < L { limbs[i + 1] } else { 1 };
                    limbs[i] = (limbs[i] >> 1) | (high << 63);
                }
                exponent += 1;
                error = 0.5 * error + Self::ulp();
            }
        } else {
            if limbs.iter().rev().lt(small.iter().rev()) {
                std::mem::swap(&mut limbs, &mut small);
                negative = !negative;
            }
            let mut borrow = false;
            for (x, y) in limbs.iter_mut().zip(small) {
                let (difference, first) = x.overflowing_sub(y);
                let (difference, second) = difference.overflowing_sub(u64::from(borrow));
                (*x, borrow) = (difference, first | second);
            }
        }
        Self {
            limbs,
            exponent,
            error: error * OUTWARD,
            residue,
            field: self.field,
            negative,
        }
        .normalized()
    }

    fn mul(&self, other: &Self) -> Self {
        if self.is_exact_zero() || other.is_exact_zero() {
            return Self::ZERO;
        }
        let mut product = [[0u64; L]; 2];
        // A number made from binary64 has one limb.
        let first = (other.limbs.iter().position(|&limb| limb != 0)).unwrap_or(L);
        let rows = self.limbs.iter().filter(|&&limb| limb != 0).count();
        count_products((rows * (L - first)) as u64 + 1);
        for (i, &x) in self.limbs.iter().enumerate() {
            if x == 0 {
                continue;
            }
            let mut carry = 0;
            for j in first..L {
                let out = &mut product[(i + j) / L][(i + j) % L];
                let sum = u128::from(x) * u128::from(other.limbs[j]) + u128::from(*out) + carry;
                *out = sum as u64;
                carry = sum >> 64;
            }
            product[1][i] = carry as u64;
        }
        let [low, mut limbs] = product;
        let mut exponent = self.exponent + other.exponent;
        let mut error = self.leading() * OUTWARD * other.error
            + other.leading() * OUTWARD * self.error
            + self.error * other.relative_error()
            + Self::ulp();
        if limbs[L - 1] >> 63 == 0 {
            for i in (0..L).rev() {
                let below = if i > 0 { limbs[i - 1] } else { low[L - 1] };
                limbs[i] = (limbs[i] << 1) | (below >> 63);
            }
            exponent -= 1;
            error *= 2.0;
        }
        Self {
            limbs,
            exponent,
            error: error * OUTWARD,
            residue: self.field.mul(self.residue, other.residue),
            field: self.field,
            negative: self.negative != other.negative,
        }
        .normalized()
    }

    /// The reciprocal of a number that is not zero.
    fn recip(&self) -> Result<Self, Lost> {
        let leading = self.leading();
        if (TRUST && self.residue == 0)
            || leading.is_nan()
            || leading <= 4.0 * self.relative_error()
        {
            return Err(Lost);
        }
        let center = Self {
            error: 0.0,
            ..*self
        };
        let one = Self::new(1.0, &self.field);
        let mut y = Self::from_f64(leading.recip(), &self.field);
        y.exponent -= self.exponent;
        y.negative = self.negative;
        let mut bits = 48;
        while bits < 64 * L {
            y.error = 0.0;
            y = y.add(&y.mul(&one.sub(&center.mul(&y))));
            bits *= 2;
        }
        y.error = 0.0;
        // Newton's steps need no analysis: with `d = 1 - center y`, the
        // distance of `y` to `1 / center` is `d y / (1 - d)`.
        let defect = one.sub(&center.mul(&y));
        let defect = if defect.is_exact_zero() {
            0.0
        } else {
            defect.leading() * OUTWARD * power(defect.exponent + Self::UNIT)
                + scale(defect.error, defect.exponent)
        };
        let relative = self.error / leading;
        y.error = 2.0 * (defect + relative) + Self::ulp();
        y.residue = self.field.invert(self.residue);
        Ok(y)
    }

    /// The order of the exact value and zero.
    #[inline]
    fn sign(&self) -> Result<Ordering, Lost> {
        if self.is_exact_zero() {
            Ok(Ordering::Equal)
        } else if self.leading() * (1.0 - f64::EPSILON) <= self.relative_error()
            || self.error.is_nan()
        {
            Err(Lost)
        } else if self.negative {
            Ok(Ordering::Less)
        } else {
            Ok(Ordering::Greater)
        }
    }

    /// Whether the error bound takes half of the bits of a nonzero number.
    fn is_loose(&self) -> bool {
        self.leading() > 0.0 && self.relative_error() > power(-Self::UNIT) * self.leading()
    }
}

/// The arithmetic of a solve with exact decisions.
pub(crate) trait Number: Clone {
    /// The same arithmetic with proven signs only.
    type Proven: Number;

    fn zero() -> Self;
    /// A finite binary64 number, exactly. The numbers of a solve have the same
    /// field.
    fn new(value: f64, field: &Field) -> Self;
    fn is_exact_zero(&self) -> bool;
    fn is_loose(&self) -> bool;
    fn neg(self) -> Self;
    fn add(&self, other: &Self) -> Self;
    fn mul(&self, other: &Self) -> Self;
    fn recip(&self) -> Result<Self, Lost>;
    fn sign(&self) -> Result<Ordering, Lost>;

    fn sub(&self, other: &Self) -> Self {
        self.add(&other.clone().neg())
    }

    fn order(&self, other: &Self) -> Result<Ordering, Lost> {
        self.sub(other).sign()
    }
}

/// A fraction. Its size grows with each operation, so it only serves solves
/// with few unknowns whose numbers differ too much in size for [`Wide`].
#[derive(Clone)]
pub(crate) struct Fraction(BigRational);

impl Number for Fraction {
    type Proven = Self;

    fn zero() -> Self {
        Self(BigRational::from_integer(BigInt::ZERO))
    }

    fn new(value: f64, _: &Field) -> Self {
        Self(BigRational::from_float(value).expect("a finite number"))
    }

    fn is_exact_zero(&self) -> bool {
        self.0.numer().sign() == Sign::NoSign
    }

    fn is_loose(&self) -> bool {
        false
    }

    fn neg(self) -> Self {
        Self(-self.0)
    }

    fn add(&self, other: &Self) -> Self {
        Self(&self.0 + &other.0)
    }

    fn mul(&self, other: &Self) -> Self {
        Self(&self.0 * &other.0)
    }

    fn recip(&self) -> Result<Self, Lost> {
        Ok(Self(self.0.recip()))
    }

    fn sign(&self) -> Result<Ordering, Lost> {
        Ok(self.0.numer().cmp(&BigInt::ZERO))
    }
}

pub(crate) fn dot<N: Number>(a: &[N], b: &[N]) -> N {
    a.iter()
        .zip(b)
        .fold(N::zero(), |sum, (a, b)| sum.add(&a.mul(b)))
}

/// `M = C D Cᵀ` with unit lower triangular `C` for a symmetric positive
/// definite matrix whose rows and columns come and go.
pub(crate) struct Ldl<N: Number> {
    /// Rows of `C` below its diagonal.
    rows: Vec<Vec<N>>,
    /// The diagonal of `D` and its reciprocals.
    pivots: Vec<N>,
    reciprocals: Vec<N>,
}

/// A row and column to append to an [`Ldl`].
pub(crate) struct Border<N: Number> {
    /// `C⁻¹` times the column.
    pub reduced: Vec<N>,
    /// The new row of `C`.
    pub row: Vec<N>,
    /// The Schur complement of the new diagonal entry. It is zero for a
    /// column that depends on the others.
    pub pivot: N,
}

impl<N: Number> Ldl<N> {
    pub(crate) fn new() -> Self {
        Self {
            rows: Vec::new(),
            pivots: Vec::new(),
            reciprocals: Vec::new(),
        }
    }

    /// The first row whose error bounds a new factor of the same matrix can
    /// reduce.
    pub(crate) fn first_loose(&self) -> Option<usize> {
        self.pivots.iter().position(N::is_loose)
    }

    /// Keep the first `len` rows and columns.
    pub(crate) fn truncate(&mut self, len: usize) {
        self.rows.truncate(len);
        self.pivots.truncate(len);
        self.reciprocals.truncate(len);
    }

    /// `v = C⁻¹ v`.
    pub(crate) fn forward(&self, v: &mut [N]) {
        for i in 0..v.len() {
            let (solved, rest) = v.split_at_mut(i);
            rest[0] = rest[0].sub(&dot(&self.rows[i], solved));
        }
    }

    /// `v = C⁻ᵀ v`.
    pub(crate) fn backward(&self, v: &mut [N]) {
        for i in (0..v.len()).rev() {
            let (rest, solved) = v.split_at_mut(i);
            for (value, c) in rest.iter_mut().zip(&self.rows[i]) {
                *value = value.sub(&c.mul(&solved[0]));
            }
        }
    }

    /// `v = D⁻¹ v`.
    pub(crate) fn scale(&self, v: &mut [N]) {
        for (value, reciprocal) in v.iter_mut().zip(&self.reciprocals) {
            *value = value.mul(reciprocal);
        }
    }

    /// `v = M⁻¹ v`.
    pub(crate) fn solve(&self, v: &mut [N]) {
        self.forward(v);
        self.scale(v);
        self.backward(v);
    }

    pub(crate) fn border(&self, mut column: Vec<N>, diagonal: N) -> Border<N> {
        self.forward(&mut column);
        let mut row = column.clone();
        self.scale(&mut row);
        Border {
            pivot: diagonal.sub(&dot(&column, &row)),
            reduced: column,
            row,
        }
    }

    /// Append a border with a positive pivot.
    pub(crate) fn push(&mut self, border: Border<N>) -> Result<(), Lost> {
        self.reciprocals.push(border.pivot.recip()?);
        self.pivots.push(border.pivot);
        self.rows.push(border.row);
        Ok(())
    }

    /// Delete row and column `at`. The rows below take up its part of the
    /// matrix, a positive multiple of a rank-one matrix.
    pub(crate) fn remove(&mut self, at: usize) -> Result<(), Lost> {
        self.rows.remove(at);
        let mut weight = self.pivots.remove(at);
        self.reciprocals.remove(at);
        let mut v: Vec<_> = self.rows[at..]
            .iter_mut()
            .map(|row| row.remove(at))
            .collect();
        for k in at..self.rows.len() {
            let first = v[k - at].clone();
            if first.is_exact_zero() {
                continue;
            }
            let share = weight.mul(&first);
            let pivot = self.pivots[k].add(&share.mul(&first));
            let reciprocal = pivot.recip()?;
            let factor = share.mul(&reciprocal);
            weight = weight.mul(&self.pivots[k]).mul(&reciprocal);
            (self.pivots[k], self.reciprocals[k]) = (pivot, reciprocal);
            for (value, row) in v[k - at + 1..].iter_mut().zip(&mut self.rows[k + 1..]) {
                *value = value.sub(&first.mul(&row[k]));
                row[k] = row[k].add(&factor.mul(value));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modular::Primes;
    use num_traits::{Signed, Zero};

    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        /// A finite number with a magnitude near one, or of any size.
        fn real(&mut self) -> f64 {
            loop {
                let bits = self.next();
                let near = (bits & !(0x7ff << 52)) | ((1015 + (self.next() % 16)) << 52);
                let value = f64::from_bits(if self.next().is_multiple_of(4) {
                    bits
                } else {
                    near
                });
                if value.is_finite() {
                    return if self.next().is_multiple_of(16) {
                        0.0
                    } else {
                        value
                    };
                }
            }
        }
    }

    /// The exact value lies within the error bound, and the sign is that of the
    /// exact value where it is given.
    fn check<const L: usize>(value: &Wide<L>, exact: &BigRational) {
        let two = BigRational::from_integer(2.into());
        let mut center = BigRational::zero();
        for &limb in value.limbs.iter().rev() {
            center = center * BigRational::from_integer((1u128 << 64).into())
                + BigRational::from_integer(limb.into());
        }
        let unit = two.pow(i32::try_from(value.exponent).unwrap());
        center = center / two.pow(64 * L as i32) * &unit;
        if value.negative {
            center = -center;
        }
        let bound = BigRational::from_float(value.error.min(f64::MAX)).unwrap() * unit
            / two.pow(32 * L as i32);
        assert!((center - exact).abs() <= bound, "{value:?} {exact}");
        if let Ok(sign) = value.sign() {
            assert_eq!(sign, exact.cmp(&BigRational::zero()));
        }
    }

    fn operations_enclose_the_exact_value<const L: usize>() {
        let mut random = Random(L as u64);
        let field = Primes::of([]).field();
        for _ in 0..1000 {
            let mut value = Wide::<L>::new(1.0, &field);
            let mut exact = BigRational::from_float(1.0).unwrap();
            for _ in 0..8 {
                let real = random.real();
                let (w, r) = (
                    Wide::new(real, &field),
                    BigRational::from_float(real).unwrap(),
                );
                (value, exact) = match random.next() % 5 {
                    0 => (value.add(&w), exact + r),
                    1 => (w.sub(&value), r - exact),
                    2 => (value.mul(&w), exact * r),
                    3 if !exact.is_zero() => match value.recip() {
                        Ok(reciprocal) => (reciprocal, exact.recip()),
                        Err(Lost) => break,
                    },
                    _ => (value.mul(&value).add(&w), &exact * &exact + r),
                };
                check(&value, &exact);
                if value.exponent.abs() > 4000 {
                    break;
                }
            }
        }
    }

    #[test]
    fn wide_operations_enclose_the_exact_value() {
        operations_enclose_the_exact_value::<4>();
        operations_enclose_the_exact_value::<8>();
        operations_enclose_the_exact_value::<16>();
        operations_enclose_the_exact_value::<30>();
    }

    fn products_with_reciprocals_cancel<N: Number>() {
        let field = Primes::of([]).field();
        let new = |value| N::new(value, &field);
        let one = new(1.0);
        let third = new(3.0).recip().ok().unwrap();
        // 1 - 3 / 3 is zero although a reciprocal can be rounded.
        let rest = one.sub(&third.mul(&new(3.0)));
        assert_eq!(rest.sign(), Ok(Ordering::Equal));
        let tiny = new(f64::from_bits(1));
        assert_eq!(rest.add(&tiny).sign(), Ok(Ordering::Greater));
        assert_eq!(third.order(&new(1.0 / 3.0)), Ok(Ordering::Greater));
        assert_eq!(rest.sub(&tiny.mul(&tiny)).sign(), Ok(Ordering::Less));
    }

    #[test]
    fn reciprocals_cancel_exactly() {
        products_with_reciprocals_cancel::<Wide<30>>();
        products_with_reciprocals_cancel::<Fraction>();
    }

    #[test]
    fn factors_follow_added_and_removed_rows() {
        let mut random = Random(9);
        let field = Primes::of([]).field();
        // The Gram matrix of integer vectors with one dependent vector.
        let mut vectors: Vec<Vec<f64>> = (0..6)
            .map(|_| (0..7).map(|_| (random.next() % 9) as f64 - 4.0).collect())
            .collect();
        vectors.push(
            vectors[0]
                .iter()
                .zip(&vectors[3])
                .map(|(a, b)| a - b)
                .collect(),
        );
        let gram = |i: usize, j: usize| {
            let product = vectors[i].iter().zip(&vectors[j]).map(|(a, b)| a * b).sum();
            Wide::<4>::new(product, &field)
        };
        let mut factor = Ldl::new();
        let mut set: Vec<usize> = Vec::new();
        let border = |factor: &Ldl<Wide<4>>, set: &[usize], i: usize| {
            factor.border(set.iter().map(|&j| gram(i, j)).collect(), gram(i, i))
        };
        for i in 0..6 {
            let next = border(&factor, &set, i);
            factor.push(next).unwrap();
            set.push(i);
        }
        let last = border(&factor, &set, 6);
        assert_eq!(last.pivot.sign(), Ok(Ordering::Equal));
        factor.remove(3).unwrap();
        set.remove(3);
        let last = border(&factor, &set, 6);
        assert_eq!(last.pivot.sign(), Ok(Ordering::Greater));
        factor.push(last).unwrap();
        set.push(6);
        let mut x: Vec<_> = (0..set.len())
            .map(|i| Wide::new(i as f64, &field))
            .collect();
        factor.solve(&mut x);
        for (i, &row) in set.iter().enumerate() {
            let product =
                (set.iter().zip(&x)).fold(Wide::ZERO, |sum, (&j, x)| sum.add(&gram(row, j).mul(x)));
            assert_eq!(
                product.order(&Wide::new(i as f64, &field)),
                Ok(Ordering::Equal)
            );
        }
    }
}
