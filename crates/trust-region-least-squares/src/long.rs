//! Numbers of thousands of bits for exact decisions on data whose sizes differ
//! by hundreds of orders of magnitude.

use std::cmp::Ordering;

use num_bigint::{BigInt, Sign};

use crate::exact::{count_products, Lost, Number};
use crate::lifting::decompose;
use crate::modular::Field;

/// The number `x 2^e`, an upper bound with `x` in `[1/2, 1)` or zero.
#[derive(Debug, Clone, Copy)]
struct Bound {
    x: f64,
    e: i64,
}

impl Bound {
    const ZERO: Self = Self { x: 0.0, e: 0 };

    /// Covers the rounding of one operation.
    fn new(x: f64, e: i64) -> Self {
        if x == 0.0 {
            return Self::ZERO;
        }
        let (x, shift) = libm::frexp(x * (1.0 + 4.0 * f64::EPSILON));
        Self {
            x,
            e: e + i64::from(shift),
        }
    }

    /// The leading bits of an integer in units of `2^exponent`, rounded down,
    /// and one more in the last place for its upper bound.
    fn of(value: &BigInt, exponent: i64) -> (Self, Self) {
        let shift = (value.bits() as i64 - 52).max(0);
        let digits = (value.magnitude() >> shift as u64).iter_u64_digits().next();
        let digits = digits.unwrap_or(0) as f64;
        let bound = |digits: f64| {
            let (x, e) = libm::frexp(digits);
            Self {
                x,
                e: exponent + shift + i64::from(e),
            }
        };
        let above = if shift == 0 { digits } else { digits + 1.0 };
        (bound(digits), bound(above))
    }

    fn add(self, other: Self) -> Self {
        if self.x == 0.0 {
            return other;
        }
        if other.x == 0.0 {
            return self;
        }
        let (a, b) = if self.e >= other.e {
            (self, other)
        } else {
            (other, self)
        };
        Self::new(a.x + libm::scalbn(b.x, -(a.e - b.e).min(100) as i32), a.e)
    }

    fn mul(self, other: Self) -> Self {
        Self::new(self.x * other.x, self.e + other.e)
    }

    /// Whether this is less than the other number.
    fn is_below(self, other: Self) -> bool {
        other.x != 0.0 && (self.x == 0.0 || (self.e, self.x) < (other.e, other.x))
    }
}

/// The number `mid 2^exponent` with at most `BITS` bits, a bound of its error,
/// and the residue of its exact value modulo a prime. The rules for zeros are
/// those of [`Wide`](crate::exact::Wide).
#[derive(Debug, Clone)]
pub(crate) struct Long<const BITS: u64, const TRUST: bool = true> {
    mid: BigInt,
    exponent: i64,
    error: Bound,
    residue: u64,
    field: Field,
}

impl<const BITS: u64, const TRUST: bool> Long<BITS, TRUST> {
    /// Drop the bits beyond the precision. A value that the error bound and the
    /// residue both admit as zero becomes zero.
    fn rounded(mut self) -> Self {
        let drop = self.mid.bits().saturating_sub(BITS);
        if drop > 0 {
            self.mid >>= drop;
            self.exponent += drop as i64;
            self.error = self.error.add(Bound::new(1.0, self.exponent));
        }
        if TRUST && self.residue == 0 && !self.error.is_below(self.size().0) {
            return Self::zero();
        }
        self
    }

    /// The bounds of the size of the middle.
    fn size(&self) -> (Bound, Bound) {
        Bound::of(&self.mid, self.exponent)
    }

    /// The exponent of the leading bit.
    fn top(&self) -> i64 {
        self.exponent + self.mid.bits() as i64
    }
}

impl<const BITS: u64, const TRUST: bool> Number for Long<BITS, TRUST> {
    type Proven = Long<BITS, false>;

    fn zero() -> Self {
        Self {
            mid: BigInt::ZERO,
            exponent: 0,
            error: Bound::ZERO,
            residue: 0,
            field: Field::NONE,
        }
    }

    fn new(value: f64, field: &Field) -> Self {
        let (m, exponent) = decompose(value);
        if m == 0 {
            return Self::zero();
        }
        Self {
            mid: m.into(),
            exponent,
            error: Bound::ZERO,
            residue: field.signed(m, exponent),
            field: *field,
        }
    }

    fn is_exact_zero(&self) -> bool {
        self.error.x == 0.0 && self.mid.sign() == Sign::NoSign
    }

    fn is_loose(&self) -> bool {
        let (_, mut size) = self.size();
        size.e -= (BITS / 2) as i64;
        size.is_below(self.error)
    }

    fn neg(mut self) -> Self {
        self.mid = -self.mid;
        self.residue = self.field.neg(self.residue);
        self
    }

    fn add(&self, other: &Self) -> Self {
        if self.is_exact_zero() {
            return other.clone();
        }
        if other.is_exact_zero() {
            return self.clone();
        }
        let residue = self.field.add(self.residue, other.residue);
        let error = self.error.add(other.error);
        let (a, b) = if self.top() >= other.top() {
            (self, other)
        } else {
            (other, self)
        };
        // A middle of zero has no leading bit, whatever its exponent is.
        let sum = if a.mid.sign() == Sign::NoSign {
            Self { error, ..b.clone() }
        } else if b.mid.sign() == Sign::NoSign {
            Self { error, ..a.clone() }
        } else if a.top() - b.top() > BITS as i64 + 1 {
            Self {
                error: error.add(b.size().1),
                ..a.clone()
            }
        } else {
            let exponent = a.exponent.min(b.exponent);
            let part = |x: &Self| &x.mid << (x.exponent - exponent) as u64;
            Self {
                mid: part(a) + part(b),
                exponent,
                error,
                ..a.clone()
            }
        };
        Self { residue, ..sum }.rounded()
    }

    fn mul(&self, other: &Self) -> Self {
        if self.is_exact_zero() || other.is_exact_zero() {
            return Self::zero();
        }
        count_products((self.mid.bits() / 64 + 1) * (other.mid.bits() / 64 + 1));
        let (a, b) = (self.size().1, other.size().1);
        Self {
            mid: &self.mid * &other.mid,
            exponent: self.exponent + other.exponent,
            error: (a.mul(other.error))
                .add(b.mul(self.error))
                .add(self.error.mul(other.error)),
            residue: self.field.mul(self.residue, other.residue),
            field: self.field,
        }
        .rounded()
    }

    fn recip(&self) -> Result<Self, Lost> {
        let (least, _) = self.size();
        let mut quarter = least;
        quarter.e -= 2;
        if (TRUST && self.residue == 0) || !self.error.is_below(quarter) {
            return Err(Lost);
        }
        let shift = BITS + self.mid.bits();
        let mid = (BigInt::from(1u8) << shift) / &self.mid;
        let exponent = -(shift as i64) - self.exponent;
        // The distance of `1 / (x + d)` to `1 / x` is below `2 |d| / x²`.
        let inverse = Bound::new(1.0 / least.x, -least.e);
        let mut change = self.error.mul(inverse).mul(inverse);
        change.e += i64::from(change.x != 0.0);
        Ok(Self {
            mid,
            exponent,
            error: change.add(Bound::new(1.0, exponent)),
            residue: self.field.invert(self.residue),
            field: self.field,
        })
    }

    fn sign(&self) -> Result<Ordering, Lost> {
        if self.is_exact_zero() {
            Ok(Ordering::Equal)
        } else if self.error.is_below(self.size().0) {
            Ok(self.mid.cmp(&BigInt::ZERO))
        } else {
            Err(Lost)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modular::Primes;
    use num_rational::BigRational;
    use num_traits::{Signed, Zero};

    fn power(e: i64) -> BigRational {
        let two = BigRational::from_integer(2.into());
        two.pow(i32::try_from(e).unwrap())
    }

    fn check<const BITS: u64>(value: &Long<BITS>, exact: &BigRational) {
        let mid = BigRational::from_integer(value.mid.clone()) * power(value.exponent);
        let error = BigRational::from_float(value.error.x).unwrap() * power(value.error.e);
        assert!((mid - exact).abs() <= error, "{value:?} {exact}");
        assert!(value.mid.bits() <= BITS + 2);
        if let Ok(sign) = value.sign() {
            assert_eq!(sign, exact.cmp(&BigRational::zero()));
        }
    }

    #[test]
    fn long_operations_enclose_the_exact_value() {
        let field = Primes::of([]).field();
        let mut state = 1u64;
        let mut next = || {
            state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(11);
            state >> 20
        };
        for _ in 0..400 {
            let mut value = Long::<128>::new(1.0, &field);
            let mut exact = BigRational::from_integer(1.into());
            for _ in 0..12 {
                // Sizes near one mostly, and any size.
                let spread = if next().is_multiple_of(4) { 600 } else { 8 };
                let real = libm::scalbn(
                    (next() % 65536) as f64 - 32768.0,
                    (next() % (2 * spread)) as i32 - spread as i32,
                );
                let (x, r) = (
                    Long::new(real, &field),
                    BigRational::from_float(real).unwrap(),
                );
                (value, exact) = match next() % 5 {
                    0 => (value.add(&x), exact + r),
                    1 => (x.sub(&value), r - exact),
                    2 => (value.mul(&x), exact * r),
                    3 if !exact.is_zero() => match value.recip() {
                        Ok(reciprocal) => (reciprocal, exact.recip()),
                        Err(Lost) => break,
                    },
                    _ => (value.mul(&value).add(&x), &exact * &exact + r),
                };
                check(&value, &exact);
                if value.top().abs() > 4000 {
                    break;
                }
            }
        }
    }

    #[test]
    fn long_reciprocals_cancel_exactly() {
        let field = Primes::of([]).field();
        let new = |value| Long::<256>::new(value, &field);
        let rest = new(1.0).sub(&new(3.0).recip().unwrap().mul(&new(3.0)));
        assert_eq!(rest.sign(), Ok(Ordering::Equal));
        let tiny = new(f64::from_bits(1));
        assert_eq!(rest.add(&tiny).sign(), Ok(Ordering::Greater));
        // A sum beyond the precision keeps the larger number.
        let sum = new(1.0).add(&tiny);
        assert_eq!(sum.sign(), Ok(Ordering::Greater));
        let lost = sum.sub(&new(1.0));
        assert_eq!(lost.sign(), Err(Lost));
        // Neither order loses a number beside a middle of zero.
        for value in [0.25, -0.25, 8.0] {
            let sign = value.partial_cmp(&0.0).unwrap();
            assert_eq!(lost.add(&new(value)).sign(), Ok(sign));
            assert_eq!(new(value).add(&lost).sign(), Ok(sign));
        }
    }
}
