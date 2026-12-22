//! Residues of the ARAIM quantities: whether two exact numbers are equal.
//!
//! No number of digits shows that two numbers are equal. This type computes
//! them modulo three primes instead, with the same linear algebra as the types
//! with bounds, and two numbers with different residues are not equal.
//!
//! ## What has a residue
//!
//! The inputs are doubles, which are rational numbers, and the sines and cosines
//! of angles that are doubles. Every such angle is a whole multiple `n` of
//! `2^-1074`, so with `z = exp(i 2^-1074)`
//!
//! ```text
//! sin = (z^n - z^-n) / (2 i),    cos = (z^n + z^-n) / 2
//! ```
//!
//! and everything that sums, products and quotients make of the inputs is a
//! rational function of `z`. By the theorem of Lindemann `z` is transcendental,
//! so two of these numbers are equal exactly when their functions are. The
//! functions are evaluated at a fixed element of the field instead of `z`:
//!
//! - Equal numbers have equal residues, whatever the element is.
//! - For different numbers the residues agree by chance only: about once in
//!   `2^186` with three primes near `2^62`, taking the residues as random.
//!
//! The element has the order `q`, where the prime is `4 q + 1` and `q` is prime
//! as well. Its powers are distinct for all doubles up to a turn count of `q`,
//! and `i` exists because the prime is 1 modulo 4.
//!
//! A divisor that is not zero may have the residue zero, about once in `2^62`.
//! The residue modulo this prime is then unknown, and the two others decide.

use super::exact::{Arithmetic, Undecided};

/// The integers modulo a prime `p < 2^62` in Montgomery form.
struct Field {
    p: u64,
    /// `-1 / p` modulo `2^64`.
    negated_inverse: u64,
    /// `2^64` and `2^128` modulo `p`.
    one: u64,
    square_of_radix: u64,
    /// 1/2.
    half: u64,
    /// A root of -1.
    i: u64,
    /// The element that stands for `exp(i 2^-1074)`, of order `(p - 1) / 4`.
    z: u64,
}

const FIELDS: [Field; 3] = [
    Field::new(0x3fff_ffff_ffff_f9c5, 0x26dd_82af_14df_f37c),
    Field::new(0x3fff_ffff_ffff_f58d, 0x2408_1c5d_7f7b_0010),
    Field::new(0x3fff_ffff_ffff_e555, 0x3a9f_1eb1_bf6d_18f6),
];

/// Stands for a residue that is not known.
const UNKNOWN: u64 = u64::MAX;

impl Field {
    /// For the prime `p` with the root `i` of -1.
    const fn new(p: u64, i: u64) -> Self {
        let mut inverse = p;
        let mut step = 0;
        while step < 5 {
            inverse = inverse.wrapping_mul(2_u64.wrapping_sub(p.wrapping_mul(inverse)));
            step += 1;
        }
        let one = ((1_u128 << 64) % p as u128) as u64;
        let mut field = Self {
            p,
            negated_inverse: inverse.wrapping_neg(),
            one,
            square_of_radix: ((one as u128 * one as u128) % p as u128) as u64,
            half: 0,
            i: 0,
            z: 0,
        };
        field.half = field.times(p.div_ceil(2), field.square_of_radix);
        field.i = field.times(i, field.square_of_radix);
        // Any fourth power other than 1 will do; this one starts from the
        // digits of the golden ratio.
        let start = field.times(0x1e37_79b9_7f4a_7c15, field.square_of_radix);
        let square = field.times(start, start);
        field.z = field.times(square, square);
        field
    }

    #[inline(always)]
    const fn times(&self, a: u64, b: u64) -> u64 {
        let product = a as u128 * b as u128;
        let multiple = (product as u64).wrapping_mul(self.negated_inverse);
        let sum = ((product + multiple as u128 * self.p as u128) >> 64) as u64;
        if sum >= self.p {
            sum - self.p
        } else {
            sum
        }
    }

    #[inline(always)]
    fn plus(&self, a: u64, b: u64) -> u64 {
        let sum = a + b;
        if sum >= self.p {
            sum - self.p
        } else {
            sum
        }
    }

    #[inline(always)]
    fn negated(&self, a: u64) -> u64 {
        if a == 0 {
            0
        } else {
            self.p - a
        }
    }

    fn power(&self, base: u64, mut exponent: u64) -> u64 {
        let (mut result, mut square) = (self.one, base);
        while exponent > 0 {
            if exponent & 1 == 1 {
                result = self.times(result, square);
            }
            square = self.times(square, square);
            exponent >>= 1;
        }
        result
    }

    /// `1 / a`, or [`UNKNOWN`] for zero.
    fn inverse(&self, a: u64) -> u64 {
        if a == 0 {
            UNKNOWN
        } else {
            self.power(a, self.p - 2)
        }
    }

    fn integer(&self, value: u64) -> u64 {
        self.times(value % self.p, self.square_of_radix)
    }

    /// `2^exponent`.
    fn power_of_two(&self, exponent: i64) -> u64 {
        if exponent >= 0 {
            self.power(self.plus(self.one, self.one), exponent as u64)
        } else {
            self.power(self.half, exponent.unsigned_abs())
        }
    }

    fn double(&self, (negative, digits, exponent): (bool, u64, i64)) -> u64 {
        let magnitude = self.times(self.integer(digits), self.power_of_two(exponent));
        if negative {
            self.negated(magnitude)
        } else {
            magnitude
        }
    }

    /// `(sin, cos)` of an angle.
    fn sin_cos(&self, (negative, digits, exponent): (bool, u64, i64)) -> (u64, u64) {
        // The power of z, modulo its order q.
        let q = (self.p - 1) / 4;
        let modulo = |value: u128| (value % q as u128) as u64;
        let mut turns = modulo(digits as u128);
        for _ in 0..exponent + 1074 {
            turns = modulo(2 * turns as u128);
        }
        let power = self.power(self.z, turns);
        // The powers of z are not zero.
        let inverse = self.inverse(power);
        let cos = self.times(self.plus(power, inverse), self.half);
        // 1 / i = -i.
        let sin = self.times(self.plus(inverse, self.negated(power)), self.half);
        let sin = self.times(sin, self.i);
        (if negative { self.negated(sin) } else { sin }, cos)
    }
}

/// The sign, the digits and the exponent of a finite double.
fn parts(value: f64) -> (bool, u64, i64) {
    let bits = value.abs().to_bits();
    let (fraction, biased) = (bits & ((1 << 52) - 1), (bits >> 52) as i64);
    let (digits, exponent) = if biased == 0 {
        (fraction, -1074)
    } else {
        (fraction | (1 << 52), biased - 1075)
    };
    (value < 0.0, digits, exponent)
}

/// A number modulo three primes.
#[derive(Debug, Clone, Copy)]
pub(super) struct Residue([u64; 3]);

impl Residue {
    fn each(values: impl Fn(&Field, usize) -> u64) -> Self {
        Self(std::array::from_fn(|index| values(&FIELDS[index], index)))
    }

    #[inline(always)]
    fn with(self, rhs: Self, operation: impl Fn(&Field, u64, u64) -> u64) -> Self {
        Self::each(|field, index| {
            let (a, b) = (self.0[index], rhs.0[index]);
            if a == UNKNOWN || b == UNKNOWN {
                UNKNOWN
            } else {
                operation(field, a, b)
            }
        })
    }

    /// Whether two numbers are equal.
    pub(super) fn is_same(&self, rhs: &Self) -> Result<bool, Undecided> {
        let pairs = self.0.iter().zip(&rhs.0);
        let mut agreeing = 0;
        for (a, b) in pairs.filter(|(&a, &b)| a != UNKNOWN && b != UNKNOWN) {
            if a != b {
                return Ok(false);
            }
            agreeing += 1;
        }
        if agreeing >= 2 {
            Ok(true)
        } else {
            Err(Undecided)
        }
    }

    pub(super) fn is_zero(&self) -> Result<bool, Undecided> {
        self.is_same(&Self([0; 3]))
    }
}

impl Arithmetic for Residue {
    type Context = ();

    fn from_f64((): (), value: f64) -> Self {
        let parts = parts(value);
        Self::each(|field, _| field.double(parts))
    }

    fn sin_cos((): (), angle: f64) -> (Self, Self) {
        let parts = parts(angle);
        let both: [(u64, u64); 3] = std::array::from_fn(|index| FIELDS[index].sin_cos(parts));
        (Self(both.map(|pair| pair.0)), Self(both.map(|pair| pair.1)))
    }

    fn add(&self, rhs: &Self) -> Self {
        self.with(*rhs, |field, a, b| field.plus(a, b))
    }

    fn sub(&self, rhs: &Self) -> Self {
        self.with(*rhs, |field, a, b| field.plus(a, field.negated(b)))
    }

    fn mul(&self, rhs: &Self) -> Self {
        self.with(*rhs, |field, a, b| field.times(a, b))
    }

    fn div(&self, rhs: &Self) -> Self {
        self.with(*rhs, |field, a, b| match field.inverse(b) {
            UNKNOWN => UNKNOWN,
            inverse => field.times(a, inverse),
        })
    }

    fn quotients<const N: usize>(values: [Self; N], divisor: &Self) -> [Self; N] {
        let inverse = Self::from_f64((), 1.0).div(divisor);
        values.map(|value| value.mul(&inverse))
    }

    fn mul_f64(&self, rhs: f64) -> Self {
        self.mul(&Self::from_f64((), rhs))
    }

    fn neg(&self) -> Self {
        Self([0; 3]).sub(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn double(value: f64) -> Residue {
        Residue::from_f64((), value)
    }

    fn same(a: Residue, b: Residue) -> bool {
        a.is_same(&b).unwrap()
    }

    #[test]
    fn field_constants_are_what_they_stand_for() {
        for field in &FIELDS {
            assert_eq!(field.times(field.i, field.i), field.negated(field.one));
            assert_eq!(field.power(field.z, (field.p - 1) / 4), field.one);
            assert_ne!(field.z, field.one);
            assert_eq!(
                field.times(field.integer(7), field.inverse(field.integer(7))),
                field.one
            );
        }
    }

    #[test]
    fn doubles_and_their_quotients() {
        assert!(same(double(1.5).mul(&double(-0.75)), double(-1.125)));
        assert!(!same(double(1.0), double(1.0_f64.next_up())));
        // Far below what any fixed number of digits shows next to 1.
        let tiny = double(5.0e-324);
        assert!(!same(double(1.0).add(&tiny), double(1.0)));
        assert!(same(double(1.0).add(&tiny).sub(&double(1.0)), tiny));
        let third = double(1.0).div(&double(3.0));
        assert!(same(third.mul(&double(3.0)), double(1.0)));
        assert!(double(0.0).neg().is_zero().unwrap());
        assert_eq!(double(1.0).div(&double(0.0)).is_zero(), Err(Undecided));
    }

    #[test]
    fn sines_and_cosines_obey_their_identities_only() {
        for angle in [1.0, -0.7, 1.0e-300, 5.0e-324, 1.0e22] {
            let (sin, cos) = Residue::sin_cos((), angle);
            assert!(same(sin.square().add(&cos.square()), double(1.0)));
            assert!(!sin.is_zero().unwrap() && !cos.is_zero().unwrap());
            let (minus, same_cos) = Residue::sin_cos((), -angle);
            assert!(same(minus, sin.neg()) && same(same_cos, cos));
            if angle.abs() >= 1.0e-300 {
                let (twice, _) = Residue::sin_cos((), 2.0 * angle);
                assert!(same(twice, sin.mul(&cos).mul_f64(2.0)));
                let (next, _) = Residue::sin_cos((), angle.next_up());
                assert!(!same(next, sin));
            }
        }
        let (sin, cos) = Residue::sin_cos((), 0.0);
        assert!(sin.is_zero().unwrap() && same(cos, double(1.0)));
    }
}
