//! Arithmetic modulo a prime, for tests of zeros and exact solutions by lifting.
//!
//! A nonzero number that a prime divides is zero modulo that prime. The primes
//! are therefore a function of the data ([`Primes`]). There are about `2^52` of
//! them, of which at most `b / 62` divide a determinant of `b` bits, so that
//! data with a wrong zero for their own prime occur neither by chance nor by a
//! choice of numbers for a known prime. Results that follow from a zero are
//! still proven by other means before they are returned.

/// The integers modulo a prime between `2^62.9` and `2^63`. All numbers are in
/// Montgomery form, `x 2^64` for `x`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Field {
    prime: u64,
    /// `-prime^-1` modulo `2^64`.
    negative_inverse: u64,
    /// `2^128` modulo the prime.
    square: u64,
}

impl Field {
    /// A stand-in for numbers that take part in no operation.
    pub(crate) const NONE: Self = Self {
        prime: 0,
        negative_inverse: 0,
        square: 0,
    };

    /// The field of an odd number, whose size is given above.
    pub(crate) fn new(prime: u64) -> Self {
        let mut inverse = 1u64;
        for _ in 0..6 {
            inverse = inverse.wrapping_mul(2u64.wrapping_sub(prime.wrapping_mul(inverse)));
        }
        let one = (1u128 << 64) % u128::from(prime);
        Self {
            prime,
            negative_inverse: inverse.wrapping_neg(),
            square: (one * one % u128::from(prime)) as u64,
        }
    }

    #[inline]
    pub(crate) fn prime(&self) -> u64 {
        self.prime
    }

    /// The inverse of the prime modulo `2^64`.
    pub(crate) fn inverse_of_prime(&self) -> u64 {
        self.negative_inverse.wrapping_neg()
    }

    /// The number one, `2^64 - 2 prime`.
    #[inline]
    pub(crate) fn one(&self) -> u64 {
        self.prime.wrapping_mul(2).wrapping_neg()
    }

    /// `2^128` modulo the prime, which takes an integer to its Montgomery form.
    #[inline]
    pub(crate) fn square(&self) -> u64 {
        self.square
    }

    #[inline]
    pub(crate) fn mul(&self, a: u64, b: u64) -> u64 {
        let t = u128::from(a) * u128::from(b);
        let m = (t as u64).wrapping_mul(self.negative_inverse);
        let u = ((t + u128::from(m) * u128::from(self.prime)) >> 64) as u64;
        if u >= self.prime {
            u - self.prime
        } else {
            u
        }
    }

    #[inline]
    pub(crate) fn add(&self, a: u64, b: u64) -> u64 {
        let sum = a + b;
        if sum >= self.prime {
            sum - self.prime
        } else {
            sum
        }
    }

    #[inline]
    pub(crate) fn neg(&self, a: u64) -> u64 {
        if a == 0 {
            0
        } else {
            self.prime - a
        }
    }

    /// An integer modulo the prime, not in Montgomery form. The prime is more
    /// than a third of `2^64`.
    #[inline]
    pub(crate) fn reduce(&self, mut value: u64) -> u64 {
        while value >= self.prime {
            value -= self.prime;
        }
        value
    }

    pub(crate) fn encode(&self, value: u64) -> u64 {
        self.mul(self.reduce(value), self.square)
    }

    pub(crate) fn pow(&self, mut base: u64, mut exponent: u64) -> u64 {
        let mut power = self.one();
        while exponent > 0 {
            if exponent & 1 == 1 {
                power = self.mul(power, base);
            }
            base = self.mul(base, base);
            exponent >>= 1;
        }
        power
    }

    /// The inverse of a number that is not zero.
    pub(crate) fn invert(&self, a: u64) -> u64 {
        self.pow(a, self.prime - 2)
    }

    pub(crate) fn power_of_two(&self, exponent: i64) -> u64 {
        let one = self.one();
        let base = if exponent >= 0 {
            self.add(one, one)
        } else if one & 1 == 0 {
            one / 2
        } else {
            // Below 2^63 even without the reduction.
            one / 2 + self.prime / 2 + 1
        };
        self.pow(base, exponent.unsigned_abs())
    }

    /// `m 2^shift`.
    pub(crate) fn signed(&self, m: i64, shift: i64) -> u64 {
        let size = self.encode(m.unsigned_abs());
        let value = if shift == 0 {
            size
        } else {
            self.mul(size, self.power_of_two(shift))
        };
        if m < 0 {
            self.neg(value)
        } else {
            value
        }
    }

    /// The test of Miller and Rabin, which is exact below `2^64` for these bases.
    fn is_prime(&self) -> bool {
        const BASES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
        if BASES.iter().any(|base| self.prime.is_multiple_of(*base)) {
            return false;
        }
        let (one, minus_one) = (self.one(), self.neg(self.one()));
        let twos = (self.prime - 1).trailing_zeros();
        BASES.iter().all(|&base| {
            let mut x = self.pow(self.encode(base), (self.prime - 1) >> twos);
            if x == one || x == minus_one {
                return true;
            }
            (1..twos).any(|_| {
                x = self.mul(x, x);
                x == minus_one
            })
        })
    }
}

/// Primes that are a function of some data.
#[derive(Debug, Clone)]
pub(crate) struct Primes(u64);

impl Primes {
    pub(crate) fn of(data: impl IntoIterator<Item = u64>) -> Self {
        let mut state = 0x6a09_e667_f3bc_c908;
        for value in data {
            state = mix(state ^ value).wrapping_add(state.rotate_left(23));
        }
        Self(state)
    }

    pub(crate) fn of_numbers<'a>(numbers: impl IntoIterator<Item = &'a f64>) -> Self {
        Self::of(numbers.into_iter().map(|x| x.to_bits()))
    }

    /// The next prime.
    pub(crate) fn field(&mut self) -> Field {
        loop {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let field = Field::new((1 << 63) - 1 - 2 * (mix(self.0) >> 7));
            if field.is_prime() {
                return field;
            }
        }
    }
}

/// The output function of SplitMix64.
fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primality_is_that_of_known_numbers() {
        // 2^63 - d is prime for these d and for no other odd d up to the last.
        let differences = [25, 165, 259, 301, 375, 387, 391, 409, 457, 471];
        for d in (1..=471).step_by(2) {
            let field = Field::new((1 << 63) - d);
            assert_eq!(field.is_prime(), differences.contains(&d), "{d}");
        }
        // A product of two primes of similar size.
        assert!(!Field::new(3_037_000_493 * 3_036_999_991).is_prime());
    }

    #[test]
    fn residues_follow_integer_arithmetic() {
        let mut primes = Primes::of([1, 2, 3]);
        for _ in 0..20 {
            let field = primes.field();
            let p = u128::from(field.prime());
            assert!(p < 1 << 63 && p > (1 << 63) - (1 << 58));
            let plain = |x: u64| u128::from(field.mul(x, 1));
            assert_eq!(plain(field.one()), 1);
            for (a, b) in [(1u64, u64::MAX), (3, 5), (1 << 62, field.prime() - 1)] {
                let (x, y) = (field.encode(a), field.encode(b));
                assert_eq!(plain(field.mul(x, y)), u128::from(a) * u128::from(b) % p);
                assert_eq!(field.mul(x, field.invert(x)), field.one());
            }
            for exponent in [0, 1, 2, 63, 1074, 5000] {
                let (up, down) = (field.power_of_two(exponent), field.power_of_two(-exponent));
                assert_eq!(field.mul(up, down), field.one());
            }
            assert_eq!(plain(field.signed(-3, 2)), p - 12);
        }
    }

    #[test]
    fn each_datum_changes_the_primes() {
        let first = |data: &[f64]| Primes::of_numbers(data).field().prime();
        let mut seen = vec![first(&[]), first(&[0.0]), first(&[0.0, 0.0])];
        seen.extend([first(&[1.0, 2.0]), first(&[2.0, 1.0]), first(&[1.0])]);
        assert_eq!(first(&[1.0, 2.0]), seen[3]);
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), 6);
        let mut primes = Primes::of([]);
        assert_ne!(primes.field().prime(), primes.field().prime());
    }
}
