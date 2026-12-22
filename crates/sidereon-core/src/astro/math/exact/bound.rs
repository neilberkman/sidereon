//! Upper bounds of errors.
//!
//! A bound may be too large but never too small. [`UpperBound`] has the only
//! operations on bounds, and its two types keep their contents private, so the
//! rule holds for every formula made of them:
//!
//! - The result of an operation is at least the exact result for its
//!   arguments. A computed result is enlarged by the factor `1 + 2^-45`, which
//!   is far more than the few roundings of `2^-53` in it.
//! - Zero means that there is no error. An operation gives zero only where its
//!   exact result is zero: what may have underflowed is enlarged by the least
//!   bound of the type.
//! - There is no NaN. What is not defined, such as zero times infinity, is
//!   infinite, and so is an overflow. An infinite bound decides nothing.
//! - A comparison answers yes only where it is certain.
//!
//! All operations grow with their arguments (a quotient falls with its
//! divisor), so a formula of bounds is a bound of the formula.

use std::fmt::Debug;

use super::wide::Wide;

/// On which side of a computed value the exact one lies.
///
/// `exp(-10^300)` is above zero by less than any number at hand. Its value is
/// zero with a bound, and the side says what the bound cannot: the exact value
/// is not zero. Only the bounds of wide numbers keep it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Side {
    /// On any side, or no error at all. This is what rounding leaves.
    Any,
    /// The exact value is larger, and not equal.
    Above,
    /// The exact value is smaller, and not equal.
    Below,
    /// Some of the error comes from numbers that are not equal to their values,
    /// but the side is not known.
    Lost,
}

impl Side {
    pub(super) fn opposite(self) -> Self {
        match self {
            Self::Above => Self::Below,
            Self::Below => Self::Above,
            other => other,
        }
    }
}

/// `1 + 2^-45`.
const UP: f64 = 1.0 + 1.0 / (1u64 << 45) as f64;
/// `1 - 2^-40`.
const DOWN: f64 = 1.0 - 1.0 / (1u64 << 40) as f64;
/// `2^-1000`: what the rounding of a few subnormal numbers may lose, and much
/// more.
const TINY: f64 = f64::from_bits(0x0170_0000_0000_0000);
/// `u^2 = 2^-106`.
const UNIT: f64 = f64::EPSILON * f64::EPSILON / 4.0;

/// An upper bound of a magnitude: zero, positive or infinite.
///
/// A `size` is the bound of the magnitude of a number, too large by a factor
/// below `1 + 2^-41`, so that it also serves as a lower bound where that is
/// asked for.
pub(crate) trait UpperBound: Copy + Debug {
    const ZERO: Self;
    const INFINITE: Self;

    /// A bound of `|x|`; infinite for NaN.
    fn of(x: f64) -> Self;
    fn plus(self, rhs: Self) -> Self;
    fn times(self, rhs: Self) -> Self;
    fn root(self) -> Self;
    /// The product with `2^power`.
    fn scaled(self, power: i32) -> Self;
    /// `self / (size - gap)`; infinite unless the size is certainly larger than
    /// the gap.
    fn over(self, size: Self, gap: Self) -> Self;
    fn larger(self, rhs: Self) -> Self;
    /// Whether a number of this size is certainly larger than the bound.
    fn is_exceeded_by(self, size: Self) -> bool;
    fn is_zero(self) -> bool;
    fn is_infinite(self) -> bool;

    /// The side of the exact value, for a type that keeps it.
    #[inline(always)]
    fn side(self) -> Side {
        Side::Any
    }
    #[inline(always)]
    fn with_side(self, _: Side) -> Self {
        self
    }

    /// `(a + da) db + b da + own`, for a product of numbers of the sizes `a` and
    /// `b` with the errors `da` and `db`, whose own rounding adds `own`.
    #[inline(always)]
    fn of_product(own: Self, (a, da): (Self, Self), (b, db): (Self, Self)) -> Self {
        a.plus(da).times(db).plus(b.times(da)).plus(own)
    }

    /// `da/(b - db) + q (db/(b - db)) + own`, for a quotient of the size `q` by a
    /// number of the size `b`, with the errors `da` of the dividend and `db` of
    /// the divisor.
    #[inline(always)]
    fn of_quotient(own: Self, q: Self, da: Self, (b, db): (Self, Self)) -> Self {
        da.over(b, db).plus(q.times(db.over(b, db))).plus(own)
    }

    /// `1.001 (|x|/r dy + |y|/r dx)/r` for the angle of a point `(x, y)` whose
    /// larger coordinate has the size `r`.
    #[inline(always)]
    fn of_angle(r: Self, (y, dy): (Self, Self), (x, dx): (Self, Self)) -> Self {
        let part = |x: Self| x.over(r, Self::ZERO);
        let sine = part(x).times(part(dy)).plus(part(y).times(part(dx)));
        sine.times(Self::of(1.001))
    }
}

/// `x 2^power`, rounded only if it is subnormal.
#[inline(always)]
pub(super) fn times_power_of_two(x: f64, power: i32) -> f64 {
    if power.unsigned_abs() <= 1000 {
        x * f64::from_bits(((1023 + i64::from(power)) as u64) << 52)
    } else {
        libm::scalbn(x, power)
    }
}

/// The bound of a double-double: a double that is never NaN.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Narrow(f64);

/// [`TINY`], if something may have been lost.
#[inline(always)]
fn lost(possible: bool) -> f64 {
    if possible {
        TINY
    } else {
        0.0
    }
}

impl Narrow {
    /// The bound for a computed nonnegative number, the only way to make one.
    #[inline(always)]
    fn up(x: f64) -> Self {
        // The minimum of NaN and a number is the number.
        Self((x * UP).min(f64::INFINITY))
    }

    #[inline(always)]
    pub(super) fn get(self) -> f64 {
        self.0
    }

    /// `units` times `2^-106` of `|x|`, and [`TINY`] if the operation can round,
    /// as it can unless an argument is zero.
    #[inline(always)]
    pub(super) fn rounding(units: f64, x: f64, can_round: bool) -> Self {
        Self::up(units * UNIT * x.abs() + lost(can_round))
    }

    /// [`Narrow::rounding`] for a sum `v` and the errors of its terms.
    ///
    /// The error of a sum of doubles is a multiple of the least double. So where
    /// `units * UNIT * |v|` is rounded to such a multiple, even to zero, it does
    /// not fall below the error.
    #[inline(always)]
    pub(super) fn of_sum(units: f64, v: f64, da: Self, db: Self) -> Self {
        Self::up(units * UNIT * v.abs() + (da.0 + db.0))
    }

    /// The rounding error of `units` of the value `v` of a function, which is
    /// zero only where the function is, and the error `inherited`.
    #[inline(always)]
    pub(super) fn of_function(units: f64, v: f64, inherited: Self) -> Self {
        Self::up(units * UNIT * v.abs() + (inherited.0 + lost(v != 0.0)))
    }

    /// The rounding error of `units` of the root `v > 0` of a number with the
    /// error `d`, and `d/v`.
    #[inline(always)]
    pub(super) fn of_root(units: f64, v: f64, d: Self) -> Self {
        Self::up(units * UNIT * v + (d.0 / v + TINY))
    }

    /// [`Narrow::of_function`] for the inherited error `d (|slope| + d)`, where `slope` itself
    /// has an error below `2^-90`.
    #[inline(always)]
    pub(super) fn of_function_with_slope(units: f64, v: f64, slope: f64, d: Self) -> Self {
        // 2^-90.
        const MARGIN: f64 = f64::from_bits(0x3a50_0000_0000_0000);
        let inherited = d.0 * (slope.abs() + (d.0 + MARGIN)) + TINY;
        Self::up(units * UNIT * v.abs() + inherited)
    }

    /// The same for the inherited error `(|v| + more) (d + d^2)`, for `d <= 1`.
    ///
    /// The rounding error in this `|v|` and what underflows in `d^2` are below
    /// `2^-90` of the other terms.
    #[inline(always)]
    pub(super) fn of_growing_function(units: f64, v: f64, more: f64, d: Self) -> Self {
        let inherited = (v.abs() + more) * (d.0 + d.0 * d.0);
        Self::up(units * UNIT * v.abs() + (inherited + 4.0 * TINY))
    }

    /// [`UpperBound::of_product`] for the product `v` of `a` and `b`, with the
    /// rounding error of `units`.
    #[inline(always)]
    pub(super) fn of_rounded_product(units: f64, v: f64, a: (f64, Self), b: (f64, Self)) -> Self {
        let ((a, da), (b, db)) = ((a.0.abs(), a.1 .0), (b.0.abs(), b.1 .0));
        let most = a + da;
        let lost = lost(most > 0.0 && b + db > 0.0);
        Self::up((most * db + b * da) + (units * UNIT * v.abs() + lost))
    }

    /// [`UpperBound::of_quotient`] for the quotient `v` by `b`, with the rounding
    /// error of `units` if the dividend is not zero.
    ///
    /// The reciprocal is a normal number or, for `rest` from `2^1022`, has 50
    /// bits; for `rest` below `2^-1024` it is infinite.
    #[inline(always)]
    pub(super) fn of_rounded_quotient(
        units: f64,
        (v, dividend): (f64, f64),
        da: Self,
        (b, db): (f64, Self),
    ) -> Self {
        let rest = b.abs() * DOWN - db.0 * UP;
        if !(rest > 0.0 && rest < f64::INFINITY) {
            return Self::INFINITE;
        }
        let reciprocal = 1.0 / rest;
        // What underflows in the product is far below the other term.
        let relative = units * UNIT + db.0 * reciprocal;
        let lost = lost(dividend != 0.0 || da.0 > 0.0);
        Self::up(v.abs() * relative + (da.0 * reciprocal + lost))
    }

    /// `2^exponent`, for exponents from -1000.
    #[inline(always)]
    pub(super) fn power_of_two(exponent: i32) -> Self {
        Self::up(times_power_of_two(1.0, exponent) + TINY)
    }
}

impl UpperBound for Narrow {
    const ZERO: Self = Self(0.0);
    const INFINITE: Self = Self(f64::INFINITY);

    #[inline(always)]
    fn of(x: f64) -> Self {
        Self::up(x.abs())
    }
    /// A sum of doubles does not underflow, and the sum of two bounds is not
    /// NaN.
    #[inline(always)]
    fn plus(self, rhs: Self) -> Self {
        Self((self.0 + rhs.0) * UP)
    }
    #[inline(always)]
    fn times(self, rhs: Self) -> Self {
        Self::up(self.0 * rhs.0 + lost(self.0 > 0.0 && rhs.0 > 0.0))
    }
    #[inline(always)]
    fn root(self) -> Self {
        Self::up(self.0.sqrt())
    }
    #[inline(always)]
    fn scaled(self, power: i32) -> Self {
        Self::up(times_power_of_two(self.0, power) + lost(self.0 > 0.0))
    }
    #[inline(always)]
    fn over(self, size: Self, gap: Self) -> Self {
        let rest = size.0 * DOWN - gap.0 * UP;
        if rest > 0.0 && rest < f64::INFINITY {
            Self::up(self.0 / rest + lost(self.0 > 0.0))
        } else {
            Self::INFINITE
        }
    }
    #[inline(always)]
    fn larger(self, rhs: Self) -> Self {
        // Neither is NaN.
        if self.0 < rhs.0 {
            rhs
        } else {
            self
        }
    }
    #[inline(always)]
    fn is_exceeded_by(self, size: Self) -> bool {
        self.0 < size.0 * DOWN && size.0 < f64::INFINITY
    }
    #[inline(always)]
    fn is_zero(self) -> bool {
        self.0 == 0.0
    }
    #[inline(always)]
    fn is_infinite(self) -> bool {
        self.0 == f64::INFINITY
    }

    /// The general form with one division, rounded up once. The factors that
    /// may underflow are multiplied by numbers of at most 1.
    #[inline(always)]
    fn of_angle(r: Self, (y, dy): (Self, Self), (x, dx): (Self, Self)) -> Self {
        let reciprocal = 1.0 / (r.0 * DOWN);
        let part = |x: Self| x.0 * reciprocal;
        let sine = part(x) * part(dy) + part(y) * part(dx);
        Self::up(sine * 1.001 + lost(dx.0 > 0.0 || dy.0 > 0.0))
    }
}

/// The bound of a wide number: `m 2^e` with `m` in `[1, 2)`, or `m` zero or
/// infinite. The exponents reach from `-2^61` to `2^61`, those of the wide numbers
/// only to `2^60` in magnitude. So the size of a number is never moved to an end
/// of the range, and stays a lower bound as well.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Scaled {
    m: f64,
    e: i64,
    side: Side,
}

impl Scaled {
    const LEAST: i64 = -(1 << 61);
    const LARGEST: i64 = 1 << 61;

    /// The bound for the computed nonnegative number `m 2^e`, the only way to
    /// make one. `m` is a normal number or zero, or not finite.
    pub(super) fn new(m: f64, e: i64) -> Self {
        if m == 0.0 {
            return Self::ZERO;
        }
        let m = m * UP;
        // False for NaN.
        if !(m > 0.0 && m < f64::INFINITY) {
            return Self::INFINITE;
        }
        let exponent = i64::from(libm::ilogb(m));
        let e = e.saturating_add(exponent);
        if e > Self::LARGEST {
            return Self::INFINITE;
        }
        if e < Self::LEAST {
            return Self {
                m: 1.0,
                e: Self::LEAST,
                side: Side::Any,
            };
        }
        Self {
            m: libm::scalbn(m, -exponent as i32),
            e,
            side: Side::Any,
        }
    }

    /// As a wide number: not smaller, equal within its range, and NaN if it is
    /// infinite.
    pub(super) fn to_wide<const N: usize>(self) -> Wide<N> {
        Wide::from_f64(self.m).scale(self.e.max(-Wide::<N>::EXPONENT_LIMIT))
    }

    /// The bound `result` of an operation on `self` and `rhs`, which does not
    /// keep the side.
    fn side_of(self, rhs: Self, result: Self) -> Self {
        if self.side == Side::Any && rhs.side == Side::Any {
            result
        } else {
            result.with_side(Side::Lost)
        }
    }

    /// `x 2^(from - to)`, where a distance of more than 200 is taken as 200.
    /// For a sum that is too large, for a difference too much is taken off.
    fn aligned(m: f64, from: i64, to: i64) -> f64 {
        libm::scalbn(m, -(to - from).min(200) as i32)
    }
}

impl UpperBound for Scaled {
    const ZERO: Self = Self {
        m: 0.0,
        e: 0,
        side: Side::Any,
    };
    const INFINITE: Self = Self {
        m: f64::INFINITY,
        e: 0,
        side: Side::Any,
    };

    fn of(x: f64) -> Self {
        if x.abs() < 1.0 {
            // As a normal number.
            Self::new(libm::scalbn(x.abs(), 100), -100)
        } else if x.abs() > 1.0 {
            // As a number that can be enlarged. Infinity stays what it is.
            Self::new(libm::scalbn(x.abs(), -100), 100)
        } else {
            Self::new(x.abs(), 0)
        }
    }
    /// The sum of two errors has their side if it is the same, and otherwise a
    /// lost one.
    fn plus(self, rhs: Self) -> Self {
        if self.m == 0.0 || rhs.m == f64::INFINITY {
            return rhs;
        }
        if rhs.m == 0.0 || self.m == f64::INFINITY {
            return self;
        }
        let (large, small) = if self.e < rhs.e {
            (rhs, self)
        } else {
            (self, rhs)
        };
        let side = if self.side == rhs.side {
            self.side
        } else {
            Side::Lost
        };
        let sum = large.m + Self::aligned(small.m, small.e, large.e);
        Self::new(sum, large.e).with_side(side)
    }
    /// The exponents are at most `2^61` in magnitude.
    fn times(self, rhs: Self) -> Self {
        // Zero times infinity is NaN here, and infinite then.
        self.side_of(rhs, Self::new(self.m * rhs.m, self.e + rhs.e))
    }
    fn root(self) -> Self {
        let odd = self.e.rem_euclid(2);
        let root = Self::new((self.m * (1 + odd) as f64).sqrt(), (self.e - odd) / 2);
        self.side_of(self, root)
    }
    fn scaled(self, power: i32) -> Self {
        Self::new(self.m, self.e + i64::from(power)).with_side(self.side)
    }
    fn over(self, size: Self, gap: Self) -> Self {
        if !gap.is_exceeded_by(size) {
            return Self::INFINITE;
        }
        let whole_gap = gap;
        // The gap has the smaller exponent, or the same.
        let gap = if gap.m == 0.0 {
            0.0
        } else {
            Self::aligned(gap.m, gap.e, size.e)
        };
        let rest = size.m * DOWN - gap * UP;
        if rest > 0.0 {
            let quotient = Self::new(self.m / rest, self.e - size.e);
            self.side_of(whole_gap, quotient)
        } else {
            Self::INFINITE
        }
    }
    fn larger(self, rhs: Self) -> Self {
        let order = |x: Self| (x.m == f64::INFINITY, x.m != 0.0, x.e, x.m);
        let larger = if order(self) < order(rhs) { rhs } else { self };
        if self.side == rhs.side {
            larger
        } else {
            larger.with_side(Side::Lost)
        }
    }
    fn is_exceeded_by(self, size: Self) -> bool {
        if size.m == 0.0 || size.m == f64::INFINITY || self.m == f64::INFINITY {
            return false;
        }
        if self.m == 0.0 {
            return true;
        }
        // The low end of the size.
        let low = size.m * DOWN;
        (self.e, self.m)
            < if low < 1.0 {
                (size.e - 1, 2.0 * low)
            } else {
                (size.e, low)
            }
    }
    fn is_zero(self) -> bool {
        self.m == 0.0
    }
    fn is_infinite(self) -> bool {
        self.m == f64::INFINITY
    }
    fn side(self) -> Side {
        self.side
    }
    /// Without an error there is no side.
    fn with_side(self, side: Side) -> Self {
        if self.m == 0.0 {
            return self;
        }
        Self { side, ..self }
    }
}

#[cfg(test)]
mod tests {
    use std::fmt::Debug;

    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::{One, Zero};

    use super::super::bounded::Kernel;
    use super::{Narrow, Scaled, Side, UpperBound, Wide};

    /// A bound as a rational number; none if it is infinite.
    trait Exact: UpperBound {
        /// The largest double that has a finite bound.
        const LAST: f64;
        fn exact(self) -> Option<BigRational>;
    }

    impl Exact for Narrow {
        const LAST: f64 = f64::from_bits(0x7fef_ffff_ffff_feff);
        fn exact(self) -> Option<BigRational> {
            assert!(self.0 >= 0.0, "{self:?}");
            BigRational::from_float(self.0)
        }
    }

    impl Exact for Scaled {
        const LAST: f64 = f64::MAX;
        fn exact(self) -> Option<BigRational> {
            assert!(self.m == 0.0 || self.m >= 1.0, "{self:?}");
            let m = BigRational::from_float(self.m)?;
            assert!(self.e.abs() < 20_000, "{self:?}");
            let power = BigRational::from(BigInt::one() << self.e.unsigned_abs());
            Some(if self.e < 0 { m / power } else { m * power })
        }
    }

    const NUMBERS: [f64; 24] = [
        0.0,
        5.0e-324,
        1.5e-323,
        1.0e-310,
        f64::MIN_POSITIVE,
        3.0e-308,
        1.0e-301,
        1.1e-301,
        1.0e-160,
        7.0e-155,
        1.0e-30,
        0.3,
        1.0,
        1.0 + f64::EPSILON,
        3.0,
        1.0e16,
        1.0e150,
        1.4e154,
        1.0e300,
        8.0e307,
        <Narrow as Exact>::LAST,
        f64::from_bits(0x7fef_ffff_ffff_ff00),
        f64::MAX,
        f64::INFINITY,
    ];

    fn check<B: Exact + Debug>() {
        let number = |x: f64| BigRational::from_float(x).unwrap();
        // The bounds themselves are the arguments, so each has an exact value.
        let bounds = NUMBERS.map(B::of);
        for (x, bound) in NUMBERS.into_iter().zip(bounds) {
            if x <= B::LAST {
                let bound = bound.exact().expect("a finite bound");
                assert!(bound >= number(x) && bound <= number(x) * number(1.000_01));
            } else {
                assert!(bound.is_infinite(), "{x:e}");
            }
        }
        let at_least = |name: &str, bound: B, exact: Option<BigRational>, inputs: &[B]| {
            let Some(exact) = exact else {
                assert!(bound.exact().is_none(), "{name} {inputs:?}: {bound:?}");
                return;
            };
            // Not far above it either, unless digits cancel in `over`.
            let close = || &exact * number(1.000_01) + number(1.0e-290);
            if name != "over" && !name.starts_with("of_") && exact < number(1.0e300) {
                let bound = bound.exact().expect("a finite bound");
                assert!(bound <= close(), "{name} {inputs:?}: {bound:?}");
            }
            if let Some(bound) = bound.exact() {
                assert!(bound >= exact, "{name} {inputs:?}");
                assert_eq!(bound.is_zero(), exact.is_zero(), "{name} {inputs:?}");
            }
        };
        let sum = |a: B, b: B| Some(a.exact()? + b.exact()?);
        let product = |a: B, b: B| Some(a.exact()? * b.exact()?);
        // a / (b - c), if that is a positive number.
        let quotient = |a: B, b: B, c: B| {
            let rest = b.exact()? - c.exact()?;
            let a = a.exact()?;
            (rest > BigRational::zero()).then(|| a / rest)
        };
        for a in bounds {
            assert_eq!(a.is_zero(), a.exact().is_some_and(|a| a.is_zero()));
            if let (Some(root), Some(a)) = (a.root().exact(), a.exact()) {
                assert!(&root * &root >= a);
            }
            for power in [-2000i32, -1074, -200, -1, 0, 1, 200, 1000, 2000] {
                let factor = BigRational::from(BigInt::one() << power.unsigned_abs() as usize);
                let exact = a
                    .exact()
                    .map(|a| if power < 0 { a / factor } else { a * factor });
                at_least("scaled", a.scaled(power), exact, &[a]);
            }
            for b in bounds {
                at_least("plus", a.plus(b), sum(a, b), &[a, b]);
                at_least("times", a.times(b), product(a, b), &[a, b]);
                let larger = a.exact().and_then(|a| Some(a.max(b.exact()?)));
                at_least("larger", a.larger(b), larger, &[a, b]);
                if a.is_exceeded_by(b) {
                    assert!(a.exact().unwrap() < b.exact().unwrap(), "{a:?} {b:?}");
                }
                for c in bounds {
                    at_least("over", a.over(b, c), quotient(a, b, c), &[a, b, c]);
                    // (a + da) db + b da + own.
                    let own = B::of(1.0e-300);
                    let general = |da: B, db: B, d: B| {
                        let (a, da) = (a.exact()?, da.exact()?);
                        let (b, db) = (db.exact()?, d.exact()?);
                        Some((a + &da) * db + b * da + own.exact()?)
                    };
                    for d in [B::ZERO, B::of(1.0e-320), B::of(2.0), B::INFINITE] {
                        // The angle of (a, c) with the errors b and d.
                        let r = a.larger(c);
                        let angle = || {
                            let (a, b) = (a.exact()?, b.exact()?);
                            let (c, d, r) = (c.exact()?, d.exact()?, r.exact()?);
                            if r.is_zero() || &b + &d > r {
                                return None;
                            }
                            Some((a * d + c * b) / (&r * &r))
                        };
                        if let Some(exact) = angle() {
                            let bound = B::of_angle(r, (a, b), (c, d));
                            if let Some(bound) = bound.exact() {
                                assert!(bound >= exact, "{a:?} {b:?} {c:?} {d:?}");
                            }
                        }
                        at_least(
                            "of_product",
                            B::of_product(own, (a, b), (c, d)),
                            general(b, c, d),
                            &[a, b, c, d],
                        );
                        let quotient = || {
                            let first = quotient(b, c, d)?;
                            let relative = quotient(d, c, d)?;
                            Some(first + a.exact()? * relative + own.exact()?)
                        };
                        at_least(
                            "of_quotient",
                            B::of_quotient(own, a, b, (c, d)),
                            quotient(),
                            &[a, b, c, d],
                        );
                    }
                }
            }
        }
        assert!(B::of(f64::NAN).exact().is_none());
        assert!(!B::INFINITE.is_exceeded_by(B::INFINITE));
        assert!(!B::ZERO.is_exceeded_by(B::ZERO));
    }

    /// The combined forms for double-doubles against their general forms in
    /// rational numbers.
    #[test]
    fn combined_bounds_never_fall_below_the_exact_result() {
        let unit = BigRational::from_float(super::UNIT).unwrap();
        let number = |x: f64| BigRational::from_float(x).unwrap();
        let numbers: Vec<f64> = NUMBERS.into_iter().filter(|x| x.is_finite()).collect();
        let errors = [0.0, 5.0e-324, 1.0e-310, 1.0e-200, 1.0e-16, 0.4, 1.0e200].map(Narrow::of);
        let check = |bound: Narrow, exact: BigRational, case: &str| {
            if let Some(bound) = bound.exact() {
                assert!(bound >= exact, "{case}");
                assert!(!bound.is_zero() || exact.is_zero(), "{case}");
            }
        };
        for &a in &numbers {
            for &b in &numbers {
                for da in errors {
                    for db in errors {
                        let case = format!("{a:e} {da:?}, {b:e} {db:?}");
                        let (na, nb) = (number(a), number(b));
                        let (ea, eb) = (da.exact().unwrap(), db.exact().unwrap());
                        let v = a * b;
                        if v.is_finite() {
                            let own = number(5.01) * &unit * number(v);
                            let exact = (&na + &ea) * &eb + &nb * &ea + own;
                            let got = Narrow::of_rounded_product(5.01, v, (a, da), (-b, db));
                            check(got, exact, &case);
                            assert_eq!(
                                got.is_zero(),
                                a == 0.0 && da.is_zero() || b == 0.0 && db.is_zero()
                            );
                        }
                        let v = a - b;
                        // The error is a multiple of the least double.
                        let least = number(5.0e-324);
                        let own = number(3.01) * &unit * number(v.abs()) / &least;
                        let exact = own.floor() * least + &ea + &eb;
                        check(Narrow::of_sum(3.01, v, da, db), exact, &case);
                        let own = number(64.0) * &unit * &na;
                        let got = Narrow::of_function(64.0, -a, da);
                        check(got, &own + &ea, &case);
                        let got = Narrow::of_function_with_slope(64.0, a, -b, da);
                        check(got, &own + &ea * (&nb + &ea), &case);
                        for more in [0.0, 1.0] {
                            let got = Narrow::of_growing_function(64.0, a, more, da);
                            let size = &na + number(more);
                            let exact = &own + (size + &own) * (&ea + &ea * &ea);
                            if ea <= BigRational::one() {
                                check(got, exact, &case);
                            }
                        }
                        let v = a / b;
                        let got = Narrow::of_rounded_quotient(15.01, (v, a), da, (b, db));
                        let rest = &nb - &eb;
                        if rest <= BigRational::zero() || !v.is_finite() {
                            assert!(got.exact().is_none() || !v.is_finite(), "{case}");
                        } else {
                            let own = number(15.01) * &unit * number(v);
                            check(got, ea / &rest + number(v) * (eb / rest) + own, &case);
                        }
                    }
                }
            }
        }
    }

    /// Every operation on bounds against rational numbers, for arguments from
    /// zero and the least double to infinity.
    #[test]
    fn bounds_never_fall_below_the_exact_result() {
        check::<Narrow>();
        check::<Scaled>();
    }

    #[test]
    fn exponents_of_bounds_do_not_wrap() {
        let mut small = Scaled::new(1.0, -(1 << 58));
        let mut large = Scaled::new(1.0, 1 << 58);
        for _ in 0..100 {
            small = small.times(small);
            large = large.times(large);
        }
        assert!(!small.is_zero() && small.e == Scaled::LEAST);
        assert_eq!(large.m, f64::INFINITY);
        assert_eq!(small.times(large).m, f64::INFINITY);
        assert!(!small
            .over(Scaled::new(1.0, 1 << 60), Scaled::ZERO)
            .is_zero());
        assert!(!small.scaled(i32::MIN).is_zero());
    }

    /// The size of a wide number is close to it at the ends of the exponents, so
    /// it serves as a lower bound too, and what lies below becomes the least
    /// wide number, not zero.
    #[test]
    fn sizes_are_close_for_every_exponent() {
        const END: i64 = Wide::<4>::EXPONENT_LIMIT;
        for e in [-END, 1 - END, -(1 << 59) - 1, -(1 << 59), 0, 1 << 59, END] {
            let x = Wide::<4>::from(0.75).scale(e);
            assert!(!Wide::is_nan(x) && x.exponent() == e);
            let size = Kernel::size(x);
            assert_eq!(size.e, e - 1);
            assert!(size.m >= 1.5 && size.m < 1.5 * (1.0 + 1.0e-12));
            // da/x for an exact x.
            let quotient = Scaled::of(1.0).over(size, Scaled::ZERO);
            assert_eq!(quotient.e, -e);
            assert!(quotient.m > 1.333_333_333 && quotient.m < 1.333_333_334);
        }
        let least = Scaled::new(1.0, Scaled::LEAST);
        for bound in [least, Scaled::new(1.0, -END - 5), Scaled::new(1.0, -END)] {
            let wide: Wide<4> = bound.to_wide();
            assert!(!wide.is_zero() && wide.exponent() == 1 - END);
        }
        assert!(Wide::<4>::is_nan(Scaled::new(1.0, END + 1).to_wide()));
        assert!(Wide::<4>::is_nan(Scaled::INFINITE.to_wide()));
        // A carry past the last exponent.
        let last = Wide::<4>::from(0.75).scale(END);
        assert!(Wide::is_nan(last + last));
    }

    #[test]
    fn sides_of_sums_and_products() {
        let above = Scaled::of(1.0).with_side(Side::Above);
        let below = Scaled::of(1.0).with_side(Side::Below);
        let any = Scaled::of(1.0);
        assert_eq!(above.plus(above).side(), Side::Above);
        assert_eq!(above.plus(Scaled::ZERO).side(), Side::Above);
        assert_eq!(Scaled::ZERO.plus(below).side(), Side::Below);
        assert_eq!(above.plus(below).side(), Side::Lost);
        let lost = above.plus(below);
        for (a, b) in [(above, any), (below, any), (lost, any), (lost, above)] {
            for bound in [a.plus(b), b.plus(a), a.larger(b), b.larger(a)] {
                assert_eq!(bound.side(), Side::Lost);
            }
        }
        assert_eq!(any.plus(any).side(), Side::Any);
        assert_eq!(any.larger(any.scaled(1)).side(), Side::Any);
        assert_eq!(above.scaled(-5000).side(), Side::Above);
        assert_eq!(above.larger(above).side(), Side::Above);
        assert_eq!(above.larger(Scaled::ZERO).side(), Side::Lost);
        for bound in [
            above.times(any),
            any.over(any.scaled(9), above),
            above.root(),
        ] {
            assert_eq!(bound.side(), Side::Lost);
        }
        assert_eq!(any.times(any).side(), Side::Any);
        assert_eq!(Scaled::ZERO.with_side(Side::Above).side(), Side::Any);
        assert_eq!(Narrow::of(1.0).with_side(Side::Above).side(), Side::Any);
    }
}
