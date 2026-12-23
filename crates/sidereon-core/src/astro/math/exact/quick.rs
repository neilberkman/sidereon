//! A first try with a bound for a whole formula.
//!
//! A [`Quick`] is the unevaluated sum `hi + lo` of two doubles, as a [`Dd`] is,
//! but it is not normalized after every operation, and it carries no error. It
//! carries a `size` instead: what the formula gives if every term counts with
//! its magnitude. That takes one operation, or two, for each operation of the
//! formula, and the bound of the error follows from it at the end.
//!
//! # Bound
//!
//! Let `X` be the exact value, `m` the size and `u = 2^-53`. There are numbers
//! `k` and `e` that depend on the operations of the formula only, not on its
//! arguments, with
//!
//! ```text
//! |X|           <= m (1 + 2^-30)
//! |lo|          <= k u m
//! |hi + lo - X| <= e u^2 m
//! ```
//!
//! A double is exact and has `k = e = 0`. For the other operations, with the
//! subscripts `a` and `b` for the arguments:
//!
//! | Operation | size | `k` | `e` |
//! |---|---|---|---|
//! | sum | `ma + mb` | `max(ka, kb) + 2` | `max(ea, eb) + 2 max(ka, kb) + 4` |
//! | product | <code>&#124;a&#124; mb + &#124;b&#124; ma + 2^-24 ma mb</code> | `max(ka, kb) + 2` | `(1 + 2^-15) max(ea, eb) + 6 max(ka, kb) + 13` |
//! | quotient `q` | <code>(ma + &#124;q&#124; mb)/&#124;b&#124;</code> | `ka + 6` | `max(ea, eb) + 5 ka + 30` |
//! | square root | `ma/sqrt a` | 2 | `ea + 8` |
//!
//! The derivations are at the operations. [`Quick::ERROR`] is `2^20 u^2`, so it
//! holds for every formula with `e + k <= 2^20`. The formulas of `iod.rs` and
//! `relative.rs` stay below `2^19`: their tests evaluate them with the numbers `Audited` of
//! `relative.rs`, which carry `k`, `e` and the least size along and compare every
//! intermediate result with 512 bits.
//!
//! The rounding of the sizes themselves changes them by less than `2^-40` of
//! their value in a formula of a thousand operations. The additions of 1 or more
//! in the table that the derivations leave over cover it.
//!
//! # Range
//!
//! Rounding to a subnormal number, in a product of high parts or in a low part,
//! adds at most `2^-1074` to an error a few times per operation. That is below
//! `u^2 m` for sizes from `2^-960` on, and the table leaves room for it. So the
//! size of a number is zero, and then the number is exactly zero, or at least
//! `2^-960`. Arguments, their products and their differences have to be in a range
//! for that, or their size is infinite, and the same tests carry the least size
//! through the formulas. An overflow makes a size infinite or not a number.
//!
//! A value that is not decided has an infinite size, or one that is not a
//! number. No comparison below then gives an answer.

use std::cmp::Ordering;

use super::dd::{fast_two_sum, two_prod, two_sum, Dd};
use super::elementary::{horner, nearest_integer};
use super::tables::*;

/// See the text of the module.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Quick {
    hi: f64,
    lo: f64,
    size: f64,
}

/// `sin x`, `cos x`, `1 - cos x` and `sin x - x`.
pub(crate) struct QuickTrig {
    pub(crate) sin: Quick,
    pub(crate) cos: Quick,
    pub(crate) one_minus_cos: Quick,
    pub(crate) sin_minus_x: Quick,
}

/// `2^power`.
const fn power_of_two(power: i64) -> f64 {
    f64::from_bits(((1023 + power) as u64) << 52)
}

impl Quick {
    /// `2^20 u^2`: the error is at most this times the size.
    pub(crate) const ERROR: f64 = power_of_two(-86);
    /// Bits of the numbers, for iterations.
    pub(crate) const BITS: i64 = 86;
    /// Arguments other than zero have magnitudes from `2^LEAST` to `2^LARGEST`.
    const LEAST: i64 = -45;
    const LARGEST: i64 = 50;
    /// The least magnitude of a factor in [`Quick::product`] and
    /// [`Quick::triple`] other than zero, so that no product becomes zero.
    const LEAST_FACTOR: f64 = power_of_two(-300);
    /// A divisor or radicand of less than this times its size is undecided.
    const SEPARATE: f64 = power_of_two(-60);
    /// With a divisor below this times its size most evaluations of a long formula
    /// leave a rounding open, so that stopping there takes less time than going on.
    /// No proof depends on it.
    const PROMISING: f64 = power_of_two(-16);
    /// Parts of the sizes that a proof below asks for: of the product of two
    /// sizes, of `m^3` for `sin x - x`, of `|z|` for an angle, of the products in
    /// [`Quick::triple`], and of the bound in [`Quick::widen`].
    const OF_PRODUCT: f64 = power_of_two(-24);
    const OF_LAG: f64 = power_of_two(14);
    const OF_ANGLE: f64 = power_of_two(20);
    const OF_TRIPLE: f64 = power_of_two(-55);
    const OF_BOUND: f64 = power_of_two(92);
    /// The largest phase of [`Quick::trig`].
    const LARGEST_PHASE: f64 = power_of_two(20);
    /// A sign counts from this many times the error.
    const OF_SIGN: f64 = 64.0;
    /// Covers the roundings in [`Quick::bound`].
    const UP: f64 = 1.0 + power_of_two(-40);
    const UNDECIDED: Self = Self::new(0.0, 0.0, f64::INFINITY);

    #[inline(always)]
    const fn new(hi: f64, lo: f64, size: f64) -> Self {
        Self { hi, lo, size }
    }

    /// `size`, if it is zero or in the range of a product of `degree` arguments,
    /// and otherwise infinity.
    #[inline(always)]
    fn in_range(size: f64, degree: i64) -> f64 {
        let (least, largest) = (
            power_of_two(Self::LEAST * degree),
            power_of_two(Self::LARGEST * degree),
        );
        if size <= largest && (size >= least || size == 0.0) {
            size
        } else {
            f64::INFINITY
        }
    }

    /// The double itself. It is undecided outside of the range of an argument.
    #[inline(always)]
    pub(crate) fn from_f64(x: f64) -> Self {
        Self::new(x, 0.0, Self::in_range(x.abs(), 1))
    }

    /// `a - b`, which is exact, so that its own magnitude is the size and the only
    /// one to be in the range: `k = 1`, `e = 0`.
    #[inline(always)]
    pub(crate) fn difference(a: f64, b: f64) -> Self {
        let (hi, lo) = two_sum(a, -b);
        Self::new(hi, lo, Self::in_range(hi.abs(), 1))
    }

    /// `pi`, with `k = e = 1`.
    #[inline(always)]
    pub(crate) fn pi() -> Self {
        Self::new(PI.hi, PI.lo, PI.hi)
    }

    /// The same number with `|lo| <= u |hi|`.
    #[inline(always)]
    fn normalized(self) -> Self {
        let (hi, lo) = two_sum(self.hi, self.lo);
        Self::new(hi, lo, self.size)
    }

    /// Whether the value is known to be apart from zero, by [`Quick::SEPARATE`].
    /// Not so if any part is not a number, or if the size is infinite.
    #[inline(always)]
    fn is_apart(self) -> bool {
        self.hi.abs() > self.size * Self::SEPARATE
    }

    /// Whether a quotient by this value may still decide a rounding, by
    /// [`Quick::PROMISING`].
    #[inline(always)]
    pub(crate) fn is_promising(self) -> bool {
        self.hi.abs() > self.size * Self::PROMISING
    }

    #[inline(always)]
    pub(crate) fn negated(self) -> Self {
        Self::new(-self.hi, -self.lo, self.size)
    }

    /// The high parts are added exactly, to `s + t` with `|t| <= u |s|`, and
    /// `u |s| <= u m (1 + 2^-29)`. The low parts are at most `max(ka, kb) u m`
    /// together. Their sum is rounded, and that with `t`.
    #[inline(always)]
    pub(crate) fn plus(self, b: Self) -> Self {
        let (s, t) = two_sum(self.hi, b.hi);
        Self::new(s, t + (self.lo + b.lo), self.size + b.size)
    }

    #[inline(always)]
    pub(crate) fn minus(self, b: Self) -> Self {
        self.plus(b.negated())
    }

    /// The product of two doubles that are zero or at least
    /// [`Quick::LEAST_FACTOR`], exactly: `k = 1`, `e = 0`.
    #[inline(always)]
    pub(crate) fn product(a: f64, b: f64) -> Self {
        debug_assert!([a, b].iter().all(|x| Self::is_factor(*x)));
        let (p, t) = two_prod(a, b);
        Self::new(p, t, Self::in_range(p.abs(), 2))
    }

    fn is_factor(x: f64) -> bool {
        x == 0.0 || x.abs() >= Self::LEAST_FACTOR
    }

    /// The product of the high parts is exact, `p + t` with `|t| <= u |p|`. The
    /// others are at most `|a.hi| kb u mb`, `|b.hi| ka u ma` and
    /// `ka kb u^2 ma mb`. With the size
    ///
    /// ```text
    /// m = |a.hi| mb + |b.hi| ma + 2^-24 ma mb
    /// ```
    ///
    /// they are together, for `k < 2^12`, at most `(max(ka, kb) + 1) u m`, and six
    /// roundings of such numbers give `6 max(ka, kb) + 12`. The errors of the
    /// arguments change the product by at most
    /// `u^2 (|A| eb mb + |b.hi + b.lo| ea ma)`. Here `|A|` is at most
    /// `|a.hi| + 2^-40 ma`, and the other factor alike, so this is below
    /// `max(ea, eb) (1 + 2^-15) u^2 m`.
    ///
    /// The size `ma mb` would do as well. It takes two operations instead of
    /// seven, but where digits have cancelled in both factors it is far larger.
    #[inline(always)]
    pub(crate) fn times(self, b: Self) -> Self {
        let (p, t) = two_prod(self.hi, b.hi);
        let lo = t + ((self.hi * b.lo + self.lo * b.hi) + self.lo * b.lo);
        let size = (self.hi.abs() + Self::OF_PRODUCT * self.size) * b.size + b.hi.abs() * self.size;
        Self::new(p, lo, size)
    }

    /// [`Quick::times`] for a double with `k = e = 0`. It is not checked against
    /// the range.
    #[inline(always)]
    pub(crate) fn times_f64(self, b: f64) -> Self {
        let (p, t) = two_prod(self.hi, b);
        Self::new(p, t + self.lo * b, self.size * b.abs())
    }

    /// The divisor `b` is normalized first. `q` is `a.hi/b.hi` up to `3 u`, and the
    /// difference of `a.hi` and the high part of `q b.hi` is exact. In units of
    /// `u ma` the remainder `r` of `a - q b` is at most `ka + 5` and, in units of
    /// `u^2 ma`, its roundings are `4 + (ka + 1) + 1 + (ka + 5)`. The product with
    /// the reciprocal adds `2 (ka + 5)`, and taking `r/b.hi` for `r/b` one more
    /// `ka + 5`, or `5 ka + 26` in all.
    ///
    /// The errors of the arguments change the quotient by
    /// `(ea ma + |q| eb mb) u^2/|B|`, where the exact divisor `B` is
    /// `|b.hi|` up to `2^-86 mb`, less than `2^-26` of it. So this is
    /// `max(ea, eb) u^2 m` and less than 1 more.
    #[inline(always)]
    pub(crate) fn over(self, b: Self) -> Self {
        let b = b.normalized();
        let inverse = 1.0 / b.hi;
        let q = self.hi * inverse;
        let (p, t) = two_prod(q, b.hi);
        let r = ((self.hi - p) - t) + (self.lo - q * b.lo);
        let size = (self.size + q.abs() * b.size) * inverse.abs();
        Self::new(
            q,
            r * inverse,
            if b.is_apart() { size } else { f64::INFINITY },
        )
    }

    /// The argument is normalized first. With `s` the root of `a.hi`,
    /// `a.hi - s^2` is a double of at most `2 u a.hi`. The remainder of
    /// `a - s^2` is below `3 u a.hi` and rounded once, which counts 1.5 in units
    /// of `u^2 s`, the product with `1/(2 s)` counts 3, and the next term of the
    /// series is `9/8`.
    ///
    /// The error of the argument changes the root by `ea u^2 ma/(2 s)`, up to a
    /// factor `1 + 2^-25`.
    #[inline(always)]
    pub(crate) fn root(self) -> Self {
        if self.size == 0.0 {
            return self;
        }
        let a = self.normalized();
        if a.hi < 0.0 || !a.is_apart() {
            return Self::UNDECIDED;
        }
        let s = a.hi.sqrt();
        let half_inverse = 0.5 / s;
        let (p, t) = two_prod(s, s);
        let r = ((a.hi - p) - t) + a.lo;
        Self::new(s, r * half_inverse, 2.0 * a.size * half_inverse)
    }

    /// Sine and cosine for arguments up to `2^20`.
    ///
    /// # Reduction
    ///
    /// `x = n pi/512 + r` with `|r| < 2^-8.34`, where `n < 2^28`. This is for
    /// arguments with `k m < 2^37`, whose low part is below `2^-16`. Those of the
    /// callers are doubles, products of two doubles, and `pi` over a double: `m`
    /// is at most about twice `|x|`, and `k <= 7`. As in
    /// `sin_reduce` of the module `elementary`, the products of `n` with the first
    /// two parts of `pi/512` are exact in two doubles, and so is the difference of
    /// the first one from `x.hi`. What the sum of the parts below loses is, in
    /// units of `u^2`, below `4 (k m + 2^-6)`. The third part times `n` is below
    /// `2^-89`, and the part left out below `2^-144`. With `n = 0`, `r` is `x`.
    ///
    /// # Polynomials
    ///
    /// `z = r^2 < 2^-16.69`, and in
    ///
    /// ```text
    /// sin r - r = r z (-1/6 + z S(z)),     1 - cos r = z (1/2 - z (1/24 + z C(z)))
    /// ```
    ///
    /// `z S` and `z C` are doubles with errors of at most 6 `u` of `z/120` and
    /// `z/720`, below `2^-74` and `2^-76`. The terms omitted are below `2^-92`.
    /// All else has two doubles, and errors of at most `64 u^2` of a term. So the
    /// error of `sin r - r` is below
    /// `(2^-74 + 2^-100) |r| z`, that is `2^-98 = 2^8 u^2` in absolute terms and
    /// `2^-90 = 2^16 u^2` relative to `r`. That of `1 - cos r` is below
    /// `(2^-92.69 + 2^-101) z < 2^-92 z`, that is `2^-108` in absolute terms.
    ///
    /// # Results for `n = 0`
    ///
    /// The errors above are in proportion to powers of `r`, and `m >= |r|`.
    ///
    /// - `sin x` has the size `m`: `e` grows by `2^16 + 16`.
    /// - `1 - cos x` has the size `m^2`: its slope is `|x|`, so `e` grows by
    ///   `2^14 + 16`.
    /// - `sin x - x` has the size `2^14 m^3`, for which `2^-74 m^3` is
    ///   `2^18 u^2`. The slope is `x^2/2`, so the error of `x` counts less than
    ///   it did.
    /// - `cos x` is the difference of 1 and `1 - cos x`.
    ///
    /// # Results for other `n`
    ///
    /// `S + (C sin r - S (1 - cos r))` for the sine, with `S` and `C` from the
    /// table, which adds products below `2^-8` and their sums: less than `2^9 u^2`
    /// in all. Slopes are at most 1, so with the size `1 + m` the `e` grows by
    /// `4 k + 2^9 + 1`. `1 - cos x` and `sin x - x` are differences.
    ///
    /// In every case `k <= 8`, or 10 for the differences.
    #[inline(always)]
    pub(crate) fn trig(self) -> QuickTrig {
        const SINE: [f64; 3] = [1.0 / 120.0, -1.0 / 5_040.0, 1.0 / 362_880.0];
        const COSINE: [f64; 3] = [-1.0 / 720.0, 1.0 / 40_320.0, -1.0 / 3_628_800.0];
        // False for a number that is not one.
        let is_in_range = self.hi.abs() <= Self::LARGEST_PHASE;
        if !is_in_range {
            let open = Self::UNDECIDED;
            return QuickTrig {
                sin: open,
                cos: open,
                one_minus_cos: open,
                sin_minus_x: open,
            };
        }
        let n = nearest_integer(self.hi * SIN_INVERSE_STEP);
        let (a, a2) = two_prod(n, SIN_STEP_1);
        let (b, b2) = two_prod(n, SIN_STEP_2);
        let (s, e1) = two_sum(self.hi - a, -a2);
        let (s, e2) = two_sum(s, -b);
        let low = (e1 + e2) + (self.lo - (b2 + n * SIN_STEP_3));
        let (hi, lo) = two_sum(s, low);
        // The sizes in the following are not used.
        let r = Self::new(hi, lo, 0.0);
        let z = r.times(r);
        let (c, c2) = fast_two_sum(-ONE_OVER_6.hi, z.hi * horner(z.hi, &SINE));
        let sixth = Self::new(c, c2 - ONE_OVER_6.lo, 0.0);
        let excess = r.times(z).times(sixth);
        let (c, c2) = fast_two_sum(ONE_OVER_24.hi, z.hi * horner(z.hi, &COSINE));
        let rest = z.times(Self::new(c, c2 + ONE_OVER_24.lo, 0.0));
        let (c, c2) = fast_two_sum(0.5, -rest.hi);
        let versine = z.times(Self::new(c, c2 - rest.lo, 0.0));
        let (s, s2) = fast_two_sum(r.hi, excess.hi);
        let sine = Self::new(s, s2 + (r.lo + excess.lo), 0.0);

        let m = self.size;
        if n == 0.0 {
            let square = m * m;
            let one_minus_cos = Self::new(versine.hi, versine.lo, square);
            return QuickTrig {
                sin: Self::new(sine.hi, sine.lo, m),
                cos: Self::new(1.0, 0.0, 1.0).minus(one_minus_cos),
                one_minus_cos,
                sin_minus_x: Self::new(excess.hi, excess.lo, Self::OF_LAG * square * m),
            };
        }
        let n = n as i64;
        let j = (n & 255) as usize;
        let entry = |x: Dd| Self::new(x.hi, x.lo, 0.0);
        let (s, c) = (entry(SIN_TABLE[j]), entry(SIN_TABLE[256 - j]));
        let sin = s.plus(c.times(sine).minus(s.times(versine)));
        let cos = c.minus(s.times(sine).plus(c.times(versine)));
        let (sin, cos) = match (n >> 8) & 3 {
            0 => (sin, cos),
            1 => (cos, sin.negated()),
            2 => (sin.negated(), cos.negated()),
            _ => (cos.negated(), sin),
        };
        let (sin, cos) = (
            Self::new(sin.hi, sin.lo, 1.0 + m),
            Self::new(cos.hi, cos.lo, 1.0 + m),
        );
        QuickTrig {
            sin,
            cos,
            one_minus_cos: Self::new(1.0, 0.0, 1.0).minus(cos),
            sin_minus_x: sin.minus(self),
        }
    }

    /// The angle of the point `(x, self)`, in `(-pi, pi]`.
    ///
    /// With `small` and `large` the magnitudes of the coordinates and `t` the
    /// multiple of `1/256` next to their ratio, the angle is
    /// `atan t + atan z` for `z = (small - t large)/(large + t small)`, or a
    /// right angle or two less or more than that. `|z| < 2^-8.9`.
    ///
    /// `atan z - z` is a double: four terms of its series leave out `2^-92 |z|`,
    /// the low part of `z` in it counts `2^-17.8 u |z|`, and eight roundings and
    /// three of the sums that follow at most `2^-19.3 * 11 u |z|`. This is below
    /// `2^-15.5 u |z|`, or `2^18 u^2` times `2^20 |z|`, which is a part of the
    /// size. The other parts are that of `z` and the angle, with
    /// 8 for the constants and sums of low parts. So `e` is that of `z`, or
    /// `2^18`, and 8. As the slope of `atan` is at most 1, the error of `z`
    /// counts once. `k` is 1.
    ///
    /// The angle has a step across the negative horizontal axis. The result is
    /// undecided if the point may lie on either side.
    #[inline(always)]
    pub(crate) fn angle(self, x: Self) -> Self {
        const TAIL: [f64; 4] = [-1.0 / 3.0, 1.0 / 5.0, -1.0 / 7.0, 1.0 / 9.0];
        let magnitude = |v: Self| if v.hi < 0.0 { v.negated() } else { v };
        let (vertical, along) = (self.normalized(), x.normalized());
        let (is_below, is_left) = (vertical.hi < 0.0, along.hi < 0.0);
        if is_left && self.size != 0.0 && !vertical.is_apart() {
            return Self::UNDECIDED;
        }
        let (vertical, along) = (magnitude(vertical), magnitude(along));
        let is_steep = vertical.hi > along.hi;
        let (small, large) = if is_steep {
            (along, vertical)
        } else {
            (vertical, along)
        };
        // At most 256. A number that is not finite becomes some index, and has an
        // infinite size.
        let i = ((small.hi / large.hi * 256.0 + 0.5) as usize).min(256);
        let t = i as f64 * (1.0 / 256.0);
        let z = small
            .minus(large.times_f64(t))
            .over(large.plus(small.times_f64(t)))
            .normalized();
        let w = z.hi * z.hi;
        let tail = z.hi * (w * horner(w, &TAIL));
        let entry = ATAN_TABLE[i];
        let (s, s2) = fast_two_sum(entry.hi, z.hi);
        let low = s2 + (entry.lo + (z.lo + tail));
        let (base, s, low) = match (is_steep, is_left) {
            (false, false) => (Dd::ZERO, s, low),
            (true, false) => (HALF_PI, -s, -low),
            (true, true) => (HALF_PI, s, low),
            (false, true) => (PI, -s, -low),
        };
        let (hi, t) = two_sum(base.hi, s);
        // `low` is larger than `k u` times the size.
        let (hi, lo) = two_sum(hi, t + (base.lo + low));
        let size = hi.abs() + (z.size + Self::OF_ANGLE * z.hi.abs());
        let angle = Self::new(hi, lo, size);
        if is_below {
            angle.negated()
        } else {
            angle
        }
    }

    /// `a . (b x c)` with an error below `2^-148` of the sum `M` of the
    /// magnitudes of its six products, so that three nearly coplanar positions
    /// keep digits. The factors are zero or at least [`Quick::LEAST_FACTOR`].
    ///
    /// Each component of `b x c` is a sum of four doubles without error, brought
    /// to three with one rounding: `m0`, `m1 <= 2 u` and `m2 <= 3 u^2` in units of
    /// its two products. The products of `a` with `m0` and `m1` are exact. This
    /// leaves three terms that add up to `M` at most, eight below `5 u M`
    /// together, which are added without error too, and the rest: the products
    /// below `5 u^2 M` and seven errors of sums of at most `5 u^2 M` each. All
    /// partial sums of the rest are below `40 u^2 M`, and the roundings in it are
    /// fewer than 24, so that the error is below `2^10 u^3 M < 2^-148 M`, and
    /// `2^13 u^2` times the part `2^-55 M` of the size. `k = 2`, `e = 2^13`.
    #[inline(always)]
    pub(crate) fn triple(a: &[f64; 3], b: &[f64; 3], c: &[f64; 3]) -> Self {
        debug_assert!([a, b, c]
            .iter()
            .all(|v| v.iter().all(|x| Self::is_factor(*x))));
        let term = |i: usize| {
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            let ((p, p2), (q, q2)) = (two_prod(b[j], c[k]), two_prod(b[k], c[j]));
            let (m0, s) = two_sum(p, -q);
            let (t, t2) = two_sum(p2, -q2);
            let (m1, s2) = two_sum(s, t);
            let m2 = s2 + t2;
            let (x, x2) = two_prod(a[i], m0);
            let (y, y2) = two_prod(a[i], m1);
            ([x, x2, y, y2 + a[i] * m2], a[i].abs() * (p.abs() + q.abs()))
        };
        let (([x0, y0, z0, w0], m0), ([x1, y1, z1, w1], m1)) = (term(0), term(1));
        let ([x2, y2, z2, w2], m2) = term(2);
        let (s, a1) = two_sum(x0, x1);
        let (s, a2) = two_sum(s, x2);
        let (t0, b0) = two_sum(y0, z0);
        let (t1, b1) = two_sum(y1, z1);
        let (t2, b2) = two_sum(y2, z2);
        let (t3, b3) = two_sum(a1, a2);
        let (t0, b4) = two_sum(t0, t1);
        let (t2, b5) = two_sum(t2, t3);
        let (t, b6) = two_sum(t0, t2);
        let rest = ((w0 + w1) + (w2 + b6)) + ((b0 + b1) + (b2 + b3) + (b4 + b5));
        let (hi, t2) = two_sum(s, t);
        let (lo, t3) = two_sum(t2, rest);
        let (hi, lo) = two_sum(hi, lo);
        let magnitude = Self::in_range(m0 + m1 + m2, 3);
        Self::new(hi, lo + t3, hi.abs() + magnitude * Self::OF_TRIPLE)
    }

    /// The same number, if its size is zero or from `2^-90` to `2^100`. This keeps
    /// the least size of a long formula in the range.
    #[inline(always)]
    pub(crate) fn guarded(self) -> Self {
        Self::new(self.hi, self.lo, Self::in_range(self.size, 2))
    }

    /// The computed number, taken as exact, if it is in the range of an argument:
    /// `k = 1`, `e = 0`.
    #[inline(always)]
    pub(crate) fn center(self) -> Self {
        let (hi, lo) = two_sum(self.hi, self.lo);
        let size = if self.size.is_finite() {
            Self::in_range(hi.abs(), 1)
        } else {
            f64::INFINITY
        };
        Self::new(hi, lo, size)
    }

    /// The same number with an error that is larger by `|by|`, which is
    /// `2^14 u^2` times the part `2^92 |by|` of the size: `e` is at least `2^14`.
    #[inline(always)]
    pub(crate) fn widen(self, by: Self) -> Self {
        let size = self.size + by.bound() * Self::OF_BOUND;
        Self::new(self.hi, self.lo, size)
    }

    /// The double next to the value.
    #[inline(always)]
    pub(crate) fn hi(self) -> f64 {
        self.hi + self.lo
    }

    /// A double that the magnitude of the exact value does not exceed.
    #[inline(always)]
    pub(crate) fn bound(self) -> f64 {
        ((self.hi.abs() + self.lo.abs()) + self.size * Self::ERROR) * Self::UP
    }

    /// Sign of the exact value, if the bound decides it. The factor `2^6` leaves
    /// room for the rounding of `hi + lo`.
    #[inline(always)]
    pub(crate) fn sign(self) -> Option<Ordering> {
        let value = self.hi();
        if self.size == 0.0 {
            Some(Ordering::Equal)
        } else if value.abs() > self.size * (Self::OF_SIGN * Self::ERROR) {
            value.partial_cmp(&0.0)
        } else {
            None
        }
    }

    /// The double nearest to the exact value, if both ends of the interval round
    /// to it. The interval has `e <= 2^20 - k`, and the rounding of its ends
    /// `lo - d` and `lo + d` is at most `k u^2 m` and `2^-53 d`.
    #[inline(always)]
    pub(crate) fn round(self) -> Option<f64> {
        let d = self.size * Self::ERROR;
        let (low, high) = (self.hi + (self.lo - d), self.hi + (self.lo + d));
        // No negative zero.
        (low == high).then_some(low + 0.0)
    }

    /// `hi`, `lo` and the size.
    #[cfg(test)]
    pub(crate) fn parts(self) -> [f64; 3] {
        [self.hi, self.lo, self.size]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `u^2`.
    const SQUARE: f64 = power_of_two(-106);

    /// The numbers in the proofs above against the constants of the code.
    #[test]
    fn constants_fulfil_the_conditions_of_the_proofs() {
        // All formulas have e + k <= 2^19.
        assert!(Quick::ERROR >= power_of_two(20) * SQUARE);
        assert!(Quick::SEPARATE >= power_of_two(26) * Quick::ERROR);
        // The errors of the numbers taken for the magnitudes, twice.
        assert!(Quick::OF_PRODUCT >= power_of_two(15) * power_of_two(-39));
        // The error in absolute terms, or in those of the part of the size,
        // against `e u^2` of that part.
        assert!(power_of_two(-74) <= power_of_two(18) * SQUARE * Quick::OF_LAG);
        assert!(libm::exp2(-68.5) <= power_of_two(18) * SQUARE * Quick::OF_ANGLE);
        assert!(power_of_two(-149) <= power_of_two(13) * SQUARE * Quick::OF_TRIPLE);
        assert!(1.0 <= power_of_two(14) * SQUARE * Quick::OF_BOUND);
        // The multiple of the step stays below 2^28.
        assert!(Quick::LARGEST_PHASE * SIN_INVERSE_STEP < power_of_two(28));
        assert!(Quick::LEAST_FACTOR >= power_of_two(-300));
        for (degree, least, largest) in [(1, -45, 50), (2, -90, 100), (3, -135, 150)] {
            let (least, largest) = (power_of_two(least), power_of_two(largest));
            for size in [0.0, least, largest] {
                assert_eq!(Quick::in_range(size, degree), size);
            }
            for size in [0.99 * least, 1.01 * largest, f64::NAN, f64::INFINITY] {
                assert_eq!(Quick::in_range(size, degree), f64::INFINITY);
            }
        }
    }

    /// A value just inside of its bound from a midpoint or from zero stays open,
    /// and one well outside is decided.
    #[test]
    fn roundings_and_signs_take_the_whole_bound() {
        for size in [1.0, 1.7, 1024.0] {
            let d = size * Quick::ERROR;
            for side in [-1.0, 1.0] {
                let near = |by: f64| Quick::new(1.0, power_of_two(-53) + side * by * d, size);
                assert_eq!(near(0.999).round(), None);
                assert_eq!(
                    near(1.001).round(),
                    Some(1.0_f64.max(1.0 + side * f64::EPSILON))
                );
                let near = |by: f64| Quick::new(side * by * d, 0.0, size);
                assert_eq!(near(1.001).sign(), None);
                assert_eq!(near(65.0).sign(), side.partial_cmp(&0.0));
            }
        }
        // The low parts alone leave these open.
        assert_eq!(Quick::new(1.0, power_of_two(-53), 1.0).round(), None);
        assert_eq!(Quick::new(0.0, power_of_two(-90), 1.0).sign(), None);
    }

    /// `bound` is at least the sum of its parts, which has more digits.
    #[test]
    fn bounds_are_rounded_up() {
        for size in [1.0e-20, 1.0, 1.0e20] {
            assert!(Quick::new(0.0, 0.0, size).bound() >= size * Quick::ERROR);
        }
        for i in 1..2_000 {
            let hi = 1.0 + f64::from(i) * f64::EPSILON;
            let lo = power_of_two(-53) * (f64::from(i) / 2_000.0);
            let size = f64::from(i);
            for (hi, lo) in [(hi, lo), (-hi, -lo), (hi, -lo)] {
                let bound = Quick::new(hi, lo, size).bound();
                let rest = (bound - hi.abs()) - lo.abs();
                assert!(rest >= size * Quick::ERROR, "{hi:e} {lo:e} {size}");
                assert!(bound <= 1.000_001 * hi.abs());
            }
        }
    }

    /// The sizes that the proofs take for granted, from the computed parts.
    #[test]
    fn sizes_have_the_parts_of_the_proofs() {
        let of = |hi: f64, size: f64| Quick::new(hi, 0.0, size);
        let (a, b) = (of(0.75, 3.0), of(-1.25, 5.0));
        let least = |size: f64, expected: f64| {
            assert!(size >= expected * (1.0 - 1.0e-12), "{size} {expected}")
        };
        least(a.plus(b).size, 8.0);
        least(a.minus(b).size, 8.0);
        least(
            a.times(b).size,
            0.75 * 5.0 + 1.25 * 3.0 + 15.0 * power_of_two(-24),
        );
        least(
            of(0.0, 3.0).times(of(0.0, 5.0)).size,
            15.0 * power_of_two(-24),
        );
        least(a.times_f64(-2.0).size, 6.0);
        least(a.over(b).size, (3.0 + 0.6 * 5.0) / 1.25);
        least(a.root().size, 3.0 / 0.75_f64.sqrt());
        let near = of(0.001, 0.5).trig();
        least(near.sin.size, 0.5);
        least(near.one_minus_cos.size, 0.25);
        least(near.cos.size, 1.25);
        least(near.sin_minus_x.size, 2_048.0);
        let far = of(1.0, 7.0).trig();
        least(far.sin.size, 8.0);
        least(far.cos.size, 8.0);
        least(far.one_minus_cos.size, 9.0);
        least(far.sin_minus_x.size, 15.0);
        // z = 1e-3/1 with the size (0.5 + 1e-3 * 2)/1.
        let angle = of(1.0e-3, 0.5).angle(of(1.0, 2.0));
        least(angle.size, 1.0e-3 + 0.502 + 1.0e-3 * power_of_two(20));
        let rows = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];
        let height = Quick::triple(&rows[0], &rows[1], &rows[2]);
        least(height.size, 450.0 * power_of_two(-55));
        least(a.widen(b).size, 3.0 + 1.25 * power_of_two(92));
    }

    /// A divisor or radicand below `2^-60` of its size is not known to `2^-26`, and
    /// a number that is not known does not become known.
    #[test]
    fn what_is_not_separate_from_zero_stays_open() {
        let one = Quick::from_f64(1.0);
        for (power, is_decided) in [(-61, false), (-59, true)] {
            let x = Quick::new(power_of_two(power), 0.0, 1.0);
            for value in [one.over(x), x.root()] {
                assert_eq!(value.size.is_finite(), is_decided, "{power}");
            }
            assert_eq!(one.over(x.negated()).size.is_finite(), is_decided);
        }
        for (power, is_decided) in [(-91, false), (-90, true), (100, true), (101, false)] {
            let x = Quick::new(0.0, 0.0, power_of_two(power)).guarded();
            assert_eq!(x.size.is_finite(), is_decided, "{power}");
        }
        for size in [f64::INFINITY, f64::NAN] {
            let open = Quick::new(1.0, 0.0, size);
            for value in [open.center(), open.guarded(), open.widen(one), open.root()] {
                assert!(!value.size.is_finite());
                assert_eq!((value.round(), value.sign()), (None, None));
            }
        }
    }

    #[test]
    fn a_divisor_is_promising_from_its_part_of_the_size() {
        for (hi, size, is_promising) in [
            (power_of_two(-15), 1.0, true),
            (-power_of_two(-15), 1.0, true),
            (power_of_two(-17), 1.0, false),
            (0.0, 0.0, false),
            (1.0, f64::INFINITY, false),
            (1.0, f64::NAN, false),
            (f64::NAN, 1.0, false),
        ] {
            assert_eq!(Quick::new(hi, 0.0, size).is_promising(), is_promising);
        }
    }

    /// What is not a number, or infinite, is stopped at the first comparison of a
    /// root, a phase and an angle, and stays open.
    #[test]
    fn numbers_that_are_not_finite_stay_open() {
        let one = Quick::from_f64(1.0);
        let left = one.negated();
        let (nan, infinite) = (f64::NAN, f64::INFINITY);
        let is_open = |x: Quick| (x.size, x.round(), x.sign()) == (infinite, None, None);
        for (hi, lo, size) in [
            (nan, 0.0, 1.0),
            (nan, nan, nan),
            (nan, nan, infinite),
            (1.0, 0.0, nan),
            (1.0, 0.0, infinite),
            (1.0, nan, infinite),
            (0.0, 0.0, nan),
            (0.0, 0.0, infinite),
            (infinite, 0.0, infinite),
            (infinite, nan, nan),
        ] {
            for x in [Quick::new(hi, lo, size), Quick::new(-hi, -lo, size)] {
                assert!(is_open(x.root()), "{x:?}");
                assert!(is_open(x.angle(left)), "{x:?}");
                assert!(!x.is_apart() && is_open(one.over(x)), "{x:?}");
                let trig = x.trig();
                for y in [trig.sin, trig.cos, trig.one_minus_cos, trig.sin_minus_x] {
                    assert!(!y.size.is_finite(), "{x:?} {y:?}");
                    assert_eq!((y.round(), y.sign()), (None, None), "{x:?}");
                    assert!(hi.is_finite() || y.size == infinite, "{x:?} {y:?}");
                }
                for y in [x.angle(one), one.angle(x), left.angle(x)] {
                    assert_eq!((y.round(), y.sign()), (None, None), "{x:?} {y:?}");
                }
            }
        }
        // Infinite and not a number as arguments.
        for x in [infinite, -infinite, nan].map(Quick::from_f64) {
            assert!(is_open(x.root()) && is_open(x.angle(left)) && is_open(x.trig().sin));
        }
        assert!(is_open(left.root()));
    }

    /// The angle jumps by a turn where the ordinate changes its sign left of the
    /// origin, so an open sign leaves it open.
    #[test]
    fn angles_need_the_sign_of_the_ordinate_on_the_left() {
        for (hi, size, is_decided) in [
            (0.0, 1.0, false),
            (power_of_two(-90), 1.0, false),
            (-power_of_two(-90), 1.0, false),
            (power_of_two(-61), 1.0, false),
            (power_of_two(-59), 1.0, true),
            (0.0, 0.0, true),
        ] {
            let y = Quick::new(hi, 0.0, size);
            assert_eq!(y.angle(Quick::from_f64(-1.0)).size.is_finite(), is_decided);
            assert!(y.angle(Quick::from_f64(1.0)).size.is_finite());
        }
        // An abscissa with an open sign is no such case.
        let x = Quick::new(-power_of_two(-90), 0.0, 1.0);
        for y in [1.0, -1.0] {
            let angle = Quick::from_f64(y).angle(x);
            assert!((angle.hi() - y * HALF_PI.hi).abs() < 1.0e-15 && angle.size.is_finite());
        }
    }
}
