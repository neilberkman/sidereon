//! Tests of the exact arithmetic against mpmath.
//!
//! The reference for a function is [`Wide`] with 512 bits. The digests in
//! `exact_math_mpmath.json` show that its values, rounded to 300 bits, are those
//! of mpmath, for 20,000 arguments of every function.

use std::cmp::Ordering;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::bound::{Narrow, Scaled, Side, UpperBound};
use super::dd::{two_prod, two_prod_split};
use super::*;

mod bounded_lanes;

/// Units of `u^2 = 2^-106`.
const UNIT: f64 = f64::EPSILON * f64::EPSILON / 4.0;

const FIXTURE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/exact_math_mpmath.json"
));

type Reference = Wide<8>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Function {
    Exp,
    ExpM1,
    Ln,
    Ln1p,
    Pow,
    Powi,
    Sin,
    Cos,
    Atan2,
    Asin,
    Acos,
    Sinh,
    Cosh,
    Tanh,
    Asinh,
    NormalTail,
    LnNormalTail,
    NormalTailInverse,
}

use Function::*;

/// In the order of the generator, with the bound of the error for a
/// double-double in units of `2^-106`.
const FUNCTIONS: [(Function, &str, f64); 18] = [
    (Exp, "exp", 5.0),
    (ExpM1, "exp_m1", 21.0),
    (Ln, "ln", 2.0),
    (Ln1p, "ln_1p", 2.0),
    (Pow, "pow", 31.0),
    (Powi, "powi", 50.0),
    (Sin, "sin", 28.0),
    (Cos, "cos", 28.0),
    (Atan2, "atan2", 42.0),
    (Asin, "asin", 50.0),
    (Acos, "acos", 50.0),
    (Sinh, "sinh", 33.0),
    (Cosh, "cosh", 11.0),
    (Tanh, "tanh", 38.0),
    (Asinh, "asinh", 20.0),
    (NormalTail, "normal_tail", 22.0),
    (LnNormalTail, "ln_normal_tail", 31.0),
    (NormalTailInverse, "normal_tail_inverse", 39.0),
];

fn position(function: Function) -> usize {
    FUNCTIONS.iter().position(|f| f.0 == function).unwrap()
}

fn apply<T: Real>(function: Function, x: [T; 2], n: i32) -> T {
    match function {
        Exp => x[0].exp(),
        ExpM1 => x[0].exp_m1(),
        Ln => x[0].ln(),
        Ln1p => x[0].ln_1p(),
        Pow => x[0].pow(x[1]),
        Powi => x[0].powi(n),
        Sin => x[0].sin(),
        Cos => x[0].cos(),
        Atan2 => x[0].atan2(x[1]),
        Asin => x[0].asin(),
        Acos => x[0].acos(),
        Sinh => x[0].sinh(),
        Cosh => x[0].cosh(),
        Tanh => x[0].tanh(),
        Asinh => x[0].asinh(),
        NormalTail => x[0].normal_tail(),
        LnNormalTail => x[0].ln_normal_tail(),
        NormalTailInverse => x[0].normal_tail_inverse(),
    }
}

/// SplitMix64, and arguments made of its output with binary64 operations. The
/// generator has the same stream.
struct Stream(u64);

impl Stream {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 * libm::scalbn(1.0, -53)
    }

    /// Appends a random low part, or none for `plain`.
    fn low(&mut self, hi: f64, plain: bool) -> Dd {
        let fraction = self.unit() - 0.5;
        if plain || hi == 0.0 {
            return Dd::from(hi);
        }
        let lo = fraction * libm::ldexp(1.0, libm::frexp(hi).1 - 53);
        let s = hi + lo;
        Dd::new(s, lo - (s - hi))
    }

    fn uniform(&mut self, a: f64, b: f64, plain: bool) -> Dd {
        let hi = a + (b - a) * self.unit();
        self.low(hi, plain)
    }

    /// Magnitude in `[2^first, 2^last)`.
    fn power(&mut self, first: i32, last: i32, plain: bool) -> Dd {
        let exponent = first + (self.next() % (last - first) as u64) as i32;
        let hi = libm::ldexp(1.0 + self.unit(), exponent);
        self.low(hi, plain)
    }

    fn signed(&mut self, first: i32, last: i32, plain: bool) -> Dd {
        let x = self.power(first, last, plain);
        if self.next() & 1 != 0 {
            -x
        } else {
            x
        }
    }

    /// The arguments number `index` of a function.
    fn arguments(&mut self, function: Function, index: usize) -> ([Dd; 2], i32) {
        let plain = index.is_multiple_of(4);
        let kind = index / 4 % 3;
        let near = |center: f64, x: Dd| {
            let s = Dd::sum(center, x.hi);
            let t = s.lo + x.lo;
            let r = s.hi + t;
            Dd::new(r, t - (r - s.hi))
        };
        let zero = Dd::ZERO;
        let one = |x| ([x, zero], 0);
        match (function, kind) {
            (Exp | ExpM1 | Sinh | Cosh, 0) => one(self.uniform(-620.0, 620.0, plain)),
            (Exp | ExpM1 | Sinh | Cosh, _) => one(self.signed(-60, 9, plain)),
            (Ln, 0) => one(self.power(-900, 899, plain)),
            (Ln, 1) => one(self.uniform(0.5, 2.0, plain)),
            (Ln, _) => one(near(1.0, self.signed(-60, -2, plain))),
            (Ln1p, 0) => one(self.uniform(-1.0, 1.0, plain)),
            (Ln1p, 1) => one(self.signed(-100, -1, plain)),
            (Ln1p, _) => one(self.power(0, 899, plain)),
            (Pow, 0) => {
                let x = self.power(-20, 20, plain);
                ([x, self.uniform(-40.0, 40.0, plain)], 0)
            }
            (Pow, _) => {
                let x = self.uniform(0.5, 2.0, plain);
                ([x, self.uniform(-600.0, 600.0, plain)], 0)
            }
            (Powi, _) => {
                let x = self.signed(-20, 20, plain);
                ([x, zero], (self.next() % 61) as i32 - 30)
            }
            (Sin | Cos, 0) => one(self.uniform(-10.0, 10.0, plain)),
            (Sin | Cos, 1) => one(self.signed(-30, 30, plain)),
            (Sin | Cos, _) => {
                let k = (self.next() % (1 << (index % 30))) as f64;
                one(self.low(k * std::f64::consts::FRAC_PI_2, plain))
            }
            (Atan2, 0) => {
                let y = self.uniform(-1.0, 1.0, plain);
                ([y, self.uniform(-1.0, 1.0, plain)], 0)
            }
            (Atan2, _) => {
                let y = self.signed(-30, 30, plain);
                ([y, self.signed(-30, 30, plain)], 0)
            }
            (Asin | Acos, 0) => one(self.uniform(-1.0, 1.0, plain)),
            (Asin | Acos, 1) => one(self.signed(-60, -1, plain)),
            (Asin | Acos, _) => {
                let x = self.power(-60, -1, plain);
                one(if index & 1 != 0 {
                    near(1.0, -x)
                } else {
                    near(-1.0, x)
                })
            }
            (Tanh, 0) => one(self.uniform(-30.0, 30.0, plain)),
            (Tanh, _) => one(self.signed(-60, 8, plain)),
            (Asinh, _) => one(self.signed(-60, 100, plain)),
            (NormalTail | LnNormalTail, 0) => one(self.uniform(-35.0, 35.0, plain)),
            (NormalTail, _) | (LnNormalTail, 1) => one(self.signed(-60, 5, plain)),
            (LnNormalTail, _) => one(self.power(5, 399, plain)),
            (NormalTailInverse, 0) => one(self.power(-890, -1, plain)),
            (NormalTailInverse, 1) => one(self.uniform(0.0, 1.0, plain)),
            (NormalTailInverse, _) => one(near(0.5, self.signed(-80, -3, plain))),
        }
    }
}

/// Sign, exponent `e` and the fraction of `x = f 2^e` rounded to `count` bits.
fn encoded<const N: usize>(x: Wide<N>, count: usize) -> Vec<u8> {
    let mut out = vec![0; 9 + count.div_ceil(8)];
    if x.is_zero() {
        return out;
    }
    let half = Wide::<N>::from(1.0).scale(x.exponent() - count as i64 - 1);
    let rounded = x.magnitude() + half;
    out[0] = u8::from(x.is_negative());
    out[1..9].copy_from_slice(&rounded.exponent().to_le_bytes());
    let limbs = rounded.fraction();
    let skipped = 64 * N - count;
    for bit in 0..count {
        let at = skipped + bit;
        if limbs[at / 64] >> (at % 64) & 1 != 0 {
            out[9 + bit / 8] |= 1 << (bit % 8);
        }
    }
    out
}

/// `|x - y| / |y|` in units of `2^-bits`.
fn relative_error<const N: usize>(x: Wide<N>, y: Wide<N>, bits: i64) -> f64 {
    if y.is_zero() {
        return if x.is_zero() { 0.0 } else { f64::INFINITY };
    }
    ((x - y) / y).magnitude().scale(bits).nearest_f64()
}

/// For 20,000 arguments: the reference equals mpmath in 300 bits, the
/// double-double keeps the bound of the module text, `Wide<4>` keeps 200 bits,
/// and a [`Bounded`] value holds the result for an exact argument anywhere
/// within the bound of its argument.
fn check_function(function: Function) {
    let at = position(function);
    let (_, name, bound) = FUNCTIONS[at];
    let fixture: Value = serde_json::from_str(FIXTURE).unwrap();
    let digests = fixture["digests"][name].as_array().unwrap();
    assert_eq!(digests.len(), 20);
    let mut stream = Stream((at as u64 + 1) << 32);
    let mut shift = Stream(at as u64);
    let (mut largest, mut largest_wide, mut worst) = (0.0f64, 0.0f64, [Dd::ZERO; 2]);
    let mut undecided = 0;
    for (block, expected) in digests.iter().enumerate() {
        let mut digest = Sha256::new();
        for index in 1000 * block..1000 * (block + 1) {
            let (x, n) = stream.arguments(function, index);
            let reference = apply(function, x.map(Reference::from), n);
            digest.update(encoded(reference, 300));

            let value = apply(function, x, n);
            let error = relative_error(Reference::from(value), reference, 106);
            if error > largest {
                (largest, worst) = (error, x);
            }
            assert!(error <= bound, "{name}({x:?}, {n}): {error} of {bound}");

            let wide = apply(function, x.map(Wide::<4>::from), n);
            let error = relative_error(Reference::from_limbs_of(wide), reference, 200);
            largest_wide = largest_wide.max(error);
            assert!(error <= 1.0, "{name}({x:?}, {n}): 2^-200 times {error}");

            // An argument with an error, and an exact argument within it.
            let relative = libm::scalbn(1.0, -40 - (index % 60) as i32);
            let mut exact = x.map(Reference::from);
            let exact_argument = exact;
            let inexact: [Bounded<Dd>; 2] = std::array::from_fn(|i| {
                let error = relative * x[i].hi.abs();
                let part = match index % 5 {
                    0 => 1.0,
                    1 => -1.0,
                    _ => 2.0 * shift.unit() - 1.0,
                };
                exact[i] = exact[i] + part * error;
                Bounded::new((x[i], Narrow::of(error)))
            });
            let exact_value = apply(function, exact, n);
            let result = apply(function, inexact, n);
            let (value, error) = (result.value(), result.error().get());
            if !error.is_finite() || value.hi.is_nan() {
                undecided += 1;
            } else if !exact_value.is_nan() {
                let distance = (Reference::from(value) - exact_value).magnitude();
                assert!(
                    distance.order(Reference::from(error)) != Some(Ordering::Greater),
                    "{name}({x:?}, {n}) with relative error {relative}: {value:?}, {error}"
                );
                // The bound is not far too large either.
                let own = 64.0 * UNIT * value.hi.abs();
                let same = apply(function, x.map(|x| Bounded::new((x, Narrow::ZERO))), n);
                let same = same.error().get();
                assert!(same <= 16.0 * own + 1.0e-250, "{name}({x:?}, {n}): {same}");
            }

            // The same for the wide numbers, with smaller errors.
            if index % 8 == 5 {
                let shrink = -160 + (index % 60) as i32;
                let inexact: [Bounded<Wide<4>>; 2] = std::array::from_fn(|i| {
                    let change = (exact[i] - exact_argument[i]).scale(i64::from(shrink));
                    exact[i] = exact_argument[i] + change;
                    let error = Scaled::of(relative * x[i].hi.abs()).scaled(shrink);
                    Bounded::new((Wide::from(x[i]), error))
                });
                let exact_value = apply(function, exact, n);
                let result = apply(function, inexact, n);
                let (value, error) = (result.value(), result.error());
                let distance = (Reference::from_limbs_of(value) - exact_value).magnitude();
                // The reference may be off by 2^-456 of itself.
                let allowed = error.to_wide() + exact_value.magnitude().scale(-456);
                assert!(
                    distance.order(allowed) != Some(Ordering::Greater),
                    "{name}({x:?}, {n}) with relative error {relative} 2^{shrink}: {error:?}"
                );
            }
        }
        assert_eq!(
            format!("{:x}", digest.finalize()),
            expected.as_str().unwrap(),
            "{name}, block {block}"
        );
    }
    println!(
        "{name}: largest error {largest:.3} of {bound} x 2^-106 at {worst:?}, \
         2^-200 times {largest_wide:.2e}, {undecided} undecided"
    );
    assert!(undecided < 3000, "{name}: {undecided} undecided");
}

macro_rules! function_tests {
    ($($test:ident: $function:ident,)*) => {
        $(
            #[test]
            fn $test() {
                check_function($function);
            }
        )*
    };
}

function_tests! {
    exp_keeps_its_bound: Exp,
    exp_m1_keeps_its_bound: ExpM1,
    ln_keeps_its_bound: Ln,
    ln_1p_keeps_its_bound: Ln1p,
    pow_keeps_its_bound: Pow,
    powi_keeps_its_bound: Powi,
    sin_keeps_its_bound: Sin,
    cos_keeps_its_bound: Cos,
    atan2_keeps_its_bound: Atan2,
    asin_keeps_its_bound: Asin,
    acos_keeps_its_bound: Acos,
    sinh_keeps_its_bound: Sinh,
    cosh_keeps_its_bound: Cosh,
    tanh_keeps_its_bound: Tanh,
    asinh_keeps_its_bound: Asinh,
    normal_tail_keeps_its_bound: NormalTail,
    ln_normal_tail_keeps_its_bound: LnNormalTail,
    normal_tail_inverse_keeps_its_bound: NormalTailInverse,
}

/// The widest numbers of the driver, against 2,200 bits of mpmath.
#[test]
fn widest_functions_match_mpmath() {
    let fixture: Value = serde_json::from_str(FIXTURE).unwrap();
    for (at, &(function, name, _)) in FUNCTIONS.iter().enumerate() {
        let mut stream = Stream((100 + at as u64) << 32);
        let mut digest = Sha256::new();
        for index in [3, 7, 11] {
            let (x, n) = stream.arguments(function, index);
            digest.update(encoded(apply(function, x.map(Wide::<36>::from), n), 2200));
        }
        assert_eq!(
            format!("{:x}", digest.finalize()),
            fixture["digest_2200_bits"][name].as_str().unwrap(),
            "{name}"
        );
    }
}

/// Doubles that make trouble: small integers and other short significands for
/// ties and exact results, neighbors of powers of two, and random ones.
fn awkward(stream: &mut Stream, exponents: i32) -> f64 {
    let draw = stream.next();
    let sign = if draw & 1 == 0 { 1.0 } else { -1.0 };
    let exponent = (stream.next() % (2 * exponents as u64 + 1)) as i32 - exponents;
    let significand = match (draw >> 1) % 6 {
        0 => return sign * ((draw >> 8) % 17) as f64,
        1 => 1.0,
        2 => 1.0 + ((draw >> 8) % 4) as f64 * f64::EPSILON,
        3 => 1.0 + ((draw >> 8) % (1 << 27)) as f64 / (1u64 << 27) as f64,
        _ => 1.0 + stream.unit(),
    };
    sign * libm::scalbn(significand, exponent)
}

/// The exact value of a double.
fn rational(x: f64) -> BigRational {
    BigRational::from_float(x).unwrap()
}

/// The exact value of a wide number.
fn rational_wide<const N: usize>(x: Wide<N>) -> BigRational {
    let mut integer = BigInt::zero();
    for limb in x.fraction().iter().rev() {
        integer = (integer << 64) + BigInt::from(*limb);
    }
    if x.is_negative() {
        integer = -integer;
    }
    let shift = x.exponent() - 64 * N as i64;
    let power = BigInt::from(1) << shift.unsigned_abs();
    if shift >= 0 {
        BigRational::from(integer * power)
    } else {
        BigRational::new(integer, power)
    }
}

/// The rounding of a rational number, found by comparing it with doubles.
fn rounded_rational(x: &BigRational, rounding: Rounding) -> f64 {
    // Within one step of the result.
    let near = x.to_f64().unwrap();
    let candidates = [near.next_down(), near, near.next_up()];
    // Infinity takes the place of 2^1024.
    let place = |c: f64| {
        if c.is_finite() {
            rational(c)
        } else {
            rational(c.signum() * libm::scalbn(1.0, 1023)) * rational(2.0)
        }
    };
    let best = match rounding {
        Rounding::Up => candidates
            .into_iter()
            .find(|&c| c == f64::INFINITY || c.is_finite() && rational(c) >= *x),
        Rounding::Nearest => candidates.into_iter().min_by(|&a, &b| {
            let distance = |c: f64| (place(c) - x).abs();
            distance(a)
                .cmp(&distance(b))
                .then((a.to_bits() & 1).cmp(&(b.to_bits() & 1)))
        }),
    };
    best.unwrap() + 0.0
}

#[test]
fn split_products_equal_fused_ones() {
    let mut stream = Stream(1);
    for _ in 0..200_000 {
        let (a, b) = (awkward(&mut stream, 400), awkward(&mut stream, 400));
        let (p, e) = two_prod(a, b);
        let (q, f) = two_prod_split(a, b);
        assert_eq!(
            (p.to_bits(), e.abs()),
            (q.to_bits(), f.abs()),
            "{a:e} * {b:e}"
        );
        assert_eq!(e, f, "{a:e} * {b:e}");
        assert_eq!(e, libm::fma(a, b, -p), "{a:e} * {b:e}");
    }
}

/// The table of `dd.rs`, with arguments that cancel and low parts at the ends
/// of their range.
#[test]
fn double_double_operations_keep_their_bounds() {
    let mut stream = Stream(2);
    let names = [
        "Dd + Dd",
        "Dd + f64",
        "Dd * Dd",
        "Dd * f64",
        "Dd / f64",
        "Dd / Dd",
        "square root",
        "plus_smaller",
    ];
    let bounds = [
        3.0 + 1.0e-10,
        2.0,
        5.0,
        3.0,
        3.0,
        15.0 + 1.0e-10,
        3.125,
        7.0,
    ];
    let mut largest = [0.0f64; 8];
    for index in 0..400_000 {
        let draw = |stream: &mut Stream| {
            let hi = awkward(stream, 3);
            let fraction = match stream.next() % 4 {
                0 => 0.0,
                1 => 0.499_999_999_999_999_9,
                2 => -0.249_999_999_999_999_9,
                _ => (stream.unit() - 0.5) * libm::scalbn(1.0, -((stream.next() % 60) as i32)),
            };
            Dd::sum(hi, fraction * libm::ldexp(1.0, libm::frexp(hi).1 - 53))
        };
        let x = draw(&mut stream);
        let y = if index % 3 == 0 {
            // Close to -x.
            let step = (stream.next() % 5) as f64 - 2.0;
            Dd::sum(-x.hi, step * f64::EPSILON * x.hi) + draw(&mut stream) * f64::EPSILON
        } else {
            draw(&mut stream)
        };
        let (a, b) = (Reference::from(x), Reference::from(y));
        let (small, large) = if x.hi.abs() < y.hi.abs() {
            (x, y)
        } else {
            (y, x)
        };
        let small = if small.hi.abs() * 2.0 > large.hi.abs() {
            large.scale(-0.5)
        } else {
            small
        };
        let cases = [
            (x + y, a + b),
            (x + y.hi, a + y.hi),
            (x * y, a * b),
            (x * y.hi, a * y.hi),
            (x / y.hi, a / y.hi),
            (x / y, a / b),
            (x.magnitude().square_root(), a.magnitude().square_root()),
            (
                large.plus_smaller(small),
                Reference::from(large) + Reference::from(small),
            ),
        ];
        for (at, (value, exact)) in cases.into_iter().enumerate() {
            if exact.is_nan() {
                continue;
            }
            assert_eq!(
                value.hi,
                value.hi + value.lo,
                "{}: not normalized",
                names[at]
            );
            let error = relative_error(Reference::from(value), exact, 106);
            largest[at] = largest[at].max(error);
            assert!(
                error <= bounds[at],
                "{} for {x:?}, {y:?}: {error}",
                names[at]
            );
        }
    }
    for (name, largest) in names.iter().zip(largest) {
        println!("{name}: largest error {largest:.3} x 2^-106");
    }
}

/// The operations of [`Wide`] against rational numbers: the error is below one
/// unit in the last place, and the flag says whether there is one.
#[test]
fn wide_operations_are_exact_or_say_so() {
    let mut stream = Stream(3);
    let mut exact_ones = 0;
    for index in 0..20_000 {
        let draw = |stream: &mut Stream| {
            let mut x = Wide::<4>::from(awkward(stream, 40));
            for part in 1..index % 7 {
                x = x + Wide::from(awkward(stream, 40)).scale(-50 * part);
            }
            x
        };
        let (x, y) = (draw(&mut stream), draw(&mut stream));
        let (a, b) = (rational_wide(x), rational_wide(y));
        let small = stream.next() >> (stream.next() % 64);
        let mut cases = vec![
            (x.add_exact(y), &a + &b),
            (x.mul_exact(y), &a * &b),
            (x.mul_small(small), &a * BigInt::from(small)),
        ];
        if small != 0 {
            cases.push((x.div_small(small), &a / BigInt::from(small)));
        }
        if !b.is_zero() {
            cases.push((x.div_exact(y), &a / &b));
        }
        for ((value, exact), expected) in cases {
            let difference = (rational_wide(value) - &expected).abs();
            assert_eq!(exact, difference.is_zero(), "{x:?}, {y:?}, {small}");
            let unit = rational_wide(Wide::<4>::one().scale(value.exponent() - 256));
            assert!(difference < unit || exact, "{x:?}, {y:?}, {small}");
            exact_ones += usize::from(exact);
        }
        let square = x.mul_exact(x);
        if square.1 {
            let (root, exact) = square.0.sqrt_exact();
            assert!(exact);
            assert_eq!(rational_wide(root), a.abs());
        }
        let (root, exact) = y.magnitude().sqrt_exact();
        let unit = rational_wide(Wide::<4>::one().scale(root.exponent() - 256));
        let root = rational_wide(root);
        let margin = unit * BigInt::from(Wide::<4>::ROOT_ERROR_UNITS);
        if exact {
            assert_eq!(&root * &root, b.abs());
        } else {
            let (low, high) = (&root - &margin, &root + &margin);
            assert!(&low * &low < b.abs() && b.abs() < &high * &high);
        }
    }
    assert!(exact_ones > 20_000, "{exact_ones}");
}

/// Conversion to a double, at ties, next to them, and around the ends of the
/// range of the doubles.
#[test]
fn wide_numbers_round_correctly() {
    let mut stream = Stream(4);
    for index in 0..60_000 {
        let exponent = match index % 3 {
            0 => -1070 + (stream.next() % 60) as i64,
            1 => 1015 + (stream.next() % 9) as i64,
            _ => (stream.next() % 100) as i64 - 50,
        };
        let double = awkward(&mut stream, 0);
        let mut x = Wide::<4>::from(double).scale(exponent);
        // Half of a unit of 53 or fewer bits, and a little.
        for shift in [53 + (stream.next() % 3) as i64, 150] {
            let sign = (stream.next() % 3) as f64 - 1.0;
            x = x + Wide::from(sign).scale(exponent - shift);
        }
        for rounding in [Rounding::Nearest, Rounding::Up] {
            let value = match rounding {
                Rounding::Nearest => x.nearest_f64(),
                Rounding::Up => x.upper_f64(),
            };
            let exact = rational_wide(x);
            if exact.abs() > rational(f64::MAX) {
                // Beyond the largest double by less than half a step, or more.
                let limit = rational(f64::MAX) + rational(libm::scalbn(1.0, 970));
                let expected = match rounding {
                    Rounding::Nearest if exact.abs() < limit => f64::MAX,
                    Rounding::Up if exact.is_negative() => f64::MAX,
                    _ => f64::INFINITY,
                };
                assert_eq!(value.abs(), expected, "{x:?}");
            } else {
                assert_eq!(value + 0.0, rounded_rational(&exact, rounding), "{x:?}");
            }
        }
    }
}

/// `leaves` combined by sums, differences, products and quotients.
#[derive(Debug)]
struct Expression {
    leaves: Vec<f64>,
    /// An operation and the indices of its arguments, which may be results of
    /// earlier operations.
    steps: Vec<(u64, usize, usize)>,
}

impl Expression {
    fn random(stream: &mut Stream, exponents: i32) -> Self {
        let leaves: Vec<f64> = (0..2 + stream.next() % 4)
            .map(|_| awkward(stream, exponents))
            .collect();
        let steps = (0..1 + stream.next() % 5)
            .map(|step| {
                let count = leaves.len() as u64 + step;
                let a = stream.next() % count;
                // The last result takes part.
                let b = if step > 0 {
                    count - 1
                } else {
                    stream.next() % count
                };
                (stream.next() % 9, a as usize, b as usize)
            })
            .collect();
        Self { leaves, steps }
    }

    fn exact(&self) -> Option<BigRational> {
        let mut values: Vec<BigRational> = self.leaves.iter().map(|&x| rational(x)).collect();
        for &(operation, a, b) in &self.steps {
            let (a, b) = (&values[a], &values[b]);
            let value = match operation {
                0..=2 => a + b,
                3 | 4 => a - b,
                5..=7 => a * b,
                _ if b.is_zero() => return None,
                _ => a / b,
            };
            values.push(value);
        }
        values.pop()
    }
}

impl Formula<1> for Expression {
    fn evaluate<T: Real>(&self) -> [T; 1] {
        let mut values: Vec<T> = self.leaves.iter().map(|&x| T::from(x)).collect();
        for &(operation, a, b) in &self.steps {
            let (a, b) = (values[a], values[b]);
            values.push(match operation {
                0..=2 => a + b,
                3 | 4 => a - b,
                5..=7 => a * b,
                _ => a / b,
            });
        }
        [values.pop().unwrap()]
    }
}

/// The last step alone gives the results of both wide steps, unless it finds an
/// argument outside of a domain that the step before took to lie in it. Then no
/// exact value exists. Returns whether the results are the same.
fn last_step_agrees<const M: usize>(formula: &impl Formula<M>, rounding: Rounding) -> bool {
    let bits = |result: Result<[f64; M], Undecided<M>>| match result {
        Ok(values) => (true, values.map(f64::to_bits)),
        Err(undecided) => (false, undecided.assumed.map(f64::to_bits)),
    };
    let last = bits(rounded_with::<M, 36>(formula, rounding));
    let same = last == bits(rounded_wide(formula, rounding));
    let defined = !formula.evaluate::<Wide<40>>().iter().any(|x| x.is_nan());
    assert!(same || !(last.0 || defined), "{last:x?}");
    same
}

/// Random expressions, many of them with ties, doubles and zeros as results,
/// against rational arithmetic. Where the driver leaves the rounding open, a
/// quotient was rounded on the way to a tie or double, and the rounding it
/// assumes is right.
#[test]
fn driver_rounds_random_expressions_once() {
    let mut stream = Stream(5);
    let (mut decided, mut open, mut ties, mut doubles) = (0, 0, 0, 0);
    for index in 0..40_000 {
        let exponents = [2, 30, 60, 200, 1000][index % 5];
        let expression = Expression::random(&mut stream, exponents);
        let Some(exact) = expression.exact() else {
            continue;
        };
        if exact.abs() > rational(1.0e300) {
            continue;
        }
        for rounding in [Rounding::Nearest, Rounding::Up] {
            assert!(last_step_agrees(&expression, rounding));
            let expected = rounded_rational(&exact, rounding);
            match rounded(&expression, rounding) {
                Ok([value]) => {
                    assert_eq!(value.to_bits(), expected.to_bits(), "{expression:?}");
                    decided += 1;
                }
                // Terms more than 2,304 bits apart.
                Err(_) if exponents == 1000 => open += 1,
                Err(Undecided { assumed: [value] }) => {
                    assert_eq!(value, expected, "{expression:?}");
                    assert!(expression.steps.iter().any(|step| step.0 == 8));
                    open += 1;
                }
            }
        }
        let nearest = rounded_rational(&exact, Rounding::Nearest);
        let distance = (rational(nearest) - &exact).abs();
        doubles += usize::from(distance.is_zero());
        let other = [nearest.next_up(), nearest.next_down()]
            .into_iter()
            .any(|x| (rational(x) - &exact).abs() == distance);
        ties += usize::from(other);
    }
    println!("{decided} decided, {open} open, {ties} ties, {doubles} doubles");
    assert!(ties > 300 && doubles > 5_000 && open < 1_000);
}

struct Sum<'a>(&'a [f64]);

impl Formula<1> for Sum<'_> {
    fn evaluate<T: Real>(&self) -> [T; 1] {
        [T::dot(self.0, &vec![1.0; self.0.len()])]
    }
}

struct Product(f64, f64);

impl Formula<1> for Product {
    fn evaluate<T: Real>(&self) -> [T; 1] {
        [T::from(self.0) * self.1]
    }
}

#[test]
fn ties_and_doubles_are_decided() {
    let half = f64::EPSILON / 2.0;
    let tiny = libm::scalbn(1.0, -1074);
    let next = 1.0 + f64::EPSILON;
    for (terms, to_nearest, up) in [
        (&[1.0, half][..], 1.0, next),
        (&[next, half], next + f64::EPSILON, next + f64::EPSILON),
        // The end of the binary64 range breaks the tie.
        (&[1.0, half, tiny], next, next),
        (&[1.0, half, -tiny], 1.0, next),
        (&[1.0, tiny], 1.0, next),
        (&[1.0, -tiny], 1.0, 1.0),
        (&[1.0e300, tiny, -1.0e300], tiny, tiny),
        (&[1.0, 2.0, -3.0], 0.0, 0.0),
        (&[-1.0, -half], -1.0, -1.0),
        (&[0.1, 0.2, 0.3], 0.6, 0.6000000000000001),
        (&[f64::MAX, f64::MAX], f64::INFINITY, f64::INFINITY),
        (&[f64::MAX, f64::MAX, -f64::MAX], f64::MAX, f64::MAX),
    ] {
        assert_eq!(nearest(&Sum(terms)), Ok([to_nearest]), "{terms:?}");
        assert_eq!(upward(&Sum(terms)), Ok([up]), "{terms:?}");
    }
    for (a, b, to_nearest, up) in [
        (3.0, 7.0, 21.0, 21.0),
        // 2^53 + 1 and 3 (2^53 - 1), of 54 and 55 bits.
        (134_217_727.0 * 5.0, 1.0, 671_088_635.0, 671_088_635.0),
        (
            94_906_267.0,
            94_906_267.0,
            9_007_199_515_875_288.0,
            9_007_199_515_875_290.0,
        ),
        // Half and three quarters of the least double.
        (tiny, 0.5, 0.0, tiny),
        (tiny, 0.75, tiny, tiny),
        (-tiny, 0.5, 0.0, 0.0),
        (1.0e-200, 1.0e-200, 0.0, tiny),
        (1.0e200, 1.0e200, f64::INFINITY, f64::INFINITY),
        (0.0, 5.0, 0.0, 0.0),
    ] {
        assert_eq!(nearest(&Product(a, b)), Ok([to_nearest]), "{a:e} * {b:e}");
        assert_eq!(upward(&Product(a, b)), Ok([up]), "{a:e} * {b:e}");
    }
}

/// The hardest cases that are known for the elementary functions of doubles,
/// closer to a tie than a double-double can tell.
#[test]
fn driver_rounds_the_hard_cases() {
    struct Case(Function, [f64; 2]);
    impl Formula<1> for Case {
        fn evaluate<T: Real>(&self) -> [T; 1] {
            [apply(self.0, self.1.map(T::from), 0)]
        }
    }
    let fixture: Value = serde_json::from_str(FIXTURE).unwrap();
    let double =
        |value: &Value| f64::from_bits(u64::from_str_radix(value.as_str().unwrap(), 16).unwrap());
    let (mut count, mut wide) = (0, 0);
    for (name, cases) in fixture["hard_cases"].as_object().unwrap() {
        let function = FUNCTIONS.iter().find(|f| f.1 == name).unwrap().0;
        for case in cases.as_array().unwrap() {
            let arguments = case["arguments"].as_array().unwrap();
            let x = [double(&arguments[0]), arguments.get(1).map_or(0.0, double)];
            let formula = Case(function, x);
            assert_eq!(
                nearest(&formula),
                Ok([double(&case["nearest"])]),
                "{name}({x:?})"
            );
            assert_eq!(upward(&formula), Ok([double(&case["up"])]), "{name}({x:?})");
            assert!(last_step_agrees(&formula, Rounding::Nearest));
            assert!(last_step_agrees(&formula, Rounding::Up));
            let [narrow] = formula.evaluate::<Bounded<Dd>>();
            wide += usize::from(narrow.round(Rounding::Nearest).is_err());
            count += 1;
        }
    }
    println!("{count} cases, {wide} beyond a double-double");
    assert!(count == 168 && wide > 140);
}

/// Every place where a function changes its table entry or its formula, and the
/// doubles next to it.
#[test]
fn functions_hold_at_their_seams() {
    let ln2 = std::f64::consts::LN_2;
    let pi = std::f64::consts::PI;
    let mut seams: Vec<(Function, f64)> = Vec::new();
    for k in -200..=200 {
        let half = f64::from(k) + 0.5;
        seams.push((Exp, half * ln2 / 128.0));
        seams.push((ExpM1, half * ln2 / 128.0));
        seams.push((Sin, half * pi / 512.0));
        seams.push((Cos, half * pi / 512.0));
        seams.push((Sin, f64::from(k) * pi / 2.0));
        seams.push((Cos, f64::from(k) * pi / 2.0));
        seams.push((Sin, f64::from(k) * pi / 512.0));
        seams.push((Asin, half / 200.5));
        seams.push((Acos, half / 200.5));
    }
    for i in 181..=363 {
        seams.push((Ln, f64::from(i) / 256.0));
        seams.push((Ln1p, f64::from(i) / 256.0 - 1.0));
    }
    for i in 0..=112 {
        let x = if i < 16 {
            f64::from(i) / 16.0
        } else {
            libm::scalbn(f64::from(16 + i % 16), i / 16 - 5)
        };
        seams.push((LnNormalTail, x));
        seams.push((LnNormalTail, -x.min(35.0)));
        seams.push((NormalTail, x.min(35.0)));
    }
    for x in [0.3465, -0.3465, 620.0, -620.0, 1.0e-300, -1.0e-300, 0.0f64] {
        seams.extend([
            (Exp, x),
            (ExpM1, x),
            (Sinh, x),
            (Cosh, x),
            (Ln1p, x.max(-0.9)),
        ]);
        seams.extend([
            (Tanh, x.clamp(-300.0, 300.0)),
            (Asinh, x),
            (Sin, x),
            (Cos, x),
        ]);
    }
    seams.extend([
        (Ln, std::f64::consts::FRAC_1_SQRT_2),
        (Ln, std::f64::consts::SQRT_2),
        (Sin, 1_073_741_824.0),
        (Cos, -1_073_741_824.0),
        (NormalTailInverse, 0.31),
        (NormalTailInverse, 0.69),
        (NormalTailInverse, 0.5),
        (NormalTailInverse, 1.0e-270),
        (NormalTailInverse, 1.0 - 4.0e-16),
        (Tanh, 1.0),
        (LnNormalTail, 1.0e100),
        (Asin, 1.0),
        (Acos, 1.0),
        (Acos, -1.0),
    ]);
    let mut largest = [0.0f64; FUNCTIONS.len()];
    for (function, x) in seams {
        let (_, name, bound) = FUNCTIONS[position(function)];
        for hi in [x.next_down(), x, x.next_up()] {
            for part in [-0.24, 0.0, 0.49] {
                let x = Dd::sum(hi, part * (hi.abs().next_up() - hi.abs()));
                let value = apply(function, [x, Dd::ZERO], 0);
                let exact = apply(function, [Reference::from(x), Reference::ZERO], 0);
                if value.hi.is_nan() {
                    // Just outside of the range.
                    let end = [620.0, 35.0, 1_073_741_824.0, 1.0];
                    assert!(
                        end.iter().any(|&end| x.magnitude() > Dd::from(end)),
                        "{name}({x:?})"
                    );
                    continue;
                }
                let error = relative_error(Reference::from(value), exact, 106);
                let at = position(function);
                largest[at] = largest[at].max(error);
                assert!(error <= bound, "{name}({x:?}): {error}");
            }
        }
    }
    for ((_, name, _), largest) in FUNCTIONS.iter().zip(largest) {
        println!("{name}: {largest:.3}");
    }
}

#[test]
fn decimals_are_read_exactly() {
    const GM: Decimal = Decimal::new("398600.4415");
    const SMALL: Decimal = Decimal::new("-1.602176634e-19");
    assert_eq!(Dd::from(GM).hi, 398_600.441_5);
    assert_eq!(Dd::from(SMALL).hi, -1.602_176_634e-19);
    for text in [
        "0",
        "0.005",
        "-0.1",
        "12.5",
        "1e22",
        "1E+3",
        "123456789012345678901234567890",
        "7.292115e-5",
        "3.14159265358979323846264338327950288",
        "-6.02214076e23",
        "1e-270",
        "2.5e300",
    ] {
        let decimal = Decimal::new(text);
        let value = Dd::from(decimal);
        assert_eq!(value.hi, text.parse::<f64>().unwrap(), "{text}");
        // digits 10^exponent.
        let power = num_traits::pow(BigInt::from(10), decimal.exponent.unsigned_abs() as usize);
        let digits = BigInt::from(decimal.digits) * if decimal.negative { -1 } else { 1 };
        let exact = if decimal.exponent < 0 {
            BigRational::new(digits, power)
        } else {
            BigRational::from(digits * power)
        };
        let error = (rational(value.hi) + rational(value.lo) - &exact).abs();
        assert_eq!(decimal.exact, rational(value.hi) == exact, "{text}");
        assert!(error <= exact.abs() * rational(UNIT), "{text}");
        let wide = Bounded::<Wide<4>>::from(decimal);
        let (wide, bound) = (wide.value(), wide.error());
        let error = (rational_wide(wide) - &exact).abs();
        assert!(error <= rational_wide(bound.to_wide::<4>()), "{text}");
        assert!(
            error <= exact.abs() * rational(libm::scalbn(1.0, -245)),
            "{text}"
        );
    }
}

/// A formula with a branch that changes the result.
struct Clamp(f64, f64);

impl Formula<3> for Clamp {
    fn evaluate<T: Real>(&self) -> [T; 3] {
        let difference = T::product(self.0, self.0) - T::from(self.1);
        let sign = match difference.compare(T::from(0.0)) {
            Some(Ordering::Less) => T::from(-1.0),
            Some(Ordering::Equal) => T::from(0.0),
            Some(Ordering::Greater) => T::from(1.0),
            None => T::undecided(),
        };
        let zero = T::from(0.0);
        [difference.max(zero), difference.min(zero), sign]
    }
}

#[test]
fn branches_are_decided() {
    // 3 * 3 against 9 and its neighbors, and squares that a double cannot hold.
    let x = 1.0 + f64::EPSILON;
    for (a, b) in [
        (3.0, 9.0),
        (3.0, 9.0f64.next_up()),
        (3.0, 9.0f64.next_down()),
        (x, 1.0 + 2.0 * f64::EPSILON),
        (0.0, 0.0),
        (1.0e-200, 0.0),
    ] {
        let exact = rational(a) * rational(a) - rational(b);
        let sign = match exact.cmp(&BigRational::zero()) {
            Ordering::Less => -1.0,
            Ordering::Equal => 0.0,
            Ordering::Greater => 1.0,
        };
        let double = rounded_rational(&exact, Rounding::Nearest);
        assert_eq!(
            nearest(&Clamp(a, b)),
            Ok([double.max(0.0), double.min(0.0), sign]),
            "{a:e}^2 - {b:e}"
        );
    }
}

/// The sign of `x + shift - sqrt(x)^2`, and whether it is negative by `max`.
struct Shifted {
    x: f64,
    shift: f64,
}

impl Formula<2> for Shifted {
    fn evaluate<T: Real>(&self) -> [T; 2] {
        let shifted = T::from(self.x) + self.shift;
        let root = T::from(self.x).sqrt();
        let square = root * root;
        let sign = match shifted.compare(square) {
            Some(Ordering::Less) => T::from(-1.0),
            Some(Ordering::Equal) => T::from(0.0),
            Some(Ordering::Greater) => T::from(1.0),
            None => T::undecided(),
        };
        // The shift in units of itself, or nothing.
        let size = T::from(self.shift.abs());
        [sign, (shifted - square).max(T::from(0.0)) / size]
    }
}

/// Two numbers that differ by far less than their bounds have no order until
/// there are enough digits, and none at all if they are equal.
#[test]
fn order_is_certain_or_open() {
    let mut stream = Stream(10);
    for index in 0..600 {
        // No square, so that the root is inexact.
        let x = f64::from(2 + 7 * index as u32) + 1.0 / 3.0 + stream.unit() * 1.0e-9;
        let power = [-60, -101, -107, -150, -240, -260, -700, -1000][index % 8];
        let shift = libm::scalbn(1.0 + stream.unit(), power);
        for (shift, sign) in [(shift, 1.0), (-shift, -1.0)] {
            let formula = Shifted { x, shift };
            let expected = [sign, f64::max(sign, 0.0)];
            assert_eq!(nearest(&formula), Ok(expected), "{x} {shift:e}");
        }
        let square = T36::from(x).sqrt() * T36::from(x).sqrt();
        assert_eq!(square.compare(T36::from(x)), None, "{x}");
        let least = square.max(T36::from(x)).min(square);
        assert!(least.round(Rounding::Nearest) == Ok(x), "{x}");
    }
}

type T36 = Bounded<Wide<36>>;

/// `sin^2 + cos^2`, the domain ends of a root, and an argument out of range.
struct Identities(f64);

impl Formula<4> for Identities {
    fn evaluate<T: Real>(&self) -> [T; 4] {
        let (s, c) = T::from(self.0).sin_cos();
        let one = s * s + c * c;
        let leg = (-T::from(self.0) * self.0 + 1.0).sqrt();
        [
            one,
            leg,
            T::from(self.0).asin(),
            T::from(2.25).pow(T::from(0.5)),
        ]
    }
}

#[test]
fn undecided_results_are_reported() {
    // The nearest double of 1 is decided although the sum is not exact.
    let exact = nearest(&Identities(1.0)).unwrap();
    assert_eq!(exact, [1.0, 0.0, std::f64::consts::FRAC_PI_2, 1.5]);
    // Whether it is above 1 is not, nor whether 2.25^0.5 is above 1.5.
    let next = std::f64::consts::FRAC_PI_2.next_up();
    assert_eq!(
        upward(&Identities(1.0)),
        Err(Undecided {
            assumed: [1.0, 0.0, next, 1.5]
        })
    );
    // Outside of the domain.
    let Err(Undecided { assumed }) = nearest(&Identities(1.5)) else {
        panic!("sqrt(1 - 1.5^2)");
    };
    assert_eq!(assumed[0], 1.0);
    assert!(assumed[1].is_nan() && assumed[2].is_nan());
    assert!(nearest(&Sum(&[f64::NAN])).unwrap_err().assumed[0].is_nan());
}

/// The rounding test itself, with bounds of all sizes around ties and doubles.
#[test]
fn rounding_test_never_decides_wrongly() {
    let mut stream = Stream(6);
    let mut decided = 0;
    for _ in 0..60_000 {
        let hi = awkward(&mut stream, 5);
        let unit = libm::ldexp(1.0, libm::frexp(hi).1 - 53);
        let near = [0.0, 0.5, -0.25, 0.25][(stream.next() % 4) as usize];
        let size = libm::scalbn(unit, -((stream.next() % 60) as i32));
        let value = Dd::sum(hi, near * unit + (stream.unit() - 0.5) * size);
        let error = match stream.next() % 5 {
            0 => 0.0,
            _ => stream.unit() * libm::scalbn(unit, -((stream.next() % 60) as i32)),
        };
        let exact = rational(value.hi) + rational(value.lo);
        for rounding in [Rounding::Nearest, Rounding::Up] {
            let low = rounded_rational(&(&exact - rational(error)), rounding);
            let high = rounded_rational(&(&exact + rational(error)), rounding);
            match rounding.decide(value, error) {
                Some(double) => {
                    assert_eq!((low, high), (double, double), "{value:?} +- {error:e}");
                    decided += 1;
                }
                // It may give up next to the limit, but not without an error.
                None => assert!(error != 0.0 && (low != high || error > 0.0)),
            }
        }
    }
    assert!(decided > 60_000, "{decided}");
    for error in [f64::NAN, f64::INFINITY] {
        assert_eq!(Rounding::Nearest.decide(Dd::ONE, error), None);
    }
    assert_eq!(Rounding::Up.decide(Dd::NAN, 0.0), None);
}

/// A polynomial, a dot product and a product with addition.
struct Combined<'a> {
    x: f64,
    a: &'a [f64],
    b: &'a [f64],
}

impl Formula<3> for Combined<'_> {
    fn evaluate<T: Real>(&self) -> [T; 3] {
        let coefficients: Vec<T> = self.a.iter().map(|&a| T::from(a)).collect();
        let x = T::from(self.x);
        [
            x.polynomial(&coefficients),
            T::dot(self.a, self.b),
            x.mul_add(self.a[0], T::from(self.b[0])),
        ]
    }
}

#[test]
fn combined_forms_are_rounded_once() {
    let mut stream = Stream(7);
    for index in 0..4_000 {
        let count = 1 + index % 12;
        let mut draw = |exponents| -> Vec<f64> {
            (0..count)
                .map(|_| awkward(&mut stream, exponents))
                .collect()
        };
        let (mut a, mut b) = (draw(20), draw(20));
        let x = draw(1)[0];
        if index % 2 == 0 {
            // Sums that cancel to the last places.
            let (c, d): (Vec<f64>, Vec<f64>) = (a.clone(), b.iter().map(|b| -b).collect());
            a.extend(c.iter().map(|c| c.next_up()));
            b.extend(d);
        }
        let products = a.iter().zip(&b).map(|(&a, &b)| rational(a) * rational(b));
        let exact = [
            a.iter().rev().fold(BigRational::zero(), |sum, &a| {
                sum * rational(x) + rational(a)
            }),
            products.sum(),
            rational(x) * rational(a[0]) + rational(b[0]),
        ];
        let formula = Combined { x, a: &a, b: &b };
        for rounding in [Rounding::Nearest, Rounding::Up] {
            let expected = exact
                .each_ref()
                .map(|exact| rounded_rational(exact, rounding));
            assert_eq!(
                rounded(&formula, rounding),
                Ok(expected),
                "{x}, {a:?}, {b:?}"
            );
        }
    }
    assert_eq!(Dd::ONE.polynomial(&[]), Dd::ZERO);
}

/// `e` from its series, and a cube root from Newton's iteration.
struct Limits(f64);

impl Formula<2> for Limits {
    fn evaluate<T: Real>(&self) -> [T; 2] {
        let (mut sum, mut term, mut k) = (T::from(1.0), T::from(1.0), 1.0);
        while libm::ilogb(term.to_f64()) > -T::BITS.min(1000) {
            term = term / k;
            sum = sum + term;
            k += 1.0;
        }
        // The rest is below the last term.
        let e = sum.with_remainder(term);

        // The relative error d becomes less than 2 d^2, once it is below 1/4.
        let mut root = T::from(libm::cbrt(self.0));
        let mut error = T::from(libm::scalbn(1.0, -40));
        for _ in 0..(T::BITS / 40).ilog2() + 1 {
            root = (root.scale(1) + T::from(self.0) / (root * root)) / 3.0;
            error = (error * error).scale(1);
        }
        [e, root.with_remainder(root * error)]
    }
}

#[test]
fn remainders_count() {
    for x in [2.0, 10.0, 0.3, 1.0e-30, 27.0] {
        let [e, root] = nearest(&Limits(x)).unwrap();
        assert_eq!(e, std::f64::consts::E);
        let half_step = |other: f64| (rational(root) + rational(other)) / BigInt::from(2);
        let cube = |x: BigRational| &x * &x * &x;
        assert!(cube(half_step(root.next_down())) < rational(x));
        assert!(cube(half_step(root.next_up())) > rational(x));
    }
    assert_eq!(std::mem::size_of::<Bounded<Wide<36>>>(), 328);
    let doubtful = Bounded::<Dd>::from(1.0).with_remainder(Bounded::from(-1.0e-16));
    assert!(doubtful.round(Rounding::Nearest).is_err());
}

/// Midpoints (for rounding upward: doubles) that are reached through an inexact
/// step, which no precision decides.
struct Detour {
    x: f64,
    kind: u32,
}

impl Formula<1> for Detour {
    fn evaluate<T: Real>(&self) -> [T; 1] {
        let x = T::from(self.x);
        // A midpoint next to x, exactly.
        let midpoint = x + T::from(self.x.next_up()) - x;
        let midpoint = x + (midpoint - x).scale(-1);
        [match self.kind {
            0 => midpoint / 3.0 * 3.0,
            1 => midpoint / T::from(7.0).sqrt() * T::from(7.0).sqrt(),
            2 => (midpoint / T::from(0.1) * midpoint * T::from(0.1)).sqrt(),
            3 => midpoint * T::from(0.3).sin_cos().0 / T::from(0.3).sin(),
            4 => x / 3.0 * 3.0,
            5 => (x * x / 7.0 * 7.0).sqrt(),
            _ => x.ln().exp(),
        }]
    }
}

#[test]
fn undecided_midpoints_go_to_even() {
    let mut stream = Stream(8);
    let (mut undecided, mut upper) = (0, 0);
    for index in 0..6_000 {
        let x = libm::scalbn(1.0 + stream.unit(), (stream.next() % 100) as i32 - 50);
        let kind = index % 7;
        let detour = Detour { x, kind };
        let (even, above) = if x.to_bits() & 1 == 0 {
            (x, x.next_up())
        } else {
            (x.next_up(), x.next_up())
        };
        let to_nearest = nearest(&detour);
        let up = upward(&detour);
        if kind < 4 {
            // The value is the midpoint between x and the next double.
            // A quotient by 3 is exact for a third of them.
            undecided += usize::from(to_nearest.is_err());
            assert_eq!(
                to_nearest.or_else(Undecided::assume),
                Ok([even]),
                "{x:e}, {kind}"
            );
            assert_eq!(up, Ok([above]), "{x:e}, {kind}");
        } else {
            // The value is x.
            assert_eq!(to_nearest, Ok([x]), "{x:e}, {kind}");
            upper += usize::from(up.is_err());
            assert_eq!(up.or_else(Undecided::assume), Ok([x]), "{x:e}, {kind}");
        }
    }
    println!("{undecided} midpoints and {upper} doubles not decided");
    assert!(undecided > 3_000 && upper > 2_000, "{undecided}, {upper}");
    // There is nothing to assume outside of a domain.
    assert!(nearest(&Identities(1.5))
        .or_else(Undecided::assume)
        .is_err());
}

/// What a bound lost to NaN or underflow, a power whose inverse lost its low
/// part, and arguments at the ends of the range of a function.
#[test]
fn bounds_and_ranges_hold_at_their_ends() {
    // An expression in the two arguments `a` and `b`, with its value.
    macro_rules! check {
        ($expected:expr, |$t:ident| $body:expr) => {{
            struct Case;
            impl Formula<1> for Case {
                fn evaluate<$t: Real>(&self) -> [$t; 1] {
                    [$body]
                }
            }
            let expected: f64 = $expected;
            assert_eq!(nearest(&Case), Ok([expected]), "{}", stringify!($body));
        }};
    }
    // The divisor is 1e-33 plus nothing, with a bound far above it.
    let quotient = rational(1.0e-20) / rational(1.0e-33);
    check!(rounded_rational(&quotient, Rounding::Nearest), |T| {
        let nothing = T::from(9.4).sqrt() * T::from(9.4).sqrt() - 9.4;
        T::from(1.0e6).max(T::from(1.0e-20) / (nothing + 1.0e-33))
    });
    check!(1.0, |T| {
        let nothing = T::from(9.4).sqrt() * T::from(9.4).sqrt() - 9.4;
        (nothing / T::from(1.0e-33)).exp()
    });
    check!(-rounded_rational(&quotient, Rounding::Nearest), |T| {
        let nothing = T::from(9.4).sqrt() * T::from(9.4).sqrt() - 9.4;
        T::from(-1.0e6).min(T::from(-1.0e-20) / (nothing + 1.0e-33))
    });
    // exp(600) + 1, where the first bound of the exponent is infinite.
    check!(3.773_020_300_929_752_3e260, |T| {
        let nothing = T::from(2.001).sqrt() * T::from(2.001).sqrt() - 2.001;
        (T::from(-9.0e-30) / (nothing - 1.5e-32)).exp() + 1.0
    });
    for x in [1.0e-154, 1.3e-154, 1.9e-154, 1.1e-103, 3.0e-39] {
        struct Power(f64, i32);
        impl Formula<1> for Power {
            fn evaluate<T: Real>(&self) -> [T; 1] {
                // Both ways are the same power.
                let power = T::from(self.0).powi(self.1);
                let other = T::from(self.0).pow(T::from(f64::from(self.1)));
                [power.max(other)]
            }
        }
        for n in [-2i32, -3, -8] {
            let exact = num_traits::pow(rational(x), n.unsigned_abs() as usize).recip();
            if exact > rational(f64::MAX) {
                assert_eq!(nearest(&Power(x, n)), Ok([f64::INFINITY]), "{x:e}^{n}");
                continue;
            }
            let expected = rounded_rational(&exact, Rounding::Nearest);
            assert_eq!(nearest(&Power(x, n)), Ok([expected]), "{x:e}^{n}");
        }
    }
    check!(9.85967654375977e-305, |T| T::from(-700.0)
        .exp()
        .scale(-200)
        .scale(200));
    struct Tail;
    impl Formula<1> for Tail {
        fn evaluate<T: Real>(&self) -> [T; 1] {
            [-T::from(-40.0).normal_tail().scale(-300)]
        }
    }
    assert_eq!(upward(&Tail), Ok([-4.909_093_465_297_726e-91]));
    check!(-713.8013788281542, |T| (T::from(1.0e-310) - 1.0).ln_1p());
    assert!(Dd::sum(-1.0, 1.0e-310).ln_1p().hi.is_nan());
    // Q(x) = exp(-2e12): x^2 is near 4e12 - ln(2 pi 4e12).
    check!(1_999_999.999_992_286, |T| {
        let p = T::from(-1.0e12).exp();
        (p * p).normal_tail_inverse()
    });
    check!(1.0, |T| T::from(1.0e13).tanh());
    check!(1.0, |T| T::from(1.0e300).tanh());
    check!(-1.0, |T| T::from(-1.0e13).exp_m1());
    check!(-1.0, |T| T::from(-1.0e300).exp_m1());
    check!(f64::INFINITY, |T| T::from(1.0e13).exp());
    check!(0.0, |T| T::from(-1.0e300).exp());
    // Out of range, but not wrong.
    struct Large;
    impl Formula<3> for Large {
        fn evaluate<T: Real>(&self) -> [T; 3] {
            let x = T::from(1.0e300);
            [x.exp(), x.sin(), x.sinh()]
        }
    }
    let Err(Undecided { assumed }) = nearest(&Large) else {
        panic!("beyond the range of the functions");
    };
    assert!(assumed.iter().all(|x| x.is_nan()));
    check!(f64::INFINITY, |T| T::from(1.0e13).cosh());
    check!(0.0, |T| T::from(0.5).pow(T::from(1.0e10)));
    check!(0.0, |T| T::from(0.5).pow(T::from(1.0e300)));
    check!(0.0, |T| T::from(1.0e300).normal_tail());
    check!(1.0, |T| T::from(-1.0e300).normal_tail());
}

/// A formula given as an expression in the type `$t`.
// A benchmark compiles this file without its tests.
#[allow(unused_macros)]
macro_rules! formula {
    (|$t:ident| $body:expr) => {{
        struct Case;
        impl Formula<1> for Case {
            fn evaluate<$t: Real>(&self) -> [$t; 1] {
                [$body]
            }
        }
        Case
    }};
}

/// Quotients by numbers next to the least one of the wide numbers.
#[test]
fn bounds_hold_for_divisors_of_every_size() {
    // Exactly 1, 2^-(2^59 + 2^30) and its inverse, and the root of 2 by way of
    // both.
    let detour = formula!(|T| {
        let b = T::from(0.5).powi(1 << 30).powi((1 << 29) + 1);
        let c = T::from(2.0).powi(1 << 30).powi((1 << 29) + 1);
        let r = T::from(2.0).sqrt();
        ((r * r - 2.0).scale(230) + 1.0) / b / c
    });
    assert_eq!(nearest(&detour), Ok([1.0]));
    fn root<const N: usize>(last: i32) -> Bounded<Wide<N>> {
        let power = |x: f64| Bounded::<Wide<N>>::from(x).powi(1 << 30).powi(last);
        Bounded::from(2.0).sqrt() / power(0.5) / power(2.0)
    }
    // 2^30 last is 2^59 and near 2^60, the end of the range.
    for last in [(1 << 29) - 1, 1 << 29, (1 << 29) + 1, (1 << 30) - 1] {
        let s = root::<36>(last);
        assert_eq!((s * s).compare(Bounded::from(2.0)), None, "{last}");
        let (value, error) = (root::<4>(last).value(), root::<4>(last).error());
        let exact = Wide::<36>::from(2.0).square_root();
        let distance = (Wide::from_limbs_of(value) - exact).magnitude();
        assert_eq!(distance.order(error.to_wide()), Some(Ordering::Less));
    }
}

/// Negative numbers with a size that a double cannot enlarge.
#[test]
fn roots_of_huge_negative_numbers_are_undefined() {
    struct Root(f64);
    impl Formula<1> for Root {
        fn evaluate<T: Real>(&self) -> [T; 1] {
            [T::from(self.0).sqrt() + 1.0]
        }
    }
    let end = f64::MAX.to_bits();
    for bits in (end - 300..=end).chain([1.0f64.to_bits(), 1]) {
        let x = -f64::from_bits(bits);
        for result in [nearest(&Root(x)), upward(&Root(x))] {
            assert!(result.unwrap_err().assumed[0].is_nan(), "{x:e}");
        }
    }
    struct Arc(f64);
    impl Formula<2> for Arc {
        fn evaluate<T: Real>(&self) -> [T; 2] {
            let x = T::from(self.0);
            [x.asin() + 1.0, x.acos() + 1.0]
        }
    }
    // 2^512.
    let edge = libm::scalbn(1.0, 512);
    for offset in 0..600 {
        for bits in [edge.to_bits() - offset, edge.to_bits() + offset] {
            for x in [f64::from_bits(bits), -f64::from_bits(bits)] {
                let undefined = nearest(&Arc(x)).unwrap_err();
                assert!(undefined.assumed.iter().all(|x| x.is_nan()), "{x:e}");
            }
        }
    }
}

/// Operations with a double as the second operand, for the doubles at both ends
/// of their range.
#[test]
fn operands_at_the_ends_of_the_doubles() {
    struct Operand {
        kind: u32,
        a: f64,
        b: f64,
    }
    impl Formula<1> for Operand {
        fn evaluate<T: Real>(&self) -> [T; 1] {
            let (a, b) = (T::from(self.a), self.b);
            [match self.kind {
                0 => a * b,
                1 => a / b,
                2 => a.mul_add(b, T::from(1.0)),
                3 => a * T::from(b),
                4 => a / T::from(b),
                // The same with a bound that is not zero.
                5 => a.sqrt() * a.sqrt() * b,
                _ => a.sqrt() * a.sqrt() / b,
            }]
        }
    }
    let end = f64::MAX.to_bits();
    let mut operands: Vec<f64> = [0, 1, 254, 255, 256, 257, 300]
        .map(|below| f64::from_bits(end - below))
        .into();
    operands.extend([5.0e-324, 1.5e-323, 1.0e-310, f64::MIN_POSITIVE, 1.0, 3.0]);
    for size in operands {
        for b in [size, -size] {
            for a in [0.0, 0.5, 1.0, 0.75, 1.0e-300, 0.3] {
                for kind in 0..7 {
                    let (x, y) = (rational(a), rational(b));
                    let exact = match kind {
                        0 | 3 | 5 => x * y,
                        2 => x * y + rational(1.0),
                        _ => x / y,
                    };
                    let expected = rounded_rational(&exact, Rounding::Nearest);
                    let got = nearest(&Operand { kind, a, b });
                    let got = got.or_else(Undecided::assume);
                    assert_eq!(got, Ok([expected]), "{kind}: {a:e}, {b:e}");
                    let expected = rounded_rational(&exact, Rounding::Up);
                    let up = upward(&Operand { kind, a, b });
                    let up = up.or_else(Undecided::assume);
                    assert_eq!(up, Ok([expected]), "{kind}: {a:e}, {b:e}");
                }
            }
        }
    }
}

/// All functions of arguments down to the end of the range of the exponents,
/// where a square or cube is out of it.
#[test]
fn functions_of_tiny_arguments_end() {
    struct Tiny {
        function: Function,
        exponent: f64,
        negative: bool,
    }
    impl Formula<1> for Tiny {
        fn evaluate<T: Real>(&self) -> [T; 1] {
            let quarter = T::from(0.25 * self.exponent).exp();
            let half = quarter * quarter;
            let x = if self.negative { -half } else { half } * half;
            [match self.function {
                Atan2 => x.atan2(T::from(1.0)),
                function => apply(function, [x, x], 3),
            }]
        }
    }
    // Up to 2^-2^59.9.
    let exponents = [
        -8.0e2, -2.0e3, -1.0e9, -1.4e17, -2.8e17, -4.1e17, -5.5e17, -7.4e17,
    ];
    for exponent in exponents {
        for negative in [false, true] {
            for (function, name, _) in FUNCTIONS {
                let tiny = Tiny {
                    function,
                    exponent,
                    negative,
                };
                let (to_nearest, up) = (nearest(&tiny), upward(&tiny));
                let case = format!("{name}, {exponent:e}, {negative}");
                let half_pi = std::f64::consts::FRAC_PI_2;
                let expected = match function {
                    // Not defined, or by way of a value near the exponent
                    // itself.
                    Ln | Pow | NormalTailInverse if negative => {
                        assert!(to_nearest.is_err() && up.is_err(), "{case}");
                        continue;
                    }
                    Ln | NormalTailInverse => continue,
                    Exp | Cos | Cosh | Pow => 1.0,
                    NormalTail => 0.5,
                    LnNormalTail => -std::f64::consts::LN_2,
                    Acos => half_pi,
                    // x^3 and x may be too small for a number at all.
                    Powi => {
                        assert!(!matches!(to_nearest, Ok([x]) if x != 0.0), "{case}");
                        continue;
                    }
                    _ => 0.0,
                };
                assert_eq!(to_nearest, Ok([expected]), "{case}");
                if expected == 0.0 {
                    let least = if negative { 0.0 } else { 5.0e-324 };
                    assert_eq!(up, Ok([least]), "{case}");
                }
            }
        }
    }
    let up = upward(&formula!(|T| T::from(-2.8e17).exp().normal_tail()));
    assert_eq!(up.or_else(Undecided::assume), Ok([0.5]));
    let ln_half = formula!(|T| T::from(-2.8e17).exp().ln_normal_tail() - T::from(0.5).ln());
    assert_eq!(nearest(&ln_half), Ok([0.0]));
}

/// Numbers that are not zero, but smaller than every wide number, or lost in a
/// sum. Rounding downward is rounding the negative number upward.
#[test]
fn directed_roundings_see_what_underflows() {
    // The two directed roundings, and the nearest double.
    macro_rules! check {
        ($down:expr, $near:expr, $up:expr, |$t:ident| $body:expr) => {{
            let name = stringify!($body);
            assert_eq!(upward(&formula!(|$t| $body)), Ok([$up]), "up {name}");
            assert_eq!(nearest(&formula!(|$t| $body)), Ok([$near]), "{name}");
            let down = upward(&formula!(|$t| -($body)));
            assert_eq!(down, Ok([0.0 - $down]), "down {name}");
        }};
    }
    const LEAST: f64 = 5.0e-324;
    const BELOW: f64 = 1.0 - f64::EPSILON / 2.0;
    const ABOVE: f64 = 1.0 + f64::EPSILON;
    {
        check!(0.0, 0.0, LEAST, |T| T::from(-1.0e300).exp());
        check!(0.0, 0.0, LEAST, |T| T::from(-1.0e17).exp());
        check!(0.0, 0.0, LEAST, |T| T::from(1.0e300).normal_tail());
        check!(0.0, 0.0, LEAST, |T| T::from(1.0e6).normal_tail());
        check!(0.0, 0.0, LEAST, |T| T::from(0.5).pow(T::from(1.0e300)));
        check!(-LEAST, 0.0, 0.0, |T| T::from(-1.0e300).ln_normal_tail());
        check!(-LEAST, 0.0, 0.0, |T| T::from(-1.0e6).ln_normal_tail());
        check!(-1.0, -1.0, -BELOW, |T| T::from(-1.0e300).exp_m1());
        check!(-1.0, -1.0, -BELOW, |T| T::from(-1.0e5).exp_m1());
        check!(BELOW, 1.0, 1.0, |T| T::from(-1.0e300).normal_tail());
        check!(BELOW, 1.0, 1.0, |T| T::from(-1.0e4).normal_tail());
        check!(BELOW, 1.0, 1.0, |T| T::from(1.0e300).tanh());
        check!(BELOW, 1.0, 1.0, |T| T::from(1.0e5).tanh());
        check!(-1.0, -1.0, -BELOW, |T| T::from(-1.0e300).tanh());
        check!(1.0, 1.0, ABOVE, |T| T::from(-1.0e300).exp() + 1.0);
        check!(1.0, 1.0, ABOVE, |T| T::from(-1.0e17).exp() + 1.0);
        check!(0.0, 0.0, LEAST, |T| T::from(-1.0e300).exp() * 1.0e300);
        check!(-LEAST, 0.0, 0.0, |T| T::from(-1.0e300).exp() / -1.0e-300);
        check!(0.0, 0.0, LEAST, |T| T::from(-1.0e300).exp().sqrt());
        check!(0.0, 0.0, LEAST, |T| T::from(-1.0e300).exp().powi(2));
        check!(-LEAST, 0.0, 0.0, |T| {
            (-T::from(-1.0e300).exp()).max(T::from(-1.0))
        });
        check!(0.0, 0.0, LEAST, |T| (-T::from(-1.0e300).exp()).abs());
        // A midpoint, moved by less than any wide number.
        check!(1.0, ABOVE, ABOVE, |T| {
            T::from(1.0) + f64::EPSILON / 2.0 + T::from(-1.0e300).exp()
        });
        check!(1.0, 1.0, ABOVE, |T| {
            T::from(1.0) + f64::EPSILON / 2.0 - T::from(-1.0e300).exp()
        });
        // The other end.
        check!(f64::MAX, f64::MAX, f64::INFINITY, |T| {
            T::from(-1.0e300).exp() + f64::MAX
        });
        check!(f64::MAX.next_down(), f64::MAX, f64::MAX, |T| {
            -T::from(-1.0e300).exp() + f64::MAX
        });
        // 2^1024 - 2^970 is the midpoint next to infinity.
        check!(f64::MAX, f64::MAX, f64::INFINITY, |T| {
            T::from(f64::MAX) + libm::scalbn(1.0, 970) - T::from(-1.0e300).exp()
        });
        check!(f64::MAX, f64::INFINITY, f64::INFINITY, |T| {
            T::from(f64::MAX) + libm::scalbn(1.0, 970)
        });
        check!(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::MIN, |T| {
            T::from(f64::MIN) - libm::scalbn(1.0, 970)
        });
        check!(f64::MAX, f64::INFINITY, f64::INFINITY, |T| {
            T::from(1.0e13).exp()
        });
        check!(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::MIN, |T| {
            -T::from(1.0e13).cosh()
        });
    }
    // Where the side is lost, nothing is assumed.
    let lost = formula!(|T| T::from(-1.0e300).exp().sin());
    assert!(upward(&lost).unwrap_err().assumed[0].is_nan());
    let lost = formula!(|T| T::from(-1.0e300).exp() - T::from(-1.0e301).exp());
    assert!(upward(&lost).unwrap_err().assumed[0].is_nan());
    assert_eq!(nearest(&lost), Ok([0.0]));
    macro_rules! check_lost {
        ($near:expr, |$t:ident| $body:expr) => {{
            let name = stringify!($body);
            let open = upward(&formula!(|$t| $body)).unwrap_err();
            assert!(open.assumed[0].is_nan(), "{name}: {open:?}");
            assert_eq!(nearest(&formula!(|$t| $body)), Ok([$near]), "{name}");
        }};
    }
    check_lost!(1.0, |T| T::from(-1.0e300).exp().exp());
    check_lost!(1.0, |T| T::from(-1.0e300).exp().cosh());
    check_lost!(1.0, |T| T::from(-1.0e300).exp().cos());
    check_lost!(1.0, |T| (T::from(-1.0e300).exp() + 1.0).powi(3));
    check_lost!(1.0, |T| T::from(2.0).pow(T::from(-1.0e300).exp()));
    check_lost!(1.0, |T| (T::from(-1.0e300).exp() + 1.0) / 3.0 * 3.0);
    check_lost!(1.0, |T| {
        let one = T::from(1.0) / 3.0 * 3.0;
        one.max(T::from(-1.0e300).exp() + 1.0)
    });
    // A term with an unknown sign, too small for the sum.
    check_lost!(1.0, |T| {
        let tiny = T::from(-1.0e300).exp() - T::from(-1.0e301).exp();
        tiny + T::from(0.5).powi(1 << 30) * tiny + 1.0
    });
    // An order that only the side gives.
    let sign = formula!(|T| match T::from(-1.0e300).exp().compare(T::from(0.0)) {
        Some(Ordering::Greater) => T::from(1.0),
        _ => T::undecided(),
    });
    assert_eq!(nearest(&sign), Ok([1.0]));
}

/// Numbers next to the least wide one, `2^-2^60`.
#[test]
fn numbers_at_the_end_of_the_range_keep_their_sign() {
    fn power<T: Real>() -> T {
        T::from(0.5).powi(1 << 30).powi(1 << 30)
    }
    macro_rules! check {
        ($near:expr, $up:expr, |$t:ident| $body:expr) => {{
            let name = stringify!($body);
            assert_eq!(upward(&formula!(|$t| $body)), Ok([$up]), "up {name}");
            assert_eq!(nearest(&formula!(|$t| $body)), Ok([$near]), "{name}");
        }};
    }
    const LEAST: f64 = 5.0e-324;
    check!(0.0, LEAST, |T| power::<T>());
    check!(0.0, 0.0, |T| -power::<T>());
    check!(0.0, 0.0, |T| power::<T>() * power::<T>() - power::<T>());
    check!(0.0, LEAST, |T| power::<T>() - power::<T>() * power::<T>());
    check!(0.0, 0.0, |T| {
        let x = power::<T>() * 0.5;
        x * x - x
    });
    check!(0.0, LEAST, |T| {
        let x = power::<T>() * 0.5;
        x - x * x
    });
    check!(-1.0, -1.0, |T| {
        let x = power::<T>() * 0.5;
        match (x * x).compare(x) {
            Some(Ordering::Less) => T::from(-1.0),
            _ => T::undecided(),
        }
    });
    // The bound of the exponential function is larger than the other number.
    macro_rules! check_open {
        (|$t:ident| $body:expr) => {{
            let open = formula!(|$t| $body);
            assert!(upward(&open).unwrap_err().assumed[0].is_nan());
            assert_eq!(nearest(&open), Ok([0.0]));
        }};
    }
    check_open!(|T| T::from(-1.0e300).exp() - power::<T>() * 0.5);
    check_open!(|T| power::<T>() * 0.5 - T::from(-1.0e300).exp());
}

/// Every kind of value and error far below the least double: the value zero or
/// not, each side, and the error zero, smaller or larger than the value.
#[test]
fn tiny_numbers_round_by_their_sign() {
    fn check<const N: usize>() {
        const END: i64 = -(1 << 60);
        for unit in [END - 2, END - 1, END, END + 1, END / 2, -5_000, -1_250] {
            // The value is two units. An error of 2^-1080 is not tiny.
            let errors = [0, 1, 3].map(|d| (f64::from(d), Scaled::new(f64::from(d), unit)));
            let errors = errors.into_iter().chain([(9.0, Scaled::new(1.0, -1080))]);
            for (d, error) in errors {
                for v in [-2.0, 0.0, 2.0] {
                    let value = Wide::<N>::from(v).scale(unit);
                    for side in [Side::Any, Side::Above, Side::Below, Side::Lost] {
                        check_case(value, v, d, error.with_side(side), unit);
                    }
                }
            }
        }
    }
    fn check_case<const N: usize>(value: Wide<N>, v: f64, d: f64, error: Scaled, unit: i64) {
        let case = format!("{v} +- {d}, {error:?}, {unit}");
        // Without the end of the interval that does not belong to it.
        let (low, high) = match error.side() {
            Side::Above => (v + 0.5, v + d),
            Side::Below => (v - d, v - 0.5),
            Side::Any | Side::Lost => (v - d, v + d),
        };
        let number = Bounded::new((value, error));
        assert_eq!(number.round(Rounding::Nearest), Ok(0.0), "{case}");
        let up = number.round(Rounding::Up);
        if low > 0.0 {
            assert_eq!(up, Ok(5.0e-324), "{case}");
        } else if high <= 0.0 {
            assert_eq!(up, Ok(0.0), "{case}");
        } else {
            let assumed = up.unwrap_err();
            let known = error.side() == Side::Any && d < 9.0;
            assert!(
                if known {
                    assumed == 0.0
                } else {
                    assumed.is_nan()
                },
                "{case}"
            );
        }
        let expected = if low > 0.0 {
            Some(Ordering::Greater)
        } else if high < 0.0 {
            Some(Ordering::Less)
        } else if low == high {
            Some(Ordering::Equal)
        } else {
            None
        };
        let order = number.compare(Bounded::from(0.0));
        // An error above the size leaves the order open, whatever its side.
        let open = v != 0.0 && d > v.abs();
        assert_eq!(order, expected.filter(|_| !open), "{case}");
    }
    check::<4>();
    check::<36>();
}

/// Rational expressions with a number that is not zero but smaller than all
/// others, against rational numbers with `2^-12000` in its place.
struct WithInfinitesimal(Vec<(u32, usize, usize, f64)>);

impl WithInfinitesimal {
    fn exact(&self) -> Option<BigRational> {
        let tiny = BigRational::new(BigInt::from(1), BigInt::from(1) << 12_000);
        let mut v = vec![tiny.clone(), -tiny];
        for &(kind, a, b, x) in &self.0 {
            let (a, b, x) = (v[a].clone(), v[b].clone(), rational(x));
            v.push(match kind {
                0 => a + b,
                1 => a - b,
                2 => a * b,
                3 if b.is_zero() => return None,
                3 => a / b,
                4 => a + x,
                5 => a * x,
                6 => a / x,
                7 => a.abs(),
                8 => a.max(b),
                9 => a.min(b),
                _ => x,
            });
        }
        v.pop()
    }
}

impl Formula<1> for WithInfinitesimal {
    fn evaluate<T: Real>(&self) -> [T; 1] {
        let tiny = T::from(-1.0e300).exp();
        let mut v = vec![tiny, -tiny];
        for &(kind, a, b, x) in &self.0 {
            let (a, b) = (v[a], v[b]);
            v.push(match kind {
                0 => a + b,
                1 => a - b,
                2 => a * b,
                3 => a / b,
                4 => a + x,
                5 => a * x,
                6 => a / x,
                7 => a.abs(),
                8 => a.max(b),
                9 => a.min(b),
                _ => T::from(x),
            });
        }
        [v.pop().unwrap()]
    }
}

#[test]
fn sides_agree_with_rational_numbers() {
    let mut stream = Stream(12);
    let (mut decided, mut open, mut moved) = (0, 0, 0);
    for _ in 0..3_000 {
        let mut steps = Vec::new();
        for step in 0..1 + stream.next() % 6 {
            let count = 2 + step;
            let last = !stream.next().is_multiple_of(3);
            let a = if last {
                count - 1
            } else {
                stream.next() % count
            };
            let b = stream.next() % count;
            let (a, b) = if stream.next().is_multiple_of(2) {
                (a, b)
            } else {
                (b, a)
            };
            let x = match stream.next() % 8 {
                0 => 1.0 + f64::EPSILON,
                1 => f64::EPSILON / 2.0,
                2 => f64::MAX,
                3 => 5.0e-324,
                _ => awkward(&mut stream, 60),
            };
            let kind = (stream.next() % 11) as u32;
            // No quotient by zero.
            let x = if x == 0.0 { 1.0 } else { x };
            steps.push((kind, a as usize, b as usize, x));
        }
        let formula = WithInfinitesimal(steps);
        let Some(exact) = formula.exact() else {
            continue;
        };
        for rounding in [Rounding::Nearest, Rounding::Up] {
            let expected = rounded_rational(&exact, rounding);
            match rounded(&formula, rounding) {
                Ok([value]) => {
                    assert_eq!(value, expected, "{:?}", formula.0);
                    decided += 1;
                    // The infinitesimal part counts.
                    if expected.is_infinite() {
                        continue;
                    }
                    let double = rational(expected);
                    let distance = (double - &exact).abs();
                    let small = rational(1.0e-300) * rational(1.0e-300) * rational(1.0e-300);
                    moved += usize::from(!distance.is_zero() && distance < small);
                }
                Err(_) => open += 1,
            }
        }
    }
    println!("{decided} decided, {open} open, {moved} next to a double");
    assert!(decided > 3_000 && moved > 500, "{decided}, {moved}");
}

/// An assumption needs a bound far below the distance of the two doubles, and
/// `x^0` a number.
#[test]
fn nothing_is_assumed_from_a_wide_bound() {
    struct Loose(i32);
    impl Formula<1> for Loose {
        fn evaluate<T: Real>(&self) -> [T; 1] {
            let midpoint = T::from(1.0) + f64::EPSILON / 2.0;
            [midpoint.with_remainder(T::from(1.0).scale(self.0))]
        }
    }
    // The distance is 2^-52, the bound has to be below 2^-180.
    for (power, assumed) in [(-60, false), (-179, false), (-182, true), (-900, true)] {
        let result = nearest(&Loose(power));
        assert_eq!(result.unwrap_err().assumed[0] == 1.0, assumed, "{power}");
        assert_eq!(result.or_else(Undecided::assume).is_ok(), assumed);
    }
    for undefined in [
        nearest(&formula!(|T| T::from(-1.0).sqrt().pow(T::from(0.0)))),
        nearest(&formula!(|T| T::from(-1.0).sqrt().powi(0))),
        nearest(&formula!(|T| (T::from(1.0) / 0.0).powi(0))),
        nearest(&formula!(|T| {
            let zero = T::from(2.0).sqrt() * T::from(2.0).sqrt() - 2.0;
            (T::from(1.0) / zero).powi(0)
        })),
    ] {
        assert!(undefined.unwrap_err().assumed[0].is_nan());
    }
    assert_eq!(nearest(&formula!(|T| T::from(-3.0).powi(0))), Ok([1.0]));
    let power = formula!(|T| T::from(0.0).pow(T::from(0.0)));
    assert_eq!(nearest(&power), Ok([1.0]));
    // A product whose low part is not a number, as in Dekker's product of such
    // factors, has an infinite bound.
    let (_, low) = two_prod_split(1.1e303, 1.3);
    assert!(low.is_nan());
    assert!(Narrow::rounding(0.0, low, false).is_infinite());
    let product = formula!(|T| T::product(1.1e303, 1.3));
    assert_eq!(nearest(&product), Ok([1.1e303 * 1.3]));
}

/// One operation of [`Tree`], with the indices of its arguments among the
/// leaves and earlier results.
#[derive(Clone, Copy, Debug)]
enum Node {
    Function(Function, usize, usize, i32),
    Sum(usize, usize),
    Difference(usize, usize),
    Product(usize, usize),
    Quotient(usize, usize),
    /// Sum, product and quotient with a double.
    PlusDouble(usize, f64),
    TimesDouble(usize, f64),
    OverDouble(usize, f64),
    DoubleProduct(f64, f64),
    Negated(usize),
    Abs(usize),
    Max(usize, usize),
    Min(usize, usize),
    Scale(usize, i32),
    Sqrt(usize),
    MulAdd(usize, f64, usize),
    Polynomial(usize, usize, usize),
    Pi,
    Decimal(usize),
    /// The larger one by [`Real::compare`], or undecided.
    Branch(usize, usize),
}

const DECIMALS: [Decimal; 5] = [
    Decimal::new("0.1"),
    Decimal::new("398600.4415"),
    Decimal::new("-7.292115e-5"),
    Decimal::new("6.62607015e-34"),
    Decimal::new("1.5"),
];

/// A random expression over all operations of [`Real`].
#[derive(Clone, Debug)]
struct Tree {
    leaves: Vec<f64>,
    nodes: Vec<Node>,
}

impl Tree {
    /// All results, the leaves first.
    fn values<T: Real>(&self) -> Vec<T> {
        let mut values: Vec<T> = self.leaves.iter().map(|&x| T::from(x)).collect();
        for &node in &self.nodes {
            let value = self.apply(node, &values);
            values.push(value);
        }
        values
    }

    fn apply<T: Real>(&self, node: Node, v: &[T]) -> T {
        match node {
            Node::Function(function, a, b, n) => apply(function, [v[a], v[b]], n),
            Node::Sum(a, b) => v[a] + v[b],
            Node::Difference(a, b) => v[a] - v[b],
            Node::Product(a, b) => v[a] * v[b],
            Node::Quotient(a, b) => v[a] / v[b],
            Node::PlusDouble(a, x) => v[a] + x,
            Node::TimesDouble(a, x) => v[a] * x,
            Node::OverDouble(a, x) => v[a] / x,
            Node::DoubleProduct(x, y) => T::product(x, y),
            Node::Negated(a) => -v[a],
            Node::Abs(a) => v[a].abs(),
            Node::Max(a, b) => v[a].max(v[b]),
            Node::Min(a, b) => v[a].min(v[b]),
            Node::Scale(a, power) => v[a].scale(power),
            Node::Sqrt(a) => v[a].sqrt(),
            Node::MulAdd(a, x, b) => v[a].mul_add(x, v[b]),
            Node::Polynomial(a, b, c) => v[a].polynomial(&[v[b], v[c], v[a]]),
            Node::Pi => T::pi(),
            Node::Decimal(n) => T::from(DECIMALS[n]),
            Node::Branch(a, b) => match v[a].compare(v[b]) {
                Some(Ordering::Less) => v[b],
                Some(_) => v[a],
                None => T::undecided(),
            },
        }
    }

    /// A double of any size: zeros, subnormal, tiny, huge and ordinary ones.
    fn double(stream: &mut Stream) -> f64 {
        let draw = stream.next();
        let sign = if draw & 1 == 0 { 1.0 } else { -1.0 };
        let exponent = |stream: &mut Stream, low: i32, high: i32| {
            low + (stream.next() % (high - low) as u64) as i32
        };
        match (draw >> 1) % 16 {
            0 => sign * 0.0,
            1 => sign * f64::from_bits(1 + stream.next() % 5),
            2 => sign * f64::from_bits(stream.next() % (1 << 52)),
            3 => {
                let e = exponent(stream, -1022, -880);
                sign * libm::scalbn(1.0 + stream.unit(), e)
            }
            4 => {
                let e = exponent(stream, 880, 1024);
                sign * libm::scalbn(1.0 + stream.unit(), e)
            }
            5 => {
                let e = exponent(stream, -540, -480);
                sign * libm::scalbn(1.0 + stream.unit(), e)
            }
            6 => {
                let e = exponent(stream, 480, 540);
                sign * libm::scalbn(1.0 + stream.unit(), e)
            }
            7 | 8 => awkward(stream, 40),
            9 => sign * ((draw >> 8) % 9) as f64,
            10 => sign * (1.0 - libm::scalbn(stream.unit(), -(((draw >> 8) % 60) as i32))),
            11 => sign * 700.0 * stream.unit(),
            _ => sign * libm::scalbn(1.0 + stream.unit(), exponent(stream, -12, 12)),
        }
    }

    /// A tree whose results are mostly defined: a node outside of a domain is
    /// drawn again, up to three times.
    fn random(stream: &mut Stream) -> Self {
        let leaves = (0..1 + stream.next() % 4)
            .map(|_| Self::double(stream))
            .collect();
        let mut tree = Self {
            leaves,
            nodes: Vec::new(),
        };
        let mut values = tree.values::<Dd>();
        for step in 0..1 + stream.next() % 7 {
            for attempt in 0..4 {
                let count = values.len() as u64;
                // The last result takes part in most nodes.
                let a = if step > 0 && !stream.next().is_multiple_of(4) {
                    count - 1
                } else {
                    stream.next() % count
                } as usize;
                let b = (stream.next() % count) as usize;
                let c = (stream.next() % count) as usize;
                // A double that nearly cancels with the value.
                let near = values[a].hi;
                let near = match stream.next() % 4 {
                    0 => near.next_up(),
                    1 => near.next_down(),
                    _ => near,
                };
                let other = if stream.next().is_multiple_of(2) && near.is_finite() {
                    near
                } else {
                    Self::double(stream)
                };
                let power = [-1, 1, -200, 200, -1100, 1100, -40, 7][(stream.next() % 8) as usize];
                let node = match stream.next() % 38 {
                    k @ 0..=17 => {
                        let n = (stream.next() % 41) as i32 - 20;
                        Node::Function(FUNCTIONS[k as usize].0, a, b, n)
                    }
                    18 | 19 => Node::Sum(a, b),
                    20 | 21 => Node::Difference(a, b),
                    22 | 23 => Node::Product(a, b),
                    24 | 25 => Node::Quotient(a, b),
                    26 | 27 => Node::PlusDouble(a, -other),
                    28 => Node::TimesDouble(a, other),
                    29 => Node::OverDouble(a, other),
                    30 => Node::DoubleProduct(other, Self::double(stream)),
                    31 => [Node::Negated(a), Node::Abs(a)][(stream.next() % 2) as usize],
                    32 => [Node::Max(a, b), Node::Min(a, b)][(stream.next() % 2) as usize],
                    33 => Node::Scale(a, power),
                    34 => Node::Sqrt(a),
                    35 => Node::MulAdd(a, other, b),
                    36 => Node::Polynomial(a, b, c),
                    // The order of an inexact number and itself stays open.
                    _ if a != b && stream.next().is_multiple_of(3) => Node::Branch(a, b),
                    _ => [Node::Pi, Node::Decimal(b % 5)][(stream.next() % 2) as usize],
                };
                let value = tree.apply(node, &values);
                if value.hi.is_finite() || attempt == 3 {
                    values.push(value);
                    tree.nodes.push(node);
                    break;
                }
            }
        }
        tree
    }
}

impl Formula<1> for Tree {
    fn evaluate<T: Real>(&self) -> [T; 1] {
        [*self.values().last().unwrap()]
    }
}

/// What became of the trees.
#[derive(Debug, Default)]
struct Counts {
    trees: usize,
    /// Results without a reference: undefined, or lost to cancellation.
    no_reference: usize,
    /// Results of single nodes that were compared with their bounds.
    contained: usize,
    /// Of these, those with an infinite bound.
    infinite: usize,
    /// Roundings that were decided, and compared with the reference.
    decided: usize,
    /// Roundings that were not decided, and those of them with an assumption.
    undecided: usize,
    assumed: usize,
    /// Of the decided ones, those where the reference allows two results, and
    /// those of them that are not the rounding of the reference itself.
    ambiguous: usize,
    differing: usize,
    /// Results without an assumption although there is a reference.
    refused: usize,
    /// Trees that needed the wider reference.
    repeated: usize,
    /// Roundings where only the last step finds an argument outside of a domain.
    outside: usize,
}

/// The results that a tree allows the driver.
type Allowed = Option<[(f64, f64); 2]>;

/// Checks the bounds of all results of a tree. The reference is the plain
/// evaluation with `N` limbs, without any bounds, where it agrees with the one
/// with `K` limbs in all but 240 bits. Returns what the last result allows for
/// both roundings: two doubles where it lies within the last 300 bits of a
/// double or midpoint, and nothing without a reference.
fn check_bounds<const N: usize, const K: usize>(
    tree: &Tree,
    counts: &mut Counts,
) -> Result<Allowed, String> {
    let bits = 64 * K as i64 - 240;
    let close = tree.values::<Wide<K>>();
    let reference = tree.values::<Wide<N>>();
    let narrow = tree.values::<Bounded<Dd>>();
    let wide = tree.values::<Bounded<Wide<4>>>();
    let mut known = true;
    for (index, (&exact, &close)) in reference.iter().zip(&close).enumerate() {
        let difference = exact - Wide::from_limbs_of(close);
        known &= !exact.is_nan()
            && !close.is_nan()
            && (difference.is_zero()
                || !exact.is_zero() && difference.exponent() < exact.exponent() - bits);
        if !known {
            return Ok(None);
        }
        let holds = |value: Wide<N>, error: Wide<N>| {
            let distance = (value - exact).magnitude();
            // The reference itself may be off by as much.
            let allowed = error + exact.magnitude().scale(-bits);
            distance.order(allowed) != Some(Ordering::Greater)
        };
        counts.contained += 2;
        let (value, error) = (narrow[index].value(), narrow[index].error());
        if error.get() == f64::INFINITY {
            counts.infinite += 1;
        } else if !holds(Wide::from(value), Wide::from(error.get())) {
            let exact = exact.nearest_f64();
            return Err(format!("{index}: {value:?} +- {error:?}, not {exact:e}"));
        }
        let (value, error) = (wide[index].value(), wide[index].error());
        let error: Wide<N> = error.to_wide();
        if error.is_nan() {
            counts.infinite += 1;
        } else if !holds(Wide::from_limbs_of(value), error) {
            let exact = exact.nearest_f64();
            return Err(format!(
                "wide {index}: {value:?} +- {error:?}, not {exact:e}"
            ));
        }
    }
    let exact = *reference.last().unwrap();
    Ok(Some(allowed_results(
        exact,
        exact.magnitude().scale(60 - bits),
    )))
}

/// The roundings, to nearest and upward, of `x - margin` and `x + margin`.
fn allowed_results<const N: usize>(x: Wide<N>, margin: Wide<N>) -> [(f64, f64); 2] {
    let ends = [x - margin, x + margin];
    let [low, high] = ends.map(|x| x.nearest_f64() + 0.0);
    let [low_up, high_up] = ends.map(|x| x.upper_f64() + 0.0);
    [(low, high), (low_up, high_up)]
}

/// The rounding, to nearest or upward, next to `reference` for a value with a
/// side: a part of it is too small for the reference. NaN if there is no side, or
/// if 9,600 bits show the other one. They are for trees without functions and pi, whose
/// constants have fewer bits.
fn beside_reference(
    tree: &Tree,
    reference: Wide<40>,
    last: Bounded<Wide<36>>,
    rounding: usize,
) -> f64 {
    let above = match last.error().side() {
        Side::Above => true,
        Side::Below => false,
        _ => return f64::NAN,
    };
    let is_function = |node: &Node| matches!(node, Node::Function(..) | Node::Pi);
    if !tree.nodes.iter().any(is_function) {
        let value = Wide::<150>::from_limbs_of(last.value());
        let part = *tree.values::<Wide<150>>().last().unwrap() - value;
        if !part.is_zero() && part.is_negative() == above {
            return f64::NAN;
        }
    }
    let near = reference.beside(above);
    [near.nearest_f64(), near.upper_f64()][rounding] + 0.0
}

/// Checks one tree: the bounds, and the two roundings of the driver. Where a
/// reference of 1,024 bits fails or allows two results, one of 2,560 decides.
fn check_tree(tree: &Tree, counts: &mut Counts) {
    counts.trees += 1;
    let results = [Rounding::Nearest, Rounding::Up].map(|rounding| {
        counts.outside += usize::from(!last_step_agrees(tree, rounding));
        rounded(tree, rounding)
    });
    for result in results {
        match result {
            Ok([value]) => {
                assert!(!value.is_nan(), "{tree:?}");
                assert!(value != 0.0 || value.is_sign_positive(), "{tree:?}");
            }
            Err(undecided) => {
                counts.undecided += 1;
                counts.assumed += usize::from(undecided.assume().is_ok());
            }
        }
    }
    let values = results.map(|result| match result {
        Ok([value]) | Err(Undecided { assumed: [value] }) => value,
    });
    let settled = |allowed: &Allowed| {
        allowed.is_none_or(|allowed| {
            let same = |(value, (low, high)): (f64, (f64, f64))| {
                value.is_nan() || value == low && value == high
            };
            values.into_iter().zip(allowed).all(same)
        })
    };
    let allowed = match check_bounds::<16, 10>(tree, counts) {
        Ok(allowed) if settled(&allowed) => allowed,
        _ => {
            counts.repeated += 1;
            check_bounds::<40, 36>(tree, counts)
                .unwrap_or_else(|message| panic!("{message}: {tree:?}"))
        }
    };
    // The widest one is not a number where a root of zero is one of a negative
    // number too small for the others.
    let reference = *tree.values::<Wide<40>>().last().unwrap();
    let Some(allowed) = allowed.filter(|_| !reference.is_nan()) else {
        counts.no_reference += 1;
        return;
    };
    // An assumed value may be off by the last bound, which the rounding test
    // widens by a few units in the last place.
    let [last] = tree.evaluate::<Bounded<Wide<36>>>();
    let near = allowed_results(reference, last.error().to_wide::<40>().scale(3));
    let itself = [reference.nearest_f64(), reference.upper_f64()];
    for (index, result) in results.into_iter().enumerate() {
        let value = values[index];
        if value.is_nan() {
            counts.refused += 1;
            continue;
        }
        let (low, high) = if result.is_ok() {
            allowed[index]
        } else {
            near[index]
        };
        assert!(
            value == low
                || value == high
                || result.is_err() && value == itself[index]
                || result.is_ok() && value == beside_reference(tree, reference, last, index),
            "{value:e}, not {low:e} or {high:e}: {tree:?}"
        );
        if result.is_ok() {
            counts.decided += 1;
            counts.ambiguous += usize::from(low != high);
            counts.differing += usize::from(value != itself[index]);
        }
    }
}

/// Trees over all operations, with huge, tiny, subnormal, zero and nearly
/// cancelling arguments: every result lies within its bound, and every decided
/// rounding is right.
#[test]
fn trees_of_all_operations_stay_within_their_bounds() {
    let mut stream = Stream(9);
    let mut counts = Counts::default();
    for _ in 0..1_500 {
        check_tree(&Tree::random(&mut stream), &mut counts);
    }
    println!("{counts:?}");
    // Out of two roundings for each tree.
    assert!(counts.decided > 18 * counts.trees / 10);
    assert!(counts.no_reference < counts.trees / 10);
    assert!(counts.infinite < counts.contained / 20);
    assert!(counts.refused < counts.trees / 20);
    assert!(counts.outside < 10);
}

/// `cosh x` for a tiny `x` is above 1, and its arc sine does not exist. With 256
/// bits the argument is taken to be 1.
#[test]
fn last_step_sees_the_end_of_a_domain() {
    let formula = formula!(|T| T::from(1.0e-323).cosh().asin());
    let narrow = rounded_with::<1, 4>(&formula, Rounding::Nearest);
    assert_eq!(narrow, Ok([std::f64::consts::FRAC_PI_2]));
    assert!(!last_step_agrees(&formula, Rounding::Nearest));
}
