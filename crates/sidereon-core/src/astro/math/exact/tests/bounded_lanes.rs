//! The numbers of the first step, [`BoundedLanes`] and [`Rough`], against 512 bits.
//!
//! Every operation is checked with exact arguments, for its own error, and with
//! arguments that are as far from their values as their errors allow. The largest
//! part of a bound that occurs is asserted as well, so that a constant below what
//! an operation needs is noticed.

use std::collections::BTreeMap;

use super::super::{lane::Lane, rough::Rough};
use super::*;

/// What both kinds of numbers have, in four lanes.
trait Step: Real {
    const NAME: &'static str;
    fn of(hi: [f64; 4], lo: [f64; 4], error: [f64; 4]) -> Self;
    fn parts(self) -> [[f64; 3]; 4];
}

impl Step for BoundedLanes<4> {
    const NAME: &'static str = "bounded lanes";
    fn of(hi: [f64; 4], lo: [f64; 4], error: [f64; 4]) -> Self {
        Self {
            hi: Lane(hi),
            lo: Lane(lo),
            error: Lane(error),
        }
    }
    fn parts(self) -> [[f64; 3]; 4] {
        std::array::from_fn(|i| [self.hi[i], self.lo[i], self.error[i]])
    }
}

impl Step for Rough<4> {
    const NAME: &'static str = "rough";
    fn of(hi: [f64; 4], _: [f64; 4], error: [f64; 4]) -> Self {
        Self {
            value: Lane(hi),
            error: Lane(error),
        }
    }
    fn parts(self) -> [[f64; 3]; 4] {
        std::array::from_fn(|i| [self.value[i], 0.0, self.error[i]])
    }
}

fn power(e: i32) -> f64 {
    libm::scalbn(1.0, e)
}

/// The largest part of a bound for every operation.
#[derive(Default)]
struct Largest(BTreeMap<&'static str, f64>);

impl Largest {
    /// Compares results with the exact ones. For exact arguments the distance is at
    /// most the error, and otherwise twice that.
    fn check<T: Step>(&mut self, name: &'static str, result: T, exact: [Reference; 4], own: bool) {
        for ([hi, lo, error], exact) in result.parts().into_iter().zip(exact) {
            if !(error.is_finite() && hi.is_finite() && lo.is_finite()) {
                continue;
            }
            let distance = Reference::from(hi) + Reference::from(lo) - exact;
            // The reference has 512 bits, fewer than `1 - Q(20)` takes.
            let own_error = Real::abs(exact).scale(-500);
            let distance =
                Real::to_f64(Real::max(Real::abs(distance) - own_error, Reference::ZERO));
            let part = distance / if own { error } else { 2.0 * error };
            let part = if distance == 0.0 { 0.0 } else { part };
            // The bound itself is rounded.
            assert!(
                part <= 1.0 + 1.0e-12,
                "{} {name}: {part} of {error:e} for {hi:e}",
                T::NAME
            );
            let largest = self.0.entry(name).or_default();
            *largest = largest.max(part);
        }
    }

    /// Whether every operation came as close to its bound as `expected` says.
    fn reaches(&self, kind: &str, expected: &[(&str, f64)]) {
        for (name, part) in &self.0 {
            println!("{kind} {name}: {part:.4}");
        }
        for &(name, part) in expected {
            let largest = self.0[name];
            assert!(largest >= part, "{kind} {name}: {largest}, not {part}");
        }
    }
}

/// Arguments in four lanes, with the exact numbers.
struct Arguments {
    hi: [f64; 4],
    lo: [f64; 4],
    error: [f64; 4],
    exact: [Reference; 4],
}

impl Arguments {
    /// For the values `x`, low parts of all sizes, and errors up to `most` of the
    /// value, or none. For the first step the numbers are not normalized: a low part
    /// may have any size.
    fn new<T: Step>(stream: &mut Stream, x: impl Fn(&mut Stream) -> f64, most: i32) -> Self {
        let mut all = Self {
            hi: [0.0; 4],
            lo: [0.0; 4],
            error: [0.0; 4],
            exact: [Reference::ZERO; 4],
        };
        let has_low = T::BITS == <BoundedLanes as Real>::BITS;
        let size = match stream.next() % 8 {
            0 => -53,
            1..=4 => -53 + (stream.next() % 12) as i32,
            5 | 6 => -45 + (stream.next() % 25) as i32,
            _ => -((stream.next() % 6) as i32),
        };
        let relative = most.saturating_sub((stream.next() % 24) as i32);
        for i in 0..4 {
            let value = x(stream);
            let lo = if has_low {
                2.0 * (stream.unit() - 0.5) * power(size) * value
            } else {
                0.0
            };
            // The value stays where it was.
            let hi = if size > -45 { value - lo } else { value };
            let error = if most == EXACT {
                0.0
            } else {
                value.abs() * power(relative) * (1.0 - 0.5 * stream.unit())
            };
            let side = if stream.next() & 1 == 0 { 2.0 } else { -2.0 };
            (all.hi[i], all.lo[i], all.error[i]) = (hi, lo, error);
            all.exact[i] =
                Reference::from(hi) + Reference::from(lo) + Reference::from(error) * side;
        }
        all
    }

    fn number<T: Step>(&self) -> T {
        T::of(self.hi, self.lo, self.error)
    }
}

/// For arguments without an error.
const EXACT: i32 = i32::MIN;

/// A number next to a multiple of `step` or in the middle between two of them,
/// where the reduced argument is largest.
fn seam(stream: &mut Stream, step: f64, most: u64) -> f64 {
    let k = (stream.next() % (2 * most)) as f64 - most as f64;
    let beside = [0.0, 0.0, power(-30), -power(-30), power(-52)][(stream.next() % 5) as usize];
    (0.5 * k + beside) * step
}

fn check_operations<T: Step>(own: bool, count: usize) -> Largest {
    let mut stream = Stream(if own { 41 } else { 42 });
    let mut largest = Largest::default();
    let each = |x: &Arguments, f: &dyn Fn(Reference) -> Reference| x.exact.map(f);
    let both = |x: &Arguments, y: &Arguments, f: &dyn Fn(Reference, Reference) -> Reference| {
        std::array::from_fn(|i| f(x.exact[i], y.exact[i]))
    };
    // The errors of the arguments, relative to them, up to the limits of the short
    // forms and beyond.
    let most = |e: i32| if own { EXACT } else { e };
    for index in 0..count {
        let s = &mut stream;
        let ordinary = |s: &mut Stream| {
            let e = (s.next() % 8) as i32 - 4;
            (s.unit() - 0.5) * power(e)
        };
        let any = |s: &mut Stream| {
            let e = (s.next() % 1100) as i32 - 550;
            (0.5 + s.unit()) * power(e)
        };

        let x = Arguments::new::<T>(s, ordinary, most(2));
        let y = Arguments::new::<T>(s, ordinary, most(2));
        let (a, b): (T, T) = (x.number(), y.number());
        let d = ordinary(s);
        largest.check("add", a + b, both(&x, &y, &|x, y| x + y), own);
        largest.check("add f64", a + d, each(&x, &|x| x + d), own);
        largest.check("mul", a * b, both(&x, &y, &|x, y| x * y), own);
        largest.check("mul f64", a * d, each(&x, &|x| x * d), own);
        largest.check("max", a.max(b), both(&x, &y, &|x, y| Real::max(x, y)), own);
        largest.check("min", a.min(b), both(&x, &y, &|x, y| Real::min(x, y)), own);
        largest.check("abs", a.abs(), each(&x, &|x| Real::abs(x)), own);
        largest.check("scale", a.scale(-3), each(&x, &|x| Wide::scale(x, -3)), own);
        // What is left out may be as large as the bound allows.
        let left_out = std::array::from_fn(|i| x.exact[i] - Real::abs(y.exact[i]));
        largest.check("with_remainder", a.with_remainder(b), left_out, own);

        // Numbers that nearly cancel.
        let mut z = Arguments::new::<T>(s, ordinary, most(-20));
        for i in 0..4 {
            let steps = (s.next() % 9) as f64 - 4.0;
            let (old, new) = (z.hi[i], x.hi[i] * (1.0 + steps * f64::EPSILON));
            z.hi[i] = new;
            z.exact[i] = z.exact[i] - old + new;
        }
        largest.check(
            "cancel",
            a - z.number::<T>(),
            both(&x, &z, &|x, y| x - y),
            own,
        );

        // Products and quotients where low parts underflow.
        let x = Arguments::new::<T>(s, any, most(-1));
        let y = Arguments::new::<T>(s, any, most(-1));
        let (a, b): (T, T) = (x.number(), y.number());
        largest.check("mul any", a * b, both(&x, &y, &|x, y| x * y), own);
        let y = Arguments::new::<T>(s, any, most(0));
        largest.check(
            "div any",
            a / y.number::<T>(),
            both(&x, &y, &|x, y| x / y),
            own,
        );
        let y = Arguments::new::<T>(s, ordinary, most(-14));
        let x = Arguments::new::<T>(s, ordinary, most(2));
        let a: T = x.number();
        largest.check("div", a / y.number::<T>(), both(&x, &y, &|x, y| x / y), own);
        largest.check("div f64", a / d, each(&x, &|x| x / d), own);

        let positive = |s: &mut Stream| match index % 4 {
            0 => 3.0 * s.unit(),
            1 => 1.0 + 0.02 * (s.unit() - 0.5),
            2 => (0.5 + s.unit()) * power((s.next() % 2000) as i32 - 1000),
            // The ends of the entries of the table.
            _ => (181.0 + (s.next() % 182) as f64) / 256.0 * (1.0 + power(-40) * (s.unit() - 0.5)),
        };
        // Past the limit of the short forms, where the slope changes within the bound.
        let x = Arguments::new::<T>(s, positive, most(if index % 2 == 0 { -15 } else { -3 }));
        let a: T = x.number();
        largest.check("sqrt", a.sqrt(), each(&x, &|x| Real::sqrt(x)), own);
        largest.check("ln", a.ln(), each(&x, &|x| Real::ln(x)), own);

        // The errors of these count absolutely.
        let x = Arguments::new::<T>(
            s,
            |s| match index % 3 {
                0 => seam(s, std::f64::consts::LN_2 / 128.0, 2000),
                1 => seam(s, std::f64::consts::LN_2 / 128.0, 100_000),
                // Past the limits of the short form and of the doubles.
                _ => 1600.0 * (s.unit() - 0.5),
            },
            most(-18),
        );
        largest.check(
            "exp",
            x.number::<T>().exp(),
            each(&x, &|x| Real::exp(x)),
            own,
        );

        let x = Arguments::new::<T>(
            s,
            |s| match index % 3 {
                0 => seam(s, std::f64::consts::PI / 512.0, 1100),
                // Up to 64.
                1 => seam(s, std::f64::consts::PI / 512.0, 20_800),
                // Past the limit of the short form.
                _ => 14.0 * (s.unit() - 0.5) * power((s.next() % 30) as i32),
            },
            most(-14),
        );
        let a: T = x.number();
        let (sine, cosine) = a.sin_cos();
        largest.check("sin", sine, each(&x, &|x| Real::sin(x)), own);
        largest.check("cos", cosine, each(&x, &|x| Real::cos(x)), own);
        largest.check("sin alone", a.sin(), each(&x, &|x| Real::sin(x)), own);
        largest.check("cos alone", a.cos(), each(&x, &|x| Real::cos(x)), own);

        let tail = |s: &mut Stream| match index % 3 {
            0 => 140.0 * (s.unit() - 0.5),
            1 => 2.0 * (s.unit() - 0.5),
            _ => seam(s, power(-4), 200),
        };
        let x = Arguments::new::<T>(s, tail, most(-15));
        let exact = each(&x, &|x| Real::normal_tail(x));
        largest.check("normal_tail", x.number::<T>().normal_tail(), exact, own);

        // Ratios next to the ends of the entries, in all quadrants, with one
        // coordinate that may have either sign.
        let along = Arguments::new::<T>(s, ordinary, most(-16));
        let widest = if index % 2 == 0 { 2 } else { -16 };
        let mut across = Arguments::new::<T>(s, ordinary, most(widest));
        for i in 0..4 {
            let ratio = match index % 4 {
                0 => power(-22) * (s.unit() - 0.5),
                1 => power(-(8 + (s.next() % 90) as i32)),
                _ => seam(s, power(-8), 256),
            };
            let (new, old) = (along.hi[i] * ratio, across.hi[i]);
            let factor = if old == 0.0 { 0.0 } else { new / old };
            across.hi[i] = new;
            across.lo[i] *= factor;
            across.error[i] *= factor.abs();
            // Next to the x-axis: a low part that turns the sign of the high one, or an
            // error that hardly reaches the axis or hardly does not.
            if index % 8 == 1 && T::BITS == <BoundedLanes as Real>::BITS {
                across.lo[i] = -new * (1.1 + s.unit());
            } else if index % 8 == 5 && !own {
                across.lo[i] = 0.0;
                across.error[i] = new.abs() * (0.46 + 0.1 * s.unit());
            }
            let side = if s.next() & 1 == 0 { 2.0 } else { -2.0 };
            across.exact[i] = Reference::from(new)
                + Reference::from(across.lo[i])
                + Reference::from(across.error[i]) * side;
        }
        let (a, b): (T, T) = (along.number(), across.number());
        let angle = |y: Reference, x: Reference| Real::atan2(y, x);
        largest.check("atan2", a.atan2(b), both(&along, &across, &angle), own);
        largest.check("atan2", b.atan2(a), both(&across, &along, &angle), own);
    }
    largest
}

/// The constants whose digits the numbers do not hold.
fn check_constants<T: Step>() {
    let mut largest = Largest::default();
    largest.check("pi", T::pi(), [Real::pi(); 4], true);
    for decimal in [
        Decimal::new("0.1"),
        Decimal::new("0.0029"),
        Decimal::new("-1.5861"),
        Decimal::new("1e-13"),
        Decimal::new("1e-30"),
    ] {
        largest.check("decimal", T::from(decimal), [decimal.into(); 4], true);
    }
    assert!(largest.0.values().all(|&part| part > 0.0));
}

#[test]
fn constants_have_their_errors() {
    check_constants::<BoundedLanes<4>>();
    check_constants::<Rough<4>>();
}

/// Nearly all of what an error of the arguments may change is reached.
const INHERITED: [(&str, f64); 17] = [
    ("add", 0.99),
    ("add f64", 0.99),
    ("mul", 0.99),
    ("mul f64", 0.99),
    ("div", 0.99),
    ("div f64", 0.99),
    ("max", 0.99),
    ("min", 0.99),
    ("abs", 0.99),
    ("scale", 0.99),
    ("with_remainder", 0.99),
    ("sqrt", 0.99),
    ("exp", 0.99),
    ("ln", 0.98),
    ("sin", 0.99),
    ("cos", 0.99),
    ("atan2", 0.97),
];

/// Rounding errors of the operations alone, for low parts of any size.
#[test]
fn bounded_lanes_bound_their_own_errors() {
    let largest = check_operations::<BoundedLanes<4>>(true, 8_000);
    largest.reaches(
        "own",
        &[
            ("add", 0.3),
            ("add f64", 0.2),
            ("mul", 0.6),
            ("mul f64", 0.3),
            ("div", 0.3),
            ("exp", 0.15),
            ("ln", 0.1),
            ("sin", 0.08),
            ("cos", 0.08),
            ("atan2", 0.1),
            ("normal_tail", 0.15),
        ],
    );
}

/// Arguments that differ from their values by all that their errors allow, also
/// across zero and the negative x-axis.
#[test]
fn bounded_lanes_bound_inherited_errors() {
    let largest = check_operations::<BoundedLanes<4>>(false, 8_000);
    largest.reaches("inherited", &INHERITED);
}

#[test]
fn rough_numbers_bound_their_errors() {
    let largest = check_operations::<Rough<4>>(true, 4_000);
    largest.reaches(
        "rough own",
        &[
            ("add", 0.9),
            ("mul", 0.9),
            ("div", 0.9),
            ("sqrt", 0.9),
            ("exp", 0.4),
            ("ln", 0.4),
            ("sin", 0.2),
            ("cos", 0.2),
            ("atan2", 0.4),
        ],
    );
    let largest = check_operations::<Rough<4>>(false, 4_000);
    largest.reaches("rough inherited", &INHERITED);
}

/// Orders and roundings are decided only where every number within the bounds has
/// them.
#[test]
fn bounded_lanes_decide_only_what_is_certain() {
    let mut stream = Stream(43);
    let (mut decided, mut open) = ([0; 3], [0; 3]);
    let mut count = |kind: usize, is_decided: bool| {
        if is_decided {
            decided[kind] += 1;
        } else {
            open[kind] += 1;
        }
    };
    for _ in 0..100_000 {
        let s = &mut stream;
        // A midpoint of two doubles, at up to four times the error.
        let double = 1.0 + s.unit();
        let error = power(-60 - (s.next() % 60) as i32);
        let distance = 4.0 * s.unit() * error;
        let side = if s.next() & 1 == 0 { 1.0 } else { -1.0 };
        let middle = Dd::sum(double, power(-53));
        let value = middle + side * distance;
        let x = BoundedLanes::<1> {
            hi: Lane([value.hi]),
            lo: Lane([value.lo]),
            error: Lane([error]),
        };
        let ends = [2.0, -2.0].map(|k| {
            let exact = Reference::from(value.hi) + value.lo + Reference::from(error) * k;
            exact.nearest_f64()
        });
        let result = BoundedLanes::round_all([x]);
        if let Some([result]) = result {
            assert_eq!(ends, [result; 2], "{x:?}");
        }
        count(0, result.is_some());

        // Two numbers at up to six times the sum of their errors.
        let (da, db) = (error * s.unit(), error * s.unit());
        let gap = side * 6.0 * s.unit() * (da + db);
        let b = BoundedLanes::<1> {
            hi: Lane([double]),
            lo: Lane([gap]),
            error: Lane([db]),
        };
        let a = BoundedLanes::<1> {
            hi: Lane([double]),
            lo: Lane([0.0]),
            error: Lane([da]),
        };
        let nearest_gap = gap.abs() - 2.0 * (da + db);
        let order = a.compare(b);
        if let Some(order) = order {
            assert!(nearest_gap > 0.0, "{a:?} {b:?}");
            assert_eq!(order, 0.0_f64.partial_cmp(&gap).unwrap());
        }
        count(1, order.is_some());

        let near = double + side * 6.0 * s.unit() * (da + db) * power(20);
        let [a, b] = [(double, da), (near, db)].map(|(value, error)| Rough::<1> {
            value: Lane([value]),
            error: Lane([error * power(20)]),
        });
        let gap = Reference::from(near) - double;
        let order = a.compare(b);
        if let Some(order) = order {
            let reach = Reference::from(a.error[0]) + b.error[0];
            assert!(!(Real::abs(gap) - Wide::scale(reach, 1)).is_negative());
            assert_eq!(order == Ordering::Less, !gap.is_negative());
        }
        count(2, order.is_some());
    }
    println!("{decided:?} decided, {open:?} open");
    assert!(decided.iter().chain(&open).all(|&n| n > 5_000));
}

/// The polynomials for `exp(x^2/2) Q(x)`, whose error is smaller than that of the
/// exponential function, on their own.
#[test]
fn scaled_tails_keep_their_bound() {
    let mut stream = Stream(45);
    let mut largest = Largest::default();
    for index in 0..4_000 {
        let place = |s: &mut Stream| match index % 3 {
            0 => 35.0 * s.unit(),
            1 => s.unit(),
            // Next to the ends of the intervals.
            _ => {
                let start = (16 + s.next() % 16) as f64 / 16.0 * power((s.next() % 5) as i32);
                start * (1.0 + power(-30) * (s.unit() - 0.5))
            }
        };
        let hi: [f64; 4] = std::array::from_fn(|_| place(&mut stream));
        let lo = hi.map(|x| x * power(-53) * (stream.unit() - 0.5));
        let x: BoundedLanes<4> = Step::of(hi, lo, [0.0; 4]);
        let exact = std::array::from_fn(|i| {
            let x = Reference::from(hi[i]) + lo[i];
            Real::normal_tail(x) * Real::exp((x * x).scale(-1))
        });
        largest.check("scaled_tail", x.scaled_tail(), exact, true);
    }
    largest.reaches("own", &[("scaled_tail", 0.1)]);
}

/// Lanes that differ in an order decide nothing.
#[test]
fn lanes_take_one_branch() {
    let numbers = [1.0, 2.0, 3.0, 4.0].map(BoundedLanes::<1>::from);
    let lanes = BoundedLanes::from_lanes(numbers);
    assert_eq!(lanes.compare(0.5.into()), Some(Ordering::Greater));
    assert_eq!(lanes.compare(5.0.into()), Some(Ordering::Less));
    assert_eq!(lanes.compare(lanes), Some(Ordering::Equal));
    for middle in [1.0, 1.5, 2.0, 4.0] {
        assert_eq!(lanes.compare(middle.into()), None);
        assert_eq!(Rough::from(lanes).compare(middle.into()), None);
    }
    let with_nan = [1.0, 2.0, f64::NAN, 4.0].map(BoundedLanes::<1>::from);
    assert_eq!(BoundedLanes::from_lanes(with_nan).compare(0.5.into()), None);
}

/// The step in front gives the results of the others, for zeros, subnormal,
/// tiny, huge and nearly cancelling arguments in all operations.
#[test]
fn quickly_gives_the_results_of_nearest() {
    let mut stream = Stream(44);
    let (mut decided, mut signs) = (0, 0);
    for _ in 0..10_000 {
        let tree = Tree::random(&mut stream);
        let [number] = tree.evaluate::<BoundedLanes>();
        let Some([result]) = BoundedLanes::round_all([number]) else {
            continue;
        };
        decided += 1;
        assert!(result.is_finite());
        match nearest(&tree) {
            Ok([expected]) => assert_eq!(result.to_bits(), expected.to_bits(), "{tree:?}"),
            Err(undecided) => panic!("{result:e}, not {undecided:?}: {tree:?}"),
        }
        let [rough] = tree.evaluate::<Rough>();
        if let Some(order) = rough.compare(0.0.into()) {
            assert_eq!(result.partial_cmp(&0.0), Some(order), "{tree:?}");
            signs += 1;
        }
    }
    println!("{decided} decided, {signs} signs");
    assert!(decided > 6_000 && signs > 6_000);
}
