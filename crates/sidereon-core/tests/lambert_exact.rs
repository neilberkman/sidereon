//! `lambert::battin` against exact solutions, rounded once, bit for bit.
//!
//! The fixture is written by `fixtures-generators/generate_lambert_exact.py`,
//! which solves the problem in universal variables with 160 and 260 digits and
//! checks every solution by propagation. It holds transfers without and with
//! revolutions, on both energy branches and in both directions: ordinary ones,
//! nearly and exactly parabolic, fast and slow ones, small angles, angles next
//! to and exactly 180 degrees, large ratios of the lengths, times next to the
//! least one, also between positions down to 1e-15 of their length apart, and
//! the ends of the input range.

use serde_json::Value;
use sidereon_core::astro::lambert::{battin, DirectionOfEnergy, DirectionOfMotion, LambertError};

struct Transfer {
    kind: String,
    r1: [f64; 3],
    r2: [f64; 3],
    v1: [f64; 3],
    dm: DirectionOfMotion,
    de: DirectionOfEnergy,
    nrev: i32,
    dt: f64,
    expected: Result<([f64; 3], [f64; 3]), LambertError>,
}

impl Transfer {
    fn solve(&self) -> Result<([f64; 3], [f64; 3]), LambertError> {
        battin(
            &self.r1, &self.r2, &self.v1, self.dm, self.de, self.nrev, self.dt,
        )
    }
}

fn doubles(words: &str) -> Vec<f64> {
    words
        .split(' ')
        .map(|word| f64::from_bits(u64::from_str_radix(word, 16).expect("hexadecimal word")))
        .collect()
}

fn vector(values: &[f64]) -> [f64; 3] {
    values.try_into().expect("three components")
}

fn transfers() -> Vec<Transfer> {
    let fixture: Value = serde_json::from_str(include_str!("fixtures/lambert_exact_mpmath.json"))
        .expect("valid fixture");
    let rows = fixture["rows"].as_array().expect("rows");
    rows.iter()
        .map(|row| {
            let field = |i: usize| row[i].as_str().expect("text");
            let inputs = doubles(field(1));
            let way: Vec<&str> = field(2).split(' ').collect();
            Transfer {
                kind: field(0).to_owned(),
                r1: vector(&inputs[0..3]),
                r2: vector(&inputs[3..6]),
                v1: vector(&inputs[6..9]),
                dt: inputs[9],
                dm: match way[0] {
                    "short" => DirectionOfMotion::Short,
                    "long" => DirectionOfMotion::Long,
                    other => panic!("unknown way {other}"),
                },
                de: match way[1] {
                    "low" => DirectionOfEnergy::Low,
                    "high" => DirectionOfEnergy::High,
                    other => panic!("unknown energy {other}"),
                },
                nrev: way[2].parse().expect("revolutions"),
                expected: match field(3) {
                    "DegenerateGeometry" => Err(LambertError::DegenerateGeometry),
                    "NoConvergence" => Err(LambertError::NoConvergence),
                    words => {
                        let velocities = doubles(words);
                        Ok((vector(&velocities[0..3]), vector(&velocities[3..6])))
                    }
                },
            }
        })
        .collect()
}

fn bits(
    result: &Result<([f64; 3], [f64; 3]), LambertError>,
) -> Result<[[u64; 3]; 2], LambertError> {
    result.map(|(v1, v2)| [v1.map(f64::to_bits), v2.map(f64::to_bits)])
}

#[test]
fn velocities_are_the_exact_ones_rounded_once() {
    let transfers = transfers();
    assert!(transfers.len() > 400);
    for t in &transfers {
        let result = t.solve();
        assert_eq!(
            bits(&result),
            bits(&t.expected),
            "{}: r1 {:?} r2 {:?} {:?} {:?} nrev {} dt {:e}: {result:?}, expected {:?}",
            t.kind,
            t.r1,
            t.r2,
            t.dm,
            t.de,
            t.nrev,
            t.dt,
            t.expected,
        );
    }
}

/// The reversed orbit passes the same points with opposite velocities, and a
/// permutation of the axes or a mirror image changes no rounding.
#[test]
fn results_keep_the_symmetries_of_the_problem() {
    let negative = |v: [f64; 3]| v.map(|x| 0.0 - x);
    let turned = |v: [f64; 3]| [v[1], v[2], v[0]];
    for t in transfers() {
        let Ok((v1, v2)) = t.expected else { continue };
        let solve = |r1: [f64; 3], r2: [f64; 3], plane: [f64; 3]| {
            battin(&r1, &r2, &plane, t.dm, t.de, t.nrev, t.dt)
        };
        let expected = Ok((turned(v1), turned(v2)));
        let result = solve(turned(t.r1), turned(t.r2), turned(t.v1));
        assert_eq!(bits(&result), bits(&expected), "{}: permuted axes", t.kind);
        let expected = Ok((negative(v1), negative(v2)));
        let result = solve(negative(t.r1), negative(t.r2), negative(t.v1));
        assert_eq!(bits(&result), bits(&expected), "{}: mirrored", t.kind);
        // For a 180-degree transfer the plane comes from the end that is now
        // first, and r2 may be rounded there.
        if t.kind != "special" && t.kind != "exact_180" {
            let expected = Ok((negative(v2), negative(v1)));
            let result = solve(t.r2, t.r1, t.v1);
            assert_eq!(bits(&result), bits(&expected), "{}: reversed", t.kind);
        }
    }
}

/// The ends of the input range belong to it. Every length is rounded once to
/// the nearest double before it is compared with them.
#[test]
fn limits_of_the_input_range_hold_for_lengths_rounded_once() {
    let solve = |r1: [f64; 3], r2: [f64; 3], v1: [f64; 3], dt: f64| {
        battin(
            &r1,
            &r2,
            &v1,
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            0,
            dt,
        )
        .map(|_| ())
    };
    let still = [0.0; 3];
    let day = 86_400.0;
    let degenerate = Err(LambertError::DegenerateGeometry);

    // Doubles next to 1e15 are 1/8 apart, and sqrt(1e30 + b^2) is 1e15 + b^2/2e15.
    let far = 1.0e15_f64;
    let up = [0.0, far, 0.0];
    for (aside, expected) in [
        (0.0, Ok(())),
        (0.01, Ok(())),
        (11_180_339.0, Ok(())),
        (11_180_340.0, degenerate),
    ] {
        for vector in [[far, aside, 0.0], [aside, 0.0, far]] {
            assert_eq!(solve(vector, up, still, day), expected, "{vector:?}");
            assert_eq!(solve(up, vector, still, day), expected, "{vector:?}");
        }
    }
    assert_eq!(solve([1.0e308; 3], up, still, day), degenerate);

    let near = 1.0e-9_f64;
    let below = near.next_down();
    let up = [0.0, near, 0.0];
    let short = Err(LambertError::ZeroVector);
    // An aside of 2^-25 of the length is worth 2.1 steps to a neighbor.
    let aside = near / 33_554_432.0;
    for (vector, expected) in [
        ([near, 0.0, 0.0], Ok(())),
        ([below, 0.0, 0.0], short),
        ([below, aside, 0.0], Ok(())),
        ([below.next_down().next_down(), aside, 0.0], short),
        ([1.0e-320, 1.0e-320, 0.0], short),
        ([0.0; 3], short),
    ] {
        assert_eq!(solve(vector, up, still, day), expected, "{vector:?}");
        assert_eq!(solve(up, vector, still, day), expected, "{vector:?}");
    }

    let one = [1.0, 0.0, 0.0];
    for (longer, expected) in [(1.0e9, Ok(())), (1.0e9_f64.next_up(), degenerate)] {
        assert_eq!(solve(one, [0.0, longer, 0.0], still, day), expected);
        assert_eq!(solve([0.0, longer, 0.0], one, still, day), expected);
    }

    // The speed, for a 180-degree transfer.
    let (r1, r2) = ([7_000.0, 0.0, 0.0], [-7_000.0, 0.0, 0.0]);
    for (speed, expected) in [
        (1.0e9, Ok(())),
        (1.0e9_f64.next_up(), degenerate),
        (near, Ok(())),
        (below, degenerate),
        (0.0, degenerate),
        (f64::MAX, degenerate),
        (5.0e-324, degenerate),
    ] {
        assert_eq!(solve(r1, r2, [0.0, speed, 0.0], day), expected, "{speed:e}");
    }

    let (r1, r2) = ([7_000.0, 0.0, 0.0], [0.0, 7_000.0, 0.0]);
    for (time, expected) in [
        (near, Ok(())),
        (far, Ok(())),
        (below, degenerate),
        (far.next_up(), degenerate),
        (0.0, Err(LambertError::NonPositiveTimeOfFlight)),
        (-1.0, Err(LambertError::NonPositiveTimeOfFlight)),
        (f64::INFINITY, Err(LambertError::NonFiniteValue)),
    ] {
        assert_eq!(solve(r1, r2, still, time), expected, "{time:e}");
    }
}

/// `v1` counts only for a 180-degree transfer, the way only for others, and the
/// energy only with revolutions. Apart from that they change nothing, whatever
/// their values, as long as `v1` is finite.
#[test]
fn arguments_without_use_change_nothing() {
    let (mut opposite, mut others, mut direct) = (0, 0, 0);
    for t in transfers() {
        let expected = bits(&t.expected);
        let dot = |a: &[f64; 3], b: &[f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let along = dot(&t.r1, &t.r2);
        let lengths = dot(&t.r1, &t.r1).sqrt() * dot(&t.r2, &t.r2).sqrt();
        // Angles next to 180 degrees that the rounded cosine leaves open are left out.
        if t.kind == "exact_180" {
            opposite += 1;
            for dm in [DirectionOfMotion::Short, DirectionOfMotion::Long] {
                let result = battin(&t.r1, &t.r2, &t.v1, dm, t.de, t.nrev, t.dt);
                assert_eq!(bits(&result), expected, "{}: {dm:?}", t.kind);
            }
        } else if along > -lengths * (1.0 - 1.0e-15) {
            others += 1;
            for v1 in [
                [0.0; 3],
                [0.0, 1.0e-10, 0.0],
                [5.0e-324, 0.0, 0.0],
                [1.0e10, -2.0e10, 0.0],
                [f64::MAX, f64::MIN, f64::MAX],
                t.r1,
            ] {
                let result = battin(&t.r1, &t.r2, &v1, t.dm, t.de, t.nrev, t.dt);
                assert_eq!(bits(&result), expected, "{}: v1 {v1:?}", t.kind);
            }
            for bad in [f64::NAN, f64::INFINITY] {
                let result = battin(&t.r1, &t.r2, &[0.0, bad, 0.0], t.dm, t.de, t.nrev, t.dt);
                assert_eq!(result, Err(LambertError::NonFiniteValue));
            }
        }
        if t.nrev == 0 {
            direct += 1;
            for de in [DirectionOfEnergy::Low, DirectionOfEnergy::High] {
                let result = battin(&t.r1, &t.r2, &t.v1, t.dm, de, 0, t.dt);
                assert_eq!(bits(&result), expected, "{}: {de:?}", t.kind);
            }
        }
    }
    assert!(opposite >= 20 && others > 300 && direct > 200);
}
