use core::f64::consts::{FRAC_PI_2, TAU};
use std::collections::HashMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive};

use super::{exact_integer, Dop};
use crate::astro::math::dyadic::{sqrt_ratio, BINARY64_SHIFT};
use crate::astro::relative::phase_sin_cos;

const PERMUTATIONS: [([usize; 3], i32); 6] = [
    ([0, 1, 2], 1),
    ([1, 2, 0], 1),
    ([2, 0, 1], 1),
    ([2, 1, 0], -1),
    ([1, 0, 2], -1),
    ([0, 2, 1], -1),
];

pub(super) fn full_rank(angles: &[[f64; 2]], rows: &[[f64; 4]]) -> bool {
    // On [−TAU, TAU] the difference between the angular convention and
    // radians is below 3e-16. Allow eight epsilons per coordinate for
    // that difference, trigonometry and multiplication. Expanding a
    // determinant into 24 products bounds the combined error by 2^-39.
    if angles[..4]
        .iter()
        .all(|[a, e]| a.abs() <= TAU && *e <= FRAC_PI_2)
    {
        let differences: [[f64; 3]; 3] =
            core::array::from_fn(|i| core::array::from_fn(|j| rows[i + 1][j] - rows[0][j]));
        let determinant: f64 = PERMUTATIONS
            .iter()
            .map(|&([x, y, z], sign)| {
                f64::from(sign) * differences[0][x] * differences[1][y] * differences[2][z]
            })
            .sum();
        #[allow(clippy::disallowed_methods)] // constant exponent
        if determinant.abs() > 2.0_f64.powi(-39) {
            return true;
        }
    }

    let turn = exact_integer(TAU);
    let mut basis = Vec::with_capacity(3);
    for &pair in angles {
        let direction = canonical_direction(pair, &turn);
        if basis.contains(&direction) {
            continue;
        }
        // Any three different points on a sphere are affinely independent.
        if basis.len() < 3 {
            basis.push(direction);
        } else if nonzero_volume([&basis[0], &basis[1], &basis[2], &direction], &turn) {
            return true;
        }
    }
    false
}

fn modulo(value: BigInt, period: &BigInt) -> BigInt {
    let remainder = value % period;
    if remainder.is_negative() {
        remainder + period
    } else {
        remainder
    }
}

fn canonical_direction([a, e]: [f64; 2], turn: &BigInt) -> [BigInt; 2] {
    let half = turn >> 1_usize;
    let quarter = turn >> 2_usize;
    let mut elevation = modulo(exact_integer(e) + &quarter, turn) - &quarter;
    let mut azimuth = modulo(exact_integer(a), turn);
    if elevation > quarter {
        azimuth = modulo(azimuth + &half, turn);
        elevation = &half - elevation;
    }
    if elevation.abs() == quarter {
        azimuth = BigInt::ZERO;
    }
    [azimuth, elevation]
}

type Harmonic = (BigInt, i32);

// Fourier terms for east, north and up. The column scales 4i, 4 and 4i
// remove the complex denominators without changing whether the volume is zero.
fn harmonics([azimuth, elevation]: &[BigInt; 2]) -> [Vec<Harmonic>; 3] {
    let mut east = Vec::with_capacity(4);
    let mut north = Vec::with_capacity(4);
    for a in [-1, 1] {
        for e in [-1, 1] {
            let phase: BigInt = a * azimuth + e * elevation;
            east.push((phase.clone(), a));
            north.push((phase, 1));
        }
    }
    [east, north, vec![(-elevation, -2), (elevation.clone(), 2)]]
}

fn nonzero_volume(directions: [&[BigInt; 2]; 4], turn: &BigInt) -> bool {
    let rows = directions.map(harmonics);
    // In subnormal units a turn factors as 2^k × 5 × 7 × 11159 × 2264103847.
    // The determinant has at most 24×4×4×2 terms, fewer than either large
    // prime. In the cyclotomic basis a prime p only introduces the relation
    // 1+ζ+…+ζ^(p−1)=0. With at least one missing power, the powers present
    // for each large prime are independent over the other factors. Reduce
    // the power of two by a sign and expand the last powers of 5 and 7.
    let block = turn / 70_u8;
    let mut coefficients = HashMap::new();
    for omitted in 0..4 {
        let other: Vec<_> = (0..4).filter(|&i| i != omitted).collect();
        let cofactor = if omitted % 2 == 0 { -1 } else { 1 };
        for ([east, north, up], sign) in PERMUTATIONS {
            for (a, i) in &rows[other[east]][0] {
                for (b, j) in &rows[other[north]][1] {
                    for (c, k) in &rows[other[up]][2] {
                        let power = modulo(a + b + c, turn);
                        let q = (&power / &block).to_u8().unwrap();
                        let remainder = power % &block;
                        // 1 = 35 + 4·14 + 5·10 (mod 70).
                        let fifth = (4 * u16::from(q) % 5) as u8;
                        let seventh = (5 * u16::from(q) % 7) as u8;
                        let sign = if q & 1 == 0 { sign } else { -sign };
                        let basis = |power, last| {
                            if power == last {
                                0..last
                            } else {
                                power..power + 1
                            }
                        };
                        let weight = if (fifth == 4) ^ (seventh == 6) { -1 } else { 1 };
                        for x in basis(fifth, 4) {
                            for y in basis(seventh, 6) {
                                *coefficients.entry((remainder.clone(), x, y)).or_insert(0) +=
                                    cofactor * sign * i * j * k * weight;
                            }
                        }
                    }
                }
            }
        }
    }
    coefficients.values().any(|&value| value != 0)
}

fn fixed_pi(bits: usize) -> BigInt {
    // Machin's formula. Each retained term of the alternating arctangent
    // series has less than one unit of truncation error.
    let atan = |denominator: u32| {
        let mut term = (BigInt::from(1) << bits) / denominator;
        let mut result = BigInt::ZERO;
        for odd in (1_u64..).step_by(2) {
            let addend = &term / odd;
            if addend == BigInt::ZERO {
                break;
            }
            result += if odd % 4 == 1 { addend } else { -addend };
            term /= denominator * denominator;
        }
        result
    };
    16 * atan(5) - 4 * atan(239)
}

pub(super) fn recover(angles: &[[f64; 2]]) -> Option<Dop> {
    let turn = exact_integer(TAU);
    let directions: Vec<_> = angles
        .iter()
        .map(|&pair| canonical_direction(pair, &turn))
        .collect();
    let n = BigInt::from(directions.len());
    let mut bits = 128_usize;
    loop {
        let work_bits = bits + bits.ilog2() as usize + 24;
        let unit = BigInt::from(1) << bits;
        let tau = BigRational::new(2 * fixed_pi(work_bits), BigInt::from(1) << work_bits);
        let trig = |angle: &BigInt| {
            let phase = BigRational::new(angle.clone(), turn.clone()) * &tau;
            let (sin, cos, _) = phase_sin_cos(&phase, work_bits);
            (sin, cos)
        };
        let mut normal: [[BigInt; 4]; 4] =
            core::array::from_fn(|_| core::array::from_fn(|_| BigInt::ZERO));
        for [azimuth, elevation] in &directions {
            let (sa, ca) = trig(azimuth);
            let (se, ce) = trig(elevation);
            let fixed = |value: BigRational| (value.numer() << bits) / value.denom();
            let row = [fixed(sa * &ce), fixed(ca * ce), fixed(se), unit.clone()];
            for i in 0..4 {
                for j in 0..4 {
                    normal[i][j] += &row[i] * &row[j];
                }
            }
        }
        let minor = |row: usize, col: usize| {
            let rs: Vec<_> = (0..4).filter(|&i| i != row).collect();
            let cs: Vec<_> = (0..4).filter(|&i| i != col).collect();
            PERMUTATIONS
                .iter()
                .map(|&([x, y, z], sign)| {
                    sign * &normal[rs[0]][cs[x]] * &normal[rs[1]][cs[y]] * &normal[rs[2]][cs[z]]
                })
                .sum::<BigInt>()
        };
        let determinant: BigInt = (0..4)
            .map(|i| {
                let cofactor = minor(0, i);
                &normal[0][i] * if i % 2 == 0 { cofactor } else { -cofactor }
            })
            .sum();
        let diagonal = [minor(0, 0), minor(1, 1), minor(2, 2), minor(3, 3)];
        // Each coordinate has error below 2^(2−bits). Expanding each
        // determinant bounds its error by 2^16 n^k 2^((2k−1)bits) in
        // integer units. Keep 48 more bits for the cofactor ratios.
        if determinant > (n.pow(4) << (7 * bits + 64))
            && diagonal.iter().all(|d| d > &(n.pow(3) << (5 * bits + 64)))
        {
            let [east, north, up, clock] = diagonal;
            let horizontal = east + north;
            let position = &horizontal + &up;
            let total = &position + &clock;
            let [gdop, pdop, hdop, vdop, tdop] =
                [total, position, horizontal, up, clock].map(|value| {
                    let numerator = value << (2 * (bits + BINARY64_SHIFT));
                    sqrt_ratio(numerator.magnitude(), determinant.magnitude())
                });
            return gdop.is_finite().then_some(Dop {
                gdop,
                pdop,
                hdop,
                vdop,
                tdop,
                system_tdops: Vec::new(),
            });
        }
        bits *= 2;
    }
}
