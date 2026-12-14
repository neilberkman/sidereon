//! Orekit 13.1.10 Alfano2005 quadrature and Hipparchus 4.0.3 Gaussian functions.
#![allow(clippy::excessive_precision)]

use crate::astro::math::dyadic::{round_binary64, squared_norm, BINARY64_SHIFT};
use num_bigint::BigInt;
use std::f64::consts::{PI, SQRT_2};

// High/low binary64 pairs in big endian, followed by logGamma(1/2).
const TABLE: &[u8; (710 + 1025 + 1024) * 16 + 8] = include_bytes!("fast_math_tables.bin");
fn entry(offset: usize) -> f64 {
    f64::from_be_bytes(TABLE[offset..offset + 8].try_into().unwrap())
}
fn pair(index: usize) -> [f64; 2] {
    [entry(16 * index), entry(16 * index + 8)]
}

/// FastMath.exp on the nonpositive Gaussian exponents.
fn exp(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x < -746.0 {
        return 0.0;
    }
    let truncated = x as i32;
    if truncated < -709 {
        return exp(x + 40.19140625) / 285040095144011776.0;
    }
    if truncated == -709 {
        return exp(x + 1.494140625) / 4.455505956692756620;
    }
    let integer = truncated - i32::from(x < 0.0);
    let fraction = ((x - f64::from(integer)) * 1024.0) as usize;
    let e = x - (f64::from(integer) + fraction as f64 / 1024.0);
    let [ih, il] = pair((709 + integer) as usize);
    let [fh, fl] = pair(710 + fraction);
    let high = ih * fh;
    let low = ih * fl + il * fh + il * fl;
    let z = (((0.04168701738764507 * e + 0.1666666505023083) * e + 0.5000000000042687) * e + 1.0)
        * e
        - 3.940510424527919e-20;
    (low + high) * z + low + high
}

fn split(x: f64) -> (f64, f64) {
    let shifted = x * 1073741824.0;
    let high = x + shifted - shifted;
    (high, x - high)
}

fn log_near_one(x: f64) -> f64 {
    const COEF: [(f64, f64); 9] = [
        (1.0, 5.669184079525e-24),
        (-0.25, -0.25),
        (0.3333333134651184, 1.986821492305628e-8),
        (-0.25, -6.663542893624021e-14),
        (0.19999998807907104, 1.1921056801463227e-8),
        (-0.1666666567325592, -7.800414592973399e-9),
        (0.1428571343421936, 5.650007086920087e-9),
        (-0.12502530217170715, -7.44321345601866e-11),
        (0.11113807559013367, 9.219544613762692e-9),
    ];
    let (xa, xb) = split(x - 1.0);
    let multiply = |(a, b): (f64, f64)| {
        let (hi, lo) = split(a * xa);
        (hi, lo + (a * xb + b * xa + b * xb))
    };
    let mut y = COEF[8];
    for &(a, b) in COEF[..8].iter().rev() {
        let (ya, yb) = multiply(y);
        let (hi, lo) = split(ya + a);
        y = (hi, lo + (yb + b));
    }
    let (hi, lo) = multiply(y);
    hi + lo
}

/// FastMath.log for positive finite x.
fn log(x: f64) -> f64 {
    if x > 0.99 && x < 1.01 {
        return log_near_one(x);
    }
    let mut bits = x.to_bits();
    let mut exponent = (bits >> 52) as i32 - 1023;
    if x.is_subnormal() {
        let shift = bits.leading_zeros() - 11;
        bits <<= shift;
        exponent -= shift as i32 - 1;
    }
    let index = ((bits >> 42) & 1023) as usize;
    let [mh, ml] = pair(710 + 1025 + index);
    let e = (bits & ((1 << 42) - 1)) as f64 / ((1_u64 << 52) + ((index as u64) << 42)) as f64;
    let z = (((((-0.16624882440418567 * e + 0.19999954120254515) * e - 0.2499999997677497) * e
        + 0.3333333333332802)
        * e
        - 0.5)
        * e
        + 1.0)
        * e;
    let mut high = 0.693147063255310059 * f64::from(exponent);
    let mut low = 0.0;
    for term in [mh, z, 1.17304635250823482e-7 * f64::from(exponent), ml] {
        let sum = high + term;
        low -= (sum - high) - term;
        high = sum;
    }
    high + low
}

fn erf(arg: f64) -> f64 {
    if arg.is_nan() {
        return arg;
    }
    let x = arg * arg;
    let value = if arg.abs() > 40.0 {
        1.0
    } else if x == 0.0 {
        0.0
    } else {
        let scale = exp(-x + 0.5 * log(x) - entry(TABLE.len() - 8));
        if x < 1.5 {
            let mut term: f64 = 2.0;
            let mut sum = term;
            let mut n = 0;
            while (term / sum).abs() > 1e-15 {
                n += 1;
                term *= x / (0.5 + f64::from(n));
                sum += term;
            }
            scale * sum
        } else {
            let mut h = 0.5 + x;
            let mut c = h;
            let mut d = 0.0;
            for i in 1..10000 {
                let n = f64::from(i);
                let a = (2.0 * n + 1.0) - 0.5 + x;
                let b = n * (0.5 - n);
                d = 1.0 / (a + b * d);
                c = a + b / c;
                let delta = c * d;
                h *= delta;
                if (delta - 1.0).abs() < 1e-15 {
                    break;
                }
            }
            1.0 - scale * (1.0 / h)
        }
    };
    if arg < 0.0 {
        -value
    } else {
        value
    }
}

/// Probability of the major-axis Gaussian over the chord at minor-axis offset
/// x, whose distance to the disk edge, R - |x|, is supplied as gap.
fn chord_probability(x: f64, gap: f64, ym: f64, sy: f64, radius: f64) -> f64 {
    if gap <= 0.0 {
        return 0.0;
    }
    let fraction = x.abs() / radius;
    let half = if fraction < 0.5 {
        radius * (1.0 - fraction * fraction).sqrt()
    } else {
        gap.sqrt() * radius.sqrt() * (1.0 + fraction).sqrt()
    };
    let hi = ((half - ym.abs()) / sy) / SQRT_2;
    let lo = ((-half - ym.abs()) / sy) / SQRT_2;
    if hi < 0.0 {
        0.5 * (libm::erfc(-hi) - libm::erfc(-lo))
    } else {
        0.5 * (super::erf(hi) - super::erf(lo))
    }
}

fn chord_at(x: f64, ym: f64, sy: f64, radius: f64) -> f64 {
    chord_probability(x, radius - x.abs(), ym, sy, radius)
}

// (R² - xm² - ym²) / (R * deviation), with the numerator evaluated exactly.
fn scaled_disk_residual(mean: [f64; 2], radius: f64, deviation: f64) -> Option<f64> {
    let difference = BigInt::from(squared_norm(&[radius])?) - BigInt::from(squared_norm(&mean)?);
    let (r_fraction, r_exponent) = libm::frexp(radius);
    let (s_fraction, s_exponent) = libm::frexp(deviation);
    let shift = (2 * BINARY64_SHIFT as i32 + r_exponent + s_exponent) as usize;
    Some(round_binary64(&difference, shift) / (r_fraction * s_fraction))
}

const TANGENT_LIMIT: i32 = 12;

// Start with the more nearly radial axis as the chord direction. A wider
// Gaussian along the other axis can make that direction's CDF too steep.
fn tangent_disk([xm, ym]: [f64; 2], [sx, sy]: [f64; 2], radius: f64) -> Option<f64> {
    let (radial, transverse) = if xm.abs() >= ym.abs() {
        ((xm, sx), (ym, sy))
    } else {
        ((ym, sy), (xm, sx))
    };
    tangent_chord_integral(radial, transverse, radius)
        .or_else(|| tangent_chord_integral(transverse, radial, radius))
        .or_else(|| tangent_half_plane([xm, ym], [sx, sy], radius))
}

fn tangent_half_plane([xm, ym]: [f64; 2], [sx, sy]: [f64; 2], radius: f64) -> Option<f64> {
    let spread = sx.max(sy);
    let width = spread / radius;
    if !(f64::MIN_POSITIVE..=1e-15).contains(&width) {
        return None;
    }
    let normal = libm::hypot((xm / radius) * (sx / spread), (ym / radius) * (sy / spread));
    let curvature = width / normal;
    if !(0.0..=1e-15).contains(&curvature) {
        return None;
    }

    // For standard normals U and V, the disk condition adds sx²U² + sy²V²
    // to its linear term 2(xm sx U + ym sy V). Within 12 deviations on both
    // axes, the quadratic term shifts the cutoff for the standardized linear
    // term by at most 144 * curvature. The normal density is below 0.4, so
    // that changes Pc by at most 5.76e-14, plus less than 8e-33 outside the window.
    // Restrict the half-plane estimate to the central part of the CDF.
    let cutoff = scaled_disk_residual([xm, ym], radius, spread)? / (2.0 * normal);
    (cutoff.abs() <= 8.0).then(|| 0.5 * libm::erfc(-cutoff / SQRT_2))
}

fn tangent_chord_integral((xm, sx): (f64, f64), (ym, sy): (f64, f64), radius: f64) -> Option<f64> {
    let xm = xm.abs();
    let gap = radius - xm;
    let window = 39.0 * sx;
    if xm < 0.5 * radius || window > 0.5 * radius || gap < -window {
        return None;
    }
    let transverse = ym / radius;
    let width = sy / radius;
    let ratio = sy / sx;
    // Bound the chord's CDF argument derivative on complex disks of radius 2.
    // If |w| <= reach for w = (ym + sy v)/R, its magnitude is bounded by
    // reach (sy/sx) / sqrt(1 - reach²). Keep the square root away from zero.
    let reach = transverse.abs() + f64::from(TANGENT_LIMIT + 2) * width;
    if reach > 0.875 || !ratio.is_finite() {
        return None;
    }
    let slope = reach * ratio / (1.0 - reach * reach).sqrt();
    if slope > 1.25 {
        return None;
    }
    let sagitta = radius * (reach * reach / (1.0 + (1.0 - reach * reach).sqrt()));
    // Allow for the sagitta's arithmetic error even if the window is tiny.
    if gap - sagitta > window + 4.0 * f64::EPSILON * radius {
        return None;
    }

    // Rationalize h - xm, with h = sqrt(R² - y²). Keep R² - xm² - ym²
    // exact before dividing by R sx, and remove the node's change in y²
    // separately so even a displacement below an ulp of ym contributes.
    let center = scaled_disk_residual([xm, ym], radius, sx)?;
    let radial = xm / radius;
    // The opposite chord end is at least 39 sx away. If the x window
    // lies inside x = R but even the largest possible increase in the CDF
    // argument leaves it below -39, use the longer window for that tail.
    let center_chord = (1.0 - transverse * transverse).sqrt() + radial;
    let tail_limit = 39.0 + (f64::from(TANGENT_LIMIT) * slope).ceil().max(7.0);
    if gap > window && center < -tail_limit * center_chord {
        return None;
    }
    let sum: f64 = (-4 * TANGENT_LIMIT..4 * TANGENT_LIMIT)
        .map(|i| {
            let v = 0.25 * (f64::from(i) + 0.5);
            let w = libm::fma(v, width, transverse);
            let numerator = libm::fma(-v, ratio * (transverse + w), center);
            let denominator = (1.0 - w * w).sqrt() + radial;
            let chord = 0.5 * libm::erfc(-numerator / (denominator * SQRT_2));
            exp(-0.5 * v * v) * chord
        })
        .sum();
    let pc = (sum * (0.25 / (2.0 * PI).sqrt())).min(1.0);
    // The longer conditional window can contain a representable tail
    // probability when every contribution in this window underflows.
    (pc > 0.0).then_some(pc)
}

// Beyond 39 standard deviations the omitted normal mass is below half of
// the smallest positive binary64 value.
fn conditional_disk([xm, ym]: [f64; 2], [sx, sy]: [f64; 2], radius: f64, capped: bool) -> f64 {
    if (radius - libm::hypot(xm, ym)) / sy > 39.0 {
        return 1.0;
    }
    let edge_gap = radius - xm.abs();
    let window = 39.0 * sx;
    let nearest = (xm.abs() - window).max(0.0);
    let farthest = xm.abs() + window;
    let (lower, upper) = if capped {
        (
            chord_probability(farthest, edge_gap - window, ym, sy, radius),
            chord_probability(nearest, (edge_gap + window).min(radius), ym, sy, radius),
        )
    } else {
        (
            chord_at(farthest, ym, sy, radius),
            chord_at(nearest, ym, sy, radius),
        )
    };
    if lower == upper && (!capped || edge_gap.abs() >= window) {
        return lower;
    }
    let lo = ((-radius - xm) / sx).max(-39.0);
    let hi = ((radius - xm) / sx).min(39.0);
    if lo >= hi {
        return 0.0;
    }
    let span = (hi - lo) * 0.5;
    // Distances in metres from a window end to the disk edges at x = R and
    // x = -R. Where the end is an edge's quotient, its remainder is exact.
    let (right, left) = (radius - xm, radius + xm);
    let ends = [lo, hi].map(|end| (end, [libm::fma(-sx, end, right), libm::fma(sx, end, left)]));
    // The substitution u = lo + span (1 - cos t), t in [0, pi], removes the
    // square-root singularities at disk tangencies. Each node is placed from
    // its nearer end, 2 span sin^2(beta / 2) away with beta = min(t, pi - t),
    // and its distance to the edge on its side is that offset plus the end's,
    // so neither loses precision near a tangency.
    let intervals = 1024;
    let (mut sum, mut compensation) = (0.0_f64, 0.0_f64);
    for i in 1..intervals {
        let (k, sign, (end, [to_right, to_left])) = if 2 * i <= intervals {
            (i, 1.0, ends[0])
        } else {
            (intervals - i, -1.0, ends[1])
        };
        let beta = PI * (f64::from(k) / f64::from(intervals));
        let s = libm::sin(0.5 * beta);
        let offset = 2.0 * span * s * s;
        let u = end + sign * offset;
        let x = libm::fma(u, sx, xm);
        let gap = if x < 0.0 {
            libm::fma(sign * sx, offset, to_left)
        } else {
            libm::fma(-sign * sx, offset, to_right)
        };
        let weight = if i % 2 == 0 { 2.0 } else { 4.0 };
        let term = weight
            * libm::sin(beta)
            * exp(-0.5 * u * u)
            * chord_probability(x, gap, ym, sy, radius);
        // Neumaier's compensated summation.
        let next = sum + term;
        compensation += if sum >= term {
            (sum - next) + term
        } else {
            (term - next) + sum
        };
        sum = next;
    }
    (span * PI / (3.0 * f64::from(intervals) * (2.0 * PI).sqrt()) * (sum + compensation)).min(1.0)
}

const ORDER_CAP: f64 = 100000.0;

pub(super) fn conditional_gaussian_disk(
    [xm, ym]: [f64; 2],
    [sx, sy]: [f64; 2],
    radius: f64,
) -> f64 {
    if sx == 0.0 {
        // The Gaussian is supported on a line or a point.
        if sy == 0.0 {
            return f64::from(libm::hypot(xm, ym) <= radius);
        }
        return chord_at(xm, ym, sy, radius);
    }
    tangent_disk([xm, ym], [sx, sy], radius)
        .unwrap_or_else(|| conditional_disk([xm, ym], [sx, sy], radius, true))
}

pub(super) fn alfano_2005([xm, ym]: [f64; 2], [sx, sy]: [f64; 2], radius: f64) -> f64 {
    if sx == 0.0 || 5.0 * radius / sx.min(sy) >= ORDER_CAP {
        // Orekit's Simpson step is a tenth of the smaller deviation, or of
        // the miss distance where that is smaller, with the order capped at
        // 100000. Past the cap the step is coarser than a tenth of the
        // deviation, and its truncation error is unbounded.
        return conditional_gaussian_disk([xm, ym], [sx, sy], radius);
    }
    let distance = (xm * xm + ym * ym).sqrt();
    let order = ((5.0 * radius / sx.min(sy).min(distance)) as usize).clamp(10, 100000);
    let step = radius / (2 * order) as f64;
    let exp_at = |x: f64| exp(-x * x / (2.0 * sx * sx));
    let erf_span = |y: f64| erf((-ym + y) / (SQRT_2 * sy)) - erf((-ym - y) / (SQRT_2 * sy));
    let recurrent =
        |x: f64| erf_span((radius * radius - x * x).sqrt()) * (exp_at(x - xm) + exp_at(x + xm));
    let first = 2.0 * recurrent(0.015 * step - radius);
    let mut even = 0.0;
    for i in 1..order {
        even += recurrent(2.0 * i as f64 * step - radius);
    }
    even = 2.0 * (even + exp_at(xm) * erf_span(radius));
    let mut odd = 0.0;
    for i in 1..=order {
        odd += recurrent((2.0 * i as f64 - 1.0) * step - radius);
    }
    let value = step / (3.0 * sx * (8.0 * PI).sqrt()) * (first + even + 4.0 * odd);
    if (0.0..=1.0).contains(&value) {
        value
    } else {
        conditional_disk([xm, ym], [sx, sy], radius, false)
    }
}
