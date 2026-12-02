//! fdlibm sine and cosine with binary64 argument reduction.
//!
//! Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//!
//! Developed at SunSoft, a Sun Microsystems, Inc. business.
//! Permission to use, copy, modify, and distribute this
//! software is freely granted, provided that this notice
//! is preserved.

#![allow(clippy::approx_constant, clippy::excessive_precision)]

fn high_word(x: f64) -> u32 {
    ((x.to_bits() >> 32) as u32) & 0x7fff_ffff
}

fn kernel_sine(x: f64, tail: f64, reduced: bool) -> f64 {
    const S1: f64 = -1.66666666666666324348e-01;
    const S2: f64 = 8.33333333332248946124e-03;
    const S3: f64 = -1.98412698298579493134e-04;
    const S4: f64 = 2.75573137070700676789e-06;
    const S5: f64 = -2.50507602534068634195e-08;
    const S6: f64 = 1.58969099521155010221e-10;
    if high_word(x) < 0x3e40_0000 {
        return x;
    }
    let z = x * x;
    let v = z * x;
    let r = S2 + z * (S3 + z * (S4 + z * (S5 + z * S6)));
    if reduced {
        x - ((z * (0.5 * tail - v * r) - tail) - v * S1)
    } else {
        x + v * (S1 + z * r)
    }
}

fn kernel_cosine(x: f64, tail: f64) -> f64 {
    const C1: f64 = 4.16666666666666019037e-02;
    const C2: f64 = -1.38888888888741095749e-03;
    const C3: f64 = 2.48015872894767294178e-05;
    const C4: f64 = -2.75573143513906633035e-07;
    const C5: f64 = 2.08757232129817482790e-09;
    const C6: f64 = -1.13596475577881948265e-11;
    let high = high_word(x);
    if high < 0x3e40_0000 {
        return 1.0;
    }
    let z = x * x;
    let r = z * (C1 + z * (C2 + z * (C3 + z * (C4 + z * (C5 + z * C6)))));
    if high < 0x3fd3_3333 {
        1.0 - (0.5 * z - (z * r - x * tail))
    } else {
        let quarter = if high > 0x3fe9_0000 {
            0.28125
        } else {
            f64::from_bits(u64::from(high - 0x0020_0000) << 32)
        };
        (1.0 - quarter) - ((0.5 * z - quarter) - (z * r - x * tail))
    }
}

fn reduce(x: f64) -> (i32, f64, f64) {
    const INV_PIO2: f64 = 6.36619772367581382433e-01;
    const PIO2_1: f64 = 1.57079632673412561417e+00;
    const PIO2_1T: f64 = 6.07710050650619224932e-11;
    const PIO2_2: f64 = 6.07710050630396597660e-11;
    const PIO2_2T: f64 = 2.02226624879595063154e-21;
    const PIO2_3: f64 = 2.02226624871116645580e-21;
    const PIO2_3T: f64 = 8.47842766036889956997e-32;
    let high = high_word(x);
    if high > 0x4139_21fb {
        return reduce_large(x, high);
    }
    let t = x.abs();
    if high < 0x4002_d97c {
        let mut r = t - PIO2_1;
        let w = if high == 0x3ff9_21fb {
            r -= PIO2_2;
            PIO2_2T
        } else {
            PIO2_1T
        };
        let y = r - w;
        let tail = (r - y) - w;
        return if x.is_sign_negative() {
            (-1, -y, -tail)
        } else {
            (1, y, tail)
        };
    }
    let n = (t * INV_PIO2 + 0.5) as i32;
    let count = f64::from(n);
    let mut r = t - count * PIO2_1;
    let mut w = count * PIO2_1T;
    let mut y = r - w;
    const NPIO2_HW: [u32; 32] = [
        0x3ff921fb, 0x400921fb, 0x4012d97c, 0x401921fb, 0x401f6a7a, 0x4022d97c, 0x4025fdbb,
        0x402921fb, 0x402c463a, 0x402f6a7a, 0x4031475c, 0x4032d97c, 0x40346b9c, 0x4035fdbb,
        0x40378fdb, 0x403921fb, 0x403ab41b, 0x403c463a, 0x403dd85a, 0x403f6a7a, 0x40407e4c,
        0x4041475c, 0x4042106c, 0x4042d97c, 0x4043a28c, 0x40446b9c, 0x404534ac, 0x4045fdbb,
        0x4046c6cb, 0x40478fdb, 0x404858eb, 0x404921fb,
    ];
    let exponent = high >> 20;
    let lost_bits = |y| exponent.saturating_sub(high_word(y) >> 20);
    if (n >= 32 || high == NPIO2_HW[n as usize - 1]) && lost_bits(y) > 16 {
        let t = r;
        w = count * PIO2_2;
        r = t - w;
        w = count * PIO2_2T - ((t - r) - w);
        y = r - w;
        if lost_bits(y) > 49 {
            let t = r;
            w = count * PIO2_3;
            r = t - w;
            w = count * PIO2_3T - ((t - r) - w);
            y = r - w;
        }
    }
    let tail = (r - y) - w;
    if x.is_sign_negative() {
        (-n, -y, -tail)
    } else {
        (n, y, tail)
    }
}

// 2/pi and pi/2 in consecutive 24-bit chunks.
const TWO_OVER_PI: [i32; 66] = [
    0xa2f983, 0x6e4e44, 0x1529fc, 0x2757d1, 0xf534dd, 0xc0db62, 0x95993c, 0x439041, 0xfe5163,
    0xabdebb, 0xc561b7, 0x246e3a, 0x424dd2, 0xe00649, 0x2eea09, 0xd1921c, 0xfe1deb, 0x1cb129,
    0xa73ee8, 0x8235f5, 0x2ebb44, 0x84e99c, 0x7026b4, 0x5f7e41, 0x3991d6, 0x398353, 0x39f49c,
    0x845f8b, 0xbdf928, 0x3b1ff8, 0x97ffde, 0x05980f, 0xef2f11, 0x8b5a0a, 0x6d1f6d, 0x367ecf,
    0x27cb09, 0xb74f46, 0x3f669e, 0x5fea2d, 0x7527ba, 0xc7ebe5, 0xf17b3d, 0x0739f7, 0x8a5292,
    0xea6bfb, 0x5fb11f, 0x8d5d08, 0x560330, 0x46fc7b, 0x6babf0, 0xcfbc20, 0x9af436, 0x1da9e3,
    0x91615e, 0xe61b08, 0x659985, 0x5f14a0, 0x68408d, 0xffd880, 0x4d7327, 0x310606, 0x1556ca,
    0x73a8c9, 0x60e27b, 0xc08c6b,
];
const PIO2: [f64; 5] = [
    1.57079625129699707031e+00,
    7.54978941586159635335e-08,
    5.39030252995776476554e-15,
    3.28200341580791294123e-22,
    1.27065575308067607349e-29,
];
const TWO24: f64 = 16_777_216.0;
const TWO_NEG_24: f64 = 1.0 / TWO24;

fn reduce_large(x: f64, high: u32) -> (i32, f64, f64) {
    let exponent = (high >> 20) as i32 - 1046;
    let significand =
        (u64::from(high_word(x) & 0x000f_ffff) << 32) | (x.to_bits() & 0xffff_ffff) | (1 << 52);
    let chunks = [
        ((significand >> 29) as u32) as f64,
        (((significand >> 5) as u32) & 0xff_ffff) as f64,
        ((significand as u32 & 31) << 19) as f64,
    ];
    let last = chunks.iter().rposition(|&chunk| chunk != 0.0).unwrap();
    let (n, head, tail) = kernel_reduce(&chunks[..=last], exponent);
    if x.is_sign_negative() {
        (-n, -head, -tail)
    } else {
        (n, head, tail)
    }
}

// fdlibm __kernel_rem_pio2 at precision 2. It discards integer multiples
// of eight before rounding the quotient and reconstructing the remainder.
fn kernel_reduce(x: &[f64], exponent: i32) -> (i32, f64, f64) {
    const INITIAL: usize = 4;
    let origin = ((exponent - 3) / 24).max(0);
    let mut shift = exponent - 24 * (origin + 1);
    let mut product = [0.0; 20];
    let mut digits = [0_i32; 20];
    let mut last = INITIAL;
    let fill = |coefficients: &mut [f64], first: usize| {
        for (i, coefficient) in coefficients.iter_mut().enumerate() {
            let mut sum = 0.0;
            for (j, &word) in x.iter().enumerate() {
                let index = origin + (first + i) as i32 - j as i32;
                let digit = if index < 0 {
                    0
                } else {
                    TWO_OVER_PI[index as usize]
                };
                sum += word * f64::from(digit);
            }
            *coefficient = sum;
        }
    };
    fill(&mut product[..=last], 0);
    let power_of_two = |exponent: i32| f64::from_bits(((exponent + 1023) as u64) << 52);
    let (n, mut z, complement) = loop {
        let mut z = product[last];
        for (i, &upper) in product[..last].iter().rev().enumerate() {
            let carry = (TWO_NEG_24 * z) as i32;
            digits[i] = (z - TWO24 * f64::from(carry)) as i32;
            z = upper + f64::from(carry);
        }
        z *= power_of_two(shift);
        z -= 8.0 * (z * 0.125).floor();
        let mut n = z as i32;
        z -= f64::from(n);
        let half = if shift > 0 {
            let integer = digits[last - 1] >> (24 - shift);
            n += integer;
            digits[last - 1] -= integer << (24 - shift);
            digits[last - 1] >> (23 - shift)
        } else if shift == 0 {
            digits[last - 1] >> 23
        } else if z >= 0.5 {
            2
        } else {
            0
        };
        if half > 0 {
            n += 1;
            let mut carry = false;
            for digit in &mut digits[..last] {
                if carry {
                    *digit = 0xff_ffff - *digit;
                } else if *digit != 0 {
                    carry = true;
                    *digit = 0x100_0000 - *digit;
                }
            }
            if shift > 0 {
                digits[last - 1] &= 0xff_ffff >> shift;
            }
            if half == 2 {
                z = 1.0 - z;
                if carry {
                    z -= power_of_two(shift);
                }
            }
        }
        if z != 0.0 || digits[INITIAL..last].iter().any(|&digit| digit != 0) {
            break (n, z, half > 0);
        }
        // Cancellation removed the leading remainder. Extend the convolution.
        let extra = 1 + digits[..INITIAL]
            .iter()
            .rev()
            .take_while(|&&d| d == 0)
            .count();
        fill(&mut product[last + 1..=last + extra], last + 1);
        last += extra;
    };
    if z == 0.0 {
        last -= 1;
        shift -= 24;
        while digits[last] == 0 {
            last -= 1;
            shift -= 24;
        }
    } else {
        z *= power_of_two(-shift);
        if z >= TWO24 {
            let carry = (TWO_NEG_24 * z) as i32;
            digits[last] = (z - TWO24 * f64::from(carry)) as i32;
            last += 1;
            shift += 24;
            digits[last] = carry;
        } else {
            digits[last] = z as i32;
        }
    }
    let mut scale = power_of_two(shift);
    for i in (0..=last).rev() {
        product[i] = scale * f64::from(digits[i]);
        scale *= TWO_NEG_24;
    }
    let mut remainder = [0.0; 20];
    for i in (0..=last).rev() {
        let mut sum = 0.0;
        for (&pi, &value) in PIO2.iter().zip(&product[i..=last]) {
            sum += pi * value;
        }
        remainder[last - i] = sum;
    }
    let head = remainder[..=last]
        .iter()
        .rev()
        .fold(0.0, |sum, chunk| sum + chunk);
    let tail = remainder[1..=last]
        .iter()
        .fold(remainder[0] - head, |sum, chunk| sum + chunk);
    if complement {
        (n & 7, -head, -tail)
    } else {
        (n & 7, head, tail)
    }
}

fn sin_cos(x: f64) -> (f64, f64) {
    match high_word(x) {
        ..=0x3fe9_21fb => (kernel_sine(x, 0.0, false), kernel_cosine(x, 0.0)),
        0x3fe9_21fc..=0x7fef_ffff => {
            let (n, hi, lo) = reduce(x);
            let sin = kernel_sine(hi, lo, true);
            let cos = kernel_cosine(hi, lo);
            match n & 3 {
                0 => (sin, cos),
                1 => (cos, -sin),
                2 => (-sin, -cos),
                _ => (-cos, sin),
            }
        }
        _ => (f64::NAN, f64::NAN),
    }
}

pub(crate) fn sin(x: f64) -> f64 {
    sin_cos(x).0
}

pub(crate) fn cos(x: f64) -> f64 {
    sin_cos(x).1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn medium_reduction_quick_path_below_pi_regression_lock() {
        // Regression lock on the internal quick-path range reduction helper
        // for 0x4009_21fa_0000_0000; large_arguments_match_strictmath verifies
        // sin and cos at this input against Java StrictMath at 0 ULP.
        let (n, head, tail) = reduce(f64::from_bits(0x4009_21fa_0000_0000));
        assert_eq!(n, 2);
        assert_eq!(head.to_bits(), 0xbec5_4442_d184_698a);
        assert_eq!(tail.to_bits(), 0x3b6c_cf00_0000_0000);
    }

    #[cfg(sidereon_repo_tests)]
    #[test]
    fn large_arguments_match_strictmath() {
        let values: Vec<[String; 3]> = serde_json::from_str(include_str!(
            "../../../tests/fixtures/orbit_determination/strictmath_trigonometry.json"
        ))
        .unwrap();
        for [input, sine, cosine] in values {
            let bits = |hex: &str| u64::from_str_radix(hex, 16).unwrap();
            let x = f64::from_bits(bits(&input));
            assert_eq!(sin(x).to_bits(), bits(&sine), "sine {input}");
            assert_eq!(cos(x).to_bits(), bits(&cosine), "cosine {input}");
        }
    }

    #[test]
    fn trigonometry_checks_the_supported_argument_range() {
        assert_eq!(sin(-0.0).to_bits(), (-0.0_f64).to_bits());
        assert!(cos(f64::from_bits(0x4139_21fb_ffff_ffff)).is_finite());
        assert!(sin(f64::from_bits(0x4139_21fc_0000_0000)).is_finite());
    }
}
