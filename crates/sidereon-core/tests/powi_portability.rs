//! Portability check for integer powers across targets.
//!
//! Runtime exponents must route through `Portable::powi` (backed by the
//! crate-internal repeated-multiplication helper) rather than `f64::powi`,
//! because `x86_64-pc-windows-gnu` lowers runtime `@llvm.powi.f64.i32` to the
//! C library's `pow(double, double)` instead of `compiler-builtins`'
//! `__powidf2`.

use sidereon_core::astro::math::portable::Portable;
use simba::scalar::ComplexField;

/// Literal exponents used in production alongside the runtime exponent range.
const USED_EXPONENTS: &[i32] = &[
    -52, -35, -28, -26, -23, -14, -3, -2, -1, 0, 2, 3, 4, 5, 6, 7, 8, 24, 29, 53,
];

fn repeated_square(mut base: f64, exponent: i32) -> f64 {
    let reciprocal = exponent < 0;
    let mut power = exponent.unsigned_abs();
    let mut result = 1.0;
    loop {
        if power & 1 != 0 {
            result *= base;
        }
        power >>= 1;
        if power == 0 {
            break;
        }
        base *= base;
    }
    if reciprocal {
        1.0 / result
    } else {
        result
    }
}

fn next_base(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(0xd1342543de82ef95)
        .wrapping_add(0xa4093822299f31d0);
    // Keep all tested powers finite and away from underflow while retaining
    // 52 random mantissa bits and both sides of one.
    let fraction = f64::from_bits(0x3fe0000000000000 | (*state >> 12)) - 0.5;
    if *state & 1 == 0 {
        1.0 + fraction
    } else {
        1.0 - fraction
    }
}

#[test]
fn portable_powi_matches_fixed_repeated_multiplication_order() {
    let mut state = 0x9e3779b97f4a7c15_u64;
    for &exponent in USED_EXPONENTS {
        for _ in 0..10_000 {
            let base = next_base(&mut state);
            assert_eq!(
                Portable(base).powi(exponent).0.to_bits(),
                repeated_square(base, exponent).to_bits(),
                "Portable::powi changed its multiplication order for exponent {exponent}"
            );
        }
    }

    for exponent in -64..=64 {
        for _ in 0..10_000 {
            let base = next_base(&mut state);
            assert_eq!(
                Portable(base).powi(exponent).0.to_bits(),
                repeated_square(base, exponent).to_bits(),
                "Portable::powi changed its multiplication order for runtime exponent {exponent}"
            );
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn portable_powi_matches_std_powi_on_linux() {
    #[allow(clippy::disallowed_methods)]
    fn std_powi_runtime(base: f64, exponent: i32) -> f64 {
        std::hint::black_box(base).powi(std::hint::black_box(exponent))
    }

    let mut state = 0x9e3779b97f4a7c15_u64;
    for exponent in -64..=64 {
        for _ in 0..1_000 {
            let base = next_base(&mut state);
            assert_eq!(
                Portable(base).powi(exponent).0.to_bits(),
                std_powi_runtime(base, exponent).to_bits(),
                "Portable::powi diverged from __powidf2 for runtime exponent {exponent}"
            );
        }
    }
}
