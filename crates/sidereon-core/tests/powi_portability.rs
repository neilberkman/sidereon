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

#[test]
fn production_core_avoids_std_powi() {
    fn collect_rs(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).expect("read src dir") {
            let path = entry.expect("dir entry").path();
            if path.is_dir() {
                collect_rs(&path, out);
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                out.push(path);
            }
        }
    }

    let src_root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_rs(&src_root, &mut files);

    let mut violations = Vec::new();
    for path in files {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if path.ends_with("astro/math/portable.rs")
            || name == "tests.rs"
            || name.ends_with("_tests.rs")
            || path
                .components()
                .any(|component| component.as_os_str() == "tests")
        {
            continue;
        }
        let source = std::fs::read_to_string(&path).expect("read source");
        let mut in_test_mod = false;
        for (idx, line) in source.lines().enumerate() {
            let trimmed = line.trim_start();
            if trimmed.starts_with("#[cfg(test)]") || trimmed.starts_with("#[cfg(all(test,") {
                in_test_mod = true;
            }
            if in_test_mod || trimmed.starts_with("//") {
                continue;
            }
            if line.contains("disallowed_methods")
                || line.contains("f64::powi(")
                || line.contains("f32::powi(")
            {
                violations.push(format!("{}:{}: {}", path.display(), idx + 1, trimmed));
            }
        }
    }

    assert!(
        violations.is_empty(),
        "production sidereon-core must not bypass disallowed_methods or call std powi:\n{}",
        violations.join("\n")
    );
}
