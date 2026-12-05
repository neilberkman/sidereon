//! C ABI for evaluating external references with deterministic binary64 math.
macro_rules! unary {
    ($($name:ident => $function:ident),*) => {$(
        #[no_mangle]
        pub extern "C" fn $name(x: f64) -> f64 {
            libm::$function(x)
        }
    )*};
}
unary!(
    portable_sin => sin,
    portable_cos => cos,
    portable_sqrt => sqrt,
    portable_asin => asin,
    portable_atan => atan,
    portable_acos => acos,
    portable_exp => exp,
    portable_atanh => atanh,
    portable_cbrt => cbrt,
    portable_log => log
);

#[no_mangle]
pub extern "C" fn portable_atan2(y: f64, x: f64) -> f64 {
    libm::atan2(y, x)
}

#[no_mangle]
pub extern "C" fn portable_pow(x: f64, y: f64) -> f64 {
    libm::pow(x, y)
}

#[no_mangle]
pub extern "C" fn portable_fmod(x: f64, y: f64) -> f64 {
    libm::fmod(x, y)
}

#[no_mangle]
pub extern "C" fn portable_hypot(x: f64, y: f64) -> f64 {
    libm::hypot(x, y)
}

#[no_mangle]
pub extern "C" fn portable_remainder(x: f64, y: f64) -> f64 {
    libm::remainder(x, y)
}

/// # Safety
///
/// The quotient pointer must be valid for a write.
#[no_mangle]
pub unsafe extern "C" fn portable_remquo(x: f64, y: f64, quo: *mut std::ffi::c_int) -> f64 {
    let (remainder, quotient) = libm::remquo(x, y);
    unsafe { *quo = quotient };
    remainder
}

#[cfg(feature = "preload")]
mod preload {
    use std::sync::atomic::{AtomicU64, Ordering};

    const NAMES: &[&str] = &[
        "exp", "expm1", "exp2", "log", "log1p", "log10", "log2", "pow", "erf", "erfc", "sin",
        "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "asinh", "acosh",
        "atanh", "cbrt", "hypot", "lgamma", "tgamma", "fma", "sincos",
    ];

    static COUNTS: [AtomicU64; 29] = [const { AtomicU64::new(0) }; 29];

    #[inline]
    fn bump(index: usize) {
        COUNTS[index].fetch_add(1, Ordering::Relaxed);
    }

    macro_rules! preload_unary {
        ($($index:expr => $name:ident),* $(,)?) => {$(
            #[no_mangle]
            pub extern "C" fn $name(x: f64) -> f64 {
                bump($index);
                libm::$name(x)
            }
        )*};
    }

    preload_unary!(
        0 => exp,
        1 => expm1,
        2 => exp2,
        3 => log,
        4 => log1p,
        5 => log10,
        6 => log2,
        8 => erf,
        9 => erfc,
        10 => sin,
        11 => cos,
        12 => tan,
        13 => asin,
        14 => acos,
        15 => atan,
        17 => sinh,
        18 => cosh,
        19 => tanh,
        20 => asinh,
        21 => acosh,
        22 => atanh,
        23 => cbrt,
        25 => lgamma,
        26 => tgamma,
    );

    #[no_mangle]
    pub extern "C" fn pow(x: f64, y: f64) -> f64 {
        bump(7);
        libm::pow(x, y)
    }

    #[no_mangle]
    pub extern "C" fn atan2(y: f64, x: f64) -> f64 {
        bump(16);
        libm::atan2(y, x)
    }

    #[no_mangle]
    pub extern "C" fn hypot(x: f64, y: f64) -> f64 {
        bump(24);
        libm::hypot(x, y)
    }

    #[no_mangle]
    pub extern "C" fn fma(x: f64, y: f64, z: f64) -> f64 {
        bump(27);
        libm::fma(x, y, z)
    }

    #[no_mangle]
    pub unsafe extern "C" fn sincos(x: f64, sinp: *mut f64, cosp: *mut f64) {
        bump(28);
        let (s, c) = libm::sincos(x);
        if !sinp.is_null() {
            unsafe { *sinp = s };
        }
        if !cosp.is_null() {
            unsafe { *cosp = c };
        }
    }

    #[no_mangle]
    pub extern "C" fn portable_math_flush_counts() {
        let Ok(path) = std::env::var("PORTABLE_MATH_COUNTS_FILE") else {
            return;
        };
        if path.is_empty() {
            return;
        }
        let mut out = String::new();
        for (index, name) in NAMES.iter().enumerate() {
            let count = COUNTS[index].load(Ordering::Relaxed);
            if count > 0 {
                out.push_str(&format!("{name} {count}\n"));
            }
        }
        let _ = std::fs::write(path, out);
    }

    #[cfg(target_os = "linux")]
    extern "C" fn dump_counts() {
        portable_math_flush_counts();
    }

    #[cfg(target_os = "linux")]
    #[used]
    #[link_section = ".fini_array"]
    static FINI: extern "C" fn() = dump_counts;
}
