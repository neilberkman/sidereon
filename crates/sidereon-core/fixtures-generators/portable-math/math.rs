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
    portable_cosh => cosh,
    portable_sinh => sinh,
    portable_atanh => atanh,
    portable_cbrt => cbrt,
    portable_log => log,
    portable_tan => tan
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
        ($export:meta; $($index:expr => $name:ident),* $(,)?) => {$(
            #[$export]
            pub extern "C" fn $name(x: f64) -> f64 {
                bump($index);
                libm::$name(x)
            }
        )*};
    }

    preload_unary!(cfg_attr(not(target_os = "macos"), no_mangle);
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

    #[cfg_attr(not(target_os = "macos"), no_mangle)]
    pub extern "C" fn pow(x: f64, y: f64) -> f64 {
        bump(7);
        libm::pow(x, y)
    }

    #[cfg_attr(not(target_os = "macos"), no_mangle)]
    pub extern "C" fn atan2(y: f64, x: f64) -> f64 {
        bump(16);
        libm::atan2(y, x)
    }

    #[cfg_attr(not(target_os = "macos"), no_mangle)]
    pub extern "C" fn hypot(x: f64, y: f64) -> f64 {
        bump(24);
        libm::hypot(x, y)
    }

    #[cfg_attr(not(target_os = "macos"), no_mangle)]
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

#[cfg(all(feature = "preload", target_os = "macos"))]
mod interpose {
    use std::ffi::c_void;

    #[repr(C)]
    struct Interpose(*const c_void, *const c_void);
    unsafe impl Sync for Interpose {}

    macro_rules! interpose {
        ($name:ident, $internal:ident, ($($arg:ident),+)) => {
            mod $name {
                use super::{c_void, Interpose};

                extern "C" {
                    #[link_name = stringify!($name)]
                    fn original($($arg: f64),+) -> f64;
                }

                #[no_mangle]
                extern "C" fn $internal($($arg: f64),+) -> f64 {
                    crate::preload::$name($($arg),+)
                }

                #[used]
                #[link_section = "__DATA,__interpose"]
                static ENTRY: Interpose = Interpose(
                    $internal as *const c_void,
                    original as *const c_void,
                );
            }
        };
    }

    interpose!(exp, portable_preload_exp, (x));
    interpose!(expm1, portable_preload_expm1, (x));
    interpose!(exp2, portable_preload_exp2, (x));
    interpose!(log, portable_preload_log, (x));
    interpose!(log1p, portable_preload_log1p, (x));
    interpose!(log10, portable_preload_log10, (x));
    interpose!(log2, portable_preload_log2, (x));
    interpose!(pow, portable_preload_pow, (x, y));
    interpose!(erf, portable_preload_erf, (x));
    interpose!(erfc, portable_preload_erfc, (x));
    interpose!(sin, portable_preload_sin, (x));
    interpose!(cos, portable_preload_cos, (x));
    interpose!(tan, portable_preload_tan, (x));
    interpose!(asin, portable_preload_asin, (x));
    interpose!(acos, portable_preload_acos, (x));
    interpose!(atan, portable_preload_atan, (x));
    interpose!(atan2, portable_preload_atan2, (y, x));
    interpose!(sinh, portable_preload_sinh, (x));
    interpose!(cosh, portable_preload_cosh, (x));
    interpose!(tanh, portable_preload_tanh, (x));
    interpose!(asinh, portable_preload_asinh, (x));
    interpose!(acosh, portable_preload_acosh, (x));
    interpose!(atanh, portable_preload_atanh, (x));
    interpose!(cbrt, portable_preload_cbrt, (x));
    interpose!(hypot, portable_preload_hypot, (x, y));
    interpose!(lgamma, portable_preload_lgamma, (x));
    interpose!(tgamma, portable_preload_tgamma, (x));
    interpose!(fma, portable_preload_fma, (x, y, z));
}
