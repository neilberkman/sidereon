//! IAU 2000A nutation and equation-of-the-equinoxes complementary terms.

use crate::astro::constants::time::{DAYS_PER_JULIAN_CENTURY, J2000_JD};
use crate::astro::constants::units::ARCSEC_TO_RAD;
use crate::astro::data::iau2000a::*;
use crate::astro::math::mat3::Mat3;
use crate::astro::math::{fma_exact, sincos_exact};
use crate::validate;

use std::f64::consts::PI;
use std::sync::OnceLock;

const TAU: f64 = 2.0 * PI;
const ASEC360: f64 = 1_296_000.0;
const TENTH_USEC_2_RAD: f64 = ARCSEC_TO_RAD / 1.0e7;

/// Error returned when public nutation inputs are outside the valid domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum NutationError {
    /// A nutation input was non-finite or otherwise invalid.
    #[error("invalid nutation {field}: {reason}")]
    InvalidInput {
        /// Static label identifying the value that failed validation: a public time input, a
        /// computed scalar, a computed component collection, or a nutation-matrix angle input.
        field: &'static str,
        /// Static validation detail: `must be finite` for a scalar and `components must be
        /// finite` for a computed array or matrix.
        reason: &'static str,
    },
}

fn invalid_input(field: &'static str, reason: &'static str) -> NutationError {
    NutationError::InvalidInput { field, reason }
}

fn non_finite(error: validate::FieldError) -> NutationError {
    invalid_input(error.field(), "must be finite")
}

fn validate_finite_values<const N: usize>(
    field: &'static str,
    values: [f64; N],
) -> Result<[f64; N], NutationError> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(values)
    } else {
        Err(invalid_input(field, "components must be finite"))
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn positive_fmod(value: f64, modulus: f64) -> f64 {
    let mut result = value % modulus;
    if result < 0.0 {
        result += modulus;
    }
    result
}

// ---------------------------------------------------------------------------
// Fundamental arguments (lunisolar)
// ---------------------------------------------------------------------------

/// Compute the five Delaunay fundamental arguments of nutation theory
/// for a given Julian-century offset `t` from J2000.0 TDB.
pub fn skyfield_fundamental_arguments(t: f64) -> Result<[f64; 5], NutationError> {
    validate::finite(t, "t").map_err(non_finite)?;
    validate_finite_values(
        "fundamental_arguments",
        skyfield_fundamental_arguments_unchecked(t),
    )
}

fn skyfield_fundamental_arguments_unchecked(t: f64) -> [f64; 5] {
    fundamental_arguments_unchecked_with_zero_terms(
        t,
        [
            485868.249036,
            1287104.79305,
            335779.526232,
            1072260.70369,
            450160.398036,
        ],
    )
}

fn fundamental_arguments_unchecked_with_zero_terms(t: f64, fa0: [f64; 5]) -> [f64; 5] {
    const FA1: [f64; 5] = [
        1717915923.2178,
        129596581.0481,
        1739527262.8478,
        1602961601.2090,
        -6962890.5431,
    ];
    const FA2: [f64; 5] = [31.8792, -0.5532, -12.7512, -6.3706, 7.4722];
    const FA3: [f64; 5] = [0.051635, 0.000136, -0.001037, 0.006593, 0.007702];
    const FA4: [f64; 5] = [
        -0.00024470,
        -0.00001149,
        0.00000417,
        -0.00003169,
        -0.00005939,
    ];

    let mut args = [0.0_f64; 5];
    for i in 0..5 {
        let mut value = FA4[i] * t;
        value += FA3[i];
        value *= t;
        value += FA2[i];
        value *= t;
        value += FA1[i];
        value *= t;
        value += fa0[i];
        value %= ASEC360;
        args[i] = value * ARCSEC_TO_RAD;
    }
    args
}

// ---------------------------------------------------------------------------
// IAU 2000A nutation in longitude and obliquity
// ---------------------------------------------------------------------------

/// Compute nutation in longitude (`dpsi`) and obliquity (`deps`) in radians
/// using the full IAU 2000A model.
///
/// `jd_tt` is the Julian date on the TT time scale.
pub fn skyfield_iau2000a_radians(jd_tt: f64) -> Result<(f64, f64), NutationError> {
    validate::finite(jd_tt, "jd_tt").map_err(non_finite)?;
    let values = skyfield_iau2000a_radians_unchecked(jd_tt);
    validate::finite(values.0, "dpsi").map_err(non_finite)?;
    validate::finite(values.1, "deps").map_err(non_finite)?;
    Ok(values)
}

pub(crate) fn skyfield_iau2000a_radians_unchecked(jd_tt: f64) -> (f64, f64) {
    iau2000a_series::<false>((jd_tt - J2000_JD) / DAYS_PER_JULIAN_CENTURY)
}

pub(crate) fn skyfield_event_nutation(jd_tt: f64, truncated: bool) -> (f64, f64) {
    let t = (jd_tt - J2000_JD) / DAYS_PER_JULIAN_CENTURY;
    let linear = [
        1717915923.2178,
        129596581.0481,
        1739527262.8478,
        1602961601.2090,
        -6962890.5431,
    ];
    let constant = [
        485868.249036,
        1287104.79305,
        335779.526232,
        1072260.70369,
        450160.398036,
    ];
    let args: [f64; 5] = if truncated {
        std::array::from_fn(|i| ((linear[i] * t + constant[i]) % ASEC360) * ARCSEC_TO_RAD)
    } else {
        skyfield_fundamental_arguments_unchecked(t)
    };
    let mut longitude = [0.0; 3];
    let mut obliquity = [0.0; 3];
    let terms = if truncated { 77 } else { NALS_T.len() };
    for (row, coefficients) in NALS_T.iter().take(terms).enumerate() {
        let angle = coefficients
            .iter()
            .zip(args)
            .map(|(&n, arg)| f64::from(n) * arg)
            .sum();
        let (s, c) = sincos_exact(angle);
        for (i, term) in [s, s, c].into_iter().enumerate() {
            longitude[i] += term * LUNISOLAR_LONGITUDE_COEFFICIENTS[row][i];
        }
        for (i, term) in [c, c, s].into_iter().enumerate() {
            obliquity[i] += term * LUNISOLAR_OBLIQUITY_COEFFICIENTS[row][i];
        }
    }
    let mut psi = longitude[0] + longitude[1] * t + longitude[2];
    let mut eps = obliquity[0] + obliquity[1] * t + obliquity[2];
    if truncated {
        psi -= 1350.0;
        eps += 3880.0;
    } else {
        let args = planetary_arguments(t);
        let mut longitude = [0.0; 2];
        let mut obliquity = [0.0; 2];
        for (row, coefficients) in NAPL_T.iter().enumerate() {
            let angle = coefficients
                .iter()
                .zip(args)
                .map(|(&n, arg)| f64::from(n) * arg)
                .sum();
            let (s, c) = sincos_exact(angle);
            for (i, term) in [s, c].into_iter().enumerate() {
                longitude[i] += term * NUTATION_COEFFICIENTS_LONGITUDE[row][i];
                obliquity[i] += term * NUTATION_COEFFICIENTS_OBLIQUITY[row][i];
            }
        }
        psi = psi + longitude[0] + longitude[1];
        eps = eps + obliquity[0] + obliquity[1];
    }
    (psi * TENTH_USEC_2_RAD, eps * TENTH_USEC_2_RAD)
}

const ANOMALY_CONSTANT: [f64; 14] = [
    2.35555598,
    6.24006013,
    1.627905234,
    5.198466741,
    2.18243920,
    4.402608842,
    3.176146697,
    1.753470314,
    6.203480913,
    0.599546497,
    0.874016757,
    5.481293871,
    5.321159000,
    0.02438175,
];
const ANOMALY_COEFFICIENT: [f64; 14] = [
    8328.6914269554,
    628.301955,
    8433.466158131,
    7771.3771468121,
    -33.757045,
    2608.7903141574,
    1021.3285546211,
    628.3075849991,
    334.0612426700,
    52.9690962641,
    21.3299104960,
    7.4781598567,
    3.8127774000,
    0.00000538691,
];

pub(crate) fn iau2000a_at_tt_centuries(t: f64) -> (f64, f64) {
    iau2000a_series::<true>(t)
}

#[derive(Clone, Copy)]
enum LsTrigMode {
    /// Only `l0` and `o0` are nonzero (397 of 677 active lunisolar rows).
    BothSimple,
    /// Only `l0` is nonzero (97 of 677 active lunisolar rows).
    SinL0Only,
    BothFull,
    SinOnly,
    CosOnly,
}

#[derive(Clone, Copy)]
enum PlTrigMode {
    Both,
    SinOnly,
    CosOnly,
}

struct LsSparseRow {
    cols: [u8; 5],
    len: u8,
    mode: LsTrigMode,
    mults: [f64; 5],
    l0: f64,
    l1: f64,
    l2: f64,
    o0: f64,
    o1: f64,
    o2: f64,
}

struct PlSparseRow {
    cols: [u8; 6],
    len: u8,
    mode: PlTrigMode,
    mults: [f64; 6],
    l0: f64,
    l1: f64,
    o0: f64,
    o1: f64,
}

struct Iau2000aSparse {
    ls_rows: Vec<LsSparseRow>,
    pl_rows: Vec<PlSparseRow>,
}

static IAU2000A_SPARSE: OnceLock<Iau2000aSparse> = OnceLock::new();

fn iau2000a_sparse() -> &'static Iau2000aSparse {
    IAU2000A_SPARSE.get_or_init(|| {
        let mut ls_rows = Vec::with_capacity(678);
        for row in 0..678 {
            let [l0, l1, l2] = LUNISOLAR_LONGITUDE_COEFFICIENTS[row];
            let [o0, o1, o2] = LUNISOLAR_OBLIQUITY_COEFFICIENTS[row];
            let need_sin = l0 != 0.0 || l1 != 0.0 || o2 != 0.0;
            let need_cos = l2 != 0.0 || o0 != 0.0 || o1 != 0.0;
            let mode = match (need_sin, need_cos) {
                (true, true) => {
                    if l1 == 0.0 && l2 == 0.0 && o1 == 0.0 && o2 == 0.0 {
                        LsTrigMode::BothSimple
                    } else {
                        LsTrigMode::BothFull
                    }
                }
                (true, false) => {
                    if l1 == 0.0 && o2 == 0.0 {
                        LsTrigMode::SinL0Only
                    } else {
                        LsTrigMode::SinOnly
                    }
                }
                (false, true) => LsTrigMode::CosOnly,
                (false, false) => continue,
            };
            let mut cols = [0u8; 5];
            let mut mults = [0.0f64; 5];
            let mut len = 0usize;
            for (col, &mult) in NALS_T[row].iter().enumerate() {
                if mult != 0 {
                    cols[len] = col as u8;
                    mults[len] = mult as f64;
                    len += 1;
                }
            }
            ls_rows.push(LsSparseRow {
                cols,
                len: len as u8,
                mode,
                mults,
                l0,
                l1,
                l2,
                o0,
                o1,
                o2,
            });
        }

        let mut pl_rows = Vec::with_capacity(687);
        for row in 0..687 {
            let [l0, l1] = NUTATION_COEFFICIENTS_LONGITUDE[row];
            let [o0, o1] = NUTATION_COEFFICIENTS_OBLIQUITY[row];
            let need_sin = l0 != 0.0 || o0 != 0.0;
            let need_cos = l1 != 0.0 || o1 != 0.0;
            let mode = match (need_sin, need_cos) {
                (true, true) => PlTrigMode::Both,
                (true, false) => PlTrigMode::SinOnly,
                (false, true) => PlTrigMode::CosOnly,
                (false, false) => continue,
            };
            let mut cols = [0u8; 6];
            let mut mults = [0.0f64; 6];
            let mut len = 0usize;
            for (col, &mult) in NAPL_T[row].iter().enumerate() {
                if mult != 0 {
                    cols[len] = col as u8;
                    mults[len] = mult as f64;
                    len += 1;
                }
            }
            pl_rows.push(PlSparseRow {
                cols,
                len: len as u8,
                mode,
                mults,
                l0,
                l1,
                o0,
                o1,
            });
        }

        Iau2000aSparse { ls_rows, pl_rows }
    })
}

#[inline(always)]
fn eval_arg_5<const TERM_ORDER: bool>(
    cols: &[u8; 5],
    mults: &[f64; 5],
    len: u8,
    fa8: &[f64; 8],
) -> f64 {
    let mut arg = 0.0_f64;
    if len > 0 {
        let f0 = fa8[usize::from(cols[0]) & 7];
        arg = if TERM_ORDER {
            arg + mults[0] * f0
        } else {
            fma_exact(mults[0], f0, arg)
        };
        if len > 1 {
            let f1 = fa8[usize::from(cols[1]) & 7];
            arg = if TERM_ORDER {
                arg + mults[1] * f1
            } else {
                fma_exact(mults[1], f1, arg)
            };
            if len > 2 {
                let f2 = fa8[usize::from(cols[2]) & 7];
                arg = if TERM_ORDER {
                    arg + mults[2] * f2
                } else {
                    fma_exact(mults[2], f2, arg)
                };
                if len > 3 {
                    let f3 = fa8[usize::from(cols[3]) & 7];
                    arg = if TERM_ORDER {
                        arg + mults[3] * f3
                    } else {
                        fma_exact(mults[3], f3, arg)
                    };
                    if len > 4 {
                        let f4 = fa8[usize::from(cols[4]) & 7];
                        arg = if TERM_ORDER {
                            arg + mults[4] * f4
                        } else {
                            fma_exact(mults[4], f4, arg)
                        };
                    }
                }
            }
        }
    }
    arg
}

#[inline(always)]
fn eval_arg_6<const TERM_ORDER: bool>(
    cols: &[u8; 6],
    mults: &[f64; 6],
    len: u8,
    pa16: &[f64; 16],
) -> f64 {
    let mut arg = 0.0_f64;
    if len > 0 {
        let f0 = pa16[usize::from(cols[0]) & 15];
        arg = if TERM_ORDER {
            arg + mults[0] * f0
        } else {
            fma_exact(mults[0], f0, arg)
        };
        if len > 1 {
            let f1 = pa16[usize::from(cols[1]) & 15];
            arg = if TERM_ORDER {
                arg + mults[1] * f1
            } else {
                fma_exact(mults[1], f1, arg)
            };
            if len > 2 {
                let f2 = pa16[usize::from(cols[2]) & 15];
                arg = if TERM_ORDER {
                    arg + mults[2] * f2
                } else {
                    fma_exact(mults[2], f2, arg)
                };
                if len > 3 {
                    let f3 = pa16[usize::from(cols[3]) & 15];
                    arg = if TERM_ORDER {
                        arg + mults[3] * f3
                    } else {
                        fma_exact(mults[3], f3, arg)
                    };
                    if len > 4 {
                        let f4 = pa16[usize::from(cols[4]) & 15];
                        arg = if TERM_ORDER {
                            arg + mults[4] * f4
                        } else {
                            fma_exact(mults[4], f4, arg)
                        };
                        if len > 5 {
                            let f5 = pa16[usize::from(cols[5]) & 15];
                            arg = if TERM_ORDER {
                                arg + mults[5] * f5
                            } else {
                                fma_exact(mults[5], f5, arg)
                            };
                        }
                    }
                }
            }
        }
    }
    arg
}

/// IAU 2000A series in tenths of a microarcsecond, scaled to radians.
///
/// With `TERM_ORDER`, every term is added to the running angles in turn.
/// Otherwise each argument and coefficient column is a separate dot product
/// accumulated with fused multiply-adds from positive zero, as Skyfield 1.54's
/// `dot` calls evaluate through Reference BLAS `DDOT` and `DGEMV`.
fn iau2000a_series<const TERM_ORDER: bool>(t: f64) -> (f64, f64) {
    // For finite `|t| < 1e50`, every degree-4 fundamental-argument polynomial,
    // planetary argument, linear combination `arg`, and scaled `t` product is
    // strictly finite. Starting every accumulator at `+0.0`, IEEE-754
    // round-to-nearest-even never turns `+0.0` into `-0.0` on adding `±0.0` or
    // cancelling finite terms, so omitting zero multipliers and zero trig terms
    // is bit-identical to the dense summation order.
    if !t.is_finite() || t.abs() >= 1.0e50 {
        return iau2000a_series_dense::<TERM_ORDER>(t);
    }

    let sparse = iau2000a_sparse();
    let fa = skyfield_fundamental_arguments_unchecked(t);
    let fa8 = [fa[0], fa[1], fa[2], fa[3], fa[4], 0.0, 0.0, 0.0];

    let mut dpsi = 0.0_f64;
    let mut deps = 0.0_f64;

    let mut longitude = [0.0; 3];
    let mut obliquity = [0.0; 3];

    for row in &sparse.ls_rows {
        let arg = eval_arg_5::<TERM_ORDER>(&row.cols, &row.mults, row.len, &fa8);

        match row.mode {
            LsTrigMode::BothSimple => {
                let (sarg, carg) = sincos_exact(arg);
                if TERM_ORDER {
                    dpsi += sarg * row.l0;
                    deps += carg * row.o0;
                } else {
                    longitude[0] = fma_exact(sarg, row.l0, longitude[0]);
                    obliquity[0] = fma_exact(carg, row.o0, obliquity[0]);
                }
            }
            LsTrigMode::SinL0Only => {
                let sarg = libm::sin(arg);
                if TERM_ORDER {
                    dpsi += sarg * row.l0;
                } else {
                    longitude[0] = fma_exact(sarg, row.l0, longitude[0]);
                }
            }
            LsTrigMode::BothFull => {
                let (sarg, carg) = sincos_exact(arg);
                if TERM_ORDER {
                    dpsi += sarg * row.l0;
                    dpsi += sarg * row.l1 * t;
                    dpsi += carg * row.l2;
                    deps += carg * row.o0;
                    deps += carg * row.o1 * t;
                    deps += sarg * row.o2;
                } else {
                    longitude[0] = fma_exact(sarg, row.l0, longitude[0]);
                    longitude[1] = fma_exact(sarg, row.l1, longitude[1]);
                    longitude[2] = fma_exact(carg, row.l2, longitude[2]);
                    obliquity[0] = fma_exact(carg, row.o0, obliquity[0]);
                    obliquity[1] = fma_exact(carg, row.o1, obliquity[1]);
                    obliquity[2] = fma_exact(sarg, row.o2, obliquity[2]);
                }
            }
            LsTrigMode::SinOnly => {
                let sarg = libm::sin(arg);
                if TERM_ORDER {
                    dpsi += sarg * row.l0;
                    dpsi += sarg * row.l1 * t;
                    deps += sarg * row.o2;
                } else {
                    longitude[0] = fma_exact(sarg, row.l0, longitude[0]);
                    longitude[1] = fma_exact(sarg, row.l1, longitude[1]);
                    obliquity[2] = fma_exact(sarg, row.o2, obliquity[2]);
                }
            }
            LsTrigMode::CosOnly => {
                let carg = libm::cos(arg);
                if TERM_ORDER {
                    dpsi += carg * row.l2;
                    deps += carg * row.o0;
                    deps += carg * row.o1 * t;
                } else {
                    longitude[2] = fma_exact(carg, row.l2, longitude[2]);
                    obliquity[0] = fma_exact(carg, row.o0, obliquity[0]);
                    obliquity[1] = fma_exact(carg, row.o1, obliquity[1]);
                }
            }
        }
    }

    if !TERM_ORDER {
        dpsi = longitude[0] + longitude[1] * t + longitude[2];
        deps = obliquity[0] + obliquity[1] * t + obliquity[2];
    }

    let planetary_args = planetary_arguments(t);
    let mut pa16 = [0.0_f64; 16];
    pa16[..14].copy_from_slice(&planetary_args);
    let mut longitude = [0.0; 2];
    let mut obliquity = [0.0; 2];

    for row in &sparse.pl_rows {
        let arg = eval_arg_6::<TERM_ORDER>(&row.cols, &row.mults, row.len, &pa16);

        match row.mode {
            PlTrigMode::Both => {
                let (sarg, carg) = sincos_exact(arg);
                if TERM_ORDER {
                    dpsi += sarg * row.l0;
                    dpsi += carg * row.l1;
                    deps += sarg * row.o0;
                    deps += carg * row.o1;
                } else {
                    longitude[0] = fma_exact(sarg, row.l0, longitude[0]);
                    longitude[1] = fma_exact(carg, row.l1, longitude[1]);
                    obliquity[0] = fma_exact(sarg, row.o0, obliquity[0]);
                    obliquity[1] = fma_exact(carg, row.o1, obliquity[1]);
                }
            }
            PlTrigMode::SinOnly => {
                let sarg = libm::sin(arg);
                if TERM_ORDER {
                    dpsi += sarg * row.l0;
                    deps += sarg * row.o0;
                } else {
                    longitude[0] = fma_exact(sarg, row.l0, longitude[0]);
                    obliquity[0] = fma_exact(sarg, row.o0, obliquity[0]);
                }
            }
            PlTrigMode::CosOnly => {
                let carg = libm::cos(arg);
                if TERM_ORDER {
                    dpsi += carg * row.l1;
                    deps += carg * row.o1;
                } else {
                    longitude[1] = fma_exact(carg, row.l1, longitude[1]);
                    obliquity[1] = fma_exact(carg, row.o1, obliquity[1]);
                }
            }
        }
    }

    if !TERM_ORDER {
        dpsi += longitude[0];
        dpsi += longitude[1];
        deps += obliquity[0];
        deps += obliquity[1];
    }
    (dpsi * TENTH_USEC_2_RAD, deps * TENTH_USEC_2_RAD)
}

fn iau2000a_series_dense<const TERM_ORDER: bool>(t: f64) -> (f64, f64) {
    let fundamental_args = skyfield_fundamental_arguments_unchecked(t);

    let mut dpsi = 0.0_f64;
    let mut deps = 0.0_f64;

    let mut longitude = [0.0; 3];
    let mut obliquity = [0.0; 3];

    for row in 0..678 {
        let mut arg = 0.0_f64;
        for i in 0..5 {
            let multiple = NALS_T[row][i] as f64;
            arg = if TERM_ORDER {
                arg + multiple * fundamental_args[i]
            } else {
                libm::fma(multiple, fundamental_args[i], arg)
            };
        }

        let sarg = libm::sin(arg);
        let carg = libm::cos(arg);

        let [l0, l1, l2] = LUNISOLAR_LONGITUDE_COEFFICIENTS[row];
        let [o0, o1, o2] = LUNISOLAR_OBLIQUITY_COEFFICIENTS[row];
        if TERM_ORDER {
            dpsi += sarg * l0;
            dpsi += sarg * l1 * t;
            dpsi += carg * l2;
            deps += carg * o0;
            deps += carg * o1 * t;
            deps += sarg * o2;
        } else {
            longitude[0] = libm::fma(sarg, l0, longitude[0]);
            longitude[1] = libm::fma(sarg, l1, longitude[1]);
            longitude[2] = libm::fma(carg, l2, longitude[2]);
            obliquity[0] = libm::fma(carg, o0, obliquity[0]);
            obliquity[1] = libm::fma(carg, o1, obliquity[1]);
            obliquity[2] = libm::fma(sarg, o2, obliquity[2]);
        }
    }

    if !TERM_ORDER {
        dpsi = longitude[0] + longitude[1] * t + longitude[2];
        deps = obliquity[0] + obliquity[1] * t + obliquity[2];
    }

    let planetary_args = planetary_arguments(t);

    let mut longitude = [0.0; 2];
    let mut obliquity = [0.0; 2];

    for row in 0..687 {
        let mut arg = 0.0_f64;
        for i in 0..14 {
            let multiple = NAPL_T[row][i] as f64;
            arg = if TERM_ORDER {
                arg + multiple * planetary_args[i]
            } else {
                libm::fma(multiple, planetary_args[i], arg)
            };
        }

        let sarg = libm::sin(arg);
        let carg = libm::cos(arg);

        let [l0, l1] = NUTATION_COEFFICIENTS_LONGITUDE[row];
        let [o0, o1] = NUTATION_COEFFICIENTS_OBLIQUITY[row];
        if TERM_ORDER {
            dpsi += sarg * l0;
            dpsi += carg * l1;
            deps += sarg * o0;
            deps += carg * o1;
        } else {
            longitude[0] = libm::fma(sarg, l0, longitude[0]);
            longitude[1] = libm::fma(carg, l1, longitude[1]);
            obliquity[0] = libm::fma(sarg, o0, obliquity[0]);
            obliquity[1] = libm::fma(carg, o1, obliquity[1]);
        }
    }

    if !TERM_ORDER {
        dpsi += longitude[0];
        dpsi += longitude[1];
        deps += obliquity[0];
        deps += obliquity[1];
    }
    (dpsi * TENTH_USEC_2_RAD, deps * TENTH_USEC_2_RAD)
}

fn planetary_arguments(t: f64) -> [f64; 14] {
    let mut args = std::array::from_fn(|i| ANOMALY_CONSTANT[i] + ANOMALY_COEFFICIENT[i] * t);
    args[13] *= t;
    args
}

// ---------------------------------------------------------------------------
// Mean obliquity
// ---------------------------------------------------------------------------

/// Mean obliquity of the ecliptic in radians for the given TDB Julian date.
pub fn skyfield_mean_obliquity_radians(jd_tdb: f64) -> Result<f64, NutationError> {
    validate::finite(jd_tdb, "jd_tdb").map_err(non_finite)?;
    let value = skyfield_mean_obliquity_radians_unchecked(jd_tdb);
    validate::finite(value, "mean_obliquity_radians").map_err(non_finite)?;
    Ok(value)
}

pub(crate) fn skyfield_mean_obliquity_radians_unchecked(jd_tdb: f64) -> f64 {
    mean_obliquity_at_centuries((jd_tdb - J2000_JD) / DAYS_PER_JULIAN_CENTURY)
}

pub(crate) fn mean_obliquity_at_centuries(t: f64) -> f64 {
    let epsilon = ((((-0.0000000434 * t - 0.000000576) * t + 0.00200340) * t - 0.0001831) * t
        - 46.836769)
        * t
        + 84381.406;
    epsilon * ARCSEC_TO_RAD
}

// ---------------------------------------------------------------------------
// Nutation matrix
// ---------------------------------------------------------------------------

/// Build the 3x3 nutation rotation matrix from mean obliquity, true obliquity,
/// and the nutation in longitude (psi).
pub fn build_skyfield_nutation_matrix(
    mean_obliquity_radians: f64,
    true_obliquity_radians: f64,
    psi_radians: f64,
) -> Result<Mat3, NutationError> {
    validate::finite(mean_obliquity_radians, "mean_obliquity_radians").map_err(non_finite)?;
    validate::finite(true_obliquity_radians, "true_obliquity_radians").map_err(non_finite)?;
    validate::finite(psi_radians, "psi_radians").map_err(non_finite)?;
    validate_mat3(
        "nutation_matrix",
        build_skyfield_nutation_matrix_unchecked(
            mean_obliquity_radians,
            true_obliquity_radians,
            psi_radians,
        ),
    )
}

pub(crate) fn build_skyfield_nutation_matrix_unchecked(
    mean_obliquity_radians: f64,
    true_obliquity_radians: f64,
    psi_radians: f64,
) -> Mat3 {
    let (sobm, cobm) = sincos_exact(mean_obliquity_radians);
    let (sobt, cobt) = sincos_exact(true_obliquity_radians);
    let (spsi, cpsi) = sincos_exact(psi_radians);

    [
        [cpsi, -spsi * cobm, -spsi * sobm],
        [
            spsi * cobt,
            cpsi * cobm * cobt + sobm * sobt,
            cpsi * sobm * cobt - cobm * sobt,
        ],
        [
            spsi * sobt,
            cpsi * cobm * sobt - sobm * cobt,
            cpsi * sobm * sobt + cobm * cobt,
        ],
    ]
}

fn validate_mat3(field: &'static str, mat: Mat3) -> Result<Mat3, NutationError> {
    if mat.iter().flatten().all(|value| value.is_finite()) {
        Ok(mat)
    } else {
        Err(invalid_input(field, "components must be finite"))
    }
}

// ---------------------------------------------------------------------------
// Equation of the equinoxes -- complementary terms
// ---------------------------------------------------------------------------

/// Complementary terms of the equation of the equinoxes, in radians.
///
/// `jd_tt` is the Julian date on the TT time scale.
pub fn skyfield_equation_of_the_equinoxes_complimentary_terms(
    jd_tt: f64,
) -> Result<f64, NutationError> {
    validate::finite(jd_tt, "jd_tt").map_err(non_finite)?;
    let value = skyfield_equation_of_the_equinoxes_complimentary_terms_unchecked(jd_tt);
    validate::finite(value, "equation_of_the_equinoxes_terms").map_err(non_finite)?;
    Ok(value)
}

pub(crate) fn skyfield_equation_of_the_equinoxes_complimentary_terms_unchecked(jd_tt: f64) -> f64 {
    equinox_complementary_terms::<false>(jd_tt)
}

pub(super) fn orbit_fit_equinox_complementary_terms(jd_tt: f64) -> f64 {
    equinox_complementary_terms::<true>(jd_tt)
}

fn equinox_complementary_terms<const TERM_ORDER: bool>(jd_tt: f64) -> f64 {
    const KE1: [i32; 14] = [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0];

    #[rustfmt::skip]
    const KE0_T: [[i32; 14]; 33] = [
        [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 2, -2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 2, -2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 2, -2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 2, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 2, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 2, -2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 2, -2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 4, -4, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 1, -1, 1, 0, -8, 12, 0, 0, 0, 0, 0, 0],
        [0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 2, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 2, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 2, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 2, -2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, -2, 2, -3, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, -2, 2, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 8, -13, 0, 0, 0, 0, 0, -1],
        [0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [2, 0, -2, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, -2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 2, -2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, -2, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 4, -2, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 2, -2, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, -2, 0, -3, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, -2, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ];

    #[rustfmt::skip]
    const SE0_T_0: [f64; 33] = [
        0.00264096, 0.00006352, 0.00001175, 0.00001121, -0.00000455, 0.00000202,
        0.00000198, -0.00000172, -0.00000141, -0.00000126, -0.00000063, -0.00000063,
        0.00000046, 0.00000045, 0.00000036, -0.00000024, 0.00000032, 0.00000028,
        0.00000027, 0.00000026, -0.00000021, 0.00000019, 0.00000018, -0.00000010,
        0.00000015, -0.00000014, 0.00000014, -0.00000014, 0.00000014, 0.00000013,
        -0.00000011, 0.00000011, 0.00000011,
    ];

    #[rustfmt::skip]
    const SE0_T_1: [f64; 33] = [
        -0.00000039, -0.00000002, 0.00000001, 0.00000001, 0.0, 0.0,
        0.0, 0.0, -0.00000001, -0.00000001, 0.0, 0.0,
        0.0, 0.0, 0.0, -0.00000012, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.00000005,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0,
    ];

    const SE1_0: f64 = -0.00000087;

    let t = (jd_tt - J2000_JD) / DAYS_PER_JULIAN_CENTURY;

    // Fundamental arguments of the complementary terms.
    let mut fa = [0.0_f64; 14];

    fa[0] = (485868.249036
        + (715923.2178 + (31.8792 + (0.051635 + (-0.00024470) * t) * t) * t) * t)
        * ARCSEC_TO_RAD
        + positive_fmod(1325.0 * t, 1.0) * TAU;

    fa[1] = (1287104.793048
        + (1292581.0481 + (-0.5532 + (0.000136 + (-0.00001149) * t) * t) * t) * t)
        * ARCSEC_TO_RAD
        + positive_fmod(99.0 * t, 1.0) * TAU;

    fa[2] = (335779.526232
        + (295262.8478 + (-12.7512 + (-0.001037 + (0.00000417) * t) * t) * t) * t)
        * ARCSEC_TO_RAD
        + positive_fmod(1342.0 * t, 1.0) * TAU;

    fa[3] = (1072260.703692
        + (1105601.2090 + (-6.3706 + (0.006593 + (-0.00003169) * t) * t) * t) * t)
        * ARCSEC_TO_RAD
        + positive_fmod(1236.0 * t, 1.0) * TAU;

    fa[4] = (450160.398036
        + (-482890.5431 + (7.4722 + (0.007702 + (-0.00005939) * t) * t) * t) * t)
        * ARCSEC_TO_RAD
        + positive_fmod(-5.0 * t, 1.0) * TAU;

    fa[5] = 4.402608842 + 2608.7903141574 * t;
    fa[6] = 3.176146697 + 1021.3285546211 * t;
    fa[7] = 1.753470314 + 628.3075849991 * t;
    fa[8] = 6.203480913 + 334.0612426700 * t;
    fa[9] = 0.599546497 + 52.9690962641 * t;
    fa[10] = 0.874016757 + 21.3299104960 * t;
    fa[11] = 5.481293872 + 7.4781598567 * t;
    fa[12] = 5.311886287 + 3.8133035638 * t;
    fa[13] = (0.024381750 + 0.00000538691 * t) * t;

    for angle in &mut fa {
        *angle = positive_fmod(*angle, TAU);
    }

    let finite_fast = t.is_finite() && t.abs() < 1.0e50;
    // Single t-dependent term (KE1 has a single nonzero entry at index 4).
    let a = if finite_fast {
        if TERM_ORDER {
            0.0_f64 + 1.0_f64 * fa[4]
        } else {
            fma_exact(1.0_f64, fa[4], 0.0_f64)
        }
    } else {
        let mut acc = 0.0_f64;
        for i in 0..14 {
            acc = if TERM_ORDER {
                acc + KE1[i] as f64 * fa[i]
            } else {
                fma_exact(KE1[i] as f64, fa[i], acc)
            };
        }
        acc
    };
    if TERM_ORDER {
        let mut terms = SE1_0 * libm::sin(a) * t;
        for row in 0..33 {
            let mut arg = 0.0_f64;
            for i in 0..14 {
                let k = KE0_T[row][i];
                if k != 0 || !finite_fast {
                    arg += k as f64 * fa[i];
                }
            }
            let c1 = SE0_T_1[row];
            if c1 != 0.0 || !finite_fast {
                let (s, c) = sincos_exact(arg);
                terms += SE0_T_0[row] * s;
                terms += c1 * c;
            } else {
                terms += SE0_T_0[row] * libm::sin(arg);
            }
        }
        return terms * ARCSEC_TO_RAD;
    }
    let (sa, ca) = sincos_exact(a);
    let c_terms = (SE1_0 * sa + 0.0 * ca) * t;

    let mut sine_terms = 0.0;
    let mut cosine_terms = 0.0;
    // Constant terms (33 rows)
    for row in 0..33 {
        let mut arg = 0.0_f64;
        for i in 0..14 {
            let k = KE0_T[row][i];
            if k != 0 || !finite_fast {
                arg = fma_exact(k as f64, fa[i], arg);
            }
        }
        let c1 = SE0_T_1[row];
        if c1 != 0.0 || !finite_fast {
            let (s, c) = sincos_exact(arg);
            sine_terms = fma_exact(SE0_T_0[row], s, sine_terms);
            cosine_terms = fma_exact(c1, c, cosine_terms);
        } else {
            sine_terms = fma_exact(SE0_T_0[row], libm::sin(arg), sine_terms);
        }
    }

    (c_terms + sine_terms + cosine_terms) * ARCSEC_TO_RAD
}

#[cfg(test)]
mod tests {
    use super::{
        iau2000a_series, iau2000a_series_dense, skyfield_fundamental_arguments,
        skyfield_iau2000a_radians, skyfield_mean_obliquity_radians, NutationError,
    };

    #[test]
    fn sparse_iau2000a_matches_dense_bits() {
        for &t in &[
            -2.5,
            -1.0,
            -0.25,
            -0.0,
            0.0,
            1.0e-12,
            0.242_198_781_25,
            0.5,
            1.234_567_89,
            10.0,
            1.0e78,
            1.0e80,
        ] {
            let (got_psi, got_eps) = iau2000a_series::<false>(t);
            let (want_psi, want_eps) = iau2000a_series_dense::<false>(t);
            if want_psi.is_nan() {
                assert!(got_psi.is_nan(), "false psi t={t}");
            } else {
                assert_eq!(got_psi.to_bits(), want_psi.to_bits(), "false psi t={t}");
            }
            if want_eps.is_nan() {
                assert!(got_eps.is_nan(), "false eps t={t}");
            } else {
                assert_eq!(got_eps.to_bits(), want_eps.to_bits(), "false eps t={t}");
            }

            let (got_psi, got_eps) = iau2000a_series::<true>(t);
            let (want_psi, want_eps) = iau2000a_series_dense::<true>(t);
            if want_psi.is_nan() {
                assert!(got_psi.is_nan(), "true psi t={t}");
            } else {
                assert_eq!(got_psi.to_bits(), want_psi.to_bits(), "true psi t={t}");
            }
            if want_eps.is_nan() {
                assert!(got_eps.is_nan(), "true eps t={t}");
            } else {
                assert_eq!(got_eps.to_bits(), want_eps.to_bits(), "true eps t={t}");
            }
        }
    }

    #[test]
    fn public_nutation_helpers_reject_non_finite_times() {
        assert_eq!(
            skyfield_fundamental_arguments(f64::NAN),
            Err(NutationError::InvalidInput {
                field: "t",
                reason: "must be finite"
            })
        );
        assert_eq!(
            skyfield_iau2000a_radians(f64::INFINITY),
            Err(NutationError::InvalidInput {
                field: "jd_tt",
                reason: "must be finite"
            })
        );
        assert_eq!(
            skyfield_mean_obliquity_radians(f64::NEG_INFINITY),
            Err(NutationError::InvalidInput {
                field: "jd_tdb",
                reason: "must be finite"
            })
        );
    }
}
