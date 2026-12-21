//! Lambert two-point boundary-value orbit solver.
//!
//! Given two geocentric position vectors `(r1, r2)` in kilometers, a transfer
//! time `dtsec` in seconds, a transfer sense (`Short` or `Long`), a
//! multi-revolution energy branch (`Low` or `High`), and a non-negative
//! revolution count `nrev`, solves for the endpoint velocity vectors `(v1, v2)`
//! in kilometers per second using the EGM96 / JGM-3 geocentric gravitational
//! parameter (`398_600.441_5` km^3/s^2).
//!
//! ## Algorithm and references
//!
//! Every transfer is solved by the universal Lambert formulation
//! (E. R. Lancaster and R. C. Blanchard, *A Unified Form of Lambert's Theorem*,
//! 1969; R. H. Gooding, *A Procedure for the Solution of Lambert's Orbital
//! Boundary-Value Problem*, 1990; R. H. Battin, *An Introduction to the
//! Mathematics and Methods of Astrodynamics*, 1999; D. Izzo, *Revisiting
//! Lambert's Problem*, 2015, universal time-of-flight equation, derivatives,
//! and radial / tangential velocity reconstruction) with compensated
//! transfer-plane cross products, an analytic near-parabolic power series
//! across `x = 1`, safeguarded Halley / bisection root finding, and
//! cancellation-free radial / tangential velocity reconstruction.

use crate::astro::iod::{
    all_finite3, check_input_range, flush_tiny_components, two_sum, v3_cross, v3_dot, v3_lincomb2,
    v3_norm, RangeViolation, SAME_DIRECTION_RAD,
};
use core::f64::consts::PI;

/// EGM96 / JGM-3 geocentric gravitational parameter in km^3/s^2
/// (`3.986004415e14` m^3/s^2).
const EGM96_EARTH_GM_KM3_S2: f64 = 398_600.441_5;

/// Direction of motion for the Lambert transfer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DirectionOfMotion {
    /// Short-way transfer (transfer angle < 180 degrees).
    Short,
    /// Long-way transfer (transfer angle > 180 degrees).
    Long,
}

/// Direction of energy for the Lambert transfer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DirectionOfEnergy {
    /// Low-energy branch (smaller semi-major axis / shorter orbital period on
    /// multi-revolution transfers).
    Low,
    /// High-energy branch (larger semi-major axis / longer orbital period on
    /// multi-revolution transfers).
    High,
}

/// Error returned when the Lambert solver cannot produce a valid transfer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum LambertError {
    /// The Lambert iteration did not reach the convergence tolerance, or no
    /// transfer exists for the requested revolution count and time of flight.
    #[error("Lambert solver did not converge")]
    NoConvergence,
    /// A supplied position vector has (near) zero magnitude.
    #[error("position vector has near-zero magnitude")]
    ZeroVector,
    /// The time of flight is not strictly positive (or not finite).
    #[error("time of flight must be strictly positive")]
    NonPositiveTimeOfFlight,
    /// The revolution count is negative or the collinear endpoints do not
    /// define a transfer plane, including with `v1` for a 180-degree transfer.
    #[error("transfer-plane geometry is degenerate or the revolution count is negative")]
    DegenerateGeometry,
    /// An intermediate or output value was not finite (NaN or infinity).
    #[error("non-finite value encountered")]
    NonFiniteValue,
}

/// Analytic near-parabolic auxiliary series `g(u)` and its first two
/// derivatives for `|u| < 1`, where:
///
/// - `u > 0`: `g(u) = (2 asin(sqrt(u)) - sin(2 asin(sqrt(u)))) / u^(3/2)`
/// - `u < 0`: `g(u) = (sinh(2 asinh(sqrt(-u))) - 2 asinh(sqrt(-u))) / (-u)^(3/2)`
///
/// From `d/ds [2 asin(s) - 2 s sqrt(1 - s^2)] = 4 s^2 / sqrt(1 - s^2)`
/// (E. R. Lancaster and R. C. Blanchard, *A Unified Form of Lambert's Theorem*,
/// 1969; R. H. Battin, *An Introduction to the Mathematics and Methods of
/// Astrodynamics*, 1999, near-parabolic time-of-flight series):
///
/// `g(u) = 4 * sum_{n=0}^inf [c_n / (2n + 3)] * u^n`,
/// where `c_0 = 1` and `c_{n+1} = c_n * (2n + 1) / (2n + 2)`.
fn parabolic_series_g(u: f64) -> (f64, f64, f64) {
    let mut c = 1.0_f64;
    let mut u_pow_m2 = 1.0_f64; // u^(n-2) for n >= 2
    let mut u_pow_m1 = 1.0_f64; // u^(n-1) for n >= 1
    let mut g = 4.0 / 3.0;
    let mut dg = 0.0;
    let mut d2g = 0.0;

    for n in 1usize..=24 {
        let nf = n as f64;
        c *= (2.0 * nf - 1.0) / (2.0 * nf);
        let coeff = 4.0 * c / (2.0 * nf + 3.0);
        if n >= 2 {
            d2g += nf * (nf - 1.0) * coeff * u_pow_m2;
            u_pow_m2 *= u;
        }
        let term_dg = nf * coeff * u_pow_m1;
        dg += term_dg;
        u_pow_m1 *= u;
        let term_g = coeff * u_pow_m1;
        g += term_g;
        if term_g.abs() <= f64::EPSILON * g.abs()
            && term_dg.abs() <= f64::EPSILON * (1.0 + dg.abs())
        {
            break;
        }
    }
    (g, dg, d2g)
}

/// Cancellation-free evaluation of `(g(z) - lam^3 g(lam^2 z), g'(z) - lam^5 g'(lam^2 z),
/// g''(z) - lam^7 g''(lam^2 z))` across `|z| < 0.02`, including `lam -> 1` (small transfer
/// angles) where direct subtraction would cancel `1 - lam^3`.
fn parabolic_series_comb(z: f64, lam: f64, one_minus_lam2: f64) -> (f64, f64, f64) {
    let lam2 = lam * lam;
    let lam3 = lam2 * lam;
    let lam5 = lam3 * lam2;
    let lam7 = lam5 * lam2;
    if lam <= 0.5 {
        let (gz, dgz, d2gz) = parabolic_series_g(z);
        let (glz, dglz, d2glz) = parabolic_series_g(lam2 * z);
        return (gz - lam3 * glz, dgz - lam5 * dglz, d2gz - lam7 * d2glz);
    }

    // For lam close to 1, factor out (1 - lam^(2k+p)) using exact one_minus_lam2 = 1 - lam^2:
    //   1 - lam^3 = one_minus_lam2 * (1 + lam + lam^2) / (1 + lam)
    //   1 - lam^(2n + 3) = (1 - lam^3) + lam^3 * (1 - lam^(2n))
    let one_minus_lam3 = one_minus_lam2 * (1.0 + lam + lam2) / (1.0 + lam);
    let mut c = 1.0_f64;
    let mut z_pow_m2 = 1.0_f64;
    let mut z_pow_m1 = 1.0_f64;
    // geom_sum = 1 + lam^2 + ... + lam^(2(n-1)) so 1 - lam^(2n) = one_minus_lam2 * geom_sum
    let mut lam2_pow = 1.0_f64;
    let mut geom_sum = 0.0_f64;

    let mut val = (4.0 / 3.0) * one_minus_lam3;
    let mut d1 = 0.0_f64;
    let mut d2 = 0.0_f64;

    for n in 1usize..=24 {
        let nf = n as f64;
        c *= (2.0 * nf - 1.0) / (2.0 * nf);
        let coeff = 4.0 * c / (2.0 * nf + 3.0);
        geom_sum += lam2_pow;
        lam2_pow *= lam2;
        // 1 - lam^(2n + 3) = one_minus_lam3 + lam^3 * one_minus_lam2 * geom_sum
        let f_g = one_minus_lam3 + lam3 * one_minus_lam2 * geom_sum;

        if n >= 2 {
            d2 += nf * (nf - 1.0) * coeff * f_g * z_pow_m2;
            z_pow_m2 *= z;
        }
        let term_d1 = nf * coeff * f_g * z_pow_m1;
        d1 += term_d1;
        z_pow_m1 *= z;
        let term_g = coeff * f_g * z_pow_m1;
        val += term_g;
        if term_g.abs() <= f64::EPSILON * val.abs()
            && term_d1.abs() <= f64::EPSILON * (1.0 + d1.abs())
        {
            break;
        }
    }
    (val, d1, d2)
}

/// Evaluate dimensionless Lancaster–Blanchard / Izzo time of flight `T(x)` and
/// its first two derivatives `(T, dT/dx, d^2T/dx^2)` (D. Izzo, *Revisiting
/// Lambert's Problem*, 2015, dimensionless time-of-flight equation and its
/// first two derivatives).
///
/// Uses the exact power series [`parabolic_series_comb`] for `|1 - x^2| < 0.02`
/// when `nrev == 0`, eliminating both the removable singularity at `x = 1` and
/// small-angle cancellation as `lam -> 1`.
fn izzo_tof_and_derivs(x: f64, lam: f64, one_minus_lam2: f64, nrev: u32) -> (f64, f64, f64) {
    let lam2 = lam * lam;
    let lam3 = lam2 * lam;
    let one_minus_x2 = (1.0 - x) * (1.0 + x);

    if nrev == 0 && one_minus_x2.abs() < 0.02 {
        let (comb, d_comb, d2_comb) = parabolic_series_comb(one_minus_x2, lam, one_minus_lam2);
        let t = 0.5 * comb;
        let dt = -x * d_comb;
        let d2t = -d_comb + 2.0 * x * x * d2_comb;
        return (t, dt, d2t);
    }

    let y = libm::sqrt(one_minus_lam2 + lam2 * x * x);
    let t = if x < 1.0 {
        let sqrt_z = libm::sqrt(one_minus_x2);
        let alpha_minus_beta_half = if x >= 0.0 && lam > 0.0 {
            // sin(alpha/2 - beta/2) = sqrt_z * (y - lam*x) = sqrt_z * (1 - lam^2) / (y + lam*x),
            // cos(alpha/2 - beta/2) = x*y + lam*(1 - x^2),
            // avoiding cancellation as lam -> 1 and asin(1) amplification near x -> 0, lam -> 0.
            let y_minus_lam_x = one_minus_lam2 / (y + lam * x);
            libm::atan2(sqrt_z * y_minus_lam_x, x * y + lam * one_minus_x2)
        } else if lam > 0.0 {
            // x < 0, lam > 0:
            //   alpha/2 = pi/2 + atan2(-x, sqrt_z),
            //   beta/2  = pi/2 - atan2(y, lam*sqrt_z),
            // cancelling pi/2 analytically and avoiding 1 - x^2 loss near x = 0
            // and asin(1) amplification as lam -> 1.
            libm::atan2(-x, sqrt_z) + libm::atan2(y, lam * sqrt_z)
        } else if x > 0.5 {
            // lam <= 0, x > 0.5: both angles are positive and small as x -> 1^-,
            // avoiding PI - PI cancellation.
            libm::atan2(sqrt_z, x) + libm::atan2(lam.abs() * sqrt_z, y)
        } else {
            // lam <= 0, x <= 0.5:
            //   alpha/2 = pi/2 - atan2(x, sqrt_z),
            //   -beta/2 = pi/2 - atan2(y, |lam|*sqrt_z),
            // avoiding 1 - x^2 loss near x = 0 and asin(-1) amplification as lam -> -1.
            PI - (libm::atan2(x, sqrt_z) + libm::atan2(y, lam.abs() * sqrt_z))
        };
        let x_minus_lam_y = if lam * x > 0.0 {
            one_minus_lam2 * ((1.0 + lam2) * x * x - lam2) / (x + lam * y)
        } else {
            x - lam * y
        };
        (alpha_minus_beta_half + PI * f64::from(nrev)) / (one_minus_x2 * sqrt_z)
            - x_minus_lam_y / one_minus_x2
    } else {
        let x2_minus_1 = (x - 1.0) * (x + 1.0);
        let sqrt_z = libm::sqrt(x2_minus_1);
        let alpha_minus_beta_half = if lam > 0.0 {
            // acosh(x) - asinh(lam*sqrt_z) = asinh(sqrt_z * (y - lam*x))
            // with y - lam*x = (1 - lam^2) / (y + lam*x).
            let y_minus_lam_x = one_minus_lam2 / (y + lam * x);
            libm::asinh(sqrt_z * y_minus_lam_x)
        } else {
            libm::acosh(x) - libm::asinh(lam * sqrt_z)
        };
        let x_minus_lam_y = if lam > 0.0 {
            one_minus_lam2 * ((1.0 + lam2) * x * x - lam2) / (x + lam * y)
        } else {
            x - lam * y
        };
        x_minus_lam_y / x2_minus_1 - alpha_minus_beta_half / (x2_minus_1 * sqrt_z)
    };

    // First and second derivatives of dimensionless time of flight (D. Izzo,
    // Revisiting Lambert's Problem, 2015). When lam * x > 0,
    // -2 + 2 * lam^3 * x / y = -2 * (1 - lam^2) * (1 / (y + lam * x) + lam * x) / y
    // avoids cancellation as lam -> 1.
    let minus_two_plus_lam = if lam * x > 0.0 {
        -2.0 * one_minus_lam2 * (1.0 / (y + lam * x) + lam * x) / y
    } else {
        -2.0 + 2.0 * lam3 * x / y
    };
    let dt = (3.0 * t * x + minus_two_plus_lam) / one_minus_x2;
    let d2t = (3.0 * t + 5.0 * x * dt + 2.0 * one_minus_lam2 * lam3 / (y * y * y)) / one_minus_x2;
    (t, dt, d2t)
}

/// Evaluate `T` parameterized by `u = 1 + x > 0` for deep elliptic orbits near
/// `x -> -1^+` where `1 + x` would lose precision in `x` directly.
fn izzo_tof_near_minus_one(u: f64, lam: f64, one_minus_lam2: f64, nrev: u32) -> (f64, f64, f64) {
    let x = u - 1.0;
    let one_minus_x2 = u * (2.0 - u);
    let sqrt_z = libm::sqrt(one_minus_x2);
    let lam2 = lam * lam;
    let lam3 = lam2 * lam;
    let y = libm::sqrt(one_minus_lam2 + lam2 * x * x);
    let alpha_half = libm::atan2(sqrt_z, x);
    let beta_half = libm::atan2(lam * sqrt_z, y);
    let x_minus_lam_y = if lam < 0.0 {
        one_minus_lam2 * ((1.0 + lam2) * x * x - lam2) / (x + lam * y)
    } else {
        x - lam * y
    };
    let t = (alpha_half - beta_half + PI * f64::from(nrev)) / (one_minus_x2 * sqrt_z)
        - x_minus_lam_y / one_minus_x2;
    let minus_two_plus_lam = if lam * x > 0.0 {
        -2.0 * one_minus_lam2 * (1.0 / (y + lam * x) + lam * x) / y
    } else {
        -2.0 + 2.0 * lam3 * x / y
    };
    let dt = (3.0 * t * x + minus_two_plus_lam) / one_minus_x2;
    let d2t = (3.0 * t + 5.0 * x * dt + 2.0 * one_minus_lam2 * lam3 / (y * y * y)) / one_minus_x2;
    (t, dt, d2t)
}

/// Evaluate `T` parameterized by `w = 1 - x > 0` for high-energy multi-rev
/// orbits near `x -> +1^-` where `1 - x` would lose precision in `x` directly.
fn izzo_tof_near_plus_one(w: f64, lam: f64, one_minus_lam2: f64, nrev: u32) -> (f64, f64, f64) {
    let x = 1.0 - w;
    let one_minus_x2 = w * (2.0 - w);
    let sqrt_z = libm::sqrt(one_minus_x2);
    let lam2 = lam * lam;
    let lam3 = lam2 * lam;
    let y = libm::sqrt(one_minus_lam2 + lam2 * x * x);
    let alpha_minus_beta_half = if lam > 0.0 {
        let y_minus_lam_x = one_minus_lam2 / (y + lam * x);
        libm::atan2(sqrt_z * y_minus_lam_x, x * y + lam * one_minus_x2)
    } else {
        libm::atan2(sqrt_z, x) + libm::atan2(lam.abs() * sqrt_z, y)
    };
    let x_minus_lam_y = if lam > 0.0 {
        one_minus_lam2 * ((1.0 + lam2) * x * x - lam2) / (x + lam * y)
    } else {
        x - lam * y
    };
    let t = (alpha_minus_beta_half + PI * f64::from(nrev)) / (one_minus_x2 * sqrt_z)
        - x_minus_lam_y / one_minus_x2;
    let minus_two_plus_lam = if lam * x > 0.0 {
        -2.0 * one_minus_lam2 * (1.0 / (y + lam * x) + lam * x) / y
    } else {
        -2.0 + 2.0 * lam3 * x / y
    };
    let dt_dx = (3.0 * t * x + minus_two_plus_lam) / one_minus_x2;
    let d2t_dx2 =
        (3.0 * t + 5.0 * x * dt_dx + 2.0 * one_minus_lam2 * lam3 / (y * y * y)) / one_minus_x2;
    // Since x = 1 - w, dT/dw = -dT/dx and d^2T/dw^2 = d^2T/dx^2.
    (t, -dt_dx, d2t_dx2)
}

/// Safeguarded Halley / bisection root solver on a monotonic interval `[lo, hi]`.
/// `increasing` indicates whether `f(x)` increases with `x`.
fn solve_monotone_halley(
    mut lo: f64,
    mut hi: f64,
    mut x: f64,
    target: f64,
    increasing: bool,
    abs_tol: f64,
    eval: impl Fn(f64) -> (f64, f64, f64),
) -> Option<f64> {
    if !(lo <= hi && lo.is_finite() && hi.is_finite()) {
        return None;
    }
    if !(x > lo && x < hi) {
        x = 0.5 * (lo + hi);
    }
    let mut prev_err = f64::INFINITY;
    let mut best_x = x;
    let mut best_err = f64::INFINITY;
    for _ in 0..128 {
        let (val, d1, d2) = eval(x);
        if !val.is_finite() {
            x = 0.5 * (lo + hi);
            if x == lo || x == hi {
                return None;
            }
            continue;
        }
        let f = val - target;
        let err = f.abs();
        if err < best_err {
            best_err = err;
            best_x = x;
        }
        if f == 0.0 {
            return Some(x);
        }
        let go_right = if increasing { f < 0.0 } else { f > 0.0 };
        if go_right {
            lo = x;
        } else {
            hi = x;
        }
        let width = hi - lo;
        let tol = abs_tol.max(2.0 * f64::EPSILON * x.abs());
        if width <= tol {
            // Take one final safeguarded Newton polish and keep the smaller residual.
            if d1.is_finite() && d1 != 0.0 {
                let cand = (x - f / d1).clamp(lo, hi);
                let (vc, _, _) = eval(cand);
                if vc.is_finite() && (vc - target).abs() < best_err {
                    return Some(cand);
                }
            }
            return Some(best_x);
        }

        // Halley's method with Newton fallback and strict bracket safeguard.
        let mut next = f64::NAN;
        if d1.is_finite() && d1 != 0.0 {
            if d2.is_finite() {
                let denom = d1 * d1 - 0.5 * f * d2;
                if denom.is_finite() && denom != 0.0 {
                    next = x - (f * d1) / denom;
                }
            }
            if !(next > lo && next < hi) {
                next = x - f / d1;
            }
        }
        if next > lo && next < hi && err < prev_err * 0.99 {
            x = next;
        } else {
            x = 0.5 * (lo + hi);
            if x == lo || x == hi {
                return Some(best_x);
            }
        }
        prev_err = err;
    }
    Some(best_x)
}

/// Find the unique minimum-time point `x_min in (-1, 1)` where `dT/dx = 0`
/// for `nrev >= 1` (D. Izzo, *Revisiting Lambert's Problem*, 2015,
/// multi-revolution minimum-time root).
fn find_multirev_tmin(lam: f64, one_minus_lam2: f64, nrev: u32) -> Option<(f64, f64)> {
    // At x = 0, dT/dx = -2 < 0, and as x -> 1^-, dT/dx -> +inf, so the unique
    // minimum always lies in (0, 1).
    let mut lo = 0.0_f64;
    let mut hi = 0.5_f64;
    while hi < 1.0 {
        let (_, dt, _) = izzo_tof_and_derivs(hi, lam, one_minus_lam2, nrev);
        if dt >= 0.0 && dt.is_finite() {
            break;
        }
        lo = hi;
        hi = 1.0 - 0.5 * (1.0 - hi);
        if hi == 1.0 {
            return None;
        }
    }

    let mut x = 0.5 * (lo + hi);
    for _ in 0..128 {
        let (t, dt, d2t) = izzo_tof_and_derivs(x, lam, one_minus_lam2, nrev);
        if !dt.is_finite() {
            x = 0.5 * (lo + hi);
            if x == lo || x == hi {
                return None;
            }
            continue;
        }
        if dt == 0.0 {
            return Some((x, t));
        }
        if dt < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        if hi - lo <= 4.0 * f64::EPSILON * x.abs().max(1.0) {
            return Some((x, t));
        }
        let next = if d2t.is_finite() && d2t > 0.0 {
            x - dt / d2t
        } else {
            f64::NAN
        };
        if next > lo && next < hi {
            x = next;
        } else {
            x = 0.5 * (lo + hi);
            if x == lo || x == hi {
                return Some((x, t));
            }
        }
    }
    let x_mid = 0.5 * (lo + hi);
    let (t_min, _, _) = izzo_tof_and_derivs(x_mid, lam, one_minus_lam2, nrev);
    Some((x_mid, t_min))
}

/// Bracket and solve a decreasing `T(s)` near the unit edge `s -> 0^+`
/// (`s = 1 + x` or `s = 1 - x`) starting from `s = 0.1`.
fn solve_near_unit_edge(
    target: f64,
    eval: impl Fn(f64) -> (f64, f64, f64),
) -> Result<f64, LambertError> {
    let mut hi = 0.1_f64;
    let mut lo = 0.05_f64;
    while lo > 0.0 {
        let (tv, _, _) = eval(lo);
        if tv >= target || !tv.is_finite() {
            break;
        }
        hi = lo;
        lo *= 0.25;
    }
    if lo == 0.0 {
        return Err(LambertError::NoConvergence);
    }
    solve_monotone_halley(lo, hi, 0.5 * (lo + hi), target, false, 0.0, eval)
        .ok_or(LambertError::NoConvergence)
}

/// Universal Lancaster–Blanchard (1969) / Gooding (1990) / Battin (1999) /
/// Izzo (2015) Lambert solver supporting all revolution counts, energy
/// branches, parabolic / hyperbolic / elliptical regimes, and collinear
/// 180-degree transfers across the supported input range.
fn solve_universal_izzo(
    r1: [f64; 3],
    r2: [f64; 3],
    v1_ref: [f64; 3],
    dm: DirectionOfMotion,
    de: DirectionOfEnergy,
    nrev: u32,
    dtsec: f64,
) -> Result<([f64; 3], [f64; 3]), LambertError> {
    let mu = EGM96_EARTH_GM_KM3_S2;

    let n1 = v3_norm(r1);
    let n2 = v3_norm(r2);
    if n1 == 0.0 || n2 == 0.0 || !n1.is_finite() || !n2.is_finite() {
        return Err(LambertError::ZeroVector);
    }

    let u1 = [r1[0] / n1, r1[1] / n1, r1[2] / n1];
    let mut u2 = [r2[0] / n2, r2[1] / n2, r2[2] / n2];

    // Compensated cross product on the unnormalized inputs before normalization
    // preserves near-collinear transfer planes and angles down to SAME_DIRECTION_RAD.
    let w_raw = v3_cross(r1, r2);
    let w_norm = v3_norm(w_raw);
    let n12 = n1 * n2;
    let sin_dth = w_norm / n12;
    let cos_dth = (v3_dot(r1, r2) / n12).clamp(-1.0, 1.0);

    let (h_hat, is_exact_pi) = if sin_dth < SAME_DIRECTION_RAD {
        if cos_dth >= 0.0 {
            // Same direction (0 deg): transfer plane undefined.
            return Err(LambertError::DegenerateGeometry);
        }
        // Opposite directions (180-degree antipodal transfer): the reference
        // velocity v1 fixes the oriented transfer plane normal h = normalize(r1 x v1).
        let nv1 = v3_norm(v1_ref);
        if nv1 == 0.0 || !nv1.is_finite() {
            return Err(LambertError::DegenerateGeometry);
        }
        let w_v = v3_cross(r1, v1_ref);
        let wv_norm = v3_norm(w_v);
        if !wv_norm.is_finite() || wv_norm < SAME_DIRECTION_RAD * n1 * nv1 {
            return Err(LambertError::DegenerateGeometry);
        }
        u2 = [-u1[0], -u1[1], -u1[2]];
        ([w_v[0] / wv_norm, w_v[1] / wv_norm, w_v[2] / wv_norm], true)
    } else {
        let h_base = [w_raw[0] / w_norm, w_raw[1] / w_norm, w_raw[2] / w_norm];
        let h = match dm {
            DirectionOfMotion::Short => h_base,
            DirectionOfMotion::Long => [-h_base[0], -h_base[1], -h_base[2]],
        };
        (h, false)
    };

    // Triangle geometry (chord c, semiperimeter s) and cancellation-free
    // norm difference n1 - n2 via exact TwoSum when |r1| ~ |r2|.
    let dr = [r2[0] - r1[0], r2[1] - r1[1], r2[2] - r1[2]];
    let c = if is_exact_pi { n1 + n2 } else { v3_norm(dr) };
    if c == 0.0 || !c.is_finite() {
        return Err(LambertError::DegenerateGeometry);
    }
    let s = if is_exact_pi {
        n1 + n2
    } else {
        0.5 * (n1 + n2 + c)
    };

    let (sin_half, cos_half) = if is_exact_pi {
        (1.0, 0.0)
    } else if cos_dth >= 0.0 {
        let cos_h = libm::sqrt(0.5 * (1.0 + cos_dth));
        let sin_h = (0.5 * sin_dth / cos_h).min(1.0);
        (sin_h, cos_h)
    } else {
        let sin_h = libm::sqrt(0.5 * (1.0 - cos_dth));
        let cos_h = (0.5 * sin_dth / sin_h).min(1.0);
        (sin_h, cos_h)
    };

    let sqrt_n1n2 = libm::sqrt(n12);
    let sqrt_n2_over_n1 = libm::sqrt(n2 / n1);
    let sqrt_n1_over_n2 = libm::sqrt(n1 / n2);

    let n1_minus_n2 = if 0.5 * n2 <= n1 && n1 <= 2.0 * n2 {
        let mut d_hi = [0.0; 3];
        let mut d_lo = [0.0; 3];
        let mut s_hi = [0.0; 3];
        let mut s_lo = [0.0; 3];
        for i in 0..3 {
            let (dh, dl) = two_sum(r1[i], -r2[i]);
            let (sh, sl) = two_sum(r1[i], r2[i]);
            d_hi[i] = dh;
            d_lo[i] = dl;
            s_hi[i] = sh;
            s_lo[i] = sl;
        }
        let n1_sq_minus_n2_sq = v3_dot(d_hi, s_hi) + (v3_dot(d_hi, s_lo) + v3_dot(d_lo, s_hi));
        n1_sq_minus_n2_sq / (n1 + n2)
    } else {
        n1 - n2
    };

    let (lam, one_minus_lam2) = if is_exact_pi {
        (0.0, 1.0)
    } else {
        let lam_mag = (sqrt_n1n2 * cos_half / s).min(1.0);
        let lam = match dm {
            DirectionOfMotion::Short => lam_mag,
            DirectionOfMotion::Long => -lam_mag,
        };
        let one_minus_l2 = (c / s).clamp(0.0, 1.0);
        (lam, one_minus_l2)
    };
    let lam2 = lam * lam;
    let lam3 = lam2 * lam;

    // Dimensionless time T = sqrt(2 * mu / s^3) * dtsec.
    let t_target = libm::sqrt(2.0 * mu / (s * s * s)) * dtsec;
    if !t_target.is_finite() || t_target <= 0.0 {
        return Err(LambertError::NonFiniteValue);
    }

    // Scale absolute root tolerance with sqrt(1 - lam^2) so near-collinear
    // transfers with |x| << 1 resolve x relative to y = sqrt((1 - lam^2) + lam^2 x^2).
    let x_abs_tol = 0.5 * f64::EPSILON * libm::sqrt(one_minus_lam2);

    // Solve T(x) = t_target.
    let x = if nrev == 0 {
        let one_minus_lam3 = if lam > 0.0 {
            one_minus_lam2 * (1.0 + lam + lam2) / (1.0 + lam)
        } else {
            1.0 - lam3
        };
        let t_parab = (2.0 / 3.0) * one_minus_lam3;
        if t_target == t_parab {
            1.0
        } else if t_target > t_parab {
            // Elliptic branch: x in (-1, 1), T strictly decreasing.
            let (t_deep, _, _) = izzo_tof_and_derivs(-0.9, lam, one_minus_lam2, 0);
            if t_target > t_deep {
                solve_near_unit_edge(t_target, |u| {
                    izzo_tof_near_minus_one(u, lam, one_minus_lam2, 0)
                })? - 1.0
            } else {
                // Log-linear elliptic initial guess (D. Izzo, Revisiting
                // Lambert's Problem, 2015).
                let sqrt_oml2 = libm::sqrt(one_minus_lam2);
                let t0 = if lam > 0.5 {
                    libm::asin(sqrt_oml2) + lam * sqrt_oml2
                } else {
                    libm::acos(lam) + lam * sqrt_oml2
                };
                let x_guess = if t_target >= t0 {
                    libm::pow(t0 / t_target, 2.0 / 3.0) - 1.0
                } else {
                    libm::pow(t0 / t_target, libm::log(2.0) / libm::log(t_parab / t0)) - 1.0
                };
                solve_monotone_halley(-0.9, 1.0, x_guess, t_target, false, x_abs_tol, |xv| {
                    izzo_tof_and_derivs(xv, lam, one_minus_lam2, 0)
                })
                .ok_or(LambertError::NoConvergence)?
            }
        } else {
            // Hyperbolic branch: x in (1, +inf), T strictly decreasing.
            let (t_at_2, _, _) = izzo_tof_and_derivs(2.0, lam, one_minus_lam2, 0);
            if t_target >= t_at_2 {
                let x_guess =
                    (1.0 + (t_parab / t_target - 1.0)).clamp(1.0 + 1.0e-12, 2.0 - 1.0e-12);
                solve_monotone_halley(
                    1.0,
                    2.0,
                    x_guess,
                    t_target,
                    false,
                    2.0 * f64::EPSILON,
                    |xv| izzo_tof_and_derivs(xv, lam, one_minus_lam2, 0),
                )
                .ok_or(LambertError::NoConvergence)?
            } else {
                let c_inf = if lam >= 0.0 {
                    one_minus_lam2
                } else {
                    1.0 + lam2
                };
                let x_est = c_inf / t_target;
                let mut lo = (0.5 * x_est).max(2.0);
                let mut hi = (2.0 * x_est).max(4.0);
                while lo > 2.0 {
                    let (tv, _, _) = izzo_tof_and_derivs(lo, lam, one_minus_lam2, 0);
                    if tv >= t_target {
                        break;
                    }
                    hi = lo;
                    lo = (0.5 * lo).max(2.0);
                }
                while hi.is_finite() {
                    let (tv, _, _) = izzo_tof_and_derivs(hi, lam, one_minus_lam2, 0);
                    if tv <= t_target {
                        break;
                    }
                    lo = hi;
                    hi *= 2.0;
                }
                if !hi.is_finite() {
                    return Err(LambertError::NoConvergence);
                }
                let x_init = if x_est > lo && x_est < hi {
                    x_est
                } else {
                    0.5 * (lo + hi)
                };
                solve_monotone_halley(lo, hi, x_init, t_target, false, 0.0, |xv| {
                    izzo_tof_and_derivs(xv, lam, one_minus_lam2, 0)
                })
                .ok_or(LambertError::NoConvergence)?
            }
        }
    } else {
        // Multi-revolution branch (nrev >= 1): x in (-1, 1), strictly convex T(x).
        let (x_min, t_min) =
            find_multirev_tmin(lam, one_minus_lam2, nrev).ok_or(LambertError::NoConvergence)?;
        if t_target < t_min {
            return Err(LambertError::NoConvergence);
        }
        if t_target == t_min {
            x_min
        } else {
            match de {
                DirectionOfEnergy::Low => {
                    let (t_deep, _, _) = izzo_tof_and_derivs(-0.9, lam, one_minus_lam2, nrev);
                    if x_min > -0.9 && t_target > t_deep {
                        solve_near_unit_edge(t_target, |u| {
                            izzo_tof_near_minus_one(u, lam, one_minus_lam2, nrev)
                        })? - 1.0
                    } else {
                        let mut lo = (-0.9_f64).min(x_min - 0.5 * (1.0 + x_min));
                        while lo > -1.0 {
                            let (tv, _, _) = izzo_tof_and_derivs(lo, lam, one_minus_lam2, nrev);
                            if tv >= t_target || !tv.is_finite() {
                                break;
                            }
                            lo = -1.0 + 0.5 * (1.0 + lo);
                        }
                        solve_monotone_halley(
                            lo,
                            x_min,
                            0.5 * (lo + x_min),
                            t_target,
                            false,
                            x_abs_tol,
                            |xv| izzo_tof_and_derivs(xv, lam, one_minus_lam2, nrev),
                        )
                        .ok_or(LambertError::NoConvergence)?
                    }
                }
                DirectionOfEnergy::High => {
                    let (t_deep, _, _) = izzo_tof_and_derivs(0.9, lam, one_minus_lam2, nrev);
                    if x_min < 0.9 && t_target > t_deep {
                        1.0 - solve_near_unit_edge(t_target, |w| {
                            izzo_tof_near_plus_one(w, lam, one_minus_lam2, nrev)
                        })?
                    } else {
                        let mut hi = 0.9_f64.max(x_min + 0.5 * (1.0 - x_min));
                        while hi < 1.0 {
                            let (tv, _, _) = izzo_tof_and_derivs(hi, lam, one_minus_lam2, nrev);
                            if tv >= t_target || !tv.is_finite() {
                                break;
                            }
                            hi = 1.0 - 0.5 * (1.0 - hi);
                        }
                        solve_monotone_halley(
                            x_min,
                            hi,
                            0.5 * (x_min + hi),
                            t_target,
                            true,
                            x_abs_tol,
                            |xv| izzo_tof_and_derivs(xv, lam, one_minus_lam2, nrev),
                        )
                        .ok_or(LambertError::NoConvergence)?
                    }
                }
            }
        }
    };
    if !x.is_finite() {
        return Err(LambertError::NonFiniteValue);
    }

    // Cancellation-free radial and tangential velocity reconstruction
    // (D. Izzo, Revisiting Lambert's Problem, 2015).
    let gamma = libm::sqrt(0.5 * mu * s);
    let sign_lam = if lam >= 0.0 { 1.0 } else { -1.0 };

    // Cancellation-free (1 + rho)/n1 and (1 - rho)/n2 valid across all radius
    // ratios, factoring (sin_half / c) * (sin_half / c_plus_diff) so small
    // transfer angles never underflow sin_half^2 / (c * c_plus_diff).
    let (one_plus_rho_over_n1, one_minus_rho_over_n2) = if n1_minus_n2 <= 0.0 {
        let c_plus_diff = c - n1_minus_n2;
        (
            4.0 * n2 * (sin_half / c) * (sin_half / c_plus_diff),
            c_plus_diff / (c * n2),
        )
    } else {
        let c_plus_diff = c + n1_minus_n2;
        (
            c_plus_diff / (c * n1),
            4.0 * n1 * (sin_half / c) * (sin_half / c_plus_diff),
        )
    };
    let one_minus_rho = n2 * one_minus_rho_over_n2;
    let one_plus_rho = n1 * one_plus_rho_over_n1;
    // Exact geometric projections: n2 * cos(dth) - n1 = u1 · (r2 - r1)
    // and n1 * cos(dth) - n2 = -u2 · (r2 - r1).
    let (n2_cos_minus_n1, n1_cos_minus_n2) = if is_exact_pi {
        (-(n1 + n2), -(n1 + n2))
    } else {
        (v3_dot(u1, dr), -v3_dot(u2, dr))
    };

    let y = libm::sqrt(one_minus_lam2 + lam2 * x * x);
    let y_plus_lam_x = if lam * x < 0.0 {
        one_minus_lam2 / (y - lam * x)
    } else {
        y + lam * x
    };
    let vt1 = gamma * (2.0 * sqrt_n2_over_n1 * sin_half / c) * y_plus_lam_x;
    let vt2 = gamma * (2.0 * sqrt_n1_over_n2 * sin_half / c) * y_plus_lam_x;
    let (vr1, vr2) = if lam * x >= 0.0 {
        let delta_y = one_minus_lam2 / (y + lam * x);
        let vr1 = gamma * 2.0 * x * n2_cos_minus_n1 / (s * c)
            + gamma * (sign_lam * sqrt_n2_over_n1 * cos_half / s) * delta_y * one_minus_rho;
        let vr2 = -gamma * 2.0 * x * n1_cos_minus_n2 / (s * c)
            - gamma * (sign_lam * sqrt_n1_over_n2 * cos_half / s) * delta_y * one_plus_rho;
        (vr1, vr2)
    } else {
        let vr1 = gamma * (sign_lam * sqrt_n2_over_n1 * cos_half / s) * y * one_minus_rho
            - gamma * x * one_plus_rho_over_n1;
        let vr2 = -(gamma * (sign_lam * sqrt_n1_over_n2 * cos_half / s) * y * one_plus_rho
            - gamma * x * one_minus_rho_over_n2);
        (vr1, vr2)
    };

    let it1 = v3_cross(h_hat, u1);
    let it2 = v3_cross(h_hat, u2);
    let v1 = v3_lincomb2(vr1, u1, vt1, it1);
    let v2 = v3_lincomb2(vr2, u2, vt2, it2);
    if !all_finite3(&v1) || !all_finite3(&v2) {
        return Err(LambertError::NonFiniteValue);
    }
    Ok((v1, v2))
}

#[inline]
fn map_lambert_range_error(v: RangeViolation) -> LambertError {
    match v {
        RangeViolation::NonFinite => LambertError::NonFiniteValue,
        RangeViolation::ZeroOrTooSmallLength => LambertError::ZeroVector,
        RangeViolation::TimeNonPositive => LambertError::NonPositiveTimeOfFlight,
        RangeViolation::LengthOrRatioOutOfRange
        | RangeViolation::SpeedOutOfRange
        | RangeViolation::TimeOutOfRange
        | RangeViolation::AngleOutOfRange => LambertError::DegenerateGeometry,
    }
}

/// Solve Lambert's two-point boundary-value problem for the endpoint velocity
/// vectors `(v1, v2)` (km/s).
///
/// Given geocentric initial and terminal position vectors `r1` and `r2` (km)
/// separated by a positive time of flight `dtsec` (s), computes the transfer
/// velocities at both endpoints under the EGM96 / JGM-3 geocentric
/// gravitational parameter (`398_600.441_5` km^3/s^2) using the universal
/// Lancaster–Blanchard (1969) / Gooding (1990) / Battin (1999) / Izzo (2015)
/// formulation.
///
/// - `v1` is consulted only when `r1` and `r2` are antipodal (180° transfer,
///   within `SAME_DIRECTION_RAD`), where `r1 × v1` defines the oriented
///   transfer plane normal.
/// - `dm` selects the short-way (`< 180°`) or long-way (`> 180°`) transfer.
/// - `de` selects the low-energy (smaller semi-major axis) or high-energy
///   (larger semi-major axis) branch on multi-revolution transfers (`nrev > 0`).
/// - `nrev` must be non-negative.
///
/// # Supported Input Range
///
/// - Endpoint position lengths in `[1e-9, 1e15]` km (`MIN_LENGTH_KM..=MAX_LENGTH_KM`).
/// - Ratio of larger to smaller endpoint length at most `1e9` (`MAX_LENGTH_RATIO`).
/// - Plane-reference speed `|v1|` in `[1e-9, 1e9]` km/s when nonzero
///   (`MIN_SPEED_KM_S..=MAX_SPEED_KM_S`; `[0, 0, 0]` allowed).
/// - Time of flight `dtsec` in `[1e-9, 1e15]` s (`MIN_TIME_S..=MAX_TIME_S`).
/// - Nonzero vector components smaller than `1e-20` of the vector length
///   (`ZERO_COMPONENT_RATIO`) are treated as zero.
/// - Two directions closer than `1e-15` rad (`SAME_DIRECTION_RAD`) count as
///   the same direction: parallel endpoints return
///   `LambertError::DegenerateGeometry`, antipodal endpoints use `r1 × v1` for
///   the transfer plane, and `v1` collinear with `r1` returns
///   `LambertError::DegenerateGeometry`.
/// - Non-negative revolution count `nrev >= 0`.
///
/// Inputs outside these bounds return a typed [`LambertError`].
pub fn battin(
    r1: &[f64; 3],
    r2: &[f64; 3],
    v1: &[f64; 3],
    dm: DirectionOfMotion,
    de: DirectionOfEnergy,
    nrev: i32,
    dtsec: f64,
) -> Result<([f64; 3], [f64; 3]), LambertError> {
    check_input_range(&[*r1, *r2], false, &[*v1], &[dtsec], true, &[])
        .map_err(map_lambert_range_error)?;
    if nrev < 0 {
        return Err(LambertError::DegenerateGeometry);
    }

    let r1 = flush_tiny_components(*r1);
    let r2 = flush_tiny_components(*r2);
    let v1 = flush_tiny_components(*v1);

    solve_universal_izzo(r1, r2, v1, dm, de, nrev as u32, dtsec)
}
