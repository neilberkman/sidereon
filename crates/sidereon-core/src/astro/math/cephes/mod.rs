//! Cephes incomplete-gamma and normal functions.
//!
//! Reference evaluations use SciPy 1.18.0 (GCC 16.2.1 at `-O2`, AArch64) with
//! elementary functions pinned to the crate's `libm` implementation. The
//! compiler contracts selected products and sums into FMA; explicit
//! `libm::fma` reproduces those single roundings across targets, while series
//! terms used in stopping tests retain their separate rounding.

mod coefficients;

use std::f64::consts::{E, FRAC_1_SQRT_2, PI, SQRT_2};

use coefficients::*;

const MACHEP: f64 = f64::EPSILON / 2.0;
const MAXLOG: f64 = 709.782_712_893_384;
const EULER: f64 = 0.577_215_664_901_532_9;
const LANCZOS_G: f64 = 6.024_680_040_776_73;
const MAX_ITER: usize = 2_000;

fn polevl(x: f64, coefficients: &[f64]) -> f64 {
    coefficients[1..]
        .iter()
        .fold(coefficients[0], |result, &c| libm::fma(result, x, c))
}

fn p1evl(x: f64, coefficients: &[f64]) -> f64 {
    coefficients[1..]
        .iter()
        .fold(x + coefficients[0], |result, &c| libm::fma(result, x, c))
}

// The inverse only evaluates Γ(a) at a = 1/2 for integer degrees of freedom.
fn gamma_half() -> f64 {
    let factor = (1.0 / 0.5) / 1.5;
    factor * polevl(0.5, &GAMMA_P) / polevl(0.5, &GAMMA_Q)
}

fn log_gamma(a: f64) -> f64 {
    if a < 13.0 {
        let mut factor = 1.0;
        let mut offset = 0.0;
        let mut argument = a;
        while argument >= 3.0 {
            offset -= 1.0;
            argument = a + offset;
            factor *= argument;
        }
        while argument < 2.0 {
            factor /= argument;
            offset += 1.0;
            argument = a + offset;
        }
        if argument == 2.0 {
            return libm::log(factor);
        }
        offset -= 2.0;
        let x = a + offset;
        let correction = x * polevl(x, &GAMMA_B) / p1evl(x, &GAMMA_C);
        return libm::log(factor) + correction;
    }
    let leading = libm::fma(a - 0.5, libm::log(a), -a) + 0.918_938_533_204_672_8;
    if a > 1.0e8 {
        return leading;
    }
    let r = 1.0 / (a * a);
    if a >= 1000.0 {
        let correction = libm::fma(
            libm::fma(7.936_507_936_507_937e-4_f64, r, -2.777_777_777_777_778e-3),
            r,
            1.0 / 12.0,
        ) / a;
        leading + correction
    } else {
        leading + polevl(r, &GAMMA_A) / a
    }
}

fn zeta_at_one(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut b = 0.0;
    for a in 2..=10 {
        b = libm::pow(f64::from(a), -x);
        sum += b;
        if (b / sum).abs() < MACHEP {
            return sum;
        }
    }
    let w = 10.0;
    sum += b * w / (x - 1.0);
    sum -= 0.5 * b;
    let mut a = 1.0;
    let mut k = 0.0;
    for c in ZETA_A {
        a *= x + k;
        b /= w;
        let t = a * b / c;
        sum += t;
        if (t / sum).abs() < MACHEP {
            break;
        }
        k += 1.0;
        a *= x + k;
        b /= w;
        k += 1.0;
    }
    sum
}

fn log_gamma_one_plus(a: f64) -> f64 {
    if a == 0.5 {
        let mut power = -a;
        let mut result = -EULER * a;
        for n in 2..42 {
            let n = f64::from(n);
            power *= -a;
            let term = zeta_at_one(n) * power / n;
            result += term;
            if term.abs() < MACHEP * result.abs() {
                break;
            }
        }
        result
    } else if a == 1.0 {
        0.0
    } else {
        log_gamma(a + 1.0)
    }
}

fn expm1(x: f64) -> f64 {
    if !(-0.5..=0.5).contains(&x) {
        return libm::exp(x) - 1.0;
    }
    let xx = x * x;
    let r = x * polevl(xx, &UNITY_EP);
    let r = r / (polevl(xx, &UNITY_EQ) - r);
    r + r
}

fn log1p(x: f64) -> f64 {
    let one_plus_x = 1.0 + x;
    if !(FRAC_1_SQRT_2..=SQRT_2).contains(&one_plus_x) {
        return libm::log(one_plus_x);
    }
    let z = x * x;
    x + libm::fma(x, z * polevl(x, &UNITY_LP) / p1evl(x, &UNITY_LQ), -0.5 * z)
}

fn log1pmx(x: f64) -> f64 {
    if x.abs() >= 0.5 {
        return log1p(x) - x;
    }
    let mut power = x;
    let mut result = 0.0;
    for n in 2..500 {
        power *= -x;
        let term = power / f64::from(n);
        result += term;
        if term.abs() < MACHEP * result.abs() {
            break;
        }
    }
    result
}

fn erf(x: f64) -> f64 {
    if x < 0.0 {
        return -erf(-x);
    }
    if x > 1.0 {
        return 1.0 - erfc(x);
    }
    let z = x * x;
    x * polevl(z, &NDTR_T) / p1evl(z, &NDTR_U)
}

fn erfc(a: f64) -> f64 {
    let x = a.abs();
    if x < 1.0 {
        return 1.0 - erf(a);
    }
    let exponent = -a * a;
    if exponent < -MAXLOG {
        return if a < 0.0 { 2.0 } else { 0.0 };
    }
    let z = libm::exp(exponent);
    let (p, q) = if x < 8.0 {
        (polevl(x, &NDTR_P), p1evl(x, &NDTR_Q))
    } else {
        (polevl(x, &NDTR_R), p1evl(x, &NDTR_S))
    };
    let y = (z * p) / q;
    if a < 0.0 {
        2.0 - y
    } else {
        y
    }
}

fn igam_factor(a: f64, x: f64) -> f64 {
    if (a - x).abs() > 0.4 * a.abs() {
        let ax = libm::fma(a, libm::log(x), -x) - log_gamma(a);
        return if ax < -MAXLOG { 0.0 } else { libm::exp(ax) };
    }
    let fac = a + LANCZOS_G - 0.5;
    let num = &LANCZOS_SUM_EXPG_SCALED_NUM;
    let den = &LANCZOS_SUM_EXPG_SCALED_DENOM;
    let lanczos = if a <= 1.0 {
        polevl(a, num) / polevl(a, den)
    } else {
        let y = 1.0 / a;
        let p = num[..12]
            .iter()
            .rev()
            .fold(num[12], |p, &c| libm::fma(p, y, c));
        let q = den[..12]
            .iter()
            .rev()
            .fold(den[12], |q, &c| libm::fma(q, y, c));
        p / q
    };
    let mut result = (fac / E).sqrt() / lanczos;
    if a < 200.0 && x < 200.0 {
        result *= libm::exp(a - x) * libm::pow(x / fac, a);
    } else {
        let num = x - a - LANCZOS_G + 0.5;
        result *= libm::exp(libm::fma(
            a,
            log1pmx(num / fac),
            x * (0.5 - LANCZOS_G) / fac,
        ));
    }
    result
}

fn igam_series(a: f64, x: f64) -> f64 {
    let factor = igam_factor(a, x);
    if factor == 0.0 {
        return 0.0;
    }
    let mut r = a;
    let mut term = 1.0;
    let mut sum = 1.0;
    for _ in 0..MAX_ITER {
        r += 1.0;
        term *= x / r;
        sum += term;
        if term <= MACHEP * sum {
            break;
        }
    }
    sum * factor / a
}

fn igamc_series(a: f64, x: f64) -> f64 {
    let mut factor = 1.0;
    let mut sum = 0.0;
    for n in 1..MAX_ITER {
        let n = n as f64;
        factor *= -x / n;
        let term = factor / (a + n);
        sum += term;
        if term.abs() <= MACHEP * sum.abs() {
            break;
        }
    }
    let logx = libm::log(x);
    let term = -expm1(libm::fma(a, logx, -log_gamma_one_plus(a)));
    libm::fma(-libm::exp(libm::fma(a, logx, -log_gamma(a))), sum, term)
}

fn igamc_continued_fraction(a: f64, x: f64) -> f64 {
    let factor = igam_factor(a, x);
    if factor == 0.0 {
        return 0.0;
    }
    let mut y = 1.0 - a;
    let mut z = x + y + 1.0;
    let mut pm2 = 1.0;
    let mut qm2 = x;
    let mut pm1 = x + 1.0;
    let mut qm1 = z * x;
    let mut answer = pm1 / qm1;
    for c in 1..=MAX_ITER {
        y += 1.0;
        z += 2.0;
        let yc = y * c as f64;
        let p = libm::fma(pm1, z, -(pm2 * yc));
        let q = libm::fma(qm1, z, -(qm2 * yc));
        let mut relative_change = 1.0;
        if q != 0.0 {
            let r = p / q;
            relative_change = ((answer - r) / r).abs();
            answer = r;
        }
        (pm2, pm1) = (pm1, p);
        (qm2, qm1) = (qm1, q);
        if p.abs() > 4_503_599_627_370_496.0 {
            pm2 *= f64::EPSILON;
            pm1 *= f64::EPSILON;
            qm2 *= f64::EPSILON;
            qm1 *= f64::EPSILON;
        }
        if relative_change <= MACHEP {
            break;
        }
    }
    answer * factor
}

fn igam_asymptotic(a: f64, x: f64, sign: f64) -> f64 {
    let lambda = x / a;
    let sigma = (x - a) / a;
    let eta = if lambda > 1.0 {
        (-2.0 * log1pmx(sigma)).sqrt()
    } else if lambda < 1.0 {
        -(-2.0 * log1pmx(sigma)).sqrt()
    } else {
        0.0
    };
    let leading = 0.5 * erfc(sign * eta * (a / 2.0).sqrt());
    let mut sum = 0.0;
    let mut a_factor = 1.0;
    let mut previous = f64::INFINITY;
    let mut eta_power = [1.0; 25];
    let mut max_power = 0;
    for row in &IGAM_ASYMPTOTIC {
        let mut coefficient = row[0];
        for n in 1..row.len() {
            if n > max_power {
                eta_power[n] = eta * eta_power[n - 1];
                max_power += 1;
            }
            let term = row[n] * eta_power[n];
            coefficient += term;
            if term.abs() < MACHEP * coefficient.abs() {
                break;
            }
        }
        let term = coefficient * a_factor;
        if term.abs() > previous {
            break;
        }
        sum += term;
        if term.abs() < MACHEP * sum.abs() {
            break;
        }
        previous = term.abs();
        a_factor /= a;
    }
    leading + sign * libm::exp(-0.5 * a * eta * eta) * sum / (2.0 * PI * a).sqrt()
}

fn use_asymptotic(a: f64, x: f64) -> bool {
    let ratio = (x - a).abs() / a;
    (a > 20.0 && a < 200.0 && ratio < 0.3) || (a > 200.0 && ratio < 4.5 / a.sqrt())
}

fn igam(a: f64, x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        f64::NAN
    } else if x == 0.0 {
        0.0
    } else if x.is_infinite() {
        1.0
    } else if use_asymptotic(a, x) {
        igam_asymptotic(a, x, -1.0)
    } else if x > 1.0 && x > a {
        1.0 - igamc_residual(a, x, 0.0)
    } else {
        igam_series(a, x)
    }
}

fn igamc_residual(a: f64, x: f64, target: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        f64::NAN
    } else if x == 0.0 {
        1.0 - target
    } else if x.is_infinite() {
        -target
    } else if use_asymptotic(a, x) {
        igam_asymptotic(a, x, 1.0) - target
    } else if x > 1.1 {
        if x < a {
            1.0 - igam_series(a, x) - target
        } else {
            igamc_continued_fraction(a, x) - target
        }
    } else if if x <= 0.5 {
        -0.4 / libm::log(x) < a
    } else {
        x * 1.1 < a
    } {
        1.0 - igam_series(a, x) - target
    } else {
        igamc_series(a, x) - target
    }
}

fn inverse_normal_seed(p: f64, q: f64) -> f64 {
    let tail = if p < 0.5 { p } else { q };
    let t = (-2.0 * libm::log(tail)).sqrt();
    let a = [
        0.213_623_493_715_853,
        4.283_421_559_671_04,
        11.661_672_028_896_8,
        3.311_259_221_087_41,
    ];
    let b = [
        0.036_117_081_018_842_03,
        1.273_644_897_822_23,
        6.406_915_977_600_39,
        6.610_537_656_254_62,
        1.0,
    ];
    let s = t - polevl(t, &a) / polevl(t, &b);
    if p < 0.5 {
        -s
    } else {
        s
    }
}

// DiDonato and Morris (1986), Eq. (25).
fn inverse_gamma_small_upper(a: f64, y: f64) -> f64 {
    let am1 = a - 1.0;
    let c1 = am1 * libm::log(y);
    let c1_2 = c1 * c1;
    let c1_3 = c1_2 * c1;
    let c1_4 = c1_2 * c1_2;
    let a_2 = a * a;
    let a_3 = a_2 * a;
    let three_a_minus_5 = 3.0 * a - 5.0;
    let c2 = am1 * (c1 + 1.0);
    let c3 = am1 * libm::fma(three_a_minus_5, 0.5, libm::fma(a - 2.0, c1, -(c1_2 * 0.5)));
    let c4 = am1
        * ((libm::fma(a_2, 11.0, -(a * 46.0)) + 47.0) / 6.0
            + libm::fma(
                libm::fma(-a, 6.0, a_2) + 7.0,
                c1,
                libm::fma(-(three_a_minus_5 * c1_2), 0.5, c1_3 / 3.0),
            ));
    let c5_head = libm::fma(-c1_4, 0.25, libm::fma(a, 11.0, -17.0) * c1_3 / 6.0);
    let c5_quad = libm::fma(libm::fma(a_2, -3.0, a * 13.0) - 13.0, c1_2, c5_head);
    let c5_lin = libm::fma(
        (libm::fma(a, 72.0, libm::fma(a_3, 2.0, -(a_2 * 25.0))) - 61.0) * c1,
        0.5,
        c5_quad,
    );
    let c5_const = (libm::fma(a, 477.0, libm::fma(a_3, 25.0, -(a_2 * 195.0))) - 379.0) / 12.0;
    let c5 = (c5_const + c5_lin) * am1;
    let y_2 = y * y;
    let y_3 = y * y_2;
    let y_4 = y_2 * y_2;
    (((c2 / y) + (c1 + y)) + c3 / y_2 + c4 / y_3) + c5 / y_4
}

fn inverse_gamma_seed(a: f64, p: f64, q: f64) -> f64 {
    if a == 1.0 {
        return if q > 0.9 {
            -libm::log1p(-p)
        } else {
            -libm::log(q)
        };
    }
    if a == 0.5 {
        let g = gamma_half();
        let b = q * g;
        if b >= 0.45 {
            let u = if b * q > 1e-8 && q > 1e-5 {
                libm::pow(p * g * a, 1.0 / a)
            } else {
                libm::exp((-q / a) - EULER)
            };
            return u / (1.0 - (u / (a + 1.0)));
        }
        let y = -libm::log(b);
        let u = libm::fma(a - 1.0, libm::log(y), y);
        return libm::fma(a - 1.0, libm::log(u), y) - libm::log(1.0 + (1.0 - a) / (1.0 + u));
    }

    let s = inverse_normal_seed(p, q);
    let s2 = s * s;
    let s3 = s2 * s;
    let s4 = s2 * s2;
    let s5 = s4 * s;
    let ra = a.sqrt();
    let mut w = libm::fma(s, ra, a) + (s2 - 1.0) / 3.0;
    w += libm::fma(-7.0_f64, s, s3) / (36.0 * ra);
    w -= (libm::fma(3.0_f64, s4, 7.0 * s2) - 16.0) / (810.0 * a);
    w += libm::fma(-433.0_f64, s, libm::fma(9.0_f64, s5, 256.0 * s3)) / (38880.0 * a * ra);

    if a >= 500.0 && (1.0 - w / a).abs() < 1e-6 {
        return w;
    }
    if p > 0.5 {
        if w < 3.0 * a {
            return w;
        }
        let d = 2.0_f64.max(a * (a - 1.0));
        let lb = libm::log(q) + log_gamma(a);
        if lb < -d * 2.3 {
            return inverse_gamma_small_upper(a, -lb);
        }
        let u = libm::fma(a - 1.0, libm::log(w), -lb) - libm::log(1.0 + (1.0 - a) / (1.0 + w));
        return libm::fma(a - 1.0, libm::log(u), -lb) - libm::log(1.0 + (1.0 - a) / (1.0 + u));
    }

    let mut z = w;
    let ap1 = a + 1.0;
    let ap2 = a + 2.0;
    if w < 0.15 * ap1 {
        let v = libm::log(p) + log_gamma(ap1);
        z = libm::exp((v + w) / a);
        for _ in 0..2 {
            let s = libm::log1p(z / ap1 * (1.0 + z / ap2));
            z = libm::exp((v + z - s) / a);
        }
        let s = libm::log1p((z / ap1) * libm::fma(z / ap2, 1.0 + z / (a + 3.0), 1.0));
        z = libm::exp((v + z - s) / a);
    }
    if z <= 0.01 * ap1 || z > 0.7 * ap1 {
        return z;
    }
    let mut partial = z / (a + 1.0);
    let mut sum = 1.0 + partial;
    for i in 2..=100 {
        partial *= z / (a + f64::from(i));
        sum += partial;
        if partial < 1e-4 {
            break;
        }
    }
    let ls = libm::log(sum);
    let v = libm::log(p) + log_gamma(ap1);
    z = libm::exp((v + z - ls) / a);
    z * (1.0 - (libm::fma(a, libm::log(z), -z) - v + ls) / (a - z))
}

pub(crate) struct ChiSquareQuantile {
    pub(crate) value: f64,
    pub(crate) underflowed: bool,
}

/// Cephes `igami` and `igamci` on the positive half-integer parameter grid.
pub(crate) fn chi_square_quantile(p: f64, dof: usize, upper: bool) -> ChiSquareQuantile {
    let a = 0.5 * dof as f64;
    let (p, upper) = if p > 0.9 {
        (1.0 - p, !upper)
    } else {
        (p, upper)
    };
    let mut x = if upper {
        inverse_gamma_seed(a, 1.0 - p, p)
    } else {
        inverse_gamma_seed(a, p, 1.0 - p)
    };
    let mut underflowed = false;
    for _ in 0..3 {
        let factor = igam_factor(a, x);
        if factor == 0.0 {
            underflowed = true;
            break;
        }
        let f_fp = if upper {
            igamc_residual(a, x, p) * x / -factor
        } else {
            (igam(a, x) - p) * x / factor
        };
        let fpp_fp = -1.0 + (a - 1.0) / x;
        x -= if fpp_fp.is_infinite() {
            f_fp
        } else {
            f_fp / libm::fma(-0.5 * f_fp, fpp_fp, 1.0)
        };
    }
    ChiSquareQuantile {
        value: 2.0 * x,
        underflowed,
    }
}

pub(crate) fn normal_cdf(a: f64) -> f64 {
    let x = a * FRAC_1_SQRT_2;
    let z = x.abs();
    if z < 1.0 {
        libm::fma(0.5_f64, erf(x), 0.5)
    } else {
        let tail = 0.5 * erfc(z);
        if x > 0.0 {
            1.0 - tail
        } else {
            tail
        }
    }
}

pub(crate) fn normal_isf(p: f64) -> Option<f64> {
    const EXP_NEG_TWO: f64 = 0.135_335_283_236_612_7;
    if !(p > 0.0 && p < 1.0) {
        return None;
    }
    let reflected = p > 1.0 - EXP_NEG_TWO;
    let y = if reflected { 1.0 - p } else { p };
    if y > EXP_NEG_TWO {
        let y = y - 0.5;
        let y2 = y * y;
        let x = libm::fma(y, y2 * polevl(y2, &NDTRI_P0) / p1evl(y2, &NDTRI_Q0), y);
        return Some(-(x * 2.506_628_274_631_000_7));
    }
    let x = (-2.0 * libm::log(y)).sqrt();
    let x0 = x - libm::log(x) / x;
    let z = 1.0 / x;
    let x1 = if x < 8.0 {
        z * polevl(z, &NDTRI_P1) / p1evl(z, &NDTRI_Q1)
    } else {
        z * polevl(z, &NDTRI_P2) / p1evl(z, &NDTRI_Q2)
    };
    let x = x0 - x1;
    Some(if reflected { -x } else { x })
}

#[cfg(all(test, sidereon_repo_tests))]
#[test]
fn normal_cdf_matches_scipy_ndtr_grid_bits() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/integrity_quality_scipy_skyfield.json"
    ))
    .expect("SciPy fixture");
    let decode = |value: &serde_json::Value| {
        f64::from_bits(u64::from_str_radix(value.as_str().expect("binary64"), 16).unwrap())
    };
    let cases = fixture["ndtr_cases"].as_array().expect("ndtr_cases");
    assert!(!cases.is_empty());
    for case in cases {
        let x = decode(&case["x_bits"]);
        let expected = decode(&case["ndtr_bits"]);
        let actual = normal_cdf(x);
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "ndtr({x:.17e}): actual={actual:.17e} expected={expected:.17e}"
        );
    }
}
