//! Residual-distribution diagnostics: sample moments and normality tests.
//!
//! Post-fit residuals from a converged least-squares solve should look like
//! zero-mean Gaussian noise. These primitives quantify departures from that
//! ideal on an arbitrary residual set: sample skewness and kurtosis, the
//! Jarque-Bera moment test, and the Shapiro-Wilk W test.
//!
//! # Conventions and references
//!
//! The moment definitions match `scipy.stats` so a caller can cross-check
//! against the reference implementation.
//!
//! - [`skewness`] is the Fisher-Pearson coefficient `g1 = m3 / m2^(3/2)`
//!   (`scipy.stats.skew`, `bias=true`). The bias-corrected sample skewness
//!   `G1 = sqrt(n(n-1)) / (n-2) * g1` is selected with `bias = false`
//!   (`scipy.stats.skew`, `bias=false`).
//! - [`kurtosis`] is the Fisher (excess) kurtosis `g2 = m4 / m2^2 - 3` by
//!   default (`fisher = true`, matching `scipy.stats.kurtosis`); pass
//!   `fisher = false` for the Pearson definition `m4 / m2^2` (no `-3`). The
//!   bias-corrected estimator (`scipy.stats.kurtosis`, `bias=false`) is
//!   selected with `bias = false`.
//! - The central moments are the population (biased) moments
//!   `m_k = (1/n) sum_i (x_i - xbar)^k`, exactly as `scipy.stats._moment`
//!   forms them.
//! - [`jarque_bera`] is `JB = n/6 * (S^2 + K^2/4)` with `S` the biased
//!   skewness and `K` the biased excess kurtosis. The p-value is the
//!   chi-square(2) survival function as SciPy evaluates it, Cephes
//!   `chdtrc(2, JB)`, matching `scipy.stats.jarque_bera`.
//! - [`shapiro_wilk`] evaluates the Shapiro-Wilk `W` statistic and p-value
//!   from Shapiro and Wilk ("An analysis of variance test for normality
//!   (complete samples)", 1965; exact `n = 3` distribution) and Royston
//!   ("Approximating the Shapiro-Wilk W-test for non-normality", 1992;
//!   coefficient approximation and normalizing transformation for `n >= 4`),
//!   using the crate's own normal distribution and quantile functions.

use crate::astro::math::cephes::{chi_square_two_survival, normal_isf};
use crate::astro::math::netlib::pairwise_sum;
use crate::astro::math::special::normal_q;

/// Why a residual-distribution diagnostic could not be computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum NormalityError {
    /// A residual or a required result was non-finite.
    #[error("residual set or statistic has a non-finite value")]
    NonFinite,
    /// Fewer residuals than the statistic needs (the required minimum is
    /// reported).
    #[error("residual set too small: need at least {need} values, got {got}")]
    InsufficientData {
        /// Minimum number of residuals the statistic requires.
        need: usize,
        /// Number of residuals supplied.
        got: usize,
    },
    /// All residuals are equal, so a moment ratio is undefined.
    #[error("residual set has zero variance")]
    ZeroVariance,
    /// The residual set has zero range (all values equal), so the Shapiro-Wilk
    /// statistic is undefined.
    #[error("residual set has zero range")]
    ZeroRange,
}

/// Sample mean, variance, skewness, and kurtosis of a residual set.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MomentStats {
    /// Arithmetic mean `(1/n) sum_i x_i`.
    pub mean: f64,
    /// Population (biased) variance `m2 = (1/n) sum_i (x_i - mean)^2`, the same
    /// second central moment `scipy.stats` divides by.
    pub variance: f64,
    /// Sample skewness, biased or bias-corrected per the `bias` flag passed to
    /// [`moments`] (see [`skewness`]).
    pub skewness: f64,
    /// Sample kurtosis. With `fisher = true` this is the excess kurtosis
    /// (Gaussian -> 0); with `fisher = false` it is the Pearson kurtosis
    /// (Gaussian -> 3). Biased or bias-corrected per the `bias` flag (see
    /// [`kurtosis`]).
    pub kurtosis_excess: f64,
}

#[derive(Clone, Copy)]
struct CentralMoments {
    mean: f64,
    second: f64,
    third: f64,
    fourth: f64,
}

fn central_moments(n: usize, sample: impl Fn(usize) -> f64) -> CentralMoments {
    let mean = pairwise_sum(n, &sample) / n as f64;
    let central = |order| pairwise_sum(n, &|i| libm::pow(sample(i) - mean, order)) / n as f64;
    CentralMoments {
        mean,
        second: central(2.0),
        third: central(3.0),
        fourth: central(4.0),
    }
}

fn validate_sample(x: &[f64], need: usize) -> Result<(), NormalityError> {
    if x.len() < need {
        return Err(NormalityError::InsufficientData { need, got: x.len() });
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(NormalityError::NonFinite);
    }
    if x.iter().all(|v| *v == x[0]) {
        return Err(NormalityError::ZeroVariance);
    }
    Ok(())
}

/// Center first so the spread of an almost constant sample survives scaling.
fn normalized_moments(x: &[f64]) -> (CentralMoments, i32) {
    let extent = x.iter().map(|v| (v - x[0]).abs()).fold(0.0, f64::max);
    if extent.is_finite() {
        let (_, exponent) = libm::frexp(extent);
        (
            central_moments(x.len(), |i| libm::scalbn(x[i] - x[0], -exponent)),
            exponent,
        )
    } else {
        let exponent = f64::MAX_EXP;
        let shift = libm::scalbn(x[0], -exponent);
        (
            central_moments(x.len(), |i| libm::scalbn(x[i], -exponent) - shift),
            exponent,
        )
    }
}

impl CentralMoments {
    fn ratio(self, denominator: f64, numerator: f64) -> Option<f64> {
        let value = numerator / denominator;
        let mean_noise = f64::EPSILON * self.mean;
        (value.is_finite() && denominator.is_finite() && self.second > mean_noise * mean_noise)
            .then_some(value)
    }

    fn skewness(self, n: usize, bias: bool) -> Option<f64> {
        let nf = n as f64;
        let numerator = if bias {
            self.third
        } else {
            libm::pow((nf - 1.0) * nf, 0.5) / (nf - 2.0) * self.third
        };
        self.ratio(libm::pow(self.second, 1.5), numerator)
    }

    fn kurtosis(self, n: usize, fisher: bool, bias: bool) -> Option<f64> {
        let nf = n as f64;
        let denominator = libm::pow(self.second, 2.0);
        let value = if bias {
            self.ratio(denominator, self.fourth)?
        } else {
            let ratio = self.ratio(denominator, (nf * nf - 1.0) * self.fourth)?;
            1.0 / (nf - 2.0) / (nf - 3.0) * (ratio - 3.0 * crate::astro::math::powi(nf - 1.0, 2))
                + 3.0
        };
        let value = if fisher { value - 3.0 } else { value };
        value.is_finite().then_some(value)
    }
}

/// Sample skewness of a residual set.
///
/// `bias = true` returns the Fisher-Pearson coefficient `g1 = m3 / m2^(3/2)`.
/// `bias = false` applies the sample correction
/// `G1 = sqrt(n(n-1)) / (n-2) * g1`, which needs at least three residuals.
pub fn skewness(x: &[f64], bias: bool) -> Result<f64, NormalityError> {
    validate_sample(x, if bias { 1 } else { 3 })?;
    let n = x.len();
    central_moments(n, |i| x[i])
        .skewness(n, bias)
        .or_else(|| normalized_moments(x).0.skewness(n, bias))
        .ok_or(NormalityError::NonFinite)
}

/// Sample kurtosis of a residual set.
///
/// `fisher = true` returns the excess kurtosis `m4 / m2^2 - 3`.
/// `fisher = false` returns the Pearson kurtosis `m4 / m2^2`.
/// `bias = false` applies the sample correction, which needs four residuals.
pub fn kurtosis(x: &[f64], fisher: bool, bias: bool) -> Result<f64, NormalityError> {
    validate_sample(x, if bias { 1 } else { 4 })?;
    let n = x.len();
    central_moments(n, |i| x[i])
        .kurtosis(n, fisher, bias)
        .or_else(|| normalized_moments(x).0.kurtosis(n, fisher, bias))
        .ok_or(NormalityError::NonFinite)
}

/// Mean, variance, skewness, and kurtosis of a residual set.
///
/// `fisher` and `bias` select the kurtosis convention and the skewness/kurtosis
/// bias correction, exactly as in [`skewness`] and [`kurtosis`]. The reported
/// variance is always the biased second central moment.
pub fn moments(x: &[f64], fisher: bool, bias: bool) -> Result<MomentStats, NormalityError> {
    validate_sample(x, if bias { 1 } else { 4 })?;
    let n = x.len();
    let raw = central_moments(n, |i| x[i]);
    let skew = raw.skewness(n, bias);
    let kurt = raw.kurtosis(n, fisher, bias);
    if let (Some(skewness), Some(kurtosis_excess)) = (skew, kurt) {
        return Ok(MomentStats {
            mean: raw.mean,
            variance: raw.second,
            skewness,
            kurtosis_excess,
        });
    }

    let (normalized, exponent) = normalized_moments(x);
    let mean = if raw.mean.is_finite() {
        raw.mean
    } else {
        let scaled = pairwise_sum(n, &|i| libm::scalbn(x[i], -f64::MAX_EXP));
        libm::scalbn(scaled / n as f64, f64::MAX_EXP)
    };
    let variance = if raw.second.is_finite() {
        raw.second
    } else {
        libm::scalbn(normalized.second, 2 * exponent)
    };
    if !variance.is_finite() || !mean.is_finite() {
        return Err(NormalityError::NonFinite);
    }
    Ok(MomentStats {
        mean,
        variance,
        skewness: skew
            .or_else(|| normalized.skewness(n, bias))
            .ok_or(NormalityError::NonFinite)?,
        kurtosis_excess: kurt
            .or_else(|| normalized.kurtosis(n, fisher, bias))
            .ok_or(NormalityError::NonFinite)?,
    })
}

/// Jarque-Bera goodness-of-fit test against normality.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JarqueBera {
    /// Test statistic `JB = n/6 * (S^2 + K^2/4)`.
    pub statistic: f64,
    /// Upper-tail p-value under the chi-square(2) null.
    pub p_value: f64,
}

/// Jarque-Bera normality test on a residual set.
///
/// Uses the biased skewness and biased excess kurtosis, matching
/// `scipy.stats.jarque_bera`. The p-value is Cephes `chdtrc(2, statistic)`,
/// which returns zero once its density factor `(statistic/2) exp(-statistic/2)`
/// falls below `exp(-MAXLOG)`, for statistics above about 1432.7. Needs at
/// least two residuals.
pub fn jarque_bera(x: &[f64]) -> Result<JarqueBera, NormalityError> {
    validate_sample(x, 2)?;
    let n = x.len();
    let mean = pairwise_sum(n, &|i| x[i]) / n as f64;
    let centered = central_moments(n, |i| x[i] - mean);
    let statistic = |m: CentralMoments| {
        let s = m.skewness(n, true)?;
        let k = m.kurtosis(n, true, true)?;
        Some(n as f64 / 6.0 * (s * s + k * k / 4.0))
    };
    let statistic = statistic(centered)
        .or_else(|| statistic(normalized_moments(x).0))
        .ok_or(NormalityError::NonFinite)?;
    let p_value = chi_square_two_survival(statistic);
    Ok(JarqueBera { statistic, p_value })
}

/// Shapiro-Wilk normality test on a residual set.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShapiroWilk {
    /// The Shapiro-Wilk `W` statistic in `(0, 1]`; closer to one is more
    /// Gaussian.
    pub w: f64,
    /// Upper-tail p-value for the null hypothesis of normality.
    pub p_value: f64,
}

/// Evaluates a polynomial `c[0] + c[1] * x + ... + c[k] * x^k` by Horner's rule.
#[inline]
fn eval_poly(x: f64, coeffs: &[f64]) -> f64 {
    coeffs.iter().rev().copied().fold(0.0, |acc, c| acc * x + c)
}

/// Normalizes a sorted, non-constant sample in place by shifting by its median
/// and scaling by an exact power of two so every value lies in `[-1, 1]`.
///
/// Exact power-of-two scaling preserves location and scale invariance of `W`
/// across subnormal and near-`f64::MAX` inputs without introducing rounding.
fn normalize_sorted_sample_in_place(y: &mut [f64]) {
    let n = y.len();
    let mid = y[n / 2];
    let max_dev = (y[n - 1] - mid).abs().max((y[0] - mid).abs());
    if max_dev.is_finite() {
        let (_, exp) = libm::frexp(max_dev);
        if (-1022..=1023).contains(&-exp) {
            let scale = libm::scalbn(1.0, -exp);
            for v in y.iter_mut() {
                *v = (*v - mid) * scale;
            }
        } else {
            for v in y.iter_mut() {
                *v = libm::scalbn(*v - mid, -exp);
            }
        }
    } else {
        // Range overflowed f64::MAX: scale down by 1/4 first (exact for large values).
        let mid_scaled = libm::scalbn(mid, -2);
        let lo = libm::scalbn(y[0], -2) - mid_scaled;
        let hi = libm::scalbn(y[n - 1], -2) - mid_scaled;
        let (_, exp) = libm::frexp(hi.abs().max(lo.abs()));
        for v in y.iter_mut() {
            *v = libm::scalbn(libm::scalbn(*v, -2) - mid_scaled, -exp);
        }
    }
}

/// Shapiro-Wilk `W` test for normality on a residual set.
///
/// Computes the test statistic `W = (sum_i a_i x_(i))^2 / sum_i (x_i - xbar)^2`
/// and its null p-value using:
///
/// - For `n = 3`: the exact weights `a_3 = -a_1 = 1/sqrt(2)`, `a_2 = 0` and
///   exact distribution `p = (6/pi) * (asin(sqrt(W)) - pi/3)` on `[3/4, 1]`
///   (Shapiro and Wilk, "An analysis of variance test for normality (complete
///   samples)", 1965).
/// - For `n >= 4`: Blom's expected normal order scores
///   `m_i = Phi^{-1}((i - 3/8) / (n + 1/4))`, Royston's quintic polynomial
///   approximations for `a_n` (`n >= 4`) and `a_{n-1}` (`n >= 6`), and
///   Royston's normalizing transformation (`4 <= n <= 11` and `n >= 12`)
///   (Royston, "Approximating the Shapiro-Wilk W-test for non-normality",
///   1992), with normal quantiles and upper-tail probabilities from the
///   crate's own functions.
///
/// Requires at least three finite residuals with non-zero range.
pub fn shapiro_wilk(x: &[f64]) -> Result<ShapiroWilk, NormalityError> {
    // Stack workspace limits avoiding heap allocation and large stack zeroes
    // for small and medium samples.
    const SMALL_STACK_N: usize = 16;
    const MEDIUM_STACK_N: usize = 128;

    let n = x.len();
    if n < 3 {
        return Err(NormalityError::InsufficientData { need: 3, got: n });
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(NormalityError::NonFinite);
    }

    // Exact n = 3 statistic and distribution (Shapiro and Wilk 1965).
    if n == 3 {
        let mut y = [x[0], x[1], x[2]];
        if y[0] > y[1] {
            y.swap(0, 1);
        }
        if y[1] > y[2] {
            y.swap(1, 2);
            if y[0] > y[1] {
                y.swap(0, 1);
            }
        }
        if y[0] == y[2] {
            return Err(NormalityError::ZeroRange);
        }
        normalize_sorted_sample_in_place(&mut y);
        let g1 = y[1] - y[0];
        let g2 = y[2] - y[1];
        let d = y[2] - y[0];
        let e = g1 - g2;
        let denom = 3.0 * d * d + e * e;
        let w = (3.0 * d * d / denom).clamp(0.75, 1.0);
        let min_gap = g1.min(g2);
        let p_value = if min_gap == 0.0 {
            0.0
        } else if e == 0.0 {
            1.0
        } else {
            // asin(sqrt(W)) - pi/3 = asin(sqrt(3) * min(g1, g2) / sqrt(3 d^2 + e^2))
            let sin_alpha = (libm::sqrt(3.0) * min_gap / libm::sqrt(denom)).min(0.5);
            (6.0 / core::f64::consts::PI * libm::asin(sin_alpha)).clamp(0.0, 1.0)
        };
        return Ok(ShapiroWilk { w, p_value });
    }

    let k = n / 2;
    if n <= SMALL_STACK_N {
        let mut y = [0.0_f64; SMALL_STACK_N];
        let mut a = [0.0_f64; SMALL_STACK_N / 2];
        shapiro_wilk_n4_plus(x, &mut y[..n], &mut a[..k])
    } else if n <= MEDIUM_STACK_N {
        let mut y = [0.0_f64; MEDIUM_STACK_N];
        let mut a = [0.0_f64; MEDIUM_STACK_N / 2];
        shapiro_wilk_n4_plus(x, &mut y[..n], &mut a[..k])
    } else {
        let mut heap_buf = vec![0.0_f64; n + k];
        let (y, a) = heap_buf.split_at_mut(n);
        shapiro_wilk_n4_plus(x, y, a)
    }
}

fn shapiro_wilk_n4_plus(
    x: &[f64],
    y: &mut [f64],
    a_hi: &mut [f64],
) -> Result<ShapiroWilk, NormalityError> {
    // Polynomial coefficients for a_n and a_{n-1} in u = 1 / sqrt(n)
    // (Royston 1992, coefficient approximation).
    const COEFF_AN: [f64; 6] = [
        0.0, 0.221_157, -0.147_981, -2.071_190, 4.434_685, -2.706_056,
    ];
    const COEFF_ANM1: [f64; 6] = [
        0.0, 0.042_981, -0.293_762, -1.752_461, 5.682_633, -3.582_633,
    ];
    // Normalizing transformation coefficients (Royston 1992).
    const SMALL_MU: [f64; 4] = [0.5440, -0.399_78, 0.025_054, -0.000_671_4];
    const SMALL_LOG_SIGMA: [f64; 4] = [1.3822, -0.778_57, 0.062_767, -0.002_032_2];
    const LARGE_MU: [f64; 4] = [-1.5861, -0.310_82, -0.083_751, 0.003_891_5];
    const LARGE_LOG_SIGMA: [f64; 3] = [-0.4803, -0.082_676, 0.003_030_2];

    let n = x.len();
    let k = n / 2;
    y.copy_from_slice(x);
    y.sort_unstable_by(|a, b| {
        if a < b {
            core::cmp::Ordering::Less
        } else if a > b {
            core::cmp::Ordering::Greater
        } else {
            core::cmp::Ordering::Equal
        }
    });
    if y[0] == y[n - 1] {
        return Err(NormalityError::ZeroRange);
    }

    normalize_sorted_sample_in_place(y);

    let nf = n as f64;

    // Upper-half Blom scores m_{n - j} = Phi^{-1}(1 - (j + 5/8) / (n + 1/4)) > 0,
    // computed in place and then scaled into the Shapiro-Wilk weights a_{n - j}.
    let denom_n = nf + 0.25;
    for (j, slot) in a_hi.iter_mut().enumerate() {
        let p = (j as f64 + 0.625) / denom_n;
        *slot = normal_isf(p).ok_or(NormalityError::NonFinite)?;
    }

    let m0 = a_hi[0];
    let m_sq = 2.0 * pairwise_sum(k, &|j| a_hi[j] * a_hi[j]);
    let sqrt_m_sq = libm::sqrt(m_sq);
    let u = 1.0 / libm::sqrt(nf);

    let c_n = m0 / sqrt_m_sq;
    let a_n = c_n + eval_poly(u, &COEFF_AN);

    if n <= 5 {
        let phi = (m_sq - 2.0 * m0 * m0) / (1.0 - 2.0 * a_n * a_n);
        let inv_sqrt_phi = 1.0 / libm::sqrt(phi);
        a_hi[0] = a_n;
        for slot in &mut a_hi[1..] {
            *slot *= inv_sqrt_phi;
        }
    } else {
        let m1 = a_hi[1];
        let c_nm1 = m1 / sqrt_m_sq;
        let a_nm1 = c_nm1 + eval_poly(u, &COEFF_ANM1);
        let phi =
            (m_sq - 2.0 * m0 * m0 - 2.0 * m1 * m1) / (1.0 - 2.0 * a_n * a_n - 2.0 * a_nm1 * a_nm1);
        let inv_sqrt_phi = 1.0 / libm::sqrt(phi);
        a_hi[0] = a_n;
        a_hi[1] = a_nm1;
        for slot in &mut a_hi[2..] {
            *slot *= inv_sqrt_phi;
        }
    }

    let mean = pairwise_sum(n, &|i| y[i]) / nf;
    let s = pairwise_sum(n, &|i| {
        let d = y[i] - mean;
        d * d
    });
    let b = pairwise_sum(k, &|j| a_hi[j] * (y[n - 1 - j] - y[j]));
    let a_norm_sq = 2.0 * pairwise_sum(k, &|j| a_hi[j] * a_hi[j]);
    let b_proj = b / a_norm_sq;

    // 1 - W = ||(y - mean) - b_proj * a||^2 / ||y - mean||^2 avoids
    // cancellation near W = 1.
    let mut res_sq = pairwise_sum(k, &|j| {
        let lo = (y[j] - mean) + b_proj * a_hi[j];
        let hi = (y[n - 1 - j] - mean) - b_proj * a_hi[j];
        lo * lo + hi * hi
    });
    if n % 2 == 1 {
        let mid_c = y[k] - mean;
        res_sq += mid_c * mid_c;
    }

    let one_minus_w = (res_sq / s).clamp(0.0, 1.0);
    let w = if one_minus_w <= 0.5 {
        1.0 - one_minus_w
    } else {
        (b * b / (a_norm_sq * s)).clamp(0.0, 1.0)
    };

    let p_value = if one_minus_w == 0.0 {
        1.0
    } else if n <= 11 {
        let log_one_minus_w = libm::log(one_minus_w);
        let gamma = 0.459 * nf - 2.273;
        if log_one_minus_w >= gamma {
            0.0
        } else {
            let wt = -libm::log(gamma - log_one_minus_w);
            let mu = eval_poly(nf, &SMALL_MU);
            let sigma = libm::exp(eval_poly(nf, &SMALL_LOG_SIGMA));
            normal_q((wt - mu) / sigma)
        }
    } else {
        let ln_n = libm::log(nf);
        let log_one_minus_w = libm::log(one_minus_w);
        let mu = eval_poly(ln_n, &LARGE_MU);
        let sigma = libm::exp(eval_poly(ln_n, &LARGE_LOG_SIGMA));
        normal_q((log_one_minus_w - mu) / sigma)
    };

    if !w.is_finite() || !p_value.is_finite() {
        return Err(NormalityError::NonFinite);
    }

    Ok(ShapiroWilk { w, p_value })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(sidereon_repo_tests)]
    use serde_json::Value;

    #[cfg(sidereon_repo_tests)]
    fn bits(value: &Value) -> u64 {
        u64::from_str_radix(value.as_str().unwrap(), 16).unwrap()
    }

    #[cfg(sidereon_repo_tests)]
    fn samples(case: &Value) -> Vec<f64> {
        case["values"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| f64::from_bits(bits(v)))
            .collect()
    }

    #[cfg(sidereon_repo_tests)]
    fn reference() -> Value {
        serde_json::from_str(include_str!("../../tests/fixtures/normality.json")).unwrap()
    }

    #[test]
    #[cfg(sidereon_repo_tests)]
    fn normality_matches_scipy_bits() {
        use sha2::{Digest, Sha256};

        let doc = reference();
        let prov = &doc["provenance"];
        assert!(
            prov.get("shapiro_wilk").is_none(),
            "tolerance-checked shapiro_wilk comparison is separated from normality.json"
        );
        assert_eq!(
            prov["scipy"].as_str(),
            prov["chi_square_tail"]["scipy_version"].as_str(),
            "normality.json scipy versions must match"
        );
        let gen_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures-generators");
        for (file, field) in [
            ("statistics_reference.py", "statistics_reference_sha256"),
            ("cephes_reference.py", "cephes_reference_sha256"),
        ] {
            let bytes = std::fs::read(gen_dir.join(file)).expect("read generator helper");
            let digest: String = Sha256::digest(&bytes)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            assert_eq!(
                prov["chi_square_tail"][field].as_str(),
                Some(digest.as_str()),
                "normality.json {field} must match {file}"
            );
        }

        for case in doc["cases"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let x = samples(case);
            let check = |field: &str, actual: f64, expected: &serde_json::Value| {
                assert_eq!(actual.to_bits(), bits(expected), "{name} {field}: {actual}");
            };
            for (i, bias) in [true, false].into_iter().enumerate() {
                check("skew", skewness(&x, bias).unwrap(), &case["skew"][i]);
                for (j, fisher) in [true, false].into_iter().enumerate() {
                    if !bias && x.len() < 4 {
                        continue;
                    }
                    let expected = &case["kurtosis"][i][j];
                    check("kurtosis", kurtosis(&x, fisher, bias).unwrap(), expected);
                    let m = moments(&x, fisher, bias).unwrap();
                    check("moments.mean", m.mean, &case["mean"]);
                    check("moments.variance", m.variance, &case["variance"]);
                    check("moments.skewness", m.skewness, &case["skew"][i]);
                    check("moments.kurtosis", m.kurtosis_excess, expected);
                }
            }
            let jb = jarque_bera(&x).unwrap();
            check(
                "jarque_bera.statistic",
                jb.statistic,
                &case["jarque_bera"][0],
            );
            check("jarque_bera.p_value", jb.p_value, &case["jarque_bera"][1]);
        }
        // The Jarque-Bera tails include a subnormal and the Cephes zero.
        let tail = |name: &str| {
            let case = doc["cases"]
                .as_array()
                .unwrap()
                .iter()
                .find(|case| case["name"] == name)
                .unwrap();
            f64::from_bits(bits(&case["jarque_bera"][1]))
        };
        assert!(tail("tail_subnormal") > 0.0 && tail("tail_subnormal") < f64::MIN_POSITIVE);
        assert_eq!(tail("tail_zero").to_bits(), 0);
    }

    /// Compares `shapiro_wilk` on every sample set in `normality.json` (plus
    /// the rescaled base sample) against 100-digit arithmetic from the
    /// published equations (`<= 1e-14`) and against `scipy.stats.shapiro`
    /// (SciPy 1.18.1) within `1e-14` in `W` and `1e-12` in `p_value`.
    #[test]
    #[cfg(sidereon_repo_tests)]
    fn shapiro_wilk_matches_scipy_within_tolerance() {
        const EXPECTED: &[(&str, f64, f64, f64, f64)] = &[
            (
                "residuals_a",
                9.760_100_117_114_072e-1,
                9.349_583_655_477_648e-1,
                9.760_100_117_114_072e-1,
                9.349_583_655_477_645e-1,
            ),
            (
                "residuals_b",
                9.773_113_095_849_64e-1,
                9.706_201_224_239_069e-1,
                9.773_113_095_849_641e-1,
                9.706_201_224_239_078e-1,
            ),
            (
                "three",
                9.825_581_395_348_837e-1,
                7.470_303_510_341_686e-1,
                9.825_581_395_348_837e-1,
                7.470_303_510_341_689e-1,
            ),
            (
                "three_at_lower_bound",
                0.75,
                0.0,
                7.500_000_000_000_001e-1,
                1.110_223_024_625_156_5e-16,
            ),
            (
                "five",
                9.761_331_702_000_356e-1,
                9.129_515_444_649_956e-1,
                9.761_331_702_000_353e-1,
                9.129_515_444_649_934e-1,
            ),
            (
                "six",
                9.842_994_187_211_487e-1,
                9.708_255_281_064_354e-1,
                9.842_994_187_211_487e-1,
                9.708_255_281_064_351e-1,
            ),
            (
                "symmetric",
                9.884_251_449_766_366e-1,
                9.849_858_950_987_809e-1,
                9.884_251_449_766_362e-1,
                9.849_858_950_987_799e-1,
            ),
            (
                "long",
                9.309_489_467_395_292e-1,
                1.379_433_720_725_537_4e-9,
                9.309_489_467_395_293e-1,
                1.379_433_720_725_550_2e-9,
            ),
            (
                "tail_normal",
                2.019_294_310_033_151_5e-1,
                9.047_242_060_120_823e-13,
                2.019_294_310_033_15e-1,
                9.047_242_060_120_762e-13,
            ),
            (
                "tail_subnormal",
                1.990_153_546_969_762e-1,
                8.564_893_303_275_133e-13,
                1.990_153_546_969_761_8e-1,
                8.564_893_303_275_031e-13,
            ),
            (
                "tail_zero",
                1.988_258_983_677_076e-1,
                8.534_481_383_354_813e-13,
                1.988_258_983_677_074_8e-1,
                8.534_481_383_354_659e-13,
            ),
        ];

        let doc = reference();
        let cases = doc["cases"].as_array().unwrap();
        assert_eq!(cases.len(), EXPECTED.len());
        for &(name, mp_w, mp_p, scipy_w, scipy_p) in EXPECTED {
            let case = cases
                .iter()
                .find(|c| c["name"].as_str() == Some(name))
                .unwrap_or_else(|| panic!("missing case {name}"));
            let sw = shapiro_wilk(&samples(case)).unwrap();
            assert!(
                (sw.w - mp_w).abs() <= 1e-14,
                "{name} W vs mpmath: got={} mp={mp_w}",
                sw.w
            );
            assert!(
                (sw.p_value - mp_p).abs() <= 1e-14,
                "{name} p vs mpmath: got={} mp={mp_p}",
                sw.p_value
            );
            assert!(
                (sw.w - scipy_w).abs() <= 1e-14,
                "{name} W vs scipy: got={} scipy={scipy_w}",
                sw.w
            );
            assert!(
                (sw.p_value - scipy_p).abs() <= 1e-12,
                "{name} p vs scipy: got={} scipy={scipy_p}",
                sw.p_value
            );
        }
    }

    #[test]
    #[cfg(sidereon_repo_tests)]
    fn statistics_survive_an_unrepresentable_second_moment() {
        let doc = reference();
        // scipy.stats.shapiro (SciPy 1.18.1) on [1, 2, 3, 4, 6, 12].
        const SCIPY_RESCALED_W: f64 = 8.649_719_682_957_96e-1;
        const SCIPY_RESCALED_P: f64 = 2.068_875_522_720_569_6e-1;
        let base_sw = shapiro_wilk(&[1.0, 2.0, 3.0, 4.0, 6.0, 12.0]).unwrap();
        assert!((base_sw.w - SCIPY_RESCALED_W).abs() <= 1e-14);
        assert!((base_sw.p_value - SCIPY_RESCALED_P).abs() <= 1e-12);

        for case in doc["rescaled_cases"].as_array().unwrap() {
            let x = samples(case);
            let jb = jarque_bera(&x).unwrap();
            for (actual, expected, offset) in [
                (skewness(&x, true).unwrap(), &case["skew"], 0.0),
                (kurtosis(&x, true, true).unwrap(), &case["kurtosis"], 3.0),
                (jb.statistic, &case["jarque_bera"][0], 0.0),
                (jb.p_value, &case["jarque_bera"][1], 0.0),
            ] {
                let expected = f64::from_bits(bits(expected));
                // The binary64 moments underflow or overflow. For these six
                // samples, 64 roundings cover the reduction, the moment
                // ratios and the tail. Excess kurtosis inherits the error of
                // the Pearson ratio before subtraction.
                let u = f64::EPSILON / 2.0;
                let bound = (64.0 * u / (1.0 - 64.0 * u)) * (expected.abs() + offset).max(1.0);
                assert!((actual - expected).abs() <= bound);
            }
            // Power-of-two rescaling preserves every normalized order statistic
            // bit for bit.
            let sw = shapiro_wilk(&x).unwrap();
            assert_eq!(sw.w.to_bits(), base_sw.w.to_bits());
            assert_eq!(sw.p_value.to_bits(), base_sw.p_value.to_bits());
        }

        // Overflowing range and subnormal samples stay finite and scale-invariant.
        let base_three = shapiro_wilk(&[-1.0, 0.0, 1.0]).unwrap();
        let huge_three = shapiro_wilk(&[-1e308, 0.0, 1e308]).unwrap();
        assert_eq!(huge_three.w, 1.0);
        assert_eq!(huge_three.p_value, 1.0);
        assert_eq!(huge_three, base_three);

        let subnormal_three =
            shapiro_wilk(&[f64::from_bits(1), f64::from_bits(2), f64::from_bits(3)]).unwrap();
        assert_eq!(subnormal_three.w, 1.0);
        assert_eq!(subnormal_three.p_value, 1.0);

        let huge_asym = shapiro_wilk(&[-1e308, -1e308, 1e308]).unwrap();
        assert_eq!(huge_asym.w, 0.75);
        assert_eq!(huge_asym.p_value, 0.0);
    }

    fn dyadic_sample(n: usize) -> Vec<f64> {
        let mut out = Vec::with_capacity(n);
        let mut state: u64 = 0x1234_5678_9abc_def1;
        for _ in 0..n {
            let mut acc: i64 = 0;
            for _ in 0..6 {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                acc += (((state >> 32) & 0xFFFF) as i64) - 32_768;
            }
            out.push(acc as f64 / 65_536.0);
        }
        out
    }

    /// Verifies `shapiro_wilk` against high-precision arithmetic from Shapiro
    /// and Wilk (1965, exact `n = 3` distribution) and Royston (1992,
    /// coefficient approximation and normalizing transformation) across the full
    /// sample-size range (`n = 3` through `n = 6000`, covering every regime
    /// boundary `3, 4, 5, 6, 11, 12, 2000, 5000`) and compares against
    /// `scipy.stats.shapiro` within `1e-14` (`W`) and `1e-12` (`p_value`).
    #[test]
    fn shapiro_wilk_matches_published_equations_at_high_precision() {
        const CASES: &[(usize, f64, f64, f64, f64)] = &[
            (
                3,
                9.570_110_024_731_9e-1,
                6.011_203_062_552_746e-1,
                9.570_110_024_731_903e-1,
                6.011_203_062_552_75e-1,
            ),
            (
                4,
                8.345_423_329_200_465e-1,
                1.799_579_875_304_292e-1,
                8.345_423_329_200_468e-1,
                1.799_579_875_304_296_3e-1,
            ),
            (
                5,
                7.742_992_878_359_91e-1,
                4.920_422_966_012_358e-2,
                7.742_992_878_359_91e-1,
                4.920_422_966_012_347e-2,
            ),
            (
                6,
                8.528_279_895_104_915e-1,
                1.658_846_063_915_763_7e-1,
                8.528_279_895_104_913e-1,
                1.658_846_063_915_756e-1,
            ),
            (
                7,
                9.102_420_533_731_96e-1,
                3.975_525_789_615_514e-1,
                9.102_420_533_731_961e-1,
                3.975_525_789_615_515e-1,
            ),
            (
                11,
                9.401_376_313_920_612e-1,
                5.221_175_774_179_708e-1,
                9.401_376_313_920_605e-1,
                5.221_175_774_179_627e-1,
            ),
            (
                12,
                9.237_306_828_939_185e-1,
                3.183_507_510_217_626e-1,
                9.237_306_828_939_182e-1,
                3.183_507_510_217_601_4e-1,
            ),
            (
                20,
                9.493_564_713_494_008e-1,
                3.574_272_570_540_058e-1,
                9.493_564_713_494_008e-1,
                3.574_272_570_540_066e-1,
            ),
            (
                50,
                9.749_460_901_958_333e-1,
                3.632_248_641_300_165e-1,
                9.749_460_901_958_33e-1,
                3.632_248_641_300_049e-1,
            ),
            (
                257,
                9.944_324_305_343_242e-1,
                4.684_192_837_369_088e-1,
                9.944_324_305_343_236e-1,
                4.684_192_837_368_165e-1,
            ),
            (
                1000,
                9.967_090_677_228_977e-1,
                3.527_576_646_929_115e-2,
                9.967_090_677_228_976e-1,
                3.527_576_646_928_526e-2,
            ),
            (
                2000,
                9.979_768_137_541_585e-1,
                1.299_228_680_098_245_3e-2,
                9.979_768_137_541_584e-1,
                1.299_228_680_097_874_7e-2,
            ),
            (
                5000,
                9.992_137_375_712_28e-1,
                2.360_268_365_673_403e-2,
                9.992_137_375_712_279e-1,
                2.360_268_365_671_221e-2,
            ),
            (
                6000,
                9.992_699_885_096_544e-1,
                1.298_569_107_012_840_9e-2,
                9.992_699_885_096_545e-1,
                1.298_569_107_013_802_1e-2,
            ),
        ];

        for &(n, exp_w, exp_p, scipy_w, scipy_p) in CASES {
            let sample = dyadic_sample(n);
            let got = shapiro_wilk(&sample).expect("valid Shapiro-Wilk sample");
            // High-precision published-equation bounds.
            assert!(
                (got.w - exp_w).abs() <= 1e-14,
                "n={n} W vs mpmath: got={:.17e} exp={exp_w:.17e}",
                got.w
            );
            assert!(
                (got.p_value - exp_p).abs() <= 1e-12,
                "n={n} p vs mpmath: got={:.17e} exp={exp_p:.17e}",
                got.p_value
            );
            // Comparison with scipy.stats.shapiro within stated tolerance.
            assert!(
                (got.w - scipy_w).abs() <= 1e-14,
                "n={n} W vs scipy: got={:.17e} scipy={scipy_w:.17e}",
                got.w
            );
            assert!(
                (got.p_value - scipy_p).abs() <= 1e-12,
                "n={n} p vs scipy: got={:.17e} scipy={scipy_p:.17e}",
                got.p_value
            );
        }

        // Exact n = 3 boundaries and near-boundary stability.
        let lb = shapiro_wilk(&[1.0, 1.0, 2.0]).unwrap();
        assert_eq!(lb.w, 0.75);
        assert_eq!(lb.p_value, 0.0);

        let ub = shapiro_wilk(&[0.0, 1.0, 2.0]).unwrap();
        assert_eq!(ub.w, 1.0);
        assert_eq!(ub.p_value, 1.0);

        let near_lb = shapiro_wilk(&[0.0, 1e-12, 1.0]).unwrap();
        assert!((near_lb.w - 7.500_000_000_007_5e-1).abs() <= 1e-15);
        assert!((near_lb.p_value - 1.653_986_686_266_203_2e-12).abs() <= 1e-24);

        let near_ub = shapiro_wilk(&[0.0, 0.5 + 1e-12, 1.0]).unwrap();
        assert_eq!(near_ub.w, 1.0);
        assert!((near_ub.p_value - 9.999_999_999_977_948e-1).abs() <= 1e-15);

        let near_ub_13 = shapiro_wilk(&[0.0, 0.5 + 1e-13, 1.0]).unwrap();
        assert_eq!(near_ub_13.w, 1.0);
        assert!((near_ub_13.p_value - 9.999_999_999_997_794e-1).abs() <= 1e-15);

        let huge_tiny_gap = shapiro_wilk(&[-1e308, -1e308 + 1e292, 1e308]).unwrap();
        assert_eq!(huge_tiny_gap.w, 0.75);
        assert!((huge_tiny_gap.p_value - 1.650_546_649_941_096_9e-16).abs() <= 1e-30);

        // Heavily tied / skewed edge cases across the n = 4..=5000 boundaries.
        let tied4 = shapiro_wilk(&[0.0, 0.0, 0.0, 1.0]).unwrap();
        assert!((tied4.w - 6.297_762_649_137_074e-1).abs() <= 1e-15);
        assert!((tied4.p_value - 1.240_725_931_977_276e-3).abs() <= 1e-15);

        let skewed11 =
            shapiro_wilk(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 10.0]).unwrap();
        assert!((skewed11.w - 4.697_928_480_153_176e-1).abs() <= 1e-15);
        assert!((skewed11.p_value - 6.578_808_428_731_218e-7).abs() <= 1e-18);

        let skewed12 =
            shapiro_wilk(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 10.0]).unwrap();
        assert!((skewed12.w - 4.468_743_969_444_638_5e-1).abs() <= 1e-15);
        assert!((skewed12.p_value - 7.361_348_014_064_197e-6).abs() <= 1e-17);

        let mut tied5000 = vec![0.0; 5000];
        tied5000[4999] = 1.0;
        let sw_tied5000 = shapiro_wilk(&tied5000).unwrap();
        assert!((sw_tied5000.w - 3.015_775_503_300_012e-3).abs() <= 1e-15);
        assert!((sw_tied5000.p_value - 8.818_913_080_739_594e-96).abs() <= 1e-106);
    }

    #[test]
    fn rejects_degenerate_inputs() {
        assert_eq!(
            skewness(&[1.0, 1.0, 1.0], true),
            Err(NormalityError::ZeroVariance)
        );
        assert_eq!(
            shapiro_wilk(&[2.0, 2.0, 2.0]),
            Err(NormalityError::ZeroRange)
        );
        assert!(matches!(
            skewness(&[1.0, 2.0], false),
            Err(NormalityError::InsufficientData { need: 3, got: 2 })
        ));
        assert!(matches!(
            kurtosis(&[1.0, 2.0, 3.0], true, false),
            Err(NormalityError::InsufficientData { need: 4, got: 3 })
        ));
        assert_eq!(
            skewness(&[1.0, f64::NAN, 2.0], true),
            Err(NormalityError::NonFinite)
        );
        assert!(matches!(
            shapiro_wilk(&[]),
            Err(NormalityError::InsufficientData { need: 3, got: 0 })
        ));
        assert!(matches!(
            shapiro_wilk(&[1.0]),
            Err(NormalityError::InsufficientData { need: 3, got: 1 })
        ));
        assert!(matches!(
            shapiro_wilk(&[1.0, 2.0]),
            Err(NormalityError::InsufficientData { need: 3, got: 2 })
        ));
        assert_eq!(
            shapiro_wilk(&[1.0, f64::NAN, 2.0]),
            Err(NormalityError::NonFinite)
        );
        assert_eq!(
            shapiro_wilk(&[1.0, f64::INFINITY, 2.0]),
            Err(NormalityError::NonFinite)
        );
        assert_eq!(
            shapiro_wilk(&[1.0, f64::NEG_INFINITY, 2.0]),
            Err(NormalityError::NonFinite)
        );
        assert_eq!(
            shapiro_wilk(&[1e308, 1e308, 1e308]),
            Err(NormalityError::ZeroRange)
        );
    }
}
