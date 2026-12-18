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
//! - [`shapiro_wilk`] follows SciPy's `swilk` routine for Royston's Remark
//!   AS R94 (1995).

use crate::astro::math::cephes::chi_square_two_survival;
use crate::astro::math::netlib::pairwise_sum;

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
            #[allow(clippy::disallowed_methods)] // constant exponent
            let adjusted = 1.0 / (nf - 2.0) / (nf - 3.0) * (ratio - 3.0 * (nf - 1.0).powi(2)) + 3.0;
            adjusted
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

// --- Royston AS R94 (1995) Shapiro-Wilk, double-precision port -------------

const SW_C1: [f64; 6] = [
    0.,
    0.221157,
    -0.147981,
    -0.207119e1,
    0.4434685e1,
    -0.2706056e1,
];
const SW_C2: [f64; 6] = [
    0.,
    0.42981e-1,
    -0.293762,
    -0.1752461e1,
    0.5682633e1,
    -0.3582633e1,
];
const SW_C3: [f64; 4] = [0.5440, -0.39978, 0.25054e-1, -0.6714e-3];
const SW_C4: [f64; 4] = [0.13822e1, -0.77857, 0.62767e-1, -0.20322e-2];
const SW_C5: [f64; 4] = [-0.15861e1, -0.31082, -0.83751e-1, 0.38915e-2];
const SW_C6: [f64; 3] = [-0.4803, -0.82676e-1, 0.30302e-2];
const SW_G: [f64; 2] = [-0.2273e1, 0.459];
const SW_SMALL: f64 = 1e-19;

/// Horner polynomial evaluation matching AS R94's `poly`:
/// `c[0] + x*(c[1] + x*(c[2] + ...))`.
fn sw_poly(c: &[f64], x: f64) -> f64 {
    let nord = c.len();
    let mut res = c[0];
    if nord == 1 {
        return res;
    }
    let mut p = x * c[nord - 1];
    for j in (1..nord - 1).rev() {
        p = (p + c[j]) * x;
    }
    res += p;
    res
}

/// AS 66 upper-tail probability for the standard normal distribution.
fn sw_alnorm(x: f64) -> f64 {
    let z = x.abs();
    let upper = x > 0.0;
    if z.is_nan() || z > if upper { 38.0 } else { 7.0 } {
        return if upper { 0.0 } else { 1.0 };
    }
    let y = 0.5 * z * z;
    let p = if z <= 1.28 {
        let denominator = y + 5.75885480458
            - 29.8213557808 / (y + 2.62433121679 + 48.6959930692 / (y + 5.92885724438));
        0.5 - z * (0.398942280444 - 0.399903438504 * y / denominator)
    } else {
        let inner = z + 4.8385912808
            - 15.1508972451 / (z + 0.742380924027 + 30.789933034 / (z + 3.99019417011));
        let denominator = z - 3.8052e-8
            + 1.00000615302
                / (z + 3.98064794e-4
                    + 1.98615381364 / (z - 0.151679116635 + 5.29330324926 / inner));
        0.398942280385 * libm::exp(-y) / denominator
    };
    if upper {
        p
    } else {
        1.0 - p
    }
}

/// Inverse standard-normal CDF (AS 111 rational approximation), the `ppnd`
/// helper from the `scipy` Shapiro-Wilk translation.
fn sw_ppnd(p: f64) -> f64 {
    const A0: f64 = 2.50662823884;
    const A1: f64 = -18.61500062529;
    const A2: f64 = 41.39119773534;
    const A3: f64 = -25.44106049637;
    const B1: f64 = -8.47351093090;
    const B2: f64 = 23.08336743743;
    const B3: f64 = -21.06224101826;
    const B4: f64 = 3.13082909833;
    const C0: f64 = -2.78718931138;
    const C1: f64 = -2.29796479134;
    const C2: f64 = 4.85014127135;
    const C3: f64 = 2.32121276858;
    const D1: f64 = 3.54388924762;
    const D2: f64 = 1.63706781897;
    const SPLIT: f64 = 0.42;

    let q = p - 0.5;
    if q.abs() <= SPLIT {
        let r = q * q;
        let temp = q * (((A3 * r + A2) * r + A1) * r + A0);
        return temp / ((((B4 * r + B3) * r + B2) * r + B1) * r + 1.0);
    }
    let mut r = if q > 0.0 { 1.0 - p } else { p };
    if r > 0.0 {
        r = (-libm::log(r)).sqrt();
    } else {
        return 0.0;
    }
    let temp = (((C3 * r + C2) * r + C1) * r + C0) / ((D2 * r + D1) * r + 1.0);
    if q < 0.0 {
        -temp
    } else {
        temp
    }
}

/// Shapiro-Wilk W test for normality, using Royston's Remark AS R94 (1995).
///
/// Needs at least three residuals. Returns [`NormalityError::ZeroRange`] when
/// every residual is equal. For `n > 5000`, the statistic remains reliable
/// but the p-value approximation degrades.
pub fn shapiro_wilk(x: &[f64]) -> Result<ShapiroWilk, NormalityError> {
    let n = x.len();
    if n < 3 {
        return Err(NormalityError::InsufficientData { need: 3, got: n });
    }
    for &v in x {
        if !v.is_finite() {
            return Err(NormalityError::NonFinite);
        }
    }

    let mut y = x.to_vec();
    y.sort_by(f64::total_cmp);
    if y[0] == y[n - 1] {
        return Err(NormalityError::ZeroRange);
    }
    let shift = x[n / 2];
    let normal = ((y[n - 1] - shift) - (y[0] - shift)).is_finite();
    for v in &mut y {
        *v = if normal {
            *v - shift
        } else {
            *v * 0.25 - shift * 0.25
        };
    }
    let range = y[n - 1] - y[0];

    let mut a = vec![0.0_f64; n / 2];
    if n == 3 {
        a[0] = std::f64::consts::FRAC_1_SQRT_2;
    } else {
        let an = n as f64;
        let an25 = an + 0.25;
        let mut summ2 = 0.0;
        for (i, coefficient) in a.iter_mut().enumerate() {
            *coefficient = sw_ppnd(((i + 1) as f64 - 0.375) / an25);
            summ2 += *coefficient * *coefficient;
        }
        summ2 *= 2.0;
        let ssumm2 = summ2.sqrt();
        let rsn = 1.0 / an.sqrt();
        let a1 = sw_poly(&SW_C1, rsn) - a[0] / ssumm2;

        let (offset, fac) = if n > 5 {
            let a2 = -a[1] / ssumm2 + sw_poly(&SW_C2, rsn);
            let fac = ((summ2 - 2.0 * (a[0] * a[0]) - 2.0 * (a[1] * a[1]))
                / (1.0 - 2.0 * (a1 * a1) - 2.0 * (a2 * a2)))
                .sqrt();
            a[1] = a2;
            (2, fac)
        } else {
            let fac = ((summ2 - 2.0 * (a[0] * a[0])) / (1.0 - 2.0 * (a1 * a1))).sqrt();
            (1, fac)
        };
        a[0] = a1;
        let factor = -1.0 / fac;
        for coefficient in &mut a[offset..] {
            *coefficient *= factor;
        }
    }

    let coeff = |i: usize, j: usize| -> f64 {
        let sign = if i < j { -1.0 } else { 1.0 };
        sign * a[i.min(j)]
    };

    let mut sa = -a[0];
    let mut sx = y[0] / range;
    for (i, &value) in y.iter().enumerate().skip(1) {
        let j = n - 1 - i;
        sx += value / range;
        if i != j {
            sa += coeff(i, j);
        }
    }
    sa /= n as f64;
    sx /= n as f64;

    let mut ssa = 0.0;
    let mut ssx = 0.0;
    let mut sax = 0.0;
    for (i, &value) in y.iter().enumerate() {
        let j = n - 1 - i;
        let asa = if i != j { coeff(i, j) - sa } else { -sa };
        let xsx = value / range - sx;
        ssa += asa * asa;
        ssx += xsx * xsx;
        sax += asa * xsx;
    }
    let ssassx = (ssa * ssx).sqrt();
    let w1 = (ssassx - sax) * (ssassx + sax) / (ssa * ssx);
    if !w1.is_finite() {
        return Err(NormalityError::NonFinite);
    }
    let w = (1.0 - w1).min(1.0);
    let p_value = if n == 3 {
        if w < 0.75 {
            return Ok(ShapiroWilk {
                w: 0.75,
                p_value: 0.0,
            });
        }
        let pi6 = 6.0 / std::f64::consts::PI;
        (1.0 - pi6 * libm::acos(w.sqrt())).max(0.0)
    } else if w1 <= 0.0 {
        // Degenerate: W >= 1 (the residuals are essentially perfectly
        // Gaussian-ordered), so the null is not rejected.
        1.0
    } else {
        let an = n as f64;
        let mut y_t = libm::log(w1);
        let xx = libm::log(an);
        let (m, s);
        if n <= 11 {
            let gamma = sw_poly(&SW_G, an);
            if y_t >= gamma {
                return Ok(ShapiroWilk {
                    w,
                    p_value: SW_SMALL,
                });
            }
            y_t = -libm::log(gamma - y_t);
            m = sw_poly(&SW_C3, an);
            s = libm::exp(sw_poly(&SW_C4, an));
        } else {
            m = sw_poly(&SW_C5, xx);
            s = libm::exp(sw_poly(&SW_C6, xx));
        }
        sw_alnorm((y_t - m) / s)
    };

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
        let doc = reference();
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
            let sw = shapiro_wilk(&x).unwrap();
            check("shapiro_wilk.w", sw.w, &case["shapiro_wilk"][0]);
            check("shapiro_wilk.p_value", sw.p_value, &case["shapiro_wilk"][1]);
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

    #[test]
    #[cfg(sidereon_repo_tests)]
    fn statistics_survive_an_unrepresentable_second_moment() {
        let doc = reference();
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
            // Power-of-two rescaling preserves every normalized order statistic.
            let sw = shapiro_wilk(&x).unwrap();
            assert_eq!(sw.w.to_bits(), bits(&case["shapiro_wilk"][0]));
            assert_eq!(sw.p_value.to_bits(), bits(&case["shapiro_wilk"][1]));
        }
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
            shapiro_wilk(&[1.0, 2.0]),
            Err(NormalityError::InsufficientData { need: 3, got: 2 })
        ));
    }
}
