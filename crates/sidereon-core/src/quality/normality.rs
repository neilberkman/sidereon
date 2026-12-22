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
//!   coefficient approximation and normalizing transformation for `n >= 4`).
//!   Both results are the exact values of these equations, rounded once.

use crate::astro::math::cephes::chi_square_two_survival;
use crate::astro::math::netlib::pairwise_sum;

mod shapiro_wilk;
mod shapiro_wilk_tables;

pub use shapiro_wilk::{shapiro_wilk, ShapiroWilk};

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

    #[test]
    #[cfg(sidereon_repo_tests)]
    fn statistics_survive_an_unrepresentable_second_moment() {
        let doc = reference();
        // Its value is in shapiro_wilk_mpmath.json.
        let base_sw = shapiro_wilk(&[1.0, 2.0, 3.0, 4.0, 6.0, 12.0]).unwrap();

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
            // Scaling with a power of two does not change the exact results.
            let sw = shapiro_wilk(&x).unwrap();
            assert_eq!(sw.w.to_bits(), base_sw.w.to_bits());
            assert_eq!(sw.p_value.to_bits(), base_sw.p_value.to_bits());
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
