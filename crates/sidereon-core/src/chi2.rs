//! Chi-square quantiles and their error type.
use crate::validate;

/// Error from quality-control primitives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QualityError {
    /// Elevation must be finite, inside `[-90, 90]`, and yield finite variance.
    InvalidElevation,
    /// The C/N0 model was selected without a C/N0 value.
    MissingCn0,
    /// Variance-model parameters must be finite and non-negative.
    InvalidParameter,
    /// Probability must be strictly inside `(0, 1)`.
    InvalidProbability,
    /// RAIM system-count override must be positive.
    InvalidSystemCount,
    /// Chi-square degrees of freedom must be positive.
    InvalidDof,
    /// RAIM weights must be positive finite values.
    InvalidWeight,
    /// Reliability parameter must be positive finite or inside its valid interval,
    /// and the reliability results must be inside the binary64 range.
    InvalidReliabilityParameter,
    /// RAIM residuals must be finite and aligned with used satellites.
    InvalidResiduals,
    /// A linearized measurement set was empty, ragged, non-finite, carried
    /// fewer measurements than estimated state parameters, or named a
    /// measurement twice.
    InvalidDesign,
    /// The weighted normal matrix `H^T W H` was singular or rank deficient, so
    /// no protected state correction exists.
    SingularGeometry,
    /// [`RaimWeights::Solution`](crate::quality::RaimWeights::Solution) was selected for residuals that carry no
    /// variances.
    MissingVariances,
    /// Residual variances must be finite, strictly positive, and aligned with
    /// the used satellites.
    InvalidVariance,
}

impl core::fmt::Display for QualityError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidElevation => write!(f, "invalid elevation"),
            Self::MissingCn0 => write!(f, "missing C/N0"),
            Self::InvalidParameter => write!(f, "invalid quality parameter"),
            Self::InvalidProbability => write!(f, "invalid probability"),
            Self::InvalidSystemCount => write!(f, "invalid RAIM system count"),
            Self::InvalidDof => write!(f, "invalid degrees of freedom"),
            Self::InvalidWeight => write!(f, "invalid RAIM weight"),
            Self::InvalidReliabilityParameter => write!(f, "invalid reliability parameter"),
            Self::InvalidResiduals => write!(f, "invalid RAIM residuals"),
            Self::InvalidDesign => write!(f, "invalid linearized measurement design"),
            Self::SingularGeometry => write!(f, "singular or rank-deficient geometry"),
            Self::MissingVariances => write!(f, "residual variances are required"),
            Self::InvalidVariance => write!(f, "invalid residual variance"),
        }
    }
}

impl std::error::Error for QualityError {}

/// Chi-square inverse CDF using the Cephes incomplete-gamma inverse, falling
/// back to [`chi2_inv_accurate`] on non-finite arithmetic. With finite
/// intermediates, a zero density factor retains the Cephes seed.
///
/// Requires `p` in `[0, 1)` and `k > 0`. Returns zero at `p = 0`.
/// Invalid inputs return [`QualityError::InvalidProbability`] or
/// [`QualityError::InvalidDof`].
pub fn chi2_inv(p: f64, k: usize) -> Result<f64, QualityError> {
    chi2_cephes_or_accurate(p, k, false)
}

/// Chi-square inverse survival function using the Cephes upper gamma inverse,
/// falling back to [`chi2_isf_accurate`] on non-finite arithmetic. With finite
/// intermediates, a zero density factor retains the Cephes seed.
///
/// Requires `p` in `(0, 1]` and `k > 0`. Returns zero at `p = 1`.
/// Invalid inputs return [`QualityError::InvalidProbability`] or
/// [`QualityError::InvalidDof`].
pub fn chi2_isf(p: f64, k: usize) -> Result<f64, QualityError> {
    chi2_cephes_or_accurate(p, k, true)
}

/// Chi-square inverse CDF using the unguarded Cephes incomplete-gamma inverse,
/// including seed-only exits when the Cephes density factor underflows.
///
/// Requires `p` in `[0, 1)` and `k > 0`. Returns zero at `p = 0`.
/// Invalid inputs return [`QualityError::InvalidProbability`] or
/// [`QualityError::InvalidDof`].
pub fn chi2_inv_cephes(p: f64, k: usize) -> Result<f64, QualityError> {
    if chi2_zero_endpoint(p, k, false)? {
        return Ok(0.0);
    }
    Ok(crate::astro::math::cephes::chi_square_quantile(p, k, false).value)
}

/// Chi-square inverse survival function using the unguarded Cephes upper gamma
/// inverse, including seed-only exits when the Cephes density factor
/// underflows.
///
/// Requires `p` in `(0, 1]` and `k > 0`. Returns zero at `p = 1`.
/// Invalid inputs return [`QualityError::InvalidProbability`] or
/// [`QualityError::InvalidDof`].
pub fn chi2_isf_cephes(p: f64, k: usize) -> Result<f64, QualityError> {
    if chi2_zero_endpoint(p, k, true)? {
        return Ok(0.0);
    }
    Ok(crate::astro::math::cephes::chi_square_quantile(p, k, true).value)
}

fn chi2_cephes_or_accurate(p: f64, k: usize, upper: bool) -> Result<f64, QualityError> {
    if chi2_zero_endpoint(p, k, upper)? {
        return Ok(0.0);
    }
    let quantile = crate::astro::math::cephes::chi_square_quantile(p, k, upper);
    chi2_finite_or_accurate(quantile, p, k, upper)
}

pub(crate) fn chi2_finite_or_accurate(
    quantile: crate::astro::math::cephes::ChiSquareQuantile,
    p: f64,
    k: usize,
    upper: bool,
) -> Result<f64, QualityError> {
    if quantile.value.is_finite() && !quantile.non_finite {
        Ok(quantile.value)
    } else if upper {
        chi2_isf_accurate(p, k)
    } else {
        chi2_inv_accurate(p, k)
    }
}

fn chi2_zero_endpoint(p: f64, k: usize, upper: bool) -> Result<bool, QualityError> {
    let zero = p == if upper { 1.0 } else { 0.0 };
    if !zero {
        validate_probability(p)?;
    }
    if k == 0 {
        return Err(QualityError::InvalidDof);
    }
    Ok(zero)
}

/// Chi-square inverse CDF, evaluated in the lower tail without imposing a
/// fixed positive floor on very small quantiles. A compensated logarithmic
/// gamma-tail equation retains subnormal probabilities and uses the same root
/// definition across probability regimes; the one-degree small-argument limit
/// and the two-degree exponential identity are evaluated directly.
///
/// Requires `p` in `[0, 1)` and `k > 0`. Returns zero at `p = 0`.
/// Invalid inputs return [`QualityError::InvalidProbability`] or
/// [`QualityError::InvalidDof`].
pub fn chi2_inv_accurate(p: f64, k: usize) -> Result<f64, QualityError> {
    if chi2_zero_endpoint(p, k, false)? {
        return Ok(0.0);
    }
    if k == 1 && p <= 1.0e-10 {
        // For one degree of freedom, F(x)=erf(sqrt(x/2)). Invert its
        // odd-power series directly in p so the lower tail never forms 1-p:
        // x=(pi/2)p^2[1+(pi/6)p^2+(13pi^2/360)p^4+O(p^6)].
        let p2 = p * p;
        if p2 < f64::MIN_POSITIVE {
            use crate::astro::math::ad::ScaledF64;

            let p = ScaledF64::from_f64(p);
            return Ok(p
                .mul(p)
                .mul(ScaledF64::from_f64(std::f64::consts::FRAC_PI_2))
                .to_f64());
        }
        let correction = 1.0
            + p2 * (std::f64::consts::PI / 6.0
                + p2 * (13.0 * crate::astro::math::powi(std::f64::consts::PI, 2) / 360.0));
        return Ok(std::f64::consts::FRAC_PI_2 * p2 * correction);
    }
    if k == 2 {
        return Ok(-2.0 * libm::log1p(-p));
    }
    if p > 0.5 {
        chi2_inverse_tail(1.0 - p, k, true)
    } else {
        chi2_inverse_tail(p, k, false)
    }
}

/// Chi-square inverse survival function. This accepts the upper-tail
/// probability directly so integrity probabilities smaller than an ulp at one
/// remain representable, including the smallest positive binary64 probability.
///
/// Requires `p` in `(0, 1]` and `k > 0`. Returns zero at `p = 1`.
/// Invalid inputs return [`QualityError::InvalidProbability`] or
/// [`QualityError::InvalidDof`].
pub fn chi2_isf_accurate(p: f64, k: usize) -> Result<f64, QualityError> {
    if chi2_zero_endpoint(p, k, true)? {
        return Ok(0.0);
    }
    if p > 0.5 {
        return chi2_inv_accurate(1.0 - p, k);
    }
    if k == 2 {
        return Ok(-2.0 * libm::log(p));
    }
    chi2_inverse_tail(p, k, true)
}

fn chi2_inverse_tail(p: f64, k: usize, upper: bool) -> Result<f64, QualityError> {
    // Near the median compare the lower tail directly, avoiding subtraction
    // of an almost unit upper tail. All other regimes use the same compensated
    // logarithmic equation, including subnormal probabilities.
    // For small shapes the positive series is much shorter than the upper
    // fraction near its lower-argument end. At p>=1e-8, its O(1e-30)
    // absolute residual error is still six orders below adjacent-p spacing.
    let complement = upper && (p >= 0.1 || (k < 64 && p >= 1.0e-8));
    let coarse_upper = upper && p < 0.1;
    let upper = upper && !complement;
    let a = 0.5 * k as f64;
    // Ordinary arithmetic supplies a seed only. Its bracket never decides
    // the final endpoint: the compensated equation below remains authoritative.
    let target_probability = if complement && !coarse_upper {
        1.0 - p
    } else {
        p
    };
    let log_target = libm::log(target_probability);
    let z = crate::astro::math::special::gamma_normal_seed(p).unwrap_or(0.0);
    let z = if upper || complement { -z } else { z };
    let h = 1.0 - 2.0 / (9.0 * k as f64) + z * libm::sqrt(2.0 / (9.0 * k as f64));
    let leading = 2.0 * libm::exp((libm::log(p) + libm::lgamma(a + 1.0)) / a);
    let mut x = if !upper && !complement && leading < 0.2 * a {
        leading
    } else {
        k as f64 * crate::astro::math::powi(crate::astro::math::f64_max(h, 0.01), 3)
    };
    if a < 1.0e7 {
        let mut coarse_lo = 0.0;
        let mut coarse_hi = f64::INFINITY;
        loop {
            let argument = 0.5 * x;
            let factor = if coarse_upper {
                gamma_continued_fraction(a, argument)
            } else {
                gamma_series(a, argument)
            };
            let residual = gamma_log_scale(a, argument) + libm::log(factor) - log_target;
            if if coarse_upper {
                residual > 0.0
            } else {
                residual < 0.0
            } {
                coarse_lo = x;
            } else {
                coarse_hi = x;
            }
            let step = residual * x * factor;
            if step.abs() <= 2.0e-13 * x || !residual.is_finite() {
                break;
            }
            let candidate = if coarse_upper { x + step } else { x - step };
            let next = if candidate.is_finite() && candidate > coarse_lo && candidate < coarse_hi {
                candidate
            } else if coarse_hi.is_finite() {
                coarse_lo + 0.5 * (coarse_hi - coarse_lo)
            } else {
                2.0 * x
            };
            if next == x {
                break;
            }
            x = next;
        }
    }
    let comparison = crate::astro::math::special::GammaTailComparison::new(a, p, complement);
    let mut lo = 0.0;
    // Zero and infinity bound every valid quantile. Only authoritative
    // residuals replace these endpoints; coarse rounding cannot exclude the
    // root. Newton's first corrections normally establish the local bracket.
    let mut hi = f64::INFINITY;
    if !(x > 0.0 && x.is_finite()) {
        x = 2.0 * a;
    }
    loop {
        let (residual, factor) = comparison.evaluate(0.5 * x, upper);
        if if upper {
            residual > 0.0
        } else {
            residual < 0.0
        } {
            lo = x;
        } else {
            hi = x;
        }
        // Returning the upper adjacent endpoint defines one consistent root
        // rounding on both sides of every probability-regime boundary.
        if f64::from_bits(lo.to_bits() + 1) >= hi {
            return Ok(hi);
        }
        let correction = residual * x * factor;
        let candidate = if upper {
            x + correction
        } else {
            x - correction
        };
        x = if candidate == x {
            // Once the Newton correction rounds away, test the adjacent
            // operand on the root's side rather than bisecting a stale bound.
            f64::from_bits(if x == lo {
                x.to_bits() + 1
            } else {
                x.to_bits() - 1
            })
        } else if candidate.is_finite() && candidate > lo && candidate < hi {
            candidate
        } else if hi.is_finite() {
            lo + 0.5 * (hi - lo)
        } else {
            2.0 * x
        };
    }
}

/// log(x^a exp(-x) / Gamma(a)), without cancellation near x=a.
pub(crate) fn gamma_log_scale(a: f64, x: f64) -> f64 {
    if a < 32.0 {
        return -x + a * libm::log(x) - log_gamma(a);
    }
    let delta = (x - a) / a;
    let log_minus_delta = if delta.abs() < 0.25 {
        let mut term = -delta * delta / 2.0;
        let mut sum = term;
        for order in 3..=128 {
            term *= -delta * (order - 1) as f64 / order as f64;
            sum += term;
            if term.abs() <= sum.abs() * 0.25 * f64::EPSILON {
                break;
            }
        }
        sum
    } else {
        libm::log(x / a) - delta
    };
    let r = 1.0 / a;
    let r2 = r * r;
    let stirling = r
        * (1.0 / 12.0
            + r2 * (-1.0 / 360.0
                + r2 * (1.0 / 1260.0
                    + r2 * (-1.0 / 1680.0 + r2 * (1.0 / 1188.0 - r2 * 691.0 / 360360.0)))));
    a * log_minus_delta + 0.5 * libm::log(a)
        - 0.5 * libm::log(2.0 * std::f64::consts::PI)
        - stirling
}

pub(crate) fn gamma_series(a: f64, x: f64) -> f64 {
    let mut ap = a;
    let mut del = 1.0 / a;
    let mut sum = del;
    for _ in 1..=GAMMA_ITMAX {
        ap += 1.0;
        del *= x / ap;
        sum += del;
        if del.abs() < sum.abs() * GAMMA_EPS {
            break;
        }
    }
    sum
}

pub(crate) fn gamma_continued_fraction(a: f64, x: f64) -> f64 {
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / GAMMA_FPMIN;
    let mut d = 1.0 / safe_denominator(b);
    let mut h = d;
    for n in 1..=GAMMA_ITMAX {
        let an = -(n as f64) * (n as f64 - a);
        b += 2.0;
        d = 1.0 / safe_denominator(an * d + b);
        c = safe_denominator(b + an / c);
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() < GAMMA_EPS {
            break;
        }
    }
    h
}

pub(crate) fn log_gamma(z: f64) -> f64 {
    let twice = 2.0 * z;
    if twice.is_finite() && twice == twice.round() && z > 0.0 && z <= 64.0 {
        if z == z.round() {
            let mut gamma = 1.0;
            for factor in 2..z as usize {
                gamma *= factor as f64;
            }
            return libm::log(gamma);
        }
        let mut gamma = std::f64::consts::PI.sqrt();
        let mut value = 0.5;
        while value < z {
            gamma *= value;
            value += 1.0;
        }
        return libm::log(gamma);
    }
    libm::lgamma(z)
}

fn safe_denominator(x: f64) -> f64 {
    if x.abs() < GAMMA_FPMIN {
        GAMMA_FPMIN
    } else {
        x
    }
}

const GAMMA_EPS: f64 = 1.0e-15;

const GAMMA_FPMIN: f64 = 1.0e-300;

const GAMMA_ITMAX: usize = 100_000;

pub(crate) fn validate_probability(p: f64) -> Result<(), QualityError> {
    let p = validate::finite(p, "probability").map_err(|_| QualityError::InvalidProbability)?;
    if p > 0.0 && p < 1.0 {
        Ok(())
    } else {
        Err(QualityError::InvalidProbability)
    }
}
