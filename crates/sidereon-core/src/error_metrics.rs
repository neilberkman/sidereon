//! Position-error metrics from supplied covariance matrices.
//!
//! The functions in this module consume a covariance supplied by another solver
//! and report standard radial accuracy scalars. No covariance estimation is
//! performed here.

use crate::astro::frames::transforms::geodetic_from_ecef_proj;
use crate::astro::math::special::{erf, erfc};
use crate::dop::{self, DopError};
use crate::frame::Wgs84Geodetic;
use crate::integrity::{self, erfc_inv, IntegrityError};
use crate::precise_positioning::KinematicEpochSolution;

const PSD_DIAGONAL_EPS: f64 = 1.0e-15;
const PSD_MINOR_EPS: f64 = 1.0e-12;
const SYMMETRY_EPS: f64 = 1.0e-12;
const DEGENERATE_REL_EPS: f64 = 1.0e-15;
const CEP_RGCSP_MIN_RATIO: f64 = 0.25;
const SEP_APPROX_MIN_RATIO: f64 = 0.35;
const NORMAL_MEDIAN_ABS: f64 = 0.674_490;
const SEP_ISOTROPIC_MEDIAN: f64 = 1.537_580;
const GL_INTERVALS: usize = 64;

#[allow(clippy::excessive_precision)]
const GL64_POSITIVE_NODES: [f64; 32] = [
    2.43502926634244325e-02,
    7.29931217877990424e-02,
    1.21462819296120544e-01,
    1.69644420423992831e-01,
    2.17423643740007083e-01,
    2.64687162208767424e-01,
    3.11322871990210970e-01,
    3.57220158337668126e-01,
    4.02270157963991570e-01,
    4.46366017253464087e-01,
    4.89403145707052956e-01,
    5.31279464019894565e-01,
    5.71895646202634000e-01,
    6.11155355172393278e-01,
    6.48965471254657311e-01,
    6.85236313054233270e-01,
    7.19881850171610771e-01,
    7.52819907260531940e-01,
    7.83972358943341385e-01,
    8.13265315122797539e-01,
    8.40629296252580316e-01,
    8.65999398154092770e-01,
    8.89315445995114140e-01,
    9.10522137078502825e-01,
    9.29569172131939570e-01,
    9.46411374858402765e-01,
    9.61008799652053658e-01,
    9.73326827789910975e-01,
    9.83336253884625977e-01,
    9.91013371476744287e-01,
    9.96340116771955220e-01,
    9.99305041735772170e-01,
];

#[allow(clippy::excessive_precision)]
const GL64_POSITIVE_WEIGHTS: [f64; 32] = [
    4.86909570091397237e-02,
    4.85754674415033935e-02,
    4.83447622348029404e-02,
    4.79993885964583034e-02,
    4.75401657148303222e-02,
    4.69681828162099788e-02,
    4.62847965813143539e-02,
    4.54916279274180727e-02,
    4.45905581637566079e-02,
    4.35837245293234157e-02,
    4.24735151236535352e-02,
    4.12625632426234581e-02,
    3.99537411327204536e-02,
    3.85501531786155635e-02,
    3.70551285402399844e-02,
    3.54722132568822401e-02,
    3.38051618371418630e-02,
    3.20579283548514254e-02,
    3.02346570724024884e-02,
    2.83396726142594486e-02,
    2.63774697150548978e-02,
    2.43527025687111306e-02,
    2.22701738083829967e-02,
    2.01348231535300216e-02,
    1.79517157756973571e-02,
    1.57260304760250269e-02,
    1.34630478967191179e-02,
    1.11681394601309738e-02,
    8.84675982636339009e-03,
    6.50445796897848854e-03,
    4.14703326056443250e-03,
    1.78328072169469699e-03,
];

/// A horizontal one-sigma error ellipse.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ErrorEllipse {
    /// Semi-major axis length, metres.
    pub semi_major_m: f64,
    /// Semi-minor axis length, metres.
    pub semi_minor_m: f64,
    /// Semi-major-axis orientation in radians, from east toward north.
    pub orientation_rad: f64,
}

/// A percentile circle or sphere radius.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PercentileRadius {
    /// Probability mass inside the reported radius.
    pub probability: f64,
    /// Exact circle or sphere radius, metres.
    pub radius_m: f64,
    /// Approximate radius when a named approximation is applicable.
    pub approx_m: f64,
    /// True when `approx_m` is inside the approximation's stated ratio range.
    pub approx_valid: bool,
}

/// Standard position-error metrics from one ENU covariance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PositionErrorMetrics {
    /// Horizontal one-sigma covariance ellipse.
    pub ellipse: ErrorEllipse,
    /// East standard deviation, metres.
    pub sigma_e_m: f64,
    /// North standard deviation, metres.
    pub sigma_n_m: f64,
    /// Up standard deviation, metres.
    pub sigma_u_m: f64,
    /// Horizontal 50 percent circle radius.
    pub cep_m: PercentileRadius,
    /// Horizontal 95 percent circle radius.
    pub r95_m: PercentileRadius,
    /// Horizontal 99 percent circle radius.
    pub r99_m: PercentileRadius,
    /// Distance root mean square, metres.
    pub drms_m: f64,
    /// Two times distance root mean square, metres.
    pub two_drms_m: f64,
    /// Vertical 50 percent one-dimensional radius, metres.
    pub vep_m: f64,
    /// Three-dimensional 50 percent sphere radius, metres.
    pub sep_m: PercentileRadius,
    /// Mean radial spherical error, metres.
    pub mrse_m: f64,
}

/// Error returned by position-error metric functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorMetricsError {
    /// At least one numeric input was NaN or infinite.
    NonFinite,
    /// The covariance was not positive semidefinite within tolerance.
    NotPositiveSemidefinite,
    /// A probability argument was outside `(0, 1)`.
    InvalidProbability,
    /// ECEF-to-ENU rotation failed.
    Rotation(DopError),
}

/// Compute all standard metrics from an ENU covariance in square metres.
pub fn metrics_from_enu_covariance_m2(
    covariance_enu_m2: [[f64; 3]; 3],
) -> Result<PositionErrorMetrics, ErrorMetricsError> {
    let (covariance, lambda_3d) = validate_covariance_3x3(covariance_enu_m2)?;
    let ellipse = error_ellipse_from_validated_enu_m2(covariance)?;
    metrics_from_validated_parts(covariance, ellipse, lambda_3d)
}

fn metrics_from_validated_parts(
    covariance: [[f64; 3]; 3],
    ellipse: ErrorEllipse,
    lambda_3d: ScaledEigenvalues3,
) -> Result<PositionErrorMetrics, ErrorMetricsError> {
    let axes = [ellipse.semi_major_m, ellipse.semi_minor_m];
    let sigma_e_m = covariance[0][0].max(0.0).sqrt();
    let sigma_n_m = covariance[1][1].max(0.0).sqrt();
    let sigma_u_m = covariance[2][2].max(0.0).sqrt();
    let drms_m = if axes[0] == 0.0 {
        0.0
    } else if (1.0e-150..=1.0e150).contains(&axes[0]) {
        (axes[0] * axes[0] + axes[1] * axes[1]).sqrt()
    } else {
        libm::hypot(axes[0], axes[1])
    };
    let scaled_variances = lambda_3d.values.map(|value| value.max(0.0));
    let mrse_m = libm::scalbn(
        (scaled_variances[0] + scaled_variances[1] + scaled_variances[2]).sqrt(),
        lambda_3d.exponent / 2,
    );

    Ok(PositionErrorMetrics {
        ellipse,
        sigma_e_m,
        sigma_n_m,
        sigma_u_m,
        cep_m: horizontal_radius_from_axes(axes, 0.5)?,
        r95_m: horizontal_radius_from_axes(axes, 0.95)?,
        r99_m: horizontal_radius_from_axes(axes, 0.99)?,
        drms_m,
        two_drms_m: 2.0 * drms_m,
        vep_m: NORMAL_MEDIAN_ABS * sigma_u_m,
        sep_m: spherical_radius_from_eigenvalues(lambda_3d, 0.5)?,
        mrse_m,
    })
}

/// Rotate an ECEF covariance to ENU and compute all standard metrics.
pub fn metrics_from_ecef_covariance_m2(
    covariance_ecef_m2: [[f64; 3]; 3],
    receiver: Wgs84Geodetic,
) -> Result<PositionErrorMetrics, ErrorMetricsError> {
    validate_finite_matrix(covariance_ecef_m2)?;
    let enu = dop::rotate_covariance_ecef_to_enu_m2(covariance_ecef_m2, receiver)
        .map_err(ErrorMetricsError::Rotation)?;
    validate_covariance_3x3(covariance_ecef_m2)?;
    metrics_from_rotated_enu_covariance_m2(enu)
}

fn metrics_from_rotated_enu_covariance_m2(
    covariance_enu_m2: [[f64; 3]; 3],
) -> Result<PositionErrorMetrics, ErrorMetricsError> {
    validate_finite_matrix(covariance_enu_m2)?;
    let scale = covariance_scale(&covariance_enu_m2);
    let symmetry_tol = SYMMETRY_EPS * scale.max(1.0);
    let diagonal_tol = PSD_MINOR_EPS * scale.max(1.0);
    for i in 0..3 {
        if covariance_enu_m2[i][i] < -diagonal_tol {
            return Err(ErrorMetricsError::NotPositiveSemidefinite);
        }
        for j in (i + 1)..3 {
            if (covariance_enu_m2[i][j] - covariance_enu_m2[j][i]).abs() > symmetry_tol {
                return Err(ErrorMetricsError::NotPositiveSemidefinite);
            }
        }
    }
    let lambda_3d = eigenvalues_symmetric_3x3(covariance_enu_m2)?;
    let block = [
        [covariance_enu_m2[0][0], covariance_enu_m2[0][1]],
        [covariance_enu_m2[1][0], covariance_enu_m2[1][1]],
    ];
    let ellipse = integrity::error_ellipse_2x2_unit_from_psd(block, scale)
        .map_err(map_integrity_ellipse_error)?;
    let ellipse = ErrorEllipse {
        semi_major_m: ellipse.semi_major,
        semi_minor_m: ellipse.semi_minor,
        orientation_rad: ellipse.orientation_rad,
    };
    metrics_from_validated_parts(covariance_enu_m2, ellipse, lambda_3d)
}

/// Compute all metrics from a DOP position covariance without re-rotating it.
pub fn metrics_from_position_covariance(
    covariance: &dop::PositionCovariance,
) -> Result<PositionErrorMetrics, ErrorMetricsError> {
    metrics_from_rotated_enu_covariance_m2(covariance.enu_m2)
}

/// Compute all metrics from a kinematic PPP epoch solution.
///
/// The solution covariance is stored in ECEF square metres. The receiver
/// position is converted to WGS84 geodetic coordinates for the ENU rotation.
pub fn metrics_from_kinematic_solution(
    solution: &KinematicEpochSolution,
) -> Result<PositionErrorMetrics, ErrorMetricsError> {
    let [lon_deg, lat_deg, height_m] = geodetic_from_ecef_proj(
        solution.position_m[0],
        solution.position_m[1],
        solution.position_m[2],
    )
    .map_err(|_| {
        ErrorMetricsError::Rotation(DopError::InvalidInput {
            field: "position_m",
            reason: "geodetic conversion failed",
        })
    })?;
    let receiver = Wgs84Geodetic::new(lat_deg.to_radians(), lon_deg.to_radians(), height_m)
        .map_err(|_| {
            ErrorMetricsError::Rotation(DopError::InvalidInput {
                field: "position_m",
                reason: "geodetic conversion failed",
            })
        })?;
    metrics_from_ecef_covariance_m2(solution.position_covariance_m2, receiver)
}

/// Horizontal one-sigma ellipse from an ENU covariance in square metres.
pub fn error_ellipse_from_enu_m2(
    covariance_enu_m2: [[f64; 3]; 3],
) -> Result<ErrorEllipse, ErrorMetricsError> {
    let (covariance, _) = validate_covariance_3x3(covariance_enu_m2)?;
    error_ellipse_from_validated_enu_m2(covariance)
}

fn error_ellipse_from_validated_enu_m2(
    covariance: [[f64; 3]; 3],
) -> Result<ErrorEllipse, ErrorMetricsError> {
    let block = [
        [covariance[0][0], covariance[0][1]],
        [covariance[1][0], covariance[1][1]],
    ];
    let ellipse = dop::error_ellipse_2x2_unit(block).map_err(map_dop_ellipse_error)?;
    Ok(ErrorEllipse {
        semi_major_m: ellipse.semi_major,
        semi_minor_m: ellipse.semi_minor,
        orientation_rad: ellipse.orientation_rad,
    })
}

/// Exact horizontal percentile circle radius from an ENU covariance.
///
/// For eigenvalues `a^2` and `b^2`, the circle probability is
/// `1 - (1 / (2 pi a b)) int exp(-R^2 g(phi) / 2) / g(phi) dphi`, with
/// `g(phi) = cos(phi)^2 / a^2 + sin(phi)^2 / b^2`. The integral uses the
/// fixed 64-node Gauss-Legendre rule over one quadrant and four-fold symmetry.
pub fn horizontal_radius_at(
    covariance_enu_m2: [[f64; 3]; 3],
    probability: f64,
) -> Result<PercentileRadius, ErrorMetricsError> {
    let ellipse = error_ellipse_from_enu_m2(covariance_enu_m2)?;
    horizontal_radius_from_axes([ellipse.semi_major_m, ellipse.semi_minor_m], probability)
}

/// Exact three-dimensional percentile sphere radius from an ENU covariance.
///
/// The full-rank case integrates the Gaussian density over a spherical shell
/// with fixed Gauss-Legendre angular nodes and analytic radial integration.
/// Rank-one and rank-two covariances reduce to the corresponding 1D or 2D
/// radial formulas.
pub fn spherical_radius_at(
    covariance_enu_m2: [[f64; 3]; 3],
    probability: f64,
) -> Result<PercentileRadius, ErrorMetricsError> {
    let (_, eigenvalues) = validate_covariance_3x3(covariance_enu_m2)?;
    spherical_radius_from_eigenvalues(eigenvalues, probability)
}

/// Vertical one-dimensional percentile radius from an up variance.
pub fn vertical_radius_at(sigma_u_m2: f64, probability: f64) -> Result<f64, ErrorMetricsError> {
    validate_probability(probability)?;
    if !sigma_u_m2.is_finite() {
        return Err(ErrorMetricsError::NonFinite);
    }
    if sigma_u_m2 < -PSD_DIAGONAL_EPS {
        return Err(ErrorMetricsError::NotPositiveSemidefinite);
    }
    let sigma = sigma_u_m2.max(0.0).sqrt();
    one_dimensional_radius(sigma, probability)
}

fn horizontal_radius_from_axes(
    [major, minor]: [f64; 2],
    probability: f64,
) -> Result<PercentileRadius, ErrorMetricsError> {
    // The quadrature uses inverse variances and the bisection squares
    // radii up to about fifteen times the major axis.
    let major_variance = major * major;
    if major != 0.0 && !(1.0e-280..=1.0e280).contains(&major_variance) {
        #[allow(clippy::disallowed_methods)] // constant exponent
        let mut result =
            horizontal_radius_from_eigenvalues([1.0, (minor / major).powi(2)], probability)?;
        result.radius_m *= major;
        result.approx_m *= major;
        Ok(result)
    } else {
        horizontal_radius_from_eigenvalues([major_variance, minor * minor], probability)
    }
}

fn horizontal_radius_from_eigenvalues(
    eigenvalues: [f64; 2],
    probability: f64,
) -> Result<PercentileRadius, ErrorMetricsError> {
    validate_probability(probability)?;
    let lambda_major = eigenvalues[0].max(0.0);
    let lambda_minor = eigenvalues[1].max(0.0);
    if lambda_major == 0.0 {
        return Ok(percentile(probability, 0.0, 0.0, true));
    }

    let sigma_major = lambda_major.sqrt();
    let sigma_minor = lambda_minor.sqrt();
    let radius_m = if is_degenerate(lambda_major, lambda_minor) {
        one_dimensional_radius(sigma_major, probability)?
    } else {
        bisect_radius(
            probability,
            sigma_major * (-2.0 * libm::log(1.0 - probability)).sqrt() + 6.0 * sigma_major,
            |radius| horizontal_probability_radius(lambda_major, lambda_minor, radius),
        )
    };

    let (approx_m, approx_valid) = if probability == 0.5 {
        let ratio = if sigma_major == 0.0 {
            1.0
        } else {
            sigma_minor / sigma_major
        };
        (
            0.6152 * sigma_major + 0.5620 * sigma_minor,
            (CEP_RGCSP_MIN_RATIO..=1.0).contains(&ratio),
        )
    } else {
        (radius_m, false)
    };
    Ok(percentile(probability, radius_m, approx_m, approx_valid))
}

fn spherical_radius_from_eigenvalues(
    eigenvalues: ScaledEigenvalues3,
    probability: f64,
) -> Result<PercentileRadius, ErrorMetricsError> {
    validate_probability(probability)?;
    let values = eigenvalues.values.map(|value| value.max(0.0));
    let half_exp = eigenvalues.exponent / 2;
    if values[0] == 0.0 {
        return Ok(percentile(probability, 0.0, 0.0, true));
    }

    let sigmas = values.map(|value| libm::scalbn(value.sqrt(), half_exp));
    let rank = if is_degenerate(values[0], values[1]) {
        1
    } else if is_degenerate(values[0], values[2]) {
        2
    } else {
        3
    };

    let radius_m = match rank {
        1 => one_dimensional_radius(sigmas[0], probability)?,
        2 => {
            let scaled = horizontal_radius_from_eigenvalues([values[0], values[1]], probability)?;
            libm::scalbn(scaled.radius_m, half_exp)
        }
        _ if nearly_equal(values[0], values[2]) && probability == 0.5 => {
            SEP_ISOTROPIC_MEDIAN * sigmas[0]
        }
        _ if nearly_equal(values[0], values[2]) => {
            libm::scalbn(maxwell_radius(values[0].sqrt(), probability), half_exp)
        }
        _ => {
            let sigma_major = values[0].sqrt();
            let hi_initial =
                sigma_major * (-2.0 * libm::log(1.0 - probability)).sqrt() + 6.0 * sigma_major;
            let scaled_radius = if probability > 0.5 {
                let survival = 1.0 - probability;
                bisect_survival_radius(survival, hi_initial, |radius| {
                    spherical_survival_radius(values, radius)
                })
            } else {
                bisect_radius(probability, hi_initial, |radius| {
                    spherical_probability_radius(values, radius)
                })
            };
            libm::scalbn(scaled_radius, half_exp)
        }
    };

    let ratio = if sigmas[0] == 0.0 {
        1.0
    } else {
        sigmas[2] / sigmas[0]
    };
    let approx_m = if probability == 0.5 {
        0.51 * (sigmas[0] + sigmas[1] + sigmas[2])
    } else {
        radius_m
    };
    let approx_valid = probability == 0.5 && ratio >= SEP_APPROX_MIN_RATIO;
    Ok(percentile(probability, radius_m, approx_m, approx_valid))
}

fn horizontal_probability_radius(lambda_major: f64, lambda_minor: f64, radius: f64) -> f64 {
    if radius < 0.0 {
        return 0.0;
    }
    if lambda_major == 0.0 {
        return 1.0;
    }
    if is_degenerate(lambda_major, lambda_minor) {
        let sigma = lambda_major.sqrt();
        return erf(radius / (core::f64::consts::SQRT_2 * sigma));
    }

    let sigma_major = lambda_major.sqrt();
    let sigma_minor = lambda_minor.sqrt();
    if sigma_minor / sigma_major < 0.1 {
        return erf(radius / (core::f64::consts::SQRT_2 * sigma_major));
    }
    let quarter = integrate_gl64(0.0, core::f64::consts::FRAC_PI_2, |phi| {
        let cos_phi = libm::cos(phi);
        let sin_phi = libm::sin(phi);
        let guarded_minor = lambda_minor.max(lambda_major * DEGENERATE_REL_EPS);
        let g = cos_phi * cos_phi / lambda_major + sin_phi * sin_phi / guarded_minor;
        libm::exp(-0.5 * radius * radius * g) / g
    });
    let integral = 4.0 * quarter;
    let outside = integral / (2.0 * core::f64::consts::PI * sigma_major * sigma_minor);
    (1.0 - outside).clamp(0.0, 1.0)
}

fn spherical_probability_radius(eigenvalues: [f64; 3], radius: f64) -> f64 {
    if radius <= 0.0 {
        return 0.0;
    }
    // Integrate in whitened spherical coordinates (u, v, w) ~ N(0, I_3), where
    // ||Sigma^(1/2) u|| <= radius reduces along each unit ray to the chi(3) CDF
    // at `radius / sqrt(q(theta, phi))`.
    let theta_integral = integrate_gl64(0.0, core::f64::consts::FRAC_PI_2, |theta| {
        let sin_theta = libm::sin(theta);
        let cos_theta = libm::cos(theta);
        let sin2 = sin_theta * sin_theta;
        let z_term = cos_theta * cos_theta * eigenvalues[2];
        let phi_integral = integrate_gl64(0.0, core::f64::consts::FRAC_PI_2, |phi| {
            let cos_phi = libm::cos(phi);
            let sin_phi = libm::sin(phi);
            let q = sin2
                * (cos_phi * cos_phi * eigenvalues[0] + sin_phi * sin_phi * eigenvalues[1])
                + z_term;
            maxwell_cdf(radius / q.sqrt())
        });
        phi_integral * sin_theta
    });
    ((2.0 / core::f64::consts::PI) * theta_integral).clamp(0.0, 1.0)
}

fn spherical_survival_radius(eigenvalues: [f64; 3], radius: f64) -> f64 {
    if radius <= 0.0 {
        return 1.0;
    }
    // Integrate the complementary chi(3) survival function in whitened
    // spherical coordinates so upper-tail probabilities decay cleanly to zero
    // without saturating below 1.0 from quadrature rounding.
    let theta_integral = integrate_gl64(0.0, core::f64::consts::FRAC_PI_2, |theta| {
        let sin_theta = libm::sin(theta);
        let cos_theta = libm::cos(theta);
        let sin2 = sin_theta * sin_theta;
        let z_term = cos_theta * cos_theta * eigenvalues[2];
        let phi_integral = integrate_gl64(0.0, core::f64::consts::FRAC_PI_2, |phi| {
            let cos_phi = libm::cos(phi);
            let sin_phi = libm::sin(phi);
            let q = sin2
                * (cos_phi * cos_phi * eigenvalues[0] + sin_phi * sin_phi * eigenvalues[1])
                + z_term;
            maxwell_sf(radius / q.sqrt())
        });
        phi_integral * sin_theta
    });
    ((2.0 / core::f64::consts::PI) * theta_integral).clamp(0.0, 1.0)
}

fn maxwell_sf(x: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    if !x.is_finite() {
        return 0.0;
    }
    erfc(x * core::f64::consts::FRAC_1_SQRT_2)
        + (2.0 / core::f64::consts::PI).sqrt() * x * libm::exp(-0.5 * x * x)
}

fn maxwell_cdf(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if !x.is_finite() {
        return 1.0;
    }
    if x < 0.25 {
        // Power series of sqrt(2/pi) * integral_0^x t^2 exp(-t^2 / 2) dt avoids
        // cancellation between erf and the exponential term near zero.
        let x2 = x * x;
        let mut term = 1.0;
        let mut sum = 1.0 / 3.0;
        for k in 1..=9 {
            term *= -0.5 * x2 / k as f64;
            sum += term / (2 * k + 3) as f64;
        }
        return (2.0 / core::f64::consts::PI).sqrt() * (x * x * x) * sum;
    }
    erf(x * core::f64::consts::FRAC_1_SQRT_2)
        - (2.0 / core::f64::consts::PI).sqrt() * x * libm::exp(-0.5 * x * x)
}

fn one_dimensional_radius(sigma: f64, probability: f64) -> Result<f64, ErrorMetricsError> {
    if sigma == 0.0 {
        return Ok(0.0);
    }
    let inv = erfc_inv(1.0 - probability).ok_or(ErrorMetricsError::InvalidProbability)?;
    if inv == 0.0 {
        // SciPy's erfcinv(1) is -0.0; the radius of a zero probability is +0.
        return Ok(0.0);
    }
    Ok(sigma * core::f64::consts::SQRT_2 * inv)
}

fn maxwell_radius(sigma: f64, probability: f64) -> f64 {
    if sigma == 0.0 {
        return 0.0;
    }
    if probability > 0.5 {
        let survival = 1.0 - probability;
        let hi_initial = sigma * (-2.0 * libm::log(survival)).sqrt() + 6.0 * sigma;
        bisect_survival_radius(survival, hi_initial, |radius| maxwell_sf(radius / sigma))
    } else {
        bisect_radius(probability, 8.0 * sigma, |radius| {
            maxwell_cdf(radius / sigma)
        })
    }
}

fn bisect_radius<F>(probability: f64, hi_initial: f64, mut cdf: F) -> f64
where
    F: FnMut(f64) -> f64,
{
    let mut lo = 0.0;
    let mut hi = hi_initial;
    for _ in 0..8 {
        if cdf(hi) >= probability || !hi.is_finite() {
            break;
        }
        hi *= 2.0;
    }
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if cdf(mid) < probability {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

fn bisect_survival_radius<F>(survival: f64, hi_initial: f64, mut sf: F) -> f64
where
    F: FnMut(f64) -> f64,
{
    let mut lo = 0.0;
    let mut hi = hi_initial;
    for _ in 0..8 {
        if sf(hi) <= survival || !hi.is_finite() {
            break;
        }
        hi *= 2.0;
    }
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if sf(mid) > survival {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

fn integrate_gl64<F>(a: f64, b: f64, mut f: F) -> f64
where
    F: FnMut(f64) -> f64,
{
    debug_assert_eq!(GL_INTERVALS, GL64_POSITIVE_NODES.len() * 2);
    let center = 0.5 * (a + b);
    let half = 0.5 * (b - a);
    let mut sum = 0.0;
    for idx in 0..GL64_POSITIVE_NODES.len() {
        let node = GL64_POSITIVE_NODES[idx];
        let weight = GL64_POSITIVE_WEIGHTS[idx];
        sum += weight * (f(center - half * node) + f(center + half * node));
    }
    half * sum
}

/// Eigenvalues of `2^(-exponent) * covariance`, sorted descending, with an even
/// binary exponent so `2^(exponent / 2)` is an exact normal binary64 power.
#[derive(Debug, Clone, Copy)]
struct ScaledEigenvalues3 {
    values: [f64; 3],
    exponent: i32,
}

fn safe_average(a: f64, b: f64) -> f64 {
    let sum = a + b;
    if sum.is_finite() {
        0.5 * sum
    } else {
        0.5 * a + 0.5 * b
    }
}

fn eigenvalues_symmetric_2x2_scaled(a: f64, b: f64, c: f64) -> [f64; 2] {
    let center = 0.5 * (a + c);
    let half_delta = 0.5 * (a - c);
    let root = libm::hypot(half_delta, b);
    if center == 0.0 {
        return [root, -root];
    }
    let dominant = if center > 0.0 {
        center + root
    } else {
        center - root
    };
    let (hi, lo) = if a.abs() > c.abs() { (a, c) } else { (c, a) };
    let other = (hi / dominant) * lo - (b / dominant) * b;
    [dominant, other]
}

fn eigenvalues_symmetric_3x3(
    covariance: [[f64; 3]; 3],
) -> Result<ScaledEigenvalues3, ErrorMetricsError> {
    let a00 = covariance[0][0];
    let a11 = covariance[1][1];
    let a22 = covariance[2][2];
    let a01 = safe_average(covariance[0][1], covariance[1][0]);
    let a02 = safe_average(covariance[0][2], covariance[2][0]);
    let a12 = safe_average(covariance[1][2], covariance[2][1]);

    let max_abs = a00
        .abs()
        .max(a11.abs())
        .max(a22.abs())
        .max(a01.abs())
        .max(a02.abs())
        .max(a12.abs());
    if !max_abs.is_finite() {
        return Err(ErrorMetricsError::NonFinite);
    }
    if max_abs == 0.0 {
        return Ok(ScaledEigenvalues3 {
            values: [0.0, 0.0, 0.0],
            exponent: 0,
        });
    }

    let (_, raw_exp) = libm::frexp(max_abs);
    let exponent = raw_exp & !1;
    let s00 = libm::scalbn(a00, -exponent);
    let s11 = libm::scalbn(a11, -exponent);
    let s22 = libm::scalbn(a22, -exponent);
    let s01 = libm::scalbn(a01, -exponent);
    let s02 = libm::scalbn(a02, -exponent);
    let s12 = libm::scalbn(a12, -exponent);

    let mut values = if s01 == 0.0 && s02 == 0.0 && s12 == 0.0 {
        [s00, s11, s22]
    } else if s02 == 0.0 && s12 == 0.0 {
        let [l0, l1] = eigenvalues_symmetric_2x2_scaled(s00, s01, s11);
        [l0, l1, s22]
    } else if s01 == 0.0 && s12 == 0.0 {
        let [l0, l1] = eigenvalues_symmetric_2x2_scaled(s00, s02, s22);
        [l0, l1, s11]
    } else if s01 == 0.0 && s02 == 0.0 {
        let [l0, l1] = eigenvalues_symmetric_2x2_scaled(s11, s12, s22);
        [l0, l1, s00]
    } else {
        // 3x3 cyclic Jacobi preserves O(eps) accuracy even at double/triple
        // eigenvalues (e.g. rank-1 covariances), where the trigonometric cubic
        // formula loses half its precision.
        let mut m = [[s00, s01, s02], [s01, s11, s12], [s02, s12, s22]];
        for _ in 0..50 {
            let off = m[0][1].abs().max(m[0][2].abs()).max(m[1][2].abs());
            let diag = m[0][0].abs().max(m[1][1].abs()).max(m[2][2].abs());
            if off == 0.0 || off <= 1.0e-30 * diag {
                break;
            }
            for (p, q) in [(0, 1), (0, 2), (1, 2)] {
                let apq = m[p][q];
                if apq == 0.0 {
                    continue;
                }
                let d = 0.5 * (m[q][q] - m[p][p]);
                let root = libm::hypot(d, apq);
                let t = if d >= 0.0 {
                    apq / (d + root)
                } else {
                    apq / (d - root)
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let r = 3 - p - q;
                m[p][p] -= t * apq;
                m[q][q] += t * apq;
                m[p][q] = 0.0;
                m[q][p] = 0.0;
                let arp = m[r][p];
                let arq = m[r][q];
                m[r][p] = c * arp - s * arq;
                m[p][r] = m[r][p];
                m[r][q] = s * arp + c * arq;
                m[q][r] = m[r][q];
            }
        }
        [m[0][0], m[1][1], m[2][2]]
    };
    if values.iter().any(|value| !value.is_finite()) {
        return Err(ErrorMetricsError::NotPositiveSemidefinite);
    }
    values.sort_by(|a, b| b.total_cmp(a));
    if values[2] < -PSD_MINOR_EPS {
        return Err(ErrorMetricsError::NotPositiveSemidefinite);
    }
    Ok(ScaledEigenvalues3 { values, exponent })
}

fn validate_covariance_3x3(
    covariance: [[f64; 3]; 3],
) -> Result<([[f64; 3]; 3], ScaledEigenvalues3), ErrorMetricsError> {
    validate_finite_matrix(covariance)?;
    let scale = covariance_scale(&covariance);
    let symmetry_tol = SYMMETRY_EPS * scale.max(1.0);
    for i in 0..3 {
        if covariance[i][i] < -PSD_DIAGONAL_EPS {
            return Err(ErrorMetricsError::NotPositiveSemidefinite);
        }
        for j in (i + 1)..3 {
            if (covariance[i][j] - covariance[j][i]).abs() > symmetry_tol {
                return Err(ErrorMetricsError::NotPositiveSemidefinite);
            }
        }
    }
    let eigenvalues = eigenvalues_symmetric_3x3(covariance)?;
    Ok((covariance, eigenvalues))
}

fn validate_finite_matrix(covariance: [[f64; 3]; 3]) -> Result<(), ErrorMetricsError> {
    for row in covariance {
        if row.iter().any(|value| !value.is_finite()) {
            return Err(ErrorMetricsError::NonFinite);
        }
    }
    Ok(())
}

fn validate_probability(probability: f64) -> Result<(), ErrorMetricsError> {
    if probability.is_finite() && (0.0..1.0).contains(&probability) {
        Ok(())
    } else {
        Err(ErrorMetricsError::InvalidProbability)
    }
}

fn covariance_scale(covariance: &[[f64; 3]; 3]) -> f64 {
    covariance
        .iter()
        .flatten()
        .fold(0.0_f64, |scale, value| scale.max(value.abs()))
}

fn is_degenerate(lambda_major: f64, lambda_minor: f64) -> bool {
    lambda_minor <= lambda_major * DEGENERATE_REL_EPS
}

fn nearly_equal(a: f64, b: f64) -> bool {
    (a - b).abs() <= (a.abs().max(b.abs()).max(1.0) * 1.0e-14)
}

fn percentile(
    probability: f64,
    radius_m: f64,
    approx_m: f64,
    approx_valid: bool,
) -> PercentileRadius {
    PercentileRadius {
        probability,
        radius_m,
        approx_m,
        approx_valid,
    }
}

fn map_dop_ellipse_error(error: DopError) -> ErrorMetricsError {
    match error {
        DopError::InvalidInput {
            reason: "not finite",
            ..
        } => ErrorMetricsError::NonFinite,
        DopError::InvalidInput { .. } => ErrorMetricsError::NotPositiveSemidefinite,
        DopError::TooFewSatellites | DopError::Singular => {
            ErrorMetricsError::NotPositiveSemidefinite
        }
    }
}

fn map_integrity_ellipse_error(error: IntegrityError) -> ErrorMetricsError {
    match error {
        IntegrityError::NonFinite => ErrorMetricsError::NonFinite,
        IntegrityError::NotPositiveSemidefinite
        | IntegrityError::InvalidProbability { .. }
        | IntegrityError::InvalidInput { .. }
        | IntegrityError::Singular => ErrorMetricsError::NotPositiveSemidefinite,
    }
}

#[cfg(test)]
mod tests {
    //! Validation references: Rayleigh horizontal radius, Maxwell 3D radius,
    //! normal one-dimensional radius, and published CEP linear approximations.

    use super::*;

    fn assert_close(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() <= tol,
            "actual={actual} expected={expected} diff={}",
            (actual - expected).abs()
        );
    }

    fn assert_rel(actual: f64, expected: f64, rel: f64) {
        let tol = expected.abs() * rel;
        assert_close(actual, expected, tol);
    }

    #[test]
    fn isotropic_rayleigh_constants_match_closed_form() {
        let sigma = 2.5;
        let cov = [
            [sigma * sigma, 0.0, 0.0],
            [0.0, sigma * sigma, 0.0],
            [0.0, 0.0, sigma * sigma],
        ];
        let metrics = metrics_from_enu_covariance_m2(cov).expect("metrics");
        assert_rel(metrics.cep_m.radius_m, 1.177_410 * sigma, 1.0e-6);
        assert_rel(metrics.r95_m.radius_m, 2.447_747 * sigma, 1.0e-6);
        assert_rel(metrics.r99_m.radius_m, 3.034_854 * sigma, 1.0e-6);
        assert_rel(metrics.drms_m, core::f64::consts::SQRT_2 * sigma, 1.0e-6);
        assert_rel(
            metrics.two_drms_m,
            2.0 * core::f64::consts::SQRT_2 * sigma,
            1.0e-6,
        );
        assert_eq!(
            metrics.ellipse.orientation_rad.to_bits(),
            core::f64::consts::FRAC_PI_2.to_bits()
        );
    }

    #[test]
    fn horizontal_ellipse_exposes_principal_axes() {
        let cov = [[4.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 1.0]];
        let ellipse = error_ellipse_from_enu_m2(cov).expect("ellipse");
        let axes = dop::error_ellipse_2x2_unit([[4.0, 1.0], [1.0, 2.0]]).expect("axes");
        assert_eq!(ellipse.semi_major_m.to_bits(), axes.semi_major.to_bits());
        assert_eq!(ellipse.semi_minor_m.to_bits(), axes.semi_minor.to_bits());
        assert_eq!(
            ellipse.orientation_rad.to_bits(),
            axes.orientation_rad.to_bits()
        );
    }

    #[test]
    #[cfg(sidereon_repo_tests)]
    fn horizontal_ellipse_matches_independent_axis_bits() {
        let doc: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/dop_multi_golden.json")).unwrap();
        let case = doc["ellipses"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| {
                case["covariance"]
                    == serde_json::json!([
                        "4010000000000000",
                        "3ff0000000000000",
                        "4000000000000000"
                    ])
            })
            .expect("reference for the coupled ENU block");
        let ellipse =
            error_ellipse_from_enu_m2([[4.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 1.0]]).unwrap();
        for (actual, field) in [
            (ellipse.semi_major_m, "unit_semi_major"),
            (ellipse.semi_minor_m, "unit_semi_minor"),
            (ellipse.orientation_rad, "orientation_rad"),
        ] {
            let expected = u64::from_str_radix(case[field].as_str().unwrap(), 16).unwrap();
            assert_eq!(actual.to_bits(), expected, "{field}");
        }
    }

    #[test]
    fn error_radii_survive_overflowing_horizontal_variance_sums() {
        let m = f64::MAX;
        let covariance = [[m, 0.0, 0.0], [0.0, m, 0.0], [0.0, 0.0, 0.0]];
        let metrics = metrics_from_enu_covariance_m2(covariance).unwrap();
        let rms = f64::from_bits(0x5ff6_a09e_667f_3bcc);
        // The unscaled binary64 variance sum and Rayleigh CDF intermediates
        // overflow. The expected values are sqrt(2 MAX) and the Rayleigh
        // quantiles sqrt(-2 MAX ln(1 - p)), rounded from 300-bit evaluations.
        // The bound allows the eigensolve's scaling, the scaled norms, and the
        // 64-node quadrature followed by bisection.
        let bound = 32.0 * f64::EPSILON;
        assert_rel(metrics.drms_m, rms, bound);
        assert_rel(metrics.mrse_m, rms, bound);
        assert_rel(metrics.two_drms_m, 2.0 * rms, bound);
        for (p, actual, bits) in [
            (0.5, metrics.cep_m.radius_m, 0x5ff2_d6ab_e44a_fc43),
            (0.95, metrics.r95_m.radius_m, 0x6003_94fc_4a55_4b46),
            (0.99, metrics.r99_m.radius_m, 0x6008_4761_ab6c_5b99),
        ] {
            assert_rel(actual, f64::from_bits(bits), bound);
            let direct = horizontal_radius_at(covariance, p).unwrap().radius_m;
            assert_eq!(direct.to_bits(), actual.to_bits());
        }
        assert_rel(
            metrics.sep_m.radius_m,
            f64::from_bits(0x5ff2_d6ab_e44a_fc43),
            bound,
        );
    }

    #[test]
    fn two_drms_coverage_spans_isotropic_to_elongated_cases() {
        let isotropic_r = 2.0 * (2.0_f64).sqrt();
        let isotropic = horizontal_probability_radius(1.0, 1.0, isotropic_r);
        assert_close(isotropic, 1.0 - libm::exp(-4.0_f64), 1.0e-12);

        let elongated_r = 2.0 * (100.0_f64 + 1.0e-4).sqrt();
        let elongated = horizontal_probability_radius(100.0, 1.0e-4, elongated_r);
        assert!((0.954..0.955).contains(&elongated), "elongated={elongated}");
    }

    #[test]
    fn isotropic_three_dimensional_constants_match_spec_values() {
        let sigma = 3.0;
        let cov = [
            [sigma * sigma, 0.0, 0.0],
            [0.0, sigma * sigma, 0.0],
            [0.0, 0.0, sigma * sigma],
        ];
        let metrics = metrics_from_enu_covariance_m2(cov).expect("metrics");
        assert_close(metrics.sep_m.radius_m, 1.537_580 * sigma, 1.0e-6);
        assert_close(metrics.mrse_m, 1.732_051 * sigma, 1.0e-6);
        assert_close(metrics.vep_m, 0.674_490 * sigma, 1.0e-6);
    }

    #[test]
    fn anisotropic_cep_reports_exact_and_validity_flag() {
        let cov = [[4.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let cep = horizontal_radius_at(cov, 0.5).expect("cep");
        assert_close(cep.radius_m, 1.740_834_856_488_325, 1.0e-12);
        assert!(cep.approx_valid);

        let thin = [[4.0, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 1.0]];
        let thin_cep = horizontal_radius_at(thin, 0.5).expect("thin cep");
        assert!(!thin_cep.approx_valid);
        assert_close(thin_cep.radius_m, 1.348_980, 1.0e-3);
    }

    #[test]
    fn quadrature_recovers_isotropic_rayleigh_closed_form() {
        let sigma = 4.0;
        let probability = 0.95_f64;
        let radius = sigma * (-2.0_f64 * libm::log(1.0 - probability)).sqrt();
        let got = horizontal_probability_radius(sigma * sigma, sigma * sigma, radius);
        assert_close(got, probability, 1.0e-12);
    }

    #[test]
    fn degenerate_and_bad_covariances_do_not_produce_tight_numbers() {
        let rank1 = [[9.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        let cep = horizontal_radius_at(rank1, 0.5).expect("rank one cep");
        let ellipse = error_ellipse_from_enu_m2(rank1).expect("rank one ellipse");
        assert_close(cep.radius_m, 2.023_469, 1.0e-6);
        assert_eq!(ellipse.semi_minor_m.to_bits(), 0.0_f64.to_bits());

        let non_psd = [[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert_eq!(
            horizontal_radius_at(non_psd, 0.5),
            Err(ErrorMetricsError::NotPositiveSemidefinite)
        );

        let huge = [[1.0e12, 0.0, 0.0], [0.0, 1.0e12, 0.0], [0.0, 0.0, 1.0e12]];
        let huge_metrics = metrics_from_enu_covariance_m2(huge).expect("huge finite");
        assert!(huge_metrics.cep_m.radius_m.is_finite());
        assert!(huge_metrics.cep_m.radius_m > 1.0e6);

        let non_finite = [[f64::NAN, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert_eq!(
            metrics_from_enu_covariance_m2(non_finite),
            Err(ErrorMetricsError::NonFinite)
        );
    }

    #[test]
    fn spherical_radii_and_eigensolve_survive_overflowing_covariances() {
        let m = f64::MAX;
        // Reference radii and MRSE values are rounded from 50-digit mpmath
        // evaluations of the scaled chi(3) and Rayleigh integrals. The relative
        // bound covers the scaled 3x3 eigensolve, 64-node quadrature, and
        // 60-step bisection.
        let bound = 32.0 * f64::EPSILON;

        // Anisotropic full-rank covariance at f64::MAX scale.
        let aniso = [[m, 0.0, 0.0], [0.0, m, 0.0], [0.0, 0.0, m / 2.0]];
        let aniso_metrics = metrics_from_enu_covariance_m2(aniso).unwrap();
        let aniso_sep = f64::from_bits(0x5ff6_36e1_fd61_397f);
        let aniso_mrse = f64::from_bits(0x5ff9_4c58_3ada_5b52);
        assert_rel(aniso_metrics.sep_m.radius_m, aniso_sep, bound);
        assert_rel(aniso_metrics.mrse_m, aniso_mrse, bound);
        assert_eq!(
            spherical_radius_at(aniso, 0.5).unwrap().radius_m.to_bits(),
            aniso_metrics.sep_m.radius_m.to_bits()
        );

        // Extreme aspect ratio at f64::MAX scale reduces to the 2D Rayleigh median.
        let flat = [[m, 0.0, 0.0], [0.0, m, 0.0], [0.0, 0.0, 1.0]];
        let flat_metrics = metrics_from_enu_covariance_m2(flat).unwrap();
        let rayleigh_median = f64::from_bits(0x5ff2_d6ab_e44a_fc43);
        assert_rel(flat_metrics.sep_m.radius_m, rayleigh_median, bound);
        assert_eq!(
            spherical_radius_at(flat, 0.5).unwrap().radius_m.to_bits(),
            flat_metrics.sep_m.radius_m.to_bits()
        );

        // Coupled horizontal covariance whose largest eigenvalue (1.5 * MAX)
        // exceeds f64::MAX while MRSE and SEP remain finite.
        let coupled = [[m, m / 2.0, 0.0], [m / 2.0, m, 0.0], [0.0, 0.0, 0.0]];
        let coupled_metrics = metrics_from_enu_covariance_m2(coupled).unwrap();
        let coupled_mrse = f64::from_bits(0x5ff6_a09e_667f_3bcc);
        let coupled_sep = f64::from_bits(0x5ff2_0408_0b4f_a76f);
        assert_rel(coupled_metrics.mrse_m, coupled_mrse, bound);
        assert_rel(coupled_metrics.drms_m, coupled_mrse, bound);
        assert_rel(coupled_metrics.cep_m.radius_m, coupled_sep, bound);
        assert_rel(coupled_metrics.sep_m.radius_m, coupled_sep, bound);
        assert_eq!(
            spherical_radius_at(coupled, 0.5)
                .unwrap()
                .radius_m
                .to_bits(),
            coupled_metrics.sep_m.radius_m.to_bits()
        );

        // Coupled covariance at 1e200 scale where unscaled off-diagonal squares overflow.
        let large_coupled = [
            [9.0e200, 2.0e200, 0.0],
            [2.0e200, 4.0e200, 0.0],
            [0.0, 0.0, 0.0],
        ];
        let large_ellipse = error_ellipse_from_enu_m2(large_coupled).unwrap();
        let dop_ellipse =
            dop::error_ellipse_2x2_unit([[9.0e200, 2.0e200], [2.0e200, 4.0e200]]).unwrap();
        assert_eq!(
            large_ellipse.semi_major_m.to_bits(),
            dop_ellipse.semi_major.to_bits()
        );
        assert_eq!(
            large_ellipse.semi_minor_m.to_bits(),
            dop_ellipse.semi_minor.to_bits()
        );
        let large_metrics = metrics_from_enu_covariance_m2(large_coupled).unwrap();
        let large_mrse = f64::from_bits(0x54d0_7c01_8bb4_b461);
        let large_sep = f64::from_bits(0x54ca_498f_5a5a_e0af);
        assert_rel(large_metrics.mrse_m, large_mrse, bound);
        assert_rel(large_metrics.sep_m.radius_m, large_sep, bound);
        assert_eq!(
            horizontal_radius_at(large_coupled, 0.5)
                .unwrap()
                .radius_m
                .to_bits(),
            large_metrics.cep_m.radius_m.to_bits()
        );
        assert_eq!(
            spherical_radius_at(large_coupled, 0.5)
                .unwrap()
                .radius_m
                .to_bits(),
            large_metrics.sep_m.radius_m.to_bits()
        );

        // Full 3x3 coupled covariance at f64::MAX scale (eigenvalues 1.5 MAX, 0.75 MAX, 0.75 MAX).
        let q = m / 4.0;
        let full_coupled = [[m, q, q], [q, m, q], [q, q, m]];
        let full_metrics = metrics_from_enu_covariance_m2(full_coupled).unwrap();
        assert_rel(
            full_metrics.mrse_m,
            f64::from_bits(0x5ffb_b67a_e858_4caa),
            bound,
        );
        assert_rel(
            full_metrics.sep_m.radius_m,
            f64::from_bits(0x5ff8_3970_89ea_ab8c),
            bound,
        );

        // Subnormal isotropic covariance avoids variance-sum underflow in DRMS and MRSE.
        let tiny = f64::from_bits(1);
        let subnormal = [[tiny, 0.0, 0.0], [0.0, tiny, 0.0], [0.0, 0.0, tiny]];
        let sub_metrics = metrics_from_enu_covariance_m2(subnormal).unwrap();
        let sigma = tiny.sqrt();
        assert_rel(sub_metrics.drms_m, core::f64::consts::SQRT_2 * sigma, bound);
        assert_rel(sub_metrics.mrse_m, (3.0_f64).sqrt() * sigma, bound);
        assert_rel(
            sub_metrics.sep_m.radius_m,
            SEP_ISOTROPIC_MEDIAN * sigma,
            bound,
        );

        // Thin non-degenerate 3D ellipsoid and extreme-scale indefinite rejection.
        let thin = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0e-10]];
        assert_rel(
            spherical_radius_at(thin, 0.5).unwrap().radius_m,
            f64::from_bits(0x3ff2_d6ab_e44d_e755),
            bound,
        );
        for indefinite in [
            [
                [1.0e200, 2.0e200, 0.0],
                [2.0e200, 1.0e200, 0.0],
                [0.0, 0.0, 1.0e200],
            ],
            [
                [1.0e-200, 2.0e-200, 0.0],
                [2.0e-200, 1.0e-200, 0.0],
                [0.0, 0.0, 1.0e-200],
            ],
        ] {
            assert_eq!(
                spherical_radius_at(indefinite, 0.5),
                Err(ErrorMetricsError::NotPositiveSemidefinite)
            );
            assert_eq!(
                metrics_from_enu_covariance_m2(indefinite),
                Err(ErrorMetricsError::NotPositiveSemidefinite)
            );
        }
    }

    #[test]
    fn ecef_covariance_metrics_survive_rotation_rounding_on_rank_one_psd() {
        // Exact rank-1 PSD ECEF covariance v v^T for v = [1, 2, 3], whose
        // rotated ENU east/north block frequently has a -1 ULP exact determinant.
        let v = [1.0_f64, 2.0, 3.0];
        let cov_ecef = std::array::from_fn(|i| std::array::from_fn(|j| v[i] * v[j]));
        let expected_mrse = (14.0_f64).sqrt();
        let bound = 64.0 * f64::EPSILON;

        let mut negative_det_count = 0usize;
        for idx in 0..50 {
            let lat_deg = -75.0 + 3.1 * idx as f64;
            let lon_deg = -170.0 + 7.1 * idx as f64;
            let receiver =
                Wgs84Geodetic::new(lat_deg.to_radians(), lon_deg.to_radians(), 0.0).unwrap();
            let rotated = dop::rotate_covariance_ecef_to_enu_m2(cov_ecef, receiver).unwrap();
            let negative_det = dop::error_ellipse_2x2_unit([
                [rotated[0][0], rotated[0][1]],
                [rotated[1][0], rotated[1][1]],
            ])
            .is_err();
            if negative_det {
                negative_det_count += 1;
            }
            let metrics = metrics_from_ecef_covariance_m2(cov_ecef, receiver).unwrap();
            assert_rel(metrics.mrse_m, expected_mrse, bound);
            if negative_det {
                assert_eq!(metrics.ellipse.semi_minor_m.to_bits(), 0.0_f64.to_bits());
            } else {
                assert!(
                    metrics.ellipse.semi_minor_m <= 1.0e-7,
                    "semi_minor_m={}",
                    metrics.ellipse.semi_minor_m
                );
            }
            let r = dop::ecef_to_enu_rotation(receiver.lat_rad, receiver.lon_rad);
            let v_e = r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2];
            let v_n = r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2];
            assert_rel(metrics.ellipse.semi_major_m, libm::hypot(v_e, v_n), bound);
        }
        assert!(
            negative_det_count > 0,
            "test sweep must exercise negative rotated determinants"
        );

        // Rank-1 covariance aligned purely along local up: horizontal block is pure rounding noise.
        let receiver =
            Wgs84Geodetic::new(30.0_f64.to_radians(), 40.0_f64.to_radians(), 0.0).unwrap();
        let up = dop::ecef_to_enu_rotation(receiver.lat_rad, receiver.lon_rad)[2];
        let cov_up = std::array::from_fn(|i| std::array::from_fn(|j| up[i] * up[j]));
        let up_metrics = metrics_from_ecef_covariance_m2(cov_up, receiver).unwrap();
        assert_rel(up_metrics.mrse_m, 1.0, bound);
        assert_rel(up_metrics.sigma_u_m, 1.0, bound);
        assert!(up_metrics.ellipse.semi_major_m <= 1.0e-7);

        // Indefinite ECEF covariances are still rejected.
        let indefinite = [[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert_eq!(
            metrics_from_ecef_covariance_m2(indefinite, receiver),
            Err(ErrorMetricsError::NotPositiveSemidefinite)
        );
    }

    #[test]
    fn position_covariance_metrics_survive_geometry_and_rotation_rounding() {
        let receiver =
            Wgs84Geodetic::new(45.0_f64.to_radians(), 45.0_f64.to_radians(), 0.0).unwrap();
        let weights = [1.0_f64; 5];
        let mut positive_det_geometry_count = 0usize;
        let mut negative_det_geometry_count = 0usize;
        for k in 0..30 {
            let az0_deg = 10.0 + 11.3 * k as f64;
            for delta_deg in [1.0e-4, 1.0e-5, 1.0e-6, 1.0e-7, 1.0e-8] {
                let los = [
                    (az0_deg, 20.0),
                    (az0_deg, 50.0),
                    (az0_deg, 80.0),
                    (az0_deg + delta_deg, 50.0),
                    (az0_deg + 180.0, 30.0),
                ]
                .map(|(az, el)| dop::line_of_sight_from_az_el_deg(az, el, receiver).unwrap());
                let Ok(cov) =
                    dop::position_covariance_from_geometry_m2(&los, &weights, receiver, 1.0)
                else {
                    continue;
                };
                metrics_from_position_covariance(&cov).unwrap();
                // Where the cofactor comes from the column-scaled QR solve,
                // `enu_m2` is formed from the rotated factor and equals the
                // rotated ECEF block only in exact arithmetic. Both metric
                // routes are compared on the rotated ECEF block.
                let rotated = dop::rotate_covariance_ecef_to_enu_m2(cov.ecef_m2, receiver).unwrap();
                let rotated_cov = dop::PositionCovariance {
                    ecef_m2: cov.ecef_m2,
                    enu_m2: rotated,
                };
                let block = [
                    [rotated[0][0], rotated[0][1]],
                    [rotated[1][0], rotated[1][1]],
                ];
                let negative_det = dop::error_ellipse_2x2_unit(block).is_err();
                if negative_det {
                    negative_det_geometry_count += 1;
                } else if positive_det_geometry_count >= 4 {
                    continue;
                } else {
                    positive_det_geometry_count += 1;
                }
                let from_pos = metrics_from_position_covariance(&rotated_cov).unwrap();
                let from_ecef = metrics_from_ecef_covariance_m2(cov.ecef_m2, receiver).unwrap();
                assert_eq!(
                    from_pos.ellipse.semi_major_m.to_bits(),
                    from_ecef.ellipse.semi_major_m.to_bits()
                );
                assert_eq!(
                    from_pos.ellipse.semi_minor_m.to_bits(),
                    from_ecef.ellipse.semi_minor_m.to_bits()
                );
                assert_eq!(from_pos.mrse_m.to_bits(), from_ecef.mrse_m.to_bits());
                assert_eq!(
                    from_pos.sep_m.radius_m.to_bits(),
                    from_ecef.sep_m.radius_m.to_bits()
                );
            }
        }
        assert!(positive_det_geometry_count > 0);
        assert!(
            negative_det_geometry_count > 0,
            "geometry cases must exercise negative rotated determinants"
        );

        let v = [1.0_f64, 2.0, 3.0];
        let ecef_m2 = std::array::from_fn(|i| std::array::from_fn(|j| v[i] * v[j]));
        let mut negative_det_rotation_count = 0usize;
        for idx in 0..50 {
            let lat_deg = -75.0 + 3.1 * idx as f64;
            let lon_deg = -170.0 + 7.1 * idx as f64;
            let loc = Wgs84Geodetic::new(lat_deg.to_radians(), lon_deg.to_radians(), 0.0).unwrap();
            let enu_m2 = dop::rotate_covariance_ecef_to_enu_m2(ecef_m2, loc).unwrap();
            let cov = dop::PositionCovariance { ecef_m2, enu_m2 };
            let block = [[enu_m2[0][0], enu_m2[0][1]], [enu_m2[1][0], enu_m2[1][1]]];
            if dop::error_ellipse_2x2_unit(block).is_err() {
                negative_det_rotation_count += 1;
            }
            let from_pos = metrics_from_position_covariance(&cov).unwrap();
            let from_ecef = metrics_from_ecef_covariance_m2(ecef_m2, loc).unwrap();
            assert_eq!(
                from_pos.ellipse.semi_major_m.to_bits(),
                from_ecef.ellipse.semi_major_m.to_bits()
            );
            assert_eq!(
                from_pos.ellipse.semi_minor_m.to_bits(),
                from_ecef.ellipse.semi_minor_m.to_bits()
            );
            assert_eq!(from_pos.mrse_m.to_bits(), from_ecef.mrse_m.to_bits());
        }
        assert!(
            negative_det_rotation_count > 0,
            "rotation sweep must exercise negative rotated determinants"
        );

        let indefinite = dop::PositionCovariance {
            ecef_m2: [[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            enu_m2: [[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        };
        assert_eq!(
            metrics_from_position_covariance(&indefinite),
            Err(ErrorMetricsError::NotPositiveSemidefinite)
        );
    }

    #[test]
    fn spherical_radius_upper_tail_matches_mpmath_without_saturation() {
        // Expected values come from 40- to 60-digit mpmath roots of the
        // complementary chi(3) survival integral at p = 1 - eps/2 and at
        // p = 0.95 / 0.99. The bound covers 64-node quadrature and 60-step
        // bisection.
        let p_max = 1.0 - f64::EPSILON / 2.0;
        let bound = 32.0 * f64::EPSILON;

        let iso = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let iso_r = spherical_radius_at(iso, p_max).unwrap().radius_m;
        assert_rel(iso_r, f64::from_bits(0x4021_9854_3941_37a5), bound);
        assert_rel(
            spherical_radius_at(iso, 0.95).unwrap().radius_m,
            f64::from_bits(0x4006_5d26_71bd_074a),
            bound,
        );
        assert_rel(
            spherical_radius_at(iso, 0.99).unwrap().radius_m,
            f64::from_bits(0x400a_f21a_4603_e785),
            bound,
        );

        let near_iso = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0 - 1.0e-13]];
        let near_iso_r = spherical_radius_at(near_iso, p_max).unwrap().radius_m;
        assert!(
            iso_r >= near_iso_r,
            "isotropic radius {iso_r} must not fall below near-isotropic {near_iso_r}"
        );

        let aniso = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.5]];
        assert_rel(
            spherical_radius_at(aniso, p_max).unwrap().radius_m,
            f64::from_bits(0x4021_3959_9e6c_7091),
            bound,
        );

        let distinct = [[1.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.25]];
        assert_rel(
            spherical_radius_at(distinct, p_max).unwrap().radius_m,
            f64::from_bits(0x4020_b405_fd9d_e1e5),
            bound,
        );

        let m = f64::MAX;
        let max_aniso = [[m, 0.0, 0.0], [0.0, m, 0.0], [0.0, 0.0, m / 2.0]];
        assert_rel(
            spherical_radius_at(max_aniso, p_max).unwrap().radius_m,
            f64::from_bits(0x6021_3959_9e6c_7091),
            bound,
        );
    }

    #[test]
    fn horizontal_ellipse_uses_same_unit_ellipse_source_as_dop() {
        let cov = [[16.0, 3.0, 0.0], [3.0, 4.0, 0.0], [0.0, 0.0, 9.0]];
        let metrics_ellipse = error_ellipse_from_enu_m2(cov).expect("metrics ellipse");
        let dop_ellipse =
            dop::error_ellipse_2x2_unit([[16.0, 3.0], [3.0, 4.0]]).expect("dop ellipse");
        assert_eq!(
            metrics_ellipse.semi_major_m.to_bits(),
            dop_ellipse.semi_major.to_bits()
        );
    }
}
