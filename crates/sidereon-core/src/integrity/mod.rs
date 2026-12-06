//! Shared covariance and protection-metric primitives.
//!
//! This module holds the small numerical kernels used by protection-level and
//! position-error code: a symmetric 2x2 covariance eigensolve, row gain metrics,
//! and public special-function entry points.

use num_bigint::{BigInt, Sign};

use crate::astro::math::dyadic::{binary64_integer, round_binary64, BINARY64_SHIFT};
use crate::astro::math::linear::invert_symmetric_pd;
use crate::astro::math::netlib::symmetric_eigen_2x2;
pub use crate::astro::math::special::{erfc_inv, normal_q, normal_q_inv};
use crate::dop::ecef_to_enu_rotation;
use crate::frame::Wgs84Geodetic;

/// A confidence ellipse from an arbitrary 2x2 covariance block.
///
/// The semi-axes carry the square root unit of the covariance entries.
/// `orientation_rad` is measured from axis 0 toward axis 1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ErrorEllipse2 {
    /// Confidence probability associated with `chi_square_scale`.
    pub confidence: f64,
    /// Two-degree-of-freedom chi-square scale applied to the covariance
    /// eigenvalues.
    pub chi_square_scale: f64,
    /// Semi-major axis length.
    pub semi_major: f64,
    /// Semi-minor axis length.
    pub semi_minor: f64,
    /// Semi-major-axis orientation in radians.
    pub orientation_rad: f64,
}

/// Error returned by shared integrity primitives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntegrityError {
    /// At least one numeric input was NaN or infinite.
    NonFinite,
    /// The covariance has a negative eigenvalue.
    NotPositiveSemidefinite,
    /// A probability argument was outside `[0, 1)`.
    InvalidProbability {
        /// Reason the probability failed validation.
        reason: &'static str,
    },
    /// A design or weight input was malformed.
    InvalidInput {
        /// Name of the malformed field.
        field: &'static str,
        /// Validation failure reason.
        reason: &'static str,
    },
    /// The weighted design matrix was singular.
    Singular,
}

/// Gain rows in local ENU coordinates.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GainMatrix {
    pub(crate) enu_rows: [Vec<f64>; 3],
}

/// Rounding tolerance for internal callers whose 2x2 block is mathematically
/// positive semidefinite before binary64 projection or rotation.
const PSD_ROUNDING_TOL: f64 = 1.0e-12;

/// Confidence ellipse for a symmetric 2x2 covariance block.
///
/// The covariance is symmetrized by averaging the off-diagonal entries. The
/// principal axes come from its symmetric eigendecomposition and the
/// chi-square quantile at the requested confidence in `[0, 1)`. The major axis is
/// oriented toward nonnegative axis 0. Equal eigenvalues select axis 1.
///
/// The eigendecomposition follows LAPACK DSYEVD, which scales a matrix whose
/// largest entry lies outside `[2^-485, 2^485]`; a much smaller variance can
/// then give a zero axis. Where a rounded eigenvalue of a positive
/// semidefinite block is negative, or an axis overflows before its square
/// root, the axis is evaluated from the exact determinant or with separate
/// square roots.
pub fn error_ellipse_2x2(
    covariance: [[f64; 2]; 2],
    confidence: f64,
) -> Result<ErrorEllipse2, IntegrityError> {
    validate_probability(confidence)?;
    let scale = crate::quality::chi2_inv(confidence, 2).map_err(|_| {
        IntegrityError::InvalidProbability {
            reason: "out of range",
        }
    })?;
    error_ellipse_2x2_scaled(covariance, scale, confidence, None)
}

/// One-sigma ellipse for a symmetric 2x2 covariance block.
///
/// This uses the same eigensolve as [`error_ellipse_2x2`] with a unit scale.
/// The stored confidence is the two-degree-of-freedom probability associated
/// with a unit chi-square contour.
pub fn error_ellipse_2x2_unit(covariance: [[f64; 2]; 2]) -> Result<ErrorEllipse2, IntegrityError> {
    error_ellipse_2x2_scaled(covariance, 1.0, 1.0 - libm::exp(-0.5_f64), None)
}

/// Confidence ellipse for an internally projected or rotated 2x2 block whose
/// exact determinant may become slightly negative from binary64 rounding.
pub(crate) fn error_ellipse_2x2_from_psd(
    covariance: [[f64; 2]; 2],
    confidence: f64,
    reference_scale: f64,
) -> Result<ErrorEllipse2, IntegrityError> {
    validate_probability(confidence)?;
    let scale = crate::quality::chi2_inv(confidence, 2).map_err(|_| {
        IntegrityError::InvalidProbability {
            reason: "out of range",
        }
    })?;
    error_ellipse_2x2_scaled(covariance, scale, confidence, Some(reference_scale))
}

/// One-sigma ellipse for an internally projected or rotated 2x2 block whose
/// exact determinant may become slightly negative from binary64 rounding.
pub(crate) fn error_ellipse_2x2_unit_from_psd(
    covariance: [[f64; 2]; 2],
    reference_scale: f64,
) -> Result<ErrorEllipse2, IntegrityError> {
    error_ellipse_2x2_scaled(
        covariance,
        1.0,
        1.0 - libm::exp(-0.5_f64),
        Some(reference_scale),
    )
}

/// Standard deviation for one gain row and per-measurement sigmas.
pub fn metric_sigma(gain_row: &[f64], sigmas_m: &[f64]) -> f64 {
    metric_cross(gain_row, gain_row, sigmas_m).sqrt()
}

/// Covariance cross term for two gain rows and per-measurement sigmas.
pub fn metric_cross(gain_row_a: &[f64], gain_row_b: &[f64], sigmas_m: &[f64]) -> f64 {
    gain_row_a
        .iter()
        .zip(gain_row_b)
        .zip(sigmas_m)
        .map(|((&a, &b), &sigma)| a * b * sigma * sigma)
        .sum()
}

pub(crate) fn gain_matrix_enu_from_design_rows(
    design_rows: &[Vec<f64>],
    weights: &[f64],
    receiver: Wgs84Geodetic,
    n_state: usize,
) -> Result<GainMatrix, IntegrityError> {
    if weights.len() != design_rows.len() {
        return Err(invalid_input("weights", "length must match rows"));
    }
    if n_state < 3 {
        return Err(invalid_input("n_state", "must include position columns"));
    }
    if weights.iter().filter(|&&weight| weight > 0.0).count() < n_state {
        return Err(IntegrityError::Singular);
    }

    let mut normal = vec![vec![0.0_f64; n_state]; n_state];
    for (row, &weight) in design_rows.iter().zip(weights) {
        if row.len() != n_state {
            return Err(invalid_input("rows", "length must match state dimension"));
        }
        if !weight.is_finite() || weight < 0.0 {
            return Err(invalid_input("weights", "not finite non-negative"));
        }
        if row.iter().any(|value| !value.is_finite()) {
            return Err(invalid_input("rows", "not finite"));
        }
        if weight > 0.0 {
            for i in 0..n_state {
                for j in 0..n_state {
                    normal[i][j] += row[i] * weight * row[j];
                }
            }
        }
    }

    let inverse = invert_symmetric_pd(&normal).ok_or(IntegrityError::Singular)?;
    let mut ecef_rows = [
        vec![0.0; design_rows.len()],
        vec![0.0; design_rows.len()],
        vec![0.0; design_rows.len()],
    ];
    for (measurement_idx, (design, &weight)) in design_rows.iter().zip(weights).enumerate() {
        if weight == 0.0 {
            continue;
        }
        for state_idx in 0..3 {
            let mut value = 0.0;
            for col in 0..n_state {
                value += inverse[state_idx][col] * design[col] * weight;
            }
            ecef_rows[state_idx][measurement_idx] = value;
        }
    }

    let r = ecef_to_enu_rotation(receiver.lat_rad, receiver.lon_rad);
    let mut enu_rows = [
        vec![0.0; design_rows.len()],
        vec![0.0; design_rows.len()],
        vec![0.0; design_rows.len()],
    ];
    for coord in 0..3 {
        for measurement_idx in 0..design_rows.len() {
            enu_rows[coord][measurement_idx] = r[coord][0] * ecef_rows[0][measurement_idx]
                + r[coord][1] * ecef_rows[1][measurement_idx]
                + r[coord][2] * ecef_rows[2][measurement_idx];
        }
    }

    Ok(GainMatrix { enu_rows })
}

fn error_ellipse_2x2_scaled(
    covariance: [[f64; 2]; 2],
    chi_square_scale: f64,
    confidence: f64,
    psd_reference_scale: Option<f64>,
) -> Result<ErrorEllipse2, IntegrityError> {
    for row in covariance {
        if row.iter().any(|value| !value.is_finite()) {
            return Err(IntegrityError::NonFinite);
        }
    }

    let a = covariance[0][0];
    let c = covariance[1][1];
    let (upper, lower) = (covariance[0][1], covariance[1][0]);
    let sum = upper + lower;
    let b = if sum.is_finite() {
        0.5 * sum
    } else {
        0.5 * upper + 0.5 * lower
    };
    let determinant = exact_determinant(a, b, c);
    let is_exact_psd = a >= 0.0 && c >= 0.0 && determinant.sign() != Sign::Minus;
    if !is_exact_psd && psd_reference_scale.is_none() {
        return Err(IntegrityError::NotPositiveSemidefinite);
    }
    let ([minor, major], scale, [mut east, mut north]) = symmetric_eigen_2x2(a, b, c);
    if !is_exact_psd {
        let ref_scale = psd_reference_scale.unwrap_or(0.0);
        let ref_norm = a.abs().max(b.abs()).max(c.abs()).max(ref_scale.abs());
        let limit = -PSD_ROUNDING_TOL * (ref_norm / scale);
        if !minor.is_finite() || !major.is_finite() || minor < limit {
            return Err(IntegrityError::NotPositiveSemidefinite);
        }
    }
    // The reference axis is sqrt((lambda * scale) * chi_square_scale). Keep
    // it wherever that is finite, including values that rounded to zero.
    let axis = |value: f64| {
        let squared_axis = (value * scale) * chi_square_scale;
        (value >= 0.0 && squared_axis >= 0.0 && squared_axis.is_finite())
            .then(|| squared_axis.sqrt())
    };
    // A product past the binary64 range: take the roots separately.
    let semi_major = if major <= 0.0 {
        0.0
    } else {
        axis(major).unwrap_or_else(|| major.sqrt() * scale.sqrt() * chi_square_scale.sqrt())
    };
    let semi_minor = axis(minor).unwrap_or_else(|| {
        if minor >= 0.0 {
            minor.sqrt() * scale.sqrt() * chi_square_scale.sqrt()
        } else if is_exact_psd {
            // Rounding made the eigenvalue of a positive semidefinite matrix
            // negative. The smaller eigenvalue is det / lambda_max.
            minor_axis_from_determinant(&determinant, major, scale, chi_square_scale)
        } else {
            0.0
        }
    });
    if east < 0.0 {
        east = -east;
        north = -north;
    }
    let orientation_rad = libm::atan2(north, east);
    Ok(ErrorEllipse2 {
        confidence,
        chi_square_scale,
        semi_major,
        semi_minor,
        orientation_rad,
    })
}

/// `a c - b^2` in units of `2^-2148`.
fn exact_determinant(a: f64, b: f64, c: f64) -> BigInt {
    let product = |x: f64, y: f64| {
        let (x, x_shift) = binary64_integer(x).unwrap_or_default();
        let (y, y_shift) = binary64_integer(y).unwrap_or_default();
        BigInt::from(i128::from(x) * i128::from(y)) << (x_shift + y_shift)
    };
    product(a, c) - product(b, b)
}

/// `sqrt(det / (major * scale) * chi_square_scale)` with exponents kept apart.
fn minor_axis_from_determinant(
    determinant: &BigInt,
    major: f64,
    scale: f64,
    chi_square_scale: f64,
) -> f64 {
    let bits = determinant.bits();
    if bits == 0 || chi_square_scale == 0.0 {
        return 0.0;
    }
    let leading = usize::try_from(bits - 1).unwrap_or(usize::MAX);
    let det = round_binary64(determinant, leading);
    let det_exponent = i32::try_from(leading).unwrap_or(i32::MAX) - 2 * BINARY64_SHIFT as i32;
    let (major, major_exponent) = libm::frexp(major);
    let (scale, scale_exponent) = libm::frexp(scale);
    let (chi, chi_exponent) = libm::frexp(chi_square_scale);
    let exponent = det_exponent - major_exponent - scale_exponent + chi_exponent;
    let mantissa = libm::scalbn((det * chi) / (major * scale), exponent.rem_euclid(2));
    libm::scalbn(mantissa.sqrt(), exponent.div_euclid(2))
}

fn validate_probability(value: f64) -> Result<(), IntegrityError> {
    if !value.is_finite() {
        return Err(IntegrityError::InvalidProbability {
            reason: "not finite",
        });
    }
    if !(0.0..1.0).contains(&value) {
        return Err(IntegrityError::InvalidProbability {
            reason: "out of range",
        });
    }
    Ok(())
}

fn invalid_input(field: &'static str, reason: &'static str) -> IntegrityError {
    IntegrityError::InvalidInput { field, reason }
}
