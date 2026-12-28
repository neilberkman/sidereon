//! SBAS single-hypothesis protection levels.
//!
//! This module is sans-IO. Callers supply snapshot geometry and an externally
//! supplied range-error model. Message decoding and correction storage remain
//! in [`crate::sbas`].

pub mod error_model;

pub use crate::araim::{AraimGeometry as ProtectionGeometry, AraimRow as ProtectionRow};
pub use error_model::{
    give_variance_m2_for_givei, sbas_obliquity_factor, sigma_air_multipath_m,
    sigma_flt_m_for_udrei, sigma_tropo_m, udre_variance_m2_for_udrei, AirborneModel,
    DegradationParams, SbasErrorModel, SbasSisError, SBAS_IONOSPHERE_SHELL_HEIGHT_KM,
};

use crate::araim::protection::design_row;
use crate::araim::subset_solutions::names_a_satellite_twice;
use crate::araim::{AraimError, ProtectionModel};
use crate::astro::math::netlib;
use crate::dop::{design_rows_have_full_rank, ecef_to_enu_rotation};
use crate::integrity::{error_ellipse_2x2_unit_from_psd, IntegrityError};

/// Fixed SBAS protection-level multipliers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SbasKMultipliers {
    /// Horizontal multiplier applied to the horizontal semi-major axis.
    pub k_h: f64,
    /// Vertical multiplier applied to the vertical one-sigma standard deviation.
    pub k_v: f64,
}

impl SbasKMultipliers {
    /// DO-229 precision-approach multipliers.
    pub const PRECISION_APPROACH: Self = Self {
        k_h: 6.0,
        k_v: 5.33,
    };

    /// DO-229 en-route through non-precision-approach multipliers.
    pub const EN_ROUTE_NPA: Self = Self {
        k_h: 6.18,
        k_v: 5.33,
    };
}

/// SBAS protection-level output for one geometry snapshot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SbasProtection {
    /// Horizontal protection level, meters.
    pub hpl_m: f64,
    /// Vertical protection level, meters.
    pub vpl_m: f64,
    /// Horizontal one-sigma semi-major axis, meters.
    pub d_major_m: f64,
    /// Vertical one-sigma standard deviation, meters.
    pub sigma_u_m: f64,
    /// East one-sigma standard deviation, meters.
    pub d_east_m: f64,
    /// North one-sigma standard deviation, meters.
    pub d_north_m: f64,
    /// East-north covariance term, square meters.
    pub d_en_m2: f64,
}

/// SBAS protection-level input or numerical failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SbasPlError {
    /// The geometry does not have enough independent rows for the active clocks,
    /// or names a satellite twice.
    #[error("insufficient SBAS protection-level geometry")]
    InsufficientGeometry,
    /// A matrix operation or covariance projection failed.
    #[error("SBAS protection-level numerical failure")]
    NumericalFailure,
    /// The supplied error model is missing, non-finite, or outside its domain.
    #[error("invalid SBAS protection-level error model")]
    InvalidErrorModel,
    /// A satellite position was refused because producing it reads UT1
    /// outside the UT1 table under a strict UT1 policy.
    #[error("SBAS protection-level satellite position refused: {0}")]
    Ut1OutsideCoverage(crate::astro::time::DegradeReason),
}

/// Compute DO-229 SBAS HPL and VPL from geometry and supplied range sigmas.
///
/// The protection model supplies one externally determined range sigma per
/// geometry row, and each row is weighted by `1 / sigma^2`. With the ECEF
/// design `G` (negated line of sight and one clock column per clock system)
/// and `W` the diagonal weights, the function evaluates the weighted
/// least-squares gain `S = (G^T W G)^-1 G^T W` as NumPy's `linalg.solve` does
/// with netlib LAPACK (DGESV), rotates its position rows into local ENU,
/// projects the diagonal range covariance through them, evaluates the largest
/// eigenvalue of the horizontal 2x2 covariance block with the eigensolve of
/// [`crate::integrity::error_ellipse_2x2_unit`] (DSYEVD), and applies the fixed
/// SBAS K multipliers. Each matrix product follows the netlib DGEMM order of
/// `G.T @ W`, `@ G`, `R @ S[:3]` and `(E @ diag(sigma**2)) @ E.T`.
///
/// Geometry whose weighted design rows are rank-deficient in exact arithmetic
/// returns [`SbasPlError::InsufficientGeometry`], as does a satellite named twice.
/// A sigma whose square
/// overflows gives its row zero weight and no covariance term.
pub fn sbas_protection_levels(
    geometry: &ProtectionGeometry,
    model: &dyn ProtectionModel,
    k: SbasKMultipliers,
) -> Result<SbasProtection, SbasPlError> {
    validate_k(k)?;
    if geometry.rows.is_empty() || names_a_satellite_twice(geometry) {
        return Err(SbasPlError::InsufficientGeometry);
    }

    let mut sigmas_m = Vec::with_capacity(geometry.rows.len());
    for row in &geometry.rows {
        let sigma_m = model.sigma_int_m(row).map_err(map_model_error)?;
        if !valid_positive_finite(sigma_m) {
            return Err(SbasPlError::InvalidErrorModel);
        }
        sigmas_m.push(sigma_m);
    }
    let weights = sigmas_m
        .iter()
        .map(|sigma_m| 1.0 / (sigma_m * sigma_m))
        .collect::<Vec<_>>();
    let gain = weighted_gain(weighted_system(geometry, &weights)?)?;
    let gain_enu = enu_gain(&gain, geometry);

    let covariance =
        |a: usize, b: usize| projected_covariance(&gain_enu[a], &gain_enu[b], &sigmas_m, &weights);
    let (east_m2, north_m2, up_m2, d_en_m2) = (
        covariance(0, 0),
        covariance(1, 1),
        covariance(2, 2),
        covariance(0, 1),
    );
    if [east_m2, north_m2, up_m2, d_en_m2]
        .iter()
        .any(|value| !value.is_finite())
    {
        return Err(SbasPlError::NumericalFailure);
    }

    let ellipse = error_ellipse_2x2_unit_from_psd([[east_m2, d_en_m2], [d_en_m2, north_m2]], 0.0)
        .map_err(map_integrity_error)?;
    let d_major_m = ellipse.semi_major;
    let sigma_u_m = up_m2.sqrt();
    Ok(SbasProtection {
        hpl_m: k.k_h * d_major_m,
        vpl_m: k.k_v * sigma_u_m,
        d_major_m,
        sigma_u_m,
        d_east_m: east_m2.sqrt(),
        d_north_m: north_m2.sqrt(),
        d_en_m2,
    })
}

/// Weighted design transpose and normal matrix of the protection geometry.
#[derive(Debug, Clone, PartialEq)]
struct WeightedSystem {
    /// `B = G^T W`, one row per state and one column per geometry row.
    weighted_transpose: Vec<Vec<f64>>,
    /// `N = B G`, one row per state.
    normal: Vec<Vec<f64>>,
}

/// Form `B = G^T W` and `N = B G` in netlib DGEMM order.
///
/// Each entry of `B` is a single product, which DGEMM adds to zero; each
/// entry of `N` sums its products in row order from zero.
fn weighted_system(
    geometry: &ProtectionGeometry,
    weights: &[f64],
) -> Result<WeightedSystem, SbasPlError> {
    let clock_systems = &geometry.clock_systems;
    let n_state = 3 + clock_systems.len();
    if weights.len() != geometry.rows.len()
        || clock_systems.is_empty()
        || weights.iter().filter(|&&weight| weight > 0.0).count() < n_state
    {
        return Err(SbasPlError::InsufficientGeometry);
    }
    if weights
        .iter()
        .any(|&weight| !weight.is_finite() || weight < 0.0)
    {
        return Err(SbasPlError::NumericalFailure);
    }
    let design = geometry
        .rows
        .iter()
        .zip(weights)
        .map(|(row, &weight)| {
            if weight > 0.0 {
                design_row(clock_systems, row).map_err(map_araim_error)
            } else {
                Ok(vec![0.0; n_state])
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    // Rounding in the normal matrix can leave nonzero pivots for dependent rows.
    if !design_rows_have_full_rank(&design, weights) {
        return Err(SbasPlError::InsufficientGeometry);
    }

    let weighted_transpose = (0..n_state)
        .map(|state| {
            design
                .iter()
                .zip(weights)
                .map(|(row, &weight)| 0.0 + row[state] * weight)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let normal = weighted_transpose
        .iter()
        .map(|weighted| {
            (0..n_state)
                .map(|col| {
                    weighted
                        .iter()
                        .zip(&design)
                        .fold(0.0, |sum, (&value, row)| sum + value * row[col])
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    Ok(WeightedSystem {
        weighted_transpose,
        normal,
    })
}

/// The least-squares gain `S` solving `N S = B` with DGESV, one row per state
/// and one column per geometry row.
fn weighted_gain(system: WeightedSystem) -> Result<Vec<Vec<f64>>, SbasPlError> {
    netlib::solve(system.normal, system.weighted_transpose).ok_or(SbasPlError::InsufficientGeometry)
}

/// East, north and up gain rows `R S[:3]`, each entry summed from zero in
/// netlib DGEMM order.
fn enu_gain(gain: &[Vec<f64>], geometry: &ProtectionGeometry) -> [Vec<f64>; 3] {
    let r = ecef_to_enu_rotation(geometry.receiver.lat_rad, geometry.receiver.lon_rad);
    r.map(|axis| {
        (0..geometry.rows.len())
            .map(|row| {
                0.0 + axis[0] * gain[0][row] + axis[1] * gain[1][row] + axis[2] * gain[2][row]
            })
            .collect()
    })
}

/// Covariance of two gain rows under the diagonal range covariance, summed
/// from zero as the netlib DGEMM product `(a @ diag(sigma**2)) @ b.T`.
///
/// A row of zero weight has a zero gain column. Its sigma squared is
/// infinite, so its term is left out rather than formed as zero times
/// infinity.
fn projected_covariance(a: &[f64], b: &[f64], sigmas_m: &[f64], weights: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .zip(sigmas_m.iter().zip(weights))
        .filter(|&(_, (_, &weight))| weight != 0.0)
        .fold(0.0, |sum, ((&a, &b), (&sigma_m, _))| {
            sum + (a * (sigma_m * sigma_m)) * b
        })
}

fn validate_k(k: SbasKMultipliers) -> Result<(), SbasPlError> {
    if valid_positive_finite(k.k_h) && valid_positive_finite(k.k_v) {
        Ok(())
    } else {
        Err(SbasPlError::InvalidErrorModel)
    }
}

fn valid_positive_finite(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

fn map_model_error(error: AraimError) -> SbasPlError {
    match error {
        AraimError::InsufficientGeometry => SbasPlError::InsufficientGeometry,
        AraimError::InvalidIsm
        | AraimError::InvalidAllocation
        | AraimError::UnsupportedConstellation(_) => SbasPlError::InvalidErrorModel,
        AraimError::UnmonitorableFaultMass | AraimError::NumericalFailure => {
            SbasPlError::NumericalFailure
        }
        AraimError::Ut1OutsideCoverage(reason) => SbasPlError::Ut1OutsideCoverage(reason),
    }
}

fn map_araim_error(error: AraimError) -> SbasPlError {
    match error {
        AraimError::InsufficientGeometry => SbasPlError::InsufficientGeometry,
        AraimError::InvalidIsm
        | AraimError::InvalidAllocation
        | AraimError::UnsupportedConstellation(_) => SbasPlError::InvalidErrorModel,
        AraimError::UnmonitorableFaultMass | AraimError::NumericalFailure => {
            SbasPlError::NumericalFailure
        }
        AraimError::Ut1OutsideCoverage(reason) => SbasPlError::Ut1OutsideCoverage(reason),
    }
}

fn map_integrity_error(error: IntegrityError) -> SbasPlError {
    match error {
        IntegrityError::Singular => SbasPlError::InsufficientGeometry,
        IntegrityError::InvalidInput { .. }
        | IntegrityError::NonFinite
        | IntegrityError::NotPositiveSemidefinite
        | IntegrityError::InvalidProbability { .. } => SbasPlError::NumericalFailure,
    }
}

#[cfg(test)]
mod tests;
