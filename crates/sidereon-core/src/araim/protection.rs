use crate::id::GnssSystem;
#[cfg(test)]
pub(crate) use crate::integrity::metric_sigma;
use crate::integrity::{gain_matrix_enu_from_design_rows, GainMatrix, IntegrityError};

use super::{clock_system_for_row, AraimError, AraimGeometry};

/// Supplies per-row range sigmas for ARAIM protection and reliability designs.
///
/// Implementations must return externally supplied, positive finite values.
/// These values are treated as model input. They are never estimated from
/// residuals or measured ranges by the reliability design path.
pub trait ProtectionModel {
    /// Integrity one-sigma range error for a geometry row, meters.
    fn sigma_int_m(&self, row: &super::AraimRow) -> Result<f64, AraimError>;

    /// Accuracy one-sigma range error for a geometry row, meters.
    fn sigma_acc_m(&self, row: &super::AraimRow) -> Result<f64, AraimError>;
}

pub(crate) fn gain_matrix_enu(
    geometry: &AraimGeometry,
    weights: &[f64],
) -> Result<GainMatrix, AraimError> {
    gain_matrix_enu_for_clock_systems(geometry, weights, &geometry.clock_systems)
}

pub(crate) fn gain_matrix_enu_for_clock_systems(
    geometry: &AraimGeometry,
    weights: &[f64],
    clock_systems: &[GnssSystem],
) -> Result<GainMatrix, AraimError> {
    if weights.len() != geometry.rows.len() || clock_systems.is_empty() {
        return Err(AraimError::InsufficientGeometry);
    }
    let n_state = 3 + clock_systems.len();
    if weights.iter().filter(|&&weight| weight > 0.0).count() < n_state {
        return Err(AraimError::InsufficientGeometry);
    }
    if weights
        .iter()
        .any(|&weight| !weight.is_finite() || weight < 0.0)
    {
        return Err(AraimError::NumericalFailure);
    }

    let mut design_rows: Vec<Vec<f64>> = Vec::with_capacity(geometry.rows.len());
    for (row, &weight) in geometry.rows.iter().zip(weights) {
        let design = if weight > 0.0 {
            design_row(clock_systems, row)?
        } else {
            vec![0.0; n_state]
        };
        design_rows.push(design);
    }

    gain_matrix_enu_from_design_rows(&design_rows, weights, geometry.receiver, n_state)
        .map_err(map_integrity_error)
}

#[cfg(test)]
pub(crate) fn metric_bias(gain_row: &[f64], biases_m: &[f64]) -> f64 {
    gain_row
        .iter()
        .zip(biases_m)
        .map(|(&s, &bias)| s.abs() * bias)
        .sum()
}

pub(crate) fn design_row(
    clock_systems: &[GnssSystem],
    row: &super::AraimRow,
) -> Result<Vec<f64>, AraimError> {
    let mut design = vec![0.0_f64; 3 + clock_systems.len()];
    let los = row.line_of_sight;
    if !los.e_x.is_finite()
        || !los.e_y.is_finite()
        || !los.e_z.is_finite()
        || !row.elevation_rad.is_finite()
    {
        return Err(AraimError::InsufficientGeometry);
    }
    design[0] = -los.e_x;
    design[1] = -los.e_y;
    design[2] = -los.e_z;
    let clock_system = clock_system_for_row(row.system, clock_systems);
    let clock_idx = clock_systems
        .iter()
        .position(|&system| system == clock_system)
        .ok_or(AraimError::InsufficientGeometry)?;
    design[3 + clock_idx] = 1.0;
    Ok(design)
}

fn map_integrity_error(error: IntegrityError) -> AraimError {
    match error {
        IntegrityError::Singular => AraimError::InsufficientGeometry,
        IntegrityError::InvalidInput { .. }
        | IntegrityError::NonFinite
        | IntegrityError::NotPositiveSemidefinite
        | IntegrityError::InvalidProbability { .. } => AraimError::NumericalFailure,
    }
}
