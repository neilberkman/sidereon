//! Exact comparison of SPP results, and the mixed batch the batch SPP tests of
//! `sidereon-core` and `sidereon` solve.
//!
//! The parent module brings the compared types into scope. Floats compare by
//! `to_bits`, so `-0.0` differs from `0.0` and a NaN matches only the same
//! payload. Variants, tags, counts and vector order compare exactly. Each
//! comparison returns the path and values of the first difference.

use super::*;

type Difference = Result<(), String>;

/// Good epochs interleaved with inputs that fail in distinct ways, each derived
/// from one of the first three of `good`:
///
/// 0. `good[0]`;
/// 1. `good[1]` with its first observation repeated;
/// 2. `good[1]` with robust reweighting and an extra non-positive pseudorange
///    for its first satellite, which the solve reports as rejected;
/// 3. `good[2]` with a NaN receive time;
/// 4. `good[2]`;
/// 5. `good[0]` cut to its first three observations;
/// 6. `good[1]` with day of year 0.
///
/// [`MIXED_BATCH_OUTCOMES`] is what each one solves to against the SP3 product.
pub fn mixed_batch(good: &[SolveInputs]) -> Vec<SolveInputs> {
    assert!(
        good.len() >= 3,
        "the mixed batch is built from three good epochs"
    );
    let mut duplicate = good[1].clone();
    duplicate.observations.push(duplicate.observations[0]);
    let mut robust = good[1].clone();
    robust.robust = Some(RobustConfig::default());
    let mut rejected = robust.observations[0];
    rejected.pseudorange_m = -1.0;
    robust.observations.push(rejected);
    let mut non_finite_time = good[2].clone();
    non_finite_time.t_rx_j2000_s = f64::NAN;
    let mut too_few = good[0].clone();
    too_few.observations.truncate(3);
    let mut day_out_of_range = good[1].clone();
    day_out_of_range.day_of_year = 0.0;
    vec![
        good[0].clone(),
        duplicate,
        robust,
        non_finite_time,
        good[2].clone(),
        too_few,
        day_out_of_range,
    ]
}

/// The outcome of each element of [`mixed_batch`] against the SP3 product.
pub const MIXED_BATCH_OUTCOMES: [&str; 7] = [
    "solved",
    "duplicate observation",
    "solved",
    "non-finite receive time",
    "solved",
    "too few satellites",
    "day of year out of range",
];

/// The kind of an SPP result, in the terms of [`MIXED_BATCH_OUTCOMES`].
pub fn outcome(result: Result<&ReceiverSolution, &SolvePolicyError>) -> &'static str {
    match result {
        Ok(_) => "solved",
        Err(SolvePolicyError::Solve(SppError::DuplicateObservation { .. })) => {
            "duplicate observation"
        }
        Err(SolvePolicyError::Solve(SppError::InvalidInput {
            field: "t_rx_j2000_s",
            kind: SppInputErrorKind::NonFinite,
        })) => "non-finite receive time",
        Err(SolvePolicyError::Solve(SppError::TooFewSatellites { .. })) => "too few satellites",
        Err(SolvePolicyError::Solve(SppError::InvalidInput {
            field: "day_of_year",
            kind: SppInputErrorKind::OutOfRange,
        })) => "day of year out of range",
        Err(_) => "another failure",
    }
}

/// Compare two single-epoch SPP results field by field.
pub fn same_policy_result(
    path: &str,
    a: Result<&ReceiverSolution, &SolvePolicyError>,
    b: Result<&ReceiverSolution, &SolvePolicyError>,
) -> Difference {
    match (a, b) {
        (Ok(a), Ok(b)) => same_solution(path, a, b),
        (Err(a), Err(b)) => same_policy_error(path, a, b),
        (Ok(_), Err(b)) => Err(format!("{path}: solved != {b:?}")),
        (Err(a), Ok(_)) => Err(format!("{path}: {a:?} != solved")),
    }
}

/// Compare two SPP solutions field by field.
pub fn same_solution(path: &str, a: &ReceiverSolution, b: &ReceiverSolution) -> Difference {
    // Outside `sidereon-core` the struct is non-exhaustive, so the pattern ends
    // in `..`; it names every field all the same.
    let ReceiverSolution {
        position,
        geodetic,
        rx_clock_s,
        rx_clock_drift_s_s,
        system_clocks_s,
        dop,
        rtklib_single_clock_dop,
        system_tdops,
        position_covariance,
        residuals_m,
        pseudorange_variances_m2,
        weights,
        used_sats,
        rejected_sats,
        extrapolated_sats,
        geometry_quality,
        ionosphere_models,
        metadata,
        ..
    } = a;
    same_position(&at(path, "position"), position, &b.position)?;
    same_option(&at(path, "geodetic"), geodetic, &b.geodetic, same_geodetic)?;
    same_bits(&at(path, "rx_clock_s"), *rx_clock_s, b.rx_clock_s)?;
    same_option(
        &at(path, "rx_clock_drift_s_s"),
        rx_clock_drift_s_s,
        &b.rx_clock_drift_s_s,
        same_float,
    )?;
    same_tagged(
        &at(path, "system_clocks_s"),
        system_clocks_s,
        &b.system_clocks_s,
    )?;
    same_option(&at(path, "dop"), dop, &b.dop, same_dop)?;
    same_option(
        &at(path, "rtklib_single_clock_dop"),
        rtklib_single_clock_dop,
        &b.rtklib_single_clock_dop,
        same_dop,
    )?;
    same_tagged(&at(path, "system_tdops"), system_tdops, &b.system_tdops)?;
    same_covariance(
        &at(path, "position_covariance"),
        position_covariance,
        &b.position_covariance,
    )?;
    same_items(
        &at(path, "residuals_m"),
        residuals_m,
        &b.residuals_m,
        same_float,
    )?;
    same_items(
        &at(path, "pseudorange_variances_m2"),
        pseudorange_variances_m2,
        &b.pseudorange_variances_m2,
        same_float,
    )?;
    same_items(&at(path, "weights"), weights, &b.weights, same_float)?;
    same_items(&at(path, "used_sats"), used_sats, &b.used_sats, same_value)?;
    same_items(
        &at(path, "rejected_sats"),
        rejected_sats,
        &b.rejected_sats,
        same_rejected,
    )?;
    same_items(
        &at(path, "extrapolated_sats"),
        extrapolated_sats,
        &b.extrapolated_sats,
        same_value,
    )?;
    same_items(
        &at(path, "ionosphere_models"),
        ionosphere_models,
        &b.ionosphere_models,
        same_value,
    )?;
    same_geometry_quality(
        &at(path, "geometry_quality"),
        geometry_quality,
        &b.geometry_quality,
    )?;
    same_metadata(&at(path, "metadata"), metadata, &b.metadata)
}

fn at(path: &str, field: &str) -> String {
    format!("{path}.{field}")
}

fn same_bits(path: &str, a: f64, b: f64) -> Difference {
    if a.to_bits() == b.to_bits() {
        Ok(())
    } else {
        Err(format!(
            "{path}: {a:?} ({:#018x}) != {b:?} ({:#018x})",
            a.to_bits(),
            b.to_bits()
        ))
    }
}

fn same_float(path: &str, a: &f64, b: &f64) -> Difference {
    same_bits(path, *a, *b)
}

fn same_value<T: PartialEq + std::fmt::Debug>(path: &str, a: &T, b: &T) -> Difference {
    if a == b {
        Ok(())
    } else {
        Err(format!("{path}: {a:?} != {b:?}"))
    }
}

fn same_option<T>(
    path: &str,
    a: &Option<T>,
    b: &Option<T>,
    same: impl FnOnce(&str, &T, &T) -> Difference,
) -> Difference {
    match (a, b) {
        (Some(a), Some(b)) => same(path, a, b),
        (None, None) => Ok(()),
        (Some(_), None) => Err(format!("{path}: Some != None")),
        (None, Some(_)) => Err(format!("{path}: None != Some")),
    }
}

fn same_items<T>(
    path: &str,
    a: &[T],
    b: &[T],
    same: impl Fn(&str, &T, &T) -> Difference,
) -> Difference {
    if a.len() != b.len() {
        return Err(format!("{path}: length {} != {}", a.len(), b.len()));
    }
    a.iter()
        .zip(b)
        .enumerate()
        .try_for_each(|(i, (a, b))| same(&format!("{path}[{i}]"), a, b))
}

fn same_tagged<T: PartialEq + std::fmt::Debug>(
    path: &str,
    a: &[(T, f64)],
    b: &[(T, f64)],
) -> Difference {
    same_items(path, a, b, |path, (tag_a, a), (tag_b, b)| {
        same_value(&at(path, "0"), tag_a, tag_b)?;
        same_bits(&at(path, "1"), *a, *b)
    })
}

fn same_matrix(path: &str, a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> Difference {
    same_items(path, a, b, |path, a, b| same_items(path, a, b, same_float))
}

fn same_position(path: &str, a: &ItrfPositionM, b: &ItrfPositionM) -> Difference {
    let ItrfPositionM { x_m, y_m, z_m } = a;
    same_bits(&at(path, "x_m"), *x_m, b.x_m)?;
    same_bits(&at(path, "y_m"), *y_m, b.y_m)?;
    same_bits(&at(path, "z_m"), *z_m, b.z_m)
}

fn same_geodetic(path: &str, a: &Wgs84Geodetic, b: &Wgs84Geodetic) -> Difference {
    let Wgs84Geodetic {
        lat_rad,
        lon_rad,
        height_m,
    } = a;
    same_bits(&at(path, "lat_rad"), *lat_rad, b.lat_rad)?;
    same_bits(&at(path, "lon_rad"), *lon_rad, b.lon_rad)?;
    same_bits(&at(path, "height_m"), *height_m, b.height_m)
}

fn same_dop(path: &str, a: &Dop, b: &Dop) -> Difference {
    let Dop {
        gdop,
        pdop,
        hdop,
        vdop,
        tdop,
        system_tdops,
    } = a;
    same_bits(&at(path, "gdop"), *gdop, b.gdop)?;
    same_bits(&at(path, "pdop"), *pdop, b.pdop)?;
    same_bits(&at(path, "hdop"), *hdop, b.hdop)?;
    same_bits(&at(path, "vdop"), *vdop, b.vdop)?;
    same_bits(&at(path, "tdop"), *tdop, b.tdop)?;
    same_tagged(&at(path, "system_tdops"), system_tdops, &b.system_tdops)
}

fn same_covariance(path: &str, a: &PositionCovariance, b: &PositionCovariance) -> Difference {
    let PositionCovariance { ecef_m2, enu_m2 } = a;
    same_matrix(&at(path, "ecef_m2"), ecef_m2, &b.ecef_m2)?;
    same_matrix(&at(path, "enu_m2"), enu_m2, &b.enu_m2)
}

fn same_rejected(path: &str, a: &RejectedSat, b: &RejectedSat) -> Difference {
    let RejectedSat {
        satellite_id,
        reason,
    } = a;
    same_value(&at(path, "satellite_id"), satellite_id, &b.satellite_id)?;
    same_rejection_reason(&at(path, "reason"), reason, &b.reason)
}

fn same_rejection_reason(path: &str, a: &RejectionReason, b: &RejectionReason) -> Difference {
    match (a, b) {
        (
            RejectionReason::SsrCorrectionExceedsLimit(a),
            RejectionReason::SsrCorrectionExceedsLimit(b),
        ) => {
            let SsrCorrectionSize { orbit_m, clock_m } = a;
            same_bits(&at(path, "orbit_m"), *orbit_m, b.orbit_m)?;
            same_bits(&at(path, "clock_m"), *clock_m, b.clock_m)
        }
        (RejectionReason::SsrCorrectionExceedsLimit(_), _)
        | (_, RejectionReason::SsrCorrectionExceedsLimit(_)) => {
            Err(format!("{path}: {a:?} != {b:?}"))
        }
        // The remaining variants carry no value.
        _ => same_value(path, a, b),
    }
}

fn same_geometry_quality(path: &str, a: &GeometryQuality, b: &GeometryQuality) -> Difference {
    let GeometryQuality {
        tier,
        redundancy,
        rank,
        condition_number,
        gdop,
        raim_checkable,
        covariance_validated,
    } = a;
    same_value(&at(path, "tier"), tier, &b.tier)?;
    same_value(&at(path, "redundancy"), redundancy, &b.redundancy)?;
    same_value(&at(path, "rank"), rank, &b.rank)?;
    same_bits(
        &at(path, "condition_number"),
        *condition_number,
        b.condition_number,
    )?;
    same_bits(&at(path, "gdop"), *gdop, b.gdop)?;
    same_value(
        &at(path, "raim_checkable"),
        raim_checkable,
        &b.raim_checkable,
    )?;
    same_value(
        &at(path, "covariance_validated"),
        covariance_validated,
        &b.covariance_validated,
    )
}

fn same_metadata(path: &str, a: &SolutionMetadata, b: &SolutionMetadata) -> Difference {
    let SolutionMetadata {
        iterations,
        converged,
        status,
        ionosphere_applied,
        troposphere_applied,
        outer_iterations,
        final_robust_scale_m,
        used_count,
        systems,
        redundancy,
        raim_checkable,
        ut1_degraded,
    } = a;
    same_value(&at(path, "iterations"), iterations, &b.iterations)?;
    same_value(&at(path, "converged"), converged, &b.converged)?;
    same_value(&at(path, "status"), status, &b.status)?;
    same_value(
        &at(path, "ionosphere_applied"),
        ionosphere_applied,
        &b.ionosphere_applied,
    )?;
    same_value(
        &at(path, "troposphere_applied"),
        troposphere_applied,
        &b.troposphere_applied,
    )?;
    same_value(
        &at(path, "outer_iterations"),
        outer_iterations,
        &b.outer_iterations,
    )?;
    same_option(
        &at(path, "final_robust_scale_m"),
        final_robust_scale_m,
        &b.final_robust_scale_m,
        same_float,
    )?;
    same_value(&at(path, "used_count"), used_count, &b.used_count)?;
    same_items(&at(path, "systems"), systems, &b.systems, same_value)?;
    same_value(&at(path, "redundancy"), redundancy, &b.redundancy)?;
    same_value(
        &at(path, "raim_checkable"),
        raim_checkable,
        &b.raim_checkable,
    )?;
    same_value(&at(path, "ut1_degraded"), ut1_degraded, &b.ut1_degraded)
}

fn same_policy_error(path: &str, a: &SolvePolicyError, b: &SolvePolicyError) -> Difference {
    match (a, b) {
        (SolvePolicyError::Solve(a), SolvePolicyError::Solve(b)) => {
            same_spp_error(&at(path, "Solve"), a, b)
        }
        (SolvePolicyError::Validation(a), SolvePolicyError::Validation(b)) => {
            same_validation_error(&at(path, "Validation"), a, b)
        }
        (SolvePolicyError::NoCoarseSolution, SolvePolicyError::NoCoarseSolution) => Ok(()),
        _ => Err(format!("{path}: {a:?} != {b:?}")),
    }
}

fn same_spp_error(path: &str, a: &SppError, b: &SppError) -> Difference {
    match (a, b) {
        (
            SppError::InvalidInput { field, kind },
            SppError::InvalidInput {
                field: field_b,
                kind: kind_b,
            },
        ) => {
            same_value(&at(path, "field"), field, field_b)?;
            same_value(&at(path, "kind"), kind, kind_b)
        }
        (
            SppError::TooFewSatellites { used, required },
            SppError::TooFewSatellites {
                used: used_b,
                required: required_b,
            },
        ) => {
            same_value(&at(path, "used"), used, used_b)?;
            same_value(&at(path, "required"), required, required_b)
        }
        (SppError::Singular(a), SppError::Singular(b)) => {
            same_least_squares_error(&at(path, "Singular"), a, b)
        }
        (
            SppError::DuplicateObservation { satellite },
            SppError::DuplicateObservation {
                satellite: satellite_b,
            },
        )
        | (
            SppError::EphemerisLost { satellite },
            SppError::EphemerisLost {
                satellite: satellite_b,
            },
        ) => same_value(&at(path, "satellite"), satellite, satellite_b),
        (
            SppError::SelectionUnsettled { passes },
            SppError::SelectionUnsettled { passes: passes_b },
        ) => same_value(&at(path, "passes"), passes, passes_b),
        (SppError::Ut1OutsideCoverage(a), SppError::Ut1OutsideCoverage(b)) => {
            same_value(&at(path, "Ut1OutsideCoverage"), a, b)
        }
        _ => Err(format!("{path}: {a:?} != {b:?}")),
    }
}

fn same_least_squares_error(path: &str, a: &SolveError, b: &SolveError) -> Difference {
    match (a, b) {
        (SolveError::SingularJacobian, SolveError::SingularJacobian) => Ok(()),
        (
            SolveError::InvalidInput { field, reason },
            SolveError::InvalidInput {
                field: field_b,
                reason: reason_b,
            },
        ) => {
            same_value(&at(path, "field"), field, field_b)?;
            same_value(&at(path, "reason"), reason, reason_b)
        }
        _ => Err(format!("{path}: {a:?} != {b:?}")),
    }
}

fn same_validation_error(
    path: &str,
    a: &SolutionValidationError,
    b: &SolutionValidationError,
) -> Difference {
    use SolutionValidationError as E;
    match (a, b) {
        (
            E::InvalidOptions { field, reason },
            E::InvalidOptions {
                field: field_b,
                reason: reason_b,
            },
        ) => {
            same_value(&at(path, "field"), field, field_b)?;
            same_value(&at(path, "reason"), reason, reason_b)
        }
        (E::DegenerateGeometryRankDeficient, E::DegenerateGeometryRankDeficient)
        | (E::InvalidResiduals, E::InvalidResiduals) => Ok(()),
        (E::DegenerateGeometryPdop(a), E::DegenerateGeometryPdop(b))
        | (E::DegenerateGeometryGdop(a), E::DegenerateGeometryGdop(b))
        | (E::ImplausiblePosition(a), E::ImplausiblePosition(b))
        | (E::NoConvergence(a), E::NoConvergence(b)) => same_bits(path, *a, *b),
        _ => Err(format!("{path}: {a:?} != {b:?}")),
    }
}
