//! Receiver velocity and clock-drift solve from GNSS range-rate observations.
//!
//! This module owns the language-independent inverse of the observable range
//! rate model. The caller supplies a known receiver position plus one epoch of
//! pseudorange-rate or Doppler observations; the core builds the deterministic
//! normal equations and returns receiver velocity, clock drift, residuals, and
//! used-satellite ordering.
//!
//! [`solve`] uses [`crate::observables::predict`] (without requiring a local
//! topocentric frame) to form range rates from a known receiver position. The SPP
//! solve with Doppler ([`crate::spp::solve_with_doppler_velocity`]) places each Doppler
//! satellite at the transmission epoch of its pseudorange instead, as RTKLIB `satposs`
//! places it, and runs RTKLIB demo5 `estvel`. Each row's direction is rebuilt from
//! the `satazel` azimuth and elevation at the returned position. The residual
//! carries the time derivative of the Earth rotation term of the range
//! ([`DopplerEarthRotation::RangeDerivative`]). RTKLIB `resdop` adds that term with
//! the opposite sign, which biases Doppler residuals by twice the Sagnac rate
//! (typically 2–12 mm/s at terrestrial speeds, and the solved velocity by ~10 mm/s
//! at 224 m/s); call [`crate::spp::solve_with_doppler_velocity_with_options`] with
//! [`DopplerEarthRotation::RtklibResdop`] to reproduce it.
//! The design row has no rotation part. Rows are weighted by a 1 Hz Doppler
//! error, and the solve takes at most ten least-squares steps.

mod estvel;

pub(crate) use estvel::solve_placed_with_earth_rotation;
use std::collections::BTreeSet;

use crate::astro::math::ad::ScaledF64;
use crate::astro::math::linear::{dot4, rtklib_lsq_with_inverse};
use crate::astro::math::vec3;

use crate::constants::{C_M_S, F_L1_HZ};
use crate::id::GnssSatelliteId;
use crate::observables::{
    predict_line_of_sight_and_range_rate, ObservableEphemerisSource, PredictOptions,
};

/// Observation value convention for [`solve`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VelocityObservable {
    /// Observation values are pseudorange rates in meters per second.
    RangeRate,
    /// Observation values are Doppler shifts in hertz and will be converted
    /// with the observation's `carrier_hz`.
    Doppler,
}

/// Earth-rotation (Sagnac) range-rate sign convention for the placed Doppler
/// velocity solve ([`crate::spp::solve_with_doppler_velocity_with_options`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum DopplerEarthRotation {
    /// RTKLIB demo5 `resdop` convention: adds
    /// `(ω_e / c) · (v_sy·r_rx + r_sy·v_rx − v_sx·r_ry − r_sx·v_ry)` to the
    /// geometric range rate.
    ///
    /// Known defect: this sign is opposite to the time derivative of the
    /// `geodist` Earth-rotation range correction
    /// `+(ω_e / c) · (r_sx·r_ry − r_sy·r_rx)` (RTKLIB#764), biasing each
    /// Doppler residual by twice the Sagnac rate (typically 2–12 mm/s for GPS
    /// satellites at terrestrial speeds, and ~10 mm/s in solved velocity for a
    /// receiver moving at ~224 m/s, growing linearly with rover speed). For
    /// reproducing RTKLIB output.
    RtklibResdop,
    /// Physically consistent first-order Sagnac range-rate term: adds
    /// `+(ω_e / c) · (v_sx·r_ry + r_sx·v_ry − v_sy·r_rx − r_sy·v_rx)`, the exact
    /// time derivative of the `geodist` Earth-rotation range term, with the
    /// matching feedback sign in the unit range-rate covariance. The default.
    #[default]
    RangeDerivative,
}

impl DopplerEarthRotation {
    const ALL: [Self; 2] = [Self::RtklibResdop, Self::RangeDerivative];

    /// The snake_case label of the convention.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::RtklibResdop => "rtklib_resdop",
            Self::RangeDerivative => "range_derivative",
        }
    }

    /// The convention whose [`label`](Self::label) is exactly `label`.
    #[must_use]
    pub fn from_label(label: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|model| model.label() == label)
    }
}

/// One satellite observation for the velocity solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VelocityObservation {
    /// Satellite identifier.
    pub satellite_id: GnssSatelliteId,
    /// Pseudorange rate in m/s or Doppler in Hz, depending on
    /// [`VelocitySolveOptions::observable`].
    pub value: f64,
    /// Carrier frequency in hertz. Used only for Doppler observations.
    pub carrier_hz: f64,
    /// Satellite clock drift in seconds per second.
    pub sat_clock_drift_s_s: f64,
}

/// Options controlling the velocity solve.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct VelocitySolveOptions {
    /// Observation value convention.
    pub observable: VelocityObservable,
    /// Apply fixed-point light-time correction in the geometry substrate.
    pub light_time: bool,
    /// Apply Earth-rotation Sagnac correction in the geometry substrate.
    pub sagnac: bool,
}

impl Default for VelocitySolveOptions {
    fn default() -> Self {
        Self {
            observable: VelocityObservable::RangeRate,
            light_time: true,
            sagnac: true,
        }
    }
}

impl VelocitySolveOptions {
    /// Set [`Self::observable`].
    #[must_use]
    pub const fn with_observable(mut self, observable: VelocityObservable) -> Self {
        self.observable = observable;
        self
    }

    /// Set [`Self::light_time`].
    #[must_use]
    pub const fn with_light_time(mut self, light_time: bool) -> Self {
        self.light_time = light_time;
        self
    }

    /// Set [`Self::sagnac`].
    #[must_use]
    pub const fn with_sagnac(mut self, sagnac: bool) -> Self {
        self.sagnac = sagnac;
        self
    }
}

/// Receiver velocity solve result.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct VelocitySolution {
    /// Receiver ECEF velocity in meters per second.
    pub velocity_m_s: [f64; 3],
    /// Receiver speed in meters per second.
    pub speed_m_s: f64,
    /// Receiver clock drift in seconds per second.
    pub clock_drift_s_s: f64,
    /// Unit-variance covariance of `[vx, vy, vz, clock_drift]`.
    ///
    /// The first three states are ECEF velocity in metres per second. The final
    /// state is receiver clock drift in seconds per second. Scale this matrix by
    /// the range-rate observation variance when all rows share a common
    /// standard deviation.
    pub state_covariance: [[f64; 4]; 4],
    /// Post-fit range-rate residuals in meters per second, in `used_sats` order.
    pub residuals_m_s: Vec<(GnssSatelliteId, f64)>,
    /// Satellites contributing rows, in input order after unusable geometry is
    /// dropped.
    pub used_sats: Vec<GnssSatelliteId>,
    /// The satellites of [`Self::used_sats`] whose state the solve extrapolated: the
    /// receive and the transmission epoch both lie outside the records of the satellite
    /// in a precise product. The solve takes a product up to 900 seconds past its end,
    /// where the orbit error can reach decimetres.
    pub extrapolated_sats: Vec<GnssSatelliteId>,
}

/// Error returned by the velocity solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VelocityError {
    /// No observation entries were supplied.
    NoObservations,
    /// Fewer than four usable satellites remained after geometry lookup.
    TooFewSatellites {
        /// Number of rows retained by [`solve`] after unusable geometry was dropped.
        used: usize,
        /// Fixed at four for the three ECEF velocity components and one receiver
        /// clock-drift state.
        required: usize,
    },
    /// The 4x4 normal matrix is singular.
    SingularGeometry,
    /// A satellite appears more than once in the input observations.
    DuplicateObservation {
        /// Satellite ID of the repeated entry found while scanning input order.
        satellite_id: GnssSatelliteId,
    },
    /// Doppler conversion needs a positive finite carrier frequency.
    InvalidCarrier {
        /// Satellite ID whose Doppler observation supplied the invalid carrier.
        satellite_id: GnssSatelliteId,
    },
    /// A scalar conversion helper received a malformed input.
    InvalidInput {
        /// Label supplied by the failing helper: `doppler_hz`, `range_rate_m_s`,
        /// `carrier_hz`, `velocity row`, or `velocity solution`.
        field: &'static str,
        /// Stable validation reason: `not finite`, `not positive`, or
        /// `out of range`.
        reason: &'static str,
    },
    /// An observation carries a non-finite measurement or satellite-clock drift.
    InvalidObservation {
        /// Satellite ID associated with a non-finite measurement or clock drift,
        /// or with a Doppler conversion failure other than carrier validation.
        satellite_id: GnssSatelliteId,
    },
    /// The receiver state or receive epoch is non-finite.
    InvalidReceiverState,
}

impl core::fmt::Display for VelocityError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NoObservations => write!(f, "no observations"),
            Self::TooFewSatellites { used, required } => {
                write!(f, "too few satellites: {used}, required {required}")
            }
            Self::SingularGeometry => write!(f, "singular geometry"),
            Self::DuplicateObservation { satellite_id } => {
                write!(f, "duplicate observation for {satellite_id}")
            }
            Self::InvalidCarrier { satellite_id } => {
                write!(f, "invalid carrier for {satellite_id}")
            }
            Self::InvalidInput { field, reason } => {
                write!(f, "invalid velocity input {field}: {reason}")
            }
            Self::InvalidObservation { satellite_id } => {
                write!(f, "invalid observation for {satellite_id}")
            }
            Self::InvalidReceiverState => write!(f, "invalid receiver state"),
        }
    }
}

impl std::error::Error for VelocityError {}

#[derive(Debug, Clone, Copy)]
struct Row {
    sat: GnssSatelliteId,
    h: [f64; 4],
    y: f64,
    extrapolated: bool,
}

/// Convert a Doppler shift in hertz to pseudorange rate in meters per second.
pub fn doppler_to_range_rate(doppler_hz: f64, carrier_hz: f64) -> Result<f64, VelocityError> {
    let doppler_hz = velocity_finite(doppler_hz, "doppler_hz")?;
    let carrier_hz = velocity_positive(carrier_hz, "carrier_hz")?;
    velocity_finite_output(
        signed_velocity_ratio(doppler_hz, C_M_S, carrier_hz),
        "range_rate_m_s",
    )
}

/// Convert a pseudorange rate in meters per second to Doppler shift in hertz.
pub fn range_rate_to_doppler(range_rate_m_s: f64, carrier_hz: f64) -> Result<f64, VelocityError> {
    let range_rate_m_s = velocity_finite(range_rate_m_s, "range_rate_m_s")?;
    let carrier_hz = velocity_positive(carrier_hz, "carrier_hz")?;
    velocity_finite_output(
        signed_velocity_ratio(range_rate_m_s, carrier_hz, C_M_S),
        "doppler_hz",
    )
}

/// `-value * numerator / denominator`: the product first, then the quotient, and
/// both in scaled arithmetic where the product is beyond the largest `f64`.
pub(crate) fn signed_velocity_ratio(value: f64, numerator: f64, denominator: f64) -> f64 {
    let product = -value * numerator;
    if product.is_finite() {
        product / denominator
    } else {
        ScaledF64::from_f64(-value)
            .mul(ScaledF64::from_f64(numerator))
            .div(ScaledF64::from_f64(denominator))
            .to_f64()
    }
}

/// Solve receiver velocity and clock drift from one epoch of observations.
///
/// [`VelocitySolution::extrapolated_sats`] names the satellites taken from outside the
/// records of a precise product.
pub fn solve(
    source: &dyn ObservableEphemerisSource,
    observations: &[VelocityObservation],
    receiver_ecef_m: [f64; 3],
    t_rx_j2000_s: f64,
    options: VelocitySolveOptions,
) -> Result<VelocitySolution, VelocityError> {
    if observations.is_empty() {
        return Err(VelocityError::NoObservations);
    }

    validate_receiver_state(receiver_ecef_m, t_rx_j2000_s)?;
    ensure_no_duplicates(observations)?;
    validate_observations(observations)?;
    let rows = build_rows(source, observations, receiver_ecef_m, t_rx_j2000_s, options)?;
    let extrapolated = rows.iter().filter(|row| row.extrapolated);
    let extrapolated_sats = extrapolated.map(|row| row.sat).collect();
    let mut solution = solve_rows(rows)?;
    solution.extrapolated_sats = extrapolated_sats;
    Ok(solution)
}

fn solve_rows(rows: Vec<Row>) -> Result<VelocitySolution, VelocityError> {
    if rows.len() < 4 {
        return Err(VelocityError::TooFewSatellites {
            used: rows.len(),
            required: 4,
        });
    }

    let Some((x, normal_inverse)) = solve_normal_equations(&rows) else {
        return exact_velocity_solution(&rows);
    };
    let residuals = rows.iter().map(|row| {
        let residual = row.y - dot4(&row.h, &x);
        let residual = if residual.is_finite() {
            residual
        } else {
            // Include the observation in the sum when Hx alone overflows.
            let scaled = ScaledF64::from_f64;
            ScaledF64::lincomb_slice([
                (scaled(row.y), scaled(1.0)),
                (scaled(-row.h[0]), scaled(x[0])),
                (scaled(-row.h[1]), scaled(x[1])),
                (scaled(-row.h[2]), scaled(x[2])),
                (scaled(-row.h[3]), scaled(x[3])),
            ])
            .to_f64()
        };
        (row.sat, residual)
    });
    let velocity = [x[0], x[1], x[2]];
    assemble_solution(
        velocity,
        known_position_speed(velocity),
        x[3] / C_M_S,
        velocity_state_covariance(normal_inverse),
        residuals.collect(),
    )
}

fn validate_receiver_state(
    receiver_ecef_m: [f64; 3],
    t_rx_j2000_s: f64,
) -> Result<(), VelocityError> {
    if receiver_ecef_m.iter().all(|value| value.is_finite()) && t_rx_j2000_s.is_finite() {
        Ok(())
    } else {
        Err(VelocityError::InvalidReceiverState)
    }
}

fn ensure_no_duplicates(observations: &[VelocityObservation]) -> Result<(), VelocityError> {
    let mut seen = BTreeSet::new();
    for obs in observations {
        if !seen.insert(obs.satellite_id) {
            return Err(VelocityError::DuplicateObservation {
                satellite_id: obs.satellite_id,
            });
        }
    }
    Ok(())
}

fn validate_observations(observations: &[VelocityObservation]) -> Result<(), VelocityError> {
    for obs in observations {
        if !(obs.value.is_finite() && obs.sat_clock_drift_s_s.is_finite()) {
            return Err(VelocityError::InvalidObservation {
                satellite_id: obs.satellite_id,
            });
        }
    }
    Ok(())
}

fn velocity_finite(x: f64, field: &'static str) -> Result<f64, VelocityError> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(VelocityError::InvalidInput {
            field,
            reason: "not finite",
        })
    }
}

fn velocity_positive(x: f64, field: &'static str) -> Result<f64, VelocityError> {
    let x = velocity_finite(x, field)?;
    if x > 0.0 {
        Ok(x)
    } else {
        Err(VelocityError::InvalidInput {
            field,
            reason: "not positive",
        })
    }
}

fn velocity_finite_output(value: f64, field: &'static str) -> Result<f64, VelocityError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(VelocityError::InvalidInput {
            field,
            reason: "out of range",
        })
    }
}

fn build_rows(
    source: &dyn ObservableEphemerisSource,
    observations: &[VelocityObservation],
    receiver_ecef_m: [f64; 3],
    t_rx_j2000_s: f64,
    options: VelocitySolveOptions,
) -> Result<Vec<Row>, VelocityError> {
    let predict_options = PredictOptions {
        carrier_hz: F_L1_HZ,
        light_time: options.light_time,
        sagnac: options.sagnac,
        extrapolate: true,
    };
    let mut rows = Vec::with_capacity(observations.len());

    for obs in observations {
        let rho_dot_m_s = match options.observable {
            VelocityObservable::RangeRate => obs.value,
            VelocityObservable::Doppler => {
                if !(obs.carrier_hz.is_finite() && obs.carrier_hz > 0.0) {
                    return Err(VelocityError::InvalidCarrier {
                        satellite_id: obs.satellite_id,
                    });
                }
                doppler_to_range_rate(obs.value, obs.carrier_hz).map_err(|error| match error {
                    VelocityError::InvalidInput {
                        field: "carrier_hz",
                        ..
                    } => VelocityError::InvalidCarrier {
                        satellite_id: obs.satellite_id,
                    },
                    _ => VelocityError::InvalidObservation {
                        satellite_id: obs.satellite_id,
                    },
                })?
            }
        };

        let Ok(([ex, ey, ez], predicted_range_rate_m_s, t_tx_j2000_s)) =
            predict_line_of_sight_and_range_rate(
                source,
                obs.satellite_id,
                receiver_ecef_m,
                t_rx_j2000_s,
                predict_options,
            )
        else {
            continue;
        };

        if ![ex, ey, ez, predicted_range_rate_m_s]
            .iter()
            .all(|value| value.is_finite())
        {
            return Err(VelocityError::InvalidInput {
                field: "velocity row",
                reason: "out of range",
            });
        }
        let y = rho_dot_m_s - predicted_range_rate_m_s + C_M_S * obs.sat_clock_drift_s_s;
        let y = if y.is_finite() {
            y
        } else {
            let scaled = ScaledF64::from_f64;
            ScaledF64::lincomb_slice([
                (scaled(rho_dot_m_s), scaled(1.0)),
                (scaled(-predicted_range_rate_m_s), scaled(1.0)),
                (scaled(C_M_S), scaled(obs.sat_clock_drift_s_s)),
            ])
            .to_f64()
        };
        if !y.is_finite() {
            return Err(VelocityError::InvalidInput {
                field: "velocity row",
                reason: "out of range",
            });
        }
        rows.push(Row {
            sat: obs.satellite_id,
            // Adding zero preserves the signed-zero convention of these coefficients.
            h: [-ex + 0.0, -ey + 0.0, -ez, 1.0],
            y,
            extrapolated: source.extrapolates_at_j2000_s(obs.satellite_id, t_rx_j2000_s)
                && source.extrapolates_at_j2000_s(obs.satellite_id, t_tx_j2000_s),
        });
    }

    Ok(rows)
}
fn solve_normal_equations(rows: &[Row]) -> Option<([f64; 4], [[f64; 4]; 4])> {
    let design: Vec<_> = rows.iter().map(|row| (row.h, row.y)).collect();
    let (solution, inverse) = rtklib_lsq_with_inverse(&design, 4).ok()?;
    // A dependent design can leave a nonzero pivot in the normal matrix.
    // Use the DOP conditioning test to select candidates for exact elimination.
    // Each row has a unit clock coefficient, so the clock diagonal is rows.len().
    let inverse_max = inverse
        .iter()
        .flatten()
        .map(|x| x.abs())
        .fold(0.0, f64::max);
    let count = rows.len() as f64;
    if count * inverse_max * (f64::EPSILON * 32.0 * count * 4.0) >= 1.0 {
        let design: Vec<_> = rows.iter().map(|row| row.h.to_vec()).collect();
        if !crate::dop::design_rows_have_full_rank(&design, &vec![1.0; rows.len()]) {
            return None;
        }
    }
    Some((solution, inverse))
}

/// Exact elimination distinguishes dependent columns from a lost LU
/// pivot. The clock in m/s and individual predictions can exceed MAX
/// even when the drift in s/s and the residuals are representable.
fn exact_velocity_solution(rows: &[Row]) -> Result<VelocitySolution, VelocityError> {
    use crate::astro::math::least_squares::exact_normal_inverse;
    use num_rational::BigRational;
    use num_traits::ToPrimitive;

    let design = nalgebra::DMatrix::from_fn(rows.len(), 4, |i, j| rows[i].h[j]);
    let inverse = exact_normal_inverse(&design).map_err(|_| VelocityError::SingularGeometry)?;
    let exact = |x| BigRational::from_float(x).expect("finite velocity row");
    let rhs: [BigRational; 4] =
        core::array::from_fn(|j| rows.iter().map(|row| exact(row.h[j]) * exact(row.y)).sum());
    let x: [BigRational; 4] =
        core::array::from_fn(|i| (0..4).map(|j| &inverse[(i, j)] * &rhs[j]).sum());
    let scalar = |v: &BigRational| v.to_f64().unwrap_or(f64::INFINITY);
    // Covariance depends only on geometry. A zero right-hand side preserves
    // the scalar inverse when rates overflow Hᵀy or the clock in meters per second.
    let geometry: Vec<_> = rows.iter().map(|row| (row.h, 0.0)).collect();
    let covariance = if let Ok((_, normal)) = rtklib_lsq_with_inverse(&geometry, 4) {
        velocity_state_covariance(normal)
    } else {
        let normal = core::array::from_fn(|i| core::array::from_fn(|j| scalar(&inverse[(i, j)])));
        let mut covariance = velocity_state_covariance(normal);
        for (i, row) in covariance.iter_mut().enumerate() {
            for (j, entry) in row.iter_mut().enumerate() {
                if !entry.is_finite() {
                    let axes = i32::from(i == 3) + i32::from(j == 3);
                    *entry = scalar(&(&inverse[(i, j)] / exact(C_M_S).pow(axes)));
                }
            }
        }
        covariance
    };
    let velocity = core::array::from_fn(|i| scalar(&x[i]));
    let residuals = rows.iter().map(|row| {
        let prediction: BigRational = row.h.iter().zip(&x).map(|(&h, v)| exact(h) * v).sum();
        (row.sat, scalar(&(exact(row.y) - prediction)))
    });
    assemble_solution(
        velocity,
        known_position_speed(velocity),
        scalar(&(&x[3] / exact(C_M_S))),
        covariance,
        residuals.collect(),
    )
}

fn known_position_speed(velocity: [f64; 3]) -> f64 {
    let speed = vec3::norm3(velocity);
    if speed.is_finite() && (speed != 0.0 || velocity == [0.0; 3]) {
        speed
    } else {
        crate::astro::local_orbital_frame::scaled_norm3(velocity)
    }
}

fn assemble_solution(
    velocity_m_s: [f64; 3],
    speed_m_s: f64,
    clock_drift_s_s: f64,
    state_covariance: [[f64; 4]; 4],
    residuals_m_s: Vec<(GnssSatelliteId, f64)>,
) -> Result<VelocitySolution, VelocityError> {
    if !velocity_m_s.iter().all(|value| value.is_finite())
        || !speed_m_s.is_finite()
        || !clock_drift_s_s.is_finite()
        || !state_covariance
            .iter()
            .flatten()
            .all(|value| value.is_finite())
        || !residuals_m_s
            .iter()
            .all(|(_, residual)| residual.is_finite())
    {
        return Err(VelocityError::InvalidInput {
            field: "velocity solution",
            reason: "out of range",
        });
    }
    let used_sats = residuals_m_s.iter().map(|&(sat, _)| sat).collect();
    Ok(VelocitySolution {
        velocity_m_s,
        speed_m_s,
        clock_drift_s_s,
        state_covariance,
        residuals_m_s,
        used_sats,
        extrapolated_sats: Vec::new(),
    })
}

fn velocity_state_covariance(normal_inverse: [[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let scale = [1.0, 1.0, 1.0, 1.0 / C_M_S];
    let mut out = [[0.0_f64; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            out[i][j] = normal_inverse[i][j] * scale[i] * scale[j];
        }
    }
    out
}

#[cfg(all(test, sidereon_repo_tests))]
mod tests {
    use super::*;
    use crate::ephemeris::Sp3;
    use crate::measurement_oracle::{fixture, numbers};
    use crate::observables::{
        j2000_seconds_from_split, predict, transmit_time_satellite_state, ObservableState,
        ObservablesError, TransmitTimeOptions,
    };
    use crate::{GnssSatelliteId, GnssSystem};

    const T_RX_J2000_S: f64 = 646_272_000.0;
    const RECEIVER: [f64; 3] = [4_500_000.0, 500_000.0, 4_500_000.0];
    const V_TRUE: [f64; 3] = [12.0, -7.0, 3.0];
    const DRIFT_TRUE: f64 = 1.0e-9;

    #[test]
    fn normal_equations_match_rtklib_lsq_and_inverse() {
        let fixture = fixture();
        for case in fixture["measurements"]["lsq"].as_array().unwrap() {
            let rows: Vec<_> = case["rows"]
                .as_array()
                .unwrap()
                .iter()
                .zip(case["rates"].as_array().unwrap())
                .enumerate()
                .map(|(i, (design, rate))| Row {
                    sat: GnssSatelliteId::new(GnssSystem::Gps, (i + 1) as u8).unwrap(),
                    h: numbers(design),
                    y: crate::measurement_oracle::number(rate),
                    extrapolated: false,
                })
                .collect();
            let (solution, inverse) = solve_normal_equations(&rows).unwrap();
            assert_eq!(
                solution.map(f64::to_bits),
                numbers::<4>(&case["solution"]).map(f64::to_bits)
            );
            for (row, expected) in inverse.iter().zip(case["inverse"].as_array().unwrap()) {
                assert_eq!(
                    row.map(f64::to_bits),
                    numbers::<4>(expected).map(f64::to_bits)
                );
            }
        }
        let repeated = Row {
            sat: GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap(),
            h: [1.0, 0.0, 0.0, 1.0],
            y: 2.0,
            extrapolated: false,
        };
        assert!(matches!(
            solve_rows(vec![repeated; 4]),
            Err(VelocityError::SingularGeometry)
        ));
    }

    #[test]
    fn three_distinct_directions_cannot_determine_velocity_and_drift() {
        let rows = [
            [0.8, 0.6, 0.0, 1.0],
            [0.0, 0.8, 0.6, 1.0],
            [0.6, 0.0, 0.8, 1.0],
            [0.8, 0.6, 0.0, 1.0],
        ];
        let rows: Vec<_> = rows
            .into_iter()
            .enumerate()
            .map(|(i, h)| Row {
                sat: GnssSatelliteId::new(GnssSystem::Gps, (i + 1) as u8).unwrap(),
                h,
                y: 2.0,
                extrapolated: false,
            })
            .collect();
        assert!(matches!(
            solve_rows(rows),
            Err(VelocityError::SingularGeometry)
        ));
    }

    #[test]
    fn doppler_conversions_match_rtklib_measurements() {
        let fixture = fixture();
        for case in fixture["measurements"]["doppler"].as_array().unwrap() {
            let [doppler, carrier, expected] = numbers(&case["values"]);
            assert_eq!(
                doppler_to_range_rate(doppler, carrier).unwrap().to_bits(),
                expected.to_bits()
            );
        }
        for rows in fixture["measurements"]["msm"].as_object().unwrap().values() {
            for row in rows.as_array().unwrap() {
                let [coarse, fine, carrier, expected, stored] = numbers(&row["values"]);
                let doppler = range_rate_to_doppler(coarse + fine, carrier).unwrap();
                assert_eq!(doppler.to_bits(), expected.to_bits());
                assert_eq!(f64::from(doppler as f32).to_bits(), stored.to_bits());
            }
        }
        let msm5 = "rtk2go_ormalingen_msm5.rtcm3";
        let first_record: serde_json::Value = serde_json::from_str(
            include_str!(
                "../tests/fixtures/rtcm/families/rtk2go_ormalingen_msm5.rtcm3.rtklib.jsonl"
            )
            .lines()
            .next()
            .unwrap(),
        )
        .unwrap();
        for row in fixture["measurements"]["msm"][msm5].as_array().unwrap() {
            let satellite = first_record["obs"]
                .as_array()
                .unwrap()
                .iter()
                .find(|sat| sat["sat"] == row["sat"])
                .unwrap();
            let signal = satellite["sig"]
                .as_array()
                .unwrap()
                .iter()
                .find(|sig| sig["code"] == row["signal"])
                .unwrap();
            let stored = crate::measurement_oracle::number(&row["values"][4]);
            let expected = u32::from_str_radix(signal["D"].as_str().unwrap(), 16).unwrap();
            assert_eq!((stored as f32).to_bits(), expected);
        }
        assert_eq!(
            doppler_to_range_rate(0.0, F_L1_HZ).unwrap().to_bits(),
            (-0.0_f64).to_bits()
        );
        assert_eq!(
            range_rate_to_doppler(0.0, F_L1_HZ).unwrap().to_bits(),
            (-0.0_f64).to_bits()
        );
    }

    #[test]
    fn doppler_conversions_recover_finite_overflowing_products() {
        let value = f64::from_bits(0x7e70_0000_0000_0000);
        for input in [value, -value] {
            assert_eq!(
                doppler_to_range_rate(input, C_M_S).unwrap().to_bits(),
                (-input).to_bits()
            );
            assert_eq!(
                range_rate_to_doppler(input, C_M_S).unwrap().to_bits(),
                (-input).to_bits()
            );
        }
        assert!(doppler_to_range_rate(f64::MAX, 1.0).is_err());
        assert!(range_rate_to_doppler(f64::MAX, C_M_S * 2.0).is_err());
    }

    #[test]
    fn binary64_doppler_conversions_agree_with_high_precision() {
        let fixture = fixture();
        for row in fixture["mpmath"]["conversions"].as_array().unwrap() {
            let [input, frequency, expected_rate, expected_doppler] = numbers(row);
            for (actual, expected) in [
                (
                    doppler_to_range_rate(input, frequency).unwrap(),
                    expected_rate,
                ),
                (
                    range_rate_to_doppler(input, frequency).unwrap(),
                    expected_doppler,
                ),
            ] {
                // Two binary64 operations and the reference's conversion to
                // binary64 each contribute at most one unit of relative error.
                assert!((actual - expected).abs() <= 3.0 * f64::EPSILON * expected.abs());
            }
        }
    }

    struct StaticStates<'a>(&'a [[f64; 3]]);

    impl ObservableEphemerisSource for StaticStates<'_> {
        fn observable_state_at_j2000_s(
            &self,
            sat: GnssSatelliteId,
            _: f64,
        ) -> Result<ObservableState, ObservablesError> {
            Ok(ObservableState {
                position_ecef_m: self.0[usize::from(sat.prn) - 1],
                clock_s: Some(0.0),
            })
        }
    }

    const AXIS_POSITIONS: [[f64; 3]; 6] = [
        [24_000_000.0, 0.0, 6_378_137.0],
        [0.0, 24_000_000.0, 6_378_137.0],
        [0.0; 3],
        [0.0, -24_000_000.0, 6_378_137.0],
        [-24_000_000.0, 0.0, 6_378_137.0],
        [0.0, 0.0, 30_378_137.0],
    ];

    #[test]
    fn velocity_covariance_is_independent_of_rate_overflow() {
        let positions = [
            [8_388_608.0, 0.0, -16_777_216.0],
            [-8_388_608.0, 0.0, -16_777_216.0],
            [0.0, 8_388_608.0, -16_777_217.0],
            [0.0, -8_388_608.0, -16_777_217.0],
        ];
        let zero = extreme_rate_solutions(positions, [0.0; 4], 0.0);
        #[allow(clippy::disallowed_methods)] // literal exponent
        let k = 2.0_f64.powi(1023);
        let large = extreme_rate_solutions(positions, [k; 4], 0.0);
        for (zero, large) in zero.into_iter().zip(large) {
            let bits = |s: VelocitySolution| s.state_covariance.map(|row| row.map(f64::to_bits));
            // Regression lock for the finite scalar inverse at these direction cosines.
            assert_eq!(zero.state_covariance[2][2].to_bits(), 0x4323_ffff_fc00_0005);
            assert_eq!(bits(zero), bits(large));
        }
    }

    const UNIT_AXIS_POSITIONS: [[f64; 3]; 6] = [
        [-1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, 1.0],
    ];

    #[test]
    fn velocity_row_recoveries_include_satellite_clock_cancellation() {
        #[allow(clippy::disallowed_methods)] // literal exponent
        let k = 2.0_f64.powi(1023);
        #[allow(clippy::disallowed_methods)] // literal exponent
        let drift = 2.0_f64.powi(996);
        // The drift is 2^996 (c - 2^27) / c.
        #[allow(clippy::disallowed_methods)] // literal exponent
        let expected = (C_M_S - 2.0_f64.powi(27)) / C_M_S * drift;
        for solution in extreme_rate_solutions(UNIT_AXIS_POSITIONS, [-k; 6], drift) {
            assert_eq!(solution.velocity_m_s.map(f64::to_bits), [0; 3]);
            assert_eq!(solution.clock_drift_s_s.to_bits(), expected.to_bits());
            assert!(solution.residuals_m_s.iter().all(|&(_, r)| r == 0.0));
        }
    }

    #[test]
    fn velocity_speed_survives_an_underflowing_square() {
        #[allow(clippy::disallowed_methods)] // literal exponent
        let k = 2.0_f64.powi(1023);
        #[allow(clippy::disallowed_methods)] // literal exponent
        let t = 2.0_f64.powi(-600);
        for solution in extreme_rate_solutions(UNIT_AXIS_POSITIONS, [t, -t, k, k, k, k], 0.0) {
            assert_eq!(solution.velocity_m_s.map(f64::to_bits), [t.to_bits(), 0, 0]);
            assert_eq!(solution.speed_m_s.to_bits(), t.to_bits());
        }
    }

    #[test]
    fn clock_conversion_survives_an_overflowing_range_rate() {
        let positions = [
            [4.0, 0.0, 3.0],
            [-4.0, 0.0, 3.0],
            [0.0, 3.0, 4.0],
            [0.0, -3.0, 4.0],
        ];
        // Regression locks for vz = K / (0.8 - 0.6) with binary64
        // direction cosines and drift = (15 K + 0.6 vz) / c.
        for solution in large_rate_solutions(positions, [15.0, 15.0, 14.0, 14.0]) {
            let vz = 0x7fd3_ffff_ffff_fffe;
            assert_eq!(solution.velocity_m_s.map(f64::to_bits), [0, 0, vz]);
            assert_eq!(solution.speed_m_s.to_bits(), vz);
            assert_eq!(solution.clock_drift_s_s.to_bits(), 0x7e30_1e05_e445_5c8b);
            assert!(solution.residuals_m_s.iter().all(|&(_, r)| r == 0.0));
        }
    }

    #[test]
    fn finite_normal_solution_retains_a_residual_beyond_the_prediction_limit() {
        use num_rational::BigRational;
        use num_traits::ToPrimitive;

        #[allow(clippy::disallowed_methods)] // literal exponent
        let k = 2.0_f64.powi(1020);
        // The fit in units of K is approximately (6, 8, 0, 6.5).
        // Hᵀy and the state fit in binary64, but the last prediction is 16.5 K.
        let rows: Vec<_> = [
            ([0.28, -0.96, 0.0, 1.0], 7.25),
            ([-0.48, -0.64, 0.6, 1.0], -7.5),
            ([-1.0, 0.0, 0.0, 1.0], 7.25),
            ([-0.48, -0.64, -0.6, 1.0], -7.5),
            ([0.6, 0.8, 0.0, 1.0], 15.0),
        ]
        .into_iter()
        .enumerate()
        .map(|(i, (h, rate))| Row {
            sat: GnssSatelliteId::new(GnssSystem::Gps, (i + 1) as u8).unwrap(),
            h,
            y: rate * k,
            extrapolated: false,
        })
        .collect();
        let (x, _) = solve_normal_equations(&rows).unwrap();
        let last = rows.last().unwrap();
        assert!(dot4(&last.h, &x).is_infinite());
        let exact = |v| BigRational::from_float(v).unwrap();
        let expected = last
            .h
            .iter()
            .zip(x)
            .fold(exact(last.y), |r, (&h, v)| r - exact(h) * exact(v));
        let result = solve_rows(rows).unwrap();
        assert_eq!(result.velocity_m_s, x[..3]);
        assert_eq!(result.clock_drift_s_s.to_bits(), (x[3] / C_M_S).to_bits());
        assert_eq!(
            result.residuals_m_s[4].1.to_bits(),
            expected.to_f64().unwrap().to_bits()
        );
    }

    #[test]
    fn residuals_survive_an_overflowing_prediction() {
        let positions = [
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 1.0],
        ];
        #[allow(clippy::disallowed_methods)] // literal exponent
        let k = 2.0_f64.powi(1020);
        for solution in large_rate_solutions(positions, [12.0, -12.0, 12.0, 12.0, 12.0, 12.0]) {
            assert_eq!(solution.velocity_m_s, [12.0 * k, 0.0, 0.0]);
            assert_eq!(solution.speed_m_s.to_bits(), (12.0 * k).to_bits());
            assert_eq!(
                solution.clock_drift_s_s.to_bits(),
                (8.0 * k / C_M_S).to_bits()
            );
            // The first prediction is 20 K, but all six residuals fit.
            let expected = [-8.0, -8.0, 4.0, 4.0, 4.0, 4.0];
            assert_eq!(solution.residuals_m_s.len(), expected.len());
            for (i, ((sat, residual), factor)) in
                solution.residuals_m_s.iter().zip(expected).enumerate()
            {
                assert_eq!(usize::from(sat.prn), i + 1);
                assert_eq!(residual.to_bits(), (factor * k).to_bits());
            }
        }
    }

    #[allow(clippy::disallowed_methods)] // literal exponent
    fn large_rate_solutions<const N: usize>(
        positions: [[f64; 3]; N],
        rates: [f64; N],
    ) -> [VelocitySolution; 2] {
        extreme_rate_solutions(positions, rates.map(|r| r * 2.0_f64.powi(1020)), 0.0)
    }

    fn extreme_rate_solutions<const N: usize>(
        positions: [[f64; 3]; N],
        rates: [f64; N],
        sat_clock_drift_s_s: f64,
    ) -> [VelocitySolution; 2] {
        [VelocityObservable::RangeRate, VelocityObservable::Doppler].map(|observable| {
            let observations: [_; N] = core::array::from_fn(|i| VelocityObservation {
                satellite_id: GnssSatelliteId::new(GnssSystem::Gps, (i + 1) as u8).unwrap(),
                value: match observable {
                    VelocityObservable::RangeRate => rates[i],
                    VelocityObservable::Doppler => -rates[i],
                },
                carrier_hz: C_M_S,
                sat_clock_drift_s_s,
            });
            solve(
                &StaticStates(&positions),
                &observations,
                [0.0; 3],
                0.0,
                VelocitySolveOptions {
                    observable,
                    light_time: false,
                    sagnac: false,
                },
            )
            .unwrap()
        })
    }

    #[test]
    fn full_rank_velocity_survives_a_zero_normal_pivot() {
        let positions = [
            [8_388_608.0, 0.0, -16_777_216.0],
            [-8_388_608.0, 0.0, -16_777_216.0],
            [0.0, 8_388_608.0, -16_777_218.0],
            [0.0, -8_388_608.0, -16_777_218.0],
        ];
        let mut observations = [1, 2, 3, 4].map(|prn| VelocityObservation {
            satellite_id: GnssSatelliteId::new(GnssSystem::Gps, prn).unwrap(),
            carrier_hz: C_M_S,
            sat_clock_drift_s_s: 0.0,
            value: 0.0,
        });
        let options = VelocitySolveOptions {
            observable: VelocityObservable::RangeRate,
            light_time: false,
            sagnac: false,
        };
        let run = |obs: &[VelocityObservation]| {
            solve(&StaticStates(&positions), obs, [0.0; 3], 0.0, options).unwrap()
        };
        let solution = run(&observations);
        assert_eq!(solution.velocity_m_s.map(f64::to_bits), [0; 3]);
        assert_eq!(solution.clock_drift_s_s.to_bits(), 0);
        // Regression locks for the exact inverse from the two distinct
        // binary64 vertical cosines, with both clock axes in seconds.
        let cross = 0xc159_06fe_54bc_1aa2;
        assert_eq!(
            solution.state_covariance.map(|row| row.map(f64::to_bits)),
            [
                [0x4004_0000_0000_0000, 0, 0, 0],
                [0, 0x4004_0000_4000_003f, 0, 0],
                [0, 0, 0x431f_4000_91c2_3cc1, cross],
                [0, 0, cross, 0x3f94_0b31_babf_29eb],
            ]
        );
        for obs in &mut observations {
            obs.value = 3.0;
        }
        let solution = run(&observations);
        assert_eq!(solution.velocity_m_s, [0.0; 3]);
        assert_eq!(solution.clock_drift_s_s.to_bits(), (3.0 / C_M_S).to_bits());
    }

    #[test]
    fn doppler_solve_recovers_a_finite_speed_with_an_overflowing_square() {
        let speed = f64::from_bits(0x7e70_0000_0000_0000);
        let observations =
            [(5, -speed), (2, 0.0), (6, 0.0), (1, speed), (4, 0.0)].map(|(prn, value)| {
                VelocityObservation {
                    satellite_id: GnssSatelliteId::new(GnssSystem::Gps, prn).unwrap(),
                    carrier_hz: C_M_S,
                    sat_clock_drift_s_s: 0.0,
                    value,
                }
            });
        let solution = solve(
            &StaticStates(&AXIS_POSITIONS),
            &observations,
            [0.0, 0.0, 6_378_137.0],
            0.0,
            VelocitySolveOptions {
                observable: VelocityObservable::Doppler,
                light_time: false,
                sagnac: false,
            },
        )
        .unwrap();
        assert_eq!(solution.velocity_m_s, [speed, 0.0, 0.0]);
        assert_eq!(solution.speed_m_s.to_bits(), speed.to_bits());
        assert_eq!(solution.clock_drift_s_s, 0.0);
        assert!(solution.residuals_m_s.iter().all(|&(_, r)| r == 0.0));
    }

    #[test]
    fn rotation_axis_solve_matches_rtklib_state_and_full_covariance() {
        let fixture = fixture();
        let satellites =
            [5, 2, 6, 1, 4].map(|prn| GnssSatelliteId::new(GnssSystem::Gps, prn).unwrap());
        for (i, observable) in [VelocityObservable::RangeRate, VelocityObservable::Doppler]
            .into_iter()
            .enumerate()
        {
            let case = &fixture["measurements"]["velocity_axis"][i];
            let rates: [f64; 5] = numbers(&case["rates"]);
            let observations: Vec<_> = satellites
                .iter()
                .enumerate()
                .map(|(j, &satellite_id)| {
                    let [doppler, carrier_hz, _] =
                        numbers(&fixture["measurements"]["doppler"][j]["values"]);
                    VelocityObservation {
                        satellite_id,
                        carrier_hz,
                        sat_clock_drift_s_s: 0.0,
                        value: if i == 0 { rates[j] } else { doppler },
                    }
                })
                .collect();
            let solution = solve(
                &StaticStates(&AXIS_POSITIONS),
                &observations,
                [0.0, 0.0, 6_378_137.0],
                0.0,
                VelocitySolveOptions {
                    observable,
                    light_time: false,
                    sagnac: false,
                },
            )
            .unwrap();
            // Regression locks for composing the RTKLIB state and inverse
            // with the public clock units, residuals and speed.
            let [x, y, z, clock_m_s] = numbers(&case["solution"]);
            assert_eq!(
                solution.velocity_m_s.map(f64::to_bits),
                [x, y, z].map(f64::to_bits)
            );
            assert_eq!(
                solution.clock_drift_s_s.to_bits(),
                (clock_m_s / C_M_S).to_bits()
            );
            let inverse: [f64; 16] = numbers(&case["inverse_column_major"]);
            for (row, values) in solution.state_covariance.iter().enumerate() {
                let seconds = 1.0 / C_M_S;
                // Each axis that represents clock drift is converted to seconds.
                let units = [1.0, 1.0, 1.0, seconds];
                for (col, value) in values.iter().enumerate() {
                    let expected = inverse[row + 4 * col] * units[row] * units[col];
                    assert_eq!(
                        value.to_bits(),
                        expected.to_bits(),
                        "covariance [{row}][{col}]"
                    );
                }
            }
            assert_eq!(solution.used_sats, satellites);
            assert_eq!(solution.residuals_m_s.len(), satellites.len());
            for ((actual_sat, residual), (sat, (rate, projection))) in
                solution.residuals_m_s.iter().zip(
                    satellites
                        .into_iter()
                        .zip(rates.into_iter().zip([x, -y, -z, -x, y])),
                )
            {
                assert_eq!(*actual_sat, sat);
                assert_eq!(
                    residual.to_bits(),
                    (rate - (projection + clock_m_s)).to_bits()
                );
            }
            assert_eq!(
                solution.speed_m_s.to_bits(),
                (x * x + y * y + z * z).sqrt().to_bits()
            );
        }
    }

    fn sp3_fixture() -> Sp3 {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3"
        );
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read SP3 fixture {path}: {e}"));
        Sp3::parse(&bytes).expect("parse SP3 fixture")
    }

    fn visible_gps(sp3: &Sp3) -> Vec<GnssSatelliteId> {
        let planning = PredictOptions {
            light_time: false,
            ..PredictOptions::default()
        };
        sp3.satellites()
            .iter()
            .copied()
            .filter(|sat| sat.system == GnssSystem::Gps)
            .filter(|sat| {
                predict(sp3, *sat, RECEIVER, T_RX_J2000_S, planning)
                    .map(|obs| obs.elevation_deg >= 5.0)
                    .unwrap_or(false)
            })
            .collect()
    }

    fn synth_range_rate(sp3: &Sp3, sat: GnssSatelliteId, v_true: [f64; 3], drift: f64) -> f64 {
        let obs = predict(sp3, sat, RECEIVER, T_RX_J2000_S, PredictOptions::default())
            .expect("predict synthetic observation");
        let e_dot_vtrue =
            obs.los_unit[0] * v_true[0] + obs.los_unit[1] * v_true[1] + obs.los_unit[2] * v_true[2];
        obs.range_rate_m_s - e_dot_vtrue + C_M_S * drift
    }

    fn synth_observations(sp3: &Sp3, sats: &[GnssSatelliteId]) -> Vec<VelocityObservation> {
        sats.iter()
            .map(|&sat| VelocityObservation {
                satellite_id: sat,
                value: synth_range_rate(sp3, sat, V_TRUE, DRIFT_TRUE),
                carrier_hz: F_L1_HZ,
                sat_clock_drift_s_s: 0.0,
            })
            .collect()
    }

    #[derive(Debug, Clone, Copy)]
    struct StaticVelocitySource {
        state: ObservableState,
    }

    impl ObservableEphemerisSource for StaticVelocitySource {
        fn observable_state_at_j2000_s(
            &self,
            _sat: GnssSatelliteId,
            _t_j2000_s: f64,
        ) -> Result<ObservableState, ObservablesError> {
            Ok(self.state)
        }
    }

    fn static_velocity_source(position_ecef_m: [f64; 3]) -> StaticVelocitySource {
        StaticVelocitySource {
            state: ObservableState {
                position_ecef_m,
                clock_s: Some(0.0),
            },
        }
    }

    #[test]
    fn split_epoch_constant_matches_receiver_epoch() {
        assert_eq!(
            j2000_seconds_from_split(2_459_024.5, 0.5).expect("valid split Julian date"),
            T_RX_J2000_S
        );
    }

    #[test]
    fn range_rate_velocity_regression_lock() {
        let sp3 = sp3_fixture();
        let sats = visible_gps(&sp3);
        assert!(sats.len() >= 4);
        let observations = synth_observations(&sp3, &sats);

        let solution = solve(
            &sp3,
            &observations,
            RECEIVER,
            T_RX_J2000_S,
            VelocitySolveOptions::default(),
        )
        .expect("solve velocity");

        // Regression lock for the velocity solve with these synthetic observations.
        assert_sp3_covariance(&solution);
        let bits = solution
            .velocity_m_s
            .iter()
            .chain([solution.speed_m_s, solution.clock_drift_s_s].iter())
            .copied()
            .chain(solution.residuals_m_s.iter().map(|(_, residual)| *residual))
            .map(f64::to_bits)
            .collect::<Vec<_>>();
        assert_eq!(
            bits,
            [
                0x4027ffffffffffec,
                0xc01bffffffffffe3,
                0x4007ffffffffff60,
                0x402c6ce322982a1f,
                0x3e112e0be826d360,
                0x3d11000000000000,
                0xbcf0000000000000,
                0xbd2e800000000000,
                0xbd21000000000000,
                0x0000000000000000,
                0x3d27800000000000,
                0xbd00000000000000,
                0x3d23000000000000,
                0xbcf8000000000000,
            ],
            "velocity, speed, clock drift, residual bits: {:#x?}",
            bits
        );
        assert_eq!(
            solution
                .used_sats
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>(),
            ["G07", "G08", "G10", "G16", "G18", "G20", "G21", "G26", "G27"]
        );
    }

    fn assert_sp3_covariance(solution: &VelocitySolution) {
        assert_eq!(
            solution.state_covariance.map(|row| row.map(f64::to_bits)),
            [
                [
                    0x3ff0906b12b13d8a,
                    0xbfd3507feaf64e66,
                    0x3fe4b8aaad332fbe,
                    0x3e2653d23344de4a
                ],
                [
                    0xbfd3507feaf64e66,
                    0x3fe06337a5c243e1,
                    0x3f9ceec75f3f57f2,
                    0xbdfba852d042fa03
                ],
                [
                    0x3fe4b8aaad332fbf,
                    0x3f9ceec75f3f57ee,
                    0x3ffc72af9d673e16,
                    0x3e30eae3e3a5c53a
                ],
                [
                    0x3e2653d23344de4a,
                    0xbdfba852d042f9fb,
                    0x3e30eae3e3a5c53b,
                    0x3c6ae29fdfdf77a8
                ],
            ]
        );
    }

    #[test]
    fn range_rate_solve_accepts_a_receiver_on_the_rotation_axis() {
        let sp3 = sp3_fixture();
        let receiver = [0.0, 0.0, 6_356_752.314_245];
        let options = TransmitTimeOptions::default();
        let observations: Vec<_> = sp3
            .satellites()
            .iter()
            .copied()
            .filter(|sat| sat.system == GnssSystem::Gps)
            .filter_map(|sat| {
                let state =
                    transmit_time_satellite_state(&sp3, sat, receiver, T_RX_J2000_S, options)
                        .ok()?;
                (state.los_unit[2] >= 0.1).then(|| VelocityObservation {
                    satellite_id: sat,
                    value: vec3::dot3(state.los_unit, state.velocity_m_s)
                        - vec3::dot3(state.los_unit, V_TRUE)
                        + C_M_S * DRIFT_TRUE,
                    carrier_hz: F_L1_HZ,
                    sat_clock_drift_s_s: 0.0,
                })
            })
            .collect();
        assert!(observations.len() >= 4);

        let solution = solve(
            &sp3,
            &observations,
            receiver,
            T_RX_J2000_S,
            VelocitySolveOptions::default(),
        )
        .expect("solve velocity on the rotation axis");
        assert_eq!(solution.used_sats.len(), observations.len());
        // Regression locks for the synthetic SP3 observations on the axis.
        assert_eq!(
            solution.velocity_m_s.map(f64::to_bits),
            [0x4027fffffffffff7, 0xc01bffffffffffe0, 0x4007fffffffffe30]
        );
        assert_eq!(solution.speed_m_s.to_bits(), 0x402c6ce322982a18);
        assert_eq!(solution.clock_drift_s_s.to_bits(), 0x3e112e0be826ce74);
        assert_eq!(
            solution.state_covariance.map(|row| row.map(f64::to_bits)),
            [
                [
                    0x3fcf3b347018fbc6,
                    0x3f983c041e436459,
                    0x3fad905f26048670,
                    0x3de6167c9e3c1e71
                ],
                [
                    0x3f983c041e436458,
                    0x3fd3d734bc03610b,
                    0x3fd56399ac8a94e5,
                    0x3e069ac5af0256b8
                ],
                [
                    0x3fad905f2604866e,
                    0x3fd56399ac8a94e6,
                    0x401166bd13ee2687,
                    0x3e406714ed846da1
                ],
                [
                    0x3de6167c9e3c1e6d,
                    0x3e069ac5af0256b7,
                    0x3e406714ed846da1,
                    0x3c70a98363d7ba6e
                ],
            ]
        );
        assert_eq!(
            solution
                .residuals_m_s
                .iter()
                .map(|(sat, value)| (sat.prn, value.to_bits()))
                .collect::<Vec<_>>(),
            [
                (5, 0xbd10000000000000),
                (7, 0xbd20000000000000),
                (8, 0x3d24000000000000),
                (13, 0x3d24000000000000),
                (15, 0xbcf0000000000000),
                (16, 0xbd10000000000000),
                (18, 0xbcf0000000000000),
                (20, 0xbd10000000000000),
                (21, 0x3d1a000000000000),
                (27, 0),
                (30, 0x3d02000000000000),
            ]
        );
        // The synthetic range rates are exact for the true velocity and drift,
        // so the solution differs only by binary64 rounding.
        for (got, want) in solution.velocity_m_s.iter().zip(V_TRUE) {
            assert!((got - want).abs() < 1.0e-9, "{got} vs {want}");
        }
        assert!((solution.clock_drift_s_s - DRIFT_TRUE).abs() < 1.0e-18);
    }

    #[test]
    fn doppler_velocity_per_carrier_regression_lock() {
        let sp3 = sp3_fixture();
        let sats = visible_gps(&sp3);
        let range_rate_observations = synth_observations(&sp3, &sats);
        let doppler_observations: Vec<_> = range_rate_observations
            .iter()
            .enumerate()
            .map(|(idx, obs)| {
                let k = (idx % 14) as i8 - 7;
                let carrier_hz =
                    crate::frequencies::rinex_band_frequency_hz(GnssSystem::Glonass, '1', Some(k))
                        .expect("canonical GLONASS G1 channel carrier exists");
                VelocityObservation {
                    value: range_rate_to_doppler(obs.value, carrier_hz)
                        .expect("valid range-rate conversion"),
                    carrier_hz,
                    ..*obs
                }
            })
            .collect();

        let range_rate = solve(
            &sp3,
            &range_rate_observations,
            RECEIVER,
            T_RX_J2000_S,
            VelocitySolveOptions::default(),
        )
        .expect("range-rate solve");
        let doppler = solve(
            &sp3,
            &doppler_observations,
            RECEIVER,
            T_RX_J2000_S,
            VelocitySolveOptions {
                observable: VelocityObservable::Doppler,
                ..VelocitySolveOptions::default()
            },
        )
        .expect("doppler solve");

        assert_eq!(
            range_rate.velocity_m_s.map(f64::to_bits),
            [0x4027ffffffffffec, 0xc01bffffffffffe3, 0x4007ffffffffff60]
        );
        // Regression lock for the velocity solve with these synthetic observations.
        assert_sp3_covariance(&doppler);
        let doppler_bits = doppler
            .velocity_m_s
            .iter()
            .chain([doppler.speed_m_s, doppler.clock_drift_s_s].iter())
            .copied()
            .chain(doppler.residuals_m_s.iter().map(|(_, residual)| *residual))
            .map(f64::to_bits)
            .collect::<Vec<_>>();
        assert_eq!(
            doppler_bits,
            [
                0x4027ffffffffffe8,
                0xc01bffffffffffe1,
                0x4007ffffffffff40,
                0x402c6ce322982a19,
                0x3e112e0be826d27b,
                0x3d19000000000000,
                0x3ce0000000000000,
                0xbd28800000000000,
                0xbd1a000000000000,
                0x3cec000000000000,
                0x3d2a400000000000,
                0xbd04000000000000,
                0x3d27000000000000,
                0xbcf8000000000000,
            ],
            "Doppler velocity, speed, clock drift, residual bits: {:#x?}",
            doppler_bits
        );
    }

    #[test]
    fn validates_core_error_cases() {
        let sp3 = sp3_fixture();
        let sats = visible_gps(&sp3);
        let mut observations = synth_observations(&sp3, &sats);
        let first = observations[0].satellite_id;

        assert_eq!(
            solve(
                &sp3,
                &[],
                RECEIVER,
                T_RX_J2000_S,
                VelocitySolveOptions::default()
            ),
            Err(VelocityError::NoObservations)
        );

        assert_eq!(
            solve(
                &sp3,
                &observations[..3],
                RECEIVER,
                T_RX_J2000_S,
                VelocitySolveOptions::default()
            ),
            Err(VelocityError::TooFewSatellites {
                used: 3,
                required: 4
            })
        );

        observations[1].satellite_id = first;
        assert_eq!(
            solve(
                &sp3,
                &observations,
                RECEIVER,
                T_RX_J2000_S,
                VelocitySolveOptions::default()
            ),
            Err(VelocityError::DuplicateObservation {
                satellite_id: first
            })
        );

        let invalid_carrier = [VelocityObservation {
            satellite_id: first,
            value: 1.0,
            carrier_hz: -1.0,
            sat_clock_drift_s_s: 0.0,
        }];
        assert_eq!(
            solve(
                &sp3,
                &invalid_carrier,
                RECEIVER,
                T_RX_J2000_S,
                VelocitySolveOptions {
                    observable: VelocityObservable::Doppler,
                    ..VelocitySolveOptions::default()
                }
            ),
            Err(VelocityError::InvalidCarrier {
                satellite_id: first
            })
        );
    }

    #[test]
    fn rejects_non_finite_velocity_inputs() {
        let sp3 = sp3_fixture();
        let sats = visible_gps(&sp3);
        let mut observations = synth_observations(&sp3, &sats);
        let first = observations[0].satellite_id;

        observations[0].value = f64::NAN;
        assert_eq!(
            solve(
                &sp3,
                &observations,
                RECEIVER,
                T_RX_J2000_S,
                VelocitySolveOptions::default()
            ),
            Err(VelocityError::InvalidObservation {
                satellite_id: first
            })
        );

        observations[0].value = 0.0;
        observations[0].sat_clock_drift_s_s = f64::NAN;
        assert_eq!(
            solve(
                &sp3,
                &observations,
                RECEIVER,
                T_RX_J2000_S,
                VelocitySolveOptions::default()
            ),
            Err(VelocityError::InvalidObservation {
                satellite_id: first
            })
        );

        observations[0].sat_clock_drift_s_s = 0.0;
        let mut bad_receiver = RECEIVER;
        bad_receiver[0] = f64::NAN;
        assert_eq!(
            solve(
                &sp3,
                &observations,
                bad_receiver,
                T_RX_J2000_S,
                VelocitySolveOptions::default()
            ),
            Err(VelocityError::InvalidReceiverState)
        );

        assert_eq!(
            solve(
                &sp3,
                &observations,
                RECEIVER,
                f64::NAN,
                VelocitySolveOptions::default()
            ),
            Err(VelocityError::InvalidReceiverState)
        );
    }

    #[test]
    fn conversion_helpers_reject_invalid_domains() {
        assert_eq!(
            doppler_to_range_rate(f64::NAN, F_L1_HZ),
            Err(VelocityError::InvalidInput {
                field: "doppler_hz",
                reason: "not finite"
            })
        );
        assert_eq!(
            range_rate_to_doppler(f64::INFINITY, F_L1_HZ),
            Err(VelocityError::InvalidInput {
                field: "range_rate_m_s",
                reason: "not finite"
            })
        );

        for carrier_hz in [f64::NAN, f64::INFINITY] {
            assert_eq!(
                doppler_to_range_rate(1.0, carrier_hz),
                Err(VelocityError::InvalidInput {
                    field: "carrier_hz",
                    reason: "not finite"
                })
            );
            assert_eq!(
                range_rate_to_doppler(1.0, carrier_hz),
                Err(VelocityError::InvalidInput {
                    field: "carrier_hz",
                    reason: "not finite"
                })
            );
        }

        for carrier_hz in [0.0, -1.0] {
            assert_eq!(
                doppler_to_range_rate(1.0, carrier_hz),
                Err(VelocityError::InvalidInput {
                    field: "carrier_hz",
                    reason: "not positive"
                })
            );
            assert_eq!(
                range_rate_to_doppler(1.0, carrier_hz),
                Err(VelocityError::InvalidInput {
                    field: "carrier_hz",
                    reason: "not positive"
                })
            );
        }
    }

    #[test]
    fn solve_rejects_non_finite_internal_rows() {
        let source = static_velocity_source([20_200_000.0, 14_000_000.0, 21_700_000.0]);
        let observations: Vec<_> = (1..=4)
            .map(|prn| VelocityObservation {
                satellite_id: GnssSatelliteId::new(GnssSystem::Gps, prn).expect("valid sat"),
                value: 0.0,
                carrier_hz: F_L1_HZ,
                sat_clock_drift_s_s: f64::MAX,
            })
            .collect();

        assert_eq!(
            solve(
                &source,
                &observations,
                [0.0, 0.0, 0.0],
                646_272_000.0,
                VelocitySolveOptions {
                    light_time: false,
                    sagnac: false,
                    ..VelocitySolveOptions::default()
                }
            ),
            Err(VelocityError::InvalidInput {
                field: "velocity row",
                reason: "out of range",
            })
        );
    }
}
