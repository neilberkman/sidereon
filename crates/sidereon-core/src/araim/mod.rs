//! Advanced RAIM multi-hypothesis snapshot integrity.
//!
//! This module is sans-IO: callers provide line-of-sight geometry plus an
//! externally supplied integrity support message, and the solver returns
//! protection levels without reading products, global state, or residuals.
//! ISM records can use the default local pseudorange variance model or direct
//! per-satellite effective sigmas for reference cases that publish `Cint` and
//! `Cacc` diagonals.

/// Enumerates the fault hypotheses used by the ARAIM multi-hypothesis solve.
/// [`crate::araim::enumerate_fault_modes`] returns a fault-free hypothesis
/// first, followed by allowed satellite and constellation events and then
/// higher-order satellite candidates ordered by prior mass.
pub mod fault_modes;
/// Holds the integrity support models consumed by ARAIM.
/// [`crate::araim::Ism`] combines constellation defaults with optional
/// satellite overrides; its effective-model path either uses supplied
/// effective sigmas or adds local pseudorange variance to the URA/URE
/// variances before taking their square roots.
pub mod ism;
mod mhss;
/// Supplies the range-error interface and gain-matrix primitives used by ARAIM
/// and single-hypothesis protection calculations.
/// [`crate::araim::ProtectionModel`] implementations provide external
/// per-row sigmas; the module projects weighted line-of-sight designs into ENU
/// and applies the WG-C protection equations to derive protection levels.
pub mod protection;
pub mod reliability;

mod exact;
mod graded;
mod integrity_solver;
mod residue;
pub(crate) mod subset_solutions;

#[cfg(test)]
mod tests;

pub use fault_modes::{enumerate_fault_modes, FaultHypothesis};
pub use ism::{ConstellationIsm, Ism, SatelliteIsm, SatelliteIsmModel};
pub use mhss::{
    araim, araim_detailed, araim_with_algorithm, AraimAlgorithm, AraimDetailedResult, AraimResult,
    FaultMode, FaultModeStatus,
};
pub use protection::ProtectionModel;
pub use reliability::{
    reliability_araim, reliability_design, wtest_noncentrality, wtest_noncentrality_components,
    ObservationReliability, RangeReliabilityRow, ReliabilityOptions, ReliabilityReport,
    ReliabilitySummary, WtestNoncentralityComponents,
};

use crate::astro::frames::transforms::geodetic_from_ecef_proj;
use crate::dop::{ecef_to_enu_rotation, LineOfSight};
use crate::frame::Wgs84Geodetic;
use crate::id::{GnssSatelliteId, GnssSystem};
use crate::spp::{EphemerisSource, ReceiverSolution};

/// One satellite row in an ARAIM geometry snapshot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AraimRow {
    /// Satellite identity used for ISM lookup and satellite-fault modes.
    pub id: GnssSatelliteId,
    /// Receiver-to-satellite ECEF unit vector.
    pub line_of_sight: LineOfSight,
    /// Constellation owning the signal and constellation-fault mode.
    pub system: GnssSystem,
    /// Elevation angle at the receiver, radians.
    pub elevation_rad: f64,
}

/// A snapshot geometry and clock-column convention for ARAIM.
#[derive(Debug, Clone, PartialEq)]
pub struct AraimGeometry {
    /// Satellite rows, index-aligned through all gain matrices.
    pub rows: Vec<AraimRow>,
    /// Receiver geodetic position for ENU rotation.
    pub receiver: Wgs84Geodetic,
    /// Receiver-clock columns, in the same order as the SPP state.
    pub clock_systems: Vec<GnssSystem>,
    /// The first UT1 departure the ephemeris source accepted while producing
    /// a row's satellite position, under a permissive UT1 policy. `None` when
    /// every position was produced inside UT1 coverage or did not read UT1.
    pub ut1_degraded: Option<crate::astro::time::DegradeReason>,
}

impl AraimGeometry {
    /// Build ARAIM geometry from an SPP solution.
    ///
    /// The SPP solution carries the final receiver state and used satellite IDs.
    /// `t_j2000_s` is the receive epoch used to query the ephemeris source.
    pub fn from_receiver_solution(
        solution: &ReceiverSolution,
        eph: &dyn EphemerisSource,
        t_j2000_s: f64,
    ) -> Result<Self, AraimError> {
        if !t_j2000_s.is_finite() {
            return Err(AraimError::InsufficientGeometry);
        }
        let receiver = match solution.geodetic {
            Some(receiver) => receiver,
            None => geodetic_from_position(solution.position.as_array())?,
        };
        let clock_systems = receiver_solution_clock_systems(solution)?;
        if solution.used_sats.len() < 3 + clock_systems.len() {
            return Err(AraimError::InsufficientGeometry);
        }

        let rx_ecef_m = solution.position.as_array();
        let enu = ecef_to_enu_rotation(receiver.lat_rad, receiver.lon_rad);
        let mut rows = Vec::with_capacity(solution.used_sats.len());
        let mut ut1_degraded = None;
        for &id in &solution.used_sats {
            // A UT1 refusal is returned as its own error rather than as a
            // missing row: the satellite has a state the policy declined.
            let state = match eph.try_position_clock_at_j2000_s(id, t_j2000_s) {
                Ok(Some(state)) => state,
                Ok(None) => return Err(AraimError::InsufficientGeometry),
                Err(crate::Error::Ut1OutsideCoverage(reason)) => {
                    return Err(AraimError::Ut1OutsideCoverage(reason))
                }
                Err(_) => return Err(AraimError::InsufficientGeometry),
            };
            ut1_degraded = ut1_degraded.or(state.degraded);
            let (sat_ecef_m, _) = state.value;
            let dx = sat_ecef_m[0] - rx_ecef_m[0];
            let dy = sat_ecef_m[1] - rx_ecef_m[1];
            let dz = sat_ecef_m[2] - rx_ecef_m[2];
            let range_m = (dx * dx + dy * dy + dz * dz).sqrt();
            if !range_m.is_finite() || range_m <= 0.0 {
                return Err(AraimError::InsufficientGeometry);
            }

            let line_of_sight = LineOfSight::new(dx / range_m, dy / range_m, dz / range_m);
            let up = enu[2][0] * line_of_sight.e_x
                + enu[2][1] * line_of_sight.e_y
                + enu[2][2] * line_of_sight.e_z;
            let elevation_rad = libm::asin(up.clamp(-1.0, 1.0));
            if !elevation_rad.is_finite() {
                return Err(AraimError::InsufficientGeometry);
            }

            rows.push(AraimRow {
                id,
                line_of_sight,
                system: id.system,
                elevation_rad,
            });
        }

        Ok(Self {
            rows,
            receiver,
            clock_systems,
            ut1_degraded,
        })
    }
}

fn geodetic_from_position(position_m: [f64; 3]) -> Result<Wgs84Geodetic, AraimError> {
    let [lon_deg, lat_deg, height_m] =
        geodetic_from_ecef_proj(position_m[0], position_m[1], position_m[2])
            .map_err(|_| AraimError::InsufficientGeometry)?;
    Wgs84Geodetic::new(lat_deg.to_radians(), lon_deg.to_radians(), height_m)
        .map_err(|_| AraimError::InsufficientGeometry)
}

fn receiver_solution_clock_systems(
    solution: &ReceiverSolution,
) -> Result<Vec<GnssSystem>, AraimError> {
    let clock_systems = if !solution.system_clocks_s.is_empty() {
        solution
            .system_clocks_s
            .iter()
            .map(|&(system, _)| system)
            .collect()
    } else if !solution.metadata.systems.is_empty() {
        solution.metadata.systems.clone()
    } else {
        crate::spp::clock_systems(&solution.used_sats, crate::spp::QzssClock::Gps)
    };
    if clock_systems.is_empty() {
        return Err(AraimError::InsufficientGeometry);
    }
    for (idx, system) in clock_systems.iter().enumerate() {
        if clock_systems[..idx].contains(system) {
            return Err(AraimError::InsufficientGeometry);
        }
    }
    Ok(clock_systems)
}

/// Integrity and continuity risk allocation for one ARAIM solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IntegrityAllocation {
    /// Total probability of hazardous misleading information.
    pub phmi_total: f64,
    /// Vertical PHMI allocation.
    pub phmi_vert: f64,
    /// Horizontal PHMI allocation.
    pub phmi_hor: f64,
    /// Vertical false-alert allocation.
    pub pfa_vert: f64,
    /// Horizontal false-alert allocation.
    pub pfa_hor: f64,
    /// Maximum acceptable unmonitored fault probability mass.
    pub p_threshold_unmonitored: f64,
    /// Fault-prior threshold used for the effective monitor threshold.
    pub p_emt: f64,
    /// Maximum number of primary fault events in an enumerated hypothesis.
    /// Zero keeps only the fault-free case. The automatic-order algorithm
    /// variant determines its own limit from the event probabilities.
    pub max_fault_order: usize,
}

impl IntegrityAllocation {
    /// LPV-200 allocation from Blanch et al. 2015 and WG-C Milestone 3.
    pub const fn lpv_200() -> Self {
        Self {
            phmi_total: 1.0e-7,
            phmi_vert: 9.8e-8,
            phmi_hor: 2.0e-9,
            pfa_vert: 3.9e-6,
            pfa_hor: 9.0e-8,
            // WG-C Reference ADD v3.0 Table 3, LPV-200 PTHRES.
            p_threshold_unmonitored: 8.0e-8,
            // WG-C Reference ADD v3.0 Table 2, LPV-200 PEMT.
            p_emt: 1.0e-5,
            max_fault_order: 2,
        }
    }
}

/// ARAIM input or numerical failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum AraimError {
    /// ADD Appendix A does not define a user-error model for this constellation.
    #[error("ARAIM Appendix A does not cover constellation {0:?}")]
    UnsupportedConstellation(GnssSystem),
    /// The full or subset geometry does not have enough independent rows.
    #[error("insufficient ARAIM geometry")]
    InsufficientGeometry,
    /// The unmonitorable fault probability exceeds the allocation.
    #[error("unmonitorable ARAIM fault probability exceeds allocation")]
    UnmonitorableFaultMass,
    /// A matrix operation or root solve failed, or no memory can be reserved for the
    /// fault modes that the allocation asks for.
    #[error("ARAIM numerical failure")]
    NumericalFailure,
    /// The ISM is missing, non-finite, or outside its valid domain.
    #[error("invalid ARAIM ISM")]
    InvalidIsm,
    /// The integrity allocation is missing, non-finite, or outside its domain.
    #[error("invalid ARAIM allocation")]
    InvalidAllocation,
    /// The ephemeris source refused a satellite position because producing
    /// it reads UT1 outside the UT1 table under a strict UT1 policy.
    #[error("ARAIM satellite position refused: {0}")]
    Ut1OutsideCoverage(crate::astro::time::DegradeReason),
}

/// Why an evaluation at one precision ended without a result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stop {
    /// The digits of this precision leave a comparison or a rounding open.
    Undecided,
    /// The input has no result.
    Failed(AraimError),
}

/// The items in a vector, or [`AraimError::NumericalFailure`] if there is no
/// memory for them.
fn listed<T>(items: impl IntoIterator<Item = T>) -> Result<Vec<T>, Stop> {
    let items = items.into_iter();
    let mut list = Vec::new();
    let no_memory = |_| Stop::Failed(AraimError::NumericalFailure);
    list.try_reserve_exact(items.size_hint().0)
        .map_err(no_memory)?;
    for item in items {
        if list.len() == list.capacity() {
            list.try_reserve(1).map_err(no_memory)?;
        }
        list.push(item);
    }
    Ok(list)
}

/// [`listed`] with room for a few items without an allocation.
fn listed_inline<A: smallvec::Array>(
    items: impl IntoIterator<Item = A::Item>,
) -> Result<smallvec::SmallVec<A>, Stop> {
    let items = items.into_iter();
    let mut list = smallvec::SmallVec::new();
    let no_memory = |_| Stop::Failed(AraimError::NumericalFailure);
    list.try_reserve_exact(items.size_hint().0)
        .map_err(no_memory)?;
    for item in items {
        if list.len() == list.capacity() {
            list.try_reserve(1).map_err(no_memory)?;
        }
        list.push(item);
    }
    Ok(list)
}

impl From<exact::Undecided> for Stop {
    fn from(_: exact::Undecided) -> Self {
        Self::Undecided
    }
}

impl From<AraimError> for Stop {
    fn from(error: AraimError) -> Self {
        Self::Failed(error)
    }
}

impl From<Stop> for AraimError {
    fn from(stop: Stop) -> Self {
        match stop {
            Stop::Undecided => Self::NumericalFailure,
            Stop::Failed(error) => error,
        }
    }
}

/// Minimum accepted effective one-sigma range error, meters.
pub(crate) const MIN_RANGE_SIGMA_M: f64 = 1.0e-30;

/// Maximum accepted effective one-sigma range error, meters.
pub(crate) const MAX_RANGE_SIGMA_M: f64 = 1.0e30;

/// Maximum accepted ratio between the largest and smallest effective range
/// sigmas across a single geometry.
pub(crate) const MAX_SIGMA_RATIO: f64 = 1.0e15;

/// Maximum accepted nominal SIS bias bound, meters.
pub(crate) const MAX_BIAS_M: f64 = 1.0e30;

/// Minimum accepted nonzero fault probability or integrity/continuity budget.
pub(crate) const MIN_PROBABILITY: f64 = 1.0e-100;

/// The receiver clock among `clock_systems` a row of `system` takes: the system's own
/// clock where the geometry carries one, and otherwise the GPS clock for SBAS and for
/// QZSS, which an SPP solve puts on the GPS clock by default
/// ([`crate::spp::QzssClock::Gps`]).
pub(crate) fn clock_system_for_row(system: GnssSystem, clock_systems: &[GnssSystem]) -> GnssSystem {
    if clock_systems.contains(&system) {
        return system;
    }
    match system {
        GnssSystem::Sbas | GnssSystem::Qzss => GnssSystem::Gps,
        other => other,
    }
}

pub(crate) fn validate_input_probability(value: f64, allow_zero: bool) -> bool {
    value.is_finite() && ((allow_zero && value == 0.0) || (MIN_PROBABILITY..1.0).contains(&value))
}

pub(crate) fn validate_range_sigma(value: f64) -> bool {
    value.is_finite() && (MIN_RANGE_SIGMA_M..=MAX_RANGE_SIGMA_M).contains(&value)
}

pub(crate) fn validate_bias(value: f64) -> bool {
    value.is_finite() && (0.0..=MAX_BIAS_M).contains(&value)
}

pub(crate) fn validate_positive_finite(value: f64) -> bool {
    value.is_finite() && value > 0.0
}
