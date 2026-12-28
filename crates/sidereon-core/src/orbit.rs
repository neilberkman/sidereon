//! Compact orbit approximations.
//!
//! Reduced orbits are fitted approximations for caching, transport, and quick
//! visibility math. They are not precise ephemeris products; use
//! [`crate::ephemeris::Sp3`] or [`crate::ephemeris::BroadcastEphemeris`] when
//! full-fidelity products are available.

pub use crate::reduced_orbit::{
    drift, drift_piecewise_reduced_orbit_source,
    drift_piecewise_reduced_orbit_source_with_validity, drift_reduced_orbit_source,
    drift_reduced_orbit_source_with_validity, drift_with_validity, fit, fit_gcrs_trust_region,
    fit_piecewise, fit_piecewise_reduced_orbit_source,
    fit_piecewise_reduced_orbit_source_with_validity, fit_piecewise_with_validity,
    fit_reduced_orbit_source, fit_reduced_orbit_source_with_validity, fit_with_model,
    fit_with_validity, piecewise_drift, piecewise_drift_with_validity, piecewise_position,
    piecewise_position_velocity, piecewise_position_velocity_with_validity,
    piecewise_position_with_validity, position, position_velocity,
    position_velocity_gcrs_at_offset, position_velocity_with_validity, position_with_validity,
    sample_reduced_orbit_source_steps, select_piecewise_segment, CalendarEpoch, DriftEntry,
    DriftReport, EcefSample, Elements, FitStats, Frame, Model, PiecewiseOrbit, PiecewiseOrbitError,
    PiecewiseOrbitSourceFit, PiecewiseOrbitSourceFitOptions, PiecewiseSegment, PositionVelocity,
    ReducedOrbit, ReducedOrbitError, ReducedOrbitSource, ReducedOrbitSourceDrift,
    ReducedOrbitSourceDriftOptions, ReducedOrbitSourceError, ReducedOrbitSourceFit,
    ReducedOrbitSourceFitOptions, ReducedOrbitSourceSampling, ReducedOrbitSourceStep,
    ReducedOrbitSourceStepError, DEFAULT_MAX_SOURCE_STEPS, MIN_SAMPLES,
};

/// Role-oriented alias for a fitted reduced-orbit model.
pub type ReducedOrbitModel = ReducedOrbit;

/// Error type returned by reduced-orbit fitting/evaluation.
pub type Error = ReducedOrbitError;
