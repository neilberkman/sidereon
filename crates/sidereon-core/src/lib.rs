//! # sidereon-core
//!
//! The complete Sidereon engine in one crate. It folds the numerical
//! astrodynamics core (orbit propagation, force models, frames, time, SGP4)
//! together with the GNSS domain layer (SP3, broadcast ephemeris, multi-GNSS
//! positioning, RTK/PPP, ionosphere/troposphere, DOP).
//!
//! - The propagation/astro layer is always present under the [`astro`] module.
//! - The GNSS layer is always present alongside the propagation layer; this is
//!   one complete crate rather than a propagation-only feature split.
//!
//! The GNSS façade is organized by user-facing tasks:
//!
//! - [`ephemeris`] - precise SP3 and broadcast ephemeris products,
//! - [`gnss_almanac`] - SEM (`.al3`) and YUMA (`.alm`) GNSS almanac read/write and RTKLIB `alm2pos` evaluation,
//! - [`igs_erp`] - IGS ERP version 2 parsing, IERS 2010 zonal-tide restoration, and EOP provider conversion,
//! - [`rinex`] - RINEX navigation/observation parsing and CRINEX decoding,
//! - [`antex`] - ANTEX receiver and satellite antenna calibration parsing,
//! - [`combinations`] - observable linear combinations such as ionosphere-free,
//! - [`observables`] - forward range, Doppler, and azimuth/elevation prediction,
//! - [`velocity`] - receiver velocity and clock-drift solve from range-rate data,
//! - [`positioning`] - single-point positioning and DOP diagnostics,
//! - [`dgnss`] - code-differential pseudorange correction and rover pairing,
//! - [`quality`] - pseudorange weighting, RAIM, and FDE integrity checks,
//! - [`observation_qc`] - RINEX observation completeness and signal rollups,
//! - [`signal`] - GPS C/A code generation, correlation, and acquisition,
//! - [`ppp_corrections`] - static-arc PPP correction precomputation,
//! - [`atmosphere`] - ionosphere and troposphere corrections,
//! - [`scenario`] - deterministic synthetic GNSS observation scenarios,
//! - [`orbit`] - compact reduced-orbit fitting/evaluation.
//!
//! Implementation modules (`sp3`, `rinex_nav`, `spp`, etc.) are crate-private.
//! This is a clean public surface rather than a compatibility shim around the
//! original implementation-shaped module layout.
//!
//! ## Windows
//!
//! A window that ends before it starts is an error in every search and sampled series,
//! and one with equal ends is a single instant; see [`astro::events`].
//!
//! ## Units policy (internal representation)
//!
//! All quantities are stored and computed in **SI base units**. Georeferenced
//! quantities carry their frame and datum in the type name; frameless
//! solver-space quantities may use a bare `position_m`:
//!
//! - **Length / position:** meters (`_m`). SP3 positions are ITRF/IGS-frame
//!   ECEF meters; SPP receiver positions are WGS84/ITRF-compatible ECEF meters.
//!   (The [`astro`] state layer works in kilometers; conversions happen
//!   explicitly at the boundary, never implicitly.)
//! - **Time / clock:** seconds (`_s`). Epochs are represented by the [`astro`]
//!   time family (`Instant`/`TimeScale`), always scale-tagged; there is no bare
//!   ambiguous epoch.
//! - **Velocity:** meters per second (`_m_s`).
//! - **Angles:** radians (`_rad`) internally. Degrees appear only at I/O edges
//!   and are named `_deg`.
//! - **Frequency:** hertz (`_hz`).
//!
//! Field and parameter names carry the unit suffix so the unit is visible at
//! every call site. Matrix/vector linear algebra uses `nalgebra`
//! (`DMatrix`/`DVector`) per the spec.

#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

extern crate self as sidereon_core;

// ---------------------------------------------------------------------------
// Astro / propagation layer. Always present. The GNSS layer below depends on
// it via `crate::astro::*`.
// ---------------------------------------------------------------------------

mod body_axes;
mod chi2;
mod ephemeris_types;
mod gnss_signal;
mod sagnac;
mod sbas_id;
mod validate;

#[cfg(all(test, sidereon_repo_tests))]
mod test_parity;

#[cfg(test)]
mod option_setters_tests;

/// Whether a batch runs in parallel when the caller does not say.
///
/// Every batch function with a serial and a parallel form gives the same bits
/// in both, so the choice changes the speed only. Without the `parallel`
/// feature, both forms run serially.
pub const DEFAULT_PARALLEL: bool = true;

pub mod artifact_bytes;
pub mod astro;
pub(crate) mod format;

pub use artifact_bytes::DigestProvenance;

// ---------------------------------------------------------------------------
// GNSS domain layer. Always present in this complete engine crate. Additional
// product modules are added as each lands.
// ---------------------------------------------------------------------------

pub mod acquisition; // sans-IO redirect, source-order and issue decisions for product fetches
mod ambiguity; // shared RTK/PPP cycle-slip policy + wide-lane/narrow-lane prep
mod antenna; // shared ANTEX PCV/PCO zenith/azimuth interpolation kernels
pub mod antex; // ANTEX receiver/satellite antenna parser + PCO/PCV lookup
pub mod araim; // advanced RAIM multi-hypothesis protection levels
pub mod bias; // Bias-SINEX and DCB bias products
mod broadcast; // broadcast-ephemeris (GPS LNAV / Galileo I/NAV) orbit + clock
pub mod broadcast_comparison; // broadcast-vs-precise (SISRE orbit/clock) accuracy
pub mod broadcast_fit; // GPS LNAV/CNAV parameter sets fitted to a precise orbit and clock
pub mod carrier_phase; // carrier-phase combinations, cycle-slip detection, Hatch smoothing
mod celestrak_gp;
pub mod clock_stability; // Allan-family receiver clock stability estimators
pub mod constants; // shared physical/time constants (used by astro + gnss)
pub mod constellation; // GNSS constellation identity catalog (CelesTrak/NAVCEN)
mod crinex; // Hatanaka (CRINEX) observation-file decoder
pub mod data; // sans-IO GNSS product filename and archive URL catalog
pub mod dop; // dilution-of-precision geometry (GDOP/PDOP/HDOP/VDOP/TDOP)
pub mod error_metrics; // covariance-derived CEP, radial, and ellipse metrics
pub mod exact_cache; // exact-product cache identity binding and atomic publication
pub mod frequencies; // canonical GNSS carrier-frequency table
mod glonass; // GLONASS PZ-90.11 state-vector RK4 propagation
pub mod gnss_almanac; // SEM (.al3) and YUMA (.alm) GNSS almanacs and RTKLIB alm2pos
pub mod has; // Galileo HAS MT1 correction payload decode/encode
pub mod igs_erp; // IGS ERP version 2 files, IERS 2010 zonal tides, and EOP provider export
mod ionex; // Klobuchar broadcast model + IONEX ionospheric maps
#[cfg(all(test, sidereon_repo_tests))]
mod measurement_oracle;
pub mod navigation; // navigation-message bit-level codecs (GPS LNAV)
pub mod nmea; // NMEA 0183 sentence parsing, stream grouping, proprietary passthrough, and writing
pub mod ntrip; // NTRIP network-protocol request, response, and stream handling
pub mod observables; // forward GNSS observable prediction
pub mod ppp_corrections; // static-arc PPP correction tables
pub mod precise_positioning; // static and kinematic PPP
mod reduced_orbit; // compact mean-element orbit approximation (fitted)
mod rinex_clock; // RINEX clock satellite-bias parsing and interpolation
mod rinex_common; // shared RINEX header concepts (time-system label mapping)
mod rinex_nav; // RINEX 3 navigation-message parsing (GPS/Galileo broadcast)
mod rinex_obs; // RINEX 3 observation parsing + single-frequency pseudoranges
mod rinex_qc; // RINEX observation/navigation lint and mechanical repair
pub mod rtcm; // RTCM 3 differential-GNSS stream decode/encode (MSM, station, ephemeris)
pub mod rtk; // RTK double-difference construction
mod sample_grid; // regular time grids with a limit on their length
pub mod sat_metadata; // IGS satellite metadata SINEX and dated satellite identities
pub mod satellite_events; // satellite maneuvers, clock jumps and event-free fit arcs
/// SBAS message decoding, corrections, and protection levels.
pub mod sbas;
/// Provides the sans-I/O [`sbas_protection_levels`] API for calculating SBAS
/// protection levels from caller-supplied [`ProtectionGeometry`] and
/// [`SbasErrorModel`] inputs. Decoded SBAS messages and correction storage
/// remain in [`crate::sbas`].
pub mod sbas_pl; // SBAS single-hypothesis protection levels
pub mod scenario; // scenario-driven synthetic GNSS observable generation
pub mod sidereal; // repeating-geometry residual filtering and period diagnostics
pub mod signal; // GPS C/A code, coherent correlation, and acquisition
pub mod source_localization; // ToA/TDOA source localization from arrival times
mod sp3; // SP3-c / SP3-d parser + arbitrary-epoch interpolation
mod spp; // single-point positioning (least-squares PVT)
pub mod ssr; // SSR correction store and corrected broadcast ephemeris source
pub mod staleness; // product-staleness graceful degradation for time-varying products
pub mod static_positioning; // multi-epoch static position fusion
mod static_reference_station; // RINEX reference-station static solve
mod tropo; // Saastamoinen zenith + Niell (NMF) mapping troposphere
pub mod velocity; // receiver velocity / clock-drift least-squares solve

mod error;
pub mod frame;
pub mod frame_catalog;
mod id;

pub mod atmosphere;
pub mod combinations;
pub mod dgnss;
pub mod ephemeris;
pub mod estimation; // Phase-2 estimation substrate: named operation-order recipes
pub mod geodesic; // WGS84 geodesic direct and inverse solvers
pub mod geodetic_time_series; // robust station velocity, trajectory, steps, and fields
pub mod geofence; // geodesic geofence containment and uncertainty gates
pub mod geoid; // geoid undulation grid + bilinear interpolation (orthometric heights)
pub mod geometry;
pub mod geometry_quality;
pub mod ils; // integer least squares ambiguity-resolution kernels
pub mod inertial; // ECEF strapdown INS frames, mechanization, and IMU error model
pub mod integrity; // shared protection and covariance primitives
pub mod observation_qc; // RINEX observation completeness and signal rollups
pub mod qc_obs {
    //! RINEX observation quality-control rollups.
    pub use crate::observation_qc::*;
}
pub mod orbit;
pub mod orbit_determination;
pub mod orbit_scoring; // orbit source vs final SP3 by prediction horizon (RTN, SISRE)
pub mod positioning;
pub mod prediction_quality; // predicted orbit and clock vs truth in receiver terms (RTN, SISRE, grid)
pub mod prelude;
pub mod quality; // measurement weighting, RAIM, and FDE integrity checks
pub mod rinex;
pub mod rtk_filter; // sequential RTK baseline filter - serializable state ABI (kernel migration)
pub mod terrain;
pub mod terrain_horizon;
pub mod terrain_store;
pub mod tides;
pub mod tolerances;

pub mod fusion; // GNSS/INS error-state prediction and EKF correction over the inertial surface

pub use crate::astro::frames::{
    EarthOrientation, EarthOrientationProvider, PolarMotionSample,
    PolarMotionSeriesEarthOrientationProvider, TdbEarthOrientationProvider,
};
pub use crate::error_metrics::{
    error_ellipse_from_enu_m2, horizontal_radius_at, metrics_from_ecef_covariance_m2,
    metrics_from_enu_covariance_m2, metrics_from_kinematic_solution,
    metrics_from_position_covariance, spherical_radius_at, vertical_radius_at, ErrorEllipse,
    ErrorMetricsError, PercentileRadius, PositionErrorMetrics,
};
pub use crate::estimation::{
    alpha_beta_apply_measurement, alpha_beta_filter_step, alpha_beta_predict,
    alpha_beta_steady_state_gains, cfar_ca_false_alarm_probability, cfar_ca_multiplier_from_pfa,
    cfar_ca_pfa_from_multiplier, cfar_ca_threshold, ewma_update, ewma_update_power_of_two,
    kalman_cv_steady_state_gains, mad_spread, nis_expected_value, nis_gate_test,
    nis_gate_threshold, nis_statistic, normalized_innovation, rts_smooth, smooth_track_rts,
    AlphaBetaGains, AlphaBetaState, AlphaBetaStep, PrimitiveError, ScalarKalmanGains,
    SmoothedTrack, SmoothedTrackEpoch, TrackCoordinateFrame, TrackError, TrackFilter,
    TrackFilterConfig, TrackGatedUpdate, TrackInnovation, TrackPrediction, TrackRtsEpoch,
    TrackRtsHistory, TrackRtsHistoryBuilder, TrackState, TrackUpdate, MAD_GAUSSIAN_CONSISTENCY,
};
pub use crate::quality::{
    reliability_araim, reliability_design, wtest_noncentrality, wtest_noncentrality_components,
    ObservationReliability, RangeReliabilityRow, ReliabilityOptions, ReliabilityReport,
    ReliabilitySummary, WtestNoncentralityComponents,
};
pub use araim::ProtectionModel;
pub use error::{Error, Result};
pub use frame::{
    geodetic_to_itrf, itrf_to_geodetic, FrameValueError, ItrfPositionM, ItrfVelocityMS,
    Wgs84Geodetic,
};
pub use frame_catalog::{
    catalog, catalog_entry, plate_displacement, plate_motion_origin_rate_bias, plate_motion_poles,
    plate_rotation_pole, plate_velocity, plate_velocity_enu, propagate_position,
    propagate_position_on_plate, transform, transform_between_epochs, transform_from_epoch,
    FrameCatalogError, HelmertParameters, HelmertRates, HelmertTransform, OriginRateBias,
    PlateMotionModel, PlateRotationPole, PlateVelocityEnu, TectonicPlate, TerrestrialDisplacementM,
    TerrestrialFrame, TerrestrialPositionM, TerrestrialState, TerrestrialVelocityMPerYear,
    ITRF2014_PMM_POLES, ITRF2020_PMM_ORIGIN_RATE_BIAS, ITRF2020_PMM_POLES,
    TERRESTRIAL_FRAME_CATALOG,
};
pub use fusion::{
    loose_coupling_correction, smooth_fusion_rts, ukf_correct_closed_loop,
    validate_time_sync_gnss_order, validate_time_sync_imu_order, velocity_match_outage,
    velocity_match_outage_to_state, F64Bits, FusionFilterKind, FusionRtsEpoch, FusionRtsHistory,
    FusionRtsHistoryBuilder, FusionStateCodecError, FusionUpdate, GnssFixMeasurement,
    GnssFixStatus, GnssFixStatusWeighting, IggIiiMeasurementReweighting, InertialFilter,
    InertialFilterConfig, LooseCouplingConfig, NonHolonomicConstraintConfig,
    SerializableErrorStateLayout, SerializableFusionSnapshot, SerializableFusionState,
    SerializableGnssFixStatus, SerializableImuSample, SerializableImuSampleKind,
    SerializableInsFilterState, SerializableLooseMeasurement, SerializableNavState,
    SerializableRateEndpoint, SerializableSatelliteId, SerializableStationarityDetectorSample,
    SerializableStoredCheckpoint, SerializableStoredGnssMeasurement, SerializableStoredImuSample,
    SerializableTightCarrierPhaseObservation, SerializableTightFilterState,
    SerializableTightGnssEpoch, SerializableTightGnssObservation,
    SerializableTightRangeRateObservation, SerializableTimeSyncHistory,
    SerializableTimeSyncHistoryConfig, SmoothedFusionEpoch, SmoothedFusionTrajectory,
    StationarityDetectorSnapshotSample, StationaryDetectorConfig, StationaryUpdateConfig,
    TimeSyncHistoryConfig, TimeSyncHistoryStatus, TimeSyncUpdate, UkfUpdateOptions,
    UnscentedTransformOptions, VelocityMatchState, VelocityMatchedTrajectory,
    VelocityMatchingConfig, YangPredictionAdaptiveFactor, DEFAULT_TIME_SYNC_CHECKPOINT_CAPACITY,
    DEFAULT_TIME_SYNC_IMU_CAPACITY, FUSION_STATE_CODEC_VERSION,
};
pub use geodesic::{
    geodesic_direct, geodesic_direct_detailed, geodesic_inverse, geodesic_inverse_detailed,
    geodesic_polygon_area_perimeter, geodesic_polygon_area_perimeter_with,
    geodesic_polygon_with_holes_area_perimeter, geodesic_polygon_with_holes_area_perimeter_with,
    geodesic_polyline_length, GeodesicDirectResult, GeodesicEllipsoid, GeodesicError,
    GeodesicInverseResult, GeodesicPolygon, GeodesicPolygonOptions, GeodesicPolygonResult,
    GeodesicPolygonWithHolesResult,
};
pub use geofence::{
    containment, containment_probability, containment_probability_with_options, crossing,
    crossing_probability, crossing_probability_with_options, distance_to_boundary, CrossingEvent,
    CrossingKind, Fence, GeofenceError, GeofencePositionEstimate, PositionUncertainty,
    ProbabilityHysteresis, ProbabilityMethod, ProbabilityOptions, GEOFENCE_BOUNDARY_TOLERANCE_M,
    PLANAR_FAST_PATH_MAX_RADIUS_M,
};
pub use geoid::{
    coarse_ellipsoidal_height_m, coarse_geoid_undulation, coarse_geoid_undulations_deg,
    coarse_geoid_undulations_rad, coarse_orthometric_height_m, egm96_undulations_deg,
    egm96_undulations_rad, ellipsoidal_height_m, geoid_undulation, geoid_undulations_deg,
    geoid_undulations_rad, orthometric_height_m, Egm2008GridSpacing, Egm2008RasterWindow,
    GeoidError, GeoidGrid, GeoidGridSpec, GeoidInterpolation, GeoidLengthUnit, GeoidLookupError,
    GeoidReference, GeoidReferenceFrame, GridRegistration, GridRowOrder, ProjVgridshiftArithmetic,
    ProjVgridshiftError, VerticalDatum, NGS_BIN_NODATA, NGS_BIN_NODATA_NEG, PROJ_GTX_NODATA,
};
pub use id::{GnssSatelliteId, GnssSystem, ParseSatelliteIdError, SatelliteIdError};
pub use inertial::{
    gauss_markov_bias_decay, gauss_markov_bias_variance_increment, gravity_ecef_mps2,
    mechanize_ecef, normal_gravity_mps2, rodrigues_delta_dcm, simulate_imu_samples,
    simulate_imu_samples_from_increments, true_imu_increment_between, AttitudeQuaternion,
    ConingCorrection, CorrectedImuIncrement, ImuBias, ImuCalibration, ImuErrorModel, ImuGrade,
    ImuRateRandomWalk, ImuSample, ImuSampleKind, ImuSimulationOptions, ImuSimulationOutput,
    ImuSimulator, ImuSpec, InertialError, MechanizationConfig, NavState, SimulatedImuSequence,
    StrapdownMechanizer, DEFAULT_IMU_SIM_SEED, WGS84_NORMAL_GRAVITY_EQUATOR_MPS2,
    WGS84_NORMAL_GRAVITY_POLE_MPS2, WGS84_SOMIGLIANA_K,
};
pub use observables::{
    emission_media_batch_at_j2000_s, observable_media_corrections, predict_batch_with_media,
    predict_batch_with_media_parallel, predict_ranges_with_media, predict_with_media,
    AppliedMediaCorrections, EmissionMediaBatch, EmissionMediaBatchOptions, EmissionMediaStatus,
    MediaPredictOptions, MediaPredictedObservables, MediaRangePrediction,
    ObservableIonosphereCorrection, ObservableMediaOptions, ObservableTroposphereCorrection,
};
pub use positioning::{RejectedSat, RejectionReason};
pub use sbas_pl::{
    sbas_protection_levels, AirborneModel, DegradationParams, ProtectionGeometry, ProtectionRow,
    SbasErrorModel, SbasKMultipliers, SbasPlError, SbasProtection, SbasSisError,
};
pub use sidereal::{
    orbit_repeat_lag, periodicity_strength, periodicity_strength_with_sample_interval,
    repeat_period, sidereal_filter, solar_day_period, SiderealFilterError, SiderealFilterOptions,
    SiderealFilterOutput, SiderealTemplateMethod, SIDEREAL_DAY_NANOS, SIDEREAL_DAY_SECONDS,
};
