//! # sidereon
//!
//! A thin, ergonomic API over the [`sidereon_core`] engine. It does not model
//! anything itself: every function here delegates to a `sidereon_core` reference
//! entry point and re-exports its result structs, so the numerical behavior is
//! identical to calling the core directly. The value it adds is a small, human
//! surface:
//!
//! - [`load_sp3`] parses a precise SP3 ephemeris product,
//! - [`parse_antex`] / [`load_antex`] parse ANTEX antenna calibration products,
//! - [`parse_rinex_nav`] / [`load_rinex_nav`] parse RINEX broadcast navigation
//!   products into a queryable broadcast ephemeris store,
//! - [`parse_rinex_obs`] / [`load_rinex_obs`] parse RINEX observation products,
//! - [`lint_rinex_obs`] / [`lint_rinex_nav`] check RINEX observation/navigation
//!   text and [`repair_rinex_obs`] / [`repair_rinex_nav`] apply mechanical fixes,
//! - [`parse_rinex_clock`] / [`load_rinex_clock`] parse RINEX clock products,
//!   with lossy variants for best-effort recovery,
//! - [`decode_crinex`] / [`load_crinex`] expand Hatanaka-compressed
//!   observation files, and [`encode_crinex`] compacts plain RINEX OBS text,
//! - [`spp_inputs_from_rinex_obs`] assembles parsed RINEX observations into SPP
//!   solve inputs with a selectable [`GalileoIonosphereModel`], and
//!   [`solve_spp_from_rinex_obs`] solves the batch serially,
//! - [`solve_spp`] runs single-point positioning,
//! - [`araim`] exposes multi-hypothesis protection levels from supplied
//!   geometry and integrity support data,
//! - [`solve_velocity`] solves receiver ECEF velocity and clock drift from
//!   range-rate or Doppler observations,
//! - [`solve_rtk_float_with`] / [`solve_rtk_fixed_with`] solve static RTK
//!   baselines from typed configs,
//! - [`rtk_filter::RtklibRelpos`] processes static or kinematic RTK epochs,
//! - [`precise_positioning::ppp_filter_update`] updates a PPP state and its
//!   covariance from linearized measurements,
//! - [`solve_ppp_float_with`] / [`solve_ppp_fixed_with`] solve static PPP arcs
//!   from typed configs,
//! - [`solve_static`] solves multi-epoch static pseudorange batches with
//!   covariance and leave-one-out diagnostics,
//! - GNSS utility modules such as [`frequencies`], [`combinations`],
//!   [`quality`], [`carrier_phase`], [`signal`], [`velocity`],
//!   [`broadcast_comparison`], [`prediction_quality`], [`broadcast_fit`],
//!   [`constants`], [`navigation`], [`geometry`], [`data`], [`acquisition`],
//!   [`exact_cache`], [`dgnss`], [`constellation`], [`sat_metadata`],
//!   [`ppp_corrections`], [`rtk`], [`satellite_events`],
//!   [`staleness`], [`tides`], [`ils`], [`terrain`], and [`terrain_horizon`]
//!   expose the core helper surface,
//! - [`estimation`] exposes deterministic scalar estimation and detection
//!   primitives, covariance-weighted track filtering, and RTS smoothing,
//! - [`ntrip`] exposes the sans-I/O NTRIP request, handshake, stream, and GGA
//!   helpers, while [`scenario`] exposes deterministic synthetic-observable
//!   simulation and its typed truth ledger,
//! - [`astro`] exposes time/frame conversions, Sun/Moon positions, RF link
//!   budgets, solar beta angles, equinoctial element transforms, eclipse
//!   events, conjunction/covariance utilities, CDM/OMM/TDM parsing, TCA
//!   screening, orbit propagation, and the GNSS satellite attitude laws under
//!   [`astro::attitude::gnss`],
//! - [`eclipse_season`] finds the eclipse seasons of an orbit, the shadow
//!   crossing of each revolution, and the yaw-turn seasons of GNSS satellites,
//! - [`tle`], [`sgp4`], [`passes`], and [`tca`] remain root-level shortcuts for
//!   SGP4/TLE propagation, topocentric az/el/range over a ground station, and
//!   close-approach screening,
//! - [`orbit_determination`] exposes the precise-orbit and force-parameter
//!   fits with their estimator selection, options, and formal covariance,
//! - [`has`] exposes the Galileo HAS MT1 messages the [`ssr`] correction store
//!   ingests, [`gnss_almanac`] reads/writes SEM (`.al3`) and YUMA (`.alm`) GNSS
//!   almanacs with RTKLIB `alm2pos` evaluation, [`igs_erp`] parses IGS ERP
//!   version 2 files with IERS 2010 zonal-tide restoration and provider export,
//!   [`frame`] the ITRF/WGS84 value types and geocentric local basis,
//!   [`integrity`] the covariance-ellipse and gain-row primitives, and
//!   [`tolerances`] the named numerical thresholds of the GNSS kernels,
//! - one [`Error`] enum unifies product parsing/loading and every solve
//!   failure; [`CoreError`] and [`CoreResult`] name the engine's own error
//!   type and result alias, which lower-level entry points return.
//!
//! The input, result, and ephemeris types each function takes and returns are
//! re-exported from `sidereon_core` under [`antex`], [`rinex`], [`astro`],
//! [`ephemeris`], [`positioning`], [`observables`], and the curated
//! [`rtk_filter`] / [`precise_positioning`] facades, so a consumer imports the
//! ergonomic API types from this one crate. Lower-level RTK/PPP internals remain
//! available under [`raw`] with their native core errors.
//!
//! ```
//! // Malformed input surfaces a single error type.
//! let parsed = sidereon::load_sp3(b"not a valid sp3 file");
//! assert!(matches!(parsed, Err(sidereon::Error::Sp3(_))));
//! ```
//!
//! Lower-level helpers re-exported through modules such as [`rinex`] keep their
//! native core error type. Map them explicitly at wrapper boundaries; there is
//! intentionally no blanket conversion into [`Error`].
//!
//! ```compile_fail
//! fn decode_from_reexported_core() -> sidereon::Result<()> {
//!     sidereon::rinex::decode_crinex("not a CRINEX file\n")?;
//!     Ok(())
//! }
//! ```
//!
//! Low-level RTK and PPP core modules live behind the explicit [`raw`] escape
//! hatch, not the ergonomic facades.
//!
//! ```
//! let _ = sidereon::raw::rtk_filter::RtkFilterScratch::new();
//! ```
//!
//! Scratch-buffer RTK updates remain under [`raw::rtk_filter`].
//!
//! ```compile_fail
//! use sidereon::rtk_filter::{update_epoch_with_scratch, RtkFilterScratch};
//! ```
//!
//! PPP preparation and raw solver APIs are intentionally not part of the
//! ergonomic `sidereon::precise_positioning` facade.
//!
//! ```compile_fail
//! use sidereon::precise_positioning::{prepare_widelane_fixed_epochs, solve_float_epochs};
//! ```
//!
//! RTK config builders consume the config. Dropping the returned value must not
//! leave an unchanged copy available for solving.
//!
//! ```compile_fail
//! use sidereon::{
//!     rtk_filter::{FloatSolveOpts, MeasModel, StochasticModel},
//!     RtkFloatConfig,
//! };
//!
//! let epochs = Vec::new();
//! let ambiguity_ids = Vec::<String>::new();
//! let model = MeasModel {
//!     code_sigma_m: 0.3,
//!     phase_sigma_m: 0.003,
//!     sagnac: true,
//!     stochastic: StochasticModel::Rtklib,
//! };
//! let opts = FloatSolveOpts {
//!     position_tol_m: 1.0e-4,
//!     ambiguity_tol_m: 1.0e-4,
//!     max_iterations: 1,
//! };
//! let config = RtkFloatConfig::new(&epochs, [0.0; 3], &ambiguity_ids, &model, opts);
//! config.with_initial_baseline_m([1.0, 0.0, 0.0]);
//! let _ = sidereon::solve_rtk_float_with(config);
//! ```
//!
//! ```compile_fail
//! use std::collections::BTreeMap;
//!
//! use sidereon::{
//!     rtk_filter::{
//!         AmbiguityScale, AmbiguitySet, FixedSolveOpts, FloatSolveOpts, MeasModel,
//!         ResidualValidationOpts, StochasticModel, ValidatedFixedSolveOpts,
//!     },
//!     RtkFixedConfig,
//! };
//!
//! let epochs = Vec::new();
//! let ambiguity_ids = Vec::<String>::new();
//! let ambiguity_satellites = BTreeMap::new();
//! let wavelengths_m = BTreeMap::new();
//! let offsets_m = BTreeMap::new();
//! let float_only_systems = Vec::new();
//! let ambiguity_set = AmbiguitySet {
//!     ids: &ambiguity_ids,
//!     satellites: &ambiguity_satellites,
//!     scale: AmbiguityScale {
//!         wavelengths_m: &wavelengths_m,
//!         offsets_m: &offsets_m,
//!     },
//!     float_only_systems: &float_only_systems,
//! };
//! let model = MeasModel {
//!     code_sigma_m: 0.3,
//!     phase_sigma_m: 0.003,
//!     sagnac: true,
//!     stochastic: StochasticModel::Rtklib,
//! };
//! let opts = ValidatedFixedSolveOpts {
//!     float: FloatSolveOpts {
//!         position_tol_m: 1.0e-4,
//!         ambiguity_tol_m: 1.0e-4,
//!         max_iterations: 1,
//!     },
//!     fixed: FixedSolveOpts {
//!         position_tol_m: 1.0e-4,
//!         ambiguity_tol_m: 1.0e-4,
//!         max_iterations: 1,
//!         ratio_threshold: 3.0,
//!         partial_ambiguity_resolution: false,
//!         partial_min_ambiguities: 4,
//!     },
//!     residual: ResidualValidationOpts {
//!         threshold_sigma: None,
//!         max_exclusions: 0,
//!     },
//! };
//! let config = RtkFixedConfig::new(&epochs, [0.0; 3], ambiguity_set, &model, opts);
//! config.with_initial_baseline_m([1.0, 0.0, 0.0]);
//! let _ = sidereon::solve_rtk_fixed_with(config);
//! ```

use core::fmt;
use std::io::Read;
use std::path::Path;

mod compression;

/// The README's Rust examples, compiled as doctests from outside the crate.
/// Those not marked `no_run` also run.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;

const DEFAULT_PRODUCT_FILE_LIMITS: compression::GzipLimits =
    compression::GzipLimits::new(64 * 1024 * 1024, 500 * 1024 * 1024);

// Re-export core domain modules whose public helpers are intentionally part of
// the ergonomic crate surface.
pub use sidereon_core::astro::forces::{
    EarthRadiationPressure, SchwarzschildRelativity, SolarRadiationPressure,
    SolidEarthPoleTideGravity, SolidEarthTideGravity, SphericalHarmonicCoefficient,
    SphericalHarmonicGravity, SphericalHarmonicGravityConfig, ThirdBodyBodies, ThirdBodyGravity,
    TideSystem, ZonalCoefficients, ZonalDegrees, ZonalGravity, EGM96_DEGREE_ORDER_36,
    EGM96_EMBEDDED_MAX_DEGREE, EGM96_EMBEDDED_MAX_ORDER, EGM96_MU_KM3_S2,
    EGM96_REFERENCE_RADIUS_KM,
};
pub use sidereon_core::astro::frames::transforms::{
    gcrs_to_topocentric_compute, geodetic_from_ecef_proj, geodetic_to_itrs,
    itrs_to_geodetic_compute, itrs_to_topocentric, with_ut1_validity, FrameTransformError,
    GeodeticStationKm,
};
pub use sidereon_core::astro::frames::{
    EarthOrientation, EarthOrientationProvider, Iers2010EarthOrientationProvider,
    Iers2010EopSample, PolarMotionSample, PolarMotionSeriesEarthOrientationProvider,
    TdbEarthOrientationProvider,
};
pub use sidereon_core::astro::propagator::{ForceModelComponents, ForceModelKind};
/// Sans-IO IERS/NIST/USNO Earth-orientation and leap-second file parsers and
/// UT1/EOP validity policy.
pub use sidereon_core::astro::time::eop;
/// Deterministic scalar estimation and detection primitives, covariance-weighted
/// track filtering, and fixed-interval RTS smoothing.
///
/// This is the public [`sidereon_core::estimation`] module re-exported without
/// an additional facade layer, so its public submodules and native result and
/// error types remain available unchanged.
pub use sidereon_core::estimation;
pub use sidereon_core::exact_cache;
pub use sidereon_core::geometry_quality::{
    classify, GeometryQuality, GeometryQualityThresholds, ObservabilityTier,
};
pub use sidereon_core::positioning::{
    solve_spp_from_rinex_obs, spp_inputs_from_rinex_obs, spp_inputs_from_rtcm_msm,
    GalileoIonosphereModel, RinexSppAssemblySource, RinexSppBroadcastCorrections,
    RinexSppEpochInputs, RinexSppEpochSolution, RinexSppError, RinexSppOptions, RinexSppSource,
    RtcmSppEpochInputs,
};
pub use sidereon_core::quality::{
    reliability_araim, reliability_design, spp_robust_fde_driver, wtest_noncentrality,
    wtest_noncentrality_components, ObservationReliability, RangeReliabilityRow,
    ReliabilityOptions, ReliabilityReport, ReliabilitySummary, WtestNoncentralityComponents,
};
pub use sidereon_core::static_positioning::{
    solve_static, StaticClockBias, StaticCovariance, StaticEpoch, StaticEpochInfluence,
    StaticInfluenceStatus, StaticResidual, StaticSatelliteBatchInfluence, StaticSatelliteInfluence,
    StaticSolution, StaticSolutionMetadata, StaticSolveError, StaticSolveOptions,
};
pub use sidereon_core::DEFAULT_PARALLEL;
pub use sidereon_core::{
    acquisition, antex, araim, astro, atmosphere, bias, broadcast_comparison, broadcast_fit,
    carrier_phase, clock_stability, combinations, constants, constellation, data, dgnss, dop,
    ephemeris, frame_catalog, frequencies, fusion, geodesic, geodetic_time_series, geofence,
    geometry, geometry_quality, ils, inertial, navigation, nmea, observables, orbit, orbit_scoring,
    positioning, ppp_corrections, prediction_quality, qc_obs, quality, rinex, rtcm, rtk,
    sat_metadata, satellite_events, sbas, sbas_pl, sidereal, signal, source_localization, ssr,
    staleness, static_positioning, terrain, terrain_horizon, terrain_store, tides, velocity,
};

/// Sans-I/O NTRIP request, handshake, stream, sourcetable, and GGA APIs.
///
/// The facade exposes [`ntrip::NtripClientMachine`], request/configuration
/// types, sourcetable and chunk decoders, and [`ntrip::format_gga`] without
/// taking ownership of HTTP, sockets, DNS, TLS, clocks, retries, or storage.
pub use sidereon_core::ntrip;

/// Deterministic synthetic GNSS scenario generation and its typed truth ledger.
///
/// The facade exposes [`scenario::simulate_scenario`] and its source/media
/// variants, synthetic observables, declared external sources, optional media,
/// and per-observation ground-truth terms.
pub use sidereon_core::scenario;

/// Precise-orbit and force-parameter fits.
///
/// This is the public [`sidereon_core::orbit_determination`] module. The
/// [`ephemeris`] module re-exports its state-only and force-parameter entry
/// points and their options; this module adds
/// [`orbit_determination::OrbitFitEstimator`] for
/// [`orbit_determination::OrbitFitOptions::estimator`],
/// [`orbit_determination::OrbitParameterEstimator`] and
/// [`orbit_determination::NormalizedQrOptions`] for
/// [`orbit_determination::OrbitParameterFitOptions::estimator`], and the
/// `fit_*_with_formal_covariance` entry points with
/// [`orbit_determination::FormalOrbitParameterFit`] and
/// [`orbit_determination::FormalOrbitParameterCovariance`]. The trust-region
/// stopping tolerances and linear solver an
/// [`orbit_determination::OrbitFitOptions`] carries are
/// [`astro::math::least_squares::SolveOptions`] and
/// [`astro::math::least_squares::TrustRegionSolve`].
pub use sidereon_core::orbit_determination;

/// Galileo HAS MT1 message types, decode and encode.
///
/// [`ssr::SsrCorrectionStore::ingest_has_mt1`] takes a
/// [`has::HasMt1Message`]; this module carries that message, its blocks, the
/// invalid-value sentinels, and the reference-epoch and validity-interval
/// helpers.
pub use sidereon_core::has;

/// ITRF and WGS84 value types, their conversions, and the geocentric local
/// basis ([`frame::geocentric_up`], [`frame::geocentric_east`],
/// [`frame::geocentric_neu_basis`]).
pub use sidereon_core::frame;

/// Covariance-ellipse and gain-row primitives shared by the protection-level
/// and position-error modules ([`araim`], [`dop`], [`sbas_pl`]).
pub use sidereon_core::integrity;

/// Named numerical thresholds of the GNSS modeling kernels.
pub use sidereon_core::tolerances;

/// Sans-I/O SEM (`.al3`) and YUMA (`.alm`) GNSS almanac parsing, writing,
/// 1024-week rollover resolution, health decoding, and RTKLIB `alm2pos`
/// evaluation.
///
/// ```
/// use sidereon::gnss_almanac::resolve_week_rollover;
///
/// assert_eq!(resolve_week_rollover(402, 2450, 1024), 2450);
/// ```
pub use sidereon_core::gnss_almanac;

/// Sans-I/O IGS Earth Rotation Parameter (ERP, version 2) parsing, IERS
/// Conventions (2010) Chapter 8 zonal-tide restoration, RTKLIB-compatible
/// evaluation, and Earth-orientation provider conversion.
///
/// ```
/// use sidereon::igs_erp::zonal_tide_ut1s_correction;
///
/// let corr = zonal_tide_ut1s_correction(0.07995893223819302).unwrap();
/// assert!((corr.dut1_s - 7.983287678576557e-2).abs() < 1e-15);
/// ```
pub use sidereon_core::igs_erp;

/// The engine's own error type.
///
/// Lower-level entry points re-exported through modules such as [`rinex`],
/// [`ssr`] and [`has`] return it, [`ephemeris::EphemerisSource`] methods carry
/// it, and [`Error::Sp3`], [`Error::RinexObs`], [`Error::Ssr`] and
/// [`Error::Crinex`] wrap it.
pub use sidereon_core::Error as CoreError;

/// Result alias of the engine's lower-level entry points, with [`CoreError`]
/// as the error type.
pub use sidereon_core::Result as CoreResult;
pub use sidereon_core::{
    catalog, catalog_entry, plate_displacement, plate_motion_origin_rate_bias, plate_motion_poles,
    plate_rotation_pole, plate_velocity, plate_velocity_enu, propagate_position,
    propagate_position_on_plate, transform, transform_between_epochs, transform_from_epoch,
    FrameCatalogError, HelmertParameters, HelmertRates, HelmertTransform, OriginRateBias,
    PlateMotionModel, PlateRotationPole, PlateVelocityEnu, TectonicPlate, TerrestrialDisplacementM,
    TerrestrialFrame, TerrestrialPositionM, TerrestrialState, TerrestrialVelocityMPerYear,
    ITRF2014_PMM_POLES, ITRF2020_PMM_ORIGIN_RATE_BIAS, ITRF2020_PMM_POLES,
    TERRESTRIAL_FRAME_CATALOG,
};
pub use sidereon_core::{
    containment, containment_probability, containment_probability_with_options, crossing,
    crossing_probability, crossing_probability_with_options, distance_to_boundary, CrossingEvent,
    CrossingKind, Fence, GeofenceError, GeofencePositionEstimate, PositionUncertainty,
    ProbabilityHysteresis, ProbabilityMethod, ProbabilityOptions, GEOFENCE_BOUNDARY_TOLERANCE_M,
    PLANAR_FAST_PATH_MAX_RADIUS_M,
};
pub use sidereon_core::{
    emission_media_batch_at_j2000_s, observable_media_corrections, predict_batch_with_media,
    predict_batch_with_media_parallel, predict_ranges_with_media, predict_with_media,
    AppliedMediaCorrections, EmissionMediaBatch, EmissionMediaBatchOptions, EmissionMediaStatus,
    MediaPredictOptions, MediaPredictedObservables, MediaRangePrediction,
    ObservableIonosphereCorrection, ObservableMediaOptions, ObservableTroposphereCorrection,
};
pub use sidereon_core::{
    error_ellipse_from_enu_m2, horizontal_radius_at, metrics_from_ecef_covariance_m2,
    metrics_from_enu_covariance_m2, metrics_from_kinematic_solution,
    metrics_from_position_covariance, spherical_radius_at, vertical_radius_at, ErrorEllipse,
    ErrorMetricsError, PercentileRadius, PositionErrorMetrics,
};
pub use sidereon_core::{
    gauss_markov_bias_decay, gauss_markov_bias_variance_increment, gravity_ecef_mps2,
    mechanize_ecef, normal_gravity_mps2, rodrigues_delta_dcm, simulate_imu_samples,
    simulate_imu_samples_from_increments, true_imu_increment_between, AttitudeQuaternion,
    ConingCorrection, CorrectedImuIncrement, ImuBias, ImuCalibration, ImuErrorModel, ImuGrade,
    ImuRateRandomWalk, ImuSample, ImuSampleKind, ImuSimulationOptions, ImuSimulationOutput,
    ImuSimulator, ImuSpec, InertialError, MechanizationConfig, NavState, SimulatedImuSequence,
    StrapdownMechanizer, DEFAULT_IMU_SIM_SEED, WGS84_NORMAL_GRAVITY_EQUATOR_MPS2,
    WGS84_NORMAL_GRAVITY_POLE_MPS2, WGS84_SOMIGLIANA_K,
};
pub use sidereon_core::{
    geodesic_direct, geodesic_direct_detailed, geodesic_inverse, geodesic_inverse_detailed,
    geodesic_polygon_area_perimeter, geodesic_polygon_area_perimeter_with,
    geodesic_polygon_with_holes_area_perimeter, geodesic_polygon_with_holes_area_perimeter_with,
    geodesic_polyline_length, geodetic_to_itrf, itrf_to_geodetic, FrameValueError,
    GeodesicDirectResult, GeodesicEllipsoid, GeodesicError, GeodesicInverseResult, GeodesicPolygon,
    GeodesicPolygonOptions, GeodesicPolygonResult, GeodesicPolygonWithHolesResult, GnssSatelliteId,
    GnssSystem, ItrfPositionM, ItrfVelocityMS, ProtectionModel, SatelliteIdError, Wgs84Geodetic,
};
pub use sidereon_core::{
    orbit_repeat_lag, periodicity_strength, periodicity_strength_with_sample_interval,
    repeat_period, sidereal_filter, solar_day_period, SiderealFilterError, SiderealFilterOptions,
    SiderealFilterOutput, SiderealTemplateMethod, SIDEREAL_DAY_NANOS, SIDEREAL_DAY_SECONDS,
};
pub use sidereon_core::{
    sbas_protection_levels, AirborneModel, DegradationParams, ProtectionGeometry, ProtectionRow,
    SbasErrorModel, SbasKMultipliers, SbasPlError, SbasProtection, SbasSisError,
};
pub use sidereon_core::{
    ukf_correct_closed_loop, F64Bits, FusionFilterKind, FusionStateCodecError,
    SerializableErrorStateLayout, SerializableFusionSnapshot, SerializableFusionState,
    SerializableImuSample, SerializableImuSampleKind, SerializableInsFilterState,
    SerializableLooseMeasurement, SerializableNavState, SerializableRateEndpoint,
    SerializableSatelliteId, SerializableStoredCheckpoint, SerializableStoredGnssMeasurement,
    SerializableStoredImuSample, SerializableTightCarrierPhaseObservation,
    SerializableTightFilterState, SerializableTightGnssEpoch, SerializableTightGnssObservation,
    SerializableTightRangeRateObservation, SerializableTimeSyncHistory,
    SerializableTimeSyncHistoryConfig, UkfUpdateOptions, UnscentedTransformOptions,
    FUSION_STATE_CODEC_VERSION,
};
pub use sidereon_core::{RejectedSat, RejectionReason};

/// RTK baseline solvers, the epoch-by-epoch [`rtk_filter::RtklibRelpos`] filter, and
/// their input, result, option, status, and error types.
pub mod rtk_filter {
    pub use sidereon_core::rtk_filter::{
        fix_wide_lane_rtk_arc, prepare_ionosphere_free_rtk_arc, rtklib_satellite_number,
        rtklib_satellite_system, solve_moving_baseline, solve_moving_baseline_epoch, solve_rtk_arc,
        solve_static_rtk_arc, solve_wide_lane_fixed_rtk_arc, AmbiguityScale, AmbiguitySearch,
        AmbiguitySet, CycleSlipOptions, CycleSlipPolicy, CycleSlipSplitArc, Epoch,
        FixedBaselineSolution, FixedSolveError, FixedSolveOpts, FloatBaselineSolution,
        FloatResidual, FloatSolveError, FloatSolveOpts, FloatSolveStatus, FullSetIntegerSummary,
        IntegerSearchMeta, IntegerStatus, IonosphereFreeBaselineError, MeasModel,
        MovingBaselineEpoch, MovingBaselineEpochSolution, MovingBaselineError, MovingBaselineOpts,
        MovingBaselineSequenceError, MovingBaselineStatus, PartialSearchMeta,
        ReceiverAntennaCalibration, ReceiverAntennaCorrections, ReceiverAntennaError,
        RelposAmbiguityMode, RelposEpoch, RelposError, RelposGlonassAmbiguityMode, RelposMode,
        RelposObservation, RelposOptions, RelposReceiver, RelposRoverFix, RelposStatus,
        ResidualComponentKind, ResidualValidationMeta, ResidualValidationOpts,
        ResidualValidationOutlier, RtkArcConfig, RtkArcEpoch, RtkArcEpochSolution, RtkArcError,
        RtkArcObservation, RtkArcPreprocessing, RtkArcSolution, RtkDualCycleSlipConfig,
        RtkDualFrequencyArcEpoch, RtkDualFrequencyObservation,
        RtkDualFrequencySatelliteObservation, RtkIonosphereFreeArcConfig,
        RtkIonosphereFreeArcError, RtkIonosphereFreeArcSolution, RtkStaticArcConfig,
        RtkStaticArcError, RtkStaticArcSolution, RtkWideLaneArcConfig, RtkWideLaneArcError,
        RtkWideLaneArcSolution, RtkWideLaneFixedArcConfig, RtkWideLaneFixedArcError,
        RtkWideLaneFixedArcIntegerMethod, RtkWideLaneFixedArcMetadata, RtkWideLaneFixedArcSolution,
        RtkWideLaneFixedArcSolveConfig, RtkWideLaneFixedSequentialArcSolution,
        RtkWideLaneFixedStaticArcSolution, RtklibRelpos, SatMeas, StochasticModel,
        ValidatedFixedBaselineSolution, ValidatedFixedSolveError, ValidatedFixedSolveOpts,
        WideLaneError, WideLaneOptions, RTKLIB_MAXSAT,
    };
}

/// Geoid undulation lookup and orthometric-height conversion: the
/// [`sidereon_core::geoid`] surface re-exported on the ergonomic crate.
pub mod geoid {
    pub use sidereon_core::geoid::{
        coarse_ellipsoidal_height_m, coarse_geoid_undulation, coarse_geoid_undulations_deg,
        coarse_geoid_undulations_rad, coarse_orthometric_height_m, egm96_ellipsoidal_height_m,
        egm96_grid, egm96_orthometric_height_m, egm96_undulation, egm96_undulations_deg,
        egm96_undulations_rad, ellipsoidal_height_m, geoid_undulation, geoid_undulations_deg,
        geoid_undulations_rad, orthometric_height_m, Egm2008GridSpacing, Egm2008RasterWindow,
        GeoidError, GeoidGrid, GeoidGridSpec, GeoidInterpolation, GeoidLengthUnit,
        GeoidLookupError, GeoidReference, GeoidReferenceFrame, GridRegistration, GridRowOrder,
        ProjVgridshiftArithmetic, ProjVgridshiftError, VerticalDatum, NGS_BIN_NODATA,
        NGS_BIN_NODATA_NEG, PROJ_GTX_NODATA,
    };
}

/// Astronomical almanac events re-exported from the core crate.
pub mod almanac {
    pub use sidereon_core::astro::almanac::{
        geocentric_ecliptic, lunar_solar_eclipses, lunar_solar_eclipses_jd, meridian_transits,
        meridian_transits_with_validity, moon_phase_deg, moon_phase_deg_jd, moon_phases,
        moon_phases_jd, planetary_events, seasons, seasons_jd, AlmanacError, AlmanacTimeScale,
        CulminationEvent, CulminationKind, EclipseEvent, EclipseEventJd, EclipseKind,
        EclipticLonLat, EphemerisSource, MoonPhaseEvent, MoonPhaseEventJd, MoonPhaseKind, Planet,
        PlanetaryEvent, PlanetaryEventKind, SeasonEvent, SeasonEventJd, SeasonKind, TransitBody,
        DEFAULT_STEP_SECONDS, DEFAULT_TIME_TOLERANCE_SECONDS, DEFAULT_TRANSIT_STEP_SECONDS,
    };
}

/// Eclipse seasons of an Earth orbit, the shadow crossing of each revolution,
/// and the yaw-turn seasons of GNSS satellites, re-exported from the core
/// crate.
pub mod eclipse_season {
    pub use sidereon_core::astro::events::season::{
        constellation_seasons_parallel, constellation_seasons_serial, eclipse_seasons,
        gnss_turn_limits, gnss_turn_seasons, season_geometry, yaw_rate_beta_limit_rad, BetaLimit,
        EclipseSeason, EclipseSeasonLimit, GnssTurnLimits, GnssTurnSeasons, SatelliteSeasons,
        SeasonError, SeasonGeometry, SeasonOptions, SeasonSpan, ShadowPass, TurnLimit,
        YawTurnSeason,
    };
}

/// PPP arc solvers, the [`precise_positioning::ppp_filter_update`] measurement update, and
/// their input, result, option, status, and error types.
pub mod precise_positioning {
    pub use sidereon_core::precise_positioning::{
        ppp_filter_update, solve_ppp_auto_init_fixed, solve_ppp_auto_init_fixed_with_strategy,
        solve_ppp_auto_init_float, solve_ppp_auto_init_float_with_strategy, AmbiguitySearch,
        FixedAmbiguityOptions, FixedIntegerMetadata, FixedSolution, FixedSolveConfig,
        FixedSolveError, FloatEpoch, FloatObservation, FloatObservationSignals, FloatResidual,
        FloatSolution, FloatSolveConfig, FloatSolveError, FloatSolveOptions, FloatState,
        FloatStatus, IntegerStatus, MeasurementWeights, MissingCorrection, NoEphemerisReason,
        PcvSample, PositionCovariance, PppAutoInitError, PppAutoInitOptions, PppAutoInitStrategy,
        PppCorrectionLookup, PppFilterError, PppInitialGuess, RangeCorrections,
        ReceiverAntennaFrequency, ReceiverAntennaOptions, SatelliteClockCorrections,
        TemporalCorrelationSummary, TroposphereOptions,
    };
}

/// Explicit escape hatch to the lower-level core RTK/PPP modules.
///
/// Items here keep their native `sidereon_core` error types and are outside the
/// one-error ergonomic wrapper surface.
pub mod raw {
    pub use sidereon_core::{precise_positioning, rtk_filter};
}

// Root-level propagation shortcuts retained for compatibility. The complete
// astrodynamics module tree is available as `sidereon::astro`.
pub use sidereon_core::astro::anomaly::{
    eccentric_to_mean, eccentric_to_true, mean_to_eccentric, mean_to_true, propagate_kepler,
    solve_kepler, true_to_eccentric, true_to_mean, AnomalyError, KeplerSolution,
};
pub use sidereon_core::astro::bodies::{
    find_moon_elevation_crossings, find_moon_elevation_crossings_with_validity, find_moon_transits,
    find_moon_transits_with_validity, find_sun_elevation_crossings,
    find_sun_elevation_crossings_with_validity, moon_az_el, moon_az_el_with_validity,
    moon_elevation_deg, moon_elevation_deg_with_validity, moon_illumination,
    moon_illumination_with_validity, observe, observe_spk_body, observe_spk_body_with_validity,
    observe_with_validity, sun_az_el, sun_az_el_with_validity, sun_elevation_deg,
    sun_elevation_deg_with_validity, BodyAzEl, BodyObservationError, Ecliptic, Equatorial,
    Horizontal, MoonElevationCrossing, MoonElevationCrossingKind, MoonElevationOptions,
    MoonIllumination, MoonTransit, MoonTransitKind, Observation, ObserveOptions, Refraction,
    SunElevationCrossing, SunElevationCrossingKind, SunElevationOptions, Target,
    SUN_MOON_SCAN_STEP_SECONDS,
};
pub use sidereon_core::astro::doppler::{
    doppler_shift, range_rate_and_ratio, DopplerError, DopplerShift,
};
pub use sidereon_core::astro::passes::{
    ground_track, ground_track_batch_parallel, ground_track_batch_parallel_with_validity,
    ground_track_batch_serial, ground_track_batch_serial_with_validity, ground_track_with_validity,
    look_angle, look_angle_arc, look_angle_arc_at_instants,
    look_angle_arc_at_instants_with_validity, look_angle_arc_with_validity, look_angle_at_instant,
    look_angle_at_instant_with_validity, look_angle_batch_at_instants_parallel,
    look_angle_batch_at_instants_parallel_with_validity, look_angle_batch_at_instants_serial,
    look_angle_batch_at_instants_serial_with_validity, look_angle_batch_parallel,
    look_angle_batch_parallel_with_validity, look_angle_batch_serial,
    look_angle_batch_serial_with_validity, look_angle_with_validity, pass_instant_to_utc_epoch,
    ExactSatellitePass, GroundStation, LookAngle, LookAngleError, PassError, PassPredictionOptions,
    PredictedPass, UtcInstant, VisibleSatellite,
};
pub mod covariance {
    pub use sidereon_core::astro::covariance::{
        covariance6_km_to_m, covariance6_m_to_km, eci_to_rtn_covariance6,
        interpolate_covariance_psd, rtn_to_eci, rtn_to_eci_covariance6, rtn_to_eci_rotation,
        symmetric, Covariance6, Covariance6Error, Mat6, RtnFrameError,
    };
}
pub use sidereon_core::astro::forces::{
    DragForce, SourcedDragForce, SpaceWeather, SpaceWeatherSource,
};
pub use sidereon_core::astro::frames::transforms::{
    gcrs_to_teme_compute, gcrs_to_true_of_date_matrix,
};
pub use sidereon_core::astro::sgp4::{DecayLatch, DecayLatchedError, Loss, XScale};
pub use sidereon_core::astro::space_weather::{
    ApHistorySample, ObservationClass, SpaceWeatherPolicy, SpaceWeatherSample, SpaceWeatherTable,
};
pub use sidereon_core::astro::time::{DegradeReason, ExactEpoch, Validated, ValidityMode};
pub use sidereon_core::astro::{
    omm, passes, propagator, sgp4, space_weather, state, tca, tdm, tle,
};
pub use sidereon_core::ephemeris::{
    assess_continuity, check_continuity, fit_precise_ephemeris_state_sample_orbit,
    fit_precise_ephemeris_state_sample_orbits, precise_interpolant_store_checksum64,
    sp3_ecef_state_to_eci, untested_continuity_samples, ContinuityAssessment, ContinuityCheck,
    ContinuityDefect, ContinuityOptionRejection, ContinuityOptions, ContinuityOptionsError,
    ContinuityReport, EpochWindow, MmapPreciseEphemerisInterpolant, OrbitClass, OrbitLimits,
    OrbitResidualTolerance, OrientedPreciseEphemerisStateSample, PreciseEphemerisInterpolant,
    PreciseEphemerisStateSample, PreciseInterpolantStoreError, PreciseStoreEpochError,
    PreciseStoreRecord, SpeedBound, StencilExtent, UntestedContinuitySample, UntestedSampleReason,
    UnusableSampleReason, WindowContinuityDecision, WindowContinuityVerdict,
};

/// Root-level shortcut for satellite-relative frames and CW propagation.
///
/// ```
/// use sidereon::astro::state::CartesianState;
/// use sidereon::relative;
///
/// let chief = CartesianState::new(0.0, [7000.0, 0.0, 0.0], [0.0, 7.546049108166282, 0.0]);
/// let deputy = CartesianState::new(
///     0.0,
///     [7001.0, 0.2, 0.1],
///     [0.001, 7.546549108166282, 0.0002],
/// );
///
/// let rel = relative::relative_state(&chief, &deputy).unwrap();
/// let rebuilt = relative::absolute_from_relative(&chief, &rel).unwrap();
///
/// assert!((rebuilt.position_km - deputy.position_km).norm() < 1.0e-9);
/// assert!((rebuilt.velocity_km_s - deputy.velocity_km_s).norm() < 1.0e-12);
/// ```
pub use sidereon_core::astro::relative;

/// Non-Earth body-fixed frames, IAU WGCCRE 2015 orientation models, binary PCK
/// kernels, lunar PA/ME frames, and planetary/lunar surface observers.
pub use sidereon_core::astro::body_frames;

/// Parameter-covariance primitives from the core least-squares substrate.
///
/// [`covariance_from_jacobian`](sidereon_core::astro::math::least_squares::covariance_from_jacobian)
/// is the binding-facing entry point: it forms the fitted covariance straight
/// from a design (Jacobian) matrix and the post-fit cost, with no report and no
/// fabricated residual / parameter vectors.
/// [`least_squares::covariance_from_report`] keeps the converged-report path and
/// [`least_squares::normal_covariance`] the explicit-scale path.
pub mod least_squares {
    pub use sidereon_core::astro::math::least_squares::{
        covariance_from_jacobian, covariance_from_report, lsq_linear_bvls, nnls, nnls_with_options,
        normal_covariance, solve_dense_qp, BvlsOptions, BvlsResult, BvlsStatus, LeastSquaresStart,
        LinearLeastSquaresError, NnlsOptions, NnlsResult, QpConstraint, QpError, QpOptions,
        QpResult, QpStatus,
    };
}

/// RINEX observation/navigation lint and mechanical repair types.
pub mod rinex_qc {
    pub use sidereon_core::rinex::qc::{
        AppliedEdit, Finding, FindingRef, HeaderEditError, LintReport, NavRepair, ObsHeaderEdit,
        ObsRepair, RepairAction, RepairOptions, Severity,
    };
}

use sidereon_core::antex::{Antex, AntexError};
use sidereon_core::bias::{
    BiasError, BiasReadPolicy, BiasSet, CodeDcbOptions, Parsed as BiasParsed,
};
use sidereon_core::ephemeris::{BroadcastEphemeris, Sp3};
use sidereon_core::observables::ObservableEphemerisSource;
use sidereon_core::positioning::{
    EphemerisSource, ReceiverSolution, SolveInputs, SolvePolicy, SolvePolicyError,
};
use sidereon_core::precise_positioning::{
    FixedSolution, FixedSolveConfig, FixedSolveError as PppFixedSolveError, FloatEpoch,
    FloatSolution, FloatSolveConfig, FloatSolveError as PppFloatSolveError, FloatState,
};
use sidereon_core::rinex::clock::{RinexClock, RinexClockError};
use sidereon_core::rinex::nav::NavParseError;
use sidereon_core::rinex::observations::ObservationFile;
use sidereon_core::rinex::qc::{LintReport, NavRepair, ObsRepair, RepairOptions};
use sidereon_core::rtk_filter::{
    AmbiguitySet, Epoch, FloatBaselineSolution, FloatSolveError as RtkFloatSolveError,
    FloatSolveOpts, MeasModel, ReceiverAntennaCorrections, ValidatedFixedBaselineSolution,
    ValidatedFixedSolveError, ValidatedFixedSolveOpts,
};
use sidereon_core::velocity::{
    VelocityError, VelocityObservation, VelocitySolution, VelocitySolveOptions,
};

/// The one error type for the ergonomic API.
///
/// Each variant wraps the error of the `sidereon_core` reference entry point the
/// corresponding function delegates to. The SP3 variant wraps the core's own
/// [`sidereon_core::Error`] (which carries a human-readable parse message); the
/// solve variants wrap their technique-specific error verbatim so no diagnostic
/// detail is lost.
#[derive(Debug)]
pub enum Error {
    /// [`load_sp3`] failed to parse the SP3 product.
    Sp3(sidereon_core::Error),
    /// [`parse_antex`] or [`load_antex`] failed to parse the ANTEX product.
    Antex(AntexError),
    /// [`parse_rinex_nav`] or [`load_rinex_nav`] failed to parse the NAV product.
    RinexNav(NavParseError),
    /// [`parse_rinex_obs`] or [`load_rinex_obs`] failed to parse the OBS product.
    RinexObs(sidereon_core::Error),
    /// [`parse_rinex_clock`] or [`load_rinex_clock`] failed to parse the clock product.
    RinexClock(RinexClockError),
    /// Bias-SINEX or CODE DCB parsing failed.
    Bias(BiasError),
    /// SSR decode or correction-store ingest failed.
    Ssr(sidereon_core::Error),
    /// [`decode_crinex`] or [`load_crinex`] failed to decode the CRINEX product.
    Crinex(sidereon_core::Error),
    /// A product file could not be read.
    Io(std::io::Error),
    /// [`solve_spp`] failed.
    Spp(SolvePolicyError),
    /// [`solve_velocity`] failed.
    Velocity(VelocityError),
    /// [`solve_rtk_float`] failed.
    RtkFloat(RtkFloatSolveError),
    /// [`solve_rtk_fixed`] failed.
    RtkFixed(ValidatedFixedSolveError),
    /// [`solve_ppp_float`] failed.
    PppFloat(PppFloatSolveError),
    /// [`solve_ppp_fixed`] failed.
    PppFixed(PppFixedSolveError),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Sp3(e) => write!(f, "SP3 parse failed: {e}"),
            Error::Antex(e) => write!(f, "ANTEX parse failed: {e}"),
            Error::RinexNav(e) => write!(f, "RINEX NAV parse failed: {e}"),
            Error::RinexObs(e) => write!(f, "RINEX OBS parse failed: {e}"),
            Error::RinexClock(e) => write!(f, "RINEX clock parse failed: {e}"),
            Error::Bias(e) => write!(f, "bias product parse failed: {e}"),
            Error::Ssr(e) => write!(f, "SSR ingest failed: {e}"),
            Error::Crinex(e) => write!(f, "CRINEX decode failed: {e}"),
            Error::Io(e) => write!(f, "product file read failed: {e}"),
            Error::Spp(e) => write!(f, "{e}"),
            Error::Velocity(e) => write!(f, "velocity solve failed: {e}"),
            Error::RtkFloat(e) => write!(f, "{e}"),
            Error::RtkFixed(e) => write!(f, "{e}"),
            Error::PppFloat(e) => write!(f, "PPP float solve failed: {e}"),
            Error::PppFixed(e) => write!(f, "PPP fixed solve failed: {e}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Sp3(e) => Some(e),
            Error::Antex(e) => Some(e),
            Error::RinexNav(e) => Some(e),
            Error::RinexObs(e) => Some(e),
            Error::RinexClock(e) => Some(e),
            Error::Bias(e) => Some(e),
            Error::Ssr(e) => Some(e),
            Error::Crinex(e) => Some(e),
            Error::Io(e) => Some(e),
            Error::Spp(e) => Some(e),
            Error::Velocity(e) => Some(e),
            Error::RtkFloat(e) => Some(e),
            Error::RtkFixed(e) => Some(e),
            Error::PppFloat(e) => Some(e),
            Error::PppFixed(e) => Some(e),
        }
    }
}

impl From<AntexError> for Error {
    fn from(e: AntexError) -> Self {
        Error::Antex(e)
    }
}

impl From<NavParseError> for Error {
    fn from(e: NavParseError) -> Self {
        Error::RinexNav(e)
    }
}

impl From<RinexClockError> for Error {
    fn from(e: RinexClockError) -> Self {
        Error::RinexClock(e)
    }
}

impl From<BiasError> for Error {
    fn from(e: BiasError) -> Self {
        Error::Bias(e)
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

impl From<SolvePolicyError> for Error {
    fn from(e: SolvePolicyError) -> Self {
        Error::Spp(e)
    }
}

impl From<VelocityError> for Error {
    fn from(e: VelocityError) -> Self {
        Error::Velocity(e)
    }
}

impl From<RtkFloatSolveError> for Error {
    fn from(e: RtkFloatSolveError) -> Self {
        Error::RtkFloat(e)
    }
}

impl From<ValidatedFixedSolveError> for Error {
    fn from(e: ValidatedFixedSolveError) -> Self {
        Error::RtkFixed(e)
    }
}

impl From<PppFloatSolveError> for Error {
    fn from(e: PppFloatSolveError) -> Self {
        Error::PppFloat(e)
    }
}

impl From<PppFixedSolveError> for Error {
    fn from(e: PppFixedSolveError) -> Self {
        Error::PppFixed(e)
    }
}

/// Result alias for the ergonomic API.
pub type Result<T> = core::result::Result<T, Error>;

/// Typed input bundle for a static multi-epoch float RTK baseline solve.
///
/// Coordinates are Earth-fixed ECEF/ITRF metres. `base_ecef_m` is the known base
/// receiver position, and `initial_baseline_m` is the rover-minus-base baseline
/// seed `[dx, dy, dz]` in metres. Epoch observations are already-normalized core
/// RTK epochs: code and carrier-phase observables are metres, satellite
/// positions are ECEF metres, and each ambiguity id must align with the double
/// differences built from `epochs`.
#[derive(Clone)]
pub struct RtkFloatConfig<'a> {
    /// Normalized double-difference epochs for the static RTK arc.
    pub epochs: &'a [Epoch],
    /// Known base-station ECEF/ITRF position, metres.
    pub base_ecef_m: [f64; 3],
    /// Ordered float ambiguity state ids, one per non-reference ambiguity.
    pub ambiguity_ids: &'a [String],
    /// Rover-minus-base ECEF/ITRF baseline seed, metres.
    pub initial_baseline_m: [f64; 3],
    /// Code/phase sigmas, stochastic model, and Sagnac switch.
    pub model: &'a MeasModel,
    /// Iteration and convergence controls, in metres and iterations.
    pub options: FloatSolveOpts,
    /// Receiver antenna PCO/PCV corrections; `None` means no receiver correction.
    pub receiver_antenna_corrections: Option<&'a ReceiverAntennaCorrections>,
}

impl<'a> RtkFloatConfig<'a> {
    /// Build a float RTK config with a zero rover-minus-base initial baseline
    /// and no receiver antenna correction.
    #[must_use]
    pub fn new(
        epochs: &'a [Epoch],
        base_ecef_m: [f64; 3],
        ambiguity_ids: &'a [String],
        model: &'a MeasModel,
        options: FloatSolveOpts,
    ) -> Self {
        Self {
            epochs,
            base_ecef_m,
            ambiguity_ids,
            initial_baseline_m: [0.0; 3],
            model,
            options,
            receiver_antenna_corrections: None,
        }
    }

    /// Set the rover-minus-base ECEF/ITRF baseline seed, metres.
    #[must_use = "this builder consumes and returns the updated RTK float config"]
    pub fn with_initial_baseline_m(mut self, initial_baseline_m: [f64; 3]) -> Self {
        self.initial_baseline_m = initial_baseline_m;
        self
    }

    /// Set receiver antenna PCO/PCV corrections; `None` leaves them disabled.
    #[must_use = "this builder consumes and returns the updated RTK float config"]
    pub fn with_receiver_antenna_corrections(
        mut self,
        receiver_antenna_corrections: Option<&'a ReceiverAntennaCorrections>,
    ) -> Self {
        self.receiver_antenna_corrections = receiver_antenna_corrections;
        self
    }
}

/// Typed input bundle for a static residual-validated fixed RTK baseline solve.
///
/// Coordinates are Earth-fixed ECEF/ITRF metres. `base_ecef_m` is the known base
/// receiver position, and `initial_baseline_m` is the rover-minus-base baseline
/// seed `[dx, dy, dz]` in metres. Ambiguity wavelengths and offsets live in
/// [`AmbiguitySet::scale`] and are metres; fixed integer decisions are carrier
/// cycles internally and converted back to metres in the returned solution.
#[derive(Clone)]
pub struct RtkFixedConfig<'a> {
    /// Normalized double-difference epochs for the static RTK arc.
    pub epochs: &'a [Epoch],
    /// Known base-station ECEF/ITRF position, metres.
    pub base_ecef_m: [f64; 3],
    /// Ordered ambiguity ids, satellite mapping, wavelength/offset scale, and
    /// constellations to leave float.
    pub initial_ambiguities: AmbiguitySet<'a>,
    /// Rover-minus-base ECEF/ITRF baseline seed, metres.
    pub initial_baseline_m: [f64; 3],
    /// Code/phase sigmas, stochastic model, and Sagnac switch.
    pub model: &'a MeasModel,
    /// Float solve, integer search, and residual-validation controls.
    pub options: ValidatedFixedSolveOpts,
    /// Receiver antenna PCO/PCV corrections; `None` means no receiver correction.
    pub receiver_antenna_corrections: Option<&'a ReceiverAntennaCorrections>,
}

impl<'a> RtkFixedConfig<'a> {
    /// Build a fixed RTK config with a zero rover-minus-base initial baseline
    /// and no receiver antenna correction.
    #[must_use]
    pub fn new(
        epochs: &'a [Epoch],
        base_ecef_m: [f64; 3],
        initial_ambiguities: AmbiguitySet<'a>,
        model: &'a MeasModel,
        options: ValidatedFixedSolveOpts,
    ) -> Self {
        Self {
            epochs,
            base_ecef_m,
            initial_ambiguities,
            initial_baseline_m: [0.0; 3],
            model,
            options,
            receiver_antenna_corrections: None,
        }
    }

    /// Set the rover-minus-base ECEF/ITRF baseline seed, metres.
    #[must_use = "this builder consumes and returns the updated RTK fixed config"]
    pub fn with_initial_baseline_m(mut self, initial_baseline_m: [f64; 3]) -> Self {
        self.initial_baseline_m = initial_baseline_m;
        self
    }

    /// Set receiver antenna PCO/PCV corrections; `None` leaves them disabled.
    #[must_use = "this builder consumes and returns the updated RTK fixed config"]
    pub fn with_receiver_antenna_corrections(
        mut self,
        receiver_antenna_corrections: Option<&'a ReceiverAntennaCorrections>,
    ) -> Self {
        self.receiver_antenna_corrections = receiver_antenna_corrections;
        self
    }
}

/// Typed input bundle for a static multi-epoch float PPP solve.
///
/// The ephemeris source supplies satellite ECEF/ITRF positions in metres and
/// clocks in seconds. `epochs` contain ionosphere-free code and carrier-phase
/// observations in metres. `initial_state.position_m` is ECEF/ITRF metres;
/// receiver clocks, ambiguities, and zenith tropospheric delay are represented
/// in metres, matching the core PPP state vector.
#[derive(Clone)]
pub struct PppFloatConfig<'a> {
    /// Observable ephemeris source, commonly an SP3 precise product.
    pub source: &'a dyn ObservableEphemerisSource,
    /// Static PPP epochs, ordered in time.
    pub epochs: &'a [FloatEpoch],
    /// Initial receiver position, per-epoch clocks, ambiguities, and ZTD.
    pub initial_state: FloatState,
    /// Measurement weights, corrections, troposphere, and iteration controls.
    pub solve: FloatSolveConfig,
}

impl<'a> PppFloatConfig<'a> {
    /// Build a float PPP config from the complete static-arc input bundle.
    pub fn new(
        source: &'a dyn ObservableEphemerisSource,
        epochs: &'a [FloatEpoch],
        initial_state: FloatState,
        solve: FloatSolveConfig,
    ) -> Self {
        Self {
            source,
            epochs,
            initial_state,
            solve,
        }
    }
}

/// Typed input bundle for a static integer-fixed PPP solve.
///
/// The ephemeris source and epochs must describe the same static arc used for
/// the supplied float solution. Coordinates are ECEF/ITRF metres; ambiguity
/// wavelengths and offsets inside `solve.ambiguity` are metres, and fixed
/// ambiguity decisions are reported in both carrier cycles and metres.
#[derive(Clone)]
pub struct PppFixedConfig<'a> {
    /// Observable ephemeris source, commonly an SP3 precise product.
    pub source: &'a dyn ObservableEphemerisSource,
    /// Static PPP epochs, ordered in time.
    pub epochs: &'a [FloatEpoch],
    /// Float PPP solution used as the integer ambiguity-search prior.
    pub float_solution: FloatSolution,
    /// Measurement weights, corrections, troposphere, and integer controls.
    pub solve: FixedSolveConfig,
}

impl<'a> PppFixedConfig<'a> {
    /// Build a fixed PPP config from the complete static-arc input bundle.
    pub fn new(
        source: &'a dyn ObservableEphemerisSource,
        epochs: &'a [FloatEpoch],
        float_solution: FloatSolution,
        solve: FixedSolveConfig,
    ) -> Self {
        Self {
            source,
            epochs,
            float_solution,
            solve,
        }
    }
}

/// Parse an SP3-c or SP3-d byte buffer into a precise-ephemeris product.
///
/// `bytes` is the full, already-decompressed file content. Delegates to
/// [`Sp3::parse`]; malformed input is returned as [`Error::Sp3`].
///
/// ```
/// // The parser rejects malformed input with `Error::Sp3`.
/// assert!(sidereon::load_sp3(b"garbage").is_err());
/// ```
pub fn load_sp3(bytes: &[u8]) -> Result<Sp3> {
    Sp3::parse(bytes).map_err(Error::Sp3)
}

/// Parse NMEA 0183 bytes into typed sentences with non-fatal diagnostics.
pub fn parse_nmea(input: &[u8]) -> nmea::Parsed<nmea::NmeaLog> {
    nmea::parse_nmea(input)
}

/// Parse and group NMEA 0183 bytes into completed epoch snapshots.
pub fn nmea_epochs(input: &[u8]) -> (Vec<nmea::EpochSnapshot>, nmea::Diagnostics) {
    let parsed = nmea::parse_nmea(input);
    let epochs = nmea::group_epochs(&parsed.value);
    (epochs, parsed.diagnostics)
}

/// Serialize a fixed-format, checksummed GGA sentence.
pub fn write_gga(
    talker: nmea::NmeaTalker,
    gga: &nmea::Gga,
) -> std::result::Result<String, nmea::NmeaError> {
    nmea::write_gga(talker, gga)
}

/// Parse ANTEX text into receiver and satellite antenna calibrations.
///
/// Values are exposed in the core product's SI units: PCO/PCV are metres, with
/// azimuth and zenith grids in degrees.
///
/// A record that cannot be read where it stands costs only itself: a corrupt
/// PCV grid value, an unrecognized grid-row head, a line outside any record the
/// format defines, a `# OF FREQUENCIES` count that disagrees with the sections
/// read, or a block or section not closed by its own end record is left out and
/// the file's antennas are kept. [`Antex::skipped_records`] counts these skips
/// and [`Antex::diagnostics`] lists each with its line and reason. A header
/// record whose value cannot be read (the `ANTEX VERSION / SYST` version or the
/// `PCV TYPE / REFANT` type), an unreadable `DAZI`, `ZEN1 / ZEN2 / DZEN`,
/// `NORTH / EAST / UP`, `VALID FROM` or `VALID UNTIL` value, a once-only record
/// repeated with different content, or a PCV grid that cannot hold its rows
/// fails the whole parse with [`Error::Antex`].
///
/// ```
/// let line = |body: &str, label: &str| format!("{body:<60}{label}\n");
/// let text = [
///     line("     1.4            M", "ANTEX VERSION / SYST"),
///     line("A", "PCV TYPE / REFANT"),
///     line("", "END OF HEADER"),
///     line("", "START OF ANTENNA"),
///     line("TESTANT             TESTSER", "TYPE / SERIAL NO"),
///     line("     0.0  10.0   5.0", "ZEN1 / ZEN2 / DZEN"),
///     line("G01", "START OF FREQUENCY"),
///     line("      0.00      0.00      0.00", "NORTH / EAST / UP"),
///     "   NOAZI    1.00     BAD    3.00\n".to_string(),
///     line("", "END OF FREQUENCY"),
///     line("", "END OF ANTENNA"),
/// ]
/// .concat();
/// let antex = sidereon::parse_antex(&text).expect("one bad value is skipped");
/// assert_eq!(antex.antennas.len(), 1);
/// assert_eq!(antex.skipped_records(), 1);
///
/// let bad_header = text.replacen("     1.4", "     bad", 1);
/// assert!(matches!(
///     sidereon::parse_antex(&bad_header),
///     Err(sidereon::Error::Antex(_))
/// ));
/// ```
pub fn parse_antex(text: &str) -> Result<Antex> {
    Antex::parse(text).map_err(Error::Antex)
}

/// Read and parse an ANTEX antenna calibration file.
///
/// Delegates to [`parse_antex`] after reading UTF-8 text from `path`, and skips
/// unreadable records as it does.
pub fn load_antex(path: impl AsRef<Path>) -> Result<Antex> {
    let text = std::fs::read_to_string(path)?;
    parse_antex(&text)
}

/// Parse a RINEX NAV file into a queryable broadcast ephemeris store.
///
/// The store applies the core's default navigation usability policy and
/// implements [`EphemerisSource`], so it can feed [`solve_spp`]. It holds the
/// Keplerian records of the messages it uses in
/// [`records`](BroadcastEphemeris::records), and the GLONASS and SBAS records in
/// [`glonass_records`](BroadcastEphemeris::glonass_records) and
/// [`sbas_records`](BroadcastEphemeris::sbas_records).
///
/// Only a header that cannot be read, such as one with no supported
/// `RINEX VERSION / TYPE` or no `END OF HEADER`, is returned as
/// [`Error::RinexNav`]. A record block that cannot be read is left out and
/// listed with its line and reason in
/// [`skipped`](BroadcastEphemeris::skipped); a departure from the format the
/// reader read through, including a header record whose value cannot be read,
/// is listed in [`departures`](BroadcastEphemeris::departures) and the records
/// are kept. One bad block does not cost the file's other records.
pub fn parse_rinex_nav(text: &str) -> Result<BroadcastEphemeris> {
    BroadcastEphemeris::from_nav(text).map_err(Error::RinexNav)
}

/// Read and parse a RINEX NAV file into a queryable broadcast ephemeris store.
///
/// Delegates to [`parse_rinex_nav`] after reading UTF-8 text from `path`, and
/// reports unreadable blocks and departures as it does.
pub fn load_rinex_nav(path: impl AsRef<Path>) -> Result<BroadcastEphemeris> {
    let text = std::fs::read_to_string(path)?;
    parse_rinex_nav(&text)
}

/// An SSR correction store built from every readable frame of an RTCM byte
/// stream, with an account of everything that was not read cleanly and of
/// every message the store refused.
///
/// Each decoded message goes to
/// [`sidereon_core::ssr::SsrCorrectionStore::ingest`]. An SSR correction
/// message is applied or refused; an applied message replaces the corrections
/// of the same kind that the store held for its satellites (for biases, for its
/// satellites and signals). A VTEC model is retained or refused, or, when its
/// epoch is older than that of the retained model, accepted without replacing
/// it. Any other decoded message (station
/// coordinates, observations, ephemerides, text, or a message number kept as
/// [`sidereon_core::rtcm::Message::Unsupported`]) is ignored successfully: it
/// leaves the store unchanged and is not a refusal. A stream that holds no SSR
/// message therefore leaves the store empty and records no refusal; whether
/// its ingest is complete then depends only on how it was framed and decoded
/// (see [`SsrRtcmIngest::is_complete`]).
#[derive(Debug)]
pub struct SsrRtcmIngest {
    /// For each satellite, the corrections of each kind from the last SSR
    /// message the store accepted that carried that kind for it (for biases,
    /// for it and the signal), and the accepted VTEC model with the latest
    /// epoch, the later in the stream when two share it. Empty when the stream
    /// held no SSR message, whether or not the ingest is complete.
    pub store: sidereon_core::ssr::SsrCorrectionStore,
    /// Bytes passed over while resynchronizing, CRC-24Q failures, frames whose
    /// body did not decode (each with its offset, message number and reason)
    /// and departures read under the lenient policy.
    pub diagnostics: sidereon_core::rtcm::StreamDiagnostics,
    /// Bytes from the last preamble whose declared frame ran past the end of
    /// the input. They were then scanned as the end of the stream: any whole
    /// frame among them was read, and every byte outside a frame is also
    /// counted in `diagnostics.resync_bytes`.
    pub trailing_partial_frame_len: usize,
    /// SSR messages that decoded but that the store refused, in stream order,
    /// each with its message number and cause. A decoded message that carries
    /// no SSR correction or VTEC model is never refused.
    pub ingest_refusals: Vec<SsrIngestRefusal>,
}

impl SsrRtcmIngest {
    /// True when the stream was framed and decoded cleanly, nothing was left at
    /// its end, and the store refused no message.
    ///
    /// The three conditions are:
    ///
    /// - every byte belonged to a CRC-valid frame that decoded with no
    ///   departure from the format in its header or its body, so
    ///   [`StreamDiagnostics::is_clean`](sidereon_core::rtcm::StreamDiagnostics::is_clean)
    ///   holds for [`Self::diagnostics`]. A frame read with a departure (for
    ///   example nonzero reserved header bits) still has its message ingested,
    ///   but the departure leaves the ingest incomplete;
    /// - no partial frame was left at the end:
    ///   [`Self::trailing_partial_frame_len`] is zero;
    /// - the store refused no decoded message: [`Self::ingest_refusals`] is
    ///   empty.
    ///
    /// A decoded message that carries no SSR correction or VTEC model is
    /// ignored successfully and does not make the ingest incomplete.
    /// Completeness says nothing about how many corrections the store holds: a
    /// complete ingest of a stream with no SSR message leaves it empty. Nor
    /// does it mean that every accepted message is still in the store: a later
    /// correction for the same satellite (and signal) replaces an earlier one,
    /// and a VTEC model older than the retained one is accepted without
    /// replacing it.
    ///
    /// # Examples
    ///
    /// A clean RTCM 1005 station-coordinates frame decodes and carries no
    /// correction, so the ingest is complete and the store stays empty:
    ///
    /// ```
    /// use sidereon::astro::time::{GnssWeekTow, TimeScale};
    /// use sidereon::rtcm::{self, StationCoordinates};
    /// use sidereon::ssr::SsrCorrectionStore;
    ///
    /// let station = StationCoordinates {
    ///     message_number: 1005,
    ///     reference_station_id: 2003,
    ///     itrf_realization_year: 0,
    ///     gps_indicator: true,
    ///     glonass_indicator: true,
    ///     galileo_indicator: false,
    ///     reference_station_indicator: false,
    ///     ecef_x: 11_446_021_400,
    ///     single_receiver_oscillator: false,
    ///     reserved: false,
    ///     ecef_y: -7_415_136_500,
    ///     quarter_cycle_indicator: 0,
    ///     ecef_z: 12_602_528_900,
    ///     antenna_height: None,
    ///     trailing_bits: Vec::new(),
    /// };
    /// let bytes = rtcm::encode_frame(&station.encode().unwrap()).unwrap();
    /// let week = GnssWeekTow::new(TimeScale::Gpst, 2425, 344_970.0).unwrap();
    ///
    /// let ingest = sidereon::ssr_store_from_rtcm(&bytes, week);
    /// assert!(ingest.diagnostics.is_clean());
    /// assert_eq!(ingest.trailing_partial_frame_len, 0);
    /// assert!(ingest.ingest_refusals.is_empty());
    /// assert!(ingest.is_complete());
    /// assert_eq!(ingest.store, SsrCorrectionStore::new());
    ///
    /// let strict = sidereon::ssr_store_from_rtcm_strict(&bytes, week).unwrap();
    /// assert_eq!(strict, SsrCorrectionStore::new());
    /// ```
    pub fn is_complete(&self) -> bool {
        self.diagnostics.is_clean()
            && self.trailing_partial_frame_len == 0
            && self.ingest_refusals.is_empty()
    }
}

/// A decoded RTCM message the SSR store refused to ingest.
#[derive(Debug)]
pub struct SsrIngestRefusal {
    /// The RTCM message number.
    pub message_number: u16,
    /// Why the store refused it.
    pub error: sidereon_core::Error,
}

/// Build an SSR correction store from every readable frame of framed RTCM
/// bytes, reporting what was not read cleanly and every message the store
/// refused.
///
/// Frames are read under [`sidereon_core::rtcm::RtcmPolicy::Lenient`], so a
/// frame that departs from the format is read, its message ingested and the
/// departure recorded. Each decoded message goes to
/// [`sidereon_core::ssr::SsrCorrectionStore::ingest`]: an SSR correction
/// message is applied or refused; a VTEC model is retained, refused, or, when
/// its epoch is older than that of the retained model, accepted without
/// replacing it; and any other decoded message is ignored successfully,
/// leaving the store unchanged and recording nothing. [`SsrRtcmIngest::store`]
/// says which corrections and model the store keeps. Stray
/// bytes, CRC-24Q failures, frames whose body does not decode, departures from
/// the format, a trailing partial frame and SSR messages the store refuses are
/// recorded in the result rather than stopping the read.
/// [`SsrRtcmIngest::is_complete`] holds when there are none of these: the
/// diagnostics are clean, nothing trails and nothing was refused.
/// [`ssr_store_from_rtcm_strict`] refuses all of them instead.
pub fn ssr_store_from_rtcm(
    bytes: &[u8],
    week: sidereon_core::astro::time::GnssWeekTow,
) -> SsrRtcmIngest {
    let mut store = sidereon_core::ssr::SsrCorrectionStore::new();
    let mut assembler = sidereon_core::rtcm::SsrStreamAssembler::with_policy(
        sidereon_core::rtcm::RtcmPolicy::Lenient,
    );
    let mut ingest_refusals = Vec::new();
    // A frame that does not decode is recorded in the assembler's
    // diagnostics as a skipped frame with its reason.
    let mut decoded = assembler.push(bytes);
    let trailing_partial_frame_len = assembler.retained_len();
    decoded.extend(assembler.finish());
    for message in decoded.into_iter().flatten() {
        if let Err(error) = store.ingest(&message, week) {
            ingest_refusals.push(SsrIngestRefusal {
                message_number: message.message_number(),
                error,
            });
        }
    }
    SsrRtcmIngest {
        store,
        diagnostics: assembler.diagnostics().clone(),
        trailing_partial_frame_len,
        ingest_refusals,
    }
}

/// Build an SSR correction store from framed RTCM bytes, refusing anything it
/// cannot read cleanly and any message the store refuses.
///
/// Every byte must belong to a CRC-valid frame that decodes under
/// [`sidereon_core::rtcm::RtcmPolicy::Strict`], which refuses any departure
/// from the format in the frame header or body, and
/// [`sidereon_core::ssr::SsrCorrectionStore::ingest`] must refuse no decoded
/// message. A decoded message that carries no SSR correction or VTEC model is
/// ignored successfully, so a stream with no SSR message that passes these
/// checks returns an empty store. The first frame that fails to decode, departs
/// from the format, or that the store refuses, is refused with [`Error::Ssr`]
/// carrying its cause, as are bytes outside a frame, a CRC-24Q failure and a
/// trailing partial frame. Success therefore requires the conditions
/// [`SsrRtcmIngest::is_complete`] checks. The store returned on success keeps
/// what [`SsrRtcmIngest::store`] describes.
pub fn ssr_store_from_rtcm_strict(
    bytes: &[u8],
    week: sidereon_core::astro::time::GnssWeekTow,
) -> Result<sidereon_core::ssr::SsrCorrectionStore> {
    let mut store = sidereon_core::ssr::SsrCorrectionStore::new();
    let mut assembler = sidereon_core::rtcm::SsrStreamAssembler::new();
    let mut decoded = assembler.push(bytes);
    let trailing = assembler.retained_len();
    decoded.extend(assembler.finish());
    for decoded in decoded {
        let message = decoded.map_err(Error::Ssr)?;
        store.ingest(&message, week).map_err(Error::Ssr)?;
    }
    let diagnostics = assembler.diagnostics();
    if diagnostics.resync_bytes > 0 {
        return Err(Error::Ssr(sidereon_core::Error::Parse(format!(
            "RTCM input has {} bytes outside CRC-valid frames ({} CRC-24Q failures, \
             {trailing} bytes from an unfinished frame at the end)",
            diagnostics.resync_bytes, diagnostics.crc_failures
        ))));
    }
    Ok(store)
}

/// Parse RINEX OBS text into a typed observation product.
pub fn parse_rinex_obs(text: &str) -> Result<ObservationFile> {
    ObservationFile::parse(text).map_err(Error::RinexObs)
}

/// Read and parse a RINEX OBS file.
pub fn load_rinex_obs(path: impl AsRef<Path>) -> Result<ObservationFile> {
    let text = std::fs::read_to_string(path)?;
    parse_rinex_obs(&text)
}

/// Lint RINEX OBS text, decoding CRINEX input when needed.
pub fn lint_rinex_obs(text: &str) -> LintReport {
    sidereon_core::rinex::qc::lint_obs_text(text)
}

/// Lint RINEX NAV text.
pub fn lint_rinex_nav(text: &str) -> LintReport {
    sidereon_core::rinex::qc::lint_nav_text(text)
}

/// Repair RINEX OBS text with mechanical fixes supported by the core writer.
pub fn repair_rinex_obs(text: &str, options: &RepairOptions) -> Result<ObsRepair> {
    sidereon_core::rinex::qc::repair_obs_text(text, options).map_err(Error::RinexObs)
}

/// Repair RINEX NAV text with mechanical fixes supported by the core writer.
pub fn repair_rinex_nav(text: &str, options: &RepairOptions) -> Result<NavRepair> {
    sidereon_core::rinex::qc::repair_nav_text(text, options).map_err(Error::RinexNav)
}

/// Strictly parse RINEX clock text into satellite clock-bias series.
pub fn parse_rinex_clock(text: &str) -> Result<RinexClock> {
    RinexClock::parse(text).map_err(Error::RinexClock)
}

/// Read and strictly parse a RINEX clock file.
pub fn load_rinex_clock(path: impl AsRef<Path>) -> Result<RinexClock> {
    let text = std::fs::read_to_string(path)?;
    parse_rinex_clock(&text)
}

/// Parse RINEX clock text while skipping malformed and non-`AS` rows.
pub fn parse_rinex_clock_lossy(text: &str) -> RinexClock {
    RinexClock::parse_lossy(text)
}

/// Read and lossily parse a RINEX clock file.
pub fn load_rinex_clock_lossy(path: impl AsRef<Path>) -> Result<RinexClock> {
    let text = std::fs::read_to_string(path)?;
    Ok(parse_rinex_clock_lossy(&text))
}

/// Parse Bias-SINEX bytes into an offline bias set.
pub fn parse_bias_sinex(bytes: &[u8]) -> Result<BiasSet> {
    Ok(parse_bias_sinex_lossy(bytes)?.value)
}

/// Parse Bias-SINEX bytes and return non-fatal diagnostics with the bias set.
pub fn parse_bias_sinex_lossy(bytes: &[u8]) -> Result<BiasParsed<BiasSet>> {
    BiasSet::parse_bias_sinex(bytes).map_err(Error::Bias)
}

/// Parse Bias-SINEX bytes under `policy` into an offline bias set.
/// [`BiasReadPolicy::Lenient`] reads a file that departs from Bias-SINEX
/// 1.00 and reports each departure in the set's notices.
pub fn parse_bias_sinex_with_policy(bytes: &[u8], policy: BiasReadPolicy) -> Result<BiasSet> {
    Ok(parse_bias_sinex_lossy_with_policy(bytes, policy)?.value)
}

/// Parse Bias-SINEX bytes under `policy` and return non-fatal diagnostics
/// with the bias set.
pub fn parse_bias_sinex_lossy_with_policy(
    bytes: &[u8],
    policy: BiasReadPolicy,
) -> Result<BiasParsed<BiasSet>> {
    BiasSet::parse_bias_sinex_with_policy(bytes, policy).map_err(Error::Bias)
}

/// Read and parse a Bias-SINEX product. Files ending in `.gz` are decompressed.
///
/// Local input is bounded at 64 MiB compressed and 500 MiB decompressed.  For
/// different I/O policies, decode the bytes externally and call
/// [`parse_bias_sinex`].
pub fn load_bias_sinex(path: impl AsRef<Path>) -> Result<BiasSet> {
    let bytes = read_maybe_gzip(path)?;
    parse_bias_sinex(&bytes)
}

/// Read and parse a Bias-SINEX product, retaining non-fatal diagnostics.
/// Files ending in `.gz` are decompressed.
///
/// Local input is bounded at 64 MiB compressed and 500 MiB decompressed.  For
/// different I/O policies, decode the bytes externally and call
/// [`parse_bias_sinex_lossy`].
pub fn load_bias_sinex_lossy(path: impl AsRef<Path>) -> Result<BiasParsed<BiasSet>> {
    let bytes = read_maybe_gzip(path)?;
    parse_bias_sinex_lossy(&bytes)
}

/// Read and parse a Bias-SINEX product under `policy`. Files ending in
/// `.gz` are decompressed.
///
/// Local input is bounded at 64 MiB compressed and 500 MiB decompressed.  For
/// different I/O policies, decode the bytes externally and call
/// [`parse_bias_sinex_with_policy`].
pub fn load_bias_sinex_with_policy(
    path: impl AsRef<Path>,
    policy: BiasReadPolicy,
) -> Result<BiasSet> {
    let bytes = read_maybe_gzip(path)?;
    parse_bias_sinex_with_policy(&bytes, policy)
}

/// Read and parse a Bias-SINEX product under `policy`, retaining non-fatal
/// diagnostics. Files ending in `.gz` are decompressed.
///
/// Local input is bounded at 64 MiB compressed and 500 MiB decompressed.  For
/// different I/O policies, decode the bytes externally and call
/// [`parse_bias_sinex_lossy_with_policy`].
pub fn load_bias_sinex_lossy_with_policy(
    path: impl AsRef<Path>,
    policy: BiasReadPolicy,
) -> Result<BiasParsed<BiasSet>> {
    let bytes = read_maybe_gzip(path)?;
    parse_bias_sinex_lossy_with_policy(&bytes, policy)
}

/// Parse CODE DCB bytes into an offline bias set.
pub fn parse_code_dcb(bytes: &[u8], options: Option<CodeDcbOptions>) -> Result<BiasSet> {
    Ok(parse_code_dcb_lossy(bytes, options)?.value)
}

/// Parse CODE DCB bytes and return non-fatal diagnostics with the bias set.
pub fn parse_code_dcb_lossy(
    bytes: &[u8],
    options: Option<CodeDcbOptions>,
) -> Result<BiasParsed<BiasSet>> {
    BiasSet::parse_code_dcb(bytes, options).map_err(Error::Bias)
}

/// Read and parse a CODE DCB product. Files ending in `.gz` are decompressed.
///
/// Local input is bounded at 64 MiB compressed and 500 MiB decompressed.  For
/// different I/O policies, decode the bytes externally and call
/// [`parse_code_dcb`].
pub fn load_code_dcb(path: impl AsRef<Path>, options: Option<CodeDcbOptions>) -> Result<BiasSet> {
    let bytes = read_maybe_gzip(path)?;
    parse_code_dcb(&bytes, options)
}

/// Read and parse a CODE DCB product, retaining non-fatal diagnostics.
/// Files ending in `.gz` are decompressed.
///
/// Local input is bounded at 64 MiB compressed and 500 MiB decompressed.  For
/// different I/O policies, decode the bytes externally and call
/// [`parse_code_dcb_lossy`].
pub fn load_code_dcb_lossy(
    path: impl AsRef<Path>,
    options: Option<CodeDcbOptions>,
) -> Result<BiasParsed<BiasSet>> {
    let bytes = read_maybe_gzip(path)?;
    parse_code_dcb_lossy(&bytes, options)
}

/// Parse CODE DCB bytes under `policy` into an offline bias set.
/// [`BiasReadPolicy::Lenient`] reads a generated title whose time-system
/// label names no known scale, leaving the set without a time scale, and
/// reports the departure in the set's notices.
pub fn parse_code_dcb_with_policy(
    bytes: &[u8],
    options: Option<CodeDcbOptions>,
    policy: BiasReadPolicy,
) -> Result<BiasSet> {
    Ok(parse_code_dcb_lossy_with_policy(bytes, options, policy)?.value)
}

/// Parse CODE DCB bytes under `policy` and return non-fatal diagnostics with
/// the bias set.
pub fn parse_code_dcb_lossy_with_policy(
    bytes: &[u8],
    options: Option<CodeDcbOptions>,
    policy: BiasReadPolicy,
) -> Result<BiasParsed<BiasSet>> {
    BiasSet::parse_code_dcb_with_policy(bytes, options, policy).map_err(Error::Bias)
}

/// Read and parse a CODE DCB product under `policy`. Files ending in `.gz`
/// are decompressed.
///
/// Local input is bounded at 64 MiB compressed and 500 MiB decompressed.  For
/// different I/O policies, decode the bytes externally and call
/// [`parse_code_dcb_with_policy`].
pub fn load_code_dcb_with_policy(
    path: impl AsRef<Path>,
    options: Option<CodeDcbOptions>,
    policy: BiasReadPolicy,
) -> Result<BiasSet> {
    let bytes = read_maybe_gzip(path)?;
    parse_code_dcb_with_policy(&bytes, options, policy)
}

/// Read and parse a CODE DCB product under `policy`, retaining non-fatal
/// diagnostics. Files ending in `.gz` are decompressed.
///
/// Local input is bounded at 64 MiB compressed and 500 MiB decompressed.  For
/// different I/O policies, decode the bytes externally and call
/// [`parse_code_dcb_lossy_with_policy`].
pub fn load_code_dcb_lossy_with_policy(
    path: impl AsRef<Path>,
    options: Option<CodeDcbOptions>,
    policy: BiasReadPolicy,
) -> Result<BiasParsed<BiasSet>> {
    let bytes = read_maybe_gzip(path)?;
    parse_code_dcb_lossy_with_policy(&bytes, options, policy)
}

/// Decode Compact RINEX (Hatanaka) OBS text into plain RINEX OBS text.
pub fn decode_crinex(text: &str) -> Result<String> {
    rinex::decode_crinex(text).map_err(Error::Crinex)
}

/// Encode plain RINEX OBS text into Compact RINEX (Hatanaka) text.
///
/// The lower core encoder emits a canonical CRINEX stream, so it is not
/// expected to byte-match an arbitrary `RNX2CRX` product. It does guarantee that
/// decoding the emitted CRINEX reconstructs the input RINEX observation text.
pub fn encode_crinex(text: &str) -> Result<String> {
    rinex::encode_crinex(text).map_err(Error::Crinex)
}

/// Read and decode a Compact RINEX (Hatanaka) OBS file.
pub fn load_crinex(path: impl AsRef<Path>) -> Result<String> {
    let text = std::fs::read_to_string(path)?;
    decode_crinex(&text)
}

fn read_maybe_gzip(path: impl AsRef<Path>) -> Result<Vec<u8>> {
    let path = path.as_ref();
    let limits = DEFAULT_PRODUCT_FILE_LIMITS;
    let gzip = path.extension().and_then(|ext| ext.to_str()) == Some("gz");
    let input_limit = if gzip {
        limits.max_compressed_bytes
    } else {
        limits.max_decompressed_bytes
    };
    let bytes = read_file_bounded(path, input_limit)?;
    if !gzip {
        return Ok(bytes);
    }
    compression::decode_gzip_members(&bytes, limits)
        .map_err(|error| Error::Io(std::io::Error::from(error)))
}

fn read_file_bounded(path: impl AsRef<Path>, limit: usize) -> std::io::Result<Vec<u8>> {
    let mut file = std::fs::File::open(path.as_ref())?;
    let probe_limit = limit.saturating_add(1);
    let mut bytes = Vec::with_capacity(probe_limit.min(64 * 1024));
    file.by_ref()
        .take(u64::try_from(probe_limit).unwrap_or(u64::MAX))
        .read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "product file exceeds the {limit}-byte input limit (read {} bytes)",
                bytes.len()
            ),
        ));
    }
    Ok(bytes)
}

/// Run single-point positioning under the public validation/orchestration
/// policy.
///
/// `eph` supplies satellite ECEF/ITRF positions in metres and satellite clocks
/// in seconds. `inputs.observations` are pseudoranges in metres, and
/// `inputs.t_rx_j2000_s` is the receive epoch in seconds since J2000 in the
/// ephemeris time scale. The SPP state uses `[x, y, z, clock]` with position in
/// ECEF/ITRF metres and receiver clock bias represented as metres internally;
/// the returned [`ReceiverSolution`] also exposes the receiver clock in seconds.
///
/// `inputs` sets the measurement model. `inputs.corrections` selects the
/// ionosphere and troposphere terms, which use `inputs.klobuchar`,
/// `inputs.troposphere_model` and `inputs.met`. The elevation mask is the fixed
/// [`positioning::ELEVATION_MASK_RAD`] (10 degrees). `policy` does not change
/// the measurement model: `policy.validation`
/// ([`quality::SolutionValidationOptions`]) gates the solved state, and
/// `policy.coarse_search_seeds`, when `Some(n)`, also solves from `n` seeds
/// spread over the Earth's surface and keeps the best converged candidate.
/// `with_geodetic` controls whether [`ReceiverSolution::geodetic`] holds the
/// WGS84 latitude/longitude/height. With `false` it is `None` and every other
/// field is the same.
///
/// Delegates to [`sidereon_core::positioning::solve_with_policy`] and returns
/// its [`ReceiverSolution`], mapping any failure to [`Error::Spp`].
///
/// ```
/// use sidereon::ephemeris::Sp3;
/// use sidereon::positioning::{Corrections, ReceiverSolution, SolveInputs, SolvePolicy};
///
/// fn fix(sp3: &Sp3, mut inputs: SolveInputs) -> sidereon::Result<ReceiverSolution> {
///     inputs.corrections = Corrections::IONO_TROPO;
///
///     let mut policy = SolvePolicy::default();
///     policy.validation.max_pdop = Some(6.0);
///     policy.coarse_search_seeds = Some(16);
///
///     let fix = sidereon::solve_spp(sp3, &inputs, true, policy)?;
///     let ecef_m: [f64; 3] = fix.position.as_array();
///     let height_m = fix.geodetic.map(|geodetic| geodetic.height_m);
///     let pdop = fix.dop.as_ref().map(|dop| dop.pdop);
///     println!("{ecef_m:?} {height_m:?} {pdop:?}");
///     Ok(fix)
/// }
/// ```
pub fn solve_spp(
    eph: &dyn EphemerisSource,
    inputs: &SolveInputs,
    with_geodetic: bool,
    policy: SolvePolicy,
) -> Result<ReceiverSolution> {
    sidereon_core::positioning::solve_with_policy(eph, inputs, with_geodetic, policy)
        .map_err(Error::Spp)
}

/// Solve a batch of independent SPP epochs against a shared ephemeris, serially.
///
/// Each element of `epochs` is one receive instant's [`SolveInputs`]; element
/// `i` of the result is [`solve_spp`] applied to `epochs[i]` with the shared
/// `eph`, `with_geodetic`, and `policy`, a failure arriving as that element's
/// [`Error::Spp`]. The epochs are solved in order on the calling thread.
///
/// [`solve_spp_batch`] returns the same solutions and errors, every float bit
/// for bit and every variant, count and vector order exactly, when `eph` gives
/// the same answer or error to the same query on every thread, whatever it was
/// asked before. A source whose answers depend on the thread or on the order of
/// its queries can make the two batches differ.
pub fn solve_spp_batch_serial(
    eph: &dyn EphemerisSource,
    epochs: &[SolveInputs],
    with_geodetic: bool,
    policy: SolvePolicy,
) -> Vec<Result<ReceiverSolution>> {
    sidereon_core::positioning::solve_spp_batch_serial(eph, epochs, with_geodetic, policy)
        .into_iter()
        .map(|r| r.map_err(Error::Spp))
        .collect()
}

/// Solve a batch of independent SPP epochs against a shared ephemeris, fanning
/// the per-epoch solves across a rayon thread pool.
///
/// Element `i` of the result is [`solve_spp`] applied to `epochs[i]`, on
/// whichever pool thread takes the epoch, and the result keeps the input order.
/// It equals element `i` of [`solve_spp_batch_serial`], every float bit for bit
/// and every variant, count and vector order exactly, when `eph` gives the same
/// answer or error to the same query on every thread, whatever it was asked
/// before. A [`Sync`] source can hold shared or thread-local state; one whose
/// answers depend on the thread or on the order of its queries can give the two
/// batches different values or errors, each still at its epoch's position.
/// This crate builds `sidereon-core` with its default `parallel` feature, so
/// the epochs always go to the pool; [`solve_spp_batch_serial`] solves them in
/// order on the calling thread.
///
/// `eph` must be [`Sync`] to be shared across the pool; the
/// language bindings call this inside their GIL/scheduler release so the whole
/// fleet of fixes computes with no interpreter lock held.
pub fn solve_spp_batch(
    eph: &(dyn EphemerisSource + Sync),
    epochs: &[SolveInputs],
    with_geodetic: bool,
    policy: SolvePolicy,
) -> Vec<Result<ReceiverSolution>> {
    sidereon_core::positioning::solve_spp_batch_parallel(eph, epochs, with_geodetic, policy)
        .into_iter()
        .map(|r| r.map_err(Error::Spp))
        .collect()
}

/// Solve receiver ECEF velocity and clock drift from one epoch of range-rate or
/// Doppler observations.
///
/// `source` supplies satellite ECEF/ITRF state at `t_rx_j2000_s`, expressed in
/// seconds since J2000. `observations` are either range rates in metres per
/// second or Doppler values in hertz, depending on `options.observable`; Doppler
/// rows use each observation's carrier frequency in hertz. `receiver_ecef_m` is
/// the known receiver ECEF/ITRF position in metres. The returned
/// [`VelocitySolution`] reports ECEF velocity in metres per second and receiver
/// clock drift in seconds per second.
///
/// Delegates to [`sidereon_core::velocity::solve`], returning its
/// [`VelocitySolution`] and mapping any failure to [`Error::Velocity`].
pub fn solve_velocity(
    source: &dyn ObservableEphemerisSource,
    observations: &[VelocityObservation],
    receiver_ecef_m: [f64; 3],
    t_rx_j2000_s: f64,
    options: VelocitySolveOptions,
) -> Result<VelocitySolution> {
    sidereon_core::velocity::solve(source, observations, receiver_ecef_m, t_rx_j2000_s, options)
        .map_err(Error::Velocity)
}

/// Solve a static multi-epoch float RTK baseline.
///
/// Prefer this typed-config form for new Rust callers. It delegates to the
/// lower-level positional [`solve_rtk_float`] function, preserving the exact
/// core solver path and error mapping.
///
/// The solution is a baseline, not a receiver position:
/// [`FloatBaselineSolution::baseline_m`] is the rover-minus-base ECEF/ITRF
/// vector in metres, so the rover is at `config.base_ecef_m` plus it. The
/// result has no geodetic position.
///
/// ```
/// use sidereon::{
///     rtk_filter::{FloatSolveOpts, MeasModel, StochasticModel},
///     RtkFloatConfig,
/// };
///
/// let epochs = Vec::new();
/// let ambiguity_ids = Vec::<String>::new();
/// let model = MeasModel {
///     code_sigma_m: 0.3,
///     phase_sigma_m: 0.003,
///     sagnac: true,
///     stochastic: StochasticModel::Rtklib,
/// };
/// let opts = FloatSolveOpts {
///     position_tol_m: 1.0e-4,
///     ambiguity_tol_m: 1.0e-4,
///     max_iterations: 1,
/// };
/// let config = RtkFloatConfig::new(&epochs, [0.0; 3], &ambiguity_ids, &model, opts);
///
/// assert!(matches!(
///     sidereon::solve_rtk_float_with(config),
///     Err(sidereon::Error::RtkFloat(_))
/// ));
/// ```
pub fn solve_rtk_float_with(config: RtkFloatConfig<'_>) -> Result<FloatBaselineSolution> {
    solve_rtk_float(
        config.epochs,
        config.base_ecef_m,
        config.ambiguity_ids,
        config.initial_baseline_m,
        config.model,
        config.options,
        config.receiver_antenna_corrections,
    )
}

/// Lower-level positional form for a static multi-epoch float RTK baseline.
///
/// New Rust callers should prefer [`solve_rtk_float_with`] with
/// [`RtkFloatConfig`] so units and frame semantics are attached to named fields.
/// `base` is the known base receiver ECEF/ITRF position in metres.
/// `initial_baseline_m` is the rover-minus-base ECEF/ITRF baseline seed in
/// metres. `epochs` contain normalized double-difference code and carrier-phase
/// rows in metres; `ambiguity_ids` names the float ambiguity state columns.
/// Receiver antenna corrections are applied only when `Some(_)`; `None` is the
/// explicit no-correction case.
///
/// This function is kept for existing bindings and delegates to
/// [`sidereon_core::rtk_filter::solve_float_baseline`], returning its
/// [`FloatBaselineSolution`] and mapping any failure to [`Error::RtkFloat`].
pub fn solve_rtk_float(
    epochs: &[Epoch],
    base: [f64; 3],
    ambiguity_ids: &[String],
    initial_baseline_m: [f64; 3],
    model: &MeasModel,
    opts: FloatSolveOpts,
    receiver_antenna_corrections: Option<&ReceiverAntennaCorrections>,
) -> Result<FloatBaselineSolution> {
    sidereon_core::rtk_filter::solve_float_baseline(
        epochs,
        base,
        ambiguity_ids,
        initial_baseline_m,
        model,
        opts,
        receiver_antenna_corrections,
    )
    .map_err(Error::RtkFloat)
}

/// Solve a static fixed RTK baseline with residual validation/FDE.
///
/// Prefer this typed-config form for new Rust callers. It delegates to the
/// lower-level positional [`solve_rtk_fixed`] function, preserving the exact
/// core solver path and error mapping.
///
/// The integer-fixed rover-minus-base ECEF/ITRF baseline in metres is
/// [`rtk_filter::FixedBaselineSolution::baseline_m`] in the returned
/// [`ValidatedFixedBaselineSolution::fixed_solution`], so the rover is at
/// `config.base_ecef_m` plus it. `float_solution.baseline_m` is the float
/// baseline the integers were fixed from. The result has no geodetic position.
pub fn solve_rtk_fixed_with(config: RtkFixedConfig<'_>) -> Result<ValidatedFixedBaselineSolution> {
    solve_rtk_fixed(
        config.epochs,
        config.base_ecef_m,
        config.initial_ambiguities,
        config.initial_baseline_m,
        config.model,
        config.options,
        config.receiver_antenna_corrections,
    )
}

/// Lower-level positional form for a static fixed RTK baseline with residual
/// validation/FDE.
///
/// New Rust callers should prefer [`solve_rtk_fixed_with`] with
/// [`RtkFixedConfig`] so units and frame semantics are attached to named fields.
/// `base` is the known base receiver ECEF/ITRF position in metres.
/// `initial_baseline_m` is the rover-minus-base ECEF/ITRF baseline seed in
/// metres. `initial_ambiguities` supplies ambiguity ids, satellite mapping,
/// wavelengths, and offsets for the integer search; wavelengths and offsets are
/// in metres and fixed ambiguity decisions are reported in carrier cycles and
/// metres. Receiver antenna corrections are applied only when `Some(_)`;
/// `None` is the explicit no-correction case.
///
/// This function is kept for existing bindings and delegates to
/// [`sidereon_core::rtk_filter::solve_fixed_baseline_validated`], returning its
/// [`ValidatedFixedBaselineSolution`] and mapping any failure to
/// [`Error::RtkFixed`].
pub fn solve_rtk_fixed(
    epochs: &[Epoch],
    base: [f64; 3],
    initial_ambiguities: AmbiguitySet,
    initial_baseline_m: [f64; 3],
    model: &MeasModel,
    opts: ValidatedFixedSolveOpts,
    receiver_antenna_corrections: Option<&ReceiverAntennaCorrections>,
) -> Result<ValidatedFixedBaselineSolution> {
    sidereon_core::rtk_filter::solve_fixed_baseline_validated(
        epochs,
        base,
        initial_ambiguities,
        initial_baseline_m,
        model,
        opts,
        receiver_antenna_corrections,
    )
    .map_err(Error::RtkFixed)
}

/// Solve a static multi-epoch float PPP arc.
///
/// Prefer this typed-config form for new Rust callers. It delegates to the
/// lower-level positional [`solve_ppp_float`] function, preserving the exact core
/// solver path and error mapping.
///
/// [`FloatSolution::position_m`] is the static receiver position in ECEF/ITRF
/// metres. The result has no geodetic position or DOP.
pub fn solve_ppp_float_with(config: PppFloatConfig<'_>) -> Result<FloatSolution> {
    solve_ppp_float(
        config.source,
        config.epochs,
        config.initial_state,
        config.solve,
    )
}

/// Lower-level positional form for a static multi-epoch float PPP arc.
///
/// New Rust callers should prefer [`solve_ppp_float_with`] with
/// [`PppFloatConfig`] so units and frame semantics are attached to named fields.
/// `source` supplies satellite ECEF/ITRF positions in metres and clocks in
/// seconds. `epochs` contain ionosphere-free code and carrier phase in metres.
/// `initial_state.position_m` is ECEF/ITRF metres; receiver clocks, carrier
/// ambiguities, and zenith tropospheric delay are represented in metres.
///
/// This function is kept for existing bindings and delegates to
/// [`sidereon_core::precise_positioning::solve_float_epochs`], returning its
/// [`FloatSolution`] and mapping any failure to [`Error::PppFloat`].
pub fn solve_ppp_float(
    source: &dyn ObservableEphemerisSource,
    epochs: &[FloatEpoch],
    initial_state: FloatState,
    config: FloatSolveConfig,
) -> Result<FloatSolution> {
    sidereon_core::precise_positioning::solve_float_epochs(source, epochs, initial_state, config)
        .map_err(Error::PppFloat)
}

/// Search integer ambiguities from a float PPP solution and re-solve with them
/// held fixed.
///
/// Prefer this typed-config form for new Rust callers. It delegates to the
/// lower-level positional [`solve_ppp_fixed`] function, preserving the exact core
/// solver path and error mapping.
///
/// [`FixedSolution::position_m`] is the static receiver position in ECEF/ITRF
/// metres with the integer ambiguities held. The result has no geodetic
/// position or DOP.
pub fn solve_ppp_fixed_with(config: PppFixedConfig<'_>) -> Result<FixedSolution> {
    solve_ppp_fixed(
        config.source,
        config.epochs,
        config.float_solution,
        config.solve,
    )
}

/// Lower-level positional form for static integer-fixed PPP.
///
/// New Rust callers should prefer [`solve_ppp_fixed_with`] with
/// [`PppFixedConfig`] so units and frame semantics are attached to named fields.
/// `source` and `epochs` must describe the same static ECEF/ITRF arc used to
/// produce `float_solution`. Ambiguity wavelengths and offsets in `config` are
/// metres; integer decisions in the returned solution are reported in carrier
/// cycles and converted metres.
///
/// This function is kept for existing bindings and delegates to
/// [`sidereon_core::precise_positioning::solve_fixed_from_float`], returning its
/// [`FixedSolution`] and mapping any failure to [`Error::PppFixed`].
pub fn solve_ppp_fixed(
    source: &dyn ObservableEphemerisSource,
    epochs: &[FloatEpoch],
    float_solution: FloatSolution,
    config: FixedSolveConfig,
) -> Result<FixedSolution> {
    sidereon_core::precise_positioning::solve_fixed_from_float(
        source,
        epochs,
        float_solution,
        config,
    )
    .map_err(Error::PppFixed)
}

#[cfg(all(test, sidereon_repo_tests))]
mod tests {
    use super::*;
    use sidereon_core::positioning::{Corrections, KlobucharCoeffs, Observation, SurfaceMet};
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    // A tiny real SP3 product: five GPS satellites at coincident positions over
    // eleven epochs. It parses cleanly but is geometrically degenerate, so any SPP
    // solve against it fails. Reused from the core parity fixtures.
    const DEGENERATE_SP3: &[u8] =
        include_bytes!("../../sidereon-core/tests/fixtures/sp3/degenerate_coincident_5sat.sp3");
    const ANTEX_TEXT: &str =
        include_str!("../../sidereon-core/tests/fixtures/antex/igs20_wettzell_trim.atx");
    const RINEX_NAV_TEXT: &str =
        include_str!("../../sidereon-core/tests/fixtures/nav/ESBC00DNK_R_20201770000_01D_MN.rnx");
    const RINEX_OBS_TEXT: &str = include_str!(
        "../../sidereon-core/tests/fixtures/obs/ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx"
    );
    const RINEX_CLOCK_TEXT: &str =
        include_str!("../../sidereon-core/tests/fixtures/clk/synthetic_rinex_clock.clk");
    const BIAS_BYTES: &[u8] =
        include_bytes!("../../sidereon-core/tests/fixtures/bias/made_up_osb_202606.bia");
    const DCB_BYTES: &[u8] =
        include_bytes!("../../sidereon-core/tests/fixtures/bias/made_up_p1c1_202606.dcb");
    const CRINEX_TEXT: &str = include_str!(
        "../../sidereon-core/tests/fixtures/obs/ESBC00DNK_R_20201770000_01D_30S_MO_trim.crx"
    );
    const STATIONS_TLE: &str =
        include_str!("../../sidereon-core/tests/fixtures/celestrak/stations.tle");
    const REAL_SSRA02IGS0_1060_FRAME_HEX: &str =
        include_str!("../../sidereon-core/tests/fixtures/ssr/SSRA02IGS0_2026181234930_1060.hex");

    fn fixture_path(parts: &[&str]) -> PathBuf {
        let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../sidereon-core/tests/fixtures");
        for part in parts {
            path.push(part);
        }
        path
    }

    fn station_tle(name: &str) -> tca::TcaTle<'static> {
        let mut lines = STATIONS_TLE.lines();
        while let Some(object_name) = lines.next() {
            let Some(line1) = lines.next() else {
                break;
            };
            let Some(line2) = lines.next() else {
                break;
            };
            if object_name.trim() == name {
                return tca::TcaTle::new(line1, line2);
            }
        }
        panic!("missing station TLE {name}");
    }

    fn norm3(v: [f64; 3]) -> f64 {
        (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
    }

    fn hex_bytes(hex: &str) -> Vec<u8> {
        let compact: String = hex.chars().filter(|c| c.is_ascii_hexdigit()).collect();
        assert_eq!(compact.len() % 2, 0);
        compact
            .as_bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|chunk| {
                let hi = (chunk[0] as char).to_digit(16).unwrap();
                let lo = (chunk[1] as char).to_digit(16).unwrap();
                ((hi << 4) | lo) as u8
            })
            .collect()
    }

    fn rtk_model() -> MeasModel {
        MeasModel {
            code_sigma_m: 0.3,
            phase_sigma_m: 0.003,
            sagnac: true,
            stochastic: rtk_filter::StochasticModel::Rtklib,
        }
    }

    fn rtk_float_options() -> FloatSolveOpts {
        FloatSolveOpts {
            position_tol_m: 1.0e-4,
            ambiguity_tol_m: 1.0e-4,
            max_iterations: 1,
        }
    }

    fn rtk_fixed_options() -> rtk_filter::ValidatedFixedSolveOpts {
        rtk_filter::ValidatedFixedSolveOpts {
            float: rtk_float_options(),
            fixed: rtk_filter::FixedSolveOpts {
                position_tol_m: 1.0e-4,
                ambiguity_tol_m: 1.0e-4,
                max_iterations: 1,
                ratio_threshold: 3.0,
                partial_ambiguity_resolution: false,
                partial_min_ambiguities: 4,
            },
            residual: rtk_filter::ResidualValidationOpts {
                threshold_sigma: None,
                max_exclusions: 0,
            },
        }
    }

    fn ppp_float_solve_config() -> FloatSolveConfig {
        let weights = precise_positioning::MeasurementWeights {
            code: 1.0,
            phase: 100.0,
            elevation_weighting: false,
        };
        let tropo = precise_positioning::TroposphereOptions::disabled();
        let corrections = precise_positioning::RangeCorrections::disabled();
        let mut opts = precise_positioning::FloatSolveOptions::default();
        opts.max_iterations = 1;
        opts.position_tolerance_m = 1.0e-4;
        opts.clock_tolerance_m = 1.0e-4;
        opts.ambiguity_tolerance_m = 1.0e-4;
        opts.ztd_tolerance_m = 1.0e-4;
        let mut config = FloatSolveConfig::new(
            weights,
            tropo,
            corrections.clone(),
            opts,
            None,
            false,
            false,
        );
        config.weights = weights;
        config.tropo = tropo;
        config.corrections = corrections;
        config.opts = opts;
        config.elevation_cutoff_deg = None;
        config.residual_screen = false;
        config.estimate_residual_ionosphere = false;
        config
    }

    fn ppp_fixed_solve_config() -> FixedSolveConfig {
        let float = ppp_float_solve_config();
        let mut ambiguity = precise_positioning::FixedAmbiguityOptions::new(3.0);
        ambiguity.wavelengths_m = BTreeMap::new();
        ambiguity.offsets_m = BTreeMap::new();
        ambiguity.ratio_threshold = 3.0;
        let mut config = FixedSolveConfig::new(
            float.weights,
            float.tropo,
            float.corrections.clone(),
            float.opts,
            None,
            ambiguity.clone(),
            false,
        );
        config.weights = float.weights;
        config.tropo = float.tropo;
        config.corrections = float.corrections;
        config.opts = float.opts;
        config.elevation_cutoff_deg = None;
        config.ambiguity = ambiguity;
        config.estimate_residual_ionosphere = false;
        config
    }

    fn empty_ppp_state() -> FloatState {
        FloatState {
            position_m: [0.0; 3],
            clocks_m: Vec::new(),
            ambiguities_m: BTreeMap::new(),
            ztd_m: 0.0,
            tropo_gradient_north_m: 0.0,
            tropo_gradient_east_m: 0.0,
            residual_ionosphere_m: BTreeMap::new(),
        }
    }

    fn empty_ppp_float_solution() -> FloatSolution {
        FloatSolution {
            position_m: [0.0; 3],
            position_covariance: sidereon_core::dop::PositionCovariance {
                ecef_m2: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                enu_m2: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            },
            formal_position_covariance: sidereon_core::dop::PositionCovariance {
                ecef_m2: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                enu_m2: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            },
            posterior_variance_factor: 1.0,
            posterior_variance_factor_estimated: true,
            position_covariance_scale_factor: 1.0,
            temporal_position_covariance: sidereon_core::dop::PositionCovariance {
                ecef_m2: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                enu_m2: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            },
            temporal_position_covariance_scale_factor: 1.0,
            temporal_correlation: sidereon_core::precise_positioning::TemporalCorrelationSummary {
                lag1_autocorrelation: 0.0,
                decorrelation_time_epochs: 0.0,
                decorrelation_time_s: None,
                nominal_sample_count: 0,
                effective_sample_count: 0.0,
                variance_inflation_factor: 1.0,
                arcs_used: 0,
            },
            epoch_clocks_m: Vec::new(),
            ambiguities_m: BTreeMap::new(),
            residual_ionosphere_m: BTreeMap::new(),
            ztd_residual_m: None,
            tropo_gradient_north_m: None,
            tropo_gradient_east_m: None,
            tropo_gradient_covariance_m2: None,
            formal_tropo_gradient_covariance_m2: None,
            residuals_m: Vec::new(),
            used_sats: Vec::new(),
            iterations: 0,
            converged: false,
            status: precise_positioning::FloatStatus::MaxIterations,
            code_rms_m: 0.0,
            phase_rms_m: 0.0,
            weighted_rms_m: 0.0,
            ssr_bias_exclusions: Vec::new(),
            unplaced_observations: Vec::new(),
            solved_epoch_indices: Vec::new(),
            residual_screen: false,
            solve_options: sidereon_core::precise_positioning::FloatSolveOptions::default(),
            residual_screen_removals: Vec::new(),
        }
    }

    #[test]
    fn load_sp3_parses_a_precise_product() {
        let sp3 = load_sp3(DEGENERATE_SP3).expect("the fixture parses");
        assert_eq!(sp3.epoch_count(), 11);
        assert_eq!(sp3.satellites().len(), 5);
    }

    #[test]
    fn load_sp3_surfaces_parse_errors() {
        let err = load_sp3(b"not an sp3 file").unwrap_err();
        assert!(matches!(err, Error::Sp3(_)));
        assert!(err.to_string().contains("SP3 parse failed"));
        // The core parse message is preserved as the error source.
        assert!(std::error::Error::source(&err).is_some());
    }

    #[test]
    fn gzip_file_reader_decodes_all_members_and_rejects_an_incomplete_later_member() {
        use flate2::write::GzEncoder;
        use flate2::Compression;
        use std::io::Write;

        fn member(content: &[u8]) -> Vec<u8> {
            let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
            encoder.write_all(content).unwrap();
            encoder.finish().unwrap()
        }

        fn with_comment(mut archive: Vec<u8>, comment: &[u8]) -> Vec<u8> {
            archive[3] |= 0x10;
            archive.splice(10..10, comment.iter().copied().chain([0]));
            archive
        }

        let first = member(b"first member\n");
        let second = member(b"second member\n");
        let path = std::env::temp_dir().join(format!(
            "sidereon-concatenated-gzip-{}.gz",
            std::process::id()
        ));

        let mut complete = first.clone();
        complete.extend_from_slice(&second);
        std::fs::write(&path, &complete).unwrap();
        assert_eq!(
            read_maybe_gzip(&path).unwrap(),
            b"first member\nsecond member\n"
        );

        let long_comment = with_comment(member(b"long comment\n"), &vec![b'c'; 70_000]);
        std::fs::write(&path, &long_comment).unwrap();
        assert_eq!(read_maybe_gzip(&path).unwrap(), b"long comment\n");

        let mut junk_tailed = complete.clone();
        junk_tailed.extend_from_slice(b"not another gzip member");
        std::fs::write(&path, &junk_tailed).unwrap();
        assert!(matches!(read_maybe_gzip(&path), Err(Error::Io(_))));

        complete.pop();
        std::fs::write(&path, &complete).unwrap();
        assert!(matches!(read_maybe_gzip(&path), Err(Error::Io(_))));

        std::fs::write(&path, b"1234").unwrap();
        assert_eq!(read_file_bounded(&path, 4).unwrap(), b"1234");
        let error = read_file_bounded(&path, 3).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
        assert!(error.to_string().contains("3-byte input limit"));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn product_ingestion_wrappers_parse_fixture_products() {
        let antex = parse_antex(ANTEX_TEXT).expect("parse ANTEX fixture");
        assert!(!antex.antennas.is_empty());
        let loaded_antex =
            load_antex(fixture_path(&["antex", "igs20_wettzell_trim.atx"])).expect("load ANTEX");
        assert_eq!(loaded_antex.antennas.len(), antex.antennas.len());

        let nav = parse_rinex_nav(RINEX_NAV_TEXT).expect("parse RINEX NAV fixture");
        assert!(!nav.records().is_empty() || !nav.glonass_records().is_empty());
        let loaded_nav =
            load_rinex_nav(fixture_path(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]))
                .expect("load RINEX NAV");
        assert_eq!(loaded_nav.records().len(), nav.records().len());
        assert_eq!(
            loaded_nav.glonass_records().len(),
            nav.glonass_records().len()
        );

        let obs = parse_rinex_obs(RINEX_OBS_TEXT).expect("parse RINEX OBS fixture");
        assert!(!obs.epochs().is_empty());
        let loaded_obs = load_rinex_obs(fixture_path(&[
            "obs",
            "ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx",
        ]))
        .expect("load RINEX OBS");
        assert_eq!(loaded_obs.epochs().len(), obs.epochs().len());

        let clock = parse_rinex_clock(RINEX_CLOCK_TEXT).expect("parse RINEX clock fixture");
        assert!(!clock.series_rows().is_empty());
        let loaded_clock = load_rinex_clock(fixture_path(&["clk", "synthetic_rinex_clock.clk"]))
            .expect("load RINEX clock");
        assert_eq!(loaded_clock.series_rows().len(), clock.series_rows().len());
        let lossy_clock = parse_rinex_clock_lossy("AS malformed\n");
        assert!(lossy_clock.series_rows().is_empty());
        let loaded_lossy_clock =
            load_rinex_clock_lossy(fixture_path(&["clk", "synthetic_rinex_clock.clk"]))
                .expect("load lossy RINEX clock");
        assert_eq!(
            loaded_lossy_clock.series_rows().len(),
            clock.series_rows().len()
        );

        let bias = parse_bias_sinex(BIAS_BYTES).expect("parse Bias-SINEX fixture");
        assert_eq!(bias.records().len(), 400);
        let loaded_bias = load_bias_sinex(fixture_path(&["bias", "made_up_osb_202606.bia.gz"]))
            .expect("load gzip Bias-SINEX");
        assert_eq!(loaded_bias.records(), bias.records());
        let lossy_bias = parse_bias_sinex_lossy(BIAS_BYTES).expect("lossy Bias-SINEX parse");
        assert_eq!(lossy_bias.value.records().len(), bias.records().len());
        for policy in [
            sidereon_core::bias::BiasReadPolicy::Strict,
            sidereon_core::bias::BiasReadPolicy::Lenient,
        ] {
            let parsed = parse_bias_sinex_lossy_with_policy(BIAS_BYTES, policy)
                .expect("Bias-SINEX parse under a policy");
            assert_eq!(parsed.value.records(), bias.records());
            let loaded = load_bias_sinex_with_policy(
                fixture_path(&["bias", "made_up_osb_202606.bia"]),
                policy,
            )
            .expect("load Bias-SINEX under a policy");
            assert_eq!(loaded.records(), bias.records());
            let loaded_lossy = load_bias_sinex_lossy_with_policy(
                fixture_path(&["bias", "made_up_osb_202606.bia"]),
                policy,
            )
            .expect("load Bias-SINEX under a policy with diagnostics");
            assert_eq!(loaded_lossy.value.records(), bias.records());
        }

        let dcb = parse_code_dcb(DCB_BYTES, None).expect("parse CODE DCB fixture");
        assert_eq!(dcb.records().len(), 65);
        let loaded_dcb = load_code_dcb(fixture_path(&["bias", "made_up_p1c1_202606.dcb"]), None)
            .expect("load CODE DCB");
        assert_eq!(loaded_dcb.records().len(), dcb.records().len());
        let lossy_dcb =
            load_code_dcb_lossy(fixture_path(&["bias", "made_up_p1c1_202606.dcb"]), None)
                .expect("load lossy CODE DCB");
        assert_eq!(lossy_dcb.value.records().len(), dcb.records().len());
        for policy in [
            sidereon_core::bias::BiasReadPolicy::Strict,
            sidereon_core::bias::BiasReadPolicy::Lenient,
        ] {
            let parsed = parse_code_dcb_with_policy(DCB_BYTES, None, policy)
                .expect("CODE DCB parse under a policy");
            assert_eq!(parsed.records(), dcb.records());
            let parsed_lossy = parse_code_dcb_lossy_with_policy(DCB_BYTES, None, policy)
                .expect("CODE DCB parse under a policy with diagnostics");
            assert_eq!(parsed_lossy.value.records(), dcb.records());
            let loaded = load_code_dcb_with_policy(
                fixture_path(&["bias", "made_up_p1c1_202606.dcb"]),
                None,
                policy,
            )
            .expect("load CODE DCB under a policy");
            assert_eq!(loaded.records(), dcb.records());
            let loaded_lossy = load_code_dcb_lossy_with_policy(
                fixture_path(&["bias", "made_up_p1c1_202606.dcb"]),
                None,
                policy,
            )
            .expect("load CODE DCB under a policy with diagnostics");
            assert_eq!(loaded_lossy.value.records(), dcb.records());
        }
        // A generated title with an unknown time-system label: strict refuses,
        // lenient reads the row with no time scale.
        let unknown = b"# DCB P1-C1 2026-06 XYZ\nG01                           0.626       0.000\n";
        assert!(parse_code_dcb_with_policy(
            unknown,
            None,
            sidereon_core::bias::BiasReadPolicy::Strict
        )
        .is_err());
        let lenient =
            parse_code_dcb_with_policy(unknown, None, sidereon_core::bias::BiasReadPolicy::Lenient)
                .expect("lenient CODE DCB parse");
        assert_eq!(lenient.records().len(), 1);
        assert_eq!(lenient.time_scale(), None);

        let decoded = decode_crinex(CRINEX_TEXT).expect("decode CRINEX fixture");
        assert!(decoded.contains("RINEX VERSION / TYPE"));
        let encoded = encode_crinex(&decoded).expect("encode decoded RINEX fixture");
        let round_tripped = decode_crinex(&encoded).expect("decode encoded CRINEX fixture");
        assert_eq!(round_tripped, decoded);
        let loaded_decoded = load_crinex(fixture_path(&[
            "obs",
            "ESBC00DNK_R_20201770000_01D_30S_MO_trim.crx",
        ]))
        .expect("load CRINEX");
        assert_eq!(loaded_decoded, decoded);
    }

    #[test]
    fn ssr_store_from_rtcm_ingests_real_combined_orbit_clock_frame() {
        let week = sidereon_core::astro::time::model::GnssWeekTow::new(
            sidereon_core::astro::time::model::TimeScale::Gpst,
            2425,
            344_970.0,
        )
        .expect("valid week");
        let bytes = hex_bytes(REAL_SSRA02IGS0_1060_FRAME_HEX);
        let ingest = ssr_store_from_rtcm(&bytes, week);
        assert!(ingest.is_complete(), "{ingest:?}");
        let strict = ssr_store_from_rtcm_strict(&bytes, week).expect("ingest real SSR frame");

        // RTKLIB demo5 `decode_rtcm3` of the same frame: the `ssra02_1060` G30 point of
        // the RTKLIB SSR oracle, with `deph` (radial, along, cross) as deltas to subtract
        // and `dclk[0]` as decoded.
        let (iode, deph_m, dclk_m) = rtklib_ssra02_1060_g30();
        assert_eq!(iode, 90);
        for store in [&ingest.store, &strict] {
            let sat = GnssSatelliteId::new(GnssSystem::Gps, 30).expect("valid satellite");
            let orbit = store.orbit(sat).expect("G30 orbit correction");
            let clock = store.clock(sat).expect("G30 clock correction");
            assert_eq!(orbit.iode, iode);
            // The store holds deltas to add: RTKLIB's orbit words negated, its clock as is.
            assert_eq!(orbit.radial_m.to_bits(), (-deph_m[0]).to_bits());
            assert_eq!(orbit.along_m.to_bits(), (-deph_m[1]).to_bits());
            assert_eq!(orbit.cross_m.to_bits(), (-deph_m[2]).to_bits());
            assert_eq!(clock.c0_m.to_bits(), dclk_m.to_bits());
        }
    }

    /// IODE, `deph` and `dclk[0]` of the `ssra02_1060` G30 point in
    /// `ssr/rtklib_satpos_ssr_oracle.json`, written by RTKLIB demo5 `75a2e562`.
    fn rtklib_ssra02_1060_g30() -> (u32, [f64; 3], f64) {
        let text = std::fs::read_to_string(fixture_path(&["ssr", "rtklib_satpos_ssr_oracle.json"]))
            .expect("read RTKLIB SSR oracle");
        let oracle: serde_json::Value =
            serde_json::from_str(&text).expect("parse RTKLIB SSR oracle");
        assert_eq!(
            oracle["provenance"]["commit"].as_str(),
            Some("75a2e56275485b21a67bd35bc94bbeb8936e1a74")
        );
        let point = oracle["points"]
            .as_array()
            .expect("RTKLIB SSR points")
            .iter()
            .find(|point| {
                point[0].as_str() == Some("ssra02_1060") && point[1].as_str() == Some("G30")
            })
            .expect("ssra02_1060 G30 point");
        let corrections = &point[4];
        let iode = u32::try_from(point[3].as_u64().expect("iode")).expect("iode fits u32");
        (
            iode,
            [
                hex_f64(&corrections[0]),
                hex_f64(&corrections[1]),
                hex_f64(&corrections[2]),
            ],
            hex_f64(&corrections[3]),
        )
    }

    /// A binary64 written as its 16 hexadecimal digits.
    fn hex_f64(value: &serde_json::Value) -> f64 {
        let digits = value.as_str().expect("hex bits");
        assert_eq!(digits.len(), 16, "{digits}");
        f64::from_bits(u64::from_str_radix(digits, 16).expect("hex bits"))
    }

    /// `jd_tt` of the UTC label `[year, month, day, hour, minute]` and `second` in
    /// `erfa_tt.json`, written by ERFA 2.0.1.
    fn erfa_jd_tt(label: [i64; 5], second: f64) -> f64 {
        let text =
            std::fs::read_to_string(fixture_path(&["erfa_tt.json"])).expect("read ERFA TT fixture");
        let fixture: serde_json::Value =
            serde_json::from_str(&text).expect("parse ERFA TT fixture");
        assert_eq!(fixture["provenance"]["erfa"].as_str(), Some("2.0.1"));
        let field = |name: &str| {
            fixture["fields"]
                .as_array()
                .expect("ERFA TT fields")
                .iter()
                .position(|field| field.as_str() == Some(name))
                .unwrap_or_else(|| panic!("no ERFA TT field {name}"))
        };
        let (utc_label, jd_tt) = (field("utc_label"), field("jd_tt"));
        let instant = fixture["instants"]
            .as_array()
            .expect("ERFA TT instants")
            .iter()
            .find(|instant| {
                let stored = &instant[utc_label];
                (0..5).all(|i| stored[i].as_i64() == Some(label[i]))
                    && hex_f64(&stored[5]).to_bits() == second.to_bits()
            })
            .unwrap_or_else(|| panic!("no ERFA TT instant {label:?} {second}"));
        hex_f64(&instant[jd_tt])
    }

    /// The reading variant applies every readable frame and accounts for the
    /// bytes it passed over; the strict variant refuses them.
    #[test]
    fn ssr_store_from_rtcm_reads_what_it_can_and_accounts_for_the_rest() {
        let week = sidereon_core::astro::time::model::GnssWeekTow::new(
            sidereon_core::astro::time::model::TimeScale::Gpst,
            2425,
            344_970.0,
        )
        .expect("valid week");
        let frame = hex_bytes(REAL_SSRA02IGS0_1060_FRAME_HEX);
        let mut corrupted = frame.clone();
        let last = corrupted.len() - 1;
        corrupted[last] ^= 0x01;
        // A 1060 frame whose body ends after its message number.
        let truncated = sidereon_core::rtcm::encode_frame(&[0x42, 0x40]).expect("frame");

        let mut bytes = vec![0x00];
        bytes.extend_from_slice(&corrupted);
        bytes.extend_from_slice(&truncated);
        bytes.extend_from_slice(&frame);
        bytes.extend_from_slice(&frame[..frame.len() - 1]);

        let ingest = ssr_store_from_rtcm(&bytes, week);
        let sat = GnssSatelliteId::new(GnssSystem::Gps, 30).expect("valid satellite");
        assert!(
            ingest.store.orbit(sat).is_some(),
            "the good frame is applied"
        );
        assert!(!ingest.is_complete());
        assert!(ingest.diagnostics.crc_failures >= 1);
        assert!(ingest.diagnostics.resync_bytes >= 1 + corrupted.len() + frame.len() - 1);
        assert_eq!(ingest.diagnostics.skipped_frames.len(), 1);
        assert_eq!(
            ingest.diagnostics.skipped_frames[0].message_number,
            Some(1060)
        );
        assert!(ingest.trailing_partial_frame_len >= frame.len() - 1);
        assert!(ingest.ingest_refusals.is_empty());

        for bytes in [bytes.clone(), frame[..frame.len() - 1].to_vec()] {
            assert!(ssr_store_from_rtcm_strict(&bytes, week).is_err());
        }
    }

    fn ssr_receiver_week(
        scale: sidereon_core::astro::time::model::TimeScale,
    ) -> sidereon_core::astro::time::model::GnssWeekTow {
        sidereon_core::astro::time::model::GnssWeekTow::new(scale, 2425, 344_970.0)
            .expect("valid week")
    }

    /// A clean, CRC-framed RTCM 1005 station-coordinates message, built with
    /// the station codec from the coordinates of its quick start.
    fn station_1005_frame() -> Vec<u8> {
        let station = sidereon_core::rtcm::StationCoordinates {
            message_number: 1005,
            reference_station_id: 2003,
            itrf_realization_year: 0,
            gps_indicator: true,
            glonass_indicator: true,
            galileo_indicator: false,
            reference_station_indicator: false,
            ecef_x: 11_446_021_400,
            single_receiver_oscillator: false,
            reserved: false,
            ecef_y: -7_415_136_500,
            quarter_cycle_indicator: 0,
            ecef_z: 12_602_528_900,
            antenna_height: None,
            trailing_bits: Vec::new(),
        };
        let body = station.encode().expect("encode 1005 body");
        let frame = sidereon_core::rtcm::encode_frame(&body).expect("frame 1005 body");
        let decoded = sidereon_core::rtcm::decode_messages(&frame).expect("decode 1005 frame");
        assert_eq!(
            decoded,
            vec![sidereon_core::rtcm::Message::StationCoordinates(station)]
        );
        frame
    }

    /// Compare the G30 and G31 corrections of the real 1060 frame field by
    /// field, every floating-point value by its bits, then the whole store.
    fn assert_same_ssr_corrections(
        expected: &sidereon_core::ssr::SsrCorrectionStore,
        actual: &sidereon_core::ssr::SsrCorrectionStore,
    ) {
        for prn in [30, 31] {
            let sat = GnssSatelliteId::new(GnssSystem::Gps, prn).expect("valid satellite");
            let want = expected.orbit(sat).expect("reference orbit correction");
            let got = actual.orbit(sat).expect("orbit correction");
            for (field, want, got) in [
                ("radial_m", want.radial_m, got.radial_m),
                ("along_m", want.along_m, got.along_m),
                ("cross_m", want.cross_m, got.cross_m),
                ("radial_rate_m_s", want.radial_rate_m_s, got.radial_rate_m_s),
                ("along_rate_m_s", want.along_rate_m_s, got.along_rate_m_s),
                ("cross_rate_m_s", want.cross_rate_m_s, got.cross_rate_m_s),
                (
                    "ref_epoch_j2000_s",
                    want.ref_epoch_j2000_s,
                    got.ref_epoch_j2000_s,
                ),
                (
                    "transmitted_epoch_j2000_s",
                    want.transmitted_epoch_j2000_s,
                    got.transmitted_epoch_j2000_s,
                ),
                (
                    "update_interval_s",
                    want.update_interval_s,
                    got.update_interval_s,
                ),
            ] {
                assert_eq!(got.to_bits(), want.to_bits(), "G{prn} orbit {field}");
            }
            let want = expected.clock(sat).expect("reference clock correction");
            let got = actual.clock(sat).expect("clock correction");
            for (field, want, got) in [
                ("c0_m", want.c0_m, got.c0_m),
                ("c1_m_s", want.c1_m_s, got.c1_m_s),
                ("c2_m_s2", want.c2_m_s2, got.c2_m_s2),
                (
                    "ref_epoch_j2000_s",
                    want.ref_epoch_j2000_s,
                    got.ref_epoch_j2000_s,
                ),
                (
                    "transmitted_epoch_j2000_s",
                    want.transmitted_epoch_j2000_s,
                    got.transmitted_epoch_j2000_s,
                ),
                (
                    "update_interval_s",
                    want.update_interval_s,
                    got.update_interval_s,
                ),
            ] {
                assert_eq!(got.to_bits(), want.to_bits(), "G{prn} clock {field}");
            }
        }
        // The integer and flag fields, and no satellite or model beyond these.
        assert_eq!(actual, expected);
    }

    /// A clean, nonempty RTCM stream need not populate the store: a station
    /// message decodes, the store ignores it successfully, and the ingest is
    /// complete with no correction under either constructor. The store does
    /// not place a non-SSR message in time, so a TAI receiver week changes
    /// nothing.
    #[test]
    fn ssr_store_from_rtcm_completes_a_station_message_with_no_corrections() {
        use sidereon_core::astro::time::model::TimeScale;
        let bytes = station_1005_frame();
        let empty = sidereon_core::ssr::SsrCorrectionStore::new();
        for scale in [TimeScale::Gpst, TimeScale::Tai] {
            let week = ssr_receiver_week(scale);
            let ingest = ssr_store_from_rtcm(&bytes, week);
            assert!(ingest.diagnostics.is_clean(), "{ingest:?}");
            assert_eq!(ingest.trailing_partial_frame_len, 0);
            assert!(ingest.ingest_refusals.is_empty(), "{ingest:?}");
            assert!(ingest.is_complete());
            let strict = ssr_store_from_rtcm_strict(&bytes, week).expect("strict 1005 ingest");
            for store in [&ingest.store, &strict] {
                assert_eq!(store, &empty);
                assert!(store.vtec().is_none());
                for prn in [30, 31] {
                    let sat = GnssSatelliteId::new(GnssSystem::Gps, prn).expect("valid satellite");
                    assert!(store.orbit(sat).is_none());
                    assert!(store.clock(sat).is_none());
                }
            }
        }
    }

    /// A station message beside the real 1060 correction, before or after it,
    /// leaves the stored corrections bit for bit as the core store ingests
    /// them from the 1060 alone. Under a TAI receiver week the store refuses
    /// the 1060, the lenient ingest reports that one refusal and is incomplete,
    /// and the strict ingest fails with the same cause.
    #[test]
    fn ssr_store_from_rtcm_ignores_a_station_message_beside_a_correction() {
        use sidereon_core::astro::time::model::TimeScale;
        let correction = hex_bytes(REAL_SSRA02IGS0_1060_FRAME_HEX);
        let station = station_1005_frame();
        let mut station_first = station.clone();
        station_first.extend_from_slice(&correction);
        let mut correction_first = correction.clone();
        correction_first.extend_from_slice(&station);
        let streams = [&correction, &station_first, &correction_first];

        let messages =
            sidereon_core::rtcm::decode_messages(&correction).expect("decode 1060 frame");
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].message_number(), 1060);

        let week = ssr_receiver_week(TimeScale::Gpst);
        let mut reference = sidereon_core::ssr::SsrCorrectionStore::new();
        reference
            .ingest(&messages[0], week)
            .expect("core ingest of the 1060 frame");
        for bytes in streams {
            let ingest = ssr_store_from_rtcm(bytes, week);
            assert!(ingest.is_complete(), "{ingest:?}");
            assert_same_ssr_corrections(&reference, &ingest.store);
            let strict = ssr_store_from_rtcm_strict(bytes, week).expect("strict ingest");
            assert_same_ssr_corrections(&reference, &strict);
        }

        let tai = ssr_receiver_week(TimeScale::Tai);
        let cause = sidereon_core::ssr::SsrCorrectionStore::new()
            .ingest(&messages[0], tai)
            .expect_err("a TAI receiver week places no SSR epoch");
        assert!(
            matches!(&cause, sidereon_core::Error::Parse(message) if message.contains("TAI")),
            "{cause:?}"
        );
        let empty = sidereon_core::ssr::SsrCorrectionStore::new();
        for bytes in streams {
            let ingest = ssr_store_from_rtcm(bytes, tai);
            assert!(ingest.diagnostics.is_clean(), "{ingest:?}");
            assert_eq!(ingest.trailing_partial_frame_len, 0);
            assert_eq!(ingest.ingest_refusals.len(), 1, "{ingest:?}");
            assert_eq!(ingest.ingest_refusals[0].message_number, 1060);
            assert_eq!(ingest.ingest_refusals[0].error, cause);
            assert!(!ingest.is_complete());
            assert_eq!(ingest.store, empty);
            match ssr_store_from_rtcm_strict(bytes, tai) {
                Err(Error::Ssr(strict_cause)) => assert_eq!(strict_cause, cause),
                other => panic!("strict ingest under a TAI receiver week: {other:?}"),
            }
        }
    }

    /// A frame with nonzero reserved header bits and a recomputed CRC-24Q has
    /// no stray byte, no CRC failure, a body that decodes, nothing after it and
    /// no store refusal, yet it departs from the format. The lenient ingest
    /// reads it and ingests its message as from the clean frame, records the
    /// departure and is incomplete; the strict ingest refuses the frame.
    #[test]
    fn ssr_store_from_rtcm_records_a_departing_frame_as_incomplete() {
        use sidereon_core::astro::time::model::TimeScale;
        use sidereon_core::rtcm::{
            decode_frame, encode_frame_with_reserved, FrameSkip, FrameSkipReason, RtcmDeparture,
            StreamDeparture,
        };

        let week = ssr_receiver_week(TimeScale::Gpst);
        let station = station_1005_frame();
        let correction = hex_bytes(REAL_SSRA02IGS0_1060_FRAME_HEX);
        let messages =
            sidereon_core::rtcm::decode_messages(&correction).expect("decode 1060 frame");
        let mut reference = sidereon_core::ssr::SsrCorrectionStore::new();
        reference
            .ingest(&messages[0], week)
            .expect("core ingest of the 1060 frame");
        let empty = sidereon_core::ssr::SsrCorrectionStore::new();

        for (clean, message_number, expected) in
            [(&station, 1005, &empty), (&correction, 1060, &reference)]
        {
            let frame = decode_frame(clean).expect("clean frame");
            assert_eq!(frame.reserved, 0);
            let departing = encode_frame_with_reserved(frame.body, 1).expect("reframe");
            let reframed = decode_frame(&departing).expect("recomputed CRC-24Q");
            assert_eq!(reframed.reserved, 1);
            assert_eq!(reframed.body, frame.body);
            let departure = RtcmDeparture::FrameReservedBits { reserved: 1 };

            let ingest = ssr_store_from_rtcm(&departing, week);
            assert_eq!(ingest.diagnostics.resync_bytes, 0);
            assert_eq!(ingest.diagnostics.crc_failures, 0);
            assert!(ingest.diagnostics.skipped_frames.is_empty(), "{ingest:?}");
            assert_eq!(
                ingest.diagnostics.departures,
                vec![StreamDeparture {
                    offset: 0,
                    departure: departure.clone(),
                }]
            );
            assert_eq!(ingest.trailing_partial_frame_len, 0);
            assert!(ingest.ingest_refusals.is_empty(), "{ingest:?}");
            assert!(!ingest.diagnostics.is_clean());
            assert!(!ingest.is_complete());
            if message_number == 1060 {
                assert_same_ssr_corrections(expected, &ingest.store);
            } else {
                assert_eq!(&ingest.store, expected);
            }

            let skip = FrameSkip {
                offset: 0,
                message_number: Some(message_number),
                reason: FrameSkipReason::Departure(departure),
            };
            match ssr_store_from_rtcm_strict(&departing, week) {
                Err(Error::Ssr(cause)) => assert_eq!(cause, skip.to_error()),
                other => panic!("strict ingest of a departing {message_number}: {other:?}"),
            }
        }
    }

    /// Clean RTCM 1264 VTEC models at different epochs (30 s apart) and at the
    /// same epoch. Whichever order different epochs arrive in, the store keeps
    /// the newer one: an older model after it is accepted without replacing it,
    /// so the ingest is complete, records no refusal and the strict ingest
    /// succeeds. When two share the latest epoch, the later in the stream wins.
    /// The core store, ingesting the same messages in stream order, keeps the
    /// same model.
    #[test]
    fn ssr_store_from_rtcm_keeps_the_newest_vtec_model() {
        use sidereon_core::astro::time::model::TimeScale;
        use sidereon_core::rtcm::{
            decode_messages, encode_frame, Message, SsrVtecLayer, SsrVtecMessage,
        };

        let model = |epoch_time_s: u32, c00: i16| SsrVtecMessage {
            message_number: 1264,
            igs_ssr_version: None,
            epoch_time_s,
            update_interval: 5,
            multiple_message: false,
            iod_ssr: 3,
            provider_id: 258,
            solution_id: 1,
            quality_indicator: 40,
            layers: vec![SsrVtecLayer {
                height: 45,
                degree: 1,
                order: 1,
                cosine: vec![c00, -150, 75],
                sine: vec![30],
            }],
            trailing_bits: Vec::new(),
        };
        let newer = model(344_970, 1_200);
        let same_epoch = model(344_970, 1_400);
        let older = model(344_940, 800);
        let frame = |message: &SsrVtecMessage| {
            encode_frame(&message.encode().expect("encode 1264 body")).expect("frame 1264 body")
        };
        let week = ssr_receiver_week(TimeScale::Gpst);

        for (first, second, expected) in [
            (&newer, &older, &newer),
            (&older, &newer, &newer),
            (&newer, &same_epoch, &same_epoch),
        ] {
            let mut bytes = frame(first);
            bytes.extend_from_slice(&frame(second));
            let messages = decode_messages(&bytes).expect("decode 1264 frames");
            assert_eq!(
                messages,
                vec![
                    Message::SsrVtec(first.clone()),
                    Message::SsrVtec(second.clone())
                ]
            );
            let mut reference = sidereon_core::ssr::SsrCorrectionStore::new();
            for message in &messages {
                reference
                    .ingest(message, week)
                    .expect("core ingest of a 1264 frame");
            }
            assert_eq!(reference.vtec(), Some(expected));

            let ingest = ssr_store_from_rtcm(&bytes, week);
            assert!(ingest.diagnostics.is_clean(), "{ingest:?}");
            assert_eq!(ingest.trailing_partial_frame_len, 0);
            assert!(ingest.ingest_refusals.is_empty(), "{ingest:?}");
            assert!(ingest.is_complete());
            let strict = ssr_store_from_rtcm_strict(&bytes, week).expect("strict 1264 ingest");
            for store in [&ingest.store, &strict] {
                assert_eq!(store.vtec(), Some(expected));
                assert_eq!(store, &reference);
            }
        }
    }

    /// The real 1060 followed by the same message 30 s earlier, with every
    /// clock term one step higher. The store keeps the corrections of the
    /// second message, which comes last in the stream, though its epoch is
    /// older: a correction is kept by stream order, a VTEC model by epoch. The
    /// stored corrections match, bit for bit, the core store's after ingesting
    /// the second message alone.
    #[test]
    fn ssr_store_from_rtcm_keeps_the_last_correction_per_satellite() {
        use sidereon_core::astro::time::model::TimeScale;
        use sidereon_core::rtcm::{decode_messages, encode_frame, Message};

        let week = ssr_receiver_week(TimeScale::Gpst);
        let correction = hex_bytes(REAL_SSRA02IGS0_1060_FRAME_HEX);
        let messages = decode_messages(&correction).expect("decode 1060 frame");
        let Message::Ssr(real) = &messages[0] else {
            panic!("the 1060 frame decodes to an SSR message: {messages:?}");
        };
        let mut earlier = real.clone();
        earlier.header.epoch_time_s = real
            .header
            .epoch_time_s
            .checked_sub(30)
            .expect("1060 epoch at least 30 s into the week");
        for record in &mut earlier.clock {
            record.c0 += 1;
        }
        let earlier_frame =
            encode_frame(&earlier.encode().expect("encode 1060 body")).expect("frame 1060 body");
        let earlier = Message::Ssr(earlier);
        assert_eq!(
            decode_messages(&earlier_frame).expect("decode re-encoded 1060"),
            vec![earlier.clone()]
        );
        let mut bytes = correction.clone();
        bytes.extend_from_slice(&earlier_frame);

        let mut first_only = sidereon_core::ssr::SsrCorrectionStore::new();
        first_only
            .ingest(&messages[0], week)
            .expect("core ingest of the 1060 frame");
        let mut reference = sidereon_core::ssr::SsrCorrectionStore::new();
        reference
            .ingest(&earlier, week)
            .expect("core ingest of the earlier 1060");
        let mut in_order = first_only.clone();
        in_order
            .ingest(&earlier, week)
            .expect("core ingest of the earlier 1060 after the first");
        assert_eq!(in_order, reference);
        for prn in [30, 31] {
            let sat = GnssSatelliteId::new(GnssSystem::Gps, prn).expect("valid satellite");
            let first = first_only.clock(sat).expect("first clock correction");
            let kept = reference.clock(sat).expect("kept clock correction");
            assert!(kept.transmitted_epoch_j2000_s < first.transmitted_epoch_j2000_s);
            assert_ne!(kept.c0_m.to_bits(), first.c0_m.to_bits(), "G{prn}");
        }

        let ingest = ssr_store_from_rtcm(&bytes, week);
        assert!(ingest.is_complete(), "{ingest:?}");
        assert_same_ssr_corrections(&reference, &ingest.store);
        let strict = ssr_store_from_rtcm_strict(&bytes, week).expect("strict 1060 ingest");
        assert_same_ssr_corrections(&reference, &strict);
    }

    #[test]
    fn product_ingestion_wrappers_map_errors() {
        let err = match parse_rinex_nav("not a RINEX NAV file") {
            Ok(_) => panic!("invalid RINEX NAV unexpectedly parsed"),
            Err(err) => err,
        };
        assert!(matches!(err, Error::RinexNav(_)));
        assert!(std::error::Error::source(&err).is_some());

        // A frame that cannot be read costs only itself: the store keeps the file's other
        // records and reports the frame with its line.
        let nav = match parse_rinex_nav(
            "     4.00           NAVIGATION DATA     M                   RINEX VERSION / TYPE\n\
             XXX                                                         END OF HEADER\n\
             > EPH G01 LNAV\n",
        ) {
            Ok(nav) => nav,
            Err(err) => panic!("one unreadable frame must not fail the file: {err}"),
        };
        assert!(nav.records().is_empty());
        assert_eq!(nav.skipped().len(), 1);
        assert_eq!(nav.skipped()[0].line, 3);

        let err = parse_rinex_obs("not a RINEX OBS file").unwrap_err();
        assert!(matches!(err, Error::RinexObs(_)));
        assert!(std::error::Error::source(&err).is_some());

        let err = parse_rinex_clock("AS malformed").unwrap_err();
        assert!(matches!(err, Error::RinexClock(_)));
        assert!(std::error::Error::source(&err).is_some());

        let err = parse_code_dcb(b"not a DCB file", None).unwrap_err();
        assert!(matches!(err, Error::Bias(_)));
        assert!(std::error::Error::source(&err).is_some());

        let err = decode_crinex("not a CRINEX file\n").unwrap_err();
        assert!(matches!(err, Error::Crinex(_)));
        let rendered = err.to_string();
        assert!(rendered.starts_with("CRINEX decode failed:"), "{rendered}");
        assert!(!rendered.contains("SP3 parse failed"), "{rendered}");
        assert!(std::error::Error::source(&err).is_some());

        let missing = fixture_path(&["missing.nope"]);
        let err = match load_rinex_nav(missing) {
            Ok(_) => panic!("missing RINEX NAV path unexpectedly loaded"),
            Err(err) => err,
        };
        assert!(matches!(err, Error::Io(_)));
        assert!(std::error::Error::source(&err).is_some());
    }

    #[test]
    fn astro_umbrella_reexports_broader_astrodynamics_surface() {
        let budget = astro::rf::LinkBudget {
            eirp_dbw: 0.0,
            fspl_db: 165.0,
            receiver_gt_dbk: -12.0,
            other_losses_db: 3.0,
            required_cn0_dbhz: 35.0,
        };
        assert_eq!(
            astro::rf::link_margin(&budget)
                .expect("valid RF link budget")
                .to_bits(),
            13.599999999999994_f64.to_bits()
        );

        // 2000-01-01 12:00:00 UTC is 64.184 s before J2000.0 TT: ERFA 2.0.1 `eraDtf2d`,
        // `eraUtctai` and `eraTaitt`, with the TT parts summed once.
        let ts =
            astro::time::TimeScales::from_utc(2000, 1, 1, 12, 0, 0.0).expect("valid UTC instant");
        assert_eq!(
            ts.jd_tt.to_bits(),
            erfa_jd_tt([2000, 1, 1, 12, 0], 0.0).to_bits()
        );

        let sun = [149_597_870.7, 0.0, 0.0];
        assert_eq!(
            astro::events::eclipse::status([-7000.0, 0.0, 0.0], sun)
                .expect("valid eclipse geometry"),
            astro::events::eclipse::EclipseStatus::Umbra
        );
        // An orbit normal along the Sun direction puts the Sun 90 degrees above the plane.
        assert_eq!(
            astro::angles::beta_angle([1.0, 0.0, 0.0], sun)
                .expect("valid beta geometry")
                .to_bits(),
            90.0_f64.to_bits()
        );
        let sep = astro::angles::angular_separation_coords(
            (101.287155333, -16.716115861),
            (114.825493028, 5.224993306),
        )
        .expect("valid angular separation");
        assert_eq!(sep.to_bits(), 0x4039_b38c_a210_ed47);
        let pa = astro::angles::position_angle(
            (101.287155333, -16.716115861),
            (114.825493028, 5.224993306),
        )
        .expect("valid position angle");
        assert_eq!(pa.to_bits(), 0x4040_4224_6cc8_f4a4);
        assert!(astro::covariance::symmetric(&[
            [1.0, 0.1, 0.2],
            [0.1, 2.0, 0.3],
            [0.2, 0.3, 3.0]
        ]));

        assert!(core::mem::size_of::<astro::bodies::SunMoon>() > 0);
        assert!(core::mem::size_of::<astro::cdm::CdmKvn>() > 0);
        assert!(core::mem::size_of::<astro::conjunction::ConjunctionState>() > 0);
        assert!(core::mem::size_of::<astro::frames::transforms::TemeStateKm>() > 0);
        assert!(core::mem::size_of::<astro::omm::Omm>() > 0);
        assert!(core::mem::size_of::<astro::tdm::Tdm>() > 0);
    }

    #[test]
    fn ground_site_sun_moon_helpers_reachable_through_facade() {
        let station = GeodeticStationKm {
            latitude_deg: 51.4769,
            longitude_deg: 0.0,
            altitude_km: 0.046,
        };
        // Model accuracy at Greenwich solar transit against Skyfield DE421.
        // The same epoch is covered by analytic_sun_matches_the_montenbruck_series.
        let noon = UtcInstant::from_utc(2024, 6, 20, 12, 1, 42, 0).expect("valid UTC");
        let sun = sun_az_el(&station, noon).expect("sun geometry");
        assert!((sun.elevation_deg - 61.96).abs() < 0.5);

        // Full moon of 2024-04-23 23:49 UTC: nearly fully lit.
        let full = UtcInstant::from_utc(2024, 4, 23, 23, 49, 0, 0).expect("valid UTC");
        let illum = moon_illumination(&station, full).expect("moon illumination");
        assert!(illum.illuminated_fraction > 0.95);
        let moon = moon_az_el(&station, full).expect("moon geometry");
        assert!((350_000.0..410_000.0).contains(&moon.range_km));

        let start = UtcInstant::from_utc(2024, 4, 23, 0, 0, 0, 0).expect("valid UTC");
        let end = UtcInstant::from_utc(2024, 4, 24, 0, 0, 0, 0).expect("valid UTC");
        assert_eq!(
            find_moon_elevation_crossings(&station, start, end, MoonElevationOptions::default())
                .expect("moon crossings")
                .len(),
            2
        );
        assert_eq!(
            find_moon_transits(&station, start, end, 300.0, 1.0)
                .expect("moon transits")
                .len(),
            2
        );

        // The shared Earth-fixed topocentric primitive is exposed too.
        let (_az, el, _range) =
            itrs_to_topocentric([0.0, 0.0, 7000.0], &station).expect("topocentric");
        assert!(el.is_finite());

        let kernel = astro::Spk::from_bytes(include_bytes!(
            "../../sidereon-core/tests/fixtures/bodies/observe_de.bsp"
        ))
        .expect("fixture SPK");
        let observe_time = UtcInstant::from_utc(2024, 1, 1, 0, 0, 0, 0).expect("valid UTC");
        let mars = observe_spk_body(&station, observe_time, &kernel, 4).expect("Mars observation");
        assert!(mars.apparent.right_ascension_deg.is_finite());
        assert!(!mars.reduced);
        let target = Target::Spk {
            kernel: &kernel,
            naif_id: 4,
        };
        let same = observe(&station, observe_time, target, ObserveOptions::default())
            .expect("generic observation");
        assert_eq!(
            same.apparent.right_ascension_deg.to_bits(),
            mars.apparent.right_ascension_deg.to_bits()
        );
        let tod = gcrs_to_true_of_date_matrix(&observe_time.try_time_scales().unwrap())
            .expect("true-of-date matrix");
        assert!(tod[0][0].is_finite());
        let gcrs_state = astro::frames::transforms::TemeStateKm {
            position_km: [7000.0, 100.0, -50.0],
            velocity_km_s: [0.0, 7.5, 0.1],
        };
        let (teme_pos, _) =
            gcrs_to_teme_compute(&gcrs_state, &observe_time.try_time_scales().unwrap(), false)
                .expect("TEME inverse transform");
        assert!(teme_pos.0.is_finite());
    }

    #[test]
    fn root_geodetic_look_angle_and_doppler_helpers_reachable_through_facade() {
        let station = GroundStation {
            latitude_deg: 51.5,
            longitude_deg: -0.1,
            altitude_m: 11.0,
        };
        let datetime = UtcInstant::from_utc(2024, 1, 1, 12, 0, 0, 0).expect("valid UTC");
        let tle = station_tle("ISS (ZARYA)");
        let elements = tle::parse(tle.line1, tle.line2)
            .expect("ISS TLE parses")
            .elements
            .to_element_set()
            .expect("ISS TLE converts to SGP4 elements");
        let look = look_angle(&elements, station, datetime).expect("ISS look angle");
        assert!(look.azimuth_deg.is_finite());
        assert!((-90.0..=90.0).contains(&look.elevation_deg));
        assert!(look.range_km > 100.0);

        let satellite = sgp4::Satellite::from_tle(tle.line1, tle.line2).expect("ISS TLE parses");
        let track = ground_track(&satellite, &[datetime]).expect("ISS ground track");
        assert_eq!(track.len(), 1);
        assert!(track[0].lat_rad.is_finite());
        assert!(track[0].lon_rad.is_finite());

        let ecef = geodetic_to_itrs(51.5, -0.1, 0.011).expect("geodetic to ITRS");
        let geodetic = itrs_to_geodetic_compute(ecef.0, ecef.1, ecef.2).expect("ITRS to geodetic");
        assert!((geodetic.0 - 51.5).abs() < 1.0e-6);
        assert!((geodetic.1 + 0.1).abs() < 1.0e-6);
        let projected = geodetic_from_ecef_proj(ecef.0 * 1000.0, ecef.1 * 1000.0, ecef.2 * 1000.0)
            .expect("projected geodetic");
        assert!((projected[0] + 0.1).abs() < 1.0e-6);
        assert!((projected[1] - 51.5).abs() < 1.0e-6);

        let ts = datetime.try_time_scales().unwrap();
        let shifted = doppler_shift(
            [3700.2112112039954, 2015.9122181206055, 5309.513078070448],
            [-3.398428894395407, 6.869656830559572, -0.239850181126689],
            40.0,
            -74.0,
            0.0,
            &ts,
            437.0e6,
        )
        .expect("Doppler shift");
        assert!(shifted.range_rate_km_s.is_finite());
        assert!(shifted.doppler_hz.is_finite());
    }

    #[test]
    fn tca_shortcut_screens_two_real_tles_over_one_day() {
        let primary_tle = station_tle("ISS (ZARYA)");
        let secondary_tle = station_tle("CSS (TIANHE)");
        let primary = sgp4::Satellite::from_tle(primary_tle.line1, primary_tle.line2)
            .expect("station TLE parses");
        let window = tca::TcaWindow::from_start_and_duration_seconds(
            primary.epoch_jd(),
            sidereon_core::constants::SECONDS_PER_DAY,
        )
        .expect("valid one-day window");
        let mut options = tca::TcaFinderOptions::default();
        options.coarse_step_seconds = 120.0;
        options.time_tolerance_seconds = 1.0e-2;

        let candidates =
            tca::find_tca_candidates_between_tles(primary_tle, secondary_tle, window, options)
                .expect("real TLE TCA search succeeds");
        assert!(!candidates.is_empty());

        let best = candidates
            .iter()
            .min_by(|a, b| a.miss_distance_km.total_cmp(&b.miss_distance_km))
            .expect("candidate set is nonempty");
        assert!(best.tca_seconds_since_window_start > 0.0);
        assert!(best.tca_seconds_since_window_start < sidereon_core::constants::SECONDS_PER_DAY);
        assert!(best.miss_distance_km.is_finite());
        assert!(best.miss_distance_km > 0.0);
        assert!((norm3(best.relative_position_km) - best.miss_distance_km).abs() < 1.0e-9);
        assert!(norm3(best.relative_velocity_km_s) > 0.0);

        let secondaries = [secondary_tle];
        let threshold_km = best.miss_distance_km + 1.0;
        let serial = tca::screen_tca_candidates_from_tle_catalog_serial(
            primary_tle,
            &secondaries,
            window,
            threshold_km,
            options,
        )
        .expect("serial real TLE screening succeeds");
        let parallel = tca::screen_tca_candidates_from_tle_catalog_parallel(
            primary_tle,
            &secondaries,
            window,
            threshold_km,
            options,
        )
        .expect("parallel real TLE screening succeeds");

        assert_eq!(serial, parallel);
        assert!(!serial.is_empty());
        assert!(serial.iter().all(|hit| hit.secondary_index == 0));
        assert!(serial
            .iter()
            .all(|hit| hit.candidate.miss_distance_km <= threshold_km));

        let pc_options = tca::TcaPcOptions::with_default_covariance(
            0.020,
            astro::conjunction::PcMethod::Alfano2005,
        );
        let conjunctions = tca::find_tca_conjunctions_between_tles(
            primary_tle,
            secondary_tle,
            window,
            options,
            pc_options,
        )
        .expect("real TLE TCA Pc search succeeds");
        assert_eq!(conjunctions.len(), candidates.len());
        assert!(conjunctions.iter().all(|conjunction| {
            conjunction.collision_probability.pc.is_finite()
                && (0.0..=1.0).contains(&conjunction.collision_probability.pc)
        }));
    }

    #[test]
    fn gnss_utility_modules_are_reexported() {
        assert_eq!(
            frequencies::frequency_hz(GnssSystem::Gps, frequencies::CarrierBand::L1),
            Some(constants::F_L1_HZ)
        );
        assert_eq!(GnssSystem::Gps.as_str(), "GPS");
        assert_eq!(GnssSystem::Gps.to_string(), "GPS");
        assert_eq!(frequencies::CarrierBand::L1.as_str(), "l1");
        assert_eq!(frequencies::CarrierBand::L1.to_string(), "l1");
        assert!(geometry::visible_at_elevation_mask(5.0, 5.0));
        assert!(combinations::gamma(constants::F_L1_HZ, constants::F_L2_HZ)
            .expect("GPS L1/L2 gamma")
            .is_finite());
        assert_eq!(
            carrier_phase::geometry_free(100.0, 60.0)
                .expect("finite geometry-free combination")
                .to_bits(),
            40.0_f64.to_bits()
        );
        assert!(quality::pseudorange_variance(
            30.0,
            quality::PseudorangeVarianceOptions::default()
        )
        .expect("positive elevation variance")
        .is_finite());
        assert_eq!(
            signal::ca_code(1).expect("GPS PRN 1").len(),
            signal::CA_CODE_LENGTH
        );
        assert_eq!(
            velocity::doppler_to_range_rate(-1234.125, constants::F_L1_HZ)
                .expect("valid Doppler conversion")
                .to_bits(),
            0x406d_5b13_e5dc_754a
        );
        assert_eq!(navigation::lnav::PREAMBLE, 0b1000_1011);
        assert_eq!(dgnss::CodeObservation::new("G01", 1.0).satellite_id, "G01");
        assert_eq!(
            sbas::sat_to_sbas_prn(sbas::sbas_prn_to_sat(120).expect("valid augmentation PRN")),
            Some(120)
        );
        assert!(core::mem::size_of::<geometry::VisibilityOptions>() > 0);
        assert!(core::mem::size_of::<broadcast_comparison::EpochInputs>() > 0);
        assert_eq!(
            broadcast_fit::BroadcastFitOptions::default().message,
            broadcast_fit::BroadcastFitMessage::GpsLnav
        );
        assert_eq!(
            prediction_quality::ReceiverGrid::default().receiver_count(),
            prediction_quality::DEFAULT_GRID_LATITUDE_BANDS
                * prediction_quality::DEFAULT_GRID_LONGITUDES
        );
    }

    #[test]
    fn solve_spp_delegates_to_the_core_solver_and_maps_errors() {
        // Two observations against a four-parameter solve is under-determined,
        // so the real core solver returns an error; the wrapper maps it into
        // `Error::Spp` rather than leaking the technique-specific type.
        let sp3 = load_sp3(DEGENERATE_SP3).expect("the fixture parses");
        let sat = |prn| GnssSatelliteId::new(GnssSystem::Gps, prn).expect("valid satellite id");
        let inputs = SolveInputs {
            observations: vec![
                Observation {
                    satellite_id: sat(1),
                    pseudorange_m: 2.1e7,
                },
                Observation {
                    satellite_id: sat(2),
                    pseudorange_m: 2.1e7,
                },
            ],
            t_rx_j2000_s: 646_315_200.0,
            t_rx_second_of_day_s: 0.0,
            day_of_year: 176.0,
            initial_guess: [0.0, 0.0, 0.0, 0.0],
            corrections: Corrections::NONE,
            klobuchar: KlobucharCoeffs {
                alpha: [0.0; 4],
                beta: [0.0; 4],
            },
            beidou_klobuchar: None,
            galileo_nequick: None,
            sbas_iono: None,
            glonass_channels: std::collections::BTreeMap::new(),
            met: SurfaceMet {
                pressure_hpa: 1013.25,
                temperature_k: 288.15,
                relative_humidity: 0.5,
            },
            robust: None,
            pseudorange_code: sidereon_core::positioning::PseudorangeCode::SingleFrequency,
            qzss_clock: sidereon_core::positioning::QzssClock::Gps,
            troposphere_model: sidereon_core::positioning::TroposphereModel::Rtklib,
        };

        let result = solve_spp(&sp3, &inputs, false, SolvePolicy::default());
        assert!(matches!(result, Err(Error::Spp(_))), "got {result:?}");
        if let Err(err) = result {
            assert!(err.to_string().contains("SPP solve failed"));
            assert!(std::error::Error::source(&err).is_some());
        }
    }

    #[test]
    fn spp_robust_fde_driver_is_reexported_from_facade_root() {
        let sp3 = load_sp3(DEGENERATE_SP3).expect("the fixture parses");
        let sat = |prn| GnssSatelliteId::new(GnssSystem::Gps, prn).expect("valid satellite id");
        let inputs = SolveInputs {
            observations: vec![
                Observation {
                    satellite_id: sat(1),
                    pseudorange_m: 2.1e7,
                },
                Observation {
                    satellite_id: sat(2),
                    pseudorange_m: 2.1e7,
                },
            ],
            t_rx_j2000_s: 646_315_200.0,
            t_rx_second_of_day_s: 0.0,
            day_of_year: 176.0,
            initial_guess: [0.0, 0.0, 0.0, 0.0],
            corrections: Corrections::NONE,
            klobuchar: KlobucharCoeffs {
                alpha: [0.0; 4],
                beta: [0.0; 4],
            },
            beidou_klobuchar: None,
            galileo_nequick: None,
            sbas_iono: None,
            glonass_channels: std::collections::BTreeMap::new(),
            met: SurfaceMet {
                pressure_hpa: 1013.25,
                temperature_k: 288.15,
                relative_humidity: 0.5,
            },
            robust: None,
            pseudorange_code: sidereon_core::positioning::PseudorangeCode::SingleFrequency,
            qzss_clock: sidereon_core::positioning::QzssClock::Gps,
            troposphere_model: sidereon_core::positioning::TroposphereModel::Rtklib,
        };
        let mut fde = quality::FdeOptions::new(quality::RaimOptions::default(), 0);
        fde.raim = quality::RaimOptions::default();
        fde.max_exclusions = 0;
        let mut options =
            quality::FdeSppOptions::new(fde.clone(), quality::SolutionValidationOptions::default());
        options.fde = fde;
        options.validation = quality::SolutionValidationOptions::default();

        let result = spp_robust_fde_driver(
            &sp3,
            &inputs,
            false,
            positioning::RobustConfig::default(),
            &options,
        );

        assert!(
            matches!(
                result,
                Err(quality::FdeError::Solve(quality::FdeSppError::Spp(_)))
            ),
            "got {result:?}"
        );
    }

    #[test]
    fn solve_velocity_delegates_to_core_solver_and_maps_errors() {
        let sp3 = load_sp3(DEGENERATE_SP3).expect("the fixture parses");
        let result = solve_velocity(
            &sp3,
            &[],
            [0.0; 3],
            646_315_200.0,
            VelocitySolveOptions::default(),
        );

        assert!(
            matches!(
                result,
                Err(Error::Velocity(velocity::VelocityError::NoObservations))
            ),
            "got {result:?}"
        );
        if let Err(err) = result {
            assert!(err.to_string().contains("velocity solve failed"));
            assert!(std::error::Error::source(&err).is_some());
        }
    }

    #[test]
    fn solve_rtk_float_positional_wrapper_maps_errors() {
        let epochs = Vec::new();
        let ambiguity_ids = Vec::<String>::new();
        let model = rtk_model();

        let err = solve_rtk_float(
            &epochs,
            [0.0; 3],
            &ambiguity_ids,
            [0.0; 3],
            &model,
            rtk_float_options(),
            None,
        )
        .unwrap_err();

        assert!(matches!(err, Error::RtkFloat(_)));
        assert!(err.to_string().contains("RTK float"));
        assert!(std::error::Error::source(&err).is_some());
    }

    #[test]
    fn solve_rtk_fixed_positional_wrapper_maps_errors() {
        let epochs = Vec::new();
        let ambiguity_ids = Vec::<String>::new();
        let ambiguity_satellites = BTreeMap::new();
        let wavelengths_m = BTreeMap::new();
        let offsets_m = BTreeMap::new();
        let float_only_systems = Vec::new();
        let model = rtk_model();
        let ambiguity_set = AmbiguitySet {
            ids: &ambiguity_ids,
            satellites: &ambiguity_satellites,
            scale: rtk_filter::AmbiguityScale {
                wavelengths_m: &wavelengths_m,
                offsets_m: &offsets_m,
            },
            float_only_systems: &float_only_systems,
        };

        let err = solve_rtk_fixed(
            &epochs,
            [0.0; 3],
            ambiguity_set,
            [0.0; 3],
            &model,
            rtk_fixed_options(),
            None,
        )
        .unwrap_err();

        assert!(matches!(err, Error::RtkFixed(_)));
        assert!(err.to_string().contains("fixed RTK"));
        assert!(std::error::Error::source(&err).is_some());
    }

    #[test]
    fn solve_ppp_float_positional_wrapper_maps_errors_with_fixture_source() {
        let sp3 = load_sp3(DEGENERATE_SP3).expect("the fixture parses");
        let epochs = Vec::new();

        let err = solve_ppp_float(&sp3, &epochs, empty_ppp_state(), ppp_float_solve_config())
            .unwrap_err();

        assert!(matches!(err, Error::PppFloat(_)));
        assert!(err.to_string().contains("PPP float"));
        assert!(std::error::Error::source(&err).is_some());
    }

    #[test]
    fn solve_ppp_fixed_positional_wrapper_maps_errors_with_fixture_source() {
        let sp3 = load_sp3(DEGENERATE_SP3).expect("the fixture parses");
        let epochs = Vec::new();

        let err = solve_ppp_fixed(
            &sp3,
            &epochs,
            empty_ppp_float_solution(),
            ppp_fixed_solve_config(),
        )
        .unwrap_err();

        assert!(matches!(err, Error::PppFixed(_)));
        assert!(err.to_string().contains("PPP"));
        assert!(std::error::Error::source(&err).is_some());
    }

    #[test]
    fn solve_rtk_float_with_delegates_to_positional_solver() {
        let epochs = Vec::new();
        let ambiguity_ids = Vec::new();
        let model = rtk_model();
        let config = RtkFloatConfig {
            epochs: &epochs,
            base_ecef_m: [0.0; 3],
            ambiguity_ids: &ambiguity_ids,
            initial_baseline_m: [0.0; 3],
            model: &model,
            options: rtk_float_options(),
            receiver_antenna_corrections: None,
        };

        let typed = solve_rtk_float_with(config.clone()).unwrap_err();
        let positional = solve_rtk_float(
            config.epochs,
            config.base_ecef_m,
            config.ambiguity_ids,
            config.initial_baseline_m,
            config.model,
            config.options,
            config.receiver_antenna_corrections,
        )
        .unwrap_err();

        assert!(matches!(typed, Error::RtkFloat(_)));
        assert_eq!(typed.to_string(), positional.to_string());
    }

    #[test]
    fn solve_rtk_float_with_rejects_receiver_antenna_zero_base_geometry() {
        let base = [0.0; 3];
        let baseline = [1.0, 0.0, 0.0];
        let rover = [
            base[0] + baseline[0],
            base[1] + baseline[1],
            base[2] + baseline[2],
        ];
        let g01 = [15_000_000.0, 7_000_000.0, 21_000_000.0];
        let g02 = [-12_000_000.0, 18_000_000.0, 19_000_000.0];
        let range_m = |sat: [f64; 3], recv: [f64; 3]| {
            let dx = sat[0] - recv[0];
            let dy = sat[1] - recv[1];
            let dz = sat[2] - recv[2];
            (dx * dx + dy * dy + dz * dz).sqrt()
        };
        let mk = |sat: [f64; 3], id: &str| rtk_filter::SatMeas {
            sat: id.into(),
            sd_ambiguity_id: id.into(),
            base_code_m: range_m(sat, base),
            base_phase_m: range_m(sat, base),
            rover_code_m: range_m(sat, rover),
            rover_phase_m: range_m(sat, rover),
            base_tx_pos: sat,
            rover_tx_pos: sat,
            pos: sat,
        };
        let epochs = vec![rtk_filter::Epoch {
            references: vec![mk(g01, "G01")],
            nonref: vec![mk(g02, "G02")],
            velocity_mps: None,
            dt_s: 0.0,
        }];
        let ambiguity_ids = vec!["G02".to_string()];
        let model = rtk_model();
        let cal = rtk_filter::ReceiverAntennaCalibration {
            pco_neu_m: [0.0, 0.0, 0.0],
            noazi_pcv_m: vec![(0.0, 0.0)],
            azi_pcv_m: Vec::new(),
        };
        let corrections = ReceiverAntennaCorrections {
            base: cal.clone(),
            rover: cal,
        };
        let config =
            RtkFloatConfig::new(&epochs, base, &ambiguity_ids, &model, rtk_float_options())
                .with_initial_baseline_m(baseline)
                .with_receiver_antenna_corrections(Some(&corrections));

        let err = solve_rtk_float_with(config).unwrap_err();

        assert!(matches!(
            err,
            Error::RtkFloat(rtk_filter::FloatSolveError::ReceiverAntenna(
                rtk_filter::ReceiverAntennaError::InvalidGeometry
            ))
        ));
    }

    #[test]
    fn solve_rtk_fixed_with_delegates_to_positional_solver() {
        let epochs = Vec::new();
        let ambiguity_ids = Vec::new();
        let ambiguity_satellites = BTreeMap::new();
        let wavelengths_m = BTreeMap::new();
        let offsets_m = BTreeMap::new();
        let float_only_systems = Vec::new();
        let model = rtk_model();
        let ambiguity_set = AmbiguitySet {
            ids: &ambiguity_ids,
            satellites: &ambiguity_satellites,
            scale: rtk_filter::AmbiguityScale {
                wavelengths_m: &wavelengths_m,
                offsets_m: &offsets_m,
            },
            float_only_systems: &float_only_systems,
        };
        let config = RtkFixedConfig {
            epochs: &epochs,
            base_ecef_m: [0.0; 3],
            initial_ambiguities: ambiguity_set,
            initial_baseline_m: [0.0; 3],
            model: &model,
            options: rtk_fixed_options(),
            receiver_antenna_corrections: None,
        };

        let typed = solve_rtk_fixed_with(config.clone()).unwrap_err();
        let positional = solve_rtk_fixed(
            config.epochs,
            config.base_ecef_m,
            config.initial_ambiguities,
            config.initial_baseline_m,
            config.model,
            config.options,
            config.receiver_antenna_corrections,
        )
        .unwrap_err();

        assert!(matches!(typed, Error::RtkFixed(_)));
        assert_eq!(typed.to_string(), positional.to_string());
    }

    #[test]
    fn solve_ppp_float_with_delegates_to_positional_solver() {
        let sp3 = load_sp3(DEGENERATE_SP3).expect("the fixture parses");
        let epochs = Vec::new();
        let config = PppFloatConfig {
            source: &sp3,
            epochs: &epochs,
            initial_state: empty_ppp_state(),
            solve: ppp_float_solve_config(),
        };

        let typed = solve_ppp_float_with(config.clone()).unwrap_err();
        let positional = solve_ppp_float(
            config.source,
            config.epochs,
            config.initial_state,
            config.solve,
        )
        .unwrap_err();

        assert!(matches!(typed, Error::PppFloat(_)));
        assert_eq!(typed.to_string(), positional.to_string());
    }

    #[test]
    fn solve_ppp_fixed_with_delegates_to_positional_solver() {
        let sp3 = load_sp3(DEGENERATE_SP3).expect("the fixture parses");
        let epochs = Vec::new();
        let config = PppFixedConfig {
            source: &sp3,
            epochs: &epochs,
            float_solution: empty_ppp_float_solution(),
            solve: ppp_fixed_solve_config(),
        };

        let typed = solve_ppp_fixed_with(config.clone()).unwrap_err();
        let positional = solve_ppp_fixed(
            config.source,
            config.epochs,
            config.float_solution,
            config.solve,
        )
        .unwrap_err();

        assert!(matches!(typed, Error::PppFixed(_)));
        assert_eq!(typed.to_string(), positional.to_string());
    }
}
