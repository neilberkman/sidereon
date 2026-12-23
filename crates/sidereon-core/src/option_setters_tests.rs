//! Every public option field has a setter that changes this field alone, and
//! every choice with a label is read back from it.
//!
//! `check_setters` takes the option apart without `..`, and `check_labels`
//! matches the enum without `_`, so a new field or variant does not compile
//! until it is listed here with its setter or label.

use std::collections::BTreeMap;
use std::fmt::Debug;
use std::sync::Arc;

use crate::astro::bodies::{ObserveOptions, Refraction};
use crate::astro::conjunction::PcMethod;
use crate::astro::forces::{DragParameters, SpaceWeather, SpaceWeatherSource};
use crate::astro::frames::transforms::PolarMotion;
use crate::astro::frames::TdbEarthOrientationProvider;
use crate::astro::math::least_squares::{SolveOptions, TrustRegionSolve};
use crate::astro::passes::PassFinderOptions;
use crate::astro::propagator::{
    ForceModelKind, IntegrationMethod, IntegratorKind, IntegratorOptions, PropagationContext,
    StatePropagator,
};
use crate::astro::sgp4::fit::FitOmmHeader;
use crate::astro::sgp4::{FitConfig, FitEpoch, OpsMode, TleMetadata};
use crate::astro::tca::{TcaFinderOptions, TcaPcOptions, DEFAULT_TCA_POSITION_COVARIANCE_KM2};
use crate::astro::time::convert::{LeapSecondHandling, TimeRounding};
use crate::astro::time::eop::{
    C04Series, CelestialPoleConvention, EopFlag, FinalsValueSource, LeapSecondFileFormat,
    MissingFieldPolicy,
};
use crate::astro::time::{
    CdsDayWidth, CdsSubmillisResolution, DegradeReason, Iso8601DateFormat, Iso8601Separator,
    Iso8601UtcSuffix, TimeOffsetErrorCode, TimeScaleInputErrorKind, ValidityMode,
};
use crate::bias::{BiasSet, ClockReferenceObservables};
use crate::broadcast_fit::{BroadcastFitMessage, BroadcastFitOptions};
use crate::fusion::{
    EkfUpdateOptions, FusionFilterKind, GnssFixStatusWeighting, IggIiiMeasurementReweighting,
    InertialFilterConfig, InnovationGate, LooseCouplingConfig, NonHolonomicConstraintConfig,
    StationaryDetectorConfig, StationaryUpdateConfig, TightCouplingConfig, UkfUpdateOptions,
    UnscentedTransformOptions, YangPredictionAdaptiveFactor,
};
use crate::geodetic_time_series::{MidasOptions, StepDetectionOptions, TrajectoryFitOptions};
use crate::geoid::{
    GeoidGridSpec, GeoidLengthUnit, GeoidReference, GridRegistration, GridRowOrder,
};
use crate::geometry_quality::GeometryQualityThresholds;
use crate::id::GnssSystem;
use crate::ils::LambdaSearchOptions;
use crate::inertial::{ImuBias, ImuErrorModel, ImuSpec, MechanizationConfig};
use crate::ionex::{IonexCoveragePolicy, IonexMappingPolicy, IonexMissingNodePolicy};
use crate::observables::{
    EmissionMediaBatchOptions, MediaPredictOptions, ObservableIonosphereCorrection,
    ObservableMediaOptions, ObservableTroposphereCorrection, PredictOptions, TransmitTimeOptions,
};
use crate::orbit_determination::{OrbitFitEstimator, OrbitFitOptions};
use crate::ppp_corrections::{
    CodeBiasOptions, PoleTideOptions, PppCorrectionsOptions, SatelliteAntennaOptions,
};
use crate::precise_positioning::{
    FloatSolveOptions, PppAutoInitOptions, PppInitialGuess, TropoMapping, TroposphereOptions,
    VmfSiteSample, VmfSiteSeries,
};
use crate::rtk_filter::{
    DynamicsModel, FixedSolveOpts, FloatSolveOpts, MeasModel, MovingBaselineOpts,
    RelposAmbiguityMode, RelposGlonassAmbiguityMode, RelposMode, RelposOptions,
    ResidualValidationOpts, StochasticModel, UpdateOpts, ValidatedFixedSolveOpts,
};
use crate::spp::{SolvePolicy, SurfaceMet};
use crate::terrain::{DtedInterpolation, DtedLookupOptions};
use crate::terrain_horizon::{HorizonCoveragePolicy, HorizonEarthModel, HorizonMaskOptions};
use crate::tides::{OceanLoadingBlq, StationDisplacementOptions, StationTideConstants};
use crate::tropo::Met;
use trust_region_least_squares::loss::Loss;
use trust_region_least_squares::trf::{TrustRegionSubproblem, XScale};

/// The names of the outermost fields that `{:#?}` prints.
fn debug_fields(value: &impl Debug) -> Vec<String> {
    format!("{value:#?}")
        .lines()
        .filter_map(|line| line.strip_prefix("    ")?.split_once(": "))
        .filter(|(name, _)| !name.starts_with(' '))
        .map(|(name, _)| name.to_owned())
        .collect()
}

macro_rules! check_setters {
    ($base:expr, $ty:ident { $($field:ident, $setter:ident = $value:expr;)* } $(constructor { $($given:ident),* })?) => {{
        let base = $base;
        let $ty { $($field: _,)* $($($given: _,)*)? } = &base;
        $(
            let changed = base.clone().$setter($value);
            let mut expected = base.clone();
            expected.$field = $value;
            let (changed, expected) = (format!("{changed:?}"), format!("{expected:?}"));
            assert_ne!(expected, format!("{base:?}"), "{}::{} test value", stringify!($ty), stringify!($field));
            assert_eq!(changed, expected, "{}::{}", stringify!($ty), stringify!($setter));
        )*
        let mut listed = vec![$(stringify!($field),)* $($(stringify!($given),)*)?];
        let mut printed = debug_fields(&base);
        listed.sort_unstable();
        printed.sort_unstable();
        assert_eq!(printed, listed, "{} fields", stringify!($ty));
    }};
}

macro_rules! check_labels {
    ($ty:ident { $($variant:ident = $label:literal),* $(,)? }) => {{
        for value in [$($ty::$variant),*] {
            let label = match value { $($ty::$variant => $label),* };
            assert_eq!(value.label(), label);
            assert_eq!($ty::from_label(label), Some(value));
            for other in [label.to_uppercase(), format!(" {label}"), format!("{label} ")] {
                assert_eq!($ty::from_label(&other), None, "{other:?}");
            }
        }
        assert_eq!($ty::from_label(""), None);
    }};
}

#[test]
fn rtk_filter_setters() {
    check_setters!(RelposOptions::default(), RelposOptions {
        mode, with_mode = RelposMode::Static;
        dynamics, with_dynamics = false;
        frequencies, with_frequencies = 3;
        systems, with_systems = vec![GnssSystem::Galileo];
        elevation_mask_rad, with_elevation_mask_rad = 0.11;
        ambiguity_mode, with_ambiguity_mode = RelposAmbiguityMode::Continuous;
        glonass_ambiguity_mode, with_glonass_ambiguity_mode = RelposGlonassAmbiguityMode::On;
        beidou_ambiguities, with_beidou_ambiguities = true;
        ambiguity_filter, with_ambiguity_filter = false;
        max_outage, with_max_outage = 7;
        min_lock, with_min_lock = 7;
        min_fix_satellites, with_min_fix_satellites = 7;
        min_hold_satellites, with_min_hold_satellites = 7;
        min_drop_satellites, with_min_drop_satellites = 7;
        min_fix, with_min_fix = 7;
        code_phase_ratio, with_code_phase_ratio = [1.5, 2.5, 3.5];
        phase_error_m, with_phase_error_m = 1.5;
        phase_error_elevation_m, with_phase_error_elevation_m = 1.5;
        phase_error_baseline_m, with_phase_error_baseline_m = 1.5;
        satellite_clock_stability, with_satellite_clock_stability = 1.5;
        initial_bias_std_cycles, with_initial_bias_std_cycles = 1.5;
        bias_process_noise, with_bias_process_noise = 1.5;
        ratio_threshold, with_ratio_threshold = 1.5;
        max_position_variance_m2, with_max_position_variance_m2 = 1.5;
        min_ratio_threshold, with_min_ratio_threshold = 1.5;
        max_ratio_threshold, with_max_ratio_threshold = 1.5;
        ambiguity_elevation_mask_rad, with_ambiguity_elevation_mask_rad = 1.5;
        hold_elevation_mask_rad, with_hold_elevation_mask_rad = 1.5;
        slip_threshold_m, with_slip_threshold_m = 1.5;
        hold_variance_cycles2, with_hold_variance_cycles2 = 1.5;
        max_age_s, with_max_age_s = 1.5;
        max_innovation_m, with_max_innovation_m = [1.5, 2.5];
        iterations, with_iterations = 7;
        base_ecef_m, with_base_ecef_m = [1.5, 2.5, 3.5];
        solid_earth_tide, with_solid_earth_tide = true;
        hydrostatic_troposphere, with_hydrostatic_troposphere = false;
        antenna_offset_enu_m, with_antenna_offset_enu_m = [[[1.5; 3]; 3], [[2.5; 3]; 3]];
        antenna_delta_enu_m, with_antenna_delta_enu_m = [[1.5; 3], [2.5; 3]];
    });
}

#[test]
fn rtk_filter_defaults() {
    // Without `..`, so that a new field needs its default stated here.
    let UpdateOpts {
        hold_sigma_m,
        position_tol_m,
        ambiguity_tol_m,
        max_iterations,
        process_noise_baseline_sigma_m,
        dynamics_model,
        float_only_systems,
        report_residuals,
        force_report_iterate_failure,
        receiver_antenna_corrections,
        ar_arming_sigma_m,
        search,
    } = UpdateOpts::default();
    assert_eq!(
        [hold_sigma_m, position_tol_m, ambiguity_tol_m],
        [1.0e-4, 1.0e-4, 1.0e-4]
    );
    assert_eq!(max_iterations, 10);
    assert_eq!(process_noise_baseline_sigma_m.to_bits(), 0);
    assert_eq!(dynamics_model, DynamicsModel::ConstantPosition);
    assert!(float_only_systems.is_empty());
    assert!(!report_residuals && !force_report_iterate_failure);
    assert_eq!(receiver_antenna_corrections, None);
    assert_eq!(ar_arming_sigma_m, None);
    assert_eq!(search.ratio_threshold, 3.0);

    let residual = ResidualValidationOpts {
        threshold_sigma: None,
        max_exclusions: 0,
    };
    assert_eq!(ResidualValidationOpts::default(), residual);
    assert_eq!(
        ValidatedFixedSolveOpts::default(),
        ValidatedFixedSolveOpts {
            float: FloatSolveOpts::default(),
            fixed: FixedSolveOpts::default(),
            residual,
        }
    );

    let model = MeasModel {
        code_sigma_m: 0.7,
        phase_sigma_m: 0.006,
        sagnac: true,
        stochastic: StochasticModel::Rtklib,
    };
    assert_eq!(
        MovingBaselineOpts::new(model),
        MovingBaselineOpts {
            model,
            float: FloatSolveOpts::default(),
            fixed: FixedSolveOpts::default(),
            initial_baseline_m: [0.0; 3],
            warm_start: true,
        }
    );
}

#[test]
fn observable_setters() {
    let media = ObservableMediaOptions::default()
        .with_troposphere(Some(ObservableTroposphereCorrection::default()));
    check_setters!(EmissionMediaBatchOptions::default(), EmissionMediaBatchOptions {
        carrier_hz, with_carrier_hz = 1.5;
        media, with_media = media;
        min_elevation_rad, with_min_elevation_rad = Some(0.2);
    });
    let klobuchar = crate::ionex::KlobucharParams {
        alpha: [1.0; 4],
        beta: [2.0; 4],
    };
    let ionosphere =
        ObservableIonosphereCorrection::Broadcast(crate::ionex::IonoModel::Klobuchar(klobuchar));
    check_setters!(ObservableMediaOptions::default(), ObservableMediaOptions {
        troposphere, with_troposphere = Some(ObservableTroposphereCorrection::default());
        ionosphere, with_ionosphere = Some(ionosphere);
    });
    check_setters!(PredictOptions::default(), PredictOptions {
        carrier_hz, with_carrier_hz = 1.5;
        light_time, with_light_time = false;
        sagnac, with_sagnac = false;
        extrapolate, with_extrapolate = true;
    });
    check_setters!(TransmitTimeOptions::default(), TransmitTimeOptions {
        light_time, with_light_time = false;
        sagnac, with_sagnac = false;
        extrapolate, with_extrapolate = true;
    });
    check_setters!(MediaPredictOptions::default(), MediaPredictOptions {
        prediction, with_prediction = PredictOptions::default().with_sagnac(false);
        media, with_media = media;
    });
}

#[test]
fn orbit_setters() {
    let integrator_options = IntegratorOptions::default().with_abs_tol(1.5);
    check_setters!(IntegratorOptions::default(), IntegratorOptions {
        method, with_method = Some(IntegrationMethod::DormandPrince853);
        abs_tol, with_abs_tol = 1.5;
        rel_tol, with_rel_tol = 1.5;
        min_step, with_min_step = 1.5;
        max_step, with_max_step = 1.5;
        initial_step, with_initial_step = 1.5;
        max_steps, with_max_steps = 7;
        dense_output, with_dense_output = true;
    });
    check_setters!(TcaFinderOptions::default(), TcaFinderOptions {
        coarse_step_seconds, with_coarse_step_seconds = 1.5;
        time_tolerance_seconds, with_time_tolerance_seconds = 1.5;
    });
    let weather = SpaceWeather {
        f107: 150.0,
        f107a: 140.0,
        ap: 4.0,
    };
    check_setters!(OrbitFitOptions::default(), OrbitFitOptions {
        estimator, with_estimator = OrbitFitEstimator::TrustRegion;
        force_model, with_force_model = ForceModelKind::two_body();
        integrator, with_integrator = IntegratorKind::Rk4;
        integrator_options, with_integrator_options = integrator_options;
        solver_options, with_solver_options = SolveOptions {
            gtol: 1.5,
            ftol: 1.5,
            xtol: 1.5,
            max_nfev: 7,
        };
        linear_solve, with_linear_solve = TrustRegionSolve::NalgebraLu;
        geometry_thresholds, with_geometry_thresholds = GeometryQualityThresholds {
            cond_cutoff: 1.5,
            gdop_cutoff: 1.5,
        };
        min_ledger_samples, with_min_ledger_samples = 77;
        drag, with_drag = Some(
            DragParameters::from_bc_factor_m2_kg(0.01, weather, 1000.0).expect("drag")
        );
        space_weather, with_space_weather = Some(SpaceWeatherSource::Fixed(weather));
        propagation_context, with_propagation_context =
            PropagationContext::default()
                .with_body_fixed_frame_provider(Arc::new(TdbEarthOrientationProvider::default()));
    });
}

/// `for_kind` runs the integrator that the kind names, and one `None`
/// covariance does not touch the other side.
#[test]
fn orbit_constructors() {
    for kind in [IntegratorKind::Rk4, IntegratorKind::Dp54] {
        let run = |options: IntegratorOptions| {
            let mut propagator = StatePropagator::new(
                0.0,
                [6900.0, 720.0, 130.0],
                [-0.6, 7.4, 1.2],
                ForceModelKind::two_body_j2(),
                kind,
            );
            propagator.options = options;
            let state = propagator.propagate_to(3000.0).expect("arc").final_state;
            [state.position_array(), state.velocity_array()].map(|v| v.map(f64::to_bits))
        };
        let explicit = run(IntegratorOptions::for_kind(kind));
        assert_eq!(
            explicit,
            run(IntegratorOptions::default().with_method(None))
        );
        let automatic = run(IntegratorOptions::default());
        assert_eq!(explicit == automatic, kind == IntegratorKind::Rk4);
    }

    let (fallback, given) = (DEFAULT_TCA_POSITION_COVARIANCE_KM2, [[2.5; 3]; 3]);
    for (primary, secondary) in [
        (None, None),
        (Some(given), None),
        (None, Some(given)),
        (Some(given), Some([[3.5; 3]; 3])),
    ] {
        assert_eq!(
            TcaPcOptions::from_optional_covariances(0.01, PcMethod::Alfano2005, primary, secondary),
            TcaPcOptions::with_covariances(
                0.01,
                PcMethod::Alfano2005,
                primary.unwrap_or(fallback),
                secondary.unwrap_or(fallback),
            )
        );
    }
}

#[test]
fn terrain_geoid_and_lambda_setters() {
    check_setters!(GeoidGridSpec::new(1.0, 2.0, 3.0, 4.0, 5, 6), GeoidGridSpec {
        registration, with_registration = GridRegistration::CellCentered;
        row_order, with_row_order = GridRowOrder::NorthToSouth;
        unit, with_unit = GeoidLengthUnit::Feet;
        reference, with_reference = GeoidReference::egm96();
    } constructor { lat_min_deg, lon_min_deg, dlat_deg, dlon_deg, n_lat, n_lon });
    let grid = crate::geoid::GeoidGrid::new(0.0, 0.0, 1.0, 1.0, 2, 2, vec![0.0; 4]).expect("grid");
    check_setters!(HorizonMaskOptions::default(), HorizonMaskOptions {
        azimuth_step_deg, with_azimuth_step_deg = 1.5;
        min_range_m, with_min_range_m = 1.5;
        max_range_m, with_max_range_m = 1.5;
        range_step_m, with_range_step_m = 1.5;
        antenna_height_m, with_antenna_height_m = 1.5;
        earth_model, with_earth_model = HorizonEarthModel::Wgs84GeoidGrid(&grid);
        interpolation, with_interpolation = DtedInterpolation::NearestPosting;
        coverage, with_coverage = HorizonCoveragePolicy::AllowPartial;
    });
    check_setters!(DtedLookupOptions::default(), DtedLookupOptions {
        interpolation, with_interpolation = DtedInterpolation::NearestPosting;
    });
    check_setters!(LambdaSearchOptions::default(), LambdaSearchOptions {
        iteration_limit, with_iteration_limit = 7;
    });
}

#[test]
fn sgp4_fit_and_pass_setters() {
    check_setters!(FitConfig::default(), FitConfig {
        epoch, with_epoch = FitEpoch::Last;
        fit_bstar, with_fit_bstar = false;
        bstar_seed, with_bstar_seed = 1.5;
        use_velocity, with_use_velocity = false;
        velocity_weight_s, with_velocity_weight_s = Some(1.5);
        weights, with_weights = Some(vec![1.5]);
        opsmode, with_opsmode = OpsMode::Afspc;
        ftol, with_ftol = Some(1.5);
        xtol, with_xtol = Some(1.5);
        gtol, with_gtol = Some(1.5);
        max_nfev, with_max_nfev = Some(7);
        x_scale, with_x_scale = Some(XScale::Jac);
        loss, with_loss = Loss::Huber;
        f_scale, with_f_scale = 1.5;
        subproblem, with_subproblem = TrustRegionSubproblem::SciPy;
        metadata, with_metadata = TleMetadata { catalog_number: 7, ..TleMetadata::default() };
        omm_header, with_omm_header = Some(FitOmmHeader {
            creation_date: "2026-01-01T00:00:00".into(),
            originator: "TEST".into(),
        });
    });
    check_setters!(PassFinderOptions::default(), PassFinderOptions {
        elevation_mask_deg, with_elevation_mask_deg = 1.5;
        coarse_step_seconds, with_coarse_step_seconds = 1.5;
        time_tolerance_seconds, with_time_tolerance_seconds = 1.5;
    });
}

#[test]
fn correction_and_station_setters() {
    let blq = OceanLoadingBlq {
        amplitude_m: [[1.5; 11]; 3],
        phase_deg: [[2.5; 11]; 3],
    };
    let bias_set = BiasSet::parse_bias_sinex(
        b"%=BIA 1.00 TST 2020:176:00000 TST 2020:176:00000 2020:177:00000 A 00000001
+FILE/REFERENCE
 DESCRIPTION TEST
-FILE/REFERENCE
+BIAS/DESCRIPTION
 BIAS_MODE ABSOLUTE
 TIME_SYSTEM G
-BIAS/DESCRIPTION
+BIAS/SOLUTION
 OSB  G021 G21           C1C       2020:176:00000 2020:177:00000 ns     -1.234567890000E+00 2.00000E-02
-BIAS/SOLUTION
%=ENDBIA
",
    )
        .expect("bias set")
        .value;
    let pair = || ("C1C".to_owned(), "C2W".to_owned());
    let satellite = crate::id::GnssSatelliteId::new(GnssSystem::Gps, 7).expect("satellite");
    check_setters!(CodeBiasOptions::new(bias_set.clone()), CodeBiasOptions {
        used_observables_per_sat, with_used_observables_per_sat = BTreeMap::from([(satellite, pair())]);
        used_observables_default, with_used_observables_default = BTreeMap::from([(GnssSystem::Gps, pair())]);
        clock_reference, with_clock_reference = Some(ClockReferenceObservables {
            per_system: BTreeMap::from([(GnssSystem::Gps, pair())]),
        });
    } constructor { bias_set });
    check_setters!(PppCorrectionsOptions::new(), PppCorrectionsOptions {
        solid_earth_tide, with_solid_earth_tide = true;
        pole_tide, with_pole_tide = Some(PoleTideOptions::new(1.5, 2.5));
        ocean_loading, with_ocean_loading = Some(blq);
        phase_windup, with_phase_windup = true;
        satellite_antenna, with_satellite_antenna = Some(SatelliteAntennaOptions::new(
            "G01".into(), 1.5, "G02".into(), 2.5, Vec::new(),
        ));
        code_bias, with_code_bias = Some(CodeBiasOptions::new(bias_set.clone()));
    });
    let met = Met::new(1000.0, 280.0, 0.4).expect("met");
    let vmf = VmfSiteSeries::new(&[VmfSiteSample {
        mjd: 60_000.0,
        ah: 0.0012,
        aw: 0.0005,
    }])
    .expect("vmf");
    check_setters!(TroposphereOptions::disabled(), TroposphereOptions {
        enabled, with_enabled = true;
        estimate_ztd, with_estimate_ztd = true;
        estimate_tropo_gradients, with_estimate_tropo_gradients = true;
        met, with_met = met;
        mapping, with_mapping = TropoMapping::Vmf1(vmf);
    });
    check_setters!(StationDisplacementOptions::default(), StationDisplacementOptions {
        solid_earth_tide, with_solid_earth_tide = false;
        pole_tide, with_pole_tide = true;
        ocean_loading, with_ocean_loading = Some(&blq);
        solid_earth_tide_constants, with_solid_earth_tide_constants = StationTideConstants::IersRoutine;
    });
    check_setters!(
        BroadcastFitOptions::for_message(BroadcastFitMessage::GpsCnav),
        BroadcastFitOptions {
            fit_interval_s, with_fit_interval_s = 1.5;
            sample_step_s, with_sample_step_s = 1.5;
            ftol, with_ftol = 1.5;
            xtol, with_xtol = 1.5;
            gtol, with_gtol = 1.5;
            max_nfev, with_max_nfev = 7;
            subproblem, with_subproblem = TrustRegionSubproblem::SciPy;
        } constructor { message }
    );
    let midas = MidasOptions::default().with_min_pairs(77);
    check_setters!(MidasOptions::default(), MidasOptions {
        dominant_period_years, with_dominant_period_years = 1.5;
        period_tolerance_years, with_period_tolerance_years = 1.5;
        min_pairs, with_min_pairs = 77;
    });
    check_setters!(TrajectoryFitOptions::default(), TrajectoryFitOptions {
        loss, with_loss = Loss::Cauchy;
        f_scale_m, with_f_scale_m = 1.5;
        max_nfev, with_max_nfev = Some(7);
        subproblem, with_subproblem = TrustRegionSubproblem::SciPy;
    });
    check_setters!(StepDetectionOptions::default(), StepDetectionOptions {
        window_years, with_window_years = 7.5;
        score_threshold, with_score_threshold = 7.5;
        min_offset_m, with_min_offset_m = 7.5;
        min_samples_each_side, with_min_samples_each_side = 77;
        min_separation_years, with_min_separation_years = 7.5;
        midas, with_midas = midas;
    });
    check_setters!(ObserveOptions::default(), ObserveOptions {
        polar_motion, with_polar_motion = Some(PolarMotion { xp_rad: 1.5, yp_rad: 2.5 });
        refraction, with_refraction = Some(Refraction { pressure_mbar: 1.5, temperature_c: 2.5 });
        deflection, with_deflection = false;
        aberration, with_aberration = false;
    });
}

#[test]
fn precise_point_solve_setters() {
    check_setters!(FloatSolveOptions::default(), FloatSolveOptions {
        max_iterations, with_max_iterations = 7;
        position_tolerance_m, with_position_tolerance_m = 1.5;
        clock_tolerance_m, with_clock_tolerance_m = 1.5;
        ambiguity_tolerance_m, with_ambiguity_tolerance_m = 1.5;
        ztd_tolerance_m, with_ztd_tolerance_m = 1.5;
    });
    check_setters!(PppAutoInitOptions::default(), PppAutoInitOptions {
        initial_guess, with_initial_guess = Some(PppInitialGuess {
            position_m: [1.5, 2.5, 3.5],
            clock_m: 4.5,
        });
        spp_initial_guess, with_spp_initial_guess = [1.5, 2.5, 3.5, 4.5];
        spp_troposphere, with_spp_troposphere = true;
        spp_met, with_spp_met = SurfaceMet {
            pressure_hpa: 900.0,
            temperature_k: 280.0,
            relative_humidity: 0.25,
        };
        follow_ppp_troposphere, with_follow_ppp_troposphere = false;
        spp_policy, with_spp_policy = SolvePolicy::default().with_coarse_search_seeds(Some(6));
    });
}

#[test]
fn fusion_setters() {
    let gate = InnovationGate {
        threshold_sigma: 1.5,
        min_rows: 2,
    };
    let ekf = EkfUpdateOptions::default().with_innovation_gate(Some(gate));
    let ukf = UkfUpdateOptions::default().with_innovation_gate(Some(gate));
    let loose = LooseCouplingConfig::default().with_update_options(ekf);
    let tight = TightCouplingConfig::default().with_update_options(ekf);
    check_setters!(EkfUpdateOptions::default(), EkfUpdateOptions {
        innovation_gate, with_innovation_gate = Some(gate);
        joint_innovation_gate_probability, with_joint_innovation_gate_probability = Some(0.01);
    });
    check_setters!(UnscentedTransformOptions::default(), UnscentedTransformOptions {
        alpha, with_alpha = 1.5;
        beta, with_beta = 1.5;
        kappa, with_kappa = 1.5;
    });
    check_setters!(UkfUpdateOptions::default(), UkfUpdateOptions {
        transform, with_transform = UnscentedTransformOptions::default().with_alpha(1.5);
        innovation_gate, with_innovation_gate = Some(gate);
        joint_innovation_gate_probability, with_joint_innovation_gate_probability = Some(0.01);
    });
    check_setters!(LooseCouplingConfig::default(), LooseCouplingConfig {
        lever_arm_body_m, with_lever_arm_body_m = [1.5; 3];
        update_options, with_update_options = ekf;
        fix_status_weighting, with_fix_status_weighting = GnssFixStatusWeighting {
            single_sigma_multiplier: 3.0,
            float_sigma_multiplier: 2.0,
            fixed_sigma_multiplier: 1.0,
        };
        measurement_reweighting, with_measurement_reweighting = Some(IggIiiMeasurementReweighting::standard());
        prediction_adaptation, with_prediction_adaptation = Some(YangPredictionAdaptiveFactor::standard());
        stationary_updates, with_stationary_updates = Some(StationaryUpdateConfig::new(
            StationaryDetectorConfig::new(7, 2.5, 3.5), 1.5, 2.5,
        ));
        non_holonomic, with_non_holonomic = Some(NonHolonomicConstraintConfig::new(1.5, 2.5, 3.5, 4.5));
    });
    check_setters!(TightCouplingConfig::default(), TightCouplingConfig {
        lever_arm_body_m, with_lever_arm_body_m = [1.5; 3];
        light_time, with_light_time = false;
        sagnac, with_sagnac = false;
        initial_clock_bias_variance_m2, with_initial_clock_bias_variance_m2 = 1.5;
        initial_clock_drift_variance_m2_s2, with_initial_clock_drift_variance_m2_s2 = 1.5;
        clock_bias_random_walk_m2_s, with_clock_bias_random_walk_m2_s = 1.5;
        clock_drift_random_walk_m2_s3, with_clock_drift_random_walk_m2_s3 = 1.5;
        update_options, with_update_options = ekf;
    });
    check_setters!(
        InertialFilterConfig::new(ImuSpec::tactical()).expect("config"),
        InertialFilterConfig {
            filter_kind, with_filter_kind = FusionFilterKind::Ukf;
            imu_model, with_imu_model = ImuErrorModel {
                bias: ImuBias { accel_mps2: [1.5; 3], gyro_rps: [2.5; 3] },
                ..ImuErrorModel::default()
            };
            imu_to_body_dcm, with_imu_to_body_dcm = [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]];
            loose, with_loose = loose;
            tight, with_tight = tight;
            ukf_update_options, with_ukf_update_options = ukf;
        } constructor { imu_spec, mechanization }
    );
    // `MechanizationConfig` has one value so far.
    let config = InertialFilterConfig::new(ImuSpec::tactical()).expect("config");
    assert_eq!(
        config.with_mechanization(MechanizationConfig::default()),
        config
    );
}

#[test]
fn labels_round_trip() {
    check_labels!(OpsMode {
        Improved = "improved",
        Afspc = "afspc",
    });
    check_labels!(IonexCoveragePolicy {
        Strict = "strict",
        Hold = "hold",
    });
    check_labels!(IonexMissingNodePolicy {
        Strict = "strict",
        Renormalize = "renormalize",
    });
    check_labels!(IonexMappingPolicy {
        Declared = "declared",
        SingleLayer = "single_layer",
    });
    check_labels!(DtedInterpolation {
        NearestPosting = "nearest_posting",
        Bilinear = "bilinear",
    });
    check_labels!(HorizonCoveragePolicy {
        RequireComplete = "require_complete",
        AllowPartial = "allow_partial",
    });
}

#[test]
fn time_labels_round_trip() {
    check_labels!(Iso8601DateFormat {
        Calendar = "calendar",
        Ordinal = "ordinal",
    });
    check_labels!(Iso8601Separator {
        T = "t",
        Space = "space",
    });
    check_labels!(Iso8601UtcSuffix {
        Auto = "auto",
        None = "none",
    });
    check_labels!(CdsDayWidth {
        Bits16 = "bits_16",
        Bits24 = "bits_24",
    });
    check_labels!(CdsSubmillisResolution {
        None = "none",
        Microseconds = "microseconds",
        Picoseconds = "picoseconds",
    });
    check_labels!(TimeRounding {
        Nearest = "nearest",
        Floor = "floor",
    });
    check_labels!(LeapSecondHandling {
        Refuse = "refuse",
        FollowingSecond = "following_second",
    });
    check_labels!(C04Series {
        Eop20C04 = "eop_20_c04",
        Eop14C04 = "eop_14_c04",
    });
    check_labels!(LeapSecondFileFormat {
        LeapSecondsList = "leap_seconds_list",
        IersLeapSecondDat = "iers_leap_second_dat",
        UsnoTaiUtcDat = "usno_tai_utc_dat",
    });
    check_labels!(ValidityMode {
        Strict = "strict",
        Permissive = "permissive",
    });
    check_labels!(DegradeReason {
        BeforeCoverage = "before_coverage",
        AfterCoverage = "after_coverage",
    });
    check_labels!(TimeScaleInputErrorKind {
        Missing = "missing",
        NonFinite = "non_finite",
        NotPositive = "not_positive",
        Negative = "negative",
        OutOfRange = "out_of_range",
        FloatParse = "float_parse",
        IntParse = "int_parse",
        InvalidCivilDate = "invalid_civil_date",
        InvalidCivilTime = "invalid_civil_time",
    });
    check_labels!(TimeOffsetErrorCode {
        EpochRequired = "epoch_required",
        Unsupported = "unsupported",
        NonFiniteEpoch = "non_finite_epoch",
    });
    check_labels!(EopFlag {
        Final = "final",
        Predicted = "predicted",
    });
    check_labels!(FinalsValueSource {
        BulletinB = "bulletin_b",
        BulletinAFinal = "bulletin_a_final",
        BulletinAPredicted = "bulletin_a_predicted",
    });
    check_labels!(CelestialPoleConvention {
        Iau2000A = "iau2000a",
        Iau1980 = "iau1980",
    });
    check_labels!(MissingFieldPolicy {
        SkipRow = "skip_row",
        Zero = "zero",
        Keep = "keep",
    });
}
