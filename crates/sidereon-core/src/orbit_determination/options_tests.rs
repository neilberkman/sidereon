//! Options that no samples can be fitted with.

use std::sync::Arc;

use super::*;
use crate::astro::forces::{
    J2Gravity, SolidEarthPoleTideGravity, SolidEarthTideGravity, SpaceWeather,
    SphericalHarmonicGravityConfig, TideSystem, ZonalDegrees, ZonalGravity,
};
use crate::astro::frames::TdbEarthOrientationProvider;
use crate::astro::propagator::ForceModelComponents;
use crate::astro::time::civil::j2000_seconds;

/// Options a fit refuses for any samples, and the refusal.
pub(crate) struct Refused {
    pub(crate) label: &'static str,
    pub(crate) options: OrbitFitOptions,
    pub(crate) mode: ValidityMode,
    pub(crate) refusal: OrbitFitOptionsError,
}

pub(crate) fn drag(space_weather: SpaceWeather) -> DragParameters {
    DragParameters::from_bc_factor_m2_kg(0.02, space_weather, 100.0).unwrap()
}

/// Fixed space weather no density can be computed from.
pub(crate) fn unusable_fixed_weather() -> SpaceWeatherSource {
    SpaceWeatherSource::Fixed(SpaceWeather {
        f107: f64::NAN,
        ..SpaceWeather::default()
    })
}

fn frames(mode: ValidityMode) -> PropagationContext {
    PropagationContext::new().with_body_fixed_frame_provider(Arc::new(
        TdbEarthOrientationProvider::new().with_validity(mode),
    ))
}

pub(crate) fn with_components(edit: impl FnOnce(&mut ForceModelComponents)) -> OrbitFitOptions {
    let mut components = ForceModelComponents::earth_phase_a(None);
    edit(&mut components);
    OrbitFitOptions {
        force_model: ForceModelKind::Composite { components },
        ..OrbitFitOptions::default()
    }
}

pub(crate) fn with_estimator(
    estimator: OrbitFitEstimator,
    edit: impl FnOnce(&mut OrbitFitOptions),
) -> OrbitFitOptions {
    let mut options = OrbitFitOptions {
        estimator,
        ..OrbitFitOptions::default()
    };
    edit(&mut options);
    options
}

/// One case for each check of the fit's options.
pub(crate) fn refused_options() -> Vec<Refused> {
    use OrbitFitEstimator::{Auto, NormalizedQr, TrustRegion};

    let input =
        |text: &str| OrbitFitOptionsError::Propagation(PropagationError::InvalidInput(text.into()));
    let solver = |field, reason| {
        OrbitFitOptionsError::LeastSquares(SolveError::InvalidInput { field, reason })
    };
    let mut cases = Vec::new();
    let mut case = |label, options, refusal| {
        cases.push(Refused {
            label,
            options,
            mode: ValidityMode::Permissive,
            refusal,
        });
    };

    case(
        "no residual count",
        with_estimator(Auto, |options| options.min_ledger_samples = 0),
        OrbitFitOptionsError::InvalidOption {
            field: "min_ledger_samples",
            reason: "not positive",
        },
    );
    case(
        "strict frames in a permissive fit",
        with_estimator(Auto, |options| {
            options.propagation_context = frames(ValidityMode::Strict);
        }),
        OrbitFitOptionsError::Ut1ValidityMismatch {
            fit: ValidityMode::Permissive,
            provider: Ut1ProviderRole::Propagation,
            provider_mode: ValidityMode::Strict,
        },
    );

    // The force model cannot be built.
    for estimator in [Auto, NormalizedQr, TrustRegion] {
        case(
            "space weather without drag",
            with_estimator(estimator, |options| {
                options.space_weather = Some(SpaceWeatherSource::Fixed(SpaceWeather::default()));
            }),
            input("space weather source without drag"),
        );
    }
    case(
        "two gravity fields",
        with_components(|components| {
            components.spherical_harmonic =
                Some(SphericalHarmonicGravityConfig::egm96(4, 4).unwrap());
        }),
        input("zonal and spherical harmonic gravity cannot both be selected"),
    );
    case(
        "tide of another tide system",
        with_components(|components| {
            components.solid_earth_tide = Some(SolidEarthTideGravity {
                tide_system: TideSystem::ZeroTide,
                ..SolidEarthTideGravity::default()
            });
        }),
        input(
            "solid Earth tide is set for a ZeroTide geopotential but the selected field is TideFree",
        ),
    );
    case(
        "harmonics to degree one",
        with_components(|components| {
            components.zonal = None;
            let mut gravity = SphericalHarmonicGravityConfig::egm96(2, 0).unwrap();
            gravity.max_degree = 1;
            components.spherical_harmonic = Some(gravity);
        }),
        input("max_degree must be at least 2"),
    );

    // A force needs frames the propagation context does not hold.
    let tide_frames = "solid Earth tide geopotential forces require a body-fixed frame provider";
    for estimator in [Auto, NormalizedQr, TrustRegion] {
        case(
            "solid tide without frames",
            OrbitFitOptions {
                estimator,
                ..with_components(|components| {
                    components.solid_earth_tide = Some(SolidEarthTideGravity::default());
                })
            },
            input(tide_frames),
        );
    }
    case(
        "pole tide without frames",
        with_components(|components| {
            components.solid_earth_pole_tide = Some(SolidEarthPoleTideGravity::default());
        }),
        input(tide_frames),
    );
    case(
        "tesseral harmonics without frames",
        with_components(|components| {
            components.zonal = None;
            components.spherical_harmonic =
                Some(SphericalHarmonicGravityConfig::egm96(4, 4).unwrap());
        }),
        input("non-zonal spherical-harmonic gravity requires a body-fixed frame provider"),
    );

    // A force refuses its constants.
    case(
        "two-body constant",
        with_estimator(TrustRegion, |options| {
            options.force_model = ForceModelKind::TwoBody {
                mu_km3_s2: f64::NAN,
            };
        }),
        input("mu must be finite"),
    );
    let j2 = J2Gravity::default();
    case(
        "J2 constant",
        with_estimator(Auto, |options| {
            options.force_model = ForceModelKind::TwoBodyJ2 {
                mu_km3_s2: j2.mu,
                re_km: j2.re,
                j2: f64::INFINITY,
            };
        }),
        input("J2 constants must be finite"),
    );
    case(
        "zonal radius",
        with_components(|components| components.zonal.as_mut().unwrap().re_km = f64::NAN),
        input("zonal constants must be finite"),
    );
    case(
        "zonal coefficient",
        with_components(|components| {
            components.zonal.as_mut().unwrap().coefficients.j5 = f64::NAN;
        }),
        input("active zonal coefficients must be finite"),
    );
    case(
        "solar constant",
        with_components(|components| {
            components.third_body.as_mut().unwrap().gm_sun_km3_s2 = f64::NAN;
        }),
        input("solar gravitational parameter must be finite"),
    );
    case(
        "lunar constant",
        with_components(|components| {
            components.third_body.as_mut().unwrap().gm_moon_km3_s2 = f64::INFINITY;
        }),
        input("lunar gravitational parameter must be finite"),
    );
    case(
        "relativity constant",
        with_components(|components| components.relativity.as_mut().unwrap().mu_km3_s2 = f64::NAN),
        input("relativity constants must be finite"),
    );
    case(
        "speed of light",
        with_components(|components| components.relativity.as_mut().unwrap().c_km_s = 0.0),
        input("c_km_s must be positive"),
    );
    case(
        "solid tide constant",
        OrbitFitOptions {
            propagation_context: frames(ValidityMode::Permissive),
            ..with_components(|components| {
                components.solid_earth_tide = Some(SolidEarthTideGravity {
                    gm_moon_km3_s2: 0.0,
                    ..SolidEarthTideGravity::default()
                });
            })
        },
        input("gm_moon_km3_s2 must be positive"),
    );
    case(
        "pole tide constant",
        OrbitFitOptions {
            propagation_context: frames(ValidityMode::Permissive),
            ..with_components(|components| {
                components.solid_earth_pole_tide = Some(SolidEarthPoleTideGravity {
                    reference_radius_km: f64::NAN,
                    ..SolidEarthPoleTideGravity::default()
                });
            })
        },
        input("reference_radius_km must be finite"),
    );
    // Trust region propagates without a central mass, normalized QR does not.
    case(
        "no central mass",
        with_estimator(NormalizedQr, |options| {
            options.force_model = ForceModelKind::TwoBody { mu_km3_s2: 0.0 };
        }),
        input("Cartesian batch fit options"),
    );

    // The integrator refuses its options.
    for estimator in [Auto, NormalizedQr, TrustRegion] {
        case(
            "initial step",
            with_estimator(estimator, |options| {
                options.integrator_options.initial_step = f64::NAN;
            }),
            input("initial_step not finite"),
        );
        case(
            "relative tolerance",
            with_estimator(estimator, |options| {
                options.integrator_options.rel_tol = 0.0;
            }),
            input("rel_tol not positive"),
        );
        case(
            "Runge-Kutta 4 maximum step",
            with_estimator(estimator, |options| {
                options.integrator = IntegratorKind::Rk4;
                options.integrator_options.max_step = -1.0;
            }),
            input("max_step not positive"),
        );
        case(
            "no steps",
            with_estimator(estimator, |options| {
                options.integrator_options.max_steps = 0;
            }),
            OrbitFitOptionsError::Propagation(PropagationError::MaxStepsExceeded),
        );
    }
    for estimator in [NormalizedQr, TrustRegion] {
        case(
            "crossed step bounds",
            with_estimator(estimator, |options| {
                options.integrator_options.method = Some(IntegrationMethod::DormandPrince853);
                options.integrator_options.min_step = 60.0;
                options.integrator_options.max_step = 30.0;
            }),
            input("min_step exceeds max_step"),
        );
        case(
            "Dormand-Prince 5(4) minimum step",
            with_estimator(estimator, |options| {
                options.integrator_options.method = Some(IntegrationMethod::DormandPrince54);
                options.integrator_options.min_step = 0.0;
            }),
            input("min_step not positive"),
        );
    }

    // The solver refuses its options.
    case(
        "no evaluations",
        with_estimator(Auto, |options| options.solver_options.max_nfev = 0),
        solver("max_nfev", "not positive"),
    );
    case(
        "no evaluations of normalized QR",
        with_estimator(NormalizedQr, |options| options.solver_options.max_nfev = 0),
        input("Cartesian batch fit options"),
    );
    case(
        "one evaluation of normalized QR",
        with_estimator(NormalizedQr, |options| options.solver_options.max_nfev = 1),
        OrbitFitOptionsError::DidNotConverge { iterations: 0 },
    );
    for estimator in [Auto, TrustRegion] {
        case(
            "gradient tolerance",
            with_estimator(estimator, |options| options.solver_options.gtol = f64::NAN),
            solver("gtol", "not finite"),
        );
        case(
            "cost tolerance",
            with_estimator(estimator, |options| options.solver_options.ftol = 0.0),
            solver("ftol", "not positive"),
        );
        case(
            "step tolerance",
            with_estimator(estimator, |options| options.solver_options.xtol = -1.0),
            solver("xtol", "not positive"),
        );
    }
    cases.push(Refused {
        label: "permissive frames in a strict fit",
        options: with_estimator(Auto, |options| {
            options.propagation_context = frames(ValidityMode::Permissive);
        }),
        mode: ValidityMode::Strict,
        refusal: OrbitFitOptionsError::Ut1ValidityMismatch {
            fit: ValidityMode::Strict,
            provider: Ut1ProviderRole::Propagation,
            provider_mode: ValidityMode::Permissive,
        },
    });
    cases
}

/// Ten samples of a two-body orbit of radius `radius_km`, 120 s apart.
fn arc(satellite: GnssSatelliteId, radius_km: f64) -> Vec<PreciseEphemerisSample> {
    let start = j2000_seconds(2020, 6, 25, 0, 0, 0.0) as i64;
    let speed = (crate::astro::constants::MU_EARTH / radius_km).sqrt();
    let (sin, cos) = libm::sincos(0.9);
    let propagator = StatePropagator::new(
        start as f64,
        [radius_km, 0.0, 0.0],
        [0.0, speed * cos, speed * sin],
        ForceModelKind::two_body(),
        IntegratorKind::Dp54,
    );
    let epochs: Vec<i64> = (0..10).map(|index| start + 120 * index).collect();
    let tdb: Vec<f64> = epochs.iter().map(|&epoch| epoch as f64).collect();
    let provider = TdbEarthOrientationProvider::default();
    propagator
        .ephemeris(&tdb)
        .unwrap()
        .into_iter()
        .zip(epochs)
        .map(|(state, epoch)| {
            let position_km = provider
                .orientation_at_tdb_seconds(state.epoch_tdb_seconds)
                .and_then(|frame| frame.gcrf_to_itrf_position_km(state.position_array()))
                .unwrap();
            PreciseEphemerisSample::new(
                satellite,
                Instant::from_nanos(TimeScale::Tdb, i128::from(epoch) * 1_000_000_000),
                position_km.map(|value| value * M_PER_KM),
                None,
            )
        })
        .collect()
}

fn satellite() -> GnssSatelliteId {
    GnssSatelliteId::new(GnssSystem::Gps, 3).unwrap()
}

fn fit(
    samples: &[PreciseEphemerisSample],
    options: &OrbitFitOptions,
    mode: ValidityMode,
) -> Result<f64, OrbitFitError> {
    fit_precise_ephemeris_sample_orbit_with_validity(samples, satellite(), options, mode)
        .map(|fit| fit.value.fits[&satellite()].fit_rms_3d_m)
}

#[test]
fn the_options_check_and_the_fit_refuse_the_same_options() {
    let samples = arc(satellite(), 26_560.0);
    for Refused {
        label,
        options,
        mode,
        refusal,
    } in refused_options()
    {
        let label = format!("{label}, {:?}", options.estimator);
        assert_eq!(
            check_fit_options(&options, mode).as_ref(),
            Err(&refusal),
            "{label}"
        );
        let error = fit(&samples, &options, mode).expect_err(&label);
        assert_eq!(
            format!("{error:?}"),
            format!("{:?}", refusal.for_satellite(satellite())),
            "{label}"
        );
    }
}

/// Options a fit accepts, near those it refuses.
#[test]
fn the_options_check_accepts_what_the_fit_accepts() {
    use OrbitFitEstimator::{Auto, NormalizedQr, TrustRegion};

    let samples = arc(satellite(), 26_560.0);
    let accepted = [
        ("default", OrbitFitOptions::default()),
        (
            "unread zonal constants",
            with_components(|components| {
                components.zonal = Some(ZonalGravity {
                    re_km: f64::NAN,
                    degrees: ZonalDegrees::NONE,
                    ..ZonalGravity::default()
                });
            }),
        ),
        (
            "unread lunar constant",
            with_components(|components| {
                let third_body = components.third_body.as_mut().unwrap();
                third_body.bodies.moon = false;
                third_body.gm_moon_km3_s2 = f64::NAN;
            }),
        ),
        (
            "infinite speed of light",
            with_components(|components| {
                components.relativity.as_mut().unwrap().c_km_s = f64::INFINITY;
            }),
        ),
        (
            "zonal harmonics without frames",
            with_components(|components| {
                components.zonal = None;
                components.spherical_harmonic =
                    Some(SphericalHarmonicGravityConfig::egm96(4, 0).unwrap());
            }),
        ),
        (
            "geometry thresholds",
            with_estimator(Auto, |options| {
                options.geometry_thresholds.cond_cutoff = f64::NAN;
                options.geometry_thresholds.gdop_cutoff = f64::INFINITY;
            }),
        ),
        (
            "solver tolerances normalized QR does not read",
            with_estimator(NormalizedQr, |options| {
                options.solver_options.gtol = f64::NAN
            }),
        ),
        (
            "a zero minimum step only normalized QR accepts",
            with_estimator(Auto, |options| options.integrator_options.min_step = 0.0),
        ),
        (
            "trust region without central gravity",
            with_estimator(TrustRegion, |options| {
                options.force_model = ForceModelKind::Composite {
                    components: ForceModelComponents {
                        zonal: Some(ZonalGravity::default()),
                        ..ForceModelComponents::EMPTY
                    },
                };
            }),
        ),
    ];
    for (label, options) in accepted {
        assert_eq!(
            check_fit_options(&options, ValidityMode::Permissive),
            Ok(()),
            "{label}"
        );
        let rms_3d_m = fit(&samples, &options, ValidityMode::Permissive)
            .unwrap_or_else(|error| panic!("{label}: {error}"));
        assert!(rms_3d_m.is_finite(), "{label}");
    }
}

#[test]
fn fixed_weather_is_refused_only_by_a_fit_that_reads_it() {
    let options = OrbitFitOptions {
        drag: Some(drag(SpaceWeather::default())),
        space_weather: Some(unusable_fixed_weather()),
        ..OrbitFitOptions::default()
    };
    let mode = ValidityMode::Permissive;
    assert_eq!(check_fit_options(&options, mode), Ok(()));

    // Above the atmosphere the density model is not evaluated.
    let high = arc(satellite(), 26_560.0);
    let usable = OrbitFitOptions {
        space_weather: Some(SpaceWeatherSource::Fixed(SpaceWeather::default())),
        ..options.clone()
    };
    assert_eq!(
        fit(&high, &options, mode).unwrap().to_bits(),
        fit(&high, &usable, mode).unwrap().to_bits()
    );

    let low = arc(satellite(), 6_878.0);
    assert!(fit(&low, &usable, mode).unwrap().is_finite());
    let error = fit(&low, &options, mode).unwrap_err();
    assert_eq!(
        unusable_weather(&error, &options),
        Some(OrbitFitOptionsError::Propagation(
            PropagationError::InvalidInput("f107 not finite".into())
        ))
    );
    assert_eq!(unusable_weather(&error, &usable), None);

    // Another failure of a fit with these options is not the weather's.
    let error = fit(&high[..1], &options, mode).unwrap_err();
    assert!(matches!(error, OrbitFitError::TooFewSamples { .. }));
    assert_eq!(unusable_weather(&error, &options), None);
}

/// Regression lock: the residual with tesseral harmonics and tides.
#[test]
fn tesseral_harmonics_and_tides_keep_the_residual_bits() {
    let options = OrbitFitOptions {
        propagation_context: frames(ValidityMode::Permissive),
        ..with_components(|components| {
            components.zonal = None;
            components.spherical_harmonic =
                Some(SphericalHarmonicGravityConfig::egm96(4, 4).unwrap());
            components.solid_earth_tide = Some(SolidEarthTideGravity::default());
            components.solid_earth_pole_tide = Some(SolidEarthPoleTideGravity::default());
        })
    };
    let samples = arc(satellite(), 26_560.0);
    let rms_3d_m = fit(&samples, &options, ValidityMode::Permissive).unwrap();
    assert_eq!(rms_3d_m.to_bits(), 0x4005_b1a2_e2d9_b892, "{rms_3d_m:?}");
}
