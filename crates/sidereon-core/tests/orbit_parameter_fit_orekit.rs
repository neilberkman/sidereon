//! Cartesian position fits referenced to Orekit 13.1.10 and Hipparchus 4.0.3.
//! The SP3 arc covers 289 CODE MGEX positions of GPS G03 on 2020-06-25.
//! A short synthetic arc samples penumbra at fractional TT epochs.

#![cfg(sidereon_repo_tests)]

use std::sync::Arc;

use serde_json::Value;
use sidereon_core as core_api;
use sidereon_core::astro::de::DeEphemeris;
use sidereon_core::astro::frames::{Iers2010EarthOrientationProvider, Iers2010EopSample};
use sidereon_core::astro::propagator::{
    ForceModelKind, IntegrationMethod, IntegratorKind, IntegratorOptions, PropagationContext,
};
use sidereon_core::astro::time::civil::split_julian_date_from_j2000_seconds;
use sidereon_core::astro::time::model::{Instant, JulianDateSplit, TimeScale};
use sidereon_core::ephemeris::Sp3;
use sidereon_core::orbit_determination::{
    fit_inertial_orbit_parameters, fit_inertial_orbit_parameters_with_formal_covariance,
    fit_sp3_ecef_orbit_parameters, fit_sp3_ecef_orbit_parameters_with_formal_covariance,
    fit_sp3_ecef_precise_orbit, FormalOrbitParameterFit, NormalizedQrOptions, OrbitFitCovariance,
    OrbitFitOptions, OrbitParameterCovariance, OrbitParameterEstimator, OrbitParameterFit,
    OrbitParameterFitOptions,
};

#[path = "orbit_parameter_fit_oracle_data/mod.rs"]
mod oracle;
#[path = "orbit_parameter_fit_release/mod.rs"]
mod shipped;

use oracle::{bits, f, fixture, g03, guess, inertial_samples, options, options_with_area, vector};

fn product() -> Sp3 {
    Sp3::parse(include_bytes!(
        "fixtures/sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3"
    ))
    .unwrap()
}

fn estimates(fit: &OrbitParameterFit) -> impl Iterator<Item = f64> + '_ {
    fit.initial_state
        .position_array()
        .into_iter()
        .chain(fit.initial_state.velocity_array())
        .chain(fit.force_parameters.iter().map(|parameter| parameter.value))
}

fn compare_fit(fit: &OrbitParameterFit, case: &Value, observations: &Value) {
    let label = case["name"].as_str().unwrap();
    let expected = vector(&case["fit_initial_position_km"])
        .into_iter()
        .chain(vector(&case["fit_initial_velocity_km_s"]))
        .chain(
            fit.force_parameters
                .iter()
                .map(|p| f(&case["fit_parameters"][&p.name])),
        );
    for ((actual, expected), name) in estimates(fit).zip(expected).zip(&fit.parameter_names) {
        bits(actual, expected, format_args!("{label} {name}"));
    }
    let OrbitParameterCovariance::Estimated {
        matrix,
        correlation,
        variance_factor,
        degrees_of_freedom,
    } = &fit.covariance
    else {
        panic!("{label}: covariance");
    };
    assert_eq!(
        *degrees_of_freedom,
        3 * fit.residuals.len() - fit.parameter_names.len()
    );
    let expected_vf = f(&case["variance_factor"]);
    bits(
        *variance_factor,
        expected_vf,
        format_args!("{label} variance factor"),
    );
    let order = case["parameter_order"].as_array().unwrap();
    assert_eq!(fit.parameter_names.len(), order.len());
    assert_eq!(fit.force_parameters.len() + 6, order.len());
    assert_eq!(matrix.shape(), (order.len(), order.len()));
    assert_eq!(correlation.shape(), (order.len(), order.len()));
    let fixture_index = |i: usize, name: &str| {
        if i < 6 {
            i
        } else {
            order.iter().position(|item| item == name).unwrap()
        }
    };
    for (i, a) in fit.parameter_names.iter().enumerate() {
        let k = fixture_index(i, a);
        let expected_var = expected_vf * f(&case["covariance_fit_units"][k][k]);
        bits(
            fit.sigma(a).unwrap(),
            expected_var.sqrt(),
            format_args!("{label} sigma {a}"),
        );
        for (j, b) in fit.parameter_names.iter().enumerate() {
            let l = fixture_index(j, b);
            bits(
                matrix[(i, j)],
                expected_vf * f(&case["covariance_fit_units"][k][l]),
                format_args!("{label} covariance {a} {b}"),
            );
            bits(
                correlation[(i, j)],
                f(&case["correlation"][k][l]),
                format_args!("{label} correlation {a} {b}"),
            );
        }
    }
    assert_eq!(
        fit.iterations + 1,
        case["iterations"].as_u64().unwrap() as usize,
        "{label}"
    );
    bits(
        fit.seed_rms_3d_m,
        f(&case["seed_rms_3d_m"]),
        format_args!("{label} seed RMS"),
    );
    bits(
        fit.residual_stats.rms_3d_m,
        f(&case["rtn_rms_3d_m"]),
        format_args!("{label} RTN 3D RMS"),
    );
    assert_eq!(fit.residual_stats.n, fit.residuals.len());
    assert!(fit.condition_number.is_finite() && fit.condition_number > 1.0);
    assert_eq!(fit.residuals.len(), observations.as_array().unwrap().len());
    assert_eq!(
        fit.residuals.len(),
        case["rtn_residuals_m"].as_array().unwrap().len()
    );
    for (i, residual) in fit.residuals.iter().enumerate() {
        bits(
            residual.elapsed_tt_s,
            f(&observations[i]["elapsed_s"]),
            format_args!("{label} epoch {i}"),
        );
        for (j, actual) in [residual.radial_m, residual.along_m, residual.cross_m]
            .into_iter()
            .enumerate()
        {
            bits(
                actual,
                f(&case["rtn_residuals_m"][i][j]),
                format_args!("{label} residual {i} {j}"),
            );
        }
    }
    // The RTN residuals and RMS are computed from Orekit's propagated states.
    // OrbitParameterFit::covariance scales Orekit's physical covariance by
    // variance_factor; FormalOrbitParameterFit::formal_covariance keeps it unscaled.
    for (i, actual) in [
        fit.residual_stats.radial_rms_m,
        fit.residual_stats.along_rms_m,
        fit.residual_stats.cross_rms_m,
    ]
    .into_iter()
    .enumerate()
    {
        bits(
            actual,
            f(&case["rtn_rms_m"][i]),
            format_args!("{label} RTN RMS {i}"),
        );
    }
}

fn compare_formal_fit(detailed: &FormalOrbitParameterFit, case: &Value, observations: &Value) {
    compare_fit(&detailed.fit, case, observations);
    let label = case["name"].as_str().unwrap();
    assert_eq!(
        detailed.evaluations,
        Some(case["evaluations"].as_u64().unwrap() as usize),
        "{label}"
    );
    let formal = detailed
        .formal_covariance
        .as_ref()
        .unwrap_or_else(|| panic!("{label}: formal covariance"));
    assert_eq!(
        formal.degrees_of_freedom,
        3 * detailed.fit.residuals.len() - detailed.fit.parameter_names.len()
    );
    bits(
        formal
            .variance_factor
            .unwrap_or_else(|| panic!("{label}: formal variance factor")),
        f(&case["variance_factor"]),
        format_args!("{label} formal variance factor"),
    );
    let order = case["parameter_order"].as_array().unwrap();
    assert_eq!(formal.matrix.shape(), (order.len(), order.len()));
    assert_eq!(formal.correlation.shape(), (order.len(), order.len()));
    let fixture_index = |i: usize, name: &str| {
        if i < 6 {
            i
        } else {
            order.iter().position(|item| item == name).unwrap()
        }
    };
    for (i, a) in detailed.fit.parameter_names.iter().enumerate() {
        let k = fixture_index(i, a);
        bits(
            detailed.sigma(a).unwrap(),
            f(&case["formal_sigmas_fit_units"][k]),
            format_args!("{label} formal sigma {a}"),
        );
        for (j, b) in detailed.fit.parameter_names.iter().enumerate() {
            let l = fixture_index(j, b);
            bits(
                formal.matrix[(i, j)],
                f(&case["covariance_fit_units"][k][l]),
                format_args!("{label} formal covariance {a} {b}"),
            );
            bits(
                formal.correlation[(i, j)],
                f(&case["correlation"][k][l]),
                format_args!("{label} formal correlation {a} {b}"),
            );
            bits(
                detailed.correlation(a, b).unwrap(),
                f(&case["correlation"][k][l]),
                format_args!("{label} formal correlation accessor {a} {b}"),
            );
        }
    }
}

#[test]
fn default_state_only_sp3_fit_matches_orekit() {
    // The analytic case supplies the crate's Sun and Moon positions and TDB−TT
    // argument. The DE440 case obtains them from Orekit. The test
    // sun_moon_eci_matches_rtklib_analytic_series_bit_for_bit pins the
    // mean-of-date series independently, and analytic_bodies_and_field_rates_match_mpmath
    // checks GCRS positions and rates.
    compare_state_only_sp3_fit(
        include_str!("fixtures/orbit_determination/orbit_state_fit_orekit.json"),
        &OrbitFitOptions::default(),
        "--state-only",
        "-Dportable.math.library=<library> -cp <classes>:<classpath>",
    );
}

#[test]
fn default_state_only_sp3_fit_with_de440_matches_orekit() {
    let ephemeris =
        DeEphemeris::from_bytes(include_bytes!("fixtures/bodies/de440/lnxp1990.440")).unwrap();
    let mut options = OrbitFitOptions::default();
    options.propagation_context = PropagationContext::new().with_de_ephemeris(Arc::new(ephemeris));
    compare_state_only_sp3_fit(
        include_str!("fixtures/orbit_determination/orbit_state_fit_de440_orekit.json"),
        &options,
        "--state-only --de440",
        "-cp <classes>:<classpath>",
    );
}

fn compare_state_only_sp3_fit(
    json: &str,
    options: &OrbitFitOptions,
    arguments: &str,
    java_flags: &str,
) {
    let fixture: Value = serde_json::from_str(json).unwrap();
    assert_eq!(fixture["_source"]["arguments"], arguments);
    assert_eq!(fixture["_source"]["java_flags"], java_flags);
    assert_eq!(fixture["_source"]["orekit"], "13.1.10");
    assert_eq!(fixture["_source"]["hipparchus"], "4.0.3");
    assert_eq!(
        fixture["_source"]["time_reference"],
        "skyfield.timelib.tdb_minus_tt"
    );
    assert_eq!(fixture["_source"]["skyfield"], "1.54");
    assert_eq!(fixture["_source"]["numpy"], "2.5.5");
    assert_eq!(fixture["_source"]["numpy_flags"], "-ffp-contract=off");
    let shim = &fixture["_source"]["portable_math_shim"];
    assert_eq!(shim["libm_version"], "0.2.16");
    assert_eq!(shim["sin_calls"], 14);
    let case = &fixture["state_only"];
    assert!(case["estimated"].as_array().unwrap().is_empty());
    let expected = &case["ledger"];
    let satellite = g03();
    let report =
        fit_sp3_ecef_precise_orbit(&product(), satellite, &orientation(&fixture), options).unwrap();
    let fit = &report.fits[&satellite];
    let state = fit.initial_state;
    bits(
        state.epoch_tdb_seconds,
        f(&expected["start_tdb_s"]),
        "epoch",
    );
    let target = vector(&case["fit_initial_position_km"])
        .into_iter()
        .chain(vector(&case["fit_initial_velocity_km_s"]));
    for (axis, (actual, target)) in state
        .position_array()
        .into_iter()
        .chain(state.velocity_array())
        .zip(target)
        .enumerate()
    {
        bits(actual, target, format_args!("state component {axis}"));
    }
    // Orekit counts the seed evaluation before the first Gauss–Newton step.
    assert_eq!(
        fit.iterations + 1,
        case["iterations"].as_u64().unwrap() as usize
    );
    assert_eq!(
        fit.iterations + 1,
        case["evaluations"].as_u64().unwrap() as usize
    );
    bits(fit.seed_rms_3d_m, f(&case["seed_rms_3d_m"]), "seed RMS");
    bits(fit.fit_rms_3d_m, f(&expected["rtn_rms_3d_m"]), "fit RMS");
    assert_eq!(fit.geometry_quality.rank, 6);
    let count = expected["n"].as_u64().unwrap() as usize;
    assert_eq!(fit.geometry_quality.redundancy, 3 * count as i32 - 6);
    let OrbitFitCovariance::Estimated { matrix } = &fit.covariance else {
        panic!("expected a state covariance");
    };
    for (i, row) in matrix.iter().enumerate() {
        for (j, &value) in row.iter().enumerate() {
            bits(
                value,
                f(&case["covariance"][i][j]),
                format_args!("covariance {i} {j}"),
            );
        }
    }
    let ledger = report.ledger;
    let span = ledger.arc_span;
    assert_eq!(span.time_scale, TimeScale::Tdb);
    bits(span.start_j2000_s, f(&expected["start_tdb_s"]), "arc start");
    bits(span.end_j2000_s, f(&expected["end_tdb_s"]), "arc end");
    bits(span.duration_s, f(&expected["duration_s"]), "arc duration");
    assert_eq!(ledger.per_sat.len(), 1);
    assert_eq!(ledger.per_constellation.len(), 1);
    for stats in [
        ledger.per_sat[&satellite],
        ledger.per_constellation[&satellite.system],
    ] {
        assert_eq!(stats.n, count);
        assert!(!stats.low_sample_count);
        let [r, t, n] = vector(&expected["rtn_rms_m"]);
        bits(stats.radial_rms_m, r, "radial RMS");
        bits(stats.along_rms_m, t, "along-track RMS");
        bits(stats.cross_rms_m, n, "cross-track RMS");
        bits(stats.rms_3d_m, f(&expected["rtn_rms_3d_m"]), "ledger RMS");
    }
}

#[test]
fn default_options_fit_matches_orekit() {
    let defaults = OrbitParameterFitOptions::default();
    assert_eq!(
        defaults.estimator,
        OrbitParameterEstimator::NormalizedQr(NormalizedQrOptions::default())
    );
    assert_eq!(defaults.integrator, IntegratorKind::Dp54);
    assert_eq!(defaults.integrator_options.method, None);
    assert_eq!(defaults.force_model, ForceModelKind::earth_phase_a(None));
    assert_eq!(
        IntegratorOptions::default().method,
        Some(IntegrationMethod::Automatic)
    );

    let fixture = fixture();
    let observations = &fixture["observations"];
    let seed = guess(observations, &fixture["initial_guess"]);
    let samples = inertial_samples(observations);
    let product = product();
    let provider = orientation(&fixture);

    // Default options with ForceModelKind::earth_phase_a(None) and the default
    // analytic Sun/Moon ephemeris (which has no built-in Orekit counterpart and
    // is supplied through the oracle's SeriesBody).
    let inertial_default =
        fit_inertial_orbit_parameters(&samples, g03(), Some(seed), &defaults).unwrap();
    compare_fit(&inertial_default, &fixture["default_case"], observations);
    let inertial_default_formal = fit_inertial_orbit_parameters_with_formal_covariance(
        &samples,
        g03(),
        Some(seed),
        &defaults,
    )
    .unwrap();
    assert_eq!(inertial_default_formal.fit, inertial_default);
    compare_formal_fit(
        &inertial_default_formal,
        &fixture["default_case"],
        observations,
    );
    let sp3_default =
        fit_sp3_ecef_orbit_parameters(&product, g03(), &provider, Some(seed), &defaults).unwrap();
    compare_fit(&sp3_default, &fixture["default_case"], observations);
    let sp3_default_formal = fit_sp3_ecef_orbit_parameters_with_formal_covariance(
        &product,
        g03(),
        &provider,
        Some(seed),
        &defaults,
    )
    .unwrap();
    assert_eq!(sp3_default_formal.fit, sp3_default);
    compare_formal_fit(&sp3_default_formal, &fixture["default_case"], observations);

    // Default options with DE440 attached: every force component and body
    // ephemeris corresponds directly to Orekit's built-in models.
    let ephemeris =
        DeEphemeris::from_bytes(include_bytes!("fixtures/bodies/de440/lnxp1990.440")).unwrap();
    let mut de440_defaults = OrbitParameterFitOptions::default();
    de440_defaults.propagation_context =
        PropagationContext::new().with_de_ephemeris(Arc::new(ephemeris));
    let inertial_de440 =
        fit_inertial_orbit_parameters(&samples, g03(), Some(seed), &de440_defaults).unwrap();
    compare_fit(
        &inertial_de440,
        &fixture["default_case_de440"],
        observations,
    );
    let inertial_de440_formal = fit_inertial_orbit_parameters_with_formal_covariance(
        &samples,
        g03(),
        Some(seed),
        &de440_defaults,
    )
    .unwrap();
    assert_eq!(inertial_de440_formal.fit, inertial_de440);
    compare_formal_fit(
        &inertial_de440_formal,
        &fixture["default_case_de440"],
        observations,
    );
    let sp3_de440 =
        fit_sp3_ecef_orbit_parameters(&product, g03(), &provider, Some(seed), &de440_defaults)
            .unwrap();
    compare_fit(&sp3_de440, &fixture["default_case_de440"], observations);
    let sp3_de440_formal = fit_sp3_ecef_orbit_parameters_with_formal_covariance(
        &product,
        g03(),
        &provider,
        Some(seed),
        &de440_defaults,
    )
    .unwrap();
    assert_eq!(sp3_de440_formal.fit, sp3_de440);
    compare_formal_fit(
        &sp3_de440_formal,
        &fixture["default_case_de440"],
        observations,
    );
}

#[test]
fn fits_of_the_same_observations_agree_with_orekit() {
    let fixture = fixture();
    let de: Value = serde_json::from_str(include_str!(
        "fixtures/orbit_determination/orbit_parameter_fit_de440_orekit.json"
    ))
    .unwrap();
    let observations = &fixture["observations"];
    let seed = guess(observations, &fixture["initial_guess"]);
    let samples = inertial_samples(observations);
    // The ECOM2 arcs stay sunlit, where the crate's lighting factor is one.
    // The once-per-revolution empirical cases (`state_rtn_once_per_rev` and
    // `state_mixed_empirical`) use the generator's `ArgumentOfLatitudeHarmonic`
    // force model, so they verify Orekit's estimator rather than an Orekit
    // built-in harmonic model.
    for case in fixture["cases"].as_array().unwrap().iter().chain([&de]) {
        let mut options = options(&fixture, case);
        if case["name"] == "state_cr_de440" {
            let ephemeris =
                DeEphemeris::from_bytes(include_bytes!("fixtures/bodies/de440/lnxp1990.440"))
                    .unwrap();
            options.propagation_context =
                PropagationContext::new().with_de_ephemeris(Arc::new(ephemeris));
        }
        let fit = fit_inertial_orbit_parameters_with_formal_covariance(
            &samples,
            g03(),
            Some(seed),
            &options,
        )
        .unwrap_or_else(|err| panic!("{}: {err}", case["name"]));
        compare_formal_fit(&fit, case, observations);
    }
}

fn assert_penumbra_fit_close_to_orekit(
    detailed: &FormalOrbitParameterFit,
    case: &Value,
    observations: &Value,
    pos_bound_m: f64,
    vel_bound_mm_s: f64,
    cr_bound: f64,
    rms_bound_m: f64,
) {
    let label = case["name"].as_str().unwrap();
    let fit = &detailed.fit;
    let exp_pos = vector(&case["fit_initial_position_km"]);
    let exp_vel = vector(&case["fit_initial_velocity_km_s"]);
    let exp_cr = f(&case["fit_parameters"]["srp.cr"]);
    let pos_diff_m = (0..3)
        .map(|i| {
            let d = fit.initial_state.position_array()[i] - exp_pos[i];
            d * d
        })
        .sum::<f64>()
        .sqrt()
        * 1.0e3;
    let vel_diff_mm_s = (0..3)
        .map(|i| {
            let d = fit.initial_state.velocity_array()[i] - exp_vel[i];
            d * d
        })
        .sum::<f64>()
        .sqrt()
        * 1.0e6;
    let cr_diff = (fit.force_parameters[0].value - exp_cr).abs();
    assert!(
        pos_diff_m <= pos_bound_m,
        "{label}: pos_diff {pos_diff_m:e} m > {pos_bound_m:e} m"
    );
    assert!(
        vel_diff_mm_s <= vel_bound_mm_s,
        "{label}: vel_diff {vel_diff_mm_s:e} mm/s > {vel_bound_mm_s:e} mm/s"
    );
    assert!(
        cr_diff <= cr_bound,
        "{label}: cr_diff {cr_diff:e} > {cr_bound:e}"
    );
    assert!(
        fit.residual_stats.rms_3d_m <= rms_bound_m,
        "{label}: rms {:e} m > {rms_bound_m:e} m",
        fit.residual_stats.rms_3d_m
    );
    assert_eq!(fit.residuals.len(), observations.as_array().unwrap().len());
    assert!(fit.condition_number.is_finite() && fit.condition_number > 1.0);
    let formal = detailed
        .formal_covariance
        .as_ref()
        .unwrap_or_else(|| panic!("{label}: formal covariance"));
    assert_eq!(
        formal.degrees_of_freedom,
        3 * fit.residuals.len() - fit.parameter_names.len()
    );
    assert!(matches!(
        fit.covariance,
        OrbitParameterCovariance::Estimated { .. }
    ));
}

#[test]
fn fit_in_penumbra_with_fractional_epochs_matches_orekit() {
    let fixture = fixture();
    let eclipse = &fixture["eclipse"];
    let observations = &eclipse["observations"];
    assert_ne!(observations[0]["tt_attoseconds"].as_i64().unwrap(), 0);
    assert_ne!(f(&observations[1]["elapsed_s"]).fract(), 0.0);
    let samples = inertial_samples(observations);
    let seed = guess(observations, &eclipse["initial_guess"]);
    let case = &eclipse["case"];
    let fit = fit_inertial_orbit_parameters_with_formal_covariance(
        &samples,
        g03(),
        Some(seed),
        &options(&fixture, case),
    )
    .unwrap();
    // Penumbra lighting uses the cancellation-free lens-area form rather than
    // Orekit 13.1.10's cancelling formula; the fixture observations came from
    // Orekit, so C_R shifts by ~2.4e-5 while the fitted state stays within
    // nanometres and post-fit RMS stays below 2e-8 m.
    assert_penumbra_fit_close_to_orekit(&fit, case, observations, 1.0e-8, 1.0e-7, 5.0e-5, 2.0e-8);
}

#[test]
fn fit_across_earth_shadow_boundaries_matches_orekit() {
    let fixture = fixture();
    for key in [
        "shadow_crossings",
        "shadow_crossings_de440",
        "shadow_crossings_de440_high_srp",
    ] {
        let crossing = &fixture[key];
        let observations = &crossing["observations"];
        let case = &crossing["case"];
        let area = crossing.get("area_to_mass_m2_kg").map(f);
        let mut options = options_with_area(&fixture, case, area);
        if key.contains("_de440") {
            let ephemeris =
                DeEphemeris::from_bytes(include_bytes!("fixtures/bodies/de440/lnxp1990.440"))
                    .unwrap();
            options.propagation_context =
                PropagationContext::new().with_de_ephemeris(Arc::new(ephemeris));
        }
        // At Orekit's 1e-6 m step tolerance the Gauss-Newton updates sit near
        // the adaptive-step noise floor across shadow crossings; allow extra
        // iterations to check agreement against Orekit's fixture, and also
        // verify clean 3-4 iteration convergence at a 1e-9 m tolerance.
        let mut opts_orekit_tol = options.clone();
        opts_orekit_tol.max_iterations = 80;
        if let OrbitParameterEstimator::NormalizedQr(ref mut qr) = opts_orekit_tol.estimator {
            qr.max_evaluations = 120;
        }
        let fit = fit_inertial_orbit_parameters_with_formal_covariance(
            &inertial_samples(observations),
            g03(),
            Some(guess(observations, &crossing["initial_guess"])),
            &opts_orekit_tol,
        )
        .unwrap();
        assert_penumbra_fit_close_to_orekit(
            &fit,
            case,
            observations,
            1.0e-5,
            1.0e-5,
            5.0e-4,
            1.0e-5,
        );

        let mut opts_tight = options.clone();
        if let OrbitParameterEstimator::NormalizedQr(ref mut qr) = opts_tight.estimator {
            qr.position_tolerance_m = Some(1.0e-9);
        }
        opts_tight.integrator_options.abs_tol = 1.0e-12;
        let tight = fit_inertial_orbit_parameters_with_formal_covariance(
            &inertial_samples(observations),
            g03(),
            Some(guess(observations, &crossing["initial_guess"])),
            &opts_tight,
        )
        .unwrap();
        assert!(
            tight.fit.iterations < 5,
            "{}: tight fit took {} iterations",
            case["name"],
            tight.fit.iterations + 1
        );
        assert!(
            tight.fit.residual_stats.rms_3d_m < 1.0e-6,
            "{}: tight RMS {:e} m",
            case["name"],
            tight.fit.residual_stats.rms_3d_m
        );
    }
}

fn orientation(fixture: &Value) -> Iers2010EarthOrientationProvider {
    let eop = fixture["earth_orientation"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| Iers2010EopSample {
            mjd_utc: e["mjd_utc"].as_i64().unwrap() as i32,
            xp_arcsec: f(&e["xp_arcsec"]),
            yp_arcsec: f(&e["yp_arcsec"]),
            ut1_minus_utc_s: f(&e["ut1_minus_utc_s"]),
            lod_s: f(&e["lod_s"]),
            dx_arcsec: f(&e["dx_arcsec"]),
            dy_arcsec: f(&e["dy_arcsec"]),
            pole_rates_rad_s: Some([f(&e["x_rate_rad_s"]), f(&e["y_rate_rad_s"])]),
        })
        .collect();
    Iers2010EarthOrientationProvider::new(eop).unwrap()
}

fn direct_gcrf_position(
    provider: &Iers2010EarthOrientationProvider,
    index: usize,
    itrf_m: [f64; 3],
) -> [f64; 3] {
    // The SP3 arc begins at 2020-06-24 23:59:42 UTC.
    let utc = 86_382 + index as i32 * 300;
    provider
        .orientation_at_utc_mjd(59_024 + utc / 86_400, f64::from(utc % 86_400))
        .unwrap()
        .itrf_to_gcrf_position_m(itrf_m)
        .unwrap()
}

#[test]
fn sp3_non_interpolating_frame_positions_match_orekit() {
    let fixture = fixture();
    let provider = orientation(&fixture);
    for (i, raw) in fixture["observations"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let actual = direct_gcrf_position(&provider, i, vector(&raw["itrf_m"]));
        for (a, b) in actual.into_iter().zip(vector(&raw["gcrf_m"])) {
            bits(a, b, format_args!("GCRF observation {i}"));
        }
    }
}

#[test]
fn sp3_fits_match_orekit_non_interpolating_frames() {
    let fixture = fixture();
    let observations = &fixture["observations"];
    let product = product();
    let inputs: Vec<_> = product
        .precise_ephemeris_samples()
        .into_iter()
        .filter(|sample| sample.sat == g03())
        .collect();
    assert_eq!(inputs.len(), observations.as_array().unwrap().len());
    for (sample, expected) in inputs.iter().zip(observations.as_array().unwrap()) {
        assert_eq!(
            sample.position_ecef_m.map(f64::to_bits),
            vector(&expected["itrf_m"]).map(f64::to_bits)
        );
    }
    let provider = Arc::new(orientation(&fixture));
    let seed = guess(observations, &fixture["initial_guess"]);
    for case in fixture["cases"].as_array().unwrap() {
        let mut options = options(&fixture, case);
        options.propagation_context =
            PropagationContext::new().with_body_fixed_frame_provider(provider.clone());
        let fit = fit_sp3_ecef_orbit_parameters_with_formal_covariance(
            &product,
            g03(),
            &*provider,
            Some(seed),
            &options,
        )
        .unwrap_or_else(|err| panic!("{}: {err}", case["name"]));
        compare_formal_fit(&fit, case, observations);
    }
}

#[test]
fn sp3_factory_interpolation_stays_within_the_frame_difference() {
    let fixture = fixture();
    let observations = fixture["observations"].as_array().unwrap();
    let interpolated = fixture["interpolating_observations"].as_array().unwrap();
    assert_eq!((observations.len(), interpolated.len()), (289, 289));
    let provider = orientation(&fixture);
    let mut total = 0.0;
    let mut largest: f64 = 0.0;
    for (i, (raw, cached)) in observations.iter().zip(interpolated).enumerate() {
        let actual = direct_gcrf_position(&provider, i, vector(&raw["itrf_m"]));
        #[allow(clippy::disallowed_methods)] // literal exponent
        let difference: f64 = actual
            .into_iter()
            .zip(vector(&cached["gcrf_m"]))
            .map(|(a, b)| (a - b).powi(2))
            .sum();
        total += difference;
        largest = largest.max(difference.sqrt());
    }
    // sp3_non_interpolating_frame_positions_match_orekit pins the direct
    // reference. The factory frames use a history-dependent cache grid.
    let frame_norm = total.sqrt();
    assert!(largest < 1.2e-5, "peak frame difference {largest:e} m");
    assert!(
        frame_norm < 3.0e-5,
        "frame difference norm {frame_norm:e} m"
    );
    let case = &fixture["interpolating_case"];
    let seed = guess(&fixture["observations"], &fixture["initial_guess"]);
    let fit_options = options(&fixture, case);
    let detailed = fit_sp3_ecef_orbit_parameters_with_formal_covariance(
        &product(),
        g03(),
        &provider,
        Some(seed),
        &fit_options,
    )
    .unwrap();
    let fit = &detailed.fit;
    let expected = vector(&case["fit_initial_position_km"])
        .into_iter()
        .chain(vector(&case["fit_initial_velocity_km_s"]))
        .chain([f(&case["fit_parameters"]["srp.cr"])]);
    for ((actual, expected), name) in estimates(fit).zip(expected).zip(&fit.parameter_names) {
        // sp3_fits_match_orekit_non_interpolating_frames pins this fit to
        // the direct frames. For a weighted linear least-squares perturbation
        // delta_y with uniform observation sigma, Cauchy-Schwarz gives
        // |delta_x_k| <= sigma_k * ||delta_y||_2 / sigma_obs, where sigma_k
        // is the formal standard deviation sqrt(((H^T W H)^-1)_{kk}).
        let bound = detailed.sigma(name).unwrap() * (frame_norm / fit_options.observation_sigma_m);
        let difference = (actual - expected).abs();
        assert!(difference <= bound, "{name}: {difference:e} > {bound:e}");
    }
    // sp3_fits_match_orekit_non_interpolating_frames pins the direct trajectory.
    // The observation norm bounds the change in the least-squares residual norm.
    let interpolating_rms = f(&case["rtn_rms_3d_m"]);
    let rms_bound = frame_norm / (observations.len() as f64).sqrt();
    assert!((fit.residual_stats.rms_3d_m - interpolating_rms).abs() <= rms_bound);
}

#[test]
fn sp3_polar_motion_ends_at_the_last_sample() {
    use sidereon_core::astro::frames::{
        PolarMotionSample, PolarMotionSeriesEarthOrientationProvider,
    };
    use sidereon_core::astro::time::civil::j2000_seconds_from_split;
    use sidereon_core::astro::time::scales::TimeScales;

    let mut sp3 = product();
    sp3.epochs.truncate(4);
    let tdb = |minute| {
        let ts = TimeScales::from_scale(TimeScale::Gpst, 2020, 6, 25, 0, minute, 0.0).unwrap();
        j2000_seconds_from_split(ts.jd_whole, ts.tdb_fraction)
    };
    let pole = |epoch| PolarMotionSample::from_arcseconds(epoch, 0.12, 0.31).unwrap();
    let provider = |end| {
        PolarMotionSeriesEarthOrientationProvider::new(vec![pole(tdb(0)), pole(end)]).unwrap()
    };
    let end = tdb(15);
    let fit =
        |end| fit_sp3_ecef_precise_orbit(&sp3, g03(), &provider(end), &OrbitFitOptions::default());
    let report = fit(end).unwrap();
    assert_eq!(report.ledger.per_sat[&g03()].n, 4);
    assert_eq!(report, fit(end.next_up()).unwrap());
    assert!(fit(end.next_down()).is_err());
    let mut options = OrbitParameterFitOptions::default();
    options.force_model = ForceModelKind::earth_phase_b(4, 4, None).unwrap();
    options.propagation_context =
        PropagationContext::new().with_body_fixed_frame_provider(Arc::new(provider(end)));
    let fit = fit_sp3_ecef_orbit_parameters(&sp3, g03(), &provider(end), None, &options).unwrap();
    assert_eq!(fit.residuals.len(), 4);
}

#[test]
fn split_julian_sp3_epochs_fit_without_serialization() {
    let fixture: Value = serde_json::from_str(include_str!(
        "fixtures/orbit_determination/orbit_state_fit_orekit.json"
    ))
    .unwrap();
    let mut sp3 = product();
    for (i, epoch) in sp3.epochs.iter_mut().enumerate() {
        let seconds = 646_315_200 + 300 * i as i64;
        let (day, fraction) = split_julian_date_from_j2000_seconds(seconds);
        *epoch = Instant::from_julian_date(
            TimeScale::Gpst,
            JulianDateSplit::new(day, fraction).unwrap(),
        );
    }
    let report = fit_sp3_ecef_precise_orbit(
        &sp3,
        g03(),
        &orientation(&fixture),
        &OrbitFitOptions::default(),
    )
    .unwrap();
    let expected = &fixture["state_only"]["ledger"];
    let span = report.ledger.arc_span;
    bits(
        span.start_j2000_s,
        f(&expected["start_tdb_s"]),
        "split start",
    );
    bits(span.end_j2000_s, f(&expected["end_tdb_s"]), "split end");
    assert_eq!(report.ledger.per_sat[&g03()].n, 289);
}
