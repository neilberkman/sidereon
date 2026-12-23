//! SciPy fits at the Schau–Robinson regression seeds.
#![cfg(sidereon_repo_tests)]

use serde_json::Value;
use sidereon_core::astro::math::least_squares::TrustRegionSubproblem;
use sidereon_core::dop::DopError;
use sidereon_core::geometry_quality::ObservabilityTier;
use sidereon_core::source_localization::{
    closed_form_initial_guess, locate_source, locate_source_with, source_crlb, source_dop, Loss,
    Sensor, SourceInitialGuess, SourceLocalizationError, SourceLocateConfig, SourceLocateOptions,
    SourceSolution, SourceSolveMode,
};

fn number(value: &Value) -> f64 {
    f64::from_bits(u64::from_str_radix(value.as_str().unwrap(), 16).unwrap())
}

fn numbers(value: &Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(number).collect()
}

fn check(value: f64, expected: &Value, field: &str) {
    assert_eq!(value.to_bits(), number(expected).to_bits(), "{field}");
}

fn check_vector(values: &[f64], expected: &Value, field: &str) {
    assert_eq!(values.len(), expected.as_array().unwrap().len(), "{field}");
    for (i, &value) in values.iter().enumerate() {
        check(value, &expected[i], &format!("{field}[{i}]"));
    }
}

fn check_seed(guess: &SourceInitialGuess, seed: &Value) {
    let dim = guess.position_m.len();
    assert_eq!(seed.as_array().unwrap().len(), dim + 2);
    for (i, &v) in guess.position_m.iter().enumerate() {
        check(v, &seed[i], "seed position");
    }
    check(guess.origin_time_s.unwrap(), &seed[dim], "seed time");
    check(guess.residual_rms_s, &seed[dim + 1], "seed RMS");
}

fn fixture_mode(model: &Value) -> SourceSolveMode {
    match model["reference"].as_u64() {
        Some(r) => SourceSolveMode::Tdoa {
            reference_sensor: r as usize,
        },
        None => SourceSolveMode::Toa,
    }
}

fn omitted_sensor_seed(
    sensors: &[Sensor],
    arrivals: &[f64],
    speed: f64,
    mode: SourceSolveMode,
    omit: usize,
) -> SourceInitialGuess {
    let mut subset = sensors.to_vec();
    let mut times = arrivals.to_vec();
    subset.remove(omit);
    times.remove(omit);
    let sub_mode = match mode {
        SourceSolveMode::Toa => mode,
        SourceSolveMode::Tdoa { reference_sensor } => SourceSolveMode::Tdoa {
            reference_sensor: (0..sensors.len())
                .filter(|&i| i != omit)
                .position(|i| i == reference_sensor)
                .unwrap_or(0),
        },
    };
    closed_form_initial_guess(&subset, &times, speed, sub_mode).unwrap()
}

#[test]
#[ignore = "rewrites the source seed regression locks"]
fn generate_source_seeds() {
    // Subtracting the squared range equation of the reference sensor yields
    // a linear system for position affine in emission distance (ToA) or
    // reference range (TDOA). The reference equation gives a quadratic in
    // that unknown. These bits lock the selected root and its residual RMS.
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures-generators/source_seeds.json");
    let source = std::fs::read_to_string(&path).unwrap();
    let layouts: Value = serde_json::from_str(&source).unwrap();
    let mut seed_rows = Vec::new();
    for layout in layouts.as_array().unwrap() {
        let speed = layout["speed"].as_f64().unwrap();
        let sensors: Vec<_> = layout["sensors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                Sensor::new(
                    row.as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_f64().unwrap())
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        let times = numbers(&layout["times"]);
        for model in layout["modes"].as_array().unwrap() {
            let mode = fixture_mode(model);
            let full = closed_form_initial_guess(&sensors, &times, speed, mode).unwrap();
            let omitted = (0..sensors.len())
                .map(|omit| omitted_sensor_seed(&sensors, &times, speed, mode, omit));
            for seed in std::iter::once(full).chain(omitted) {
                let values = seed
                    .position_m
                    .into_iter()
                    .chain([seed.origin_time_s.unwrap(), seed.residual_rms_s]);
                let columns: Vec<_> = values
                    .map(|v| format!("\"{:016x}\"", v.to_bits()))
                    .collect();
                seed_rows.push(format!("[{}]", columns.join(", ")));
            }
        }
    }

    let mut rows = seed_rows.iter();
    let mut output = String::new();
    for line in source.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("[\"") {
            output.push_str(&line[..line.len() - trimmed.len()]);
            output.push_str(rows.next().unwrap());
            if trimmed.ends_with(',') {
                output.push(',');
            }
        } else {
            output.push_str(line);
        }
        output.push('\n');
    }
    assert!(rows.next().is_none());
    std::fs::write(path, output).unwrap();
}

fn check_fit(
    solution: &SourceSolution,
    expected: &Value,
    options: &SourceLocateOptions,
    count: usize,
) {
    let dim = solution.position_m.len();
    let reference = match options.mode {
        SourceSolveMode::Toa => None,
        SourceSolveMode::Tdoa { reference_sensor } => Some(reference_sensor),
    };
    check_vector(&solution.position_m, &expected["position"], "position");
    check(
        solution.origin_time_s.unwrap(),
        &expected["origin"],
        "origin",
    );
    assert_eq!(solution.status, expected["status"]);
    assert_eq!(solution.nfev, expected["nfev"]);
    assert_eq!(solution.njev, expected["njev"]);
    check(solution.cost, &expected["cost"], "cost");
    check(solution.optimality, &expected["optimality"], "optimality");

    let geometry = &expected["geometry"];
    let quality = &solution.geometry_quality;
    assert_eq!(quality.rank, geometry["rank"]);
    assert_eq!(quality.redundancy, geometry["redundancy"]);
    let tier = match geometry["tier"].as_str().unwrap() {
        "Weak" => ObservabilityTier::Weak,
        "Nominal" => ObservabilityTier::Nominal,
        name => panic!("unknown tier {name}"),
    };
    assert_eq!(quality.tier, tier);
    assert!(quality.raim_checkable && quality.covariance_validated);
    check(
        quality.condition_number,
        &geometry["condition"],
        "condition",
    );
    check(quality.gdop, &geometry["gdop"], "gdop");

    let cov = solution.covariance.as_ref().unwrap();
    let state = &expected["covariance"];
    assert_eq!(
        cov.timing_sigma_s.to_bits(),
        options.timing_sigma_s.to_bits()
    );
    assert_eq!(cov.state.len(), state.as_array().unwrap().len());
    assert_eq!(cov.position_m2.len(), dim);
    for (i, row) in cov.state.iter().enumerate() {
        check_vector(row, &state[i], "state covariance");
    }
    for (i, row) in cov.position_m2.iter().enumerate() {
        assert_eq!(row.len(), dim);
        for (j, &v) in row.iter().enumerate() {
            check(v, &state[i][j], "position covariance");
        }
    }
    if reference.is_none() {
        check(
            cov.origin_time_s2.unwrap(),
            &state[dim][dim],
            "time variance",
        );
    } else {
        assert!(cov.origin_time_s2.is_none());
    }
    let mut rows = solution.residuals.iter();
    let mut residuals = expected["residuals"].as_array().unwrap().iter();
    assert_eq!(solution.per_sensor_influence.len(), count);
    for (i, record) in solution.per_sensor_influence.iter().enumerate() {
        if Some(i) != reference {
            let row = rows.next().unwrap();
            assert_eq!(row.sensor_index, i);
            assert_eq!(row.reference_sensor_index, reference);
            check(row.residual_s, residuals.next().unwrap(), "fit residual");
        }
        let influence = &expected["influence"][i];
        assert_eq!(record.sensor_index, i);
        check(record.residual_s, &influence["residual"], "ToA residual");
        check(
            record.leave_one_out_residual_s.unwrap(),
            &influence["held"],
            "held out",
        );
        check(
            record.position_delta_m.unwrap(),
            &influence["position_delta"],
            "position delta",
        );
        check(
            record.origin_time_delta_s.unwrap(),
            &influence["time_delta"],
            "time delta",
        );
        check(record.loss_weight, &influence["weight"], "weight");
        check(record.score, &influence["score"], "score");
    }
    assert!(rows.next().is_none() && residuals.next().is_none());
}

#[test]
fn locate_source_matches_scipy_bits() {
    check_layouts(false, 29);
}

#[test]
fn tdoa_circle_matches_numpy() {
    check_layouts(true, 5);
}

fn check_layouts(circle: bool, expected: usize) {
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/source_localization.json")).unwrap();
    let mut fit_count = 0;
    for layout in fixture["layouts"].as_array().unwrap() {
        if (layout["name"] == "circle") != circle {
            continue;
        }
        let speed = layout["speed"].as_f64().unwrap();
        let sensors: Vec<_> = layout["sensors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| Sensor::new(numbers(row)))
            .collect();
        let times = numbers(&layout["times"]);
        for model in layout["modes"].as_array().unwrap() {
            let mode = fixture_mode(model);
            // SciPy starts each omitted-sensor fit at its own regression seed.
            let seeds = model["seeds"].as_array().unwrap();
            assert_eq!(seeds.len(), sensors.len() + 1);
            for (omit, seed) in seeds[1..].iter().enumerate() {
                let guess = omitted_sensor_seed(&sensors, &times, speed, mode, omit);
                check_seed(&guess, seed);
            }
            for fit in model["fits"].as_array().unwrap() {
                let loss = match fit["loss"].as_str().unwrap() {
                    "linear" => Loss::Linear,
                    "huber" => Loss::Huber,
                    "soft_l1" => Loss::SoftL1,
                    "cauchy" => Loss::Cauchy,
                    "arctan" => Loss::Arctan,
                    name => panic!("unknown loss {name}"),
                };
                eprintln!("{} {mode:?} {loss:?}", layout["name"]);
                let mut options = SourceLocateOptions::default();
                options.mode = mode;
                if loss != Loss::Linear {
                    options.loss = loss;
                    options.f_scale_s = number(&fit["f_scale_s"]);
                }
                let sigma = number(&fit["timing_sigma_s"]);
                if loss != Loss::Linear || sigma.is_subnormal() {
                    options.timing_sigma_s = sigma;
                }
                let mut config = SourceLocateConfig::from(options.clone());
                config.subproblem = TrustRegionSubproblem::SciPy;
                let solution = locate_source_with(&sensors, &times, speed, &config).unwrap();
                check_seed(&solution.initial_guess, &seeds[0]);
                check_fit(&solution, fit, &options, sensors.len());
                // The default trust-region step takes another path to the same
                // minimum.
                let default = locate_source(&sensors, &times, speed, &options).unwrap();
                assert!(default.cost <= solution.cost * (1.0 + 1e-6));
                for (a, b) in default.position_m.iter().zip(&solution.position_m) {
                    assert!((a - b).abs() < 1e-9, "{a} m, SciPy {b} m");
                }
                fit_count += 1;
            }
        }
    }
    assert_eq!(fit_count, expected);
}

const TDOA: SourceSolveMode = SourceSolveMode::Tdoa {
    reference_sensor: 0,
};

fn cardinal_sensors() -> Vec<Sensor> {
    [[1., 0.], [-1., 0.], [0., 1.], [0., -1.]]
        .into_iter()
        .map(Sensor::new)
        .collect()
}

#[test]
fn tdoa_linear_cost_without_contraction() {
    let mut sensors = cardinal_sensors();
    sensors.extend(std::iter::repeat_n(sensors[0].clone(), 2));
    let arrivals = [0., 0., 0., 0., -1. / 17., -4. / 19.];
    let mut options = SourceLocateOptions::default();
    options.mode = TDOA;
    let mut config = SourceLocateConfig::from(options.clone());
    config.include_influence = false;

    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/source_localization.json")).unwrap();
    let expected = &fixture["cardinal_tdoa_cost"];
    let solution = locate_source(&sensors, &arrivals, 1., &options).unwrap();
    check(solution.cost, expected, "cost");
    let solution = locate_source_with(&sensors, &arrivals, 1., &config).unwrap();
    check(solution.cost, expected, "cost");
}

fn cardinal_fit(speed: f64, sigma: f64, time: f64, loss: Loss) -> SourceSolution {
    let mut options = SourceLocateOptions::default();
    options.mode = TDOA;
    options.timing_sigma_s = sigma;
    options.loss = loss;
    locate_source(&cardinal_sensors(), &[time; 4], speed, &options).unwrap()
}

// Regression locks where SciPy's intermediate squares or reciprocal overflow.
// The three TDOA gradients are (2,0), (1,-1), (1,1) divided by speed.
// Thus the covariance is (speed * sigma)^2 diag(1/6, 1/2).
fn check_cardinal_covariance(speed: f64, sigma: f64, half: f64) {
    let solution = cardinal_fit(speed, sigma, 0., Loss::Linear);
    let covariance = solution.covariance.unwrap();
    assert!(solution.geometry_quality.covariance_validated);
    assert!(solution.geometry_quality.gdop.is_finite() && solution.geometry_quality.gdop > 0.);
    assert_eq!(covariance.position_m2, covariance.state);
    for (i, row) in covariance.state.iter().enumerate() {
        assert_eq!(row[1 - i].to_bits(), 0);
        assert_eq!(
            row[i].to_bits(),
            (if i == 0 { half / 3. } else { half }).to_bits()
        );
    }
}

#[test]
#[allow(clippy::disallowed_methods)] // literal exponents
fn tdoa_extreme_jacobian() {
    check_cardinal_covariance(2f64.powi(-512), 2f64.powi(512), 0.5);
    check_cardinal_covariance(2f64.powi(520), 2f64.powi(-520), 0.5);
}

#[test]
#[allow(clippy::disallowed_methods)] // literal exponents
fn tdoa_extreme_rank_cutoff() {
    check_cardinal_covariance(f64::MIN_POSITIVE, 2f64.powi(512), 2f64.powi(-1021));
}

#[test]
fn dependent_timing_rows() {
    // Four rows but only two distinct bearings for three unknowns.
    let sensors = [[1., 0.], [2., 0.], [0., 1.], [0., 2.]].map(Sensor::new);
    let singular = SourceLocalizationError::Geometry(DopError::Singular);
    assert_eq!(
        source_crlb(&sensors, &[0., 0.], 1., 1.).unwrap_err(),
        singular
    );
    assert_eq!(source_dop(&sensors, &[0., 0.], 1.).unwrap_err(), singular);
}

#[test]
#[allow(clippy::disallowed_methods)] // literal exponents
fn crlb_extreme_speed() {
    // Regression lock. H^T H = diag(2 / speed^2, 2 / speed^2, 4)
    // overflows before inversion. The position DOP is exactly speed.
    let speed = 2f64.powi(-512);
    let sensors = cardinal_sensors();
    let bound = source_crlb(&sensors, &[0., 0.], speed, 2f64.powi(512)).unwrap();
    assert_eq!(bound.dop, source_dop(&sensors, &[0., 0.], speed).unwrap());
    assert_eq!(bound.dop.pdop.to_bits(), speed.to_bits());
    assert_eq!(bound.dop.tdop.to_bits(), 0.5_f64.to_bits());
    let diagonal = [0.5, 0.5, 2f64.powi(1022)];
    for (i, row) in bound.covariance.state.iter().enumerate() {
        for (j, v) in row.iter().enumerate() {
            let expected = if i == j { diagonal[i] } else { 0. };
            assert_eq!(v.to_bits(), expected.to_bits());
        }
    }
}

// Regression locks for the closed-form seed. Equal arrivals on a circle
// give the centre and the emission time one radius of travel earlier.
fn check_circle_seed(mode: SourceSolveMode, radius: f64, arrival: f64) {
    let speed = 299_792_458.;
    let sensors = [[radius, 0.], [-radius, 0.], [0., radius], [0., -radius]].map(Sensor::new);
    let mut options = SourceLocateOptions::default();
    options.mode = mode;
    let solution = locate_source(&sensors, &[arrival; 4], speed, &options).unwrap();
    for x in [&solution.initial_guess.position_m, &solution.position_m] {
        assert_eq!(x, &[0., 0.]);
    }
    for time in [solution.initial_guess.origin_time_s, solution.origin_time_s] {
        assert_eq!(
            time.unwrap().to_bits(),
            (arrival - radius / speed).to_bits()
        );
    }
}

#[test]
fn toa_absolute_timestamp() {
    check_circle_seed(SourceSolveMode::Toa, 1., 1e6);
}

#[test]
#[allow(clippy::disallowed_methods)] // literal exponent
fn large_radius_seed() {
    for mode in [SourceSolveMode::Toa, TDOA] {
        check_circle_seed(mode, 2f64.powi(24), 0.);
    }
}

#[test]
fn distinct_tiny_range() {
    // Regression lock where a sum of squares gives an undefined gradient.
    // The fifth sensor has the same bearing as the first.
    let mut sensors = cardinal_sensors();
    sensors.push(Sensor::new([1e-200, 0.]));
    let solution =
        locate_source(&sensors, &[1., 1., 1., 1., 1e-200], 1., &Default::default()).unwrap();
    assert_eq!(solution.position_m, [0., 0.]);
    assert_eq!(solution.residuals[4].residual_s.to_bits(), 0);
    let bound = source_crlb(&sensors, &[0., 0.], 1., 1.).unwrap();
    sensors[4] = sensors[0].clone();
    assert_eq!(bound, source_crlb(&sensors, &[0., 0.], 1., 1.).unwrap());
}

#[test]
fn tdoa_vanishing_weights() {
    // Regression lock for 0/0 in the weighted mean. Every candidate is
    // -1/10, so any positive common weight gives the same time.
    let mut sensors = cardinal_sensors();
    sensors.extend([[0.6, 0.8], [-0.6, -0.8]].map(Sensor::new));
    let mut options = SourceLocateOptions::default();
    options.mode = TDOA;
    options.loss = Loss::Arctan;
    options.f_scale_s = 1e-95;
    let solution = locate_source(&sensors, &[0.; 6], 10., &options).unwrap();
    assert_eq!(
        solution.origin_time_s.unwrap().to_bits(),
        (-0.1_f64).to_bits()
    );
    for sensor in solution.per_sensor_influence {
        assert_eq!(sensor.residual_s.to_bits(), 0);
        assert_eq!(sensor.loss_weight.to_bits(), 1.0_f64.to_bits());
    }
}

#[test]
#[allow(clippy::disallowed_methods)] // literal exponents
fn tdoa_arctan_weighted_time() {
    let mut sensors = cardinal_sensors();
    sensors.extend(std::iter::repeat_n(sensors[0].clone(), 3));
    let a = 2f64.powi(74);
    let mut options = SourceLocateOptions::default();
    options.mode = TDOA;
    options.loss = Loss::Arctan;
    options.f_scale_s = 2f64.powi(-198);
    let solution = locate_source(
        &sensors,
        &[1., 1., 1., 1., a, -a / 2., -a / 2.],
        1.,
        &options,
    )
    .unwrap();
    assert_eq!(solution.position_m, [0., 0.]);
    // Regression lock. The candidate mean is zero. The exact Arctan weights
    // of a and -a/2 are 1/(1 + 2^1088) and 1/(1 + 2^1084), respectively.
    // Calling these wa and wb, the origin time is a * (wa - wb) / (4 + wa + 2*wb).
    assert_eq!(
        solution.origin_time_s.unwrap().to_bits(),
        0x80ae_0000_0000_0000
    );
}

#[test]
#[allow(clippy::disallowed_methods)] // literal exponents
fn tdoa_extreme_sigma() {
    check_cardinal_covariance(1., 2f64.powi(512), 2f64.powi(1023));
    let mut options = SourceLocateOptions::default();
    options.mode = TDOA;
    options.timing_sigma_s = f64::MAX;
    assert!(locate_source(&cardinal_sensors(), &[0.; 4], 1., &options).is_err());
}

#[test]
#[allow(clippy::disallowed_methods)] // literal exponents
fn crlb_extreme_sigma() {
    // Regression lock. The ToA design has Gram matrix diag(2, 2, 4).
    let bound = source_crlb(&cardinal_sensors(), &[0., 0.], 1., 2f64.powi(512)).unwrap();
    for (i, row) in bound.covariance.state.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            let expected = if i != j {
                0.0
            } else if i == 2 {
                2f64.powi(1022)
            } else {
                2f64.powi(1023)
            };
            assert_eq!(value.to_bits(), expected.to_bits());
        }
    }
}

#[test]
fn unrepresentable_influence() {
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/source_localization.json")).unwrap();
    let plane = &fixture["layouts"][0];
    let sensors: Vec<_> = plane["sensors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| Sensor::new(numbers(row)))
        .collect();
    let mut options = SourceLocateOptions::default();
    options.timing_sigma_s = f64::from_bits(1);
    assert!(matches!(
        locate_source(
            &sensors,
            &numbers(&plane["times"]),
            plane["speed"].as_f64().unwrap(),
            &options
        ),
        Err(SourceLocalizationError::InvalidInput {
            field: "influence.score",
            ..
        })
    ));
}

#[test]
fn coincident_final_position() {
    let mut sensors = cardinal_sensors();
    sensors.insert(0, Sensor::new([0., 0.]));
    for mode in [SourceSolveMode::Toa, TDOA] {
        let mut options = SourceLocateOptions::default();
        options.mode = mode;
        assert_eq!(
            locate_source(&sensors, &[0., 1., 1., 1., 1.], 1., &options).unwrap_err(),
            SourceLocalizationError::InvalidInput {
                field: "source_position_m",
                reason: "coincident with a sensor"
            }
        );
    }
}

#[test]
fn tdoa_large_arrivals() {
    // Regression lock for an overflowing sum. Every candidate is 1e308
    // after subtracting the one-second travel time in binary64.
    for loss in [Loss::Linear, Loss::SoftL1] {
        let solution = cardinal_fit(1., 1., 1e308, loss);
        assert_eq!(
            solution.origin_time_s.unwrap().to_bits(),
            1e308_f64.to_bits()
        );
        assert_eq!(
            solution.initial_guess.origin_time_s.unwrap().to_bits(),
            1e308_f64.to_bits()
        );
        assert_eq!(solution.per_sensor_influence.len(), 4);
        for info in solution.per_sensor_influence {
            assert_eq!(info.residual_s.to_bits(), 0);
            assert_eq!(info.origin_time_delta_s.unwrap().to_bits(), 0);
            assert_eq!(info.score.to_bits(), 0);
        }
    }
}

#[test]
fn proportional_timing_bearings() {
    let sensors = [[1., 1.], [3., 3.], [0., 1.], [0., 2.]].map(Sensor::new);
    let singular = SourceLocalizationError::Geometry(DopError::Singular);
    assert_eq!(
        source_crlb(&sensors, &[0., 0.], 1., 1.).unwrap_err(),
        singular
    );
    assert_eq!(source_dop(&sensors, &[0., 0.], 1.).unwrap_err(), singular);
}

#[test]
fn coplanar_timing_bearings() {
    // The source and every sensor satisfy z = x + y.
    let sensors = [[1., 0., 1.], [0., 1., 1.], [-1., -2., -3.], [2., 5., 7.]].map(Sensor::new);
    let dop = source_dop(&sensors, &[0.; 3], 1.);
    let crlb = source_crlb(&sensors, &[0.; 3], 1., 1.);
    let singular = SourceLocalizationError::Geometry(DopError::Singular);
    assert_eq!(
        (dop.err(), crlb.err()),
        (Some(singular.clone()), Some(singular))
    );
}

#[test]
fn equal_elevation_timing_bearings() {
    // All ranges are sqrt(2) times the height, so the vertical and time
    // derivatives are proportional at the origin.
    for range_scale in [1., 3.] {
        let sensors = [
            [range_scale, 0., range_scale],
            [0., 1., 1.],
            [3., 4., 5.],
            [-4., 3., 5.],
        ]
        .map(Sensor::new);
        let dop = source_dop(&sensors, &[0.; 3], 1.);
        let crlb = source_crlb(&sensors, &[0.; 3], 1., 1.);
        let singular = SourceLocalizationError::Geometry(DopError::Singular);
        assert_eq!(
            (dop.err(), crlb.err()),
            (Some(singular.clone()), Some(singular)),
            "first range scaled by {range_scale}"
        );
    }
}

#[test]
fn weak_timing_bearings() {
    // Moving one sensor off z = x + y restores the normal direction.
    let sensors = [
        [1., 0., 1.],
        [0., 1., 1.],
        [-1., -2., -3.],
        [2., 5., 7. + 1e-7],
    ]
    .map(Sensor::new);
    let dop = source_dop(&sensors, &[0.; 3], 1.).unwrap();
    let crlb = source_crlb(&sensors, &[0.; 3], 1., 1.).unwrap();
    assert_eq!(dop, crlb.dop);
    assert!(dop.gdop.is_finite());
    assert!(crlb
        .covariance
        .state
        .iter()
        .flatten()
        .all(|v| v.is_finite()));
}

#[test]
fn toa_rank_uses_column_norms() {
    // The cardinal layout gives independent derivatives. The speed makes
    // both spatial columns small relative to the time column.
    let sensors = cardinal_sensors();
    let speed = 1e16;
    let mut options = SourceLocateOptions::default();
    options.mode = SourceSolveMode::Toa;
    let fit = locate_source(&sensors, &[0.; 4], speed, &options).unwrap();
    assert_eq!(fit.geometry_quality.rank, 3);
    assert_eq!(fit.geometry_quality.tier, ObservabilityTier::Weak);
    assert!(fit
        .covariance
        .unwrap()
        .state
        .iter()
        .flatten()
        .all(|v| v.is_finite()));
}

#[test]
fn tdoa_rank_ignores_derivative_cancellation_residue() {
    // At the origin every X bearing component is -1/sqrt(2). The speed
    // is common, so the X derivatives are equal and their differences vanish.
    let sensors = [[28., 28.], [15., 15.], [15., -15.], [28., -28.]].map(Sensor::new);
    let arrivals = [28., 15., 15., 28.];
    let speed = 2_f64.sqrt();
    let mut options = SourceLocateOptions::default();
    options.mode = TDOA;
    let singular = SourceLocalizationError::Geometry(DopError::Singular);
    assert_eq!(
        source_dop(&sensors, &[0., 0.], speed).unwrap_err(),
        singular
    );
    assert_eq!(
        source_crlb(&sensors, &[0., 0.], speed, 1.).unwrap_err(),
        singular
    );
    assert_eq!(
        locate_source(&sensors, &arrivals, speed, &options).unwrap_err(),
        singular
    );
}

#[test]
fn tdoa_rank_ignores_derivative_residue_between_nonreference_sensors() {
    // Each ray has a single travel-time derivative vector at the origin.
    // The first TDOA row is zero and the last two are identical, giving rank 1.
    let speed = 2_f64.sqrt();
    let other_speed = f64::from_bits(speed.to_bits() + 1);
    let sensors = [
        Sensor::new([28., 28.]),
        Sensor::new([15., 15.]),
        Sensor::with_speed([15., -15.], other_speed),
        Sensor::with_speed([28., -28.], other_speed),
    ];
    let mut options = SourceLocateOptions::default();
    options.mode = TDOA;
    assert_eq!(
        locate_source(&sensors, &[28., 15., 15., 28.], speed, &options).unwrap_err(),
        SourceLocalizationError::Geometry(DopError::Singular)
    );
}

#[test]
fn toa_geometry_recovers_lost_singular_value() {
    let sensors = [
        [1., -8e-29],
        [-1., 4e-29],
        [1., 7e-29],
        [-1., 4e-29],
        [1., -8e-29],
    ];
    // At unit range, eliminating X and time leaves a Y sum of squares of
    // (5^2 + 10^2 + 5^2) * 1e-58. The largest squared singular value is 6.
    let gdop = 1e29 / 150_f64.sqrt();
    check_toa_geometry(&sensors, 1., gdop, 6_f64.sqrt() * gdop);
}

#[test]
fn toa_geometry_recovers_understated_gdop() {
    let t = 1e-11;
    let speed = 1e54;
    let sensors = [
        [1., 2. * t],
        [-1., 5. * t],
        [1., -7. * t],
        [-1., 3. * t],
        [1., 2. * t],
        [-1., 0.],
        [1., 0.],
    ];
    // At unit range, removing the mean Y in each X group leaves squared
    // deviations of 219/4 + 38/3 in units of (t / speed)^2. The time column
    // sets s_max to leading order.
    let gdop = speed / t / (809_f64 / 12.).sqrt();
    check_toa_geometry(&sensors, speed, gdop, 7_f64.sqrt() * gdop);
}

fn check_toa_geometry(sensors: &[[f64; 2]], speed: f64, gdop: f64, condition: f64) {
    let sensors: Vec<_> = sensors.iter().copied().map(Sensor::new).collect();
    let fit = locate_source(
        &sensors,
        &vec![0.; sensors.len()],
        speed,
        &Default::default(),
    )
    .unwrap();
    let quality = fit.geometry_quality;
    assert_eq!(quality.rank, 3);
    assert!(quality.covariance_validated);
    // The range correction is quadratic in the transverse offsets, below
    // binary64 precision here. Allow 64 eps for evaluating the derivatives
    // and the spectral norms of these three-column designs.
    for (field, actual, expected) in [
        ("GDOP", quality.gdop, gdop),
        ("condition number", quality.condition_number, condition),
    ] {
        assert!(
            (actual / expected - 1.).abs() <= 64. * f64::EPSILON,
            "{field} at {:?}: {actual}, expected {expected}",
            fit.position_m
        );
    }
    // The covariance and GDOP share the cofactor Q = (J^T J)^-1. With unit
    // timing sigma, each diagonal entry is Q_ii correctly rounded, so the sum
    // of three positive entries is within 3u of trace(Q), where u = eps / 2.
    // GDOP is the correctly rounded square root of trace(Q) after its own
    // conversion to binary64, within 3u/2 of sqrt(trace(Q)), and squaring it
    // adds one rounding. With the division, the ratio is within 8u + O(u^2)
    // of one, below 10u = 5 eps.
    let covariance = fit.covariance.unwrap();
    assert_eq!(covariance.timing_sigma_s, 1.);
    let trace: f64 = (0..3).map(|i| covariance.state[i][i]).sum();
    let ratio = trace / (quality.gdop * quality.gdop);
    assert!(
        (ratio - 1.).abs() <= 5. * f64::EPSILON,
        "covariance trace {trace}, GDOP {}",
        quality.gdop
    );
}

#[test]
fn toa_translated_seed() {
    // Regression lock for a circle whose absolute coordinates obscure the
    // baselines. Equal arrivals give the centre and time -radius / speed.
    let center = 6_378_137.0;
    let radius = 0.0010000001639127731;
    let speed = 299_792_458.;
    let sensors = [
        [center + radius, 0.],
        [center - radius, 0.],
        [center, radius],
        [center, -radius],
    ]
    .map(Sensor::new);
    let solution = locate_source(&sensors, &[0.; 4], speed, &Default::default()).unwrap();
    for position in [&solution.initial_guess.position_m, &solution.position_m] {
        assert_eq!(position[0].to_bits(), center.to_bits());
        assert_eq!(position[1].to_bits(), 0);
    }
    assert_eq!(
        solution.origin_time_s.unwrap().to_bits(),
        (-radius / speed).to_bits()
    );
    assert!(solution.residuals.iter().all(|row| row.residual_s == 0.));
}

#[test]
fn toa_seed_translation_2d() {
    check_cardinal_seed_translation([6_378_137., 0.], 0.53, SourceSolveMode::Toa);
}

#[test]
fn tdoa_seed_translation_2d() {
    check_cardinal_seed_translation([6_378_137., 0.], 0.53, TDOA);
}

#[test]
fn toa_seed_translation_3d() {
    check_cardinal_seed_translation(
        [6_378_137., 0., 0.],
        4_096.123_456_789,
        SourceSolveMode::Toa,
    );
}

#[test]
fn tdoa_seed_translation_3d() {
    check_cardinal_seed_translation([6_378_137., 0., 0.], 4_096.123_456_789, TDOA);
}

fn check_cardinal_seed_translation<const D: usize>(
    offset: [f64; D],
    nominal_radius: f64,
    mode: SourceSolveMode,
) {
    // Regression locks. Equal arrivals on the cardinal axes put the source
    // at their common centre, with emission time -radius / speed and zero
    // residuals. Use a radius on the translated x-axis grid so both layouts
    // describe the same baselines exactly.
    let radius = (offset[0] + nominal_radius) - offset[0];
    let mut sensors = Vec::with_capacity(2 * D);
    for axis in 0..D {
        for displacement in [radius, -radius] {
            let mut position = [0.; D];
            position[axis] = displacement;
            sensors.push(position);
        }
    }
    let arrivals = vec![0.; sensors.len()];
    check_seed_translation(&sensors, &arrivals, 299_792_458., mode, offset);
}

#[test]
fn toa_seed_translation_selects_same_root() {
    // Regression lock. Sources at x = -5 and x = 5 have reference ranges
    // 8 and 2, respectively. The other two ranges are 9.25 and 3.25,
    // so either root reproduces the arrivals. The choice must be stable.
    check_seed_translation(
        &[[3., 0.], [3.75, 3.], [3.75, -3.]],
        &[0., 1.25, 1.25],
        1.,
        SourceSolveMode::Toa,
        [6_378_137., 0.],
    );
}

#[test]
#[allow(clippy::disallowed_methods)] // literal exponent
fn tdoa_seed_translation_at_halfway_position() {
    // Regression lock. The rectangle's centre is (1/2, 1). After exact
    // sensor translation its x coordinate lies between two binary64 values.
    check_seed_translation(
        &[[0., 0.], [1., 0.], [0., 2.], [1., 2.]],
        &[0.; 4],
        1.,
        TDOA,
        [2f64.powi(52) + 32., 0.],
    );
}

#[test]
fn toa_seed_diagnostics_match_position() {
    check_seed_diagnostics_at_halfway_position(SourceSolveMode::Toa);
}

#[test]
fn tdoa_seed_diagnostics_match_position() {
    check_seed_diagnostics_at_halfway_position(TDOA);
}

#[allow(clippy::disallowed_methods)] // literal exponent
fn check_seed_diagnostics_at_halfway_position(mode: SourceSolveMode) {
    // Regression lock. At the reported midpoint of the left edge the
    // travel times are 1 and sqrt(2), each occurring twice, at unit speed.
    let x = 2f64.powi(52) + 32.;
    let sensors = [[x, 0.], [x + 1., 0.], [x, 2.], [x + 1., 2.]].map(Sensor::new);
    let guess = closed_form_initial_guess(&sensors, &[0.; 4], 1., mode).unwrap();
    assert_eq!(guess.position_m[0].to_bits(), x.to_bits());
    assert_eq!(guess.position_m[1].to_bits(), 1f64.to_bits());
    let diagonal = 2f64.sqrt();
    let time = guess.origin_time_s.unwrap();
    let rms = match mode {
        SourceSolveMode::Toa => {
            let near = time + 1.;
            let far = time + diagonal;
            ((near * near + far * far + near * near + far * far) / 4.).sqrt()
        }
        SourceSolveMode::Tdoa { .. } => {
            assert_eq!(time.to_bits(), (-(1. + diagonal) / 2.).to_bits());
            let delta = diagonal - 1.;
            (2. * delta * delta / 3.).sqrt()
        }
    };
    assert_eq!(guess.residual_rms_s.to_bits(), rms.to_bits());
}

#[test]
#[allow(clippy::disallowed_methods)] // literal exponent
fn collinear_seed_geometry() {
    // Regression lock. Every sensor lies on y = 7x, so the baseline design
    // has rank one. Three distinct collinear points have no common radius.
    let d = 63. * 2f64.powi(-54);
    let sensors = [[d, 7. * d], [0., 0.], [7., 49.]].map(Sensor::new);
    for mode in [SourceSolveMode::Toa, TDOA] {
        assert_eq!(
            closed_form_initial_guess(&sensors, &[0.; 3], 1., mode).unwrap_err(),
            SourceLocalizationError::InitializerSingular,
            "{mode:?}"
        );
    }
}

#[test]
#[allow(clippy::disallowed_methods)] // literal exponent
fn seed_retains_transverse_constraint() {
    // Regression lock. With equal arrivals, equal ranges to (0, 0) and
    // (0, 8) require y = 4 regardless of the third sensor's x coordinate.
    let sensors = [[0., 0.], [0., 8.], [2f64.powi(29), 9.]].map(Sensor::new);
    for mode in [SourceSolveMode::Toa, TDOA] {
        let guess = closed_form_initial_guess(&sensors, &[0.; 3], 1., mode).unwrap();
        assert_eq!(guess.position_m[1].to_bits(), 4f64.to_bits(), "{mode:?}");
    }
}

#[test]
fn toa_seed_translation_preserves_midpoint() {
    check_seed_translation_at_halfway_midpoint(SourceSolveMode::Toa);
}

#[test]
fn tdoa_seed_translation_preserves_midpoint() {
    check_seed_translation_at_halfway_midpoint(TDOA);
}

#[allow(clippy::disallowed_methods)] // literal exponent
fn check_seed_translation_at_halfway_midpoint(mode: SourceSolveMode) {
    // Regression lock. Four equal radii of 5s put the source at the circle's
    // centre. The x bounds are -5s and 4s, so their midpoint is -s/2, which
    // lies halfway between adjacent binary64 values after translation.
    let scale = 1. + 2f64.powi(-30);
    let layout = [[-5., 0.], [4., 3.], [3., -4.], [0., 5.]];
    let sensors = layout.map(|position| position.map(|x| x * scale));
    check_seed_translation(&sensors, &[0.; 4], 1., mode, [6_378_137., 0.]);
}

#[allow(deprecated)]
fn check_seed_translation<const D: usize>(
    layout: &[[f64; D]],
    arrivals: &[f64],
    speed: f64,
    mode: SourceSolveMode,
    offset: [f64; D],
) {
    let sensors: Vec<_> = layout.iter().copied().map(Sensor::new).collect();
    let translated: Vec<_> = layout
        .iter()
        .map(|position| {
            Sensor::new(std::array::from_fn::<_, D, _>(|axis| {
                let shifted = position[axis] + offset[axis];
                assert_eq!(
                    (shifted - offset[axis]).to_bits(),
                    position[axis].to_bits(),
                    "sensor axis {axis}"
                );
                shifted
            }))
        })
        .collect();
    for initialize in [
        closed_form_initial_guess,
        sidereon_core::source_localization::chan_ho_initial_guess,
    ] {
        let seed = initialize(&sensors, arrivals, speed, mode).unwrap();
        let shifted_seed = initialize(&translated, arrivals, speed, mode).unwrap();
        for (axis, translation) in offset.into_iter().enumerate() {
            assert_eq!(
                shifted_seed.position_m[axis].to_bits(),
                (seed.position_m[axis] + translation).to_bits(),
                "axis {axis}"
            );
        }
    }
}

#[test]
fn extreme_radius_seeds() {
    // Regression locks. For equal arrivals, the origin of the circle is
    // equidistant from all sensors and the emission time is -radius.
    for radius in [1e154_f64, 1e-200] {
        let sensors = [[radius, 0.], [-radius, 0.], [0., radius], [0., -radius]].map(Sensor::new);
        for mode in [SourceSolveMode::Toa, TDOA] {
            let mut options = SourceLocateOptions::default();
            options.mode = mode;
            let solution = locate_source(&sensors, &[0.; 4], 1., &options).unwrap();
            assert_eq!(solution.initial_guess.position_m, [0., 0.]);
            assert_eq!(solution.position_m, [0., 0.]);
            for time in [solution.initial_guess.origin_time_s, solution.origin_time_s] {
                assert_eq!(time.unwrap().to_bits(), (-radius).to_bits());
            }
        }
    }
}

#[test]
fn tdoa_partial_weight_overflow() {
    // Regression lock. The four times of -1 have weight 17 * scale
    // and the time of -3/4 has weight (17/4) * scale. Their weighted
    // mean is -67/68 and its residual at the fifth sensor is -4/17.
    let mut sensors = cardinal_sensors();
    sensors.push(sensors[0].clone());
    let mut options = SourceLocateOptions::default();
    options.mode = TDOA;
    options.loss = Loss::Huber;
    options.f_scale_s = 1e-155;
    let solution = locate_source(&sensors, &[0., 0., 0., 0., 0.25], 1., &options).unwrap();
    assert_eq!(
        solution.origin_time_s.unwrap().to_bits(),
        (-67.0_f64 / 68.).to_bits()
    );
    let last = &solution.per_sensor_influence[4];
    assert_eq!(
        last.loss_weight.to_bits(),
        (options.f_scale_s / last.residual_s.abs()).to_bits()
    );
}

#[test]
#[allow(clippy::disallowed_methods)] // literal exponents
fn tdoa_overflowing_column_norm() {
    // Regression lock. Tripling the cardinal design triples its Gram
    // matrix, so the covariance is (speed * sigma)^2 diag(1/18, 1/6).
    let sensors: Vec<_> = cardinal_sensors().into_iter().cycle().take(12).collect();
    let mut options = SourceLocateOptions::default();
    options.mode = TDOA;
    options.timing_sigma_s = 2f64.powi(512);
    let solution = locate_source(&sensors, &[0.; 12], f64::MIN_POSITIVE, &options).unwrap();
    assert_eq!(solution.position_m, [0., 0.]);
    assert!(solution.geometry_quality.covariance_validated);
    assert!(solution.geometry_quality.gdop.is_finite() && solution.geometry_quality.gdop > 0.);
    let q = solution.covariance.unwrap().state;
    assert_eq!(q[0][0].to_bits(), (2f64.powi(-1020) / 18.).to_bits());
    assert_eq!(q[1][1].to_bits(), (2f64.powi(-1020) / 6.).to_bits());
    assert_eq!([q[0][1].to_bits(), q[1][0].to_bits()], [0; 2]);
}

#[test]
#[allow(clippy::disallowed_methods)] // literal exponents
fn crlb_overflowing_derivatives() {
    // Regression lock. The cardinal bearings give sigma^2 times
    // diag(speed^2 / 2, speed^2 / 2, 1/4), independent of the radius.
    let speed = f64::from_bits(1 << 50);
    let sensors = [[0.5, 0.], [-0.5, 0.], [0., 0.5], [0., -0.5]].map(Sensor::new);
    let bound = source_crlb(&sensors, &[0., 0.], speed, 2f64.powi(512)).unwrap();
    assert_eq!(bound.dop, source_dop(&sensors, &[0., 0.], speed).unwrap());
    assert_eq!(bound.dop.pdop.to_bits(), speed.to_bits());
    let diagonal = [
        f64::from_bits(1 << 49),
        f64::from_bits(1 << 49),
        2f64.powi(1022),
    ];
    for (i, row) in bound.covariance.state.iter().enumerate() {
        for (j, &value) in row.iter().enumerate() {
            assert_eq!(
                value.to_bits(),
                if i == j { diagonal[i].to_bits() } else { 0 }
            );
        }
    }
}
