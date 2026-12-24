use super::super::rows::{build_rows, AmbiguityBinding};
use super::super::*;
use super::*;
use crate::observables::{ObservableState, ObservablesError};
use crate::ppp_corrections::CivilDateTime;
use crate::{GnssSatelliteId, GnssSystem};

const RECEIVER_M: [f64; 3] = [3_582_105.0, 532_589.0, 5_232_754.0];

/// Satellites on circles of 26 560 km, or at rest over the Earth.
struct Circles {
    rate_rad_s: f64,
}

impl ObservableEphemerisSource for Circles {
    fn observable_state_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t: f64,
    ) -> Result<ObservableState, ObservablesError> {
        let k = f64::from(sat.prn);
        let node = 1.1 * k;
        let along = 0.35 * k + self.rate_rad_s * t;
        let (sin_u, cos_u) = (libm::sin(along), libm::cos(along));
        let (sin_n, cos_n) = (libm::sin(node), libm::cos(node));
        let (sin_i, cos_i) = (libm::sin(0.96), libm::cos(0.96));
        Ok(ObservableState {
            position_ecef_m: [
                26_560_000.0 * (cos_u * cos_n - sin_u * cos_i * sin_n),
                26_560_000.0 * (cos_u * sin_n + sin_u * cos_i * cos_n),
                26_560_000.0 * sin_u * sin_i,
            ],
            clock_s: Some(0.0),
        })
    }
}

const MOVING: Circles = Circles {
    rate_rad_s: 1.4585e-4,
};

fn clock_m(epoch: usize) -> f64 {
    40.0 + 3.0 * libm::sin(epoch as f64)
}

/// One epoch every 300 s. `arcs` gives the satellite, the residual delay and the epochs of
/// each arc; its ambiguity is 0.2 m times its place, counted from 1.
fn epochs(
    source: &Circles,
    n_epochs: usize,
    arcs: &[(u8, f64, core::ops::Range<usize>)],
) -> Vec<FloatEpoch> {
    (0..n_epochs)
        .map(|epoch| {
            let t = 300.0 * epoch as f64;
            let observations = arcs
                .iter()
                .enumerate()
                .filter(|(_, (_, _, seen))| seen.contains(&epoch))
                .map(|(arc, &(prn, delay_m, _))| {
                    let sat = GnssSatelliteId::new(GnssSystem::Gps, prn).expect("satellite");
                    let (code_m, _) =
                        synthetic_placed_code(source, sat, RECEIVER_M, t, |geometry| {
                            geometry.geometric_range_m + clock_m(epoch) + delay_m
                        });
                    FloatObservation {
                        sat,
                        satellite_id: sat.to_string(),
                        ambiguity_id: format!("A{arc:02}"),
                        code_m,
                        phase_m: code_m - 2.0 * delay_m + 0.2 * (arc + 1) as f64,
                        freq1_hz: 0.0,
                        freq2_hz: 0.0,
                        glonass_channel: None,
                        signals: None,
                    }
                })
                .collect();
            FloatEpoch {
                epoch: CivilDateTime {
                    year: 2020,
                    month: 6,
                    day: 24,
                    hour: 12 + (epoch / 12) as u8,
                    minute: (epoch % 12) as u8 * 5,
                    second: 0.0,
                },
                jd_whole: 2_459_024.5,
                jd_fraction: 0.5 + t / crate::constants::SECONDS_PER_DAY,
                t_rx_j2000_s: t,
                observations,
            }
        })
        .collect()
}

fn start(epochs: &[FloatEpoch], offset_m: f64, clock_m: f64, state_m: f64) -> FloatState {
    let ambiguities_m = initial_ambiguities(epochs);
    FloatState {
        position_m: [RECEIVER_M[0] + offset_m, RECEIVER_M[1], RECEIVER_M[2]],
        clocks_m: vec![clock_m; epochs.len()],
        residual_ionosphere_m: ambiguities_m
            .keys()
            .map(|id| (id.clone(), state_m))
            .collect(),
        ambiguities_m,
        ztd_m: 0.0,
        tropo_gradient_north_m: 0.0,
        tropo_gradient_east_m: 0.0,
    }
}

fn config() -> FloatSolveConfig {
    FloatSolveConfig::new(
        MeasurementWeights {
            code: 1.0,
            phase: 100.0,
            elevation_weighting: false,
        },
        TroposphereOptions::disabled(),
        RangeCorrections::disabled(),
        FloatSolveOptions::default(),
        None,
        false,
        true,
    )
}

/// Six satellites through all of 24 epochs, with residual delays of the mean `mean_m`.
fn one_group(mean_m: f64) -> Vec<FloatEpoch> {
    let delays = [0.8, -0.5, 0.3, -1.1, 0.9, -0.4];
    let arcs = delays
        .iter()
        .enumerate()
        .map(|(k, delay)| (k as u8 + 1, delay + mean_m, 0..24))
        .collect::<Vec<_>>();
    epochs(&MOVING, 24, &arcs)
}

fn assert_near(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() < tolerance,
        "{what}: {actual} differs from {expected}"
    );
}

#[test]
fn delays_of_zero_mean_give_the_true_clock_from_every_start() {
    let epochs = one_group(0.0);
    for (offset_m, clock, state_m) in [
        (0.0, 0.0, 0.0),
        (100.0, 0.0, 0.0),
        (3.0, 8000.0, -4000.0),
        (-50.0, -300.0, 2500.0),
    ] {
        let solution = solve_float_epochs(
            &MOVING,
            &epochs,
            start(&epochs, offset_m, clock, state_m),
            config(),
        )
        .expect("solution");
        assert!(solution.converged);
        for axis in 0..3 {
            assert_near(
                solution.position_m[axis],
                RECEIVER_M[axis],
                1e-4,
                "position",
            );
        }
        for (epoch, clock) in solution.epoch_clocks_m.iter().enumerate() {
            assert_near(*clock, clock_m(epoch), 1e-4, "clock");
        }
        for (k, delay) in [0.8, -0.5, 0.3, -1.1, 0.9, -0.4].into_iter().enumerate() {
            let id = format!("A{k:02}");
            assert_near(solution.residual_ionosphere_m[&id], delay, 1e-4, "state");
            let ambiguity = 0.2 * (k + 1) as f64;
            assert_near(solution.ambiguities_m[&id], ambiguity, 1e-4, "ambiguity");
        }
    }
}

#[test]
fn the_clock_holds_the_mean_of_the_delays() {
    let epochs = one_group(2.5);
    let solution = solve_float_epochs(&MOVING, &epochs, start(&epochs, 0.0, 0.0, 0.0), config())
        .expect("solution");
    assert_near(solution.epoch_clocks_m[3], clock_m(3) + 2.5, 1e-4, "clock");
    assert_near(solution.residual_ionosphere_m["A01"], -0.5, 1e-4, "state");
    assert_near(solution.ambiguities_m["A01"], 0.4 - 5.0, 1e-4, "ambiguity");
}

#[test]
fn arcs_without_a_common_epoch_have_a_condition_each() {
    // Five satellites in the first twelve epochs and five arcs in the last twelve.
    let delays = [0.6, -0.2, 0.1, -0.9, 0.4];
    let arcs = delays
        .iter()
        .enumerate()
        .map(|(k, delay)| (k as u8 + 1, *delay, 0..12))
        .chain(
            delays
                .iter()
                .enumerate()
                .map(|(k, delay)| (k as u8 + 2, -2.0 * delay, 12..24)),
        )
        .collect::<Vec<_>>();
    let epochs = epochs(&MOVING, 24, &arcs);
    let ids = arc_ids(&epochs);
    assert_eq!(
        connected_arcs(&epochs, &ids),
        vec![(0..5).collect::<Vec<_>>(), (5..10).collect()]
    );
    for state_m in [0.0, 1000.0] {
        let solution = solve_float_epochs(
            &MOVING,
            &epochs,
            start(&epochs, 10.0, 0.0, state_m),
            config(),
        )
        .expect("solution");
        for (epoch, clock) in solution.epoch_clocks_m.iter().enumerate() {
            assert_near(*clock, clock_m(epoch), 1e-4, "clock");
        }
    }

    // An arc through both halves joins them.
    let mut joined = arcs;
    joined[0].2 = 0..24;
    let epochs = super::tests::epochs(&MOVING, 24, &joined);
    assert_eq!(connected_arcs(&epochs, &arc_ids(&epochs)).len(), 1);
}

/// Measurement noise of a fixed pattern, so that the residuals are not zero.
fn noisy(mut epochs: Vec<FloatEpoch>) -> Vec<FloatEpoch> {
    let mut k = 0.0;
    for obs in epochs.iter_mut().flat_map(|epoch| &mut epoch.observations) {
        k += 1.0;
        obs.code_m += 0.8 * libm::sin(12.9 * k * k);
        obs.phase_m += 0.008 * libm::sin(7.3 * k * k + 1.0);
    }
    epochs
}

/// The arrays a solve of `epochs` starts from, without a condition.
fn system(epochs: &[FloatEpoch], state: &FloatState) -> (Vec<Row>, PppNormalLayout) {
    let ids = arc_ids(epochs);
    let corrections = RangeCorrections::disabled();
    let ctx = ModelContext {
        source: &MOVING,
        weights: config().weights,
        tropo: TroposphereOptions::disabled(),
        corrections: &corrections,
        normal: NormalRecipe::PppDenseLastTie,
        estimate_residual_ionosphere: true,
        correction_epoch_indices: None,
    };
    let binding = AmbiguityBinding::Estimated {
        ids: &ids,
        values: &state.ambiguities_m,
    };
    let rows = build_rows(ctx, epochs, &binding, state)
        .map_err(|_| "rows")
        .expect("rows");
    (
        rows,
        PppNormalLayout::new(epochs.len(), 0, 0, ids.len(), ids.len()),
    )
}

#[test]
fn another_condition_moves_the_clock_alone() {
    let epochs = noisy(one_group(0.0));
    let state = start(&epochs, 0.5, 0.0, 0.0);
    let (rows, layout) = system(&epochs, &state);
    let ids = arc_ids(&epochs);
    let mut sum_zero = rows.clone();
    append_conditions(&mut sum_zero, layout, &epochs, &ids, &state).expect("condition");
    assert_eq!(sum_zero.len(), rows.len() + 1);
    // The state of the third arc is zero instead.
    let mut third_zero = rows.clone();
    let start = layout.ionosphere_start();
    third_zero.push(condition(&rows, layout.full_dim(), start, &[2], 0.0));

    for recipe in [
        NormalRecipe::PppDenseLastTie,
        NormalRecipe::CanonicalSquareRoot,
    ] {
        let a = super::super::normal::solve_normal_equations(&sum_zero, layout, recipe).unwrap();
        let b = super::super::normal::solve_normal_equations(&third_zero, layout, recipe).unwrap();
        for k in 0..3 {
            assert_near(a[k], b[k], 1e-6, "position");
        }
        let shift = b[3] - a[3];
        assert!(shift.abs() > 0.01, "shift {shift}");
        for k in 3..start {
            assert_near(b[k] - a[k], shift, 1e-6, "clock");
        }
        for k in start..start + ids.len() {
            assert_near(b[k] - a[k], -shift, 1e-6, "state");
        }
        for k in layout.ambiguity_start()..layout.full_dim() {
            assert_near(b[k] - a[k], -2.0 * shift, 1e-6, "ambiguity");
        }
        assert_near(a[start..start + ids.len()].iter().sum(), 0.0, 1e-7, "sum");
    }

    let covariance = |rows: &[Row]| {
        super::super::normal::ppp_position_covariance(rows, layout, state.position_m)
            .expect("covariance")
    };
    let (a, b) = (covariance(&sum_zero), covariance(&third_zero));
    for i in 0..3 {
        for j in 0..3 {
            let (a, b) = (a.formal.ecef_m2[i][j], b.formal.ecef_m2[i][j]);
            assert_near(a, b, 1e-6 * a.abs().max(1e-6), "covariance");
        }
    }
}

#[test]
fn the_condition_counts_as_one_degree_of_freedom() {
    let epochs = noisy(one_group(0.0));
    let solution = solve_float_epochs(&MOVING, &epochs, start(&epochs, 0.0, 0.0, 0.0), config())
        .expect("solution");
    let ssr = solution
        .residuals_m
        .iter()
        .flat_map(|r| [r.code_m * r.code_weight, r.phase_m * r.phase_weight])
        .map(|weighted| weighted * weighted)
        .sum::<f64>();
    // 6 satellites in 24 epochs; 3 coordinates, 24 clocks, 6 states and 6 ambiguities, of
    // which one is not independent.
    let expected = ssr / f64::from(2 * 6 * 24 - (3 + 24 + 6 + 6 - 1));
    assert_near(
        solution.posterior_variance_factor / expected,
        1.0,
        1e-9,
        "variance factor",
    );
    assert!(solution.posterior_variance_factor_estimated);
}

#[test]
fn geometry_that_leaves_the_position_open_is_singular() {
    let solve = |source: &Circles, epochs: &[FloatEpoch]| {
        solve_float_epochs(source, epochs, start(epochs, 1.0, 0.0, 0.0), config())
    };
    // The satellites do not move against the receiver, in few epochs and in many.
    let at_rest = Circles { rate_rad_s: 0.0 };
    let arcs = |n| (1..=6).map(|prn| (prn, 0.0, 0..n)).collect::<Vec<_>>();
    for n in [3, 24, 120] {
        assert_eq!(
            solve(&at_rest, &epochs(&at_rest, n, &arcs(n))),
            Err(FloatSolveError::SingularGeometry),
            "{n} epochs"
        );
    }
    // They move by 20 m in two hours. That is above the rounding, so that the normal matrix
    // can be factored, and gives a position uncertain by kilometres.
    let almost = Circles {
        rate_rad_s: 1.0e-10,
    };
    assert_eq!(
        solve(&almost, &epochs(&almost, 24, &arcs(24))),
        Err(FloatSolveError::SingularGeometry)
    );
    // Moving satellites, but one epoch; 6 observations for 6 arcs, a clock and a position.
    let one = epochs(&MOVING, 1, &arcs(1));
    assert_eq!(required_observations(&one, 3), 9);
    assert_eq!(solve(&MOVING, &one), Err(FloatSolveError::SingularGeometry));
    // Two epochs of four satellites are the least that suffices.
    let two = epochs(&MOVING, 2, &arcs(2)[..4]);
    assert_eq!(required_observations(&two, 3), 8);
    assert!(solve(&MOVING, &two).is_ok());
}

#[test]
fn fixed_solves_refuse_the_states_by_name() {
    let epochs = one_group(0.0);
    let initial = start(&epochs, 0.0, 0.0, 0.0);
    let float = solve_float_epochs(&MOVING, &epochs, initial.clone(), config()).expect("float");
    let mut off = config();
    off.estimate_residual_ionosphere = false;
    let float_off = solve_float_epochs(&MOVING, &epochs, initial, off).expect("float");
    let fixed = |estimate| {
        let mut ambiguity = FixedAmbiguityOptions::new(3.0);
        for id in arc_ids(&epochs) {
            ambiguity.wavelengths_m.insert(id.as_str().to_string(), 0.1);
            ambiguity.offsets_m.insert(id.as_str().to_string(), 0.0);
        }
        FixedSolveConfig::new(
            config().weights,
            TroposphereOptions::disabled(),
            RangeCorrections::disabled(),
            FloatSolveOptions::default(),
            None,
            ambiguity,
            estimate,
        )
    };
    for (float, estimate, expected) in [
        (&float_off, true, "estimate_residual_ionosphere"),
        (&float, false, "ppp float_solution residual_ionosphere_m"),
    ] {
        match solve_fixed_from_float(&MOVING, &epochs, float.clone(), fixed(estimate)) {
            Err(FixedSolveError::Float(FloatSolveError::InvalidInput { field, reason })) => {
                assert_eq!(field, expected);
                assert!(
                    reason.contains("not available in a fixed solve"),
                    "{reason}"
                );
            }
            other => panic!("{other:?}"),
        }
    }
}

#[test]
fn the_residual_screen_keeps_the_condition() {
    let mut epochs = one_group(0.0);
    epochs[7].observations[2].code_m += 60.0;
    let mut config = config();
    config.residual_screen = true;
    for state_m in [0.0, 500.0] {
        let state = start(&epochs, 0.0, 0.0, state_m);
        let solution = solve_float_epochs(&MOVING, &epochs, state, config.clone()).expect("float");
        assert_eq!(
            solution.residual_screen_removals,
            vec![(7, "A02".to_string())]
        );
        for (epoch, clock) in solution.epoch_clocks_m.iter().enumerate() {
            assert_near(*clock, clock_m(epoch), 1e-4, "clock");
        }
    }
}
