//! The differential rover against RTKLIB demo5 `estpos` on corrected code
//! (`tests/fixtures/rtk/rtklib_dgnss_rover.json`, written by
//! `fixtures-generators/rtklib_dgnss_oracle/generate.sh`).
//!
//! The base and the rover are fixed GPS observations at ESBC on 2020-06-25, with
//! a 1.2e-4 s base clock common to every correction and errors that differ by
//! satellite and receiver. RTKLIB places the rover with `satposs` from its raw
//! code and solves the corrected code with `estpos` from the base position. The
//! cases are single-frequency L1 C/A and the ionosphere-free code, each with no
//! atmospheric correction.
//!
//! The model `solve_position` builds is compared with `rescode` at every
//! `estpos` iterate and at the returned state, and RTKLIB's `lsq` step and
//! inverse are reproduced from each iterate's rows. The default solve reaches
//! the rover through a trust-region pass and weights each row at an elevation
//! read in the Skyfield frame. It is compared with the same solve formed from
//! SciPy's trust-region solve and RTKLIB's `rescode` rows and `estpos` steps at
//! Skyfield's geodetic position (`default_solve.py`). The doubled covariance
//! blocks and the baseline are pinned against NumPy and Skyfield from RTKLIB's
//! returned state and inverse.

use serde_json::Value;

use super::*;
use crate::astro::math::linear::rtklib_lsq_with_inverse;
use crate::dop::{ecef_to_enu_rotation, LineOfSight};
use crate::ephemeris::BroadcastEphemeris;
use crate::measurement_oracle::{bits, number, numbers};
use crate::spp::{test_support, SppModelRecipe};

const RTKLIB_STATES: usize = 9;

struct Case {
    fixture: Value,
    label: &'static str,
    code: spp::PseudorangeCode,
    receive_s: f64,
    base: [f64; 3],
    base_observations: Vec<CodeObservation>,
    rover_observations: Vec<CodeObservation>,
    inputs: SolveInputs,
}

fn source() -> BroadcastEphemeris {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/nav/ESBC00DNK_R_20201770000_01D_MN.rnx"
    );
    let nav = std::fs::read_to_string(path).unwrap_or_else(|error| panic!("{path}: {error}"));
    let mut store = BroadcastEphemeris::from_nav(&nav).expect("navigation fixture");
    store.set_selection_policy(crate::ephemeris::BroadcastSelectionPolicy::RtklibNearestReference);
    store
}

fn observations(rows: &Value) -> Vec<CodeObservation> {
    rows.as_array()
        .unwrap()
        .iter()
        .map(|row| CodeObservation::new(row["sat"].as_str().unwrap(), number(&row["code"])))
        .collect()
}

fn cases() -> Vec<Case> {
    let document: Value = serde_json::from_str(include_str!(
        "../../tests/fixtures/rtk/rtklib_dgnss_rover.json"
    ))
    .unwrap();
    document["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|fixture| {
            let (label, code) = if fixture["ionosphere_free"].as_bool().unwrap() {
                ("ionosphere_free", spp::PseudorangeCode::IonosphereFree)
            } else {
                ("single_frequency", spp::PseudorangeCode::SingleFrequency)
            };
            assert_eq!(fixture["label"], label);
            let receive_s =
                fixture["receive"][0].as_i64().unwrap() as f64 + number(&fixture["receive"][1]);
            let initial: [f64; 3] = numbers(&fixture["rover_initial"]);
            Case {
                label,
                code,
                receive_s,
                base: numbers(&fixture["base_position"]),
                base_observations: observations(&fixture["base_observations"]),
                rover_observations: observations(&fixture["rover_observations"]),
                inputs: SolveInputs {
                    t_rx_j2000_s: receive_s,
                    initial_guess: [initial[0], initial[1], initial[2], 0.0],
                    corrections: spp::Corrections::NONE,
                    pseudorange_code: code,
                    ..SolveInputs::default()
                },
                fixture: fixture.clone(),
            }
        })
        .collect()
}

fn sat(token: &Value) -> GnssSatelliteId {
    sat_from_token(token.as_str().unwrap()).unwrap()
}

fn tokens(rows: &Value) -> Vec<GnssSatelliteId> {
    rows.as_array().unwrap().iter().map(sat).collect()
}

fn vector(value: &Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(number).collect()
}

/// The corrections, the applied corrections and the rover solve's inputs and
/// placement, as `solve_position` forms them.
fn rover(
    case: &Case,
    source: &BroadcastEphemeris,
) -> (
    BTreeMap<String, f64>,
    AppliedCorrections,
    SolveInputs,
    BTreeMap<GnssSatelliteId, f64>,
) {
    let corrections = receive_epoch_corrections(
        source,
        case.base,
        &case.base_observations,
        case.receive_s,
        case.code,
    )
    .unwrap();
    let applied = apply_corrections(&case.rover_observations, &corrections).unwrap();
    let (inputs, placement) = rover_solve_inputs(
        &case.rover_observations,
        &applied.corrected,
        case.inputs.clone(),
    );
    (corrections, applied, inputs, placement)
}

/// `estpos`'s iterates followed by its returned state.
fn estpos_points(case: &Case) -> Vec<&Value> {
    let mut points: Vec<&Value> = case.fixture["iterations"]
        .as_array()
        .unwrap()
        .iter()
        .collect();
    points.push(&case.fixture["solution"]);
    points
}

#[test]
fn fixture_options_are_the_single_point_options() {
    for case in cases() {
        let options = &case.fixture["options"];
        assert_eq!(
            bits(&options["elevation_mask"]),
            spp::ELEVATION_MASK_RAD.to_bits()
        );
        assert_eq!(
            bits(&options["eratio"]),
            spp::CODE_PHASE_ERROR_RATIO.to_bits()
        );
        let err = vector(&options["err"]);
        assert_eq!(err[1].to_bits(), spp::PHASE_ERROR_BASE_M.to_bits());
        assert_eq!(err[2].to_bits(), spp::PHASE_ERROR_ELEVATION_M.to_bits());
        // No signal-strength or receiver-noise term, as the solver forms none.
        assert_eq!((err[6], err[7]), (0.0, 0.0));
        // No ionosphere (0) or the ionosphere-free code (3), no troposphere,
        // broadcast states, GPS only.
        let ionoopt = if case.code == spp::PseudorangeCode::IonosphereFree {
            3
        } else {
            0
        };
        assert_eq!(options["ionoopt"], ionoopt, "{}", case.label);
        assert_eq!(
            (&options["tropopt"], &options["sateph"], &options["navsys"]),
            (&Value::from(0), &Value::from(0), &Value::from(1))
        );
        // The base correction reads no elevation mask.
        assert_eq!(
            bits(&options["base_elevation_mask"]),
            (-core::f64::consts::FRAC_PI_2).to_bits()
        );
    }
}

/// Every base correction, with each base code placed by `satposs`'s two
/// `timeadd` steps as `solve_position` places it, the rover satellites without
/// one in rover order, and the corrected rover code.
#[test]
fn corrections_and_corrected_code_match_rtklib() {
    let source = source();
    for case in cases() {
        let (corrections, applied, _, _) = rover(&case, &source);
        let rows = case.fixture["corrections"].as_array().unwrap();
        assert_eq!(corrections.len(), rows.len());
        for row in rows {
            let token = row["sat"].as_str().unwrap();
            let expected = bits(&row["correction"]);
            assert_eq!(
                corrections[token].to_bits(),
                expected,
                "{} {token}",
                case.label
            );
        }
        let dropped: Vec<&str> = case.fixture["dropped"]
            .as_array()
            .unwrap()
            .iter()
            .map(|token| token.as_str().unwrap())
            .collect();
        assert_eq!(applied.dropped, dropped, "{}", case.label);
        let corrected = case.fixture["corrected_code"].as_array().unwrap();
        assert_eq!(applied.corrected.len(), corrected.len());
        for (observation, row) in applied.corrected.iter().zip(corrected) {
            assert_eq!(observation.satellite_id, row["sat"].as_str().unwrap());
            assert_eq!(
                observation.pseudorange_m.to_bits(),
                bits(&row["observation"]),
                "{} {}",
                case.label,
                observation.satellite_id
            );
            if case.code == spp::PseudorangeCode::IonosphereFree {
                // `rescode` reads the same corrected code; on L1 C/A it also
                // takes the group delay from the code.
                assert_eq!(observation.pseudorange_m.to_bits(), bits(&row["rescode"]));
            }
        }
    }
}

/// The solver places each rover satellite from the rover's raw code as RTKLIB
/// `satposs` does. Placed from the corrected code, which carries the base clock,
/// every satellite moves.
#[test]
fn rover_satellites_are_placed_from_the_raw_code_as_rtklib_satposs_places_them() {
    let source = source();
    for case in cases() {
        let (_, applied, inputs, placement) = rover(&case, &source);
        // The ionosphere-free model leaves the satellite clock as `satposs`
        // returns it, without the group delay the single-frequency model takes.
        let env = |placement| spp::SatModelEnv {
            eph: &source,
            t_rx_j2000_s: case.receive_s,
            receive_epoch: None,
            t_rx_second_of_day_s: inputs.t_rx_second_of_day_s,
            day_of_year: inputs.day_of_year,
            corrections: spp::Corrections::NONE,
            met: crate::spp::ModelMet::Stated(inputs.met),
            troposphere_model: inputs.troposphere_model,
            glonass_channels: &inputs.glonass_channels,
            model: SppModelRecipe::reference(),
            pseudorange_code: spp::PseudorangeCode::IonosphereFree,
            placement_pseudoranges_m: placement,
        };
        let placed = env(Some(&placement));
        let unplaced = env(None);
        let raw_states = case.fixture["rover_states"].as_array().unwrap();
        let corrected_states = case.fixture["corrected_code_states"].as_array().unwrap();
        assert_eq!(raw_states.len(), applied.corrected.len());
        for ((raw, corrected), observation) in raw_states
            .iter()
            .zip(corrected_states)
            .zip(&applied.corrected)
        {
            let satellite = sat(&raw["sat"]);
            assert_eq!(satellite, sat(&corrected["sat"]));
            assert_eq!(observation.satellite_id, raw["sat"].as_str().unwrap());
            assert_eq!(raw["health"], 0);
            assert_eq!(corrected["health"], 0);
            for (env, expected) in [(&placed, raw), (&unplaced, corrected)] {
                let model = test_support::sat_model_for_test(
                    env,
                    satellite,
                    case.base,
                    0.0,
                    observation.pseudorange_m,
                    &inputs.klobuchar,
                )
                .unwrap();
                let state = vector(&expected["state"]);
                for axis in 0..3 {
                    assert_eq!(
                        model.sat_ecef_m[axis].to_bits(),
                        state[axis].to_bits(),
                        "{} {satellite} axis {axis}",
                        case.label
                    );
                }
                assert_eq!(model.dt_sat_s.to_bits(), bits(&expected["clock"][0]));
                assert_eq!(
                    model.ephemeris_variance_m2.to_bits(),
                    bits(&expected["variance"])
                );
            }
            let (raw, corrected) = (vector(&raw["state"]), vector(&corrected["state"]));
            assert!(
                (0..3).all(|axis| raw[axis] != corrected[axis]),
                "{} {satellite}: the corrected code places the satellite where the raw code does",
                case.label
            );
        }
    }
}

/// The model the rover solve steps with, at every RTKLIB iterate and at the
/// returned state: the satellites `rescode` keeps, in its order, their lines of
/// sight and residuals, and the variance at RTKLIB's elevation. The solver reads
/// each elevation at the Skyfield-frame geodetic position, which is pinned to
/// Skyfield below, and RTKLIB at `ecef2pos`'s. Only the elevation moves the
/// weights apart.
///
/// The solver takes the group delay from the satellite clock, where RTKLIB
/// `prange` takes it from the code. Its residuals are `rescode`'s with the delay
/// in the clock (`default_solve.py`); on L1 C/A the two forms round G21's one unit
/// of the 21 Mm code apart, and every other residual is `rescode`'s own.
#[test]
fn rover_model_matches_rtklib_rescode_at_each_estpos_iterate() {
    let source = source();
    for case in cases() {
        let (_, applied, inputs, placement) = rover(&case, &source);
        let points = estpos_points(&case);
        let in_clock_residuals = case.fixture["default_solve"]["estpos_residuals"]
            .as_array()
            .unwrap();
        assert_eq!(points.len(), in_clock_residuals.len());
        for (iteration, point) in points.into_iter().enumerate() {
            let x = vector(&point["state"]);
            assert!(x[4..].iter().all(|offset| *offset == 0.0));
            let selection = spp::select_at(
                &source,
                &crate::spp::Prepared::stated(&inputs),
                SppModelRecipe::reference(),
                Some(&placement),
                [x[0], x[1], x[2]],
                &|_| x[3],
            )
            .expect("selection");
            assert_eq!(selection.used, tokens(&point["used"]), "{}", case.label);
            let rows = point["rows"].as_array().unwrap();
            assert_eq!(rows.len(), selection.used.len());
            for (index, row) in rows.iter().enumerate() {
                let satellite = sat(&row["sat"]);
                let design = vector(&row["design"]);
                let los = selection.lines_of_sight[index];
                assert_eq!(
                    [-los.e_x, -los.e_y, -los.e_z].map(f64::to_bits),
                    [design[0], design[1], design[2]].map(f64::to_bits),
                    "{} {satellite} at {iteration}",
                    case.label
                );
                assert_eq!(design[3], 1.0);
                assert!(design[4..].iter().all(|column| *column == 0.0));
                let in_clock = bits(&in_clock_residuals[iteration][row["sat"].as_str().unwrap()]);
                assert_eq!(
                    in_clock != bits(&row["residual"]),
                    case.code == spp::PseudorangeCode::SingleFrequency && satellite.prn == 21,
                    "{} {satellite} residual at {iteration}",
                    case.label
                );
                assert_eq!(
                    selection.residuals_m[index].to_bits(),
                    in_clock,
                    "{} {satellite} residual at {iteration}",
                    case.label
                );
                // RTKLIB's first iteration takes no ionosphere or troposphere
                // variance; the solver's first pass is the trust-region solve.
                if iteration == 0 {
                    continue;
                }
                let corrected = applied
                    .corrected
                    .iter()
                    .find(|observation| observation.satellite_id == row["sat"].as_str().unwrap())
                    .unwrap();
                let env = spp::SatModelEnv {
                    eph: &source,
                    t_rx_j2000_s: case.receive_s,
                    receive_epoch: None,
                    t_rx_second_of_day_s: inputs.t_rx_second_of_day_s,
                    day_of_year: inputs.day_of_year,
                    corrections: spp::Corrections::NONE,
                    met: crate::spp::ModelMet::Stated(inputs.met),
                    troposphere_model: inputs.troposphere_model,
                    glonass_channels: &inputs.glonass_channels,
                    model: SppModelRecipe::reference(),
                    pseudorange_code: case.code,
                    placement_pseudoranges_m: Some(&placement),
                };
                let mut model = test_support::sat_model_for_test(
                    &env,
                    satellite,
                    [x[0], x[1], x[2]],
                    x[3],
                    corrected.pseudorange_m,
                    &inputs.klobuchar,
                )
                .unwrap();
                assert_ne!(model.el_rad.to_bits(), bits(&row["elevation"]));
                model.el_rad = number(&row["elevation"]);
                let variance = spp::pseudorange_variance_m2(
                    satellite,
                    &model,
                    model.ephemeris_variance_m2,
                    spp::Corrections::NONE,
                    case.code,
                );
                assert_eq!(
                    variance.to_bits(),
                    bits(&row["variance"]),
                    "{} {satellite} variance at {iteration}",
                    case.label
                );
            }
        }
    }
}

/// From each `estpos` iterate, with RTKLIB's rows, the solver's least-squares
/// step and RTKLIB's inverse normal matrix: the step and inverse `lsq` returns,
/// the next iterate and, from the last, the returned state. Only that last step
/// is below the 1e-4 m stop. The five clock offsets RTKLIB carries for other
/// systems are decoupled and stay zero.
#[test]
fn rtklib_steps_and_inverse_reproduce_each_estpos_iterate() {
    for case in cases() {
        let points = estpos_points(&case);
        let iterations = points.len() - 1;
        for k in 0..iterations {
            let point = points[k];
            let rows = point["rows"].as_array().unwrap();
            let lines_of_sight: Vec<LineOfSight> = rows
                .iter()
                .map(|row| {
                    let design = vector(&row["design"]);
                    LineOfSight::new(-design[0], -design[1], -design[2])
                })
                .collect();
            let residuals: Vec<f64> = rows.iter().map(|row| number(&row["residual"])).collect();
            let variances: Vec<f64> = rows.iter().map(|row| number(&row["variance"])).collect();
            let columns = vec![3; rows.len()];
            let step = spp::whitened_step(
                &lines_of_sight,
                &columns,
                4,
                variances.iter().map(|variance| variance.sqrt()),
                &residuals,
            )
            .unwrap();
            let expected = vector(&point["step"]);
            assert!(expected[4..].iter().all(|offset| *offset == 0.0));
            assert_eq!(
                step.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected[..4]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                "{} step {k}",
                case.label
            );
            let state = vector(&point["state"]);
            let next = vector(&points[k + 1]["state"]);
            for axis in 0..4 {
                assert_eq!(
                    (state[axis] + step[axis]).to_bits(),
                    next[axis].to_bits(),
                    "{} iterate {k} axis {axis}",
                    case.label
                );
            }
            let stops = spp::rtklib_step_norm(&step, &[(3, &[crate::GnssSystem::Gps][..])])
                < spp::SELECTION_STEP_TOL_M;
            assert_eq!(stops, k + 1 == iterations, "{} step {k}", case.label);

            let whitened: Vec<([f64; 4], f64)> = rows
                .iter()
                .zip(&variances)
                .map(|(row, variance)| {
                    let design = vector(&row["design"]);
                    let sigma = variance.sqrt();
                    (
                        [design[0], design[1], design[2], design[3]].map(|v| v / sigma),
                        number(&row["residual"]) / sigma,
                    )
                })
                .collect();
            let (solution, inverse) = rtklib_lsq_with_inverse::<4>(&whitened, 4).unwrap();
            assert_eq!(
                solution.map(f64::to_bits),
                [0, 1, 2, 3].map(|i| step[i].to_bits())
            );
            let q = vector(&point["inverse_normal_column_major"]);
            for row in 0..RTKLIB_STATES {
                for column in 0..RTKLIB_STATES {
                    let expected = q[row + RTKLIB_STATES * column];
                    if row < 4 && column < 4 {
                        assert_eq!(
                            inverse[row][column].to_bits(),
                            expected.to_bits(),
                            "{} inverse {k} [{row}][{column}]",
                            case.label
                        );
                    } else if (row < 4) != (column < 4) {
                        assert_eq!(expected, 0.0);
                    }
                }
            }
        }
        // The returned state's inverse is the last iterate's.
        assert_eq!(
            case.fixture["solution"]["inverse_normal_column_major"],
            points[iterations - 1]["inverse_normal_column_major"]
        );
    }
}

/// The default solve against the same solve formed from reference parts
/// (`default_solve.py`): SciPy 1.18.0's trust-region solve, on netlib built
/// without contraction, over each new selection, then RTKLIB `estpos` steps, on
/// RTKLIB `rescode` rows at Skyfield's geodetic position with the group delay in
/// the satellite clock. The position, clock, residuals, variances, weights,
/// satellite clocks, baseline and its length match it bit for bit.
///
/// The covariance is the solver's Cholesky inverse of `H^T W H` at the returned
/// state, which no reference forms. Each element of its ECEF block is within the
/// bound `covariance_bound` derives in `default_solve.py` of mpmath's inverse of
/// the exact weighted normal matrix of the reference rows; the bound includes the
/// rounding of mpmath's value to binary64. RTKLIB's own `estpos` takes its steps
/// from the base position and returns a different state.
#[test]
fn default_rover_solve_matches_scipy_trust_region_and_rtklib_steps() {
    let source = source();
    for case in cases() {
        let label = case.label;
        let reference = &case.fixture["default_solve"];
        let solved = solve_position(
            &source,
            case.base,
            &case.base_observations,
            &case.rover_observations,
            case.inputs.clone(),
            false,
        )
        .unwrap();
        let solution = &solved.solution;
        assert!(solution.metadata.converged);
        let used = tokens(&reference["used"]);
        assert_eq!(used, tokens(&case.fixture["solution"]["used"]), "{label}");
        assert_eq!(solution.used_sats, used, "{label}");
        assert_eq!(
            solved.dropped_sats,
            tokens(&case.fixture["dropped"])
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
        );

        let position = solution.position.as_array();
        let state = vector(&reference["state"]);
        assert_eq!(
            [position[0], position[1], position[2], solution.rx_clock_s].map(f64::to_bits),
            [state[0], state[1], state[2], number(&reference["clock_s"])].map(f64::to_bits),
            "{label} position and clock"
        );

        let (_, applied, inputs, placement) = rover(&case, &source);
        let env = spp::SatModelEnv {
            eph: &source,
            t_rx_j2000_s: case.receive_s,
            receive_epoch: None,
            t_rx_second_of_day_s: inputs.t_rx_second_of_day_s,
            day_of_year: inputs.day_of_year,
            corrections: spp::Corrections::NONE,
            met: crate::spp::ModelMet::Stated(inputs.met),
            troposphere_model: inputs.troposphere_model,
            glonass_channels: &inputs.glonass_channels,
            model: SppModelRecipe::reference(),
            pseudorange_code: case.code,
            placement_pseudoranges_m: Some(&placement),
        };
        let rows = reference["rows"].as_array().unwrap();
        let weights = vector(&reference["covariance"]["weights"]);
        assert_eq!(rows.len(), solution.residuals_m.len());
        for (index, row) in rows.iter().enumerate() {
            let satellite = sat(&row["sat"]);
            assert_eq!(
                solution.residuals_m[index].to_bits(),
                bits(&row["residual"]),
                "{label} {satellite} residual"
            );
            assert_eq!(
                solution.pseudorange_variances_m2[index].to_bits(),
                bits(&row["variance"]),
                "{label} {satellite} variance"
            );
            assert_eq!(
                solution.weights[index].to_bits(),
                weights[index].to_bits(),
                "{label} {satellite} weight"
            );
            let corrected = applied
                .corrected
                .iter()
                .find(|observation| observation.satellite_id == row["sat"].as_str().unwrap())
                .unwrap();
            let model = test_support::sat_model_for_test(
                &env,
                satellite,
                [position[0], position[1], position[2]],
                state[3],
                corrected.pseudorange_m,
                &inputs.klobuchar,
            )
            .unwrap();
            assert_eq!(
                model.dt_sat_s.to_bits(),
                bits(&row["satellite_clock"]),
                "{label} {satellite} satellite clock"
            );
        }
        assert_eq!(
            solved.baseline_vector_m.map(f64::to_bits),
            numbers::<3>(&reference["baseline_vector_m"]).map(f64::to_bits),
            "{label} baseline"
        );
        assert_eq!(
            solved.baseline_m.to_bits(),
            bits(&reference["baseline_m"]),
            "{label} baseline length"
        );

        // The single-point covariance before the differential doubling. Its
        // difference from the binary64 value nearest mpmath's is exact, as the
        // two lie within a factor of two of each other.
        let covariance = &reference["covariance"];
        let bound = number(&covariance["bound_m2"]);
        let exact: [[f64; 3]; 3] = std::array::from_fn(|row| numbers(&covariance["ecef_m2"][row]));
        let halved = solution
            .position_covariance
            .ecef_m2
            .map(|row| row.map(|v| v / 2.0));
        for row in 0..3 {
            for column in 0..3 {
                assert!(
                    (halved[row][column] - exact[row][column]).abs() <= bound,
                    "{label} covariance [{row}][{column}]: {} against {} within {bound}",
                    halved[row][column],
                    exact[row][column]
                );
            }
        }
        // The bound is tighter than the covariance accuracy test's tolerance.
        assert!(bound <= 1.0e-9 * exact[0][0].min(exact[1][1]).min(exact[2][2]));

        // The reported covariance and baseline are the differential assembly at
        // the returned position.
        let (assembled, vector_m, length_m) =
            differential_covariance_and_baseline(position, halved, case.base).unwrap();
        assert_eq!(assembled, solution.position_covariance);
        assert_eq!(
            vector_m.map(f64::to_bits),
            solved.baseline_vector_m.map(f64::to_bits)
        );
        assert_eq!(length_m.to_bits(), solved.baseline_m.to_bits());
        // Both blocks are twice the single-point solve's.
        let (_, _, inputs, placement) = rover(&case, &source);
        let single_point = spp::solve_placed(
            &source,
            &inputs,
            &placement,
            false,
            crate::spp::SolvePolicy::default(),
        )
        .unwrap();
        for (doubled, single) in [
            (
                solution.position_covariance.ecef_m2,
                single_point.position_covariance.ecef_m2,
            ),
            (
                solution.position_covariance.enu_m2,
                single_point.position_covariance.enu_m2,
            ),
        ] {
            assert_eq!(
                doubled.map(|row| row.map(f64::to_bits)),
                single.map(|row| row.map(|v| (2.0 * v).to_bits()))
            );
        }

        // RTKLIB's returned state differs.
        let rtklib = vector(&case.fixture["solution"]["state"]);
        assert!(
            (0..4).any(|axis| rtklib[axis].to_bits() != state[axis].to_bits()),
            "{label}"
        );
    }
}

fn block_bits_match(actual: &[[f64; 3]; 3], expected: &[[f64; 3]; 3]) -> bool {
    (0..3).all(|row| {
        (0..3).all(|column| actual[row][column].to_bits() == expected[row][column].to_bits())
    })
}

/// The tolerance the covariance accuracy test in `tests/dgnss.rs` applies: one
/// part in 1e9 of the larger diagonal element.
fn within_diagonal_tolerance(actual: &[[f64; 3]; 3], expected: &[[f64; 3]; 3]) -> bool {
    (0..3).all(|row| {
        (0..3).all(|column| {
            let scale = expected[row][row].max(expected[column][column]);
            (actual[row][column] - expected[row][column]).abs() <= 1.0e-9 * scale
        })
    })
}

/// From RTKLIB's returned state and double-precision inverse, the doubled ECEF
/// and local covariance blocks, the baseline vector and its length, against
/// Skyfield's geodetic position and NumPy's products and norm on netlib built
/// without contraction. Moving any expected covariance element by one unit of
/// the last place fails the comparison, though the accuracy test's tolerance
/// accepts it.
#[test]
fn doubled_covariance_and_baseline_match_numpy_at_rtklib_state() {
    for case in cases() {
        let assembly = &case.fixture["assembly"];
        let solution = &case.fixture["solution"];
        let state = vector(&solution["state"]);
        let q = vector(&solution["inverse_normal_column_major"]);
        let position = [state[0], state[1], state[2]];
        let ecef: [[f64; 3]; 3] = std::array::from_fn(|row| {
            std::array::from_fn(|column| q[row + RTKLIB_STATES * column])
        });

        let geodetic = crate::estimation::substrate::frames::geodetic_from_ecef(
            SppModelRecipe::reference().frame,
            position,
        );
        assert_eq!(
            [geodetic.lat_rad, geodetic.lon_rad, geodetic.height_m].map(f64::to_bits),
            numbers::<3>(&assembly["geodetic_rad_m"]).map(f64::to_bits),
            "{} geodetic",
            case.label
        );
        let rotation = ecef_to_enu_rotation(geodetic.lat_rad, geodetic.lon_rad);
        for row in 0..3 {
            assert_eq!(
                rotation[row].map(f64::to_bits),
                numbers::<3>(&assembly["enu_rotation"][row]).map(f64::to_bits)
            );
        }

        let (covariance, baseline_vector_m, baseline_m) =
            differential_covariance_and_baseline(position, ecef, case.base).unwrap();
        let expected_ecef: [[f64; 3]; 3] =
            std::array::from_fn(|row| numbers(&assembly["ecef_m2"][row]));
        let expected_enu: [[f64; 3]; 3] =
            std::array::from_fn(|row| numbers(&assembly["enu_m2"][row]));
        assert!(
            block_bits_match(&covariance.ecef_m2, &expected_ecef),
            "{} ECEF {:?}",
            case.label,
            covariance.ecef_m2
        );
        assert!(
            block_bits_match(&covariance.enu_m2, &expected_enu),
            "{} ENU {:?}",
            case.label,
            covariance.enu_m2
        );
        assert_eq!(
            baseline_vector_m.map(f64::to_bits),
            numbers::<3>(&assembly["baseline_vector_m"]).map(f64::to_bits),
            "{} baseline",
            case.label
        );
        assert_eq!(baseline_m.to_bits(), bits(&assembly["baseline_m"]));

        for (actual, expected) in [
            (&covariance.ecef_m2, expected_ecef),
            (&covariance.enu_m2, expected_enu),
        ] {
            for row in 0..3 {
                for column in 0..3 {
                    for moved in [
                        expected[row][column].next_up(),
                        expected[row][column].next_down(),
                    ] {
                        let mut perturbed = expected;
                        perturbed[row][column] = moved;
                        if row != column {
                            perturbed[column][row] = moved;
                        }
                        assert!(!block_bits_match(actual, &perturbed));
                        assert!(within_diagonal_tolerance(actual, &perturbed));
                    }
                }
            }
        }
    }
}
