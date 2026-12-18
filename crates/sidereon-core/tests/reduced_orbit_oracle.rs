#![cfg(sidereon_repo_tests)]

use serde_json::Value;
use sidereon_core::astro::frames::transforms::gcrs_to_itrs_matrix;
use sidereon_core::astro::frames::{iau2006::Iau2006Rotation, Iers2010EopSample};
use sidereon_core::astro::math::least_squares::{NetlibNumerics, SolveOptions};
use sidereon_core::astro::time::model::TimeScale;
use sidereon_core::astro::time::scales::TimeScales;
use sidereon_core::orbit::{
    drift, fit_gcrs_trust_region, fit_piecewise, fit_with_model, piecewise_drift,
    piecewise_position, position, position_velocity, position_velocity_gcrs_at_offset,
    select_piecewise_segment, CalendarEpoch, EcefSample, Elements, FitStats, Frame, Model,
    PiecewiseOrbit, PiecewiseSegment, ReducedOrbit,
};

const GOLDEN: &str = include_str!("fixtures/reduced_orbit_golden.json");
const FRAMES: &str = include_str!("fixtures/reduced_orbit_frames.json");
const SKYFIELD: &str = include_str!("fixtures/reduced_orbit_skyfield.json");

fn parse_hex_float(s: &str) -> f64 {
    let (sign, body) = if let Some(rest) = s.strip_prefix('-') {
        (-1.0, rest)
    } else {
        (1.0, s)
    };
    let body = body
        .strip_prefix("0x")
        .unwrap_or_else(|| panic!("not a hex float (missing 0x): {s:?}"));
    let (mantissa, exponent) = body
        .split_once('p')
        .unwrap_or_else(|| panic!("not a hex float (missing p exponent): {s:?}"));
    let exponent: i32 = exponent
        .parse()
        .unwrap_or_else(|_| panic!("bad hex exponent in {s:?}"));
    let (whole, frac) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let mut value = u64::from_str_radix(whole, 16)
        .unwrap_or_else(|_| panic!("bad integer hex digits in {s:?}")) as f64;
    let mut scale = 1.0 / 16.0;
    for c in frac.chars() {
        let digit = c
            .to_digit(16)
            .unwrap_or_else(|| panic!("bad hex frac digit {c:?} in {s:?}"));
        value += digit as f64 * scale;
        scale /= 16.0;
    }
    sign * value
        * simba::scalar::ComplexField::powi(
            sidereon_core::astro::math::portable::Portable(2.0),
            exponent,
        )
        .0
}

fn hexf(v: &Value) -> f64 {
    parse_hex_float(v.as_str().expect("hex float string"))
}

fn doc() -> Value {
    serde_json::from_str(GOLDEN).expect("parse reduced_orbit_golden.json")
}

fn frames_doc() -> Value {
    serde_json::from_str(FRAMES).expect("parse reduced_orbit_frames.json")
}

fn skyfield_doc() -> Value {
    let fixture: Value = serde_json::from_str(SKYFIELD).unwrap();
    assert_eq!(fixture["skyfield"], "1.54");
    fixture
}

fn epoch(s: &str) -> CalendarEpoch {
    let (date, time) = s.split_once('T').expect("ISO epoch has T");
    let mut d = date.split('-');
    let mut t = time.split(':');
    CalendarEpoch::new(
        d.next().unwrap().parse().unwrap(),
        d.next().unwrap().parse().unwrap(),
        d.next().unwrap().parse().unwrap(),
        t.next().unwrap().parse().unwrap(),
        t.next().unwrap().parse().unwrap(),
        t.next().unwrap().parse().unwrap(),
    )
}

fn vec3(v: &Value) -> [f64; 3] {
    let arr = v.as_array().expect("vec3 array");
    [hexf(&arr[0]), hexf(&arr[1]), hexf(&arr[2])]
}

fn ecef_sample(v: &Value) -> EcefSample {
    let pos = vec3(&v["ecef_m"]);
    EcefSample::new(
        epoch(v["epoch"].as_str().expect("sample epoch")),
        pos[0],
        pos[1],
        pos[2],
    )
}

fn samples(case: &Value) -> Vec<EcefSample> {
    case["samples"]
        .as_array()
        .expect("samples array")
        .iter()
        .map(ecef_sample)
        .collect()
}

fn model_from_name(name: &str) -> Model {
    match name {
        "circular_secular" => Model::CircularSecular,
        "eccentric_secular" => Model::EccentricSecular,
        other => panic!("unknown reduced-orbit model {other:?}"),
    }
}

fn model_from_case(case: &Value) -> Model {
    model_from_name(case["model"].as_str().expect("case model"))
}

fn elements_from_map(map: &Value) -> Elements {
    let e = &map["elements"];
    Elements {
        model: model_from_name(map["model"].as_str().expect("map model")),
        epoch: epoch(map["epoch"].as_str().expect("map epoch")),
        a_m: hexf(&e["a_m"]),
        e: hexf(&e["e"]),
        i_rad: hexf(&e["i_rad"]),
        raan_rad: hexf(&e["raan_rad"]),
        raan_rate_rad_s: hexf(&e["raan_rate_rad_s"]),
        raan_rate_j2_rad_s: hexf(&e["raan_rate_j2_rad_s"]),
        arg_lat_rad: hexf(&e["arg_lat_rad"]),
        mean_motion_rad_s: hexf(&e["mean_motion_rad_s"]),
        h: e.get("h").map_or(0.0, hexf),
        k: e.get("k").map_or(0.0, hexf),
        arg_perigee_rad: e.get("arg_perigee_rad").map_or(0.0, hexf),
    }
}

fn assert_close(label: &str, got: f64, want: f64, tol: f64) {
    let delta = (got - want).abs();
    assert!(
        delta <= tol,
        "{label}: got {got:.17e}, want {want:.17e}, delta {delta:.3e}, tol {tol:.3e}"
    );
}

fn assert_vec3(label: &str, got: [f64; 3], want: &Value, tol: f64) {
    let want = vec3(want);
    for axis in 0..3 {
        assert_close(&format!("{label}[{axis}]"), got[axis], want[axis], tol);
    }
}

fn exact(label: &str, actual: f64, expected: f64) {
    assert_eq!(
        actual.to_bits(),
        expected.to_bits(),
        "{label}: {actual:.17e} != {expected:.17e}"
    );
}

fn exact_vec(label: &str, actual: [f64; 3], expected: &Value) {
    for (a, b) in actual.into_iter().zip(vec3(expected)) {
        exact(label, a, b);
    }
}

fn assert_default_fit_bits(label: &str, orbit: &ReducedOrbit, expected: &Value) {
    let e = &orbit.elements;
    assert_eq!(e.epoch, epoch(expected["epoch"].as_str().unwrap()));
    exact(&format!("{label} a_m"), e.a_m, hexf(&expected["a_m"]));
    exact(&format!("{label} e"), e.e, hexf(&expected["e"]));
    exact(&format!("{label} i_rad"), e.i_rad, hexf(&expected["i_rad"]));
    exact(
        &format!("{label} raan_rad"),
        e.raan_rad,
        hexf(&expected["raan_rad"]),
    );
    exact(
        &format!("{label} raan_rate_rad_s"),
        e.raan_rate_rad_s,
        hexf(&expected["raan_rate_rad_s"]),
    );
    exact(
        &format!("{label} raan_rate_j2_rad_s"),
        e.raan_rate_j2_rad_s,
        hexf(&expected["raan_rate_j2_rad_s"]),
    );
    exact(
        &format!("{label} arg_lat_rad"),
        e.arg_lat_rad,
        hexf(&expected["arg_lat_rad"]),
    );
    exact(
        &format!("{label} mean_motion_rad_s"),
        e.mean_motion_rad_s,
        hexf(&expected["mean_motion_rad_s"]),
    );
    exact(&format!("{label} h"), e.h, hexf(&expected["h"]));
    exact(&format!("{label} k"), e.k, hexf(&expected["k"]));
    exact(
        &format!("{label} arg_perigee_rad"),
        e.arg_perigee_rad,
        hexf(&expected["arg_perigee_rad"]),
    );
    exact(
        &format!("{label} rms_m"),
        orbit.stats.rms_m,
        hexf(&expected["rms_m"]),
    );
    exact(
        &format!("{label} max_m"),
        orbit.stats.max_m,
        hexf(&expected["max_m"]),
    );
    assert_eq!(
        orbit.stats.n_samples,
        expected["n_samples"].as_u64().unwrap() as usize,
        "{label} n_samples"
    );
}

/// Derived forward-error bounds `(position_m, velocity_m_s)` for binary64
/// evaluation of the secular orbit equations against 80-digit mpmath truth.
///
/// With unit roundoff `u = 2^-53`:
/// - `raan = raan0 + raan_rate * dt` incurs `d_raan <= 2 u (|raan0| + |raan_rate * dt|)`.
/// - `lambda = L0 + n * dt` incurs `d_lam <= 2 u (|L0| + |n * dt|)`.
/// - Circular (`e < 1e-12`): in-plane `(a cos u, a sin u)` and `Rz(raan) Rx(i)`
///   accumulate at most `8 u` beyond angle rounding for position and `12 u` for
///   velocity, plus the nodal-rate transport term.
/// - Eccentric: Newton Kepler termination at `|dE| < 1e-14` leaves quadratic
///   residual `<< u`, so `dE <= (dM + 4 u) / (1 - e)` where
///   `dM <= d_lam + (2 + 4 pi) u`, true-anomaly derivative
///   `|dnu/dE| <= sqrt((1 + e) / (1 - e))`, and `r <= a (1 + e)`.
fn derived_secular_state_bounds(elements: &Elements, dt: f64) -> (f64, f64) {
    let u = 0.5 * f64::EPSILON;
    let a = elements.a_m;
    let n = elements.mean_motion_rad_s;
    let raan_rate = elements.raan_rate_rad_s.abs();
    let d_raan = 2.0 * u * (elements.raan_rad.abs() + raan_rate * dt.abs());
    let d_lam = 2.0 * u * (elements.arg_lat_rad.abs() + (n * dt).abs());

    if elements.model == Model::CircularSecular || elements.e < 1.0e-12 {
        let pos_bound = a * (d_lam + d_raan + 8.0 * u);
        let vel_bound = a * n * (d_lam + d_raan + 12.0 * u) + raan_rate * (pos_bound + 4.0 * u * a);
        (pos_bound, vel_bound)
    } else {
        let e = elements.e;
        let one_minus_e = 1.0 - e;
        let one_plus_e = 1.0 + e;
        let d_m = d_lam + (2.0 + 2.0 * std::f64::consts::TAU) * u;
        let d_big_e = (d_m + 4.0 * u) / one_minus_e;
        let d_nu_de = (one_plus_e / one_minus_e).sqrt();
        let d_u = d_nu_de * d_big_e + 8.0 * u;
        let r_max = a * one_plus_e;
        let pos_bound = r_max * (d_u + d_raan + 10.0 * u) + a * (e * d_big_e + 6.0 * u);
        let vel_bound = (a * n / (one_minus_e * one_minus_e)) * (d_big_e + d_raan + 16.0 * u)
            + raan_rate * (pos_bound + 4.0 * u * r_max);
        (pos_bound, vel_bound)
    }
}

/// Derived forward-error bound for `raan_rate_j2 = -1.5 * n * J2 * (Re / (a_m / 1000))^2 * cos(i)`:
/// 10 binary64 rounding steps (`<= 10 u * |rate|`).
fn derived_j2_rate_bound(rate: f64) -> f64 {
    10.0 * (0.5 * f64::EPSILON) * rate.abs()
}

/// Exact rotation angle (radians) between the ERFA IAU 2006 GCRS->ITRS matrix
/// (`iau2006_rotations_match_erfa_bits`) and the default Skyfield GCRS->ITRS
/// matrix at `epoch_str`.
fn erfa_vs_skyfield_rotation_angle_rad(frames: &Value, epoch_str: &str) -> f64 {
    let ep = epoch(epoch_str);
    let ts = TimeScales::from_utc(ep.year, ep.month, ep.day, ep.hour, ep.minute, ep.second)
        .expect("valid UTC epoch");
    let r_sf = gcrs_to_itrs_matrix(&ts).expect("Skyfield GCRS->ITRS matrix");
    let erfa = utc_frame(&frames["epochs"][epoch_str], &frames["iers_eop"]);
    let c2i = erfa.cirs_to_itrs_matrix();
    let g2c = erfa.gcrs_to_cirs_matrix();
    let mut r_erfa = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r_erfa[i][j] = c2i[i][0] * g2c[0][j] + c2i[i][1] * g2c[1][j] + c2i[i][2] * g2c[2][j];
        }
    }
    // trace(R_erfa^T * R_sf) = sum_{i,j} R_erfa[i][j] * R_sf[i][j] = 1 + 2 cos(theta).
    let mut trace = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            trace += r_erfa[i][j] * r_sf[i][j];
        }
    }
    libm::acos(((trace - 1.0) * 0.5).clamp(-1.0, 1.0))
}

#[test]
fn fit_recovers_independent_astropy_scipy_oracle_elements() {
    let golden = doc();
    let frame = skyfield_doc();
    let defaults = &frame["default_fits"];

    for name in ["circular", "eccentric"] {
        let case = &golden["cases"][name];
        let fit = fit_with_model(&samples(case), TimeScale::Utc, model_from_case(case))
            .expect("default reduced-orbit fit");
        assert_default_fit_bits(name, &fit, &defaults[name]);
    }
}

#[test]
fn position_velocity_and_drift_evaluate_oracle_model_maps() {
    let golden = doc();
    let frames = frames_doc();
    let cases = golden["cases"].as_object().expect("cases object");
    let mpmath_maps = &frames["mpmath_secular"]["golden_fit_map"];
    let u = 0.5 * f64::EPSILON;

    for (name, case) in cases {
        let elements = elements_from_map(&case["fit"]["map"]);
        let mp_case = &mpmath_maps[name];

        // Check J2 nodal rate against 80-digit mpmath truth with derived bound.
        let mp_j2 = hexf(&mp_case["j2_nodal_rate_rad_s"]);
        assert_close(
            &format!("{name} j2_nodal_rate_rad_s"),
            elements.raan_rate_j2_rad_s,
            mp_j2,
            derived_j2_rate_bound(mp_j2),
        );

        let mp_states = mp_case["states"].as_array().expect("mpmath states");
        for ((pos, vel), mp_state) in case["positions"]
            .as_array()
            .expect("positions array")
            .iter()
            .zip(case["velocities"].as_array().expect("velocities array"))
            .zip(mp_states)
        {
            let epoch_str = pos["epoch"].as_str().expect("position epoch");
            assert_eq!(epoch_str, mp_state["epoch"].as_str().unwrap());
            let offset_s = hexf(&pos["offset_s"]);
            let (pos_bound_m, vel_bound_m_s) = derived_secular_state_bounds(&elements, offset_s);
            let query = epoch(epoch_str);

            let gcrs = position(&elements, query, TimeScale::Utc, Frame::Gcrs)
                .expect("valid reduced-orbit position");
            assert_vec3(
                &format!("{name} gcrs position vs mpmath"),
                gcrs,
                &mp_state["gcrs_m"],
                pos_bound_m,
            );

            let (_pos, gcrs_vel) = position_velocity(&elements, query, TimeScale::Utc, Frame::Gcrs)
                .expect("valid reduced-orbit position/velocity");
            assert_vec3(
                &format!("{name} gcrs velocity vs mpmath"),
                gcrs_vel,
                &mp_state["gcrs_m_s"],
                vel_bound_m_s,
            );
            assert_eq!(epoch_str, vel["epoch"].as_str().unwrap());

            // The golden ECEF coordinates use Astropy's ERFA IAU 2006 frame
            // (pinned by `iau2006_rotations_match_erfa_bits`), while
            // `orbit::position(..., Frame::Ecef)` uses the default Skyfield
            // frame checked by `skyfield_ecef_positions_and_drift_match_bits`.
            // Derive the exact displacement bound `2 sin(theta/2) * |r| + rounding`
            // from the measured frame rotation angle `theta` at this epoch.
            let theta = erfa_vs_skyfield_rotation_angle_rad(&frames, epoch_str);
            assert!(
                theta < 2.5e-6,
                "{name} {epoch_str}: ERFA-vs-Skyfield angle {theta:.3e} rad"
            );
            let r_norm = (gcrs[0] * gcrs[0] + gcrs[1] * gcrs[1] + gcrs[2] * gcrs[2]).sqrt();
            let ecef_bound_m = 2.0 * libm::sin(0.5 * theta) * r_norm
                + 3.0_f64.sqrt() * pos_bound_m
                + 6.0 * u * r_norm;

            let ecef = position(&elements, query, TimeScale::Utc, Frame::Ecef)
                .expect("valid reduced-orbit position");
            assert_vec3(
                &format!("{name} ecef position"),
                ecef,
                &pos["ecef_m"],
                ecef_bound_m,
            );
        }

        let report = drift(&elements, &samples(case), TimeScale::Utc, 1.0e9)
            .expect("valid reduced-orbit drift");
        let expected = &case["drift"];
        let expected_rows = expected["per_epoch"].as_array().expect("drift rows");
        let sample_rows = case["samples"].as_array().expect("sample rows");
        assert_eq!(
            report.per_epoch.len(),
            expected_rows.len(),
            "{name} drift rows"
        );

        // Per-epoch ERFA-vs-Skyfield displacement bounds for drift (same two
        // references checked by `iau2006_rotations_match_erfa_bits` and
        // `skyfield_ecef_positions_and_drift_match_bits`). By the reverse
        // triangle inequality, each norm differs by at most the ECEF vector
        // displacement, and by Minkowski's inequality the max of per-epoch
        // bounds bounds both `max_m` and `rms_m`.
        let mut max_drift_bound_m = 0.0_f64;
        for ((got, want), sample_row) in report.per_epoch.iter().zip(expected_rows).zip(sample_rows)
        {
            let epoch_str = want["epoch"].as_str().expect("drift epoch");
            assert_eq!(got.epoch, epoch(epoch_str), "{name} drift epoch");
            let offset_s = hexf(&sample_row["offset_s"]);
            let (pos_bound_m, _) = derived_secular_state_bounds(&elements, offset_s);
            let gcrs = position(&elements, got.epoch, TimeScale::Utc, Frame::Gcrs).unwrap();
            let r_norm = (gcrs[0] * gcrs[0] + gcrs[1] * gcrs[1] + gcrs[2] * gcrs[2]).sqrt();
            let theta = erfa_vs_skyfield_rotation_angle_rad(&frames, epoch_str);
            assert!(
                theta < 2.5e-6,
                "{name} {epoch_str}: ERFA-vs-Skyfield angle {theta:.3e} rad"
            );
            let epoch_bound_m = 2.0 * libm::sin(0.5 * theta) * r_norm
                + 3.0_f64.sqrt() * pos_bound_m
                + 6.0 * u * r_norm;
            max_drift_bound_m = max_drift_bound_m.max(epoch_bound_m);
            assert_close(
                &format!("{name} drift {epoch_str}"),
                got.error_m,
                hexf(&want["error_m"]),
                epoch_bound_m,
            );
        }
        assert_close(
            &format!("{name} drift max_m"),
            report.max_m,
            hexf(&expected["max_m"]),
            max_drift_bound_m,
        );
        assert_close(
            &format!("{name} drift rms_m"),
            report.rms_m,
            hexf(&expected["rms_m"]),
            max_drift_bound_m,
        );
    }
}

#[test]
fn skyfield_ecef_positions_and_drift_match_bits() {
    let golden = doc();
    let fixture = skyfield_doc();
    let locked: Value =
        serde_json::from_str(include_str!("fixtures/reduced_orbit_gcrs.json")).unwrap();

    for (name, case) in golden["cases"].as_object().unwrap() {
        let elements = elements_from_map(&case["fit"]["map"]);
        let reference = &fixture["cases"][name];
        for row in case["positions"]
            .as_array()
            .unwrap()
            .iter()
            .chain(case["samples"].as_array().unwrap())
        {
            let time = row["epoch"].as_str().unwrap();
            let query = epoch(time);
            let expected = &reference["positions"][time];
            let gcrs = position(&elements, query, TimeScale::Utc, Frame::Gcrs).unwrap();
            let (bound, _) = derived_secular_state_bounds(&elements, hexf(&row["offset_s"]));
            assert_vec3(
                "secular GCRS position vs mpmath",
                gcrs,
                &expected["gcrs_mpmath_m"],
                bound,
            );
            // Regression lock on the analytic position supplied as input to the frame calculation.
            assert_eq!(
                gcrs.map(f64::to_bits),
                core::array::from_fn(|i| u64::from_str_radix(
                    locked[name][time][i].as_str().unwrap(),
                    16
                )
                .unwrap()),
            );
            let position_m = position(&elements, query, TimeScale::Utc, Frame::Ecef).unwrap();
            exact_vec("Skyfield ECEF position", position_m, &expected["ecef_m"]);
            let (state_position_m, _) =
                position_velocity(&elements, query, TimeScale::Utc, Frame::Ecef).unwrap();
            exact_vec(
                "Skyfield ECEF state position",
                state_position_m,
                &expected["ecef_m"],
            );
        }

        let report = drift(&elements, &samples(case), TimeScale::Utc, 1.0e9).unwrap();
        let expected = &reference["drift"];
        let errors = expected["errors_m"].as_array().unwrap();
        assert_eq!(report.per_epoch.len(), errors.len());
        for (got, want) in report.per_epoch.iter().zip(errors) {
            exact("Skyfield ECEF drift", got.error_m, hexf(want));
        }
        exact(
            "Skyfield ECEF maximum drift",
            report.max_m,
            hexf(&expected["max_m"]),
        );
        exact(
            "Skyfield ECEF RMS drift",
            report.rms_m,
            hexf(&expected["rms_m"]),
        );
    }
}

#[test]
fn drift_rms_matches_numpy_when_one_error_dominates() {
    let golden = doc();
    let elements = elements_from_map(&golden["cases"]["circular"]["fit"]["map"]);
    let fixture = skyfield_doc();
    let case = &fixture["drift_reduction"];
    let time = epoch(case["epoch"].as_str().unwrap());
    let truth: Vec<_> = case["truth_ecef_m"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            let [x_m, y_m, z_m] = vec3(row);
            EcefSample {
                epoch: time,
                x_m,
                y_m,
                z_m,
            }
        })
        .collect();
    let report = drift(&elements, &truth, TimeScale::Utc, 1.0e9).unwrap();
    let errors = case["errors_m"].as_array().unwrap();
    assert_eq!(report.per_epoch.len(), errors.len());
    for (got, want) in report.per_epoch.iter().zip(errors) {
        exact("ECEF drift", got.error_m, hexf(want));
    }
    exact("ECEF RMS drift", report.rms_m, hexf(&case["rms_m"]));
}

#[test]
fn piecewise_drift_rms_matches_numpy_when_one_error_dominates() {
    let golden = doc();
    let elements = elements_from_map(&golden["cases"]["circular"]["fit"]["map"]);
    let fixture = skyfield_doc();
    let case = &fixture["drift_reduction"];
    let time = epoch(case["epoch"].as_str().unwrap());
    let t1 = CalendarEpoch::new(
        time.year,
        time.month,
        time.day,
        time.hour + 1,
        time.minute,
        time.second,
    );
    let piecewise = PiecewiseOrbit {
        model: elements.model,
        t0: time,
        t1,
        segment_s: 3600,
        segments: vec![PiecewiseSegment {
            t0: time,
            t1,
            orbit: ReducedOrbit {
                elements,
                stats: FitStats {
                    rms_m: 0.0,
                    max_m: 0.0,
                    n_samples: 0,
                },
            },
        }],
    };
    let truth: Vec<_> = case["truth_ecef_m"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            let [x_m, y_m, z_m] = vec3(row);
            EcefSample {
                epoch: time,
                x_m,
                y_m,
                z_m,
            }
        })
        .collect();
    let report = piecewise_drift(&piecewise, &truth, TimeScale::Utc, 1.0e9).unwrap();
    let errors = case["errors_m"].as_array().unwrap();
    assert_eq!(report.per_epoch.len(), errors.len());
    for (got, want) in report.per_epoch.iter().zip(errors) {
        exact("piecewise ECEF drift", got.error_m, hexf(want));
    }
    exact(
        "piecewise ECEF RMS drift",
        report.rms_m,
        hexf(&case["rms_m"]),
    );
}

#[test]
fn piecewise_fit_retains_segment_selection_and_bits() {
    let golden = doc();
    let case = &golden["cases"]["eccentric"];
    let expected = &golden["piecewise"];
    let skyfield = skyfield_doc();
    let default_segments = skyfield["default_fits"]["segments"]
        .as_array()
        .expect("default_fits segments");
    let t0 = epoch(golden["epoch0"].as_str().expect("epoch0"));
    let t1 = epoch(
        case["samples"]
            .as_array()
            .expect("samples array")
            .last()
            .expect("last sample")["epoch"]
            .as_str()
            .expect("last sample epoch"),
    );
    let segment_s = hexf(&expected["segment_s"]).round() as i64;

    let fit = fit_piecewise(
        &samples(case),
        TimeScale::Utc,
        Model::EccentricSecular,
        t0,
        t1,
        segment_s,
    )
    .expect("piecewise fit");

    let empty_report =
        piecewise_drift(&fit, &[], TimeScale::Utc, 1.0).expect("empty truth drift report");
    assert!(empty_report.per_epoch.is_empty());
    assert_eq!(empty_report.max_m.to_bits(), 0.0_f64.to_bits());
    assert_eq!(empty_report.rms_m.to_bits(), 0.0_f64.to_bits());
    assert_eq!(empty_report.threshold_horizon, None);

    assert_eq!(fit.segments.len(), default_segments.len());

    for (index, seg) in fit.segments.iter().enumerate() {
        assert_default_fit_bits(
            &format!("piecewise segment {index}"),
            &seg.orbit,
            &default_segments[index],
        );
    }

    for pos in expected["positions"].as_array().expect("positions array") {
        let query = epoch(pos["epoch"].as_str().expect("position epoch"));
        let got = piecewise_position(&fit, query, TimeScale::Utc, Frame::Gcrs)
            .expect("piecewise position");
        let seg = select_piecewise_segment(&fit, query).expect("selected segment");
        let direct = position(&seg.orbit.elements, query, TimeScale::Utc, Frame::Gcrs).unwrap();
        assert_eq!(got.map(f64::to_bits), direct.map(f64::to_bits));

        let seg_index = fit
            .segments
            .iter()
            .position(|candidate| core::ptr::eq(candidate, seg))
            .expect("selected segment belongs to model");
        assert_eq!(
            seg_index,
            pos["segment_index"].as_u64().expect("segment index") as usize
        );
    }
}

fn utc_frame(row: &Value, interval: &Value) -> Iau2006Rotation {
    let eop = |entry: &Value| Iers2010EopSample {
        mjd_utc: entry["mjd"].as_i64().unwrap() as i32,
        xp_arcsec: hexf(&entry["polar_motion_arcsec"][0]),
        yp_arcsec: hexf(&entry["polar_motion_arcsec"][1]),
        ut1_minus_utc_s: hexf(&entry["dut1_s"]),
        lod_s: 0.0,
        dx_arcsec: 0.0,
        dy_arcsec: 0.0,
        pole_rates_rad_s: None,
    };
    Iau2006Rotation::from_utc(pair(row, "utc"), eop(&interval[0]), eop(&interval[1])).unwrap()
}

fn pair(row: &Value, name: &str) -> [f64; 2] {
    [hexf(&row[name][0]), hexf(&row[name][1])]
}

fn frame(doc: &Value, label: &Value) -> Iau2006Rotation {
    utc_frame(&doc["epochs"][label.as_str().unwrap()], &doc["iers_eop"])
}

fn check_erfa_rotations(row: &Value, interval: &Value) {
    let from_utc = utc_frame(row, interval);
    let from_scales = Iau2006Rotation::new(
        pair(row, "tt"),
        pair(row, "ut1"),
        pair(row, "polar_motion_rad"),
    )
    .unwrap();
    for rotation in [from_utc, from_scales] {
        for i in 0..3 {
            exact_vec(
                "GCRS to CIRS",
                rotation.gcrs_to_cirs_matrix()[i],
                &row["gcrs_to_cirs"][i],
            );
            exact_vec(
                "CIRS to ITRS",
                rotation.cirs_to_itrs_matrix()[i],
                &row["cirs_to_itrs"][i],
            );
        }
    }
}

#[test]
fn iau2006_rotations_match_erfa_bits() {
    let doc = frames_doc();
    assert!(
        doc["epochs"]
            .as_object()
            .unwrap()
            .contains_key("2020-06-25T00:00:00.000000"),
        "upper-endpoint midnight must be present in epochs"
    );
    for row in doc["epochs"].as_object().unwrap().values() {
        check_erfa_rotations(row, &doc["iers_eop"]);
    }
    for row in doc["multi_day_brackets"].as_array().unwrap() {
        check_erfa_rotations(row, &row["eop"]);
    }
    for row in doc["pre_1972_epochs"].as_array().unwrap() {
        check_erfa_rotations(row, &row["eop"]);
    }

    // Reject instants strictly past the upper row's midnight and dates before 1960-01-01.
    let eop = |entry: &Value| Iers2010EopSample {
        mjd_utc: entry["mjd"].as_i64().unwrap() as i32,
        xp_arcsec: hexf(&entry["polar_motion_arcsec"][0]),
        yp_arcsec: hexf(&entry["polar_motion_arcsec"][1]),
        ut1_minus_utc_s: hexf(&entry["dut1_s"]),
        lod_s: 0.0,
        dx_arcsec: 0.0,
        dy_arcsec: 0.0,
        pole_rates_rad_s: None,
    };
    let lo = eop(&doc["iers_eop"][0]);
    let hi = eop(&doc["iers_eop"][1]);
    assert!(Iau2006Rotation::from_utc([2_459_025.5, 1.0e-6], lo, hi).is_err());

    let pre1960_lo = Iers2010EopSample {
        mjd_utc: 36_933,
        ..lo
    };
    let pre1960_hi = Iers2010EopSample {
        mjd_utc: 36_934,
        ..hi
    };
    assert!(Iau2006Rotation::from_utc([2_436_933.5, 0.5], pre1960_lo, pre1960_hi).is_err());
}

fn elements_from_parameters(model: Model, epoch: CalendarEpoch, p: &[f64]) -> Elements {
    let (h, k) = if model == Model::EccentricSecular {
        (p[4], p[5])
    } else {
        (0.0, 0.0)
    };
    Elements {
        model,
        epoch,
        a_m: p[0],
        e: (h * h + k * k).sqrt(),
        i_rad: p[1],
        raan_rad: p[2],
        raan_rate_rad_s: p[3],
        raan_rate_j2_rad_s: 0.0,
        arg_lat_rad: p[p.len() - 2],
        mean_motion_rad_s: p[p.len() - 1],
        h,
        k,
        arg_perigee_rad: 0.0,
    }
}

fn check_exact_fit(
    doc: &Value,
    case: &Value,
    model: Model,
    numerics: &dyn trust_region_least_squares::trf::HostNumerics,
    mpmath_truth: Option<&Value>,
) {
    let values =
        |name: &str| -> Vec<f64> { case[name].as_array().unwrap().iter().map(hexf).collect() };
    let initial = elements_from_parameters(
        model,
        epoch(case["epoch"].as_str().unwrap()),
        &values("initial"),
    );
    let mut options = SolveOptions::default();
    options.ftol = hexf(&case["tolerances"]["ftol"]);
    options.gtol = hexf(&case["tolerances"]["gtol"]);
    options.xtol = hexf(&case["tolerances"]["xtol"]);
    options.max_nfev = 400;
    let samples = case["samples"].as_array().unwrap();
    let inertial: Vec<_> = samples
        .iter()
        .map(|row| {
            let gcrs = frame(doc, &row["epoch"]).to_gcrs(vec3(&row["ecef_m"]));
            exact_vec("ITRS to GCRS", gcrs, &row["gcrs_m"]);
            (hexf(&row["elapsed_s"]), gcrs)
        })
        .collect();
    let fitted = fit_gcrs_trust_region(
        &inertial,
        &initial,
        TimeScale::Utc,
        &values("scales"),
        &options,
        numerics,
    )
    .expect("inertial orbit fit");

    let e = &fitted.elements;
    let mut actual = vec![e.a_m, e.i_rad, e.raan_rad, e.raan_rate_rad_s];
    if model == Model::EccentricSecular {
        actual.extend([e.h, e.k]);
    }
    actual.extend([e.arg_lat_rad, e.mean_motion_rad_s]);
    for (a, b) in actual.into_iter().zip(values("parameters")) {
        exact("fitted element (SciPy netlib)", a, b);
    }
    exact("eccentricity", e.e, hexf(&case["eccentricity"]));
    exact(
        "argument of perigee",
        e.arg_perigee_rad,
        hexf(&case["perigee_rad"]),
    );
    // Regression lock on binary64 J2 nodal rate; checked against 80-digit
    // mpmath truth with a derived bound below.
    exact(
        "J2 nodal rate regression lock",
        e.raan_rate_j2_rad_s,
        hexf(&case["j2_nodal_rate_rad_s"]),
    );
    assert_eq!(fitted.stats.n_samples, samples.len());
    exact("fit RMS", fitted.stats.rms_m, hexf(&case["rms_m"]));
    exact("fit max", fitted.stats.max_m, hexf(&case["max_m"]));

    // Regression locks on secular-model GCRS state evaluation, plus exact ITRS
    // rotation check via ERFA.
    for row in case["positions"].as_array().unwrap() {
        let (position, velocity) =
            position_velocity_gcrs_at_offset(e, hexf(&row["elapsed_s"]), TimeScale::Utc).unwrap();
        exact_vec("GCRS position regression lock", position, &row["gcrs_m"]);
        exact_vec("GCRS velocity regression lock", velocity, &row["gcrs_m_s"]);
        let query = epoch(row["epoch"].as_str().unwrap());
        let public_position =
            sidereon_core::orbit::position(e, query, TimeScale::Utc, Frame::Gcrs).unwrap();
        let public_state = position_velocity(e, query, TimeScale::Utc, Frame::Gcrs).unwrap();
        exact_vec(
            "GCRS position by epoch regression lock",
            public_position,
            &row["gcrs_m"],
        );
        exact_vec(
            "GCRS state position by epoch regression lock",
            public_state.0,
            &row["gcrs_m"],
        );
        exact_vec(
            "GCRS state velocity by epoch regression lock",
            public_state.1,
            &row["gcrs_m_s"],
        );
        exact_vec(
            "ITRS position",
            frame(doc, &row["epoch"]).to_itrs(position),
            &row["ecef_m"],
        );
    }

    // Independent 80-digit mpmath check of the secular model and J2 nodal rate
    // with mathematically derived forward-error bounds.
    if let Some(mp) = mpmath_truth {
        let mp_j2 = hexf(&mp["j2_nodal_rate_rad_s"]);
        assert_close(
            "J2 nodal rate vs mpmath",
            e.raan_rate_j2_rad_s,
            mp_j2,
            derived_j2_rate_bound(mp_j2),
        );
        for row in mp["states"].as_array().unwrap() {
            let dt = hexf(&row["elapsed_s"]);
            let (pos_bound_m, vel_bound_m_s) = derived_secular_state_bounds(e, dt);
            let (pos, vel) = position_velocity_gcrs_at_offset(e, dt, TimeScale::Utc).unwrap();
            assert_vec3("GCRS position vs mpmath", pos, &row["gcrs_m"], pos_bound_m);
            assert_vec3(
                "GCRS velocity vs mpmath",
                vel,
                &row["gcrs_m_s"],
                vel_bound_m_s,
            );
        }
    }

    if let Some(drift) = case.get("drift") {
        let mut sum_sq = 0.0;
        let mut max_sq = 0.0_f64;
        for (row, want) in samples.iter().zip(drift["errors_m"].as_array().unwrap()) {
            let [x, y, z] = vec3(&row["ecef_m"]);
            let (gcrs, _) =
                position_velocity_gcrs_at_offset(e, hexf(&row["elapsed_s"]), TimeScale::Utc)
                    .unwrap();
            let [a, b, c] = frame(doc, &row["epoch"]).to_itrs(gcrs);
            let (dx, dy, dz) = (a - x, b - y, c - z);
            let sq = dx * dx + dy * dy + dz * dz;
            exact("drift regression lock", sq.sqrt(), hexf(want));
            sum_sq += sq;
            max_sq = max_sq.max(sq);
        }
        exact(
            "drift RMS regression lock",
            (sum_sq / samples.len() as f64).sqrt(),
            hexf(&drift["rms_m"]),
        );
        exact(
            "drift max regression lock",
            max_sq.sqrt(),
            hexf(&drift["max_m"]),
        );
    }
}

#[test]
fn secular_trust_region_fit_and_evaluation_match_reference_bits() {
    let numerics = NetlibNumerics;
    let doc = frames_doc();
    for (name, model) in [
        ("circular", Model::CircularSecular),
        ("eccentric", Model::EccentricSecular),
    ] {
        check_exact_fit(
            &doc,
            &doc["cases"][name],
            model,
            &numerics,
            Some(&doc["mpmath_secular"]["erfa_fitted"][name]),
        );
    }
    for case in doc["segments"].as_array().unwrap() {
        check_exact_fit(&doc, case, Model::EccentricSecular, &numerics, None);
    }
}
