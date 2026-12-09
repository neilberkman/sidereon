#![cfg(sidereon_repo_tests)]
//! RTN frame rotations, RTN covariance transforms and relative states against
//! Orekit 13.1.10 / Hipparchus 4.0.3 (`fixtures/relative_frames/orekit_qsw.json`,
//! written by `fixtures-generators/orekit_lof_oracle/generate_qsw.sh`).
//!
//! - Rotations: `LOFType.QSW.rotationFromInertial(pv).getMatrix()`, whose
//!   transpose is the RTN-to-inertial matrix.
//! - Covariances: `StateCovariance.changeCovarianceFrame` to and from
//!   `LOFType.QSW_INERTIAL`, the QSW axes with a zero frame rate, which is the
//!   kinematic convention the covariance transforms document.
//! - Relative states: `LOFType.QSW.transformFromInertial(date, chief)` applied
//!   to a deputy, and its inverse applied to a chief-relative state.
//!
//! Every comparison is on `to_bits`. Scaled cases are a base case with every
//! position multiplied by `2^a` and every velocity by `2^b`; Orekit's binary64
//! intermediates overflow or underflow there (the fixture records how), and
//! the expected values are the base case's Orekit outputs multiplied by the
//! same powers of two. The rotation is unchanged by those scalings, the
//! relative positions and velocities scale by `2^a` and `2^b`, and scaling by a
//! power of two is exact, so these are Orekit's outputs evaluated without
//! overflow or underflow.

use serde_json::Value;
use sidereon_core::astro::covariance::{
    eci_to_rtn_covariance6, rtn_to_eci, rtn_to_eci_covariance6, rtn_to_eci_rotation, Covariance6,
    RtnFrameError,
};
use sidereon_core::astro::math::mat3::Mat3;
use sidereon_core::astro::relative::{
    absolute_from_relative, lvlh_to_inertial_rotation, relative_state, ric_to_inertial_rotation,
    rsw_to_inertial_rotation, rtn_to_inertial_rotation,
};
use sidereon_core::astro::state::CartesianState;

const FIXTURE: &str = include_str!("fixtures/relative_frames/orekit_qsw.json");

type Mat6 = [[f64; 6]; 6];

fn fixture() -> Value {
    serde_json::from_str(FIXTURE).expect("Orekit QSW fixture")
}

fn hex(value: &Value) -> f64 {
    let text = value.as_str().expect("hexadecimal binary64");
    f64::from_bits(u64::from_str_radix(text, 16).expect("binary64 bits"))
}

fn vec3(value: &Value) -> [f64; 3] {
    let array = value.as_array().expect("three components");
    assert_eq!(array.len(), 3);
    std::array::from_fn(|i| hex(&array[i]))
}

fn matrix<const N: usize>(value: &Value) -> [[f64; N]; N] {
    let rows = value.as_array().expect("matrix rows");
    assert_eq!(rows.len(), N);
    std::array::from_fn(|i| {
        let row = rows[i].as_array().expect("matrix row");
        assert_eq!(row.len(), N);
        std::array::from_fn(|j| hex(&row[j]))
    })
}

fn transpose(m: Mat3) -> Mat3 {
    std::array::from_fn(|i| std::array::from_fn(|j| m[j][i]))
}

fn bits<const N: usize>(v: [f64; N]) -> [u64; N] {
    v.map(f64::to_bits)
}

fn matrix_bits<const N: usize>(m: [[f64; N]; N]) -> [[u64; N]; N] {
    m.map(bits)
}

fn scaled(v: [f64; 3], exponent: i32) -> [f64; 3] {
    v.map(|c| libm::scalbn(c, exponent))
}

struct Case<'a> {
    name: &'a str,
    json: &'a Value,
}

impl Case<'_> {
    fn vector(&self, key: &str) -> [f64; 3] {
        vec3(&self.json[key])
    }

    fn chief(&self) -> CartesianState {
        CartesianState::new(0.0, self.vector("r"), self.vector("v"))
    }

    fn deputy(&self) -> CartesianState {
        CartesianState::new(0.0, self.vector("deputy_r"), self.vector("deputy_v"))
    }

    fn relative_input(&self) -> CartesianState {
        CartesianState::new(
            0.0,
            self.vector("relative_in_r"),
            self.vector("relative_in_v"),
        )
    }

    fn orekit_finite(&self) -> bool {
        self.json["orekit_finite"].as_bool().expect("orekit_finite")
    }

    fn base(&self) -> Option<&str> {
        self.json["base"].as_str()
    }

    fn exponent(&self, key: &str) -> i32 {
        i32::try_from(self.json[key].as_i64().expect("exponent")).expect("i32 exponent")
    }
}

fn cases(doc: &Value) -> Vec<Case<'_>> {
    doc["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .map(|json| Case {
            name: json["name"].as_str().expect("case name"),
            json,
        })
        .collect()
}

fn case<'a>(cases: &'a [Case<'a>], name: &str) -> &'a Case<'a> {
    cases
        .iter()
        .find(|case| case.name == name)
        .unwrap_or_else(|| panic!("case {name}"))
}

/// The Orekit outputs a case is compared with: its own, or for a scaled case
/// its base case's outputs with the scaling applied.
struct Expected {
    rotation: Mat3,
    eci_to_qsw: Mat6,
    qsw_to_eci: Mat6,
    qsw_position_to_eci: Mat6,
    relative: ([f64; 3], [f64; 3]),
    absolute: ([f64; 3], [f64; 3]),
}

fn expected(cases: &[Case<'_>], case: &Case<'_>) -> Option<Expected> {
    let (source, a, b) = match case.base() {
        Some(base) => {
            assert!(
                !case.orekit_finite(),
                "{}: Orekit is finite, so its own outputs are the reference",
                case.name
            );
            (
                self::case(cases, base),
                case.exponent("position_exponent"),
                case.exponent("velocity_exponent"),
            )
        }
        None if case.orekit_finite() => (case, 0, 0),
        None => return None,
    };
    let json = source.json;
    Some(Expected {
        rotation: matrix(&json["rotation"]),
        eci_to_qsw: matrix(&json["eci_to_qsw"]),
        qsw_to_eci: matrix(&json["qsw_to_eci"]),
        qsw_position_to_eci: matrix(&json["qsw_position_to_eci"]),
        relative: (
            scaled(vec3(&json["relative_r"]), a),
            scaled(vec3(&json["relative_v"]), b),
        ),
        absolute: (
            scaled(vec3(&json["absolute_r"]), a),
            scaled(vec3(&json["absolute_v"]), b),
        ),
    })
}

/// Every case with an Orekit reference, direct or scaled.
fn referenced_cases(doc: &Value) -> usize {
    let cases = cases(doc);
    let mut count = 0;
    for case in &cases {
        let Some(expected) = expected(&cases, case) else {
            continue;
        };
        count += 1;
        check_rotation(case, &expected);
        check_covariances(doc, case, &expected);
        check_relative(case, &expected);
    }
    count
}

fn check_rotation(case: &Case<'_>, expected: &Expected) {
    let chief = case.chief();
    let want = matrix_bits(transpose(expected.rotation));
    let got = rtn_to_eci_rotation(chief.position_array(), chief.velocity_array())
        .unwrap_or_else(|e| panic!("{}: {e:?}", case.name));
    assert_eq!(matrix_bits(got), want, "{}: RTN to ECI rotation", case.name);
    for (alias, rotation) in [
        ("RSW", rsw_to_inertial_rotation(&chief)),
        ("RTN", rtn_to_inertial_rotation(&chief)),
        ("RIC", ric_to_inertial_rotation(&chief)),
        ("LVLH", lvlh_to_inertial_rotation(&chief)),
    ] {
        assert_eq!(
            matrix_bits(rotation.expect("defined chief frame")),
            want,
            "{}: {alias} rotation",
            case.name
        );
    }
}

fn check_covariances(doc: &Value, case: &Case<'_>, expected: &Expected) {
    let chief = case.chief();
    let eci = Covariance6::try_from_matrix(matrix(&doc["eci_covariance"])).expect("ECI covariance");
    let qsw_matrix: Mat6 = matrix(&doc["qsw_covariance"]);
    let qsw = Covariance6::try_from_matrix(qsw_matrix).expect("QSW covariance");

    let to_rtn = eci_to_rtn_covariance6(&eci, &chief).expect("ECI to RTN covariance");
    assert_eq!(
        matrix_bits(*to_rtn.as_matrix()),
        matrix_bits(expected.eci_to_qsw),
        "{}: ECI to RTN covariance",
        case.name
    );
    let to_eci = rtn_to_eci_covariance6(&qsw, &chief).expect("RTN to ECI covariance");
    assert_eq!(
        matrix_bits(*to_eci.as_matrix()),
        matrix_bits(expected.qsw_to_eci),
        "{}: RTN to ECI covariance",
        case.name
    );

    let position: Mat3 = std::array::from_fn(|i| std::array::from_fn(|j| qsw_matrix[i][j]));
    let position_eci = rtn_to_eci(&position, chief.position_array(), chief.velocity_array())
        .expect("RTN to ECI position covariance");
    let want: Mat3 =
        std::array::from_fn(|i| std::array::from_fn(|j| expected.qsw_position_to_eci[i][j]));
    assert_eq!(
        matrix_bits(position_eci),
        matrix_bits(want),
        "{}: RTN to ECI position covariance",
        case.name
    );
}

fn check_relative(case: &Case<'_>, expected: &Expected) {
    let chief = case.chief();
    let relative = relative_state(&chief, &case.deputy()).expect("relative state");
    assert_eq!(
        [
            bits(relative.position_array()),
            bits(relative.velocity_array())
        ],
        [bits(expected.relative.0), bits(expected.relative.1)],
        "{}: relative state",
        case.name
    );
    let absolute = absolute_from_relative(&chief, &case.relative_input()).expect("absolute state");
    assert_eq!(
        [
            bits(absolute.position_array()),
            bits(absolute.velocity_array())
        ],
        [bits(expected.absolute.0), bits(expected.absolute.1)],
        "{}: absolute state",
        case.name
    );
}

#[test]
fn rtn_frames_covariances_and_relative_states_match_orekit_bits() {
    let doc = fixture();
    assert_eq!(doc["_source"]["orekit"], "13.1.10");
    assert_eq!(doc["_source"]["hipparchus"], "4.0.3");
    // 25 direct Orekit cases and 11 scaled ones.
    assert_eq!(referenced_cases(&doc), 36);
}

#[test]
fn undefined_frames_are_typed_errors() {
    let doc = fixture();
    let cases = cases(&doc);
    let eci = Covariance6::try_from_matrix(matrix(&doc["eci_covariance"])).expect("ECI covariance");
    let cov3 = [[4.0, 0.5, 0.1], [0.5, 9.0, 0.2], [0.1, 0.2, 16.0]];
    for (name, error) in [
        ("parallel", RtnFrameError::ParallelPositionVelocity),
        ("zero_velocity", RtnFrameError::ParallelPositionVelocity),
        ("zero_position", RtnFrameError::ZeroPosition),
    ] {
        let case = case(&cases, name);
        // Hipparchus cannot normalize the zero axis of the undefined frame.
        assert_eq!(
            case.json["orekit_error"], "cannot normalize a zero norm vector",
            "{name}"
        );
        let chief = case.chief();
        let (r, v) = (chief.position_array(), chief.velocity_array());
        assert_eq!(rtn_to_eci_rotation(r, v), Err(error), "{name}");
        assert_eq!(rsw_to_inertial_rotation(&chief), Err(error), "{name}");
        assert_eq!(eci_to_rtn_covariance6(&eci, &chief), Err(error), "{name}");
        assert_eq!(rtn_to_eci_covariance6(&eci, &chief), Err(error), "{name}");
        assert_eq!(rtn_to_eci(&cov3, r, v), Err(error), "{name}");
        assert_eq!(relative_state(&chief, &case.deputy()), Err(error), "{name}");
        assert_eq!(
            absolute_from_relative(&chief, &case.relative_input()),
            Err(error),
            "{name}"
        );
    }
}

/// Nearly parallel chiefs where Orekit's binary64 construction fails, compared
/// with Orekit's outputs for the same directions at a scale where every
/// intermediate is normal (`rtn_frames_covariances_and_relative_states_match_orekit_bits`
/// checks every output bit for bit). For `r` and `v` of unit length, the
/// squared norm of Hipparchus' first axis `r x (r x v)` is about the squared
/// sine of the angle between them, which is subnormal from about `2^-511` and
/// zero below about `2^-537`.
///
/// - `nearly_parallel_underflow`: the angle is about `1.4e-204` rad. The frame
///   is defined: `r x v = 1e-197 (1, -7, 0)`, so `N = (1, -7, 0) / sqrt(50)`,
///   `R = (7, 1, 0) / sqrt(50)` and `T = N x R = (0, 0, 1)`, and each column is
///   within 4 units of `2^-53` of those directions, whose binary64 values are
///   each within one rounding of the exact ones.
/// - `nearly_parallel_4e-160_p-600_v-530`: the chief `r = (2^-600, 0, 0)` km,
///   `v = (1, 1.3 2^-530, 0)` km/s, an angle of about `2^-530` rad. Its frame
///   is the identity: `R` is `+x` and `r x v` is along `+z`. Its rate is
///   `(r x v) / |r|^2 = (0, 0, 1.3 2^70)` s^-1, so for a deputy `1e-3` km
///   along `y` moving with the chief the relative velocity is
///   `1.3 2^70 1e-3` km/s along `x`.
#[test]
fn nearly_parallel_frames_outside_orekits_range() {
    let doc = fixture();
    let cases = cases(&doc);
    for (name, base) in [
        ("nearly_parallel_underflow", "nearly_parallel_fast"),
        (
            "nearly_parallel_4e-160_p-600_v-530",
            "nearly_parallel_4e-160",
        ),
        ("nearly_parallel_7e-163_p542_v145", "nearly_parallel_7e-163"),
    ] {
        let case = case(&cases, name);
        assert!(!case.orekit_finite(), "{name}");
        assert_eq!(case.base(), Some(base), "{name}");
        assert!(self::case(&cases, base).orekit_finite(), "{base}");
    }

    let case = case(&cases, "nearly_parallel_underflow");
    assert_eq!(
        case.json["orekit_error"],
        "cannot normalize a zero norm vector"
    );
    let chief = case.chief();
    let rotation =
        rtn_to_eci_rotation(chief.position_array(), chief.velocity_array()).expect("defined frame");
    let s = 50.0_f64.sqrt();
    let directions = [
        [7.0 / s, 1.0 / s, 0.0],
        [0.0, 0.0, 1.0],
        [1.0 / s, -7.0 / s, 0.0],
    ];
    for (column, direction) in directions.iter().enumerate() {
        for (row, value) in direction.iter().enumerate() {
            assert!(
                (rotation[row][column] - value).abs() <= 4.0 * f64::EPSILON / 2.0,
                "column {column} row {row}: {} against {value}",
                rotation[row][column]
            );
        }
    }

    let p2 = |e: i32| libm::scalbn(1.0, e);
    let case = self::case(&cases, "nearly_parallel_4e-160_p-600_v-530");
    let chief_v = [1.0, 1.3 * p2(-530), 0.0];
    assert_eq!(bits(case.vector("r")), bits([p2(-600), 0.0, 0.0]));
    assert_eq!(bits(case.vector("v")), bits(chief_v));
    assert_eq!(bits(case.vector("deputy_r")), bits([p2(-600), 1.0e-3, 0.0]));
    assert_eq!(bits(case.vector("deputy_v")), bits(chief_v));
    let expected = expected(&cases, case).expect("Orekit reference");
    for (i, row) in expected.rotation.iter().enumerate() {
        for (j, entry) in row.iter().enumerate() {
            assert_eq!(*entry, if i == j { 1.0 } else { 0.0 }, "Orekit {i}, {j}");
        }
    }
    assert_eq!(
        expected.relative.1[0].to_bits(),
        (1.3 * 1.0e-3 * p2(70)).to_bits()
    );
    let chief = case.chief();
    let rotation =
        rtn_to_eci_rotation(chief.position_array(), chief.velocity_array()).expect("defined frame");
    assert_eq!(
        matrix_bits(rotation),
        matrix_bits(transpose(expected.rotation))
    );
    let relative = relative_state(&chief, &case.deputy()).expect("relative state");
    assert_eq!(
        [
            bits(relative.position_array()),
            bits(relative.velocity_array())
        ],
        [bits(expected.relative.0), bits(expected.relative.1)]
    );
}

/// Covariances within the 6x6 tolerances relative to their own largest
/// diagonal entry, changed at states where the rotation shrinks that entry
/// (`covariance_edges` in the fixture): an off-diagonal pair `9e-13` apart, an
/// antisymmetric position part of axial vector `4.5e-13 (1, 1, 1)` along the
/// orbit normal, gathered onto one pair `1.56e-12` apart, and an eigenvalue of
/// `-0.9e-10` under a largest rotated diagonal entry of `1/2`. Each Orekit
/// output is outside those tolerances relative to its own diagonal, so
/// checking it again would refuse the rotation of an accepted covariance.
#[test]
fn covariances_at_the_tolerance_edges_match_orekit_bits() {
    let doc = fixture();
    let edges = doc["covariance_edges"]
        .as_array()
        .expect("covariance edges");
    assert_eq!(edges.len(), 4);
    for edge in edges {
        let name = edge["name"].as_str().expect("edge name");
        let chief = CartesianState::new(0.0, vec3(&edge["r"]), vec3(&edge["v"]));
        let input = Covariance6::try_from_matrix(matrix(&edge["input"]))
            .unwrap_or_else(|e| panic!("{name}: input {e:?}"));
        let want: Mat6 = matrix(&edge["output"]);
        assert!(
            Covariance6::try_from_matrix(want).is_err(),
            "{name}: the output is within the tolerances relative to its own diagonal"
        );
        let got = match edge["direction"].as_str() {
            Some("eci_to_qsw") => eci_to_rtn_covariance6(&input, &chief),
            Some("qsw_to_eci") => rtn_to_eci_covariance6(&input, &chief),
            other => panic!("{name}: direction {other:?}"),
        }
        .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        assert_eq!(matrix_bits(*got.as_matrix()), matrix_bits(want), "{name}");
    }
}

/// A relative state where Orekit's `|r|^2` underflows, so its frame rate is
/// infinite, and the transport term is far larger than the input velocities.
/// The chief is `r = (2^-600, 0, 0)` km, `v = (0, 2^-100, 0)` km/s, so the QSW
/// axes are the inertial ones and the frame rate is
/// `(0, 0, 2^-700 / 2^-1200) = (0, 0, 2^500)` s^-1. For a deputy at rest at
/// `(2^500, 0, 0)` km the exact relative state is
/// `((2^500 - 2^-600, 0, 0), (0, -2^-100 - 2^1000, 0))`, whose binary64
/// rounding is `((2^500, 0, 0), (0, -2^1000, 0))`.
///
/// Orekit's inverse transform of that relative state, evaluated without
/// overflow, first forms the translation velocity `-w x r_c + v_c`, which is
/// `-2^-100 + 2^-100 = 0` along y, and the position `2^500 + 2^-600`, whose
/// binary64 value is `2^500`; the transport term `w x 2^500 x = 2^1000 y` then cancels
/// the relative velocity exactly. The absolute state is the deputy's
/// `((2^500, 0, 0), (0, 0, 0))`.
#[test]
fn relative_state_with_dominant_transport_is_finite() {
    let p2 = |e: i32| libm::scalbn(1.0, e);
    let chief = CartesianState::new(0.0, [p2(-600), 0.0, 0.0], [0.0, p2(-100), 0.0]);
    let deputy = CartesianState::new(0.0, [p2(500), 0.0, 0.0], [0.0; 3]);

    let relative = relative_state(&chief, &deputy).expect("relative state");
    assert_eq!(
        [
            bits(relative.position_array()),
            bits(relative.velocity_array())
        ],
        [bits([p2(500), 0.0, 0.0]), bits([0.0, -p2(1000), 0.0])]
    );

    let absolute = absolute_from_relative(&chief, &relative).expect("absolute state");
    assert_eq!(
        [
            bits(absolute.position_array()),
            bits(absolute.velocity_array())
        ],
        [bits([p2(500), 0.0, 0.0]), bits([0.0; 3])]
    );
}

/// A deputy offset along the orbit normal of the chief above, parallel to its
/// frame rate `(0, 0, 2^500)` s^-1, so the transport term is far below the
/// frame rate times the largest position. Orekit's operations, carried out
/// without overflow or underflow, are exact here:
///
/// - For the deputy `((2^-600, 0, 2^500), (0, 2^-100, 2^-100))`, the
///   translated position is `(0, 0, 2^500)`, the transport term
///   `(0, 0, 2^500) x (0, 0, 2^500)` is zero, and the relative velocity is
///   `(0, 2^-100 - 2^-100, 2^-100) = (0, 0, 2^-100)`.
/// - For the relative state `((0, 0, 2^500), 0)`, the inverse translation
///   velocity `-w x r_c + v_c` is zero, the position is `(2^-600, 0, 2^500)`,
///   and the inverse transport term `(0, 0, -2^500) x (2^-600, 0, 2^500)` is
///   `(0, -2^-100, 0)`, so the deputy moves with the chief:
///   `((2^-600, 0, 2^500), (0, 2^-100, 0))`.
///
/// The fixture's `normal_offset_p-500_v-100` is the same chief and states, and
/// its expected values, Orekit's outputs for `normal_offset` scaled by powers
/// of two, are these with every zero positive.
#[test]
fn relative_state_along_the_orbit_normal_keeps_small_terms() {
    let p2 = |e: i32| libm::scalbn(1.0, e);
    let chief = CartesianState::new(0.0, [p2(-600), 0.0, 0.0], [0.0, p2(-100), 0.0]);
    let deputy = CartesianState::new(0.0, [p2(-600), 0.0, p2(500)], [0.0, p2(-100), p2(-100)]);

    let relative = relative_state(&chief, &deputy).expect("relative state");
    assert_eq!(
        [
            bits(relative.position_array()),
            bits(relative.velocity_array())
        ],
        [bits([0.0, 0.0, p2(500)]), bits([0.0, 0.0, p2(-100)])]
    );

    let offset = CartesianState::new(0.0, [0.0, 0.0, p2(500)], [0.0; 3]);
    let absolute = absolute_from_relative(&chief, &offset).expect("absolute state");
    assert_eq!(
        [
            bits(absolute.position_array()),
            bits(absolute.velocity_array())
        ],
        [bits([p2(-600), 0.0, p2(500)]), bits([0.0, p2(-100), 0.0])]
    );
}
