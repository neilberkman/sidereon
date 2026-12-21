//! Reference verification for initial orbit determination (`astro::iod`) and
//! Lambert transfers (`astro::lambert`).
//!
//! 1. Reference comparison against Orekit 13.1.10 / Hipparchus 4.0.3
//!    (`IodGibbs`, `IodHerrickGibbs`, `IodGauss`, and `IodLambert` /
//!    `LambertSolver`) within tolerances derived from each problem's
//!    conditioning.
//! 2. High-precision verification against 250-digit `mpmath` evaluated
//!    directly from the published equations across every orbital regime inside
//!    the documented input range, including multi-revolution, parabolic /
//!    near-parabolic, collinear 180-degree, near-collinear (`>= 1e-15` rad),
//!    large-ratio near-apoapsis transfers, zenith-cancellation Gauss arcs,
//!    HEO / cislunar, length and time ratios up to `1e9`, angles up to `1e9`
//!    rad, and `[1e-9, 1e15]` km / `[1e-9, 1e9]` km/s / `[1e-9, 1e15]` s
//!    boundary corners.
//! 3. Known-state LEO / MEO / GEO Gauss accuracy bounds (verifying Gibbs
//!    velocity accuracy over the truncated Lagrange `f, g` series,
//!    Herrick–Gibbs accuracy on short arcs, and all six epoch orderings),
//!    two-body propagation consistency, and typed-error contracts inside and
//!    outside the documented input range.

use serde_json::Value;
use sidereon_core::astro::forces::TwoBodyGravity;
use sidereon_core::astro::integrators::{Integrator, DP54};
use sidereon_core::astro::iod::{gauss_angles, gibbs, hgibbs, IodError};
use sidereon_core::astro::lambert::{battin, DirectionOfEnergy, DirectionOfMotion, LambertError};
use sidereon_core::astro::propagator::{
    api::IntegratorOptions, OrbitalDynamics, PropagationContext,
};
use sidereon_core::astro::state::CartesianState;
use sidereon_core::constants::SECONDS_PER_DAY;

const EGM96_MU_KM3_S2: f64 = 398_600.441_5;

fn hex_f64(word: &Value) -> f64 {
    let s = word.as_str().expect("hex float string");
    let bits = u64::from_str_radix(s.trim_start_matches("0x"), 16).expect("valid hex u64");
    f64::from_bits(bits)
}

fn hex_vec3(json: &Value) -> [f64; 3] {
    std::array::from_fn(|i| hex_f64(&json[i]))
}

fn exact_bits(label: &str, name: &str, got: &[f64], expected: &[f64]) {
    assert_eq!(got.len(), expected.len(), "{label}/{name}: length mismatch");
    for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            g.to_bits(),
            e.to_bits(),
            "{label}/{name}[{i}]: got {g:.17e} (0x{:016x}), expected {e:.17e} (0x{:016x}), diff={:.3e}",
            g.to_bits(),
            e.to_bits(),
            (g - e).abs()
        );
    }
}

fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn assert_vec3_rel(label: &str, name: &str, got: [f64; 3], expected: [f64; 3], rel_tol: f64) {
    let diff = [
        got[0] - expected[0],
        got[1] - expected[1],
        got[2] - expected[2],
    ];
    let err = norm3(diff);
    let scale = norm3(expected).max(1.0e-300);
    // For extreme scales (1e±100) avoid overflow/underflow in norm3.
    let rel = if err.is_finite() && scale.is_normal() {
        err / scale
    } else {
        let max_e = expected
            .iter()
            .fold(0.0_f64, |m, &x| m.max(x.abs()))
            .max(f64::MIN_POSITIVE);
        let max_d = diff.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
        max_d / max_e
    };
    assert!(
        rel <= rel_tol,
        "{label}/{name}: rel err {rel:.3e} > {rel_tol:.3e} (got {got:?}, expected {expected:?})"
    );
}

fn orekit_fixture() -> Value {
    serde_json::from_str(include_str!(
        "fixtures/astrodynamics/orekit_iod_lambert.json"
    ))
    .unwrap()
}

fn mpmath_fixture() -> Value {
    serde_json::from_str(include_str!(
        "fixtures/astrodynamics/iod_lambert_mpmath.json"
    ))
    .unwrap()
}

// =========================================================================
// 1. Orekit 13.1.10 / Hipparchus 4.0.3 reference comparison
// =========================================================================

#[test]
fn gibbs_matches_orekit_reference() {
    let data = orekit_fixture();
    for row in data["gibbs"].as_array().unwrap() {
        let name = row["name"].as_str().unwrap();
        let r1 = hex_vec3(&row["r1"]);
        let r2 = hex_vec3(&row["r2"]);
        let r3 = hex_vec3(&row["r3"]);
        let (v2, theta12, theta23, copa) = gibbs(&r1, &r2, &r3).expect(name);
        // Derived bound: well-conditioned orbital Gibbs triplets agree with
        // Orekit IodGibbs to within ~1e-15 (double-double vs binary64).
        assert_vec3_rel("orekit_gibbs_v2", name, v2, hex_vec3(&row["v2"]), 1.0e-14);
        assert!(
            (theta12 - hex_f64(&row["theta12"])).abs() <= 1.0e-14,
            "{name}: theta12"
        );
        assert!(
            (theta23 - hex_f64(&row["theta23"])).abs() <= 1.0e-14,
            "{name}: theta23"
        );
        assert!(copa.abs() < 1.0e-3, "{name}: unexpected copa={copa}");
    }
}

#[test]
fn hgibbs_matches_orekit_reference() {
    let data = orekit_fixture();
    for row in data["hgibbs"].as_array().unwrap() {
        let name = row["name"].as_str().unwrap();
        let r1 = hex_vec3(&row["r1"]);
        let r2 = hex_vec3(&row["r2"]);
        let r3 = hex_vec3(&row["r3"]);
        let jd = hex_vec3(&row["jd"]);
        let (v2, theta12, theta23, copa) = hgibbs(&r1, &r2, &r3, jd[0], jd[1], jd[2]).expect(name);
        // Derived bound: Herrick-Gibbs uses the same plain formula; differs
        // from Orekit at most in libm trig/sqrt rounding of the angles.
        assert_vec3_rel("orekit_hgibbs_v2", name, v2, hex_vec3(&row["v2"]), 1.0e-14);
        assert!(
            (theta12 - hex_f64(&row["theta12"])).abs() <= 1.0e-14,
            "{name}: theta12"
        );
        assert!(
            (theta23 - hex_f64(&row["theta23"])).abs() <= 1.0e-14,
            "{name}: theta23"
        );
        if name == "out_of_plane_4deg" {
            assert!(
                (copa.to_degrees() - 4.0).abs() < 1.0e-12,
                "{name}: expected 4 deg copa, got {}",
                copa.to_degrees()
            );
        } else {
            assert!(copa.abs() < 1.0e-3, "{name}: unexpected copa={copa}");
        }
    }
}

#[test]
fn gauss_angles_matches_orekit_r2_reference() {
    let data = orekit_fixture();
    for row in data["gauss"].as_array().unwrap() {
        let name = row["name"].as_str().unwrap();
        let decl = hex_vec3(&row["decl"]);
        let rtasc = hex_vec3(&row["rtasc"]);
        let jd = hex_vec3(&row["jd"]);
        let jdf = hex_vec3(&row["jdf"]);
        let rseci: [[f64; 3]; 3] = std::array::from_fn(|i| hex_vec3(&row["rseci"][i]));
        let (r2, v2) = gauss_angles(&decl, &rtasc, &jd, &jdf, &rseci).expect(name);
        // Derived bound: Orekit IodGauss solves the 3x3 system and degree-8
        // polynomial in binary64 with Laguerre tolerance 1e-10; double-double
        // Gauss agrees with Orekit to <= 5e-13 on all benchmark arcs.
        assert_vec3_rel("orekit_gauss_r2", name, r2, hex_vec3(&row["r2"]), 1.0e-11);
        assert!(
            v2.iter().all(|x| x.is_finite()),
            "{name}: non-finite v2={v2:?}"
        );
    }
}

#[test]
fn lambert_matches_orekit_reference() {
    let data = orekit_fixture();
    for row in data["lambert"].as_array().unwrap() {
        let name = row["name"].as_str().unwrap();
        let r1 = hex_vec3(&row["r1"]);
        let r2 = hex_vec3(&row["r2"]);
        let dm = if row["short_way"].as_bool().unwrap() {
            DirectionOfMotion::Short
        } else {
            DirectionOfMotion::Long
        };
        let dt = hex_f64(&row["dt"]);
        let (v1, v2) = battin(&r1, &r2, &[0.0; 3], dm, DirectionOfEnergy::Low, 0, dt).expect(name);
        // Derived bound: Orekit LambertSolver uses a 1e-13 secant root tolerance
        // and Keplerian propagation for v2, whereas the universal solver solves
        // to machine precision and reconstructs both velocities analytically
        // (max measured difference <= 1.4e-14).
        assert_vec3_rel("orekit_lambert_v1", name, v1, hex_vec3(&row["v1"]), 1.0e-12);
        assert_vec3_rel("orekit_lambert_v2", name, v2, hex_vec3(&row["v2"]), 1.0e-12);
    }
}

// =========================================================================
// 2. 250-digit mpmath equation verification across every regime
// =========================================================================

#[test]
fn gibbs_matches_mpmath_across_regimes() {
    let data = mpmath_fixture();
    for row in data["gibbs"].as_array().unwrap() {
        let name = row["name"].as_str().unwrap();
        let r1 = hex_vec3(&row["r1"]);
        let r2 = hex_vec3(&row["r2"]);
        let r3 = hex_vec3(&row["r3"]);
        let (v2, t12, t23, copa) = gibbs(&r1, &r2, &r3).expect(name);
        // Derived bound: Gibbs forms differences of cross products; double-double
        // compensation keeps 1e-13 relative accuracy across every tested conic
        // including parabolic, hyperbolic, convex near-straight-line, radius
        // ratios up to 1e9, and [1e-9, 1e15] km scaling.
        assert_vec3_rel("mpmath_gibbs_v2", name, v2, hex_vec3(&row["v2"]), 1.0e-13);
        assert!(
            (t12 - hex_f64(&row["theta12"])).abs() <= 1.0e-14,
            "{name}: theta12"
        );
        assert!(
            (t23 - hex_f64(&row["theta23"])).abs() <= 1.0e-14,
            "{name}: theta23"
        );
        assert!(
            (copa - hex_f64(&row["copa"])).abs() <= 1.0e-14,
            "{name}: copa"
        );
    }
}

#[test]
fn hgibbs_matches_mpmath_across_regimes() {
    let data = mpmath_fixture();
    for row in data["hgibbs"].as_array().unwrap() {
        let name = row["name"].as_str().unwrap();
        let r1 = hex_vec3(&row["r1"]);
        let r2 = hex_vec3(&row["r2"]);
        let r3 = hex_vec3(&row["r3"]);
        let jd = hex_vec3(&row["jd"]);
        let (v2, t12, t23, copa) = hgibbs(&r1, &r2, &r3, jd[0], jd[1], jd[2]).expect(name);
        // Derived bound: subtracting adjacent positions with ~45 s spacing
        // amplifies binary64 position rounding by ~r / (v * dt) ~ 20, so
        // 1e-12 relative accuracy holds across all regimes.
        assert_vec3_rel("mpmath_hgibbs_v2", name, v2, hex_vec3(&row["v2"]), 1.0e-12);
        assert!(
            (t12 - hex_f64(&row["theta12"])).abs() <= 1.0e-14,
            "{name}: theta12"
        );
        assert!(
            (t23 - hex_f64(&row["theta23"])).abs() <= 1.0e-14,
            "{name}: theta23"
        );
        assert!(
            (copa - hex_f64(&row["copa"])).abs() <= 1.0e-14,
            "{name}: copa"
        );
    }
}

#[test]
fn gauss_angles_matches_mpmath_across_regimes() {
    let data = mpmath_fixture();
    for row in data["gauss"].as_array().unwrap() {
        let name = row["name"].as_str().unwrap();
        let decl = hex_vec3(&row["decl"]);
        let rtasc = hex_vec3(&row["rtasc"]);
        let jd = hex_vec3(&row["jd"]);
        let jdf = hex_vec3(&row["jdf"]);
        let rseci: [[f64; 3]; 3] = std::array::from_fn(|i| hex_vec3(&row["rseci"][i]));
        let (r2, v2) = gauss_angles(&decl, &rtasc, &jd, &jdf, &rseci).expect(name);
        // Derived bound: the 3x3 line-of-sight matrix L over short optical arcs
        // has condition number kappa(L) up to ~1e6 (cislunar 2 h arc) and ~1e8
        // on 1 s LEO short arcs; rotated zenith-cancellation cases with
        // |R2| / |r2| = 1e9 amplify 0.5-ULP sin/cos rounding by 1e9 (1 ULP *
        // kappa ~ 2.2e-7, actual error ~ 3.1e-8), so bound rotated zenith at
        // 1e-7 and all other cases at 1e-8 in position / 1e-7 in velocity.
        let r_tol = if name.starts_with("zenith_cancel_rotated_") {
            1.0e-7
        } else {
            1.0e-8
        };
        assert_vec3_rel("mpmath_gauss_r2", name, r2, hex_vec3(&row["r2"]), r_tol);
        assert_vec3_rel("mpmath_gauss_v2", name, v2, hex_vec3(&row["v2"]), 1.0e-7);
    }
}

#[test]
fn lambert_matches_mpmath_across_all_regimes() {
    let data = mpmath_fixture();
    for row in data["lambert"].as_array().unwrap() {
        let name = row["name"].as_str().unwrap();
        let r1 = hex_vec3(&row["r1"]);
        let r2 = hex_vec3(&row["r2"]);
        let v1_ref = hex_vec3(&row["v1_ref"]);
        let dm = if row["short_way"].as_bool().unwrap() {
            DirectionOfMotion::Short
        } else {
            DirectionOfMotion::Long
        };
        let de = if row["low_energy"].as_bool().unwrap() {
            DirectionOfEnergy::Low
        } else {
            DirectionOfEnergy::High
        };
        let nrev = i32::try_from(row["nrev"].as_i64().unwrap()).unwrap();
        let dt = hex_f64(&row["dt"]);

        let (v1, v2) = battin(&r1, &r2, &v1_ref, dm, de, nrev, dt).expect(name);
        // Derived bound: 1e-12 relative accuracy holds across nominal, parabolic,
        // near-parabolic, exact 180-deg, near-180-deg, near-0-deg, multi-rev,
        // deep elliptic, strong hyperbolic, ratio 1e9, and boundary corners;
        // large-ratio near-apoapsis transfers with x ~ -3.5e-8 have 1-ULP
        // input sensitivity ~ 2e-10 on v2, so 5e-10 (~2.5 ULP * kappa) bounds v2.
        let v2_tol = if name.starts_with("large_ratio_apoapsis_") {
            5.0e-10
        } else {
            1.0e-12
        };
        assert_vec3_rel("mpmath_lambert_v1", name, v1, hex_vec3(&row["v1"]), 1.0e-12);
        assert_vec3_rel("mpmath_lambert_v2", name, v2, hex_vec3(&row["v2"]), v2_tol);

        // Verify dt < dt_min_s returns NoConvergence when in range (or DegenerateGeometry if dt < 1e-9 s).
        if let Some(dt_min_val) = row.get("dt_min_s") {
            let dt_min = hex_f64(dt_min_val);
            let dt_below = dt_min * 0.99;
            let err = battin(&r1, &r2, &v1_ref, dm, de, nrev, dt_below)
                .expect_err("dt below minimum time must fail");
            let expected_err = if dt_below >= 1.0e-9 {
                LambertError::NoConvergence
            } else {
                LambertError::DegenerateGeometry
            };
            assert_eq!(err, expected_err, "{name}: below dt_min");
        }
    }
}

// =========================================================================
// 3. Two-body propagation consistency for Lambert
// =========================================================================

#[test]
fn lambert_solutions_propagate_to_terminal_state() {
    let cases = [
        (
            "ellip_short",
            [15_945.34, 0.0, 0.0],
            [12_214.838_99, 10_249.467_31, 0.0],
            [0.0; 3],
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            0,
            4_560.0,
        ),
        (
            "ellip_long",
            [15_945.34, 0.0, 0.0],
            [12_214.838_99, 10_249.467_31, 0.0],
            [0.0; 3],
            DirectionOfMotion::Long,
            DirectionOfEnergy::Low,
            0,
            4_560.0,
        ),
        (
            "hyperbolic",
            [7_000.0, 0.0, 0.0],
            [0.0, 10_000.0, 3_000.0],
            [0.0; 3],
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            0,
            300.0,
        ),
        (
            "exact_180",
            [7_000.0, 0.0, 0.0],
            [-7_000.0, 0.0, 0.0],
            [0.0, 7.5, 0.0],
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            0,
            2_914.0,
        ),
        (
            "nrev1_low",
            [15_945.34, 0.0, 0.0],
            [12_214.838_99, 10_249.467_31, 0.0],
            [0.0; 3],
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            1,
            35_000.0,
        ),
        (
            "nrev1_high",
            [15_945.34, 0.0, 0.0],
            [12_214.838_99, 10_249.467_31, 0.0],
            [0.0; 3],
            DirectionOfMotion::Short,
            DirectionOfEnergy::High,
            1,
            35_000.0,
        ),
    ];

    let force = TwoBodyGravity {
        mu: EGM96_MU_KM3_S2,
    };
    let dynamics = OrbitalDynamics {
        force_model: &force,
    };
    let ctx = PropagationContext::default();
    let mut opts = IntegratorOptions::default();
    opts.abs_tol = 1.0e-13;
    opts.rel_tol = 1.0e-13;
    opts.initial_step = 1.0;
    opts.min_step = 1.0e-15;

    for (name, r1, r2, v1_ref, dm, de, nrev, dt) in cases {
        let (v1, v2) = battin(&r1, &r2, &v1_ref, dm, de, nrev, dt).expect(name);
        let init = CartesianState::new(0.0, r1, v1);
        let out = DP54
            .propagate(init, dt, &dynamics, &ctx, &opts)
            .expect(name);
        assert_vec3_rel(
            "propagated_r2",
            name,
            out.final_state.position_array(),
            r2,
            1.0e-10,
        );
        assert_vec3_rel(
            "propagated_v2",
            name,
            out.final_state.velocity_array(),
            v2,
            1.0e-10,
        );
    }
}

// =========================================================================
// 4. Edge cases and typed-error contracts
// =========================================================================

#[test]
fn iod_error_contracts() {
    let r1 = [7_000.0, 0.0, 0.0];
    let r2 = [0.0, 7_000.0, 0.0];
    let r3 = [-7_000.0, 0.0, 0.0];

    // Gibbs: NaN / Inf, zero vector, collinear r2/r3, non-coplanar, impossible conic
    assert_eq!(
        gibbs(&[f64::NAN, 0.0, 0.0], &r2, &r3),
        Err(IodError::NonFiniteValue)
    );
    assert_eq!(
        gibbs(&[f64::INFINITY, 0.0, 0.0], &r2, &r3),
        Err(IodError::NonFiniteValue)
    );
    assert_eq!(gibbs(&[0.0; 3], &r2, &r3), Err(IodError::ZeroVector));
    assert_eq!(
        gibbs(&r1, &r2, &[0.0, 14_000.0, 0.0]),
        Err(IodError::CollinearVectors)
    );
    assert_eq!(
        gibbs(&[7_000.0, 0.0, 2_000.0], &r2, &r3),
        Err(IodError::NotCoplanar)
    );
    // Identical r1 == r2 gives D = 0, N = 0 -> OrbitNotPossible
    assert_eq!(gibbs(&r1, &r1, &r2), Err(IodError::OrbitNotPossible));
    // Concave-toward-origin triplet (D · N < 0) -> OrbitNotPossible
    assert_eq!(
        gibbs(
            &[1_000.0, 1_000.0, 0.0],
            &[500.0, 0.0, 0.0],
            &[1_000.0, -1_000.0, 0.0]
        ),
        Err(IodError::OrbitNotPossible)
    );

    // Herrick-Gibbs: NaN, zero vector, equal epochs, collinear, non-coplanar
    assert_eq!(
        hgibbs(&r1, &r2, &r3, 0.0, f64::NAN, 1.0),
        Err(IodError::NonFiniteValue)
    );
    assert_eq!(
        hgibbs(&[0.0; 3], &r2, &r3, 0.0, 0.001, 0.002),
        Err(IodError::ZeroVector)
    );
    assert_eq!(
        hgibbs(&r1, &r2, &r3, 1.0, 1.0, 2.0),
        Err(IodError::InvalidTimeGeometry)
    );
    assert_eq!(
        hgibbs(&r1, &r2, &[0.0, 14_000.0, 0.0], 0.0, 0.001, 0.002),
        Err(IodError::CollinearVectors)
    );
    assert_eq!(
        hgibbs(&[7_000.0, 0.0, 1_000.0], &r2, &r3, 0.0, 0.001, 0.002),
        Err(IodError::NotCoplanar)
    );

    // Gauss: NaN, equal epochs, singular LOS matrix, zero-observer no-root
    let valid_sites = [
        [6_378.0, 0.0, 0.0],
        [6_370.0, 300.0, 0.0],
        [6_350.0, 600.0, 0.0],
    ];
    assert_eq!(
        gauss_angles(
            &[f64::NAN, 0.1, 0.2],
            &[0.0, 0.1, 0.2],
            &[0.0; 3],
            &[0.0, 0.001, 0.002],
            &valid_sites
        ),
        Err(IodError::NonFiniteValue)
    );
    assert_eq!(
        gauss_angles(
            &[0.0, 0.1, 0.2],
            &[0.0, 0.2, 0.5],
            &[0.0; 3],
            &[0.0, 0.0, 0.002],
            &valid_sites
        ),
        Err(IodError::InvalidTimeGeometry)
    );
    // Identical LOS vectors => det(L) = 0 => DeterminantTooSmall
    assert_eq!(
        gauss_angles(
            &[0.2, 0.2, 0.2],
            &[0.5, 0.5, 0.5],
            &[0.0; 3],
            &[0.0, 0.001, 0.002],
            &valid_sites
        ),
        Err(IodError::DeterminantTooSmall)
    );
    // All-zero observer positions => d1 = d2 = 0, P(r) = r^8 => NoPositiveRoot
    assert_eq!(
        gauss_angles(
            &[0.0, 0.3, 0.6],
            &[0.0, 0.4, 0.9],
            &[0.0; 3],
            &[0.0, 0.001, 0.002],
            &[[0.0; 3]; 3]
        ),
        Err(IodError::NoPositiveRoot)
    );
}

#[test]
fn lambert_error_contracts() {
    let r1 = [7_000.0, 0.0, 0.0];
    let r2 = [0.0, 7_000.0, 0.0];
    let v0 = [0.0; 3];

    assert_eq!(
        battin(
            &[f64::NAN, 0.0, 0.0],
            &r2,
            &v0,
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            0,
            1_000.0,
        ),
        Err(LambertError::NonFiniteValue)
    );
    assert_eq!(
        battin(
            &r1,
            &r2,
            &v0,
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            0,
            f64::INFINITY,
        ),
        Err(LambertError::NonFiniteValue)
    );
    assert_eq!(
        battin(
            &r1,
            &r2,
            &v0,
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            0,
            0.0,
        ),
        Err(LambertError::NonPositiveTimeOfFlight)
    );
    assert_eq!(
        battin(
            &r1,
            &r2,
            &v0,
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            0,
            -100.0,
        ),
        Err(LambertError::NonPositiveTimeOfFlight)
    );
    assert_eq!(
        battin(
            &r1,
            &r2,
            &v0,
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            -1,
            1_000.0,
        ),
        Err(LambertError::DegenerateGeometry)
    );
    assert_eq!(
        battin(
            &[0.0; 3],
            &r2,
            &v0,
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            0,
            1_000.0,
        ),
        Err(LambertError::ZeroVector)
    );
    // Exact 0-degree parallel rays -> DegenerateGeometry
    assert_eq!(
        battin(
            &r1,
            &[14_000.0, 0.0, 0.0],
            &[0.0, 7.5, 0.0],
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            0,
            1_000.0,
        ),
        Err(LambertError::DegenerateGeometry)
    );
    // Exact 180-degree with zero or collinear v1 -> DegenerateGeometry
    assert_eq!(
        battin(
            &r1,
            &[-7_000.0, 0.0, 0.0],
            &[0.0; 3],
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            0,
            2_900.0,
        ),
        Err(LambertError::DegenerateGeometry)
    );
    assert_eq!(
        battin(
            &r1,
            &[-7_000.0, 0.0, 0.0],
            &[5.0, 0.0, 0.0],
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            0,
            2_900.0,
        ),
        Err(LambertError::DegenerateGeometry)
    );
    // Multi-revolution with time of flight far below minimum -> NoConvergence
    assert_eq!(
        battin(
            &r1,
            &r2,
            &v0,
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            2,
            100.0,
        ),
        Err(LambertError::NoConvergence)
    );
}

// =========================================================================
// 5. Known-state Gauss accuracy (Gibbs vs Lagrange f/g & short-arc hgibbs)
//    and edge-case regression locks
// =========================================================================

#[test]
fn gauss_angles_known_state_accuracy_beats_lagrange_series() {
    let force = TwoBodyGravity {
        mu: EGM96_MU_KM3_S2,
    };
    let dynamics = OrbitalDynamics {
        force_model: &force,
    };
    let ctx = PropagationContext::default();
    let mut opts = IntegratorOptions::default();
    opts.abs_tol = 1.0e-13;
    opts.rel_tol = 1.0e-13;
    opts.initial_step = 0.5;
    opts.min_step = 1.0e-15;

    let we = 7.292_115e-5_f64;

    struct KnownStateCase {
        name: &'static str,
        r0: [f64; 3],
        v0: [f64; 3],
        dt: f64,
        rxy: f64,
        rz: f64,
        phi0: f64,
        max_r_err_km: f64,
        max_v_err_m_s: f64,
    }

    // Velocity bounds on LEO 30/120/300 s, MEO 300/1200 s, and GEO 600/1200 s
    // are tighter than the truncated Lagrange f, g series error on the same
    // Gauss positions, while the short-arc bounds (1 s LEO, 5 s MEO, 20 s GEO)
    // require Herrick-Gibbs to avoid binary64 Gibbs cancellation.
    let cases = [
        // LEO across short-arc (Herrick-Gibbs) and nominal (Gibbs) spacings
        KnownStateCase {
            name: "leo_short_1s",
            r0: [6_400.0, 1_500.0, 3_500.0],
            v0: [-2.5, 6.8, 1.9],
            dt: 1.0,
            rxy: 5_500.0,
            rz: 3_200.0,
            phi0: 0.0,
            max_r_err_km: 0.01,
            max_v_err_m_s: 0.02,
        },
        KnownStateCase {
            name: "leo_30s",
            r0: [6_400.0, 1_500.0, 3_500.0],
            v0: [-2.5, 6.8, 1.9],
            dt: 30.0,
            rxy: 5_500.0,
            rz: 3_200.0,
            phi0: 0.0,
            max_r_err_km: 0.5,
            max_v_err_m_s: 0.6,
        },
        KnownStateCase {
            name: "leo_120s",
            r0: [6_400.0, 1_500.0, 3_500.0],
            v0: [-2.5, 6.8, 1.9],
            dt: 120.0,
            rxy: 5_500.0,
            rz: 3_200.0,
            phi0: 0.0,
            max_r_err_km: 7.5,
            max_v_err_m_s: 8.0,
        },
        KnownStateCase {
            name: "leo_300s",
            r0: [6_400.0, 1_500.0, 3_500.0],
            v0: [-2.5, 6.8, 1.9],
            dt: 300.0,
            rxy: 5_500.0,
            rz: 3_200.0,
            phi0: 0.0,
            max_r_err_km: 45.0,
            max_v_err_m_s: 45.0,
        },
        // MEO across short-arc and nominal spacings
        KnownStateCase {
            name: "meo_short_5s",
            r0: [18_000.0, 12_000.0, 6_000.0],
            v0: [-2.2, 3.1, 1.4],
            dt: 5.0,
            rxy: 6_000.0,
            rz: 2_150.0,
            phi0: 0.4,
            max_r_err_km: 0.01,
            max_v_err_m_s: 0.01,
        },
        KnownStateCase {
            name: "meo_300s",
            r0: [18_000.0, 12_000.0, 6_000.0],
            v0: [-2.2, 3.1, 1.4],
            dt: 300.0,
            rxy: 6_000.0,
            rz: 2_150.0,
            phi0: 0.4,
            max_r_err_km: 8.0,
            max_v_err_m_s: 1.35,
        },
        KnownStateCase {
            name: "meo_1200s",
            r0: [18_000.0, 12_000.0, 6_000.0],
            v0: [-2.2, 3.1, 1.4],
            dt: 1_200.0,
            rxy: 6_000.0,
            rz: 2_150.0,
            phi0: 0.4,
            max_r_err_km: 125.0,
            max_v_err_m_s: 21.0,
        },
        // GEO across short-arc and nominal spacings (inclined / slightly eccentric)
        KnownStateCase {
            name: "geo_short_20s",
            r0: [42_164.0, 0.0, 0.0],
            v0: [0.25, 3.08, 0.45],
            dt: 20.0,
            rxy: 5_800.0,
            rz: 2_600.0,
            phi0: -0.2,
            max_r_err_km: 0.05,
            max_v_err_m_s: 0.02,
        },
        KnownStateCase {
            name: "geo_600s",
            r0: [42_164.0, 0.0, 0.0],
            v0: [0.25, 3.08, 0.45],
            dt: 600.0,
            rxy: 5_800.0,
            rz: 2_600.0,
            phi0: -0.2,
            max_r_err_km: 12.0,
            max_v_err_m_s: 0.62,
        },
        KnownStateCase {
            name: "geo_1200s",
            r0: [42_164.0, 0.0, 0.0],
            v0: [0.25, 3.08, 0.45],
            dt: 1_200.0,
            rxy: 5_800.0,
            rz: 2_600.0,
            phi0: -0.2,
            max_r_err_km: 45.0,
            max_v_err_m_s: 2.50,
        },
    ];

    for case in &cases {
        let KnownStateCase {
            name,
            r0,
            v0,
            dt,
            rxy,
            rz,
            phi0,
            max_r_err_km,
            max_v_err_m_s,
        } = *case;
        let init = CartesianState::new(0.0, r0, v0);
        let r1 = DP54
            .propagate(init, -dt, &dynamics, &ctx, &opts)
            .expect(name)
            .final_state
            .position_array();
        let r3 = DP54
            .propagate(init, dt, &dynamics, &ctx, &opts)
            .expect(name)
            .final_state
            .position_array();
        let true_pos = [r1, r0, r3];
        let ts = [-dt, 0.0, dt];

        let mut sites = [[0.0; 3]; 3];
        let mut decl = [0.0; 3];
        let mut rtasc = [0.0; 3];
        for i in 0..3 {
            let phi = phi0 + we * ts[i];
            sites[i] = [rxy * libm::cos(phi), rxy * libm::sin(phi), rz];
            let rho = [
                true_pos[i][0] - sites[i][0],
                true_pos[i][1] - sites[i][1],
                true_pos[i][2] - sites[i][2],
            ];
            let rm = norm3(rho);
            decl[i] = libm::asin(rho[2] / rm);
            rtasc[i] = libm::atan2(rho[1], rho[0]);
        }

        let jd = [2_451_545.0; 3];
        let jdf = [-dt / SECONDS_PER_DAY, 0.0, dt / SECONDS_PER_DAY];
        let (r2, v2) = gauss_angles(&decl, &rtasc, &jd, &jdf, &sites).expect(name);

        let r_err_km = norm3([r2[0] - r0[0], r2[1] - r0[1], r2[2] - r0[2]]);
        let v_err_m_s = norm3([v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]]) * 1_000.0;
        assert!(
            r_err_km <= max_r_err_km,
            "{name}: r2 err {r_err_km:.4} km > bound {max_r_err_km:.4} km"
        );
        assert!(
            v_err_m_s <= max_v_err_m_s,
            "{name}: v2 err {v_err_m_s:.4} m/s > bound {max_v_err_m_s:.4} m/s"
        );
    }
}

#[test]
fn lambert_near_collinear_threshold_and_plane_preservation() {
    // Directions closer than 1e-15 rad (including 1-ULP offsets and tiny
    // transverse offsets) count as the same direction and return
    // DegenerateGeometry rather than corrupted or NaN velocities.
    let same_dir_cases = [
        (
            "tiny_offset_1e-158_short",
            [7_000.0, 0.0, 0.0],
            [7_000.0, 1.0e-158, 0.0],
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            0,
            1_000.0,
        ),
        (
            "tiny_offset_1e-158_long",
            [7_000.0, 0.0, 0.0],
            [7_000.0, 1.0e-158, 0.0],
            DirectionOfMotion::Long,
            DirectionOfEnergy::Low,
            0,
            1_000.0,
        ),
        (
            "tiny_offset_1e-158_swapped",
            [7_000.0, 1.0e-158, 0.0],
            [7_000.0, 0.0, 0.0],
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            0,
            1_000.0,
        ),
        (
            "tiny_offset_1e-157_short",
            [7_000.0, 0.0, 0.0],
            [7_000.0, 1.0e-157, 0.0],
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            0,
            1_000.0,
        ),
        (
            "tiny_offset_1e-160_short",
            [7_000.0, 0.0, 0.0],
            [7_000.0, 1.0e-160, 0.0],
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            0,
            1_000.0,
        ),
        (
            "tiny_offset_1e-160_nrev1_low",
            [7_000.0, 0.0, 0.0],
            [7_000.0, 1.0e-160, 0.0],
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            1,
            20_000.0,
        ),
        (
            "tiny_offset_1e-160_nrev1_high",
            [7_000.0, 0.0, 0.0],
            [7_000.0, 1.0e-160, 0.0],
            DirectionOfMotion::Short,
            DirectionOfEnergy::High,
            1,
            20_000.0,
        ),
        (
            "tiny_offset_unit_1e-162",
            [1.0, 0.0, 0.0],
            [1.0, 1.0e-162, 0.0],
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            0,
            1.0,
        ),
        (
            "one_ulp_5000_6000_long",
            [5_000.0, 6_000.0, 0.0],
            [5_000.0_f64.next_up(), 6_000.0_f64.next_up(), 0.0],
            DirectionOfMotion::Long,
            DirectionOfEnergy::Low,
            0,
            3_000.0,
        ),
        (
            "one_ulp_2048_4097_long",
            [2_048.0, 4_097.0, 0.0],
            [2_048.0_f64.next_down(), 4_097.0, 0.0],
            DirectionOfMotion::Long,
            DirectionOfEnergy::Low,
            0,
            3_000.0,
        ),
        (
            "sub_1e-15_rad_3d_long",
            [4_000.0, -5_000.0, 3_000.0],
            [4_000.0 + 1.0e-12, -5_000.0 - 2.0e-12, 3_000.0 + 3.0e-12],
            DirectionOfMotion::Long,
            DirectionOfEnergy::Low,
            0,
            3_000.0,
        ),
    ];
    for (name, r1, r2, dm, de, nrev, dt) in same_dir_cases {
        assert_eq!(
            battin(&r1, &r2, &[0.0; 3], dm, de, nrev, dt),
            Err(LambertError::DegenerateGeometry),
            "{name}: expected DegenerateGeometry"
        );
    }

    // Opposite directions closer than 1e-15 rad use v1 for the transfer plane,
    // refusing zero or near-collinear v1 with DegenerateGeometry.
    assert_eq!(
        battin(
            &[7_000.0, 0.0, 0.0],
            &[-7_000.0, 1.0e-13, 0.0],
            &[0.0; 3],
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            0,
            2_914.0,
        ),
        Err(LambertError::DegenerateGeometry)
    );
    assert_eq!(
        battin(
            &[7_000.0, 0.0, 0.0],
            &[-7_000.0, 0.0, 0.0],
            &[7.5, 1.0e-16, 0.0],
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            0,
            2_914.0,
        ),
        Err(LambertError::DegenerateGeometry)
    );
    let (v1_pi_exact, v2_pi_exact) = battin(
        &[7_000.0, 0.0, 0.0],
        &[-7_000.0, 0.0, 0.0],
        &[0.0, 7.5, 0.0],
        DirectionOfMotion::Short,
        DirectionOfEnergy::Low,
        0,
        2_914.0,
    )
    .expect("exact 180 deg");
    let (v1_pi_near, v2_pi_near) = battin(
        &[7_000.0, 0.0, 0.0],
        &[-7_000.0, 1.0e-13, 0.0],
        &[0.0, 7.5, 0.0],
        DirectionOfMotion::Short,
        DirectionOfEnergy::Low,
        0,
        2_914.0,
    )
    .expect("near 180 deg (< 1e-15 rad) with v1 plane");
    exact_bits("near_180_treated_as_pi_v1", "v1", &v1_pi_near, &v1_pi_exact);
    exact_bits("near_180_treated_as_pi_v2", "v2", &v2_pi_near, &v2_pi_exact);

    // Distinct directions just above 1e-15 rad keep their exact plane and velocity.
    let (v1_s, v2_s) = battin(
        &[7_000.0, 0.0, 0.0],
        &[7_000.0, 2.0e-11, 0.0],
        &[0.0; 3],
        DirectionOfMotion::Short,
        DirectionOfEnergy::Low,
        0,
        1_000.0,
    )
    .expect("2.86e-15 rad short");
    assert_vec3_rel(
        "near_collinear_2e-15_short_v1",
        "v1",
        v1_s,
        [3.494_516_066_621_584, 1.163_9e-14, 0.0],
        1.0e-11,
    );
    assert!(v2_s.iter().all(|x| x.is_finite()));
}

#[test]
fn lambert_in_range_corners_and_component_flushing() {
    // Radius ratio 1e9 (short and long)
    let (v1_r, v2_r) = battin(
        &[1.0, 0.0, 0.0],
        &[0.0, 1.0e9, 0.0],
        &[0.0; 3],
        DirectionOfMotion::Short,
        DirectionOfEnergy::Low,
        0,
        1.0e6,
    )
    .expect("lambert ratio 1e9 short");
    assert!(v1_r.iter().all(|x| x.is_finite()));
    assert!(v2_r.iter().all(|x| x.is_finite()));

    // Fast hyperbolic corner inside [1e-9, 1e15]: r = 1e15 km, dt = 1e-9 s => v ≈ (r2 - r1) / dt
    let (v1_f, v2_f) = battin(
        &[1.0e15, 0.0, 0.0],
        &[0.0, 1.0e15, 0.0],
        &[0.0; 3],
        DirectionOfMotion::Short,
        DirectionOfEnergy::Low,
        0,
        1.0e-9,
    )
    .expect("lambert corner r=1e15 dt=1e-9");
    assert_vec3_rel(
        "corner_fast_hyper_v1",
        "short",
        v1_f,
        [-1.0e24, 1.0e24, 0.0],
        1.0e-12,
    );
    assert_vec3_rel(
        "corner_fast_hyper_v2",
        "short",
        v2_f,
        [-1.0e24, 1.0e24, 0.0],
        1.0e-12,
    );

    // Deep elliptic corner inside [1e-9, 1e15]: r = 1e-9 km, dt = 1e15 s
    let (v1_d, v2_d) = battin(
        &[1.0e-9, 0.0, 0.0],
        &[0.0, 1.0e-9, 0.0],
        &[0.0; 3],
        DirectionOfMotion::Short,
        DirectionOfEnergy::Low,
        0,
        1.0e15,
    )
    .expect("lambert corner r=1e-9 dt=1e15");
    assert!(v1_d.iter().all(|x| x.is_finite()));
    assert!(v2_d.iter().all(|x| x.is_finite()));

    // Nonzero vector components smaller than 1e-20 of vector length are treated as zero.
    let (v1_z, v2_z) = battin(
        &[7_000.0, 0.0, 0.0],
        &[0.0, 7_000.0, 0.0],
        &[0.0; 3],
        DirectionOfMotion::Short,
        DirectionOfEnergy::Low,
        0,
        1_457.097,
    )
    .expect("exact equatorial");
    let (v1_tiny, v2_tiny) = battin(
        &[7_000.0, 0.0, 1.0e-18],
        &[1.0e-18, 7_000.0, -1.0e-22],
        &[0.0; 3],
        DirectionOfMotion::Short,
        DirectionOfEnergy::Low,
        0,
        1_457.097,
    )
    .expect("sub-1e-20 components flushed to zero");
    exact_bits("flush_tiny_lambert_v1", "v1", &v1_tiny, &v1_z);
    exact_bits("flush_tiny_lambert_v2", "v2", &v2_tiny, &v2_z);
}

#[test]
fn hgibbs_in_range_corners_and_four_degree_coplanarity() {
    // Large boundary corner (r ~ 0.99e15 km, dt ~ 4e14 s)
    let r1_big = [0.99e15, 0.0, 0.0];
    let r2_big = [0.99 * 0.999e15, 0.99 * 0.0447e15, 0.0];
    let r3_big = [0.99 * 0.996e15, 0.99 * 0.0894e15, 0.0];
    let dt_big = 4.0e14;
    let (v_big, _, _, _) = hgibbs(
        &r1_big,
        &r2_big,
        &r3_big,
        0.0,
        dt_big / SECONDS_PER_DAY,
        2.0 * dt_big / SECONDS_PER_DAY,
    )
    .expect("hgibbs 1e15 boundary");
    let r1_big_n = norm3(r1_big);
    let r3_big_n = norm3(r3_big);
    let exp_big = std::array::from_fn(|i| {
        (r3_big[i] - r1_big[i]) / (2.0 * dt_big)
            + (EGM96_MU_KM3_S2 * dt_big / 12.0)
                * (r3_big[i] / (r3_big_n * r3_big_n * r3_big_n)
                    - r1_big[i] / (r1_big_n * r1_big_n * r1_big_n))
    });
    assert_vec3_rel("hgibbs_1e15", "v2", v_big, exp_big, 1.0e-12);

    // Small boundary corner (r ~ 1.01e-9 km, dt ~ 1.01e-9 s)
    let (v_small, _, _, _) = hgibbs(
        &[1.01e-9, 0.0, 0.0],
        &[1.01 * 0.999e-9, 1.01 * 0.0447e-9, 0.0],
        &[1.01 * 0.996e-9, 1.01 * 0.0894e-9, 0.0],
        0.0,
        1.01e-9 / SECONDS_PER_DAY,
        2.02e-9 / SECONDS_PER_DAY,
    )
    .expect("hgibbs 1e-9 boundary");
    assert!(v_small.iter().all(|x| x.is_finite()));

    // Coplanarity tolerance is 5 degrees: 4 deg succeeds, 5.1 deg fails.
    let r2 = [7_000.0, 0.0, 0.0];
    let r3 = [7_000.0 * libm::cos(0.01), 7_000.0 * libm::sin(0.01), 0.0];
    let c4 = 4.0_f64.to_radians();
    let r1_4 = [
        7_000.0 * libm::cos(-0.01) * libm::cos(c4),
        7_000.0 * libm::sin(-0.01) * libm::cos(c4),
        7_000.0 * libm::sin(c4),
    ];
    let (v_4deg, _, _, copa_4) = hgibbs(
        &r1_4,
        &r2,
        &r3,
        0.0,
        10.0 / SECONDS_PER_DAY,
        20.0 / SECONDS_PER_DAY,
    )
    .expect("4 deg out-of-plane hgibbs must succeed");
    assert!(v_4deg.iter().all(|x| x.is_finite()));
    assert!((copa_4.to_degrees() - 4.0).abs() < 1.0e-12);

    let c51 = 5.1_f64.to_radians();
    let r1_51 = [
        7_000.0 * libm::cos(-0.01) * libm::cos(c51),
        7_000.0 * libm::sin(-0.01) * libm::cos(c51),
        7_000.0 * libm::sin(c51),
    ];
    assert_eq!(
        hgibbs(
            &r1_51,
            &r2,
            &r3,
            0.0,
            10.0 / SECONDS_PER_DAY,
            20.0 / SECONDS_PER_DAY,
        ),
        Err(IodError::NotCoplanar)
    );
}

#[test]
fn gibbs_in_range_large_radius_ratios_and_cancelling_d() {
    // Valid conic with ratio ~3.6e8 where r2 - r3 is parallel to r1:
    // double-double D = (p1 - p0) x (p2 - p0) avoids cross-product cancellation.
    let (v_par, _, _, _) = gibbs(&[3.0e8, 7.0e8, 0.0], &[1.3, 1.7, 0.0], &[4.3, 8.7, 0.0])
        .expect("gibbs ratio ~3.6e8 parallel diff");
    assert!(v_par.iter().all(|x| x.is_finite()));

    // Inside-range impossible conics (D · N < 0) with heavy cross-product
    // cancellation (large-ratio and comparable-scale near-straight-line triplets):
    // must return OrbitNotPossible, never fabricated finite velocities.
    assert_eq!(
        gibbs(
            &[3.0e8, 7.0e8, 0.0],
            &[-1.3, -1.7, 0.0],
            &[-4.3, -8.7 + 1.5e-8, 0.0],
        ),
        Err(IodError::OrbitNotPossible)
    );
    assert_eq!(
        gibbs(
            &[3.0e5, 7.0e5, 0.0],
            &[-1.3, -1.7, 0.0],
            &[-4.3, -8.7 + 1.5e-5, 0.0],
        ),
        Err(IodError::OrbitNotPossible)
    );
    // Comparable-scale concave near-straight-line impossible conics (exact D · N < 0):
    assert_eq!(
        gibbs(
            &[440.597_538_918_770_4, 1_343.828_042_830_898_3, 0.0],
            &[892.212_790_874_834_4, 451.615_251_956_063_9, 0.0],
            &[1_343.828_042_830_898_3, -440.597_538_918_770_4, 0.0],
        ),
        Err(IodError::OrbitNotPossible)
    );
    assert_eq!(
        gibbs(
            &[565.107_438_742_757_5, 1_296.400_240_156_411_2, 0.0],
            &[930.753_839_449_584_3, 365.646_400_706_826_8, 0.0],
            &[1_296.400_240_156_411_2, -565.107_438_742_757_5, 0.0],
        ),
        Err(IodError::OrbitNotPossible)
    );
    assert_eq!(
        gibbs(
            &[-1_028.333_731_594_460_7, 970.839_706_885_236_4, 0.0],
            &[-28.747_012_354_612_114, 999.586_719_239_848_5, 0.0],
            &[970.839_706_885_236_4, 1_028.333_731_594_460_7, 0.0],
        ),
        Err(IodError::OrbitNotPossible)
    );
    // Near-same-ray (2.2e-15 rad) impossible conic where N cancels ~14 digits with D · N < 0:
    assert_eq!(
        gibbs(
            &[7_000.0, 0.0, 0.0],
            &[9_100.0, -2.0e-11, 0.0],
            &[-3_000.0, 7_000.0, 0.0],
        ),
        Err(IodError::OrbitNotPossible)
    );
    // Boundary-scale (~2e-9 km and ~8e14 km) concave near-straight-line impossible conics
    // using exact power-of-two scaling to preserve the exact D · N < 0 concavity:
    for scale in [1.0 / ((1_u64 << 39) as f64), (1_u64 << 39) as f64] {
        assert_eq!(
            gibbs(
                &[
                    440.597_538_918_770_4 * scale,
                    1_343.828_042_830_898_3 * scale,
                    0.0,
                ],
                &[
                    892.212_790_874_834_4 * scale,
                    451.615_251_956_063_9 * scale,
                    0.0,
                ],
                &[
                    1_343.828_042_830_898_3 * scale,
                    -440.597_538_918_770_4 * scale,
                    0.0,
                ],
            ),
            Err(IodError::OrbitNotPossible),
            "concave impossible conic at scale {scale:e}"
        );
    }

    // Nonzero components smaller than 1e-20 of vector length are flushed to zero.
    let (v_exact, t12_e, t23_e, c_e) = gibbs(
        &[7_000.0, 0.0, 0.0],
        &[0.0, 7_000.0, 0.0],
        &[-7_000.0, 0.0, 0.0],
    )
    .expect("exact circular");
    let (v_flushed, t12_f, t23_f, c_f) = gibbs(
        &[7_000.0, 1.0e-18, -1.0e-22],
        &[1.0e-18, 7_000.0, 0.0],
        &[-7_000.0, 0.0, 1.0e-19],
    )
    .expect("sub-1e-20 components flushed to zero");
    exact_bits("flush_tiny_gibbs_v2", "v2", &v_flushed, &v_exact);
    exact_bits(
        "flush_tiny_gibbs_angles",
        "angles",
        &[t12_f, t23_f, c_f],
        &[t12_e, t23_e, c_e],
    );
}

#[test]
fn gauss_angles_sub_km_and_in_range_corners() {
    let decl = [0.1, 0.25, 0.42];
    let rtasc = [0.05, 0.35, 0.70];
    let jd = [2_451_545.0; 3];

    // Sub-km scale (0.01 km): must solve polynomial root r2 ~ 0.014628 km,
    // not return the unscaled Laguerre initial guess 5 * r_obs2 = 0.05 km.
    let (r2_sub, v2_sub) = gauss_angles(
        &decl,
        &rtasc,
        &jd,
        &[-1.0e-6 / SECONDS_PER_DAY, 0.0, 1.0e-6 / SECONDS_PER_DAY],
        &[
            [0.01, 0.0, 0.0],
            [0.0099, 0.0014, 0.0],
            [0.0096, 0.0028, 0.0],
        ],
    )
    .expect("gauss sub-km 0.01");
    assert!(
        (norm3(r2_sub) - 0.014_627_888_9).abs() < 1.0e-8,
        "r2_sub={r2_sub:?} norm={}",
        norm3(r2_sub)
    );
    assert!(r2_sub[2] > 0.0, "r2_sub z sign wrong: {r2_sub:?}");
    assert!(v2_sub.iter().all(|x| x.is_finite()));

    // In-range [1e-9, 1e15] km and [1e-9, 1e15] s corners
    for &(scale, dt) in &[
        (1.01e-9, 1.01e-9),
        (1.0e15, 4.0e14),
        (1.0e15, 1.01e-9),
        (1.01e-9, 4.0e14),
    ] {
        let sites = [
            [scale, 0.0, 0.0],
            [0.99 * scale, 0.14 * scale, 0.0],
            [0.96 * scale, 0.28 * scale, 0.0],
        ];
        let (r2, v2) = gauss_angles(
            &decl,
            &rtasc,
            &[0.0; 3],
            &[-dt / SECONDS_PER_DAY, 0.0, dt / SECONDS_PER_DAY],
            &sites,
        )
        .unwrap_or_else(|e| panic!("gauss corner scale={scale:e} dt={dt:e}: {e:?}"));
        assert!(r2.iter().all(|x| x.is_finite()));
        assert!(v2.iter().all(|x| x.is_finite()));
    }

    // Zero middle observer site (r_obs2 = 0) with valid outer sites succeeds.
    let (r2_zmid, v2_zmid) = gauss_angles(
        &decl,
        &rtasc,
        &jd,
        &[-100.0 / SECONDS_PER_DAY, 0.0, 100.0 / SECONDS_PER_DAY],
        &[[6_378.0, 0.0, 0.0], [0.0, 0.0, 0.0], [6_350.0, 600.0, 0.0]],
    )
    .expect("gauss zero middle site");
    assert!(r2_zmid.iter().all(|x| x.is_finite()));
    assert!(v2_zmid.iter().all(|x| x.is_finite()));

    // Nonzero angles < 1e-20 rad and site components < 1e-20 * |site| are treated as zero.
    let sites_exact = [
        [6_378.0, 0.0, 0.0],
        [6_370.0, 300.0, 0.0],
        [6_350.0, 600.0, 0.0],
    ];
    let sites_tiny = [
        [6_378.0, 1.0e-18, -1.0e-22],
        [6_370.0, 300.0, 1.0e-19],
        [6_350.0, 600.0, -1.0e-20],
    ];
    let (r2_e, v2_e) = gauss_angles(
        &[0.0, 0.25, 0.42],
        &[0.0, 0.35, 0.70],
        &jd,
        &[-100.0 / SECONDS_PER_DAY, 0.0, 100.0 / SECONDS_PER_DAY],
        &sites_exact,
    )
    .expect("gauss exact zero angle/component");
    let (r2_f, v2_f) = gauss_angles(
        &[1.0e-22, 0.25, 0.42],
        &[-1.0e-25, 0.35, 0.70],
        &jd,
        &[-100.0 / SECONDS_PER_DAY, 0.0, 100.0 / SECONDS_PER_DAY],
        &sites_tiny,
    )
    .expect("gauss tiny angle/component flushed");
    exact_bits("flush_tiny_gauss_r2", "r2", &r2_f, &r2_e);
    exact_bits("flush_tiny_gauss_v2", "v2", &v2_f, &v2_e);
}

#[test]
fn gauss_angles_permuted_and_reversed_epoch_orders() {
    let force = TwoBodyGravity {
        mu: EGM96_MU_KM3_S2,
    };
    let dynamics = OrbitalDynamics {
        force_model: &force,
    };
    let ctx = PropagationContext::default();
    let mut opts = IntegratorOptions::default();
    opts.abs_tol = 1.0e-13;
    opts.rel_tol = 1.0e-13;
    opts.initial_step = 0.5;
    opts.min_step = 1.0e-15;

    let r0 = [6_400.0, 1_500.0, 3_500.0];
    let v0 = [-2.5, 6.8, 1.9];
    let init = CartesianState::new(0.0, r0, v0);
    let we = 7.292_115e-5_f64;

    // All six chronological orderings around middle epoch t2 = 0 (forward,
    // reversed, both odd permutations, both even permutations, and reversed
    // short arc).
    let orderings: &[(&str, [f64; 3], f64, f64)] = &[
        ("forward_30s", [-30.0, 0.0, 30.0], 0.5, 0.6),
        ("reversed_30s", [30.0, 0.0, -30.0], 0.5, 0.6),
        ("odd_t1_t3_t2", [-60.0, 0.0, -30.0], 2.0, 3.0),
        ("odd_t2_t1_t3", [30.0, 0.0, 60.0], 2.0, 3.0),
        ("even_t2_t3_t1", [60.0, 0.0, 30.0], 2.0, 3.0),
        ("even_t3_t1_t2", [-30.0, 0.0, -60.0], 2.0, 3.0),
        ("reversed_short_1s", [1.0, 0.0, -1.0], 0.01, 0.02),
    ];

    for &(name, ts, max_r_err_km, max_v_err_m_s) in orderings {
        let mut sites = [[0.0; 3]; 3];
        let mut decl = [0.0; 3];
        let mut rtasc = [0.0; 3];
        for i in 0..3 {
            let pos = if ts[i] == 0.0 {
                r0
            } else {
                DP54.propagate(init, ts[i], &dynamics, &ctx, &opts)
                    .expect(name)
                    .final_state
                    .position_array()
            };
            let phi = we * ts[i];
            sites[i] = [5_500.0 * libm::cos(phi), 5_500.0 * libm::sin(phi), 3_200.0];
            let rho = [
                pos[0] - sites[i][0],
                pos[1] - sites[i][1],
                pos[2] - sites[i][2],
            ];
            let rm = norm3(rho);
            decl[i] = libm::asin(rho[2] / rm);
            rtasc[i] = libm::atan2(rho[1], rho[0]);
        }

        let jd = [2_451_545.0; 3];
        let jdf = [
            ts[0] / SECONDS_PER_DAY,
            ts[1] / SECONDS_PER_DAY,
            ts[2] / SECONDS_PER_DAY,
        ];
        let (r2, v2) = gauss_angles(&decl, &rtasc, &jd, &jdf, &sites).expect(name);
        let r_err_km = norm3([r2[0] - r0[0], r2[1] - r0[1], r2[2] - r0[2]]);
        let v_err_m_s = norm3([v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]]) * 1_000.0;
        assert!(
            r_err_km <= max_r_err_km,
            "{name}: r2 err {r_err_km:.4} km > {max_r_err_km:.4} km"
        );
        assert!(
            v_err_m_s <= max_v_err_m_s,
            "{name}: v2 err {v_err_m_s:.4} m/s > {max_v_err_m_s:.4} m/s (got v2={v2:?})"
        );
    }
}

#[test]
fn iod_and_lambert_reject_inputs_outside_documented_range() {
    // --- gibbs outside [1e-9, 1e15] km or length ratio > 1e9 ---
    assert_eq!(
        gibbs(
            &[5.0e-10, 0.0, 0.0],
            &[0.0, 5.0e-10, 0.0],
            &[-5.0e-10, 0.0, 0.0],
        ),
        Err(IodError::ZeroVector)
    );
    assert_eq!(
        gibbs(
            &[2.0e15, 0.0, 0.0],
            &[0.0, 2.0e15, 0.0],
            &[-2.0e15, 0.0, 0.0],
        ),
        Err(IodError::OrbitNotPossible)
    );
    assert_eq!(
        gibbs(&[2.0e9, 0.0, 0.0], &[0.0, 1.0, 0.0], &[-1.0, 0.0, 0.0]),
        Err(IodError::OrbitNotPossible)
    );
    // Large radius ratios > 1e9 (impossible and valid conics alike) refused at entry.
    assert_eq!(
        gibbs(
            &[3.0e20, 7.0e20, 0.0],
            &[-1.3, -1.7, 0.0],
            &[-4.3, -8.7, 0.0]
        ),
        Err(IodError::OrbitNotPossible)
    );
    assert_eq!(
        gibbs(
            &[3.0e17, 7.0e17, 0.0],
            &[-1.3, -1.7, 0.0],
            &[-4.3, -8.7, 0.0]
        ),
        Err(IodError::OrbitNotPossible)
    );
    assert_eq!(
        gibbs(&[3.0e20, 7.0e20, 0.0], &[1.3, 1.7, 0.0], &[4.3, 8.7, 0.0]),
        Err(IodError::OrbitNotPossible)
    );

    // --- hgibbs outside [1e-9, 1e15] km, length ratio > 1e9, |dt| outside [1e-9, 1e15] s, or time ratio > 1e9 ---
    assert_eq!(
        hgibbs(
            &[1.0e307, 0.0, 0.0],
            &[0.999e307, 0.0447e307, 0.0],
            &[0.996e307, 0.0894e307, 0.0],
            -1.0e308,
            0.0,
            1.0e308,
        ),
        Err(IodError::NonFiniteValue)
    );
    assert_eq!(
        hgibbs(
            &[7_000.0, 0.0, 0.0],
            &[6_999.0, 100.0, 0.0],
            &[6_996.0, 200.0, 0.0],
            0.0,
            2.0e15 / SECONDS_PER_DAY,
            4.0e15 / SECONDS_PER_DAY,
        ),
        Err(IodError::InvalidTimeGeometry)
    );
    assert_eq!(
        hgibbs(
            &[7_000.0, 0.0, 0.0],
            &[6_999.0, 100.0, 0.0],
            &[6_996.0, 200.0, 0.0],
            0.0,
            5.0e-10 / SECONDS_PER_DAY,
            1.0e-9 / SECONDS_PER_DAY,
        ),
        Err(IodError::InvalidTimeGeometry)
    );
    // Time-difference ratio > 1e9
    assert_eq!(
        hgibbs(
            &[7_000.0, 0.0, 0.0],
            &[6_999.0, 100.0, 0.0],
            &[6_996.0, 200.0, 0.0],
            0.0,
            1.0 / SECONDS_PER_DAY,
            2.0e9 / SECONDS_PER_DAY,
        ),
        Err(IodError::InvalidTimeGeometry)
    );
    assert_eq!(
        hgibbs(
            &[5.0e-10, 0.0, 0.0],
            &[0.999 * 5.0e-10, 0.0447 * 5.0e-10, 0.0],
            &[0.996 * 5.0e-10, 0.0894 * 5.0e-10, 0.0],
            0.0,
            1.0 / SECONDS_PER_DAY,
            2.0 / SECONDS_PER_DAY,
        ),
        Err(IodError::ZeroVector)
    );

    // --- gauss_angles outside range ---
    let decl = [0.1, 0.25, 0.42];
    let rtasc = [0.05, 0.35, 0.70];
    let jd = [2_451_545.0; 3];
    let sites_6378 = [
        [6_378.0, 0.0, 0.0],
        [6_378.0 * 0.99, 6_378.0 * 0.14, 0.0],
        [6_378.0 * 0.96, 6_378.0 * 0.28, 0.0],
    ];
    // Sub-1e-9 sites (including subnormal)
    assert_eq!(
        gauss_angles(
            &[0.5, -0.4, 0.9],
            &[0.3, 1.8, 3.5],
            &[0.0; 3],
            &[-1.0e-300 / SECONDS_PER_DAY, 0.0, 1.0e-300 / SECONDS_PER_DAY],
            &[
                [5.0e-324, 0.0, 0.0],
                [0.0, 5.0e-324, 0.0],
                [0.0, 0.0, 5.0e-324]
            ],
        ),
        Err(IodError::ZeroVector)
    );
    assert_eq!(
        gauss_angles(
            &decl,
            &rtasc,
            &jd,
            &[-100.0 / SECONDS_PER_DAY, 0.0, 100.0 / SECONDS_PER_DAY],
            &[
                [5.0e-10, 0.0, 0.0],
                [5.0e-10 * 0.99, 5.0e-10 * 0.14, 0.0],
                [5.0e-10 * 0.96, 5.0e-10 * 0.28, 0.0],
            ],
        ),
        Err(IodError::ZeroVector)
    );
    // Sites > 1e15 km (including near-overflow)
    let big_s = 2.0e15;
    assert_eq!(
        gauss_angles(
            &decl,
            &rtasc,
            &jd,
            &[-100.0 / SECONDS_PER_DAY, 0.0, 100.0 / SECONDS_PER_DAY],
            &[
                [big_s, 0.0, 0.0],
                [0.99 * big_s, 0.14 * big_s, 0.0],
                [0.96 * big_s, 0.28 * big_s, 0.0],
            ],
        ),
        Err(IodError::OrbitNotPossible)
    );
    // Overflowing JD difference
    let huge_s = 1.0e305;
    assert_eq!(
        gauss_angles(
            &decl,
            &rtasc,
            &[-1.0e304, 0.0, 1.0e304],
            &[0.0; 3],
            &[
                [huge_s, 0.0, 0.0],
                [0.99 * huge_s, 0.14 * huge_s, 0.0],
                [0.96 * huge_s, 0.28 * huge_s, 0.0],
            ],
        ),
        Err(IodError::NonFiniteValue)
    );
    // Out-of-range angle > 1e9 rad
    assert_eq!(
        gauss_angles(
            &[1.1e9, 0.25, 0.42],
            &rtasc,
            &jd,
            &[-100.0 / SECONDS_PER_DAY, 0.0, 100.0 / SECONDS_PER_DAY],
            &sites_6378,
        ),
        Err(IodError::OrbitNotPossible)
    );
    // Out-of-range time intervals (< 1e-9 s, > 1e15 s, or ratio > 1e9)
    for &(tau1, tau3, zero_site2) in &[
        (-5.0e-10, 5.0e-10, false),
        (-2.0e15, 2.0e15, false),
        (-0.01, 1.0e15, false),
        (-0.01, 1.0e15, true),
        (-1.0, 1.0e18, false),
        (-1.0e-10, 1.0e10, false),
        (-1.0e10, 1.0e-10, false),
        (-1.0e-5, 1.0e10, false),
    ] {
        let mut sites = sites_6378;
        if zero_site2 {
            sites[2] = [0.0; 3];
        }
        assert_eq!(
            gauss_angles(
                &decl,
                &rtasc,
                &[0.0; 3],
                &[tau1 / SECONDS_PER_DAY, 0.0, tau3 / SECONDS_PER_DAY],
                &sites,
            ),
            Err(IodError::InvalidTimeGeometry),
            "gauss out-of-range time tau1={tau1:e} tau3={tau3:e} zero_site2={zero_site2}"
        );
    }

    // --- lambert::battin outside range ---
    // Sub-1e-9 lengths (including subnormals)
    for (dm, de, nrev) in [
        (DirectionOfMotion::Short, DirectionOfEnergy::Low, 0),
        (DirectionOfMotion::Long, DirectionOfEnergy::Low, 0),
        (DirectionOfMotion::Short, DirectionOfEnergy::Low, 1),
        (DirectionOfMotion::Short, DirectionOfEnergy::High, 1),
    ] {
        assert_eq!(
            battin(
                &[5.0e-324, 0.0, 0.0],
                &[0.0, 2.0e-308, 0.0],
                &[0.0; 3],
                dm,
                de,
                nrev,
                1.0
            ),
            Err(LambertError::ZeroVector)
        );
    }
    assert_eq!(
        battin(
            &[5.0e-10, 0.0, 0.0],
            &[0.0, 5.0e-10, 0.0],
            &[0.0; 3],
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            0,
            1.0,
        ),
        Err(LambertError::ZeroVector)
    );
    // Length > 1e15, length ratio > 1e9, time outside [1e-9, 1e15], nonzero speed outside [1e-9, 1e9]
    assert_eq!(
        battin(
            &[2.0e15, 0.0, 0.0],
            &[0.0, 2.0e15, 0.0],
            &[0.0; 3],
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            0,
            1_000.0,
        ),
        Err(LambertError::DegenerateGeometry)
    );
    assert_eq!(
        battin(
            &[1.0, 0.0, 0.0],
            &[0.0, 2.0e9, 0.0],
            &[0.0; 3],
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            0,
            1_000.0,
        ),
        Err(LambertError::DegenerateGeometry)
    );
    assert_eq!(
        battin(
            &[7_000.0, 0.0, 0.0],
            &[0.0, 7_000.0, 0.0],
            &[0.0; 3],
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            0,
            5.0e-10,
        ),
        Err(LambertError::DegenerateGeometry)
    );
    assert_eq!(
        battin(
            &[7_000.0, 0.0, 0.0],
            &[0.0, 7_000.0, 0.0],
            &[0.0; 3],
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            0,
            2.0e15,
        ),
        Err(LambertError::DegenerateGeometry)
    );
    assert_eq!(
        battin(
            &[7_000.0, 0.0, 0.0],
            &[-7_000.0, 0.0, 0.0],
            &[0.0, 5.0e-10, 0.0],
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            0,
            2_914.0,
        ),
        Err(LambertError::DegenerateGeometry)
    );
    assert_eq!(
        battin(
            &[7_000.0, 0.0, 0.0],
            &[-7_000.0, 0.0, 0.0],
            &[0.0, 2.0e9, 0.0],
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            0,
            2_914.0,
        ),
        Err(LambertError::DegenerateGeometry)
    );
}

#[test]
fn gibbs_rejects_same_ray_collinear_and_accepts_antipodal() {
    // Same-ray collinear (r1, r2) with distinct radii (exact, rounded irrational
    // multiple, and sub-1e-15 rad offset): exact N = 0 or same direction -> OrbitNotPossible.
    assert_eq!(
        gibbs(
            &[7_000.0, 3_000.0, 1_000.0],
            &[7_000.0 * 1.3, 3_000.0 * 1.3, 1_000.0 * 1.3],
            &[-3_000.0, 7_000.0, 500.0],
        ),
        Err(IodError::OrbitNotPossible)
    );
    let pi = std::f64::consts::PI;
    assert_eq!(
        gibbs(
            &[7_000.0, 3_000.0, 1_000.0],
            &[7_000.0 * pi, 3_000.0 * pi, 1_000.0 * pi],
            &[-3_000.0, 7_000.0, 500.0],
        ),
        Err(IodError::OrbitNotPossible)
    );
    // Same-ray collinear (r3, r1) with distinct radii: exact N = 0.
    assert_eq!(
        gibbs(
            &[7_000.0, 3_000.0, 1_000.0],
            &[-3_000.0, 7_000.0, 500.0],
            &[7_000.0 * 1.3, 3_000.0 * 1.3, 1_000.0 * 1.3],
        ),
        Err(IodError::OrbitNotPossible)
    );
    // Antipodal (r3, r1) and antipodal (r1, r2) are valid circular conics.
    let v_circ = (EGM96_MU_KM3_S2 / 7_000.0).sqrt();
    let (v_antipodal_31, _, _, _) = gibbs(
        &[7_000.0, 0.0, 0.0],
        &[0.0, 7_000.0, 0.0],
        &[-7_000.0, 0.0, 0.0],
    )
    .expect("antipodal r3, r1 circular orbit");
    assert_vec3_rel(
        "antipodal_31",
        "v2",
        v_antipodal_31,
        [-v_circ, 0.0, 0.0],
        1.0e-14,
    );
    let (v_antipodal_12, _, _, _) = gibbs(
        &[7_000.0, 0.0, 0.0],
        &[-7_000.0, 0.0, 0.0],
        &[0.0, -7_000.0, 0.0],
    )
    .expect("antipodal r1, r2 circular orbit");
    assert_vec3_rel(
        "antipodal_12",
        "v2",
        v_antipodal_12,
        [0.0, -v_circ, 0.0],
        1.0e-14,
    );
}

#[test]
fn hgibbs_same_direction_threshold_and_copa_sign() {
    let r1 = [7_000.0, 0.0, 100.0];

    // Pairs closer than 1e-15 rad (including 1-ULP offsets) count as the same
    // direction and return CollinearVectors.
    for a_int in [4097, 4102, 4299, 7000] {
        let a = f64::from(a_int);
        let r2 = [a, a + 1.0, 0.0];
        let r3 = [a.next_up(), (a + 1.0).next_up(), 0.0];
        assert_eq!(
            hgibbs(&r1, &r2, &r3, 0.0, 1.0e-4, 2.0e-4),
            Err(IodError::CollinearVectors),
            "a={a_int}: sub-1e-15 rad pair must be CollinearVectors"
        );
    }

    // Distinct pairs just above 1e-15 rad keep exact copa sign and finite v2.
    let expected_copa = libm::asin(100.0_f64 / libm::hypot(7_000.0_f64, 100.0_f64));
    let (v_pos, _, _, copa_pos) = hgibbs(
        &r1,
        &[7_000.0, 7_001.0, 0.0],
        &[7_000.0, 7_001.0 + 3.0e-11, 0.0],
        0.0,
        1.0e-4,
        2.0e-4,
    )
    .expect("2.1e-15 rad pair with positive z23");
    assert!(v_pos.iter().all(|x| x.is_finite()));
    assert!((copa_pos - expected_copa).abs() < 1.0e-13);

    let (v_neg, _, _, copa_neg) = hgibbs(
        &r1,
        &[7_000.0, 7_001.0, 0.0],
        &[7_000.0, 7_001.0 - 3.0e-11, 0.0],
        0.0,
        1.0e-4,
        2.0e-4,
    )
    .expect("2.1e-15 rad pair with negative z23");
    assert!(v_neg.iter().all(|x| x.is_finite()));
    assert!((copa_neg + expected_copa).abs() < 1.0e-13);
}

#[test]
fn lambert_near_zero_x_near_collinear_accuracy() {
    struct NearZeroCase {
        name: &'static str,
        r1: [f64; 3],
        r2: [f64; 3],
        dm: DirectionOfMotion,
        nrev: i32,
        dt: f64,
        exp_v1: [f64; 3],
        tol: f64,
    }

    // Near-collinear elliptic transfers with |x| ~ 1e-8 (including 10-meter
    // LEO rendezvous, 1e15 km scale, Long branch near T = pi, and nrev = 1000).
    // Derived bounds:
    // - Short nrev = 0 transfers have small T and achieve <= 1e-12 relative error.
    // - Long nrev = 0 transfers near T = pi have binary64 sensitivity
    //   kappa * eps ~ (pi / (2 * sqrt(c/s))) * eps ~ 5e-9; bound 5e-8.
    // - nrev = 1000 transfers near T = 1000*pi have sensitivity ~ 5e-6; bound 1e-5.
    let cases = [
        NearZeroCase {
            name: "leo_2e-11_short_xm1e-8",
            r1: [7_000.0, 0.0, 0.0],
            r2: [7_000.0, 2.0e-11, 0.0],
            dm: DirectionOfMotion::Short,
            nrev: 0,
            dt: 8.445_815e-5,
            exp_v1: [3.435_209_783_497_263e-7, 2.368_036_714_041_217_8e-7, 0.0],
            tol: 1.0e-12,
        },
        NearZeroCase {
            name: "leo_2e-11_short_exact_xm1e-8",
            r1: [7_000.0, 0.0, 0.0],
            r2: [7_000.0, 2.0e-11, 0.0],
            dm: DirectionOfMotion::Short,
            nrev: 0,
            dt: 8.445_815_030_079_939e-5,
            exp_v1: [3.435_209_795_731_831_7e-7, 2.368_036_705_607_407_6e-7, 0.0],
            tol: 1.0e-12,
        },
        NearZeroCase {
            name: "leo_2e-11_long_xp1e-8",
            r1: [7_000.0, 0.0, 0.0],
            r2: [7_000.0, 2.0e-11, 0.0],
            dm: DirectionOfMotion::Long,
            nrev: 0,
            dt: 2_060.691_735_700_526,
            exp_v1: [-3.435_209_788_305_018e-7, -2.368_036_710_727_026_7e-7, 0.0],
            tol: 5.0e-8,
        },
        NearZeroCase {
            name: "leo_2e-11_long_xm5e-9",
            r1: [7_000.0, 0.0, 0.0],
            r2: [7_000.0, 2.0e-11, 0.0],
            dm: DirectionOfMotion::Long,
            nrev: 0,
            dt: 2.060_691_756_289_159e3,
            exp_v1: [
                -2.597_797_712_966_479_6e-7,
                -3.131_384_267_201_434_6e-7,
                0.0,
            ],
            tol: 5.0e-8,
        },
        NearZeroCase {
            name: "scale1e15_short_xm1e-8",
            r1: [1.0e15, 0.0, 0.0],
            r2: [1.0e15, 2.0, 0.0],
            dm: DirectionOfMotion::Short,
            nrev: 0,
            dt: 3.954_401e12,
            exp_v1: [7.881_129_922_340_199e-13, 5.057_656_014_147_281e-13, 0.0],
            tol: 1.0e-12,
        },
        NearZeroCase {
            name: "leo_10m_rendezvous",
            r1: [7_000.0, 0.0, 0.0],
            r2: [7_000.0, 0.01, 0.0],
            dm: DirectionOfMotion::Short,
            nrev: 0,
            dt: 1.568_007,
            exp_v1: [0.006_377_632_498_436_783, 0.006_377_525_586_293_066, 0.0],
            tol: 1.0e-12,
        },
        NearZeroCase {
            name: "nrev1000_xm7p12e-8_short",
            r1: [7_000.0, 0.0, 0.0],
            r2: [7_000.0, 2.0e-11, 0.0],
            dm: DirectionOfMotion::Short,
            nrev: 1_000,
            dt: 2.060_691_820_368_895_3e6,
            exp_v1: [8.549_732_657_137_776e-7, 9.514_569_886_537_698e-8, 0.0],
            tol: 1.0e-5,
        },
    ];

    for c in cases {
        let (v1, v2) = battin(
            &c.r1,
            &c.r2,
            &[0.0; 3],
            c.dm,
            DirectionOfEnergy::Low,
            c.nrev,
            c.dt,
        )
        .unwrap_or_else(|e| panic!("{}: {e:?}", c.name));
        assert_vec3_rel("near_zero_x", c.name, v1, c.exp_v1, c.tol);
        assert!(v2.iter().all(|x| x.is_finite()));
    }
}

#[test]
fn gauss_angles_large_scale_multi_root_and_spurious_root_recovery() {
    // Symmetric 3-root case where Laguerre leaves |im| ~ 1.93e-10 >= 1e-10 on the
    // largest real root 1.03956e7 km and would otherwise pick the middle root 3.1435e6 km.
    let (r2_sym, v2_sym) = gauss_angles(
        &[-0.85, 1.15, 0.99],
        &[0.95, -2.83, 1.86],
        &[0.0; 3],
        &[
            -22_000_000.0 / SECONDS_PER_DAY,
            0.0,
            22_000_000.0 / SECONDS_PER_DAY,
        ],
        &[
            [181_000.0, -427_000.0, -342_000.0],
            [-960_000.0, -529_000.0, 439_000.0],
            [-156_000.0, 694_000.0, -250_000.0],
        ],
    )
    .expect("sym_3root_1e7");
    assert_vec3_rel(
        "gauss_sym_3root_1e7",
        "r2",
        r2_sym,
        [
            3_395_803.140_312_212,
            873_936.581_734_731_1,
            -9_786_418.414_474_951,
        ],
        1.0e-12,
    );
    assert_vec3_rel(
        "gauss_sym_3root_1e7",
        "v2",
        v2_sym,
        [
            -0.081_590_497_665_130_38,
            -0.254_758_706_899_231_9,
            0.018_581_608_076_378_34,
        ],
        1.0e-11,
    );

    // Earth-radius sites with in-range asymmetric epochs (time ratio 9e8 < 1e9):
    // largest real root is 5.086259e13 km; Laguerre leaves |im| ~ 3.725e-9 >= 1e-10.
    let decl = [0.1, 0.25, 0.42];
    let rtasc = [0.05, 0.35, 0.70];
    let jdf_asym = [
        -9.0e8 / SECONDS_PER_DAY,
        0.0,
        -8.999_999_99e8 / SECONDS_PER_DAY,
    ];
    let (r2_asym, v2_asym) = gauss_angles(
        &decl,
        &rtasc,
        &[0.0; 3],
        &jdf_asym,
        &[
            [6_378.0, 0.0, 0.0],
            [6_378.0 * 0.99, 6_378.0 * 0.14, 0.0],
            [6_378.0 * 0.96, 6_378.0 * 0.28, 0.0],
        ],
    )
    .expect("asym_earth_5e13");
    assert_vec3_rel(
        "gauss_asym_earth_5e13",
        "r2",
        r2_asym,
        [
            46_293_599_194_205.46,
            16_898_482_832_731.822,
            12_583_606_480_373.969,
        ],
        1.0e-12,
    );
    assert_vec3_rel(
        "gauss_asym_earth_5e13",
        "v2",
        v2_asym,
        [
            35_099.570_453_659_624,
            32_606.461_787_925_622,
            19_185.622_642_558_403,
        ],
        1.0e-11,
    );

    // Same geometry at rseci = 1e10 km: unique positive real root is 7.97469e19 km,
    // where Laguerre previously returned a spurious non-root 3.775e7 km inconsistent
    // with |r2| by 15,600x.
    let (r2_single, v2_single) = gauss_angles(
        &decl,
        &rtasc,
        &[0.0; 3],
        &jdf_asym,
        &[
            [1.0e10, 0.0, 0.0],
            [1.0e10 * 0.99, 1.0e10 * 0.14, 0.0],
            [1.0e10 * 0.96, 1.0e10 * 0.28, 0.0],
        ],
    )
    .expect("asym_1e10_single_root_8e19");
    assert_vec3_rel(
        "gauss_asym_1e10_single_root_8e19",
        "r2",
        r2_single,
        [
            7.258_325_367_545_541_4e19,
            2.649_495_583_683_258_8e19,
            1.972_970_598_992_469_6e19,
        ],
        1.0e-12,
    );
    assert_vec3_rel(
        "gauss_asym_1e10_single_root_8e19",
        "v2",
        v2_single,
        [
            80_648_059_686.664_89,
            29_438_839_821.624_367,
            21_921_895_550.225_75,
        ],
        1.0e-11,
    );
}

#[test]
fn lambert_large_ratio_near_apoapsis_terminal_velocity() {
    // Large-ratio near-apoapsis transfers (ratio 1.2e5..5e5, x ~ -3.5e-8):
    // analytic radial/tangential velocity reconstruction avoids semi-major-axis
    // cancellation that previously produced 31.7%-84.1% v2 error.
    let cases = [
        (
            "ratio_1p5e5_ang0p001001",
            [7_000.0, 0.0, 0.0],
            [
                1.05e9 * libm::cos(0.001_001),
                1.05e9 * libm::sin(0.001_001),
                0.0,
            ],
            59_857_690_540.0,
            [-1.018_528_832_396_158e-9, 3.560_712_426_978_914e-8, 0.0],
        ),
        (
            "ratio_1p5e5_ang0p00101",
            [7_000.0, 0.0, 0.0],
            [
                1.05e9 * libm::cos(0.001_01),
                1.05e9 * libm::sin(0.001_01),
                0.0,
            ],
            59_857_690_540.0,
            [-1.019_171_672_508_337_2e-9, 3.592_726_789_300_557e-8, 0.0],
        ),
        (
            "ratio_1p5e5_ang0p00099",
            [7_000.0, 0.0, 0.0],
            [
                1.05e9 * libm::cos(0.000_99),
                1.05e9 * libm::sin(0.000_99),
                0.0,
            ],
            59_857_690_540.0,
            [-1.017_750_950_974_899_8e-9, 3.521_583_760_650_749e-8, 0.0],
        ),
        (
            "ratio_1p2e5_ang0p0012",
            [7_000.0, 0.0, 0.0],
            [8.4e8 * libm::cos(0.001_2), 8.4e8 * libm::sin(0.001_2), 0.0],
            42_830_657_500.0,
            [9.673_869_618_932_286e-9, 5.337_052_074_986_217_6e-8, 0.0],
        ),
        (
            "ratio_5e5_ang0p002",
            [1.0, 0.0, 0.0],
            [5.0e5 * libm::cos(0.002), 5.0e5 * libm::sin(0.002), 0.0],
            622_000.0,
            [1.395_746_272_860_064_3e-6, 1.788_518_690_420_065_6e-6, 0.0],
        ),
    ];

    for (name, r1, r2, dt, exp_v2) in cases {
        let (v1, v2) = battin(
            &r1,
            &r2,
            &[0.0; 3],
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            0,
            dt,
        )
        .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        assert!(v1.iter().all(|x| x.is_finite()), "{name}: non-finite v1");
        assert_vec3_rel("large_ratio_apoapsis", name, v2, exp_v2, 5.0e-10);
    }
}

#[test]
fn gauss_angles_zenith_cancellation_recovers_exact_position() {
    let half_pi = core::f64::consts::FRAC_PI_2;
    let jdf = [-1.0e-3 / SECONDS_PER_DAY, 0.0, 2.0e-3 / SECONDS_PER_DAY];

    // Zenith geometries where expanding -(d1^2 + 2 C d1 + |R2|^2) cancels to
    // -0.0 in binary64, previously causing NoPositiveRoot or 0.78%-260%
    // sign-inverted r2 errors.
    let (r2_1, v2_1) = gauss_angles(
        &[0.0, 0.0, half_pi],
        &[0.0, half_pi, 0.0],
        &[0.0; 3],
        &jdf,
        &[
            [1.0e10, 40.0, 1.0e9],
            [0.0, 1.0e10, 0.0],
            [1.0e9, -50.0, 1.0e10],
        ],
    )
    .expect("zenith_cancel_s1e10_h10");
    assert_vec3_rel(
        "zenith_s1e10_h10",
        "r2",
        r2_1,
        [-6.123_233_989_613_532e-7, 10.0, 0.0],
        1.0e-12,
    );
    assert!(v2_1.iter().all(|x| x.is_finite()));

    for &(name, s, h, exp_x) in &[
        ("axis_s1e10_h10", 1.0e10, 10.0, 9.999_999_326_175_78),
        ("axis_s1e12_h1000", 1.0e12, 1_000.0, 999.999_932_644_426),
        ("axis_s1e14_h1e5", 1.0e14, 1.0e5, 99_999.993_264_442_6),
    ] {
        let (r2, v2) = gauss_angles(
            &[0.0, 0.0, half_pi],
            &[half_pi, 0.0, 0.0],
            &[0.0; 3],
            &jdf,
            &[[4.0 * h, s, 0.1 * s], [s, 0.0, 0.0], [-5.0 * h, 0.1 * s, s]],
        )
        .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        assert_vec3_rel("zenith_axis", name, r2, [exp_x, 0.0, 0.0], 1.0e-11);
        assert!(v2.iter().all(|x| x.is_finite()));
    }

    for &(name, s, h, exp_r2) in &[
        (
            "s1e10_h1",
            1.0e10,
            1.0,
            [-6.123_233_995_124_443e-7, 1.0, 0.0],
        ),
        (
            "s1e8_h0p1",
            1.0e8,
            0.1,
            [-6.123_233_989_613_532e-9, 0.1, 0.0],
        ),
    ] {
        let (r2, v2) = gauss_angles(
            &[0.0, 0.0, half_pi],
            &[0.0, half_pi, 0.0],
            &[0.0; 3],
            &jdf,
            &[[s, 4.0 * h, 0.1 * s], [0.0, s, 0.0], [0.1 * s, -5.0 * h, s]],
        )
        .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        assert_vec3_rel("zenith_no_root_recovery", name, r2, exp_r2, 1.0e-12);
        assert!(v2.iter().all(|x| x.is_finite()));
    }

    // Nonzero d2 zenith cancellation (d2 = 4.444e-7): previously 0.7835% error.
    let (r2_nz, v2_nz) = gauss_angles(
        &[0.0, 0.0, half_pi],
        &[0.0, half_pi, 0.0],
        &[0.0; 3],
        &jdf,
        &[
            [1.0e10, 40.0, 1.0e9],
            [0.0, 1.0e10, 0.0],
            [1.0e9, -49.0, 1.0e10],
        ],
    )
    .expect("zenith_cancel_nonzero_d2");
    assert_vec3_rel(
        "zenith_nonzero_d2",
        "r2",
        r2_nz,
        [-6.123_233_989_409_326e-7, 10.333_493_884_585_451, 0.0],
        1.0e-12,
    );
    assert!(v2_nz.iter().all(|x| x.is_finite()));
}
