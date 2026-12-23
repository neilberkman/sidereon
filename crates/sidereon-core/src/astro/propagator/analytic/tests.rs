//! Unit tests for the analytic propagators that need no external oracle:
//! input validation, the domain limits, the element conversions, the
//! critical-inclination factor against its closed form, and the
//! mean/osculating round trips. The Orekit comparison is in
//! `tests/analytic_propagators_orekit.rs`.

use super::brouwer_lyddane::t2_series_for_tests;
use super::elements::{
    circular_mean_to_eccentric, elliptic_mean_to_eccentric, CircularElements, Equinoctial,
    KeplerianElements,
};
use super::fixed_point::{iterate, Arithmetic};
use super::*;
use crate::astro::math::vec3::norm3;
use crate::astro::state::CartesianState;

fn sso_state() -> CartesianState {
    let mean = KeplerianElements {
        a_km: 7078.137,
        e: 0.0012,
        i_rad: 98.19f64.to_radians(),
        arg_perigee_rad: 90f64.to_radians(),
        raan_rad: 30f64.to_radians(),
        mean_anomaly_rad: 10f64.to_radians(),
    };
    let (p, v) = mean.to_cartesian(MU_EARTH).unwrap();
    CartesianState::new(100.0, p, v)
}

fn gps_state() -> CartesianState {
    let mean = KeplerianElements {
        a_km: 26_559.7,
        e: 0.01,
        i_rad: 55f64.to_radians(),
        arg_perigee_rad: 30f64.to_radians(),
        raan_rad: 250f64.to_radians(),
        mean_anomaly_rad: 100f64.to_radians(),
    };
    let (p, v) = mean.to_cartesian(MU_EARTH).unwrap();
    CartesianState::new(0.0, p, v)
}

fn angle_diff(a: f64, b: f64) -> f64 {
    normalize_angle(a - b, 0.0).abs()
}

#[test]
fn rejects_non_finite_and_invalid_inputs() {
    let g = ZonalHarmonics::earth();
    let opts = MeanConversionOptions::ECKSTEIN_HECHLER_DEFAULT;
    let mut bad = sso_state();
    bad.position_km.x = f64::NAN;
    assert!(matches!(
        EcksteinHechlerPropagator::new(&bad, &g, opts),
        Err(AnalyticPropagationError::NonFinite {
            field: "position_km"
        })
    ));
    let mut bad = sso_state();
    bad.epoch_tdb_seconds = f64::INFINITY;
    assert!(matches!(
        BrouwerLyddanePropagator::new(&bad, &g, 0.0, opts),
        Err(AnalyticPropagationError::NonFinite {
            field: "epoch_tdb_seconds"
        })
    ));
    assert!(matches!(
        BrouwerLyddanePropagator::new(&gps_state(), &g, f64::NAN, opts),
        Err(AnalyticPropagationError::NonFinite { field: "m2_rad_s2" })
    ));
    let zero_mu = ZonalHarmonics {
        mu_km3_s2: 0.0,
        ..g
    };
    assert!(matches!(
        EcksteinHechlerPropagator::new(&sso_state(), &zero_mu, opts),
        Err(AnalyticPropagationError::InvalidParameter {
            field: "mu_km3_s2",
            ..
        })
    ));
    let no_j2 = ZonalHarmonics { c20: 0.0, ..g };
    assert!(matches!(
        BrouwerLyddanePropagator::new(&gps_state(), &no_j2, 0.0, opts),
        Err(AnalyticPropagationError::InvalidParameter { field: "c20", .. })
    ));
    let nan_c40 = ZonalHarmonics { c40: f64::NAN, ..g };
    assert!(matches!(
        brouwer_lyddane_mean_elements(&gps_state(), &nan_c40, opts),
        Err(AnalyticPropagationError::NonFinite { field: "c40" })
    ));
    for (tolerance, max_iterations, field) in [
        (0.0, 10, "tolerance"),
        (-1.0e-12, 10, "tolerance"),
        (1.0e-12, 0, "max_iterations"),
    ] {
        let result = eckstein_hechler_mean_elements(
            &sso_state(),
            &g,
            MeanConversionOptions::new(tolerance, max_iterations),
        );
        assert!(
            matches!(result, Err(AnalyticPropagationError::InvalidParameter { field: f, .. }) if f == field),
            "{result:?}"
        );
    }
    assert!(matches!(
        eckstein_hechler_mean_elements(&sso_state(), &g, MeanConversionOptions::new(f64::NAN, 10)),
        Err(AnalyticPropagationError::NonFinite { field: "tolerance" })
    ));
    let propagator = EcksteinHechlerPropagator::new(&sso_state(), &g, opts).unwrap();
    assert!(matches!(
        propagator.propagate(f64::NAN),
        Err(AnalyticPropagationError::NonFinite {
            field: "epoch_tdb_seconds"
        })
    ));
}

#[test]
fn rejects_open_and_degenerate_states() {
    let g = ZonalHarmonics::earth();
    let escape = CartesianState::new(0.0, [7000.0, 0.0, 0.0], [0.0, 11.0, 1.0]);
    assert!(matches!(
        eckstein_hechler_mean_elements(
            &escape,
            &g,
            MeanConversionOptions::ECKSTEIN_HECHLER_DEFAULT
        ),
        Err(AnalyticPropagationError::NotElliptic { .. })
    ));
    let radial = CartesianState::new(0.0, [7000.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
    assert!(matches!(
        brouwer_lyddane_mean_elements(&radial, &g, MeanConversionOptions::BROUWER_LYDDANE_DEFAULT),
        Err(AnalyticPropagationError::NotElliptic { .. })
    ));
    // Angular momentum of 1e-212 km^2/s: the eccentricity rounds to 1.
    let nearly_rectilinear = CartesianState::new(
        0.0,
        [
            -3.007469634836511e101,
            5.392008948635528e67,
            1.72723357266931e-77,
        ],
        [2.1216488546e-314, 0.0, 0.0],
    );
    assert!(matches!(
        CircularElements::from_cartesian(
            nearly_rectilinear.position_array(),
            nearly_rectilinear.velocity_array(),
            g.mu_km3_s2
        ),
        Err(AnalyticPropagationError::NotElliptic { field: "state" })
    ));
    // At apogee the radius is 1.5 a = 2.55e308 km, beyond f64::MAX.
    let huge = KeplerianElements {
        a_km: 1.7e308,
        e: 0.5,
        i_rad: 0.5,
        arg_perigee_rad: 0.0,
        raan_rad: 0.0,
        mean_anomaly_rad: core::f64::consts::PI,
    };
    assert!(matches!(
        huge.to_cartesian(g.mu_km3_s2),
        Err(AnalyticPropagationError::InvalidParameter {
            field: "elements",
            ..
        })
    ));
    let origin = CartesianState::new(0.0, [0.0; 3], [0.0, 7.5, 0.0]);
    assert!(matches!(
        brouwer_lyddane_mean_elements(&origin, &g, MeanConversionOptions::BROUWER_LYDDANE_DEFAULT),
        Err(AnalyticPropagationError::InvalidParameter {
            field: "position_km",
            ..
        })
    ));
    // Equatorial and retrograde: the equinoctial elements are undefined.
    let retro = CartesianState::new(0.0, [7000.0, 0.0, 0.0], [0.0, -7.546, 0.0]);
    assert!(matches!(
        brouwer_lyddane_mean_elements(&retro, &g, MeanConversionOptions::BROUWER_LYDDANE_DEFAULT),
        Err(AnalyticPropagationError::RetrogradeEquatorial { .. })
    ));
    let bad_mean = KeplerianElements {
        a_km: 7000.0,
        e: 1.0,
        i_rad: 0.5,
        arg_perigee_rad: 0.0,
        raan_rad: 0.0,
        mean_anomaly_rad: 0.0,
    };
    assert!(matches!(
        BrouwerLyddanePropagator::from_mean_elements(0.0, bad_mean, &g, 0.0),
        Err(AnalyticPropagationError::NotElliptic { .. })
    ));
    let negative_a = KeplerianElements {
        a_km: -7000.0,
        e: 0.1,
        ..bad_mean
    };
    assert!(matches!(
        brouwer_lyddane_osculating_elements(&negative_a, &g),
        Err(AnalyticPropagationError::NotElliptic { .. })
    ));
}

#[test]
fn eckstein_hechler_domain_limits() {
    let g = ZonalHarmonics::earth();
    let base = CircularElements {
        a_km: 7200.0,
        ex: 0.0,
        ey: 0.001,
        i_rad: 50f64.to_radians(),
        raan_rad: 0.3,
        mean_latitude_argument_rad: 1.0,
    };
    let ok = |m: CircularElements| EcksteinHechlerPropagator::from_mean_elements(0.0, m, &g);
    assert!(ok(base).is_ok());
    // e = 0.1 is accepted, anything above it is not.
    assert!(ok(CircularElements {
        ex: 0.1,
        ey: 0.0,
        ..base
    })
    .is_ok());
    assert!(matches!(
        ok(CircularElements { ex: 0.0, ey: 0.1000001, ..base }),
        Err(AnalyticPropagationError::EccentricityTooLarge { limit, .. }) if limit == 0.1
    ));
    for i_deg in [0.0, 180.0, 1.0e-4] {
        assert!(
            matches!(
                ok(CircularElements {
                    i_rad: f64::to_radians(i_deg),
                    ..base
                }),
                Err(AnalyticPropagationError::NearlyEquatorial { .. })
            ),
            "i = {i_deg}"
        );
    }
    // sin^2 i = 4/5 at 63.4349 and 116.5651 degrees; the band is |sin^2 i - 0.8| < 1e-3.
    let critical = libm::asin(libm::sqrt(0.8));
    for i in [
        critical,
        core::f64::consts::PI - critical,
        critical + 1.0e-3,
    ] {
        assert!(
            matches!(
                ok(CircularElements { i_rad: i, ..base }),
                Err(AnalyticPropagationError::NearCriticalInclination { .. })
            ),
            "i = {i}"
        );
    }
    // d(sin^2 i)/di = sin(2i) = 0.8 there, so 2e-3 rad moves sin^2 i by 1.6e-3.
    assert!(ok(CircularElements {
        i_rad: critical + 2.0e-3,
        ..base
    })
    .is_ok());
    assert!(ok(CircularElements {
        i_rad: critical - 2.0e-3,
        ..base
    })
    .is_ok());
}

#[test]
fn inside_reference_sphere_is_refused() {
    let g = ZonalHarmonics::earth();
    let low = KeplerianElements {
        a_km: 6000.0,
        e: 0.001,
        i_rad: 0.8,
        arg_perigee_rad: 0.0,
        raan_rad: 0.0,
        mean_anomaly_rad: 0.0,
    };
    let (p, v) = low.to_cartesian(g.mu_km3_s2).unwrap();
    let state = CartesianState::new(0.0, p, v);
    for result in [
        eckstein_hechler_mean_elements(&state, &g, MeanConversionOptions::ECKSTEIN_HECHLER_DEFAULT)
            .map(|_| ()),
        brouwer_lyddane_mean_elements(&state, &g, MeanConversionOptions::BROUWER_LYDDANE_DEFAULT)
            .map(|_| ()),
    ] {
        assert!(matches!(
            result,
            Err(AnalyticPropagationError::InsideReferenceSphere { reference_radius_km, .. })
                if reference_radius_km == g.re_km
        ));
    }
}

#[test]
fn non_convergence_is_a_typed_error() {
    let g = ZonalHarmonics::earth();
    let result =
        eckstein_hechler_mean_elements(&gps_state(), &g, MeanConversionOptions::new(1.0e-11, 1));
    assert_eq!(
        result,
        Err(AnalyticPropagationError::MeanElementsNotConverged {
            theory: AnalyticTheory::EcksteinHechler,
            iterations: 1,
        })
    );
    let result =
        brouwer_lyddane_mean_elements(&gps_state(), &g, MeanConversionOptions::new(1.0e-13, 2));
    assert_eq!(
        result,
        Err(AnalyticPropagationError::MeanElementsNotConverged {
            theory: AnalyticTheory::BrouwerLyddane,
            iterations: 2,
        })
    );
    // A tolerance below the rounding of the residuals cannot be met.
    let result =
        brouwer_lyddane_mean_elements(&gps_state(), &g, MeanConversionOptions::new(1.0e-20, 50));
    assert!(matches!(
        result,
        Err(AnalyticPropagationError::MeanElementsNotConverged { iterations: 50, .. })
    ));
    let error: PropagationError = result.unwrap_err().into();
    assert!(matches!(error, PropagationError::NumericalFailure(_)));
}

#[test]
fn non_finite_fixed_point_residuals_use_the_theory_error() {
    let theory = AnalyticTheory::BrouwerLyddane;
    let options = MeanConversionOptions::BROUWER_LYDDANE_DEFAULT;
    let target = Equinoctial {
        a: 7000.0,
        ex: 0.01,
        ey: 0.0,
        hx: 0.2,
        hy: 0.0,
        lv: 0.0,
    };
    let evaluate = |_, mean: &Equinoctial| {
        Ok(Equinoctial {
            hx: f64::NAN,
            ..*mean
        })
    };
    assert_eq!(
        iterate(theory, &target, &options, Arithmetic::Orekit, evaluate).unwrap_err(),
        AnalyticPropagationError::MeanElementsNotConverged {
            theory,
            iterations: options.max_iterations,
        }
    );
    assert_eq!(
        iterate(theory, &target, &options, Arithmetic::Published, evaluate).unwrap_err(),
        AnalyticPropagationError::NonFiniteResult {
            theory,
            field: "osculating elements",
        }
    );
}

#[test]
fn critical_inclination_factor_matches_its_closed_form() {
    // Phipps (1992) Eq. 2.47: T2 = (1 - exp(-100 x^2)) / x with
    // x = 1 - 5 cos^2 i, evaluated here with expm1, which keeps full precision
    // as x goes to zero. The series-and-product form agrees to a few units in
    // the 13th digit, the truncation of its 13-term series at small |x|.
    for i_deg in [
        0.0,
        10.0,
        30.0,
        45.0,
        55.0,
        60.0,
        62.0,
        63.0,
        63.4349,
        63.43494882,
        64.0,
        65.0,
        70.0,
        90.0,
        98.0,
        116.5651,
        120.0,
        180.0,
    ] {
        let c = libm::cos(f64::to_radians(i_deg));
        let x = 1.0 - 5.0 * c * c;
        let closed = if x == 0.0 {
            0.0
        } else {
            -libm::expm1(-100.0 * x * x) / x
        };
        let t2 = t2_series_for_tests(c);
        assert!(
            (t2 - closed).abs() <= 1.0e-12 * closed.abs().max(1.0e-3),
            "i = {i_deg}: {t2} vs {closed}"
        );
        // Away from the critical band it is 1 / x to double precision.
        if x.abs() > 0.6 {
            assert!((t2 * x - 1.0).abs() < 1.0e-12, "i = {i_deg}");
        }
    }
}

#[test]
fn element_conversions_round_trip_and_agree() {
    let mu = MU_EARTH;
    for (a, e, i, w, raan, m) in [
        (7078.137, 0.0012, 98.19, 90.0, 30.0, 10.0),
        (26_600.0, 0.72, 63.4, 270.0, 40.0, 10.0),
        (42_164.0, 0.0, 0.0, 0.0, 0.0, 77.0),
        (7000.0, 0.05, 120.0, 300.0, 200.0, 359.0),
    ] {
        let kep = KeplerianElements {
            a_km: a,
            e,
            i_rad: f64::to_radians(i),
            arg_perigee_rad: f64::to_radians(w),
            raan_rad: f64::to_radians(raan),
            mean_anomaly_rad: f64::to_radians(m),
        };
        let (p, v) = kep.to_cartesian(mu).unwrap();
        // Independent two-body check: vis-viva and angular momentum.
        let r = libm::sqrt(p.iter().map(|x| x * x).sum());
        let v2: f64 = v.iter().map(|x| x * x).sum();
        assert!((v2 - mu * (2.0 / r - 1.0 / a)).abs() < 1.0e-12 * v2);
        let h = [
            p[1] * v[2] - p[2] * v[1],
            p[2] * v[0] - p[0] * v[2],
            p[0] * v[1] - p[1] * v[0],
        ];
        let h_norm = libm::sqrt(h.iter().map(|x| x * x).sum());
        assert!((h_norm - libm::sqrt(mu * a * (1.0 - e * e))).abs() < 1.0e-12 * h_norm);

        let circ = CircularElements::from_cartesian(p, v, mu).unwrap();
        let (p2, v2v) = circ.to_cartesian(mu).unwrap();
        let back = KeplerianElements::from_cartesian(p, v, mu).unwrap();
        let (p3, v3) = back.to_cartesian(mu).unwrap();
        for k in 0..3 {
            // Round trips through the angles lose a few units in the last
            // place of the radius (1e-12 km is 1 nm).
            assert!((p[k] - p2[k]).abs() < 1.0e-8, "{p:?} {p2:?}");
            assert!((p[k] - p3[k]).abs() < 1.0e-8, "{p:?} {p3:?}");
            assert!((v[k] - v2v[k]).abs() < 1.0e-11, "{v:?} {v2v:?}");
            assert!((v[k] - v3[k]).abs() < 1.0e-11, "{v:?} {v3:?}");
        }
        assert!((back.a_km - a).abs() < 1.0e-8 * a);
        assert!((back.e - e).abs() < 1.0e-12);
    }
}

#[test]
fn kepler_solvers_satisfy_their_equations() {
    for e in [0.0, 1.0e-9, 0.01, 0.3, 0.7, 0.95, 0.999_999] {
        for k in -40..=40 {
            let m = 0.1 * k as f64 + 0.013;
            let big_e = elliptic_mean_to_eccentric(m, e).unwrap();
            assert!((big_e - e * libm::sin(big_e) - m).abs() < 4.0e-15 * (1.0 + m.abs()));
        }
    }
    for (ex, ey) in [(0.0, 0.0), (0.01, -0.02), (-0.07, 0.07), (0.0, 0.0999)] {
        for k in -40..=40 {
            let alpha_m = 0.1 * k as f64 + 0.007;
            let alpha_e = circular_mean_to_eccentric(ex, ey, alpha_m).unwrap();
            let back = alpha_e - ex * libm::sin(alpha_e) + ey * libm::cos(alpha_e);
            assert!((back - alpha_m).abs() < 4.0e-15 * (1.0 + alpha_m.abs()));
        }
    }
}

#[test]
fn eckstein_hechler_velocity_is_the_position_derivative() {
    let g = ZonalHarmonics::earth();
    let p = EcksteinHechlerPropagator::new(
        &gps_state(),
        &g,
        MeanConversionOptions::ECKSTEIN_HECHLER_DEFAULT,
    )
    .unwrap();
    for t in [0.0, 5000.0, 86_400.0] {
        let h = 0.5;
        let a = p.propagate(t - h).unwrap();
        let b = p.propagate(t + h).unwrap();
        let s = p.propagate(t).unwrap();
        for k in 0..3 {
            let fd = (b.position_km[k] - a.position_km[k]) / (2.0 * h);
            // Central difference over 1 s of a 12-hour orbit: truncation
            // error (h^2 / 6) |d3x/dt3| ~ 1e-9 km/s, rounding 1e-14 km / 1 s.
            assert!((fd - s.velocity_km_s[k]).abs() < 1.0e-8, "t = {t}");
        }
    }
}

#[test]
fn mean_osculating_round_trips() {
    let g = ZonalHarmonics::earth();
    // Eckstein-Hechler: mean -> osculating state -> mean.
    let mean = CircularElements {
        a_km: 7078.137,
        ex: 1.0e-4,
        ey: 1.2e-3,
        i_rad: 98.19f64.to_radians(),
        raan_rad: 0.5,
        mean_latitude_argument_rad: 2.0,
    };
    let osc = eckstein_hechler_osculating_elements(&mean, &g).unwrap();
    let (p, v) = osc.to_cartesian(g.mu_km3_s2).unwrap();
    let back = eckstein_hechler_mean_elements(
        &CartesianState::new(0.0, p, v),
        &g,
        MeanConversionOptions::new(1.0e-13, 100),
    )
    .unwrap();
    let m = back.elements;
    // The fixed point stops at residuals of 1e-13 relative; the inverse map is
    // well conditioned, so the mean elements come back to about that.
    assert!((m.a_km - mean.a_km).abs() < 1.0e-9);
    assert!((m.ex - mean.ex).abs() < 1.0e-12);
    assert!((m.ey - mean.ey).abs() < 1.0e-12);
    assert!((m.i_rad - mean.i_rad).abs() < 1.0e-12);
    assert!(angle_diff(m.raan_rad, mean.raan_rad) < 1.0e-12);
    assert!(
        angle_diff(
            m.mean_latitude_argument_rad,
            mean.mean_latitude_argument_rad
        ) < 1.0e-12
    );

    // Brouwer-Lyddane, eccentric and critically inclined.
    let mean = KeplerianElements {
        a_km: 26_600.0,
        e: 0.72,
        i_rad: 63.43f64.to_radians(),
        arg_perigee_rad: 270f64.to_radians(),
        raan_rad: 40f64.to_radians(),
        mean_anomaly_rad: 10f64.to_radians(),
    };
    let osc = brouwer_lyddane_osculating_elements(&mean, &g).unwrap();
    let (p, v) = osc.to_cartesian(g.mu_km3_s2).unwrap();
    let back = brouwer_lyddane_mean_elements(
        &CartesianState::new(0.0, p, v),
        &g,
        MeanConversionOptions::BROUWER_LYDDANE_DEFAULT,
    )
    .unwrap();
    let m = back.elements;
    assert!((m.a_km - mean.a_km).abs() < 1.0e-8);
    assert!((m.e - mean.e).abs() < 1.0e-12);
    assert!((m.i_rad - mean.i_rad).abs() < 1.0e-12);
    assert!(angle_diff(m.raan_rad, mean.raan_rad) < 1.0e-12);
    assert!(angle_diff(m.arg_perigee_rad, mean.arg_perigee_rad) < 1.0e-11);
    assert!(angle_diff(m.mean_anomaly_rad, mean.mean_anomaly_rad) < 1.0e-11);

    // The propagator started from the osculating state reproduces it at its
    // own epoch to the conversion tolerance.
    let start = CartesianState::new(42.0, p, v);
    let prop = BrouwerLyddanePropagator::new(
        &start,
        &g,
        0.0,
        MeanConversionOptions::BROUWER_LYDDANE_DEFAULT,
    )
    .unwrap();
    let again = prop.propagate(42.0).unwrap();
    assert!((again.position_km - start.position_km).norm() < 1.0e-7);
    assert!((again.velocity_km_s - start.velocity_km_s).norm() < 1.0e-10);
}

#[test]
fn drag_term_adds_m2_dt_squared_to_the_mean_anomaly() {
    // With M2 the mean anomaly gains M2 dt^2 and the mean semi-major axis
    // drops by (4/3) a M2 dt / (n0 (1 + dsl)) (Phipps 1992, Eq. 2.38 and
    // 2.41): its mean motion rises by 2 M2 dt, the derivative of M2 dt^2.
    let g = ZonalHarmonics::earth();
    let mean = KeplerianElements {
        a_km: 6778.137,
        e: 0.01,
        i_rad: 51.64f64.to_radians(),
        arg_perigee_rad: 1.0,
        raan_rad: 2.0,
        mean_anomaly_rad: 3.0,
    };
    let m2 = 1.0e-14;
    let with = BrouwerLyddanePropagator::from_mean_elements(0.0, mean, &g, m2).unwrap();
    let without = BrouwerLyddanePropagator::from_mean_elements(0.0, mean, &g, 0.0).unwrap();
    assert_eq!(
        with.propagate(0.0).unwrap(),
        without.propagate(0.0).unwrap()
    );
    let dt = 5.0 * 86_400.0;
    let a = with.osculating_elements(dt).unwrap();
    let b = without.osculating_elements(dt).unwrap();
    let lon = |k: &KeplerianElements| k.arg_perigee_rad + k.raan_rad + k.mean_anomaly_rad;
    let gain = normalize_angle(lon(&a) - lon(&b), 0.0);
    // M2 dt^2 = 1.866e-3 rad; the periodic terms move by the change of a and
    // e, a part in 1e3 of the gain here.
    assert!(
        (gain - m2 * dt * dt).abs() < 2.0e-3 * m2 * dt * dt,
        "{gain}"
    );
    assert!(a.a_km < b.a_km);
}

#[test]
fn brouwer_lyddane_published_terms_refuse_mean_elements_inside_the_reference_sphere() {
    let g = ZonalHarmonics::earth();
    let inside = |r: Result<(), AnalyticPropagationError>| {
        matches!(
            r,
            Err(AnalyticPropagationError::InsideReferenceSphere { semi_major_axis_km, reference_radius_km })
                if semi_major_axis_km == 10.0 && reference_radius_km == g.re_km
        )
    };
    let kep = KeplerianElements {
        a_km: 10.0,
        e: 0.0,
        i_rad: 0.5,
        arg_perigee_rad: 0.0,
        raan_rad: 0.0,
        mean_anomaly_rad: 0.0,
    };
    assert!(inside(
        brouwer_lyddane_osculating_elements(&kep, &g).map(|_| ())
    ));
    assert!(inside(
        BrouwerLyddanePropagator::from_mean_elements(0.0, kep, &g, 0.0).map(|_| ())
    ));
}

#[test]
fn eckstein_hechler_osculating_elements_are_elliptic_or_refused() {
    // A field with J2 = 5 at a = re: the periodic terms of the eccentricity
    // reach several times their mean value, so the osculating orbit is not
    // elliptic for some mean arguments of latitude.
    let g = ZonalHarmonics {
        c20: -5.0,
        c30: 0.0,
        c40: 0.0,
        c50: 0.0,
        c60: 0.0,
        ..ZonalHarmonics::earth()
    };
    let mut refused = 0;
    for k in 0..36 {
        let mean = CircularElements {
            a_km: g.re_km,
            ex: 0.001,
            ey: 0.001,
            i_rad: 60f64.to_radians(),
            raan_rad: 0.2,
            mean_latitude_argument_rad: 0.1 + 0.17 * k as f64,
        };
        let osc = eckstein_hechler_osculating_elements(&mean, &g);
        let state = EcksteinHechlerPropagator::from_mean_elements(0.0, mean, &g)
            .unwrap()
            .propagate(0.0);
        match osc {
            Ok(o) => {
                assert!(
                    o.a_km > 0.0 && o.ex * o.ex + o.ey * o.ey < 1.0,
                    "{k}: {o:?}"
                );
                assert!(state.is_ok(), "{k}: {state:?}");
            }
            Err(AnalyticPropagationError::NotElliptic {
                field: "osculating elements",
            }) => {
                refused += 1;
                assert!(
                    matches!(
                        state,
                        Err(AnalyticPropagationError::NotElliptic {
                            field: "osculating elements"
                        })
                    ),
                    "{k}: {state:?}"
                );
            }
            Err(other) => panic!("{k}: {other:?}"),
        }
    }
    assert!(refused > 0);
}

#[test]
fn keplerian_eccentricity_is_below_one_whenever_the_vector_is() {
    // CircularElements accepts ex^2 + ey^2 < 1 and KeplerianElements takes
    // e = sqrt(ex^2 + ey^2). Every double s < 1 is at most 1 - 2^-53, and
    // sqrt(1 - 2^-53) = 1 - 2^-54 - 2^-109 - ... lies below the midpoint
    // 1 - 2^-54 of 1 - 2^-53 and 1, so the correctly rounded square root
    // of any s < 1 is below 1.
    let mut s = 1.0f64;
    for _ in 0..100_000 {
        s = f64::from_bits(s.to_bits() - 1);
        assert!(libm::sqrt(s) < 1.0, "{s:e}");
    }
    let c = CircularElements {
        a_km: 7000.0,
        ex: 1.0536712127723509e-8,
        ey: 0.9999999999999999,
        i_rad: 0.5,
        raan_rad: 0.0,
        mean_latitude_argument_rad: 0.0,
    };
    assert!(c.ex * c.ex + c.ey * c.ey < 1.0);
    assert!(c.eccentricity() < 1.0);
    for alpha in [0.0, 1.0e-9, 0.5, 3.0] {
        let c = CircularElements {
            mean_latitude_argument_rad: alpha,
            ..c
        };
        let Ok((p, v)) = c.to_cartesian(MU_EARTH) else {
            continue;
        };
        match KeplerianElements::from_cartesian(p, v, MU_EARTH) {
            Ok(k) => {
                assert!(k.e < 1.0, "{k:?}");
                assert!(k.to_cartesian(MU_EARTH).is_ok(), "{k:?}");
            }
            Err(error) => assert!(
                matches!(error, AnalyticPropagationError::NotElliptic { .. }),
                "{error:?}"
            ),
        }
    }
}

/// The reduction of `x` to `(-pi, pi]` by libm's sine and cosine, whose
/// argument reduction is exact.
fn reduced(x: f64) -> f64 {
    libm::atan2(libm::sin(x), libm::cos(x))
}

#[test]
fn angles_far_from_zero_are_reduced_exactly() {
    let g = ZonalHarmonics::earth();
    for big in [1.0e16, -3.3e15, 7.0e12, 123_456.789, 1.0e300] {
        // Circular elements: the position is that of the reduced angle.
        let c = CircularElements {
            a_km: 7000.0,
            ex: 0.1,
            ey: 0.0,
            i_rad: 0.5,
            raan_rad: 0.0,
            mean_latitude_argument_rad: big,
        };
        let c_red = CircularElements {
            mean_latitude_argument_rad: reduced(big),
            ..c
        };
        let (p, v) = c.to_cartesian(MU_EARTH).unwrap();
        let (p_red, v_red) = c_red.to_cartesian(MU_EARTH).unwrap();
        for k in 0..3 {
            assert!(
                (p[k] - p_red[k]).abs() < 1.0e-8,
                "{big}: {p:?} vs {p_red:?}"
            );
            assert!((v[k] - v_red[k]).abs() < 1.0e-11, "{big}");
        }
        // And it satisfies Kepler's equation for the given angle.
        let back = CircularElements::from_cartesian(p, v, MU_EARTH).unwrap();
        assert!(
            angle_diff(back.mean_latitude_argument_rad, reduced(big)) < 1.0e-12,
            "{big}: {}",
            back.mean_latitude_argument_rad
        );

        let kep = KeplerianElements {
            a_km: 7000.0,
            e: 0.1,
            i_rad: 0.5,
            arg_perigee_rad: big,
            raan_rad: big,
            mean_anomaly_rad: big,
        };
        let kep_red = KeplerianElements {
            arg_perigee_rad: reduced(big),
            raan_rad: reduced(big),
            mean_anomaly_rad: reduced(big),
            ..kep
        };
        let (p, _) = kep.to_cartesian(MU_EARTH).unwrap();
        let (p_red, _) = kep_red.to_cartesian(MU_EARTH).unwrap();
        for k in 0..3 {
            assert!(
                (p[k] - p_red[k]).abs() < 1.0e-8,
                "{big}: {p:?} vs {p_red:?}"
            );
        }

        // Brouwer-Lyddane's published terms reduce the mean angles too.
        let bl = |m: KeplerianElements| {
            BrouwerLyddanePropagator::from_mean_elements(0.0, m, &g, 0.0)
                .unwrap()
                .propagate(600.0)
                .unwrap()
                .position_km
        };
        assert!((bl(kep) - bl(kep_red)).norm() < 1.0e-8, "{big}");
    }
}

#[test]
fn cartesian_conversion_handles_extreme_scales() {
    // r v^2 / mu = 1 with half the speed radial: a = r and e = sqrt(1/2).
    // mu * a = 2e320 overflows; sqrt(mu) * sqrt(a) does not.
    let mu = 2.0e300;
    let (p, v) = ([1.0e20, 0.0, 0.0], [1.0e140, 1.0e140, 0.0]);
    let c = CircularElements::from_cartesian(p, v, mu).unwrap();
    assert!((c.a_km / 1.0e20 - 1.0).abs() < 1.0e-14, "{c:?}");
    assert!(
        (c.eccentricity() - libm::sqrt(0.5)).abs() < 1.0e-14,
        "{c:?}"
    );
    let k = KeplerianElements::from_cartesian(p, v, mu).unwrap();
    assert!((k.e - libm::sqrt(0.5)).abs() < 1.0e-14, "{k:?}");

    // Circular orbits whose r^2 underflows, or whose v^2 overflows.
    for (r, mu) in [
        (1.0e-200, MU_EARTH),
        (1.0e-200, 1.0e120),
        (1.0e200, 1.0e300),
    ] {
        let speed = libm::sqrt(mu) / libm::sqrt(r);
        let (p, v) = ([r, 0.0, 0.0], [0.0, speed * 0.6, speed * 0.8]);
        let c = CircularElements::from_cartesian(p, v, mu).unwrap();
        assert!((c.a_km / r - 1.0).abs() < 1.0e-14, "{r} {mu}: {c:?}");
        assert!(c.eccentricity() < 1.0e-14, "{r} {mu}: {c:?}");
        // h = r x v = r speed (0, -0.8, 0.6).
        assert!(
            (c.i_rad - libm::acos(0.6)).abs() < 1.0e-14,
            "{r} {mu}: {c:?}"
        );
        let (p2, v2) = c.to_cartesian(mu).unwrap();
        for k in 0..3 {
            assert!((p2[k] - p[k]).abs() <= 1.0e-14 * r, "{r} {mu}: {p2:?}");
            assert!((v2[k] - v[k]).abs() <= 1.0e-14 * speed, "{r} {mu}: {v2:?}");
        }
        let k = KeplerianElements::from_cartesian(p, v, mu).unwrap();
        let (p3, v3) = k.to_cartesian(mu).unwrap();
        for j in 0..3 {
            assert!((p3[j] - p[j]).abs() <= 1.0e-14 * r, "{r} {mu}: {p3:?}");
            assert!((v3[j] - v[j]).abs() <= 1.0e-14 * speed, "{r} {mu}: {v3:?}");
        }
    }
}

/// Brouwer-Lyddane position at `dt` from mean elements `(a, e, i)` with the
/// other angles fixed.
fn bl_position(a: f64, e: f64, i: f64, dt: f64) -> [f64; 3] {
    let mean = KeplerianElements {
        a_km: a,
        e,
        i_rad: i,
        arg_perigee_rad: 0.4,
        raan_rad: 1.1,
        mean_anomaly_rad: 0.3,
    };
    let state =
        BrouwerLyddanePropagator::from_mean_elements(0.0, mean, &ZonalHarmonics::earth(), 0.0)
            .unwrap_or_else(|error| panic!("i = {i}: {error:?}"))
            .propagate(dt)
            .unwrap_or_else(|error| panic!("i = {i}: {error:?}"));
    state.position_array()
}

fn distance(p: [f64; 3], q: [f64; 3]) -> f64 {
    libm::sqrt((0..3).map(|k| (p[k] - q[k]) * (p[k] - q[k])).sum())
}

#[test]
fn brouwer_lyddane_is_continuous_at_small_inclinations() {
    // Tilting the mean orbit plane by d rad moves a point at radius r by at
    // most r d; anything more is the theory, not the geometry.
    let (a, e) = (7000.0, 0.5);
    let r_max = a * (1.0 + e);
    for dt in [0.0, 3_600.0, 86_400.0] {
        let equatorial = bl_position(a, e, 0.0, dt);
        for d in [1.0e-17, 1.0e-12, 1.0e-8, 1.0e-4] {
            let near = bl_position(a, e, d, dt);
            assert!(
                distance(near, equatorial) <= 2.0 * r_max * d + 1.0e-9,
                "i = {d}, dt {dt}: {} km",
                distance(near, equatorial)
            );
        }
    }
}

#[test]
fn brouwer_lyddane_is_regular_at_retrograde_inclinations() {
    use core::f64::consts::{FRAC_PI_2, PI};
    let (a, e) = (7000.0, 0.5);
    let r_max = a * (1.0 + e);
    for dt in [0.0, 3_600.0, 86_400.0] {
        let equatorial = bl_position(a, e, PI, dt);
        for d in [1.0e-17, 1.0e-12, 1.0e-8, 1.0e-4] {
            let near = bl_position(a, e, PI - d, dt);
            assert!(
                distance(near, equatorial) <= 2.0 * r_max * d + 1.0e-9,
                "i = pi - {d}, dt {dt}: {} km",
                distance(near, equatorial)
            );
        }
        // Well inside the band where the prograde form of Lyddane's
        // variables leaves the unit disc.
        bl_position(a, e, PI - 0.01, dt);
        // Across the switch to the time-reversed evaluation at i = pi / 2.
        let below = bl_position(a, e, FRAC_PI_2 - 1.0e-12, dt);
        let above = bl_position(a, e, FRAC_PI_2 + 1.0e-12, dt);
        assert!(
            distance(below, above) <= 4.0 * r_max * 1.0e-12 + 1.0e-9,
            "dt {dt}: {} km",
            distance(below, above)
        );
    }
}

/// Mean Keplerian elements whose inclination is outside `[0, pi]`, each with
/// the same orbit written out by hand with the inclination in `[0, pi]`: the
/// inclination reduced modulo `2 pi`, and a negative one replaced by
/// `(i, w, raan) -> (-i, w + pi, raan + pi)`.
fn keplerian_inclination_cases() -> Vec<(KeplerianElements, KeplerianElements)> {
    use core::f64::consts::PI;
    let base = KeplerianElements {
        a_km: 7000.0,
        e: 0.01,
        i_rad: 0.0,
        arg_perigee_rad: 0.5,
        raan_rad: 1.0,
        mean_anomaly_rad: 0.3,
    };
    let flipped = |i: f64| KeplerianElements {
        i_rad: i,
        arg_perigee_rad: base.arg_perigee_rad + PI,
        raan_rad: base.raan_rad + PI,
        ..base
    };
    let eccentric = KeplerianElements {
        a_km: 7000.0,
        e: 0.5,
        i_rad: -PI,
        arg_perigee_rad: 0.4,
        raan_rad: 1.1,
        mean_anomaly_rad: 0.3,
    };
    vec![
        // i in (-pi, -pi/2).
        (
            KeplerianElements {
                i_rad: -2.0,
                ..base
            },
            flipped(2.0),
        ),
        // i in (3 pi/2, 2 pi].
        (
            KeplerianElements { i_rad: 5.0, ..base },
            flipped(2.0 * PI - 5.0),
        ),
        // i in (2 pi, 5 pi/2).
        (
            KeplerianElements {
                i_rad: 2.0 * PI + 0.7,
                ..base
            },
            KeplerianElements {
                i_rad: reduced(2.0 * PI + 0.7),
                ..base
            },
        ),
        // i = -pi, eccentric.
        (
            eccentric,
            KeplerianElements {
                i_rad: PI,
                arg_perigee_rad: 0.4 + PI,
                raan_rad: 1.1 + PI,
                ..eccentric
            },
        ),
        // Far from zero.
        (
            KeplerianElements {
                i_rad: 1.0e16,
                ..base
            },
            KeplerianElements {
                i_rad: reduced(1.0e16),
                ..base
            },
        ),
        (
            KeplerianElements {
                i_rad: -1.0e16,
                ..base
            },
            flipped(-reduced(-1.0e16)),
        ),
        // i in (-pi/2, 0).
        (
            KeplerianElements {
                i_rad: -0.3,
                ..base
            },
            flipped(0.3),
        ),
    ]
}

#[test]
fn brouwer_lyddane_accepts_inclinations_outside_zero_to_pi() {
    use core::f64::consts::PI;
    let g = ZonalHarmonics::earth();
    for (given, same) in keplerian_inclination_cases() {
        assert!((0.0..=PI).contains(&same.i_rad), "{same:?}");
        // The hand-written elements are the same orbit.
        let (p_given, _) = given.to_cartesian(g.mu_km3_s2).unwrap();
        let (p_same, _) = same.to_cartesian(g.mu_km3_s2).unwrap();
        assert!(distance(p_given, p_same) < 1.0e-8, "{given:?}");

        // Mean to osculating at the epoch.
        let osc = brouwer_lyddane_osculating_elements(&given, &g).unwrap();
        let osc_same = brouwer_lyddane_osculating_elements(&same, &g).unwrap();
        assert!((0.0..=PI).contains(&osc.i_rad), "{given:?}: {osc:?}");
        let (p, v) = osc.to_cartesian(g.mu_km3_s2).unwrap();
        let (p_ref, v_ref) = osc_same.to_cartesian(g.mu_km3_s2).unwrap();
        assert!(
            distance(p, p_ref) < 1.0e-9,
            "{given:?}: {p:?} vs {p_ref:?}, {} km",
            distance(p, p_ref)
        );
        assert!(distance(v, v_ref) < 1.0e-12, "{given:?}");
        // The periodic terms move a 7000 km orbit by kilometres, not across
        // the equator.
        if given.e < 0.1 {
            assert!(
                distance(p, p_given) < 50.0,
                "{given:?}: {} km from the mean orbit",
                distance(p, p_given)
            );
        }

        // The propagator, with the drag term, on both sides of the epoch.
        let propagator =
            BrouwerLyddanePropagator::from_mean_elements(0.0, given, &g, 1.0e-14).unwrap();
        let reference =
            BrouwerLyddanePropagator::from_mean_elements(0.0, same, &g, 1.0e-14).unwrap();
        let mean = propagator.mean_elements();
        assert!((0.0..=PI).contains(&mean.i_rad), "{given:?}: {mean:?}");
        for dt in [0.0, 3_600.0, 86_400.0, -86_400.0] {
            let x = propagator.propagate(dt).unwrap().position_array();
            let y = reference.propagate(dt).unwrap().position_array();
            assert!(
                distance(x, y) < 1.0e-8,
                "{given:?} dt {dt}: {} km",
                distance(x, y)
            );
            let osc = propagator.osculating_elements(dt).unwrap();
            assert!(
                (0.0..=PI).contains(&osc.i_rad),
                "{given:?} dt {dt}: {osc:?}"
            );
        }
    }
}

#[test]
fn inclination_canonicalization_keeps_the_cartesian_state() {
    // The angles move by multiples of pi, which no double represents, so the
    // state agrees to the rounding of a few units in the last place of the
    // angles, not bit for bit. Elements already in [0, pi] are returned
    // unchanged, bit for bit.
    use core::f64::consts::{FRAC_PI_2, PI};
    let outside = [
        -2.0,
        5.0,
        -PI,
        f64::from_bits(PI.to_bits() + 1),
        2.0 * PI,
        2.0 * PI + 0.7,
        1.5 * PI + 0.2,
        -FRAC_PI_2 - 0.3,
        -FRAC_PI_2,
        -0.3,
        -1.0e-300,
        7.5,
        -7.5,
        4.0 * PI + 3.0,
        1.0e16,
        -1.0e16,
        1.0e300,
        -1.0e300,
    ];
    let inside = [0.0, 1.0e-300, 0.3, FRAC_PI_2, 2.0, PI];
    let mut flipped = 0;
    for (w, raan, anomaly) in [(0.5, 1.0, 0.3), (-2.9, 3.1, -1.0), (1.0e16, -7.0, 40.0)] {
        for e in [0.0, 0.01, 0.5] {
            for i in outside.into_iter().chain(inside) {
                let k = KeplerianElements {
                    a_km: 7000.0,
                    e,
                    i_rad: i,
                    arg_perigee_rad: w,
                    raan_rad: raan,
                    mean_anomaly_rad: anomaly,
                };
                let c = CircularElements {
                    a_km: 7000.0,
                    ex: e * libm::cos(w),
                    ey: e * libm::sin(w),
                    i_rad: i,
                    raan_rad: raan,
                    mean_latitude_argument_rad: anomaly,
                };
                let (kc, cc) = (k.canonical(), c.canonical());
                assert!((0.0..=PI).contains(&kc.i_rad), "{k:?} -> {kc:?}");
                assert!((0.0..=PI).contains(&cc.i_rad), "{c:?} -> {cc:?}");
                assert_eq!(kc.canonical(), kc);
                assert_eq!(cc.canonical(), cc);
                if inside.contains(&i) {
                    assert_eq!(kc, k);
                    assert_eq!(cc, c);
                }
                if cc.ex != c.ex || cc.raan_rad != c.raan_rad {
                    flipped += 1;
                }
                for ((p, v), (pc, vc), label) in [
                    (
                        k.to_cartesian(MU_EARTH).unwrap(),
                        kc.to_cartesian(MU_EARTH).unwrap(),
                        "keplerian",
                    ),
                    (
                        c.to_cartesian(MU_EARTH).unwrap(),
                        cc.to_cartesian(MU_EARTH).unwrap(),
                        "circular",
                    ),
                ] {
                    assert!(
                        distance(p, pc) <= 1.0e-14 * norm3(p),
                        "{label} i = {i:e} e {e} w {w}: {p:?} vs {pc:?}"
                    );
                    assert!(
                        distance(v, vc) <= 1.0e-14 * norm3(v),
                        "{label} i = {i:e} e {e} w {w}: {v:?} vs {vc:?}"
                    );
                }
            }
        }
    }
    // Both branches are exercised.
    assert!(flipped > 0);
}

#[test]
fn eckstein_hechler_default_bits_match_published_terms() {
    let g = ZonalHarmonics::earth();
    let opts = MeanConversionOptions::ECKSTEIN_HECHLER_DEFAULT;
    assert_eq!(
        EcksteinHechlerTerms::default(),
        EcksteinHechlerTerms::Published
    );

    for state in [sso_state(), gps_state()] {
        let m_def = eckstein_hechler_mean_elements(&state, &g, opts).unwrap();
        let m_exp = eckstein_hechler_mean_elements_with_terms(
            &state,
            &g,
            opts,
            EcksteinHechlerTerms::Published,
        )
        .unwrap();
        assert_eq!(m_def.iterations, m_exp.iterations);
        assert_eq!(m_def.elements.a_km.to_bits(), m_exp.elements.a_km.to_bits());
        assert_eq!(m_def.elements.ex.to_bits(), m_exp.elements.ex.to_bits());
        assert_eq!(m_def.elements.ey.to_bits(), m_exp.elements.ey.to_bits());
        assert_eq!(
            m_def.elements.i_rad.to_bits(),
            m_exp.elements.i_rad.to_bits()
        );
        assert_eq!(
            m_def.elements.raan_rad.to_bits(),
            m_exp.elements.raan_rad.to_bits()
        );
        assert_eq!(
            m_def.elements.mean_latitude_argument_rad.to_bits(),
            m_exp.elements.mean_latitude_argument_rad.to_bits()
        );

        let o_def = eckstein_hechler_osculating_elements(&m_def.elements, &g).unwrap();
        let o_exp = eckstein_hechler_osculating_elements_with_terms(
            &m_def.elements,
            &g,
            EcksteinHechlerTerms::Published,
        )
        .unwrap();
        assert_eq!(o_def.a_km.to_bits(), o_exp.a_km.to_bits());
        assert_eq!(
            o_def.mean_latitude_argument_rad.to_bits(),
            o_exp.mean_latitude_argument_rad.to_bits()
        );

        let p_def = EcksteinHechlerPropagator::new(&state, &g, opts).unwrap();
        let p_exp = EcksteinHechlerPropagator::new_with_terms(
            &state,
            &g,
            opts,
            EcksteinHechlerTerms::Published,
        )
        .unwrap();
        assert_eq!(p_def.terms(), EcksteinHechlerTerms::Published);
        assert_eq!(p_exp.terms(), EcksteinHechlerTerms::Published);

        let fm_def =
            EcksteinHechlerPropagator::from_mean_elements(0.0, m_def.elements, &g).unwrap();
        let fm_exp = EcksteinHechlerPropagator::from_mean_elements_with_terms(
            0.0,
            m_def.elements,
            &g,
            EcksteinHechlerTerms::Published,
        )
        .unwrap();
        for dt in [0.0, 3_600.0, 86_400.0] {
            let s1 = p_def.propagate(dt).unwrap();
            let s2 = p_exp.propagate(dt).unwrap();
            for k in 0..3 {
                assert_eq!(s1.position_km[k].to_bits(), s2.position_km[k].to_bits());
                assert_eq!(s1.velocity_km_s[k].to_bits(), s2.velocity_km_s[k].to_bits());
            }
            let f1 = fm_def.propagate(dt).unwrap();
            let f2 = fm_exp.propagate(dt).unwrap();
            for k in 0..3 {
                assert_eq!(f1.position_km[k].to_bits(), f2.position_km[k].to_bits());
                assert_eq!(f1.velocity_km_s[k].to_bits(), f2.velocity_km_s[k].to_bits());
            }
        }
    }
}

#[test]
fn eckstein_hechler_published_terms_match_high_precision_reference() {
    // 65-digit mpmath evaluation of EcksteinHechlerTerms::Published from the
    // exact binary64 ZonalHarmonics::earth() constants and mean elements
    // (a = 7078.137 km, ex = 0.0008, ey = 0.0018, raan = 0.5, alpha = 0.3)
    // at i = 30, 50, 98 deg and dt = 0 and 10 days (864_000 s).
    //
    // Rounding bound: at dt = 864_000 s, xnot = n * dt ~ 915 rad; a few ulp
    // of xnot * a_m_d (~915 rad, ulp 1.1e-13 rad) plus the 6th harmonic and
    // Halley solver (1e-12 tol) keeps osculating angles within 5e-12 rad,
    // semi-major axis and Cartesian position within 5e-8 km (50 um), and
    // velocity within 5e-11 km/s (50 nm/s).
    struct EhPublishedRef {
        i_deg: f64,
        dt_s: f64,
        osc: [f64; 6],
        pos: [f64; 3],
        vel: [f64; 3],
    }

    let g = ZonalHarmonics::earth();
    let cases = [
        EhPublishedRef {
            i_deg: 30.0,
            dt_s: 0.0,
            osc: [
                7.080_095_987_243_122e3,
                1.787_310_649_779_42e-3,
                2.167_114_425_799_35e-3,
                5.238_338_746_360_541e-1,
                5.003_252_952_359_325e-1,
                2.998_555_416_040_556e-1,
            ],
            pos: [
                5.068_788_815_706_584e3,
                4.809_657_260_505_683e3,
                1.033_190_567_523_701e3,
            ],
            vel: [
                -4.925_620_759_549_631,
                4.401_415_123_587_526,
                3.595_858_029_287_288,
            ],
        },
        EhPublishedRef {
            i_deg: 30.0,
            dt_s: 864_000.0,
            osc: [
                7.075_932_964_884_943e3,
                -1.321_622_447_781_38e-3,
                1.720_913_698_014_775e-3,
                5.233_305_905_000_779e-1,
                5.732_987_848_874_868,
                1.397_373_614_458_667,
            ],
            pos: [
                4.208_315_307_420_728e3,
                4.486_463_209_531_304e3,
                3.476_206_934_579_042e3,
            ],
            vel: [
                -5.716_580_053_249_233,
                4.836_369_297_420_913,
                6.541_289_270_406_78e-1,
            ],
        },
        EhPublishedRef {
            i_deg: 50.0,
            dt_s: 0.0,
            osc: [
                7.082_694_024_119_834e3,
                1.420_493_389_967_189e-3,
                2.141_848_134_564_124e-3,
                8.729_330_267_902_448e-1,
                5.002_386_639_574_199e-1,
                3.001_773_962_011_486e-1,
            ],
            pos: [
                5.293_687_416_811_85e3,
                4.408_086_897_695_052e3,
                1.584_606_448_799_525e3,
            ],
            vel: [
                -4.154_289_944_508_939,
                2.990_356_798_317_136,
                5.504_716_945_683_269,
            ],
        },
        EhPublishedRef {
            i_deg: 50.0,
            dt_s: 864_000.0,
            osc: [
                7.082_989_046_652_486e3,
                7.723_777_612_427_972e-4,
                1.807_824_835_999_495e-3,
                8.729_507_501_935_134e-1,
                6.006_235_725_770_895,
                6.044_683_792_977_602,
            ],
            pos: [
                6.313_231_668_145_781e3,
                -2.929_858_769_728_015e3,
                -1.302_189_946_521_317e3,
            ],
            vel: [
                2.999_366_442_380_372,
                4.016_150_287_528_079,
                5.584_475_072_735_028,
            ],
        },
        EhPublishedRef {
            i_deg: 98.0,
            dt_s: 0.0,
            osc: [
                7.085_718_544_891_13e3,
                9.899_645_603_170_621e-4,
                2.112_193_404_574_948e-3,
                1.710_347_304_509_448,
                4.999_458_708_306_168e-1,
                3.005_483_131_294_063e-1,
            ],
            pos: [
                6.074_840_159_549_507e3,
                2.990_020_729_238_405e3,
                2.050_897_947_508_007e3,
            ],
            vel: [
                -1.462_125_326_998_716,
                -1.936_530_648_243_805,
                7.109_310_517_980_858,
            ],
        },
        EhPublishedRef {
            i_deg: 98.0,
            dt_s: 864_000.0,
            osc: [
                7.074_310_062_237_784e3,
                1.941_621_829_846_615e-3,
                1.982_939_459_647_689e-3,
                1.710_460_969_545_551,
                6.676_533_871_393_687e-1,
                4.145_805_636_915_296,
            ],
            pos: [
                -3.510_777_062_403_743e3,
                -1.707_801_504_750_382e3,
                -5.922_490_840_517_248e3,
            ],
            vel: [
                4.611_529_809_739_866,
                4.348_885_420_465_493,
                -3.982_583_895_776_221,
            ],
        },
    ];

    for EhPublishedRef {
        i_deg,
        dt_s,
        osc: ref_osc,
        pos: ref_pos,
        vel: ref_vel,
    } in cases
    {
        let mean = CircularElements {
            a_km: 7078.137,
            ex: 0.0008,
            ey: 0.0018,
            i_rad: i_deg.to_radians(),
            raan_rad: 0.5,
            mean_latitude_argument_rad: 0.3,
        };
        let prop = EcksteinHechlerPropagator::from_mean_elements_with_terms(
            0.0,
            mean,
            &g,
            EcksteinHechlerTerms::Published,
        )
        .unwrap();
        assert_eq!(prop.terms(), EcksteinHechlerTerms::Published);
        let osc = prop.osculating_elements(dt_s).unwrap();
        assert!(
            (osc.a_km - ref_osc[0]).abs() < 5.0e-8,
            "i={i_deg} dt={dt_s} a: {} vs {}",
            osc.a_km,
            ref_osc[0]
        );
        assert!(
            (osc.ex - ref_osc[1]).abs() < 5.0e-12,
            "i={i_deg} dt={dt_s} ex: {} vs {}",
            osc.ex,
            ref_osc[1]
        );
        assert!(
            (osc.ey - ref_osc[2]).abs() < 5.0e-12,
            "i={i_deg} dt={dt_s} ey: {} vs {}",
            osc.ey,
            ref_osc[2]
        );
        assert!(
            (osc.i_rad - ref_osc[3]).abs() < 5.0e-12,
            "i={i_deg} dt={dt_s} i: {} vs {}",
            osc.i_rad,
            ref_osc[3]
        );
        assert!(
            angle_diff(osc.raan_rad, ref_osc[4]) < 5.0e-12,
            "i={i_deg} dt={dt_s} raan: {} vs {}",
            osc.raan_rad,
            ref_osc[4]
        );
        assert!(
            angle_diff(osc.mean_latitude_argument_rad, ref_osc[5]) < 5.0e-12,
            "i={i_deg} dt={dt_s} alpha: {} vs {}",
            osc.mean_latitude_argument_rad,
            ref_osc[5]
        );

        let state = prop.propagate(dt_s).unwrap();
        assert!(
            distance(state.position_array(), ref_pos) < 5.0e-8,
            "i={i_deg} dt={dt_s} pos err {} km",
            distance(state.position_array(), ref_pos)
        );
        assert!(
            distance(state.velocity_array(), ref_vel) < 5.0e-11,
            "i={i_deg} dt={dt_s} vel err {} km/s",
            distance(state.velocity_array(), ref_vel)
        );

        if dt_s == 0.0 {
            let direct = eckstein_hechler_osculating_elements_with_terms(
                &mean,
                &g,
                EcksteinHechlerTerms::Published,
            )
            .unwrap();
            assert_eq!(direct, osc);
            let (p, v) = osc.to_cartesian(g.mu_km3_s2).unwrap();
            let back = eckstein_hechler_mean_elements_with_terms(
                &CartesianState::new(0.0, p, v),
                &g,
                MeanConversionOptions::new(1.0e-13, 100),
                EcksteinHechlerTerms::Published,
            )
            .unwrap();
            assert!((back.elements.a_km - mean.a_km).abs() < 1.0e-9);
            assert!((back.elements.ex - mean.ex).abs() < 1.0e-12);
            assert!((back.elements.ey - mean.ey).abs() < 1.0e-12);
            assert!(
                angle_diff(
                    back.elements.mean_latitude_argument_rad,
                    mean.mean_latitude_argument_rad
                ) < 1.0e-12
            );
        }
    }
}
