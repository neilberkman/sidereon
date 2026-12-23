#![cfg(sidereon_repo_tests)]
#![allow(deprecated)]

#[path = "common/rtklib_provenance.rs"]
mod rtklib_provenance;

use serde_json::Value;
use sidereon_core::astro::coverage::{
    access_counts, try_access_counts, try_visible_mask, visible_mask,
};
use sidereon_core::astro::frames::transforms::{
    itrs_to_topocentric, itrs_to_topocentric_skyfield, GeodeticStationKm,
};
use sidereon_core::astro::passes::LookAngle;
use sidereon_core::dop::{dop, line_of_sight_from_az_el_deg, DopError, LineOfSight};
use sidereon_core::error_metrics::{horizontal_radius_at, spherical_radius_at, vertical_radius_at};
use sidereon_core::frame::{geodetic_to_itrf, Wgs84Geodetic};
use sidereon_core::geometry::{
    dop_at_epoch, visible_at_elevation_mask, DopOptions, VisibilityOptions,
};
use sidereon_core::integrity::{erfc_inv, normal_q, normal_q_inv};
use sidereon_core::observables::{ObservableEphemerisSource, ObservableState, ObservablesError};
use sidereon_core::quality::{
    chi2_inv, chi2_inv_accurate, chi2_inv_cephes, chi2_isf_accurate, raim, RaimInput, RaimOptions,
    RaimWeights,
};
use sidereon_core::rtk::{apply_elevation_mask, ElevationMaskEpoch};
use sidereon_core::{GnssSatelliteId, GnssSystem};
use std::collections::BTreeMap;

struct FixedGeometrySource(BTreeMap<GnssSatelliteId, [f64; 3]>);

#[test]
fn chi_square_extended_tails_match_mpmath() {
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/chi2_extended_mpmath.json")).unwrap();
    for case in fixture["cases"].as_array().unwrap() {
        let p = case["p"].as_str().unwrap().parse::<f64>().unwrap();
        let dof = case["dof"].as_u64().unwrap() as usize;
        for (name, actual) in [
            ("ppf", chi2_inv_accurate(p, dof)),
            ("isf", chi2_isf_accurate(p, dof)),
        ] {
            let expected = case[name].as_str().unwrap().parse::<f64>().unwrap();
            let actual = actual.unwrap_or_else(|error| panic!("{name} p={p} dof={dof}: {error:?}"));
            // Four rounding stages in the gamma tail and its inverse density
            // correction, plus final bracket selection, allow eight ulps.
            assert!(
                actual.is_finite() && actual.to_bits().abs_diff(expected.to_bits()) <= 8,
                "{name} p={p} dof={dof}: {actual} != {expected} ({} ulps)",
                actual.to_bits().abs_diff(expected.to_bits())
            );
        }
    }
}

#[test]
fn chi_square_lower_tail_series_switches_are_monotone() {
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/chi2_extended_mpmath.json")).unwrap();
    for switch in fixture["lower_tail_series_switches"].as_array().unwrap() {
        let p: f64 = switch["p"].as_str().unwrap().parse().unwrap();
        let dof = switch["dof"].as_u64().unwrap() as usize;
        let mut previous = 0.0;
        for index in -128..=128 {
            let probability = f64::from_bits(p.to_bits().checked_add_signed(index).unwrap());
            let actual = chi2_inv_accurate(probability, dof).unwrap();
            assert!(actual >= previous, "dof={dof} p={probability}");
            previous = actual;
        }
    }
}

#[test]
fn chi_square_tail_equation_switches_are_monotone() {
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/chi2_extended_mpmath.json")).unwrap();
    for switch in fixture["equation_switches"].as_array().unwrap() {
        let p: f64 = switch["p"].as_str().unwrap().parse().unwrap();
        let dof = switch["dof"].as_u64().unwrap() as usize;
        // Check both directions at each equation boundary and its 1-p
        // mirror, including all 513 adjacent inputs rather than a step size
        // that could jump over a one-ulp reversal.
        for (name, inverse, increasing) in [
            (
                "ppf",
                chi2_inv_accurate
                    as fn(f64, usize) -> Result<f64, sidereon_core::quality::QualityError>,
                true,
            ),
            (
                "isf",
                chi2_isf_accurate
                    as fn(f64, usize) -> Result<f64, sidereon_core::quality::QualityError>,
                false,
            ),
        ] {
            let mut previous = if increasing { 0.0 } else { f64::INFINITY };
            for index in -256..=256 {
                let probability = f64::from_bits(p.to_bits().checked_add_signed(index).unwrap());
                if !(0.0..1.0).contains(&probability) || probability == 0.0 {
                    continue;
                }
                let actual = inverse(probability, dof).unwrap();
                assert!(
                    if increasing {
                        actual >= previous
                    } else {
                        actual <= previous
                    },
                    "{name} dof={dof} p={probability}: {previous} -> {actual}"
                );
                previous = actual;
            }
        }
    }
}

#[test]
fn chi_square_upper_tail_switch_selects_mpmath_endpoint() {
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/chi2_extended_mpmath.json")).unwrap();
    for case in fixture["equation_switch_roots"].as_array().unwrap() {
        let p: f64 = case["p"].as_str().unwrap().parse().unwrap();
        let dof = case["dof"].as_u64().unwrap() as usize;
        let expected: f64 = case["upper_endpoint"].as_str().unwrap().parse().unwrap();
        // The compensated inverse selects the upper adjacent endpoint. These
        // independent 90-digit roots distinguish that contract from nearest
        // rounding and from either incorrectly normalized tail equation.
        assert_eq!(
            chi2_isf_accurate(p, dof).unwrap().to_bits(),
            expected.to_bits(),
            "dof={dof} p={p}"
        );
    }
}

impl ObservableEphemerisSource for FixedGeometrySource {
    fn observable_state_at_j2000_s(
        &self,
        satellite: GnssSatelliteId,
        _epoch_j2000_s: f64,
    ) -> Result<ObservableState, ObservablesError> {
        Ok(ObservableState {
            position_ecef_m: self.0[&satellite],
            clock_s: Some(0.0),
        })
    }
}

#[test]
fn dop_at_epoch_filters_an_explicit_below_horizon_satellite() {
    let receiver = [6_378_137.0, 0.0, 0.0];
    let range = 22_000_000.0;
    let geometry = [
        (45.0_f64, 0.0_f64),
        (50.0, 90.0),
        (55.0, 180.0),
        (60.0, 270.0),
        (-5.0, 45.0),
    ];
    let satellites: Vec<_> = (1..=5)
        .map(|prn| GnssSatelliteId::new(GnssSystem::Gps, prn).unwrap())
        .collect();
    let states = satellites
        .iter()
        .zip(geometry)
        .map(|(&sat, (elevation, azimuth))| {
            let el = elevation.to_radians();
            let az = azimuth.to_radians();
            let los = [
                libm::sin(el),
                libm::cos(el) * libm::sin(az),
                libm::cos(el) * libm::cos(az),
            ];
            (sat, std::array::from_fn(|i| receiver[i] + range * los[i]))
        })
        .collect();
    let source = FixedGeometrySource(states);
    let mut options = DopOptions::default();
    options.visibility = VisibilityOptions::default();
    options.visibility.elevation_mask_deg = 10.0;
    let result = dop_at_epoch(
        &source,
        &satellites,
        Some(&satellites),
        receiver,
        0.0,
        &options,
    )
    .unwrap();
    assert_eq!(result.satellites, satellites[..4]);
}

const RTKLIB: &str = include_str!("fixtures/rtklib_integrity_geometry.json");
const PYTHON: &str = include_str!("fixtures/integrity_quality_scipy_skyfield.json");
const NORMAL_TAIL: &str = include_str!("fixtures/normal_tail_scipy.json");
const PNTPOS: &str = include_str!("fixtures/rtklib_pntpos_wrapper_real_epoch.json");

fn number(v: &Value) -> f64 {
    v.as_f64()
        .unwrap_or_else(|| v.as_str().expect("decimal string").parse().expect("f64"))
}

fn close(actual: f64, expected: f64, tolerance: f64, label: &str) {
    assert!((actual - expected).abs() <= tolerance,
        "{label}: actual={actual:.17e} expected={expected:.17e} delta={:.3e} tolerance={tolerance:.3e}",
        (actual - expected).abs());
}

#[test]
fn rebuilt_rtklib_wrapper_preserves_satellite_ids_and_intermediates() {
    let doc: Value = serde_json::from_str(PNTPOS).unwrap();
    assert_eq!(
        doc["provenance"]["commit"],
        "75a2e56275485b21a67bd35bc94bbeb8936e1a74"
    );
    assert_eq!(doc["stat"], 1);
    assert!(doc["ns"].as_u64().unwrap() >= 5);
    let satellites = doc["satellites"].as_array().unwrap();
    assert!(satellites.iter().all(|sat| {
        let id = sat["id"].as_str().unwrap();
        !id.is_empty()
    }));
    assert!(satellites
        .iter()
        .any(|sat| sat["id"] == "G05" && sat["vsat"] == 1));
    let rows = doc["rows"].as_array().unwrap();
    assert_eq!(rows.len(), doc["nv"].as_u64().unwrap() as usize);
    assert!(rows
        .iter()
        .all(|row| row["h"].as_array().unwrap().len() == 9));
}

#[test]
fn chi2_inverse_matches_scipy_grid() {
    let decode = |value: &Value| {
        f64::from_bits(u64::from_str_radix(value.as_str().expect("binary64"), 16).unwrap())
    };
    let doc: Value = serde_json::from_str(PYTHON).expect("fixture");
    for case in doc["chi2_cases"].as_array().expect("cases") {
        let p = decode(&case["p_bits"]);
        let k = case["dof"].as_u64().expect("dof") as usize;
        let expected = decode(&case["ppf_bits"]);
        let actual = chi2_inv(p, k).expect("chi2 inverse");
        assert_eq!(actual.to_bits(), expected.to_bits(), "p={p} k={k}");
        assert_eq!(
            chi2_inv_cephes(p, k).expect("chi2 cephes").to_bits(),
            expected.to_bits(),
            "cephes p={p} k={k}"
        );
    }
}

#[test]
fn chi2_dof1_dense_lower_tail_matches_mpmath() {
    let doc: Value = serde_json::from_str(PYTHON).expect("fixture");
    for case in doc["chi2_dof1_lower_tail"].as_array().expect("cases") {
        let p = number(&case["p"]);
        let expected = number(&case["ppf"]);
        let actual = chi2_inv_accurate(p, 1).expect("chi2 inverse");
        // For x = 2 erf_inv(p)^2, p^2, the two correction products, their
        // additions, and the final product contribute at most six rounded
        // operations; six ulps is the corresponding outward error bound.
        let tolerance = 6.0 * (f64::from_bits(expected.to_bits() + 1) - expected);
        close(actual, expected, tolerance, &format!("p={p}"));
    }
}

#[test]
fn chi2_dof1_dense_upper_tail_matches_mpmath() {
    let doc: Value = serde_json::from_str(PYTHON).expect("fixture");
    for case in doc["chi2_dof1_upper_tail"].as_array().expect("cases") {
        let p = number(&case["p"]);
        let expected = number(&case["isf"]);
        let actual = chi2_isf_accurate(p, 1).expect("chi2 inverse survival");
        // AS 241 evaluates one normal quantile followed by one multiplication;
        // eight ulps cover its documented binary64 polynomial error and squaring.
        let tolerance = 8.0 * (f64::from_bits(expected.to_bits() + 1) - expected);
        close(actual, expected, tolerance, &format!("p={p}"));
    }
}

#[test]
fn chi2_general_tails_match_mpmath_to_few_ulps() {
    let doc: Value = serde_json::from_str(PYTHON).expect("fixture");
    for case in doc["chi2_mpmath_grid"].as_array().expect("cases") {
        let p = number(&case["p"]);
        let dof = case["dof"].as_u64().unwrap() as usize;
        for (actual, key) in [
            (chi2_inv_accurate(p, dof).unwrap(), "ppf"),
            (chi2_isf_accurate(p, dof).unwrap(), "isf"),
        ] {
            let expected = number(&case[key]);
            let ulp = if expected == 0.0 {
                f64::from_bits(1)
            } else {
                f64::from_bits(expected.to_bits() + 1) - expected
            };
            // The continued fraction/series uses at most sixteen rounded
            // recurrence terms near the branch, followed by a density and a
            // safeguarded Newton update; two ulps per stage gives 32 ulps.
            close(
                actual,
                expected,
                32.0 * ulp,
                &format!("{key} p={p} dof={dof}"),
            );
        }
    }
}

#[test]
fn chi2_dof1_is_accurate_and_monotone_across_the_series_switch() {
    let doc: Value = serde_json::from_str(PYTHON).expect("fixture");
    let mut previous = 0.0;
    for case in doc["chi2_dof1_switch"].as_array().expect("switch cases") {
        let p = number(&case["p"]);
        let expected = number(&case["ppf"]);
        let actual = chi2_inv_accurate(p, 1).unwrap();
        let ulp = f64::from_bits(expected.to_bits() + 1) - expected;
        close(actual, expected, 4.0 * ulp, &format!("p={p}"));
        assert!(actual > previous);
        previous = actual;
    }
    let mut previous = chi2_inv_accurate(1.0e-6, 1).unwrap();
    for index in 1..=20_000 {
        let p = 1.0e-6 + index as f64 * (0.5 - 1.0e-6) / 20_000.0;
        let actual = chi2_inv_accurate(p, 1).unwrap();
        assert!(actual > previous, "p={p}");
        previous = actual;
    }
}

fn binary64(value: &Value) -> f64 {
    f64::from_bits(u64::from_str_radix(value.as_str().expect("binary64 bits"), 16).expect("hex"))
}

#[test]
fn normal_tail_matches_scipy_norm_sf_bits() {
    // SciPy 1.18 norm.sf(x) is Cephes ndtr(-x), built with contraction off
    // and the portable libm shim. Above x of about 37.68 Cephes erfc returns
    // zero before forming its subnormal tail; that zero is the reference's.
    let doc: Value = serde_json::from_str(NORMAL_TAIL).expect("fixture");
    let cases = doc["normal_sf_cases"].as_array().expect("normal_sf_cases");
    assert!(cases.len() > 700);
    for case in cases {
        let x = binary64(&case["x_bits"]);
        let expected = binary64(&case["sf_bits"]);
        let actual = normal_q(x);
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "norm.sf({x:e}): actual={actual:e} expected={expected:e}"
        );
    }
}

#[test]
fn normal_tail_inverse_matches_scipy_norm_isf_bits() {
    // SciPy 1.18 norm.isf(p) is Cephes -ndtri(p) * 1 + 0, so +0.0 at 0.5.
    let doc: Value = serde_json::from_str(NORMAL_TAIL).expect("fixture");
    let cases = doc["normal_isf_cases"]
        .as_array()
        .expect("normal_isf_cases");
    assert!(cases.len() > 300);
    for case in cases {
        let p = binary64(&case["p_bits"]);
        let expected = binary64(&case["isf_bits"]);
        let actual = normal_q_inv(p).expect("probability in (0, 1)");
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "norm.isf({p:e}): actual={actual:e} expected={expected:e}"
        );
    }
}

#[test]
fn erfc_inverse_matches_scipy_erfcinv_bits() {
    // SciPy 1.18 erfcinv(y) is Cephes -ndtri(0.5 * y) * M_SQRT1_2, over the
    // decade tails to 1e-300, the grid near one and the grid near two.
    let doc: Value = serde_json::from_str(NORMAL_TAIL).expect("fixture");
    let cases = doc["erfcinv_cases"].as_array().expect("erfcinv_cases");
    assert!(cases.len() > 500);
    let mut recovered = 0;
    for case in cases {
        let y = binary64(&case["y_bits"]);
        let expected = binary64(&case["erfcinv_bits"]);
        let actual = erfc_inv(y).expect("y in (0, 2)");
        if expected.is_finite() {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "erfcinv({y:e}): actual={actual:e} expected={expected:e}"
            );
        } else {
            // Only the least subnormal halves to zero, where Cephes ndtri(0)
            // is -inf; erfc_inverse_recovers_where_scipy_saturates checks it.
            assert_eq!(y.to_bits(), 1, "erfcinv({y:e}) = {expected}");
            assert!(actual.is_finite());
            recovered += 1;
        }
    }
    assert_eq!(recovered, 1);
}

#[test]
fn erfc_inverse_recovers_where_scipy_saturates() {
    // At y = 2^-1074, 0.5 * y rounds to zero and SciPy's erfcinv returns
    // +inf (pinned in erfc_inverse_matches_scipy_erfcinv_bits). The crate
    // solves log(erfc(x)) = log(y) by Newton steps on the continued fraction
    // instead; no reference computes this value, so it is checked against
    // the 400-digit mpmath root rounded to binary64.
    //
    // Bound, at x near 27.2 (ulp 2^-48) where d log(erfc(x)) / dx is about
    // -2x - 1/x = -54.4:
    // - log(y) is correctly rounded, within 2^-44 of -744.4: 0.29 ulp in x;
    // - the continued-fraction logarithm rounds x * x and three sums of
    //   magnitude below 1024 (2^-44 each): 4 * 2^-44 / 54.4 = 1.2 ulp in x;
    //   the logarithms of h, x * x and pi, and h itself, add less than 2^-48
    //   to it, below 0.02 ulp in x;
    // - the converged Newton update rounds once: 0.5 ulp;
    // - the mpmath value is rounded to nearest: 0.5 ulp.
    // The total, 2.5 ulps, allows three units in the last place.
    let doc: Value = serde_json::from_str(NORMAL_TAIL).expect("fixture");
    let y = f64::from_bits(1);
    let reference = doc["erfcinv_cases"]
        .as_array()
        .expect("erfcinv_cases")
        .iter()
        .find(|case| binary64(&case["y_bits"]) == y)
        .expect("least subnormal case");
    assert_eq!(binary64(&reference["erfcinv_bits"]), f64::INFINITY);
    let doc: Value = serde_json::from_str(PYTHON).expect("mpmath fixture");
    let expected = doc["erfc_inv_grid"]
        .as_array()
        .expect("erfc_inv_grid")
        .iter()
        .find(|case| number(&case["y"]) == y)
        .map(|case| number(&case["value"]))
        .expect("mpmath least subnormal case");
    let actual = erfc_inv(y).expect("finite inverse");
    let ulps = actual.to_bits().abs_diff(expected.to_bits());
    assert!(
        ulps <= 3,
        "erfc_inv({y:e}) = {actual:e}, mpmath {expected:e}, {ulps} ulps"
    );
}

#[test]
fn one_dimensional_radii_use_scipy_erfcinv_bits() {
    let doc: Value = serde_json::from_str(NORMAL_TAIL).expect("fixture");
    let cases = doc["erfcinv_cases"].as_array().expect("erfcinv_cases");
    let covariance = [[1.0, 0.0, 0.0], [0.0; 3], [0.0; 3]];
    for probability in [0.5, 0.68, 0.75, 0.95, 0.99, 0.999] {
        let y = 1.0 - probability;
        let case = cases
            .iter()
            .find(|case| binary64(&case["y_bits"]) == y)
            .expect("erfcinv radius quantile");
        // A unit-variance, one-dimensional Gaussian radius is sqrt(2)
        // times the inverse complementary error function at 1 - p.
        let expected = core::f64::consts::SQRT_2 * binary64(&case["erfcinv_bits"]);
        let vertical = vertical_radius_at(1.0, probability).unwrap();
        let horizontal = horizontal_radius_at(covariance, probability).unwrap();
        let spherical = spherical_radius_at(covariance, probability).unwrap();
        assert_eq!(
            vertical.to_bits(),
            expected.to_bits(),
            "vertical p={probability}"
        );
        assert_eq!(
            horizontal.radius_m.to_bits(),
            expected.to_bits(),
            "horizontal p={probability}"
        );
        assert_eq!(
            spherical.radius_m.to_bits(),
            expected.to_bits(),
            "spherical p={probability}"
        );
    }
}

#[test]
fn inverse_tail_boundaries_never_return_nan() {
    for p in [
        f64::NEG_INFINITY,
        -1.0,
        -0.0,
        0.0,
        1.0,
        2.0,
        f64::INFINITY,
        f64::NAN,
    ] {
        assert_eq!(normal_q_inv(p), None);
    }
    for y in [
        f64::NEG_INFINITY,
        -1.0,
        -0.0,
        0.0,
        2.0,
        3.0,
        f64::INFINITY,
        f64::NAN,
    ] {
        assert_eq!(erfc_inv(y), None);
    }
    assert!(chi2_isf_accurate(f64::from_bits(1), 1).unwrap().is_finite());
}

#[test]
fn chi2_inverse_matches_rtklib_threshold_table() {
    let doc: Value = serde_json::from_str(RTKLIB).expect("fixture");
    for (index, threshold) in doc["chisqr_alpha_0_001"]
        .as_array()
        .expect("table")
        .iter()
        .enumerate()
        .take(41)
    {
        let scipy_equivalent = chi2_inv(0.999, index + 1).expect("chi2 inverse");
        // RTKLIB publishes this table rounded to 3 significant decimal digits
        // (and later entries to integer units), so half a displayed unit is the
        // oracle's intrinsic quantisation tolerance.
        let expected = number(threshold);
        let tolerance = if index < 59 { 0.05 } else { 0.5 };
        close(
            scipy_equivalent,
            expected,
            tolerance,
            &format!("RTKLIB dof {}", index + 1),
        );
    }
}

#[test]
fn raim_exact_chi_square_rejection_documents_demo5_difference() {
    let doc: Value = serde_json::from_str(RTKLIB).expect("fixture");
    let rtklib_rejection_active = doc["valsol_chisqr_rejection_active"]
        .as_bool()
        .expect("harness decision");
    assert!(!rtklib_rejection_active);
    for (index, table) in doc["chisqr_alpha_0_001"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let dof = index + 1;
        let exact = chi2_inv(0.999, dof).unwrap();
        let statistic = 0.5 * (number(table) + exact);
        let n = dof + 4;
        let mut residuals = vec![0.0; n];
        residuals[0] = statistic.sqrt();
        let mut options = RaimOptions::default();
        options.p_fa = 0.001;
        options.weights = RaimWeights::Unit;
        options.n_systems = Some(1);
        let result = raim(
            &RaimInput {
                used_sats: (0..n).map(|i| format!("G{:03}", i + 1)).collect(),
                residuals_m: residuals,
                variances_m2: None,
            },
            &options,
        )
        .unwrap();
        // Sidereon keeps the exact chi-square rejection active. RTKLIB demo5
        // computes the warning but comments out the rejecting return.
        assert_eq!(
            result.fault_detected,
            statistic > exact,
            "dof={dof} table={table} exact={exact} statistic={statistic}"
        );
        assert!(!rtklib_rejection_active);
    }
}

#[test]
fn default_dop_against_rtklib() {
    let doc: Value = serde_json::from_str(RTKLIB).expect("fixture");
    let receiver = Wgs84Geodetic::new(0.7, -1.2, 50.0).expect("receiver");
    for case in doc["dop_cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("name");
        if matches!(
            name,
            "near_singular"
                | "rank_deficient_cone"
                | "receiver_coplanar"
                | "two_coincident_of_four"
        ) {
            continue;
        }
        let mask = number(&case["mask_deg"]);
        let pairs = case["azel_deg"].as_array().expect("azel");
        let los: Vec<_> = pairs
            .iter()
            .filter_map(|pair| {
                let pair = pair.as_array().expect("pair");
                let el = number(&pair[1]);
                (el >= mask && el > 0.0).then(|| {
                    line_of_sight_from_az_el_deg(number(&pair[0]), el, receiver).expect("los")
                })
            })
            .collect();
        let result = dop(&los, &vec![1.0; los.len()], receiver);
        if los.len() < 4 {
            assert_eq!(result, Err(DopError::TooFewSatellites), "{name}");
            continue;
        }
        let actual = result.expect("dop");
        let expected = case["dop"].as_array().expect("dop values");
        // RTKLIB `dops` forms local ENU rows from azimuth and elevation and
        // inverts with its scaled-pivot LU. The default forms ECEF rows and
        // inverts as NumPy's `linalg.inv` does (`DGESV`), so the two differ by
        // rounding. The tolerance is permitted because a separate `to_bits`
        // test pins this path to a second reference, NumPy with netlib LAPACK:
        // `dop::tests::dop_matches_numpy_netlib_bits`. (`dop_matches_rtklib_dops`
        // pins `dop_rtklib`, a different path.) 2e-12 covers trig rounding
        // plus the two fixed 4x4 operation orders.
        for (label, got, want) in [
            ("gdop", actual.gdop, number(&expected[0])),
            ("pdop", actual.pdop, number(&expected[1])),
            ("hdop", actual.hdop, number(&expected[2])),
            ("vdop", actual.vdop, number(&expected[3])),
        ] {
            close(
                got,
                want,
                2e-12 * want.abs().max(1.0),
                &format!("{name} {label}"),
            );
        }
    }
}

#[test]
fn dop_matches_rtklib_dops() {
    let document: Value = serde_json::from_str(include_str!("fixtures/rtklib_dops.json")).unwrap();
    rtklib_provenance::assert_provenance(
        &document,
        "75a2e56275485b21a67bd35bc94bbeb8936e1a74",
        "fixtures-generators/generate_rtklib_dops_and_ocean_loading.sh",
        false,
    );

    let value =
        |bits: &Value| f64::from_bits(u64::from_str_radix(bits.as_str().unwrap(), 16).unwrap());
    for case in document["dop_cases"].as_array().unwrap() {
        let angles: Vec<_> = case["azel_rad_bits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|pair| [value(&pair[0]), value(&pair[1])])
            .collect();
        let mask = value(&case["mask_rad_bits"]);
        let result = sidereon_core::geometry::dop_rtklib(&angles, mask);
        let actual = [result.gdop, result.pdop, result.hdop, result.vdop];
        let expected = core::array::from_fn(|i| value(&case["dop_bits"][i]).to_bits());
        assert_eq!(actual.map(f64::to_bits), expected, "{}", case["name"]);
    }
}

/// Lines of sight of the RTKLIB `dops` case `name`, with its RTKLIB DOPs.
fn rtklib_dop_case(name: &str, receiver: Wgs84Geodetic) -> (Vec<LineOfSight>, Vec<f64>) {
    let doc: Value = serde_json::from_str(RTKLIB).expect("fixture");
    let case = doc["dop_cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("RTKLIB case {name}"));
    let los = case["azel_deg"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| {
            let p = p.as_array().unwrap();
            line_of_sight_from_az_el_deg(number(&p[0]), number(&p[1]), receiver).unwrap()
        })
        .collect();
    let dops = case["dop"]
        .as_array()
        .expect("DOP vector")
        .iter()
        .map(number)
        .collect();
    (los, dops)
}

fn parse_hex_float(s: &str) -> f64 {
    let (sign, body) = s.strip_prefix('-').map_or((1.0, s), |rest| (-1.0, rest));
    let body = body.strip_prefix("0x").expect("hex float");
    let (mantissa, exponent) = body.split_once('p').expect("hex exponent");
    let exponent: i32 = exponent.parse().expect("hex exponent");
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let digits = u64::from_str_radix(&format!("{whole}{fraction}"), 16).expect("hex digits");
    let shift = exponent - 4 * i32::try_from(fraction.len()).expect("hex digits");
    sign * libm::scalbn(digits as f64, shift)
}

/// The NumPy reference case `name` from the `list` array of
/// `dop_golden.json` (`fixtures-generators/generate_dop.py`), after checking
/// that its lines of sight are `los` bit for bit.
fn numpy_dop_case(list: &str, name: &str, los: &[LineOfSight]) -> Value {
    let doc: Value =
        serde_json::from_str(include_str!("fixtures/dop_golden.json")).expect("dop_golden.json");
    let case = doc[list]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("{list} case {name}"))
        .clone();
    let want = case["inputs"]["los_ecef"].as_array().expect("los_ecef");
    assert_eq!(want.len(), los.len(), "{name}");
    for (line, want) in los.iter().zip(want) {
        for (got, want) in [line.e_x, line.e_y, line.e_z]
            .into_iter()
            .zip(want.as_array().unwrap())
        {
            let want = parse_hex_float(want.as_str().unwrap());
            assert_eq!(got.to_bits(), want.to_bits(), "{name} line of sight");
        }
    }
    case
}

#[test]
fn dop_near_singular_documents_rtklib_rounding_noise() {
    let receiver = Wgs84Geodetic::new(0.7, -1.2, 50.0).unwrap();
    let (los, rtklib_dop) = rtklib_dop_case("near_singular", receiver);
    let rtklib_rounding_artifact = rtklib_dop.iter().copied().fold(0.0_f64, f64::max);
    assert!(rtklib_rounding_artifact.is_finite() && rtklib_rounding_artifact > 1.0e7);
    // This RTKLIB assertion documents only its finite rounding artifact; it
    // does not attest a meaningful DOP at condition number about 3e35.
    //
    // The rounded ECEF rows have exact rank 4, so the DOP is defined. NumPy's
    // DGESV inverse of the normal matrix has negative variances, so the
    // reference has no DOP, and `dop` takes the column-scaled QR solve of the
    // weighted design. `dop::tests::dop_recovers_where_the_numpy_inverse_has_negative_variances`
    // pins its bits on these lines of sight.
    let case = numpy_dop_case("recovery_cases", "rtklib_near_singular", &los);
    assert!(case["expect"]["numpy_dop_variances"]
        .as_array()
        .unwrap()
        .iter()
        .any(|v| parse_hex_float(v.as_str().unwrap()) < 0.0));
    let engine = dop(&los, &[1.0; 4], receiver).expect("full-rank rows have a DOP");
    assert!([
        engine.gdop,
        engine.pdop,
        engine.hdop,
        engine.vdop,
        engine.tdop
    ]
    .iter()
    .all(|value| value.is_finite() && *value > 0.0));
}

/// Two identical rounded lines of sight leave three distinct rows, rank 3:
/// no DOP exists, and RTKLIB returns zeros.
#[test]
fn rank_deficient_dop_is_singular_where_rtklib_returns_zero() {
    let receiver = Wgs84Geodetic::new(0.7, -1.2, 50.0).unwrap();
    let (los, rtklib_dop) = rtklib_dop_case("two_coincident_of_four", receiver);
    assert!(rtklib_dop.iter().all(|&x| x == 0.0));
    assert_eq!(los[0], los[1]);
    assert_eq!(dop(&los, &[1.0; 4], receiver), Err(DopError::Singular));
}

/// A constant-elevation cone and a horizon-only geometry have rank-deficient
/// exact designs, and RTKLIB's ENU LU meets a zero pivot and returns zeros.
/// Rounding the lines of sight into ECEF leaves rows of exact rank 4, so the
/// DOP of these inputs is defined, and DGESV meets no zero pivot. The default
/// returns NumPy's bits. They are rounding noise: mpmath puts the exact GDOPs
/// of these binary64 inputs near 6.3e16 and 1.9e16, against NumPy's 8.2e7 and
/// 9.9e7. That finite rounding is the reference's result, and the default
/// keeps it.
#[test]
fn rounded_rank_deficient_rtklib_geometries_take_numpy_dop() {
    let receiver = Wgs84Geodetic::new(0.7, -1.2, 50.0).unwrap();
    for (rtklib_name, numpy_name) in [
        ("rank_deficient_cone", "rtklib_rank_deficient_cone"),
        ("receiver_coplanar", "rtklib_receiver_coplanar"),
    ] {
        let (los, rtklib_dop) = rtklib_dop_case(rtklib_name, receiver);
        assert!(rtklib_dop.iter().all(|&x| x == 0.0), "{rtklib_name}");
        let case = numpy_dop_case("cases", numpy_name, &los);
        let engine = dop(&los, &vec![1.0; los.len()], receiver).expect("full-rank rows");
        for (label, got) in [
            ("gdop", engine.gdop),
            ("pdop", engine.pdop),
            ("hdop", engine.hdop),
            ("vdop", engine.vdop),
            ("tdop", engine.tdop),
        ] {
            let want = parse_hex_float(case["expect"][label].as_str().unwrap());
            assert_eq!(got.to_bits(), want.to_bits(), "{rtklib_name} {label}");
        }
    }
}

#[test]
fn dop_scales_by_inverse_square_root_of_uniform_weight() {
    let receiver =
        Wgs84Geodetic::new(45.0_f64.to_radians(), (-75.0_f64).to_radians(), 0.0).unwrap();
    let azel = [
        (5.0, 25.0),
        (80.0, 35.0),
        (155.0, 55.0),
        (235.0, 40.0),
        (310.0, 65.0),
    ];
    let los: Vec<_> = azel
        .into_iter()
        .map(|(a, e)| line_of_sight_from_az_el_deg(a, e, receiver).unwrap())
        .collect();
    let oracle = 4.083_875_830_911_294;
    for scale in [1.0, 1e-80, 1e-200, 1e80] {
        let scaled = dop(&los, &[scale; 5], receiver).unwrap();
        let expected = oracle / libm::sqrt(scale);
        close(
            scaled.gdop,
            expected,
            1e-12 * expected.abs(),
            &format!("scale={scale}"),
        );
    }
}

#[test]
fn elevation_boundaries_and_rtk_mask_match_rtklib_satazel() {
    let doc: Value = serde_json::from_str(RTKLIB).expect("fixture");
    let mut positions = BTreeMap::new();
    let receiver_ecef = geodetic_to_itrf(Wgs84Geodetic::new(0.7, -1.2, 50.0).unwrap())
        .unwrap()
        .as_array();
    for case in doc["satazel_cases"].as_array().unwrap() {
        let los = case["los_ecef"].as_array().unwrap();
        let sat = [
            receiver_ecef[0] + 20_000_000.0 * number(&los[0]),
            receiver_ecef[1] + 20_000_000.0 * number(&los[1]),
            receiver_ecef[2] + 20_000_000.0 * number(&los[2]),
        ];
        if case["name"] == "zenith" {
            positions.insert("zenith".to_string(), sat);
            positions.insert(
                "nadir".to_string(),
                [
                    receiver_ecef[0] - 20_000_000.0 * number(&los[0]),
                    receiver_ecef[1] - 20_000_000.0 * number(&los[1]),
                    receiver_ecef[2] - 20_000_000.0 * number(&los[2]),
                ],
            );
        }
    }
    assert!(visible_at_elevation_mask(10.0, 10.0));
    assert!(!visible_at_elevation_mask(
        f64::from_bits(10.0f64.to_bits() - 1),
        10.0
    ));
    let result = apply_elevation_mask(
        receiver_ecef,
        &[ElevationMaskEpoch {
            satellite_positions_m: positions,
        }],
        0.0,
    )
    .unwrap();
    assert!(result.epochs[0]
        .kept_satellite_ids
        .contains(&"zenith".to_string()));
    // RTKLIB dops uses `< elmin` (equal survives), while selsat in rtkpos.c and
    // pntpos residual screening use `< opt->elmin`; Sidereon likewise uses >=.
    assert_eq!(result.masked_satellite_ids, vec!["nadir"]);
    assert_eq!(result.epochs[0].kept_satellite_ids, vec!["zenith"]);
}

#[test]
fn ecef_angles_match_rtklib_satazel() {
    let document: Value = serde_json::from_str(include_str!("fixtures/rtklib_dops.json")).unwrap();
    let bits = |value: &Value| u64::from_str_radix(value.as_str().unwrap(), 16).unwrap();
    let ecef = |value: &Value| core::array::from_fn(|i| f64::from_bits(bits(&value[i])));
    for case in document["elevation_mask_cases"].as_array().unwrap() {
        let receiver = ecef(&case["receiver_ecef_m_bits"]);
        let satellite = ecef(&case["satellite_ecef_m_bits"]);
        let angles = sidereon_core::geometry::azimuth_elevation_rtklib(receiver, satellite);
        let expected = core::array::from_fn(|i| bits(&case["azel_rad_bits"][i]));
        assert_eq!(angles.map(f64::to_bits), expected);
    }
}

#[test]
fn shared_ecef_elevation_agrees_with_rtklib_satazel() {
    let doc: Value = serde_json::from_str(RTKLIB).unwrap();
    for case in doc["elevation_mask_cases"].as_array().unwrap() {
        let sat = case["satellite_ecef_m"].as_array().unwrap();
        let satellite = [number(&sat[0]), number(&sat[1]), number(&sat[2])];
        let station = GeodeticStationKm {
            latitude_deg: 0.7f64.to_degrees(),
            longitude_deg: (-1.2f64).to_degrees(),
            altitude_km: 0.05,
        };
        let (_, sidereon_el_deg, _) = itrs_to_topocentric(
            [
                satellite[0] / 1000.0,
                satellite[1] / 1000.0,
                satellite[2] / 1000.0,
            ],
            &station,
        )
        .unwrap();
        let rtklib_el_rad = number(&case["rtklib_el_rad"]);
        // coverage_angles_and_visibility_match_skyfield pins the public angles.
        // Allow the ENU and angle rounding plus the conditioning of RTKLIB's
        // asin, which amplifies error in normalized Up by 1/cos(elevation).
        close(
            sidereon_el_deg.to_radians(),
            rtklib_el_rad,
            f64::EPSILON * (16.0 + 2.0 / libm::cos(rtklib_el_rad)),
            "shared-ECEF elevation radians",
        );
    }
}

#[test]
fn exact_mask_boundary_documents_platform_libm_rounding() {
    let doc: Value = serde_json::from_str(RTKLIB).unwrap();
    let mut seen = [false; 2];
    let mut different_math_decision = false;
    for case in doc["elevation_mask_cases"].as_array().unwrap() {
        let rr = case["receiver_ecef_m"].as_array().unwrap();
        let sat = case["satellite_ecef_m"].as_array().unwrap();
        let receiver = [number(&rr[0]), number(&rr[1]), number(&rr[2])];
        let satellite = [number(&sat[0]), number(&sat[1]), number(&sat[2])];
        let threshold_deg = number(&case["mask_deg"]);
        assert!(visible_at_elevation_mask(threshold_deg, threshold_deg));
        let epoch = ElevationMaskEpoch {
            satellite_positions_m: BTreeMap::from([("sat".to_string(), satellite)]),
        };
        let kept = apply_elevation_mask(receiver, &[epoch], threshold_deg)
            .unwrap()
            .epochs[0]
            .kept_satellite_ids
            .clone();
        let expected = if case["portable_kept"].as_bool().unwrap() {
            vec!["sat".to_string()]
        } else {
            Vec::new()
        };
        // Both decisions are generated by executing RTKLIB on these exact
        // ECEF inputs, once with platform math and once with Rust libm.
        // No inferred ulp envelope can excuse an incorrect portable decision.
        assert_eq!(kept, expected, "mask {threshold_deg}");
        seen[usize::from(kept.is_empty())] = true;
        different_math_decision |= case["platform_kept"] != case["portable_kept"];
        for implementation in ["platform", "portable"] {
            let elevation = number(&case[format!("{implementation}_ecef_elevation_rad")]);
            assert_eq!(
                elevation >= number(&case["mask_rad"]),
                case[format!("{implementation}_kept")].as_bool().unwrap(),
                "{implementation} fixture comparison"
            );
        }
    }
    assert!(
        seen.into_iter().all(|value| value),
        "both acceptance and rejection exercised"
    );
    assert!(different_math_decision, "one-ulp math boundary exercised");
}

#[test]
fn elevation_mask_accepts_negative_and_zero_thresholds() {
    let doc: Value = serde_json::from_str(RTKLIB).expect("fixture");
    let case = &doc["satazel_cases"][0];
    let pos = case["pos_rad_m"].as_array().unwrap();
    let receiver_position = geodetic_to_itrf(
        Wgs84Geodetic::new(number(&pos[0]), number(&pos[1]), number(&pos[2])).unwrap(),
    )
    .unwrap();
    let receiver = [
        receiver_position.x_m,
        receiver_position.y_m,
        receiver_position.z_m,
    ];
    let los = case["los_ecef"].as_array().unwrap();
    let satellite = [
        receiver[0] + 2.0e7 * number(&los[0]),
        receiver[1] + 2.0e7 * number(&los[1]),
        receiver[2] + 2.0e7 * number(&los[2]),
    ];
    let epoch = ElevationMaskEpoch {
        satellite_positions_m: BTreeMap::from([("sat".to_string(), satellite)]),
    };
    for mask in [-1.0, 0.0] {
        let result = apply_elevation_mask(receiver, std::slice::from_ref(&epoch), mask).unwrap();
        assert_eq!(result.epochs[0].kept_satellite_ids, vec!["sat"]);
    }
}

#[test]
fn elevation_weighting_drops_rows_below_the_horizon() {
    // Explicit satellite lists must still apply the configured mask; RTKLIB dops drops el <= 0.
    dop_at_epoch_filters_an_explicit_below_horizon_satellite();
}

#[test]
#[allow(deprecated)]
fn coverage_forms_without_a_result_refuse_what_the_checked_forms_refuse() {
    let look = || {
        Ok(LookAngle {
            azimuth_deg: 0.0,
            elevation_deg: 45.0,
            range_km: 1.0,
        })
    };
    let refuses = |call: &dyn Fn()| {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(call))
            .expect_err("invalid input is refused")
            .downcast_ref::<String>()
            .expect("message")
            .clone()
    };
    let grid = vec![vec![look()], vec![look()]];
    assert_eq!(visible_mask(&grid, 45.0), vec![vec![true], vec![true]]);
    assert_eq!(access_counts(&grid, 45.0), vec![2]);
    for threshold in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mask_error = try_visible_mask(&grid, threshold).unwrap_err();
        let count_error = try_access_counts(&grid, threshold).unwrap_err();
        assert!(refuses(&|| {
            visible_mask(&grid, threshold);
        })
        .ends_with(&mask_error.to_string()));
        assert!(refuses(&|| {
            access_counts(&grid, threshold);
        })
        .ends_with(&count_error.to_string()));
    }
    let ragged = vec![vec![look()], vec![look(), look()]];
    let count_error = try_access_counts(&ragged, 0.0).unwrap_err();
    assert!(refuses(&|| {
        access_counts(&ragged, 0.0);
    })
    .ends_with(&count_error.to_string()));
    assert_eq!(
        visible_mask(&ragged, 0.0),
        try_visible_mask(&ragged, 0.0).unwrap()
    );
}

#[test]
fn standalone_rtk_mask_requires_both_base_and_rover_to_pass() {
    let base = [6_378_137.0, 0.0, 0.0];
    let rover = [6_378_105.642_906_835, 19_999.967_224_386_01, 0.0];
    let satellite = [12_369_740.698_780_913, -22_205_870.510_222_178, 0.0];
    let epoch = ElevationMaskEpoch {
        satellite_positions_m: BTreeMap::from([("sat".to_string(), satellite)]),
    };
    assert_eq!(
        apply_elevation_mask(base, std::slice::from_ref(&epoch), 15.0)
            .unwrap()
            .epochs[0]
            .kept_satellite_ids,
        ["sat"]
    );
    assert!(
        apply_elevation_mask(rover, &[epoch], 15.0).unwrap().epochs[0]
            .kept_satellite_ids
            .is_empty()
    );
}

#[test]
fn coverage_angles_and_visibility_match_skyfield() {
    use sha2::{Digest, Sha256};

    let doc: Value = serde_json::from_str(PYTHON).unwrap();
    let provenance = &doc["provenance"];
    assert_eq!(
        provenance["refraction"].as_str(),
        Some("disabled (temperature_C=None, pressure_mbar=0.0)")
    );
    assert_eq!(provenance["skyfield_version"].as_str(), Some("1.55"));
    assert_eq!(
        provenance["skyfield_reference"].as_str(),
        Some(
            "skyfield.functions.mxv(GeographicPosition._R_latlon, \
             Distance(km=target).au - GeographicPosition.itrs_xyz.au), then \
             skyfield.functions.to_spherical, Angle.degrees and Distance.km"
        )
    );
    assert_eq!(
        provenance["skyfield_generator"].as_str(),
        Some("gen_skyfield_topocentric.py")
    );
    let generator = format!(
        "{:x}",
        Sha256::digest(include_bytes!("fixtures/gen_skyfield_topocentric.py"))
    );
    assert_eq!(
        provenance["skyfield_generator_sha256"].as_str(),
        Some(generator.as_str())
    );
    let math = &provenance["skyfield_math"];
    for (key, expected) in [
        ("numpy_version", "2.5.5"),
        ("numpy_c_args", "-ffp-contract=off"),
        ("numpy_cpp_args", "-ffp-contract=off"),
        ("flexiblas_version", "3.5.0"),
        ("netlib", "Reference BLAS/LAPACK 3.12.1"),
    ] {
        assert_eq!(math[key].as_str(), Some(expected), "{key}");
    }
    assert_eq!(math["numpy_cpu_baseline"], serde_json::json!([]));
    assert_eq!(math["numpy_cpu_dispatch"], serde_json::json!([]));
    assert_eq!(math["blas"], serde_json::json!(["FlexiBLAS NETLIB"]));
    let shim = &math["portable_math_shim"];
    assert_eq!(shim["crate"].as_str(), Some("geometry-oracle-math"));
    assert_eq!(shim["libm_version"].as_str(), Some("0.2.16"));
    for name in ["sin", "cos", "atan2", "hypot"] {
        assert!(
            shim["intercepted_functions"][name]
                .as_u64()
                .is_some_and(|count| count > 0),
            "{name} not served by the libm 0.2.16 shim"
        );
    }

    let from_bits =
        |value: &Value| f64::from_bits(u64::from_str_radix(value.as_str().unwrap(), 16).unwrap());
    let cases = doc["skyfield_cases"].as_array().unwrap();
    // Each mask has three targets: 1e-6 degrees below it, at it (the mask is
    // that target's Skyfield elevation) and 1e-6 degrees above it.
    let (triples, rest) = cases.as_chunks::<3>();
    assert_eq!((triples.len(), rest.len()), (3 * 8, 0));
    for triple in triples {
        let elevation = triple
            .each_ref()
            .map(|case| from_bits(&case["elevation_deg"]));
        let mask = triple.each_ref().map(|case| from_bits(&case["mask_deg"]));
        let visible = triple
            .each_ref()
            .map(|case| case["visible"].as_bool().unwrap());
        assert_eq!(mask[0].to_bits(), mask[2].to_bits());
        assert!(elevation[0] < mask[0]);
        assert_eq!(mask[1].to_bits(), elevation[1].to_bits());
        assert!((mask[1] - mask[0]).abs() < 1e-9);
        assert!(elevation[2] > mask[2]);
        assert_eq!(visible, [false, true, true]);
    }
    for case in cases {
        let station = &case["station_deg_km"];
        let station = GeodeticStationKm {
            latitude_deg: from_bits(&station[0]),
            longitude_deg: from_bits(&station[1]),
            altitude_km: from_bits(&station[2]),
        };
        let target = core::array::from_fn(|i| from_bits(&case["target_itrs_km"][i]));
        let (azimuth_deg, elevation_deg, range_km) =
            itrs_to_topocentric_skyfield(target, &station).unwrap();
        let public = itrs_to_topocentric(target, &station).unwrap();
        assert_eq!(
            [public.0, public.1, public.2].map(f64::to_bits),
            [azimuth_deg, elevation_deg, range_km].map(f64::to_bits),
        );
        for (label, actual) in [
            ("azimuth_deg", azimuth_deg),
            ("elevation_deg", elevation_deg),
            ("range_km", range_km),
        ] {
            let expected = from_bits(&case[label]);
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "{label}: {actual} != {expected}"
            );
        }
        let grid = vec![vec![Ok(LookAngle {
            azimuth_deg,
            elevation_deg,
            range_km,
        })]];
        let visible_at = |mask: f64| visible_mask(&grid, mask)[0][0];
        let mask = from_bits(&case["mask_deg"]);
        assert_eq!(visible_at(mask), case["visible"].as_bool().unwrap());
        assert!(visible_at(elevation_deg.next_down()));
        assert!(visible_at(elevation_deg));
        assert!(!visible_at(elevation_deg.next_up()));
    }
}
