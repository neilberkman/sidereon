//! GPS L1 single-point positioning with frozen satellite weights.
//!
//! Per-satellite terms, weighted residuals and two-point Jacobians are
//! compared bit for bit at each recorded state. The correction levels cover
//! geometry, clock and Sagnac in L0, ionosphere in L1, troposphere in L2, and
//! relativity in L3.
//!
//! The reference recipe omits the relativistic satellite clock term at every
//! level, including L3, on the premise that SP3 clocks include it; they leave it
//! to the user. Positioning applies the term RTKLIB `peph2pos` applies,
//! `-2 r·v / c²` (on the ZIM2 arc SPP was 18.9014 m RMS from truth without it,
//! 1.3145 m with it). These tests replay the recipe through the no-term path,
//! the SP3 clock as written ([`NoRelativityTerm`]), so they certify everything
//! except the term, and check at each family that the model with the term
//! differs from it by the term alone.
//!
//! The reference recipe also places each transmission epoch by the geometric light
//! time from the receiver's time tag, which leaves out the receiver clock offset
//! (30 km in these fixtures, so each satellite sits about 0.4 m along its track from
//! where the signal left it). Positioning places the epoch from the pseudorange as
//! RTKLIB `satposs` does and ranges it with `geodist`. The replay runs the recipe's
//! geometric model ([`SppModelRecipe::geometric_light_time_replay`]) and checks, at
//! the first recorded state and at the converged one, that the positioning model
//! differs from it through the transmission epoch alone
//! ([`test_support::assert_only_the_transmit_epoch_differs`]).
//!
//! The dense unbounded trust-region solution is compared bit for bit with netlib.

use std::path::PathBuf;

use serde_json::Value;

use super::test_support;
use super::{
    clock_systems, solve, solve_with_policy, Corrections, KlobucharCoeffs, ModelMet, Observation,
    RejectedSat, RejectionReason, RobustConfig, SatModelEnv, SolveInputs, SolvePolicy,
    SolvePolicyError, SppError, SppInputErrorKind, SppIonosphere, SppModelRecipe, SurfaceMet,
    TroposphereModel, C_M_S,
};
use crate::astro::math::least_squares::{jacobian_2point, Status, FD_REL_STEP_2POINT};
use crate::astro::math::robust::{huber_weight, mad_scale};
use crate::dop::{LineOfSight, PositionCovariance};
use crate::geometry_quality::ObservabilityTier;
use crate::id::{GnssSatelliteId, GnssSystem};
use crate::ionex::GalileoNequickCoeffs;
use crate::quality::{SolutionValidationError, SolutionValidationOptions};
use crate::rinex_nav::BroadcastStore;
use crate::rinex_obs::{pseudoranges, RinexObs, SignalPolicy};
use nalgebra::DVector;

// ---------------------------------------------------------------------------
// Hex (f64::to_bits) helpers, ULP distance, NaN guard, parser self-check.
// ---------------------------------------------------------------------------

/// Parse a `0x...` raw-bits literal (IEEE 754 binary64) to f64.
fn bits(s: &str) -> f64 {
    let s = s.trim();
    let hex = s
        .strip_prefix("0x")
        .or_else(|| s.strip_prefix("0X"))
        .unwrap_or_else(|| panic!("not a 0x bits literal: {s:?}"));
    let u = u64::from_str_radix(hex, 16).unwrap_or_else(|_| panic!("bad hex bits in {s:?}"));
    f64::from_bits(u)
}

/// ULP distance between two f64; NaN on either side reads as `u64::MAX` so it can
/// never masquerade as 0 ULP.
fn ulp_distance(a: f64, b: f64) -> u64 {
    if a.is_nan() || b.is_nan() {
        return u64::MAX;
    }
    ordered(a).abs_diff(ordered(b))
}

fn ordered(x: f64) -> i64 {
    let b = x.to_bits() as i64;
    if b < 0 {
        i64::MIN - b
    } else {
        b
    }
}

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn read_fixture(name: &str) -> Value {
    let raw =
        std::fs::read_to_string(fixture_path(name)).unwrap_or_else(|e| panic!("read {name}: {e}"));
    serde_json::from_str(&raw).unwrap_or_else(|e| panic!("parse {name}: {e}"))
}

fn sp3() -> crate::sp3::Sp3 {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3"
    );
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read SP3 fixture {path}: {e}"));
    crate::sp3::Sp3::parse(&bytes).expect("parse real IGS SP3")
}

/// The SP3 source through the no-term path: its clock as written, with no `peph2pos`
/// relativistic term. The external SPP reference recipe omits that term, so the trace
/// replay, the independent-solve agreement and the DOP agreement run through this path
/// and certify everything except the term. Positioning applies the term (on the ZIM2 arc
/// 18.9014 m RMS from truth without it, 1.3145 m with it); the RTKLIB formula test and
/// the ZIM2 truth test certify it, and [`assert_only_the_relativity_term_differs`]
/// checks that it is the only difference between the two paths.
struct NoRelativityTerm<'a>(&'a dyn super::EphemerisSource);

impl super::EphemerisSource for NoRelativityTerm<'_> {
    fn position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        super::EphemerisSource::position_clock_at_j2000_s(self.0, sat, t_j2000_s)
    }
}

/// At one state, the model with the `peph2pos` term differs from the no-term model only
/// by that term: the satellite clock is the no-term clock plus the term, bit for bit, at
/// the epoch the clock was evaluated; everything that does not depend on the clock is
/// bit-identical; and `p_hat` moves by `-c` times the term within 3 ulp of `p_hat`. The
/// clock enters `p_hat` as `((rho + b) - c·dt) + iono + tropo`, three rounded sums in
/// each model, so the difference of the two `p_hat`s carries up to three half-ulp
/// roundings from each side and the product `c·dt` no more than a half-ulp of its own,
/// which is far below `p_hat`'s ulp.
// The state is the model's own argument list plus a label.
#[allow(clippy::too_many_arguments)]
fn assert_only_the_relativity_term_differs(
    sp3: &dyn super::EphemerisSource,
    env: &SatModelEnv<'_>,
    sat: GnssSatelliteId,
    rx: [f64; 3],
    b: f64,
    p_meas: f64,
    klobuchar: &KlobucharCoeffs,
    label: &str,
) {
    let no_term = NoRelativityTerm(sp3);
    let no_term_env = SatModelEnv {
        eph: &no_term,
        receive_epoch: env.receive_epoch.clone(),
        ..*env
    };
    let with_term_env = SatModelEnv {
        eph: sp3,
        receive_epoch: env.receive_epoch.clone(),
        ..*env
    };
    let a = test_support::sat_model_for_test(&no_term_env, sat, rx, b, p_meas, klobuchar)
        .expect("no-term model");
    let w = test_support::sat_model_for_test(&with_term_env, sat, rx, b, p_meas, klobuchar)
        .expect("with-term model");
    assert_eq!(
        a.clock_epoch_j2000_s.to_bits(),
        w.clock_epoch_j2000_s.to_bits(),
        "{label}"
    );
    let super::ClockRelativity::Term(term) =
        super::EphemerisSource::clock_relativity_s(sp3, sat, w.clock_epoch_j2000_s)
    else {
        panic!("{label}: no peph2pos term");
    };
    assert_ne!(term, 0.0, "{label}: the term is not zero");
    assert_eq!(
        w.dt_sat_s.to_bits(),
        (a.dt_sat_s + term).to_bits(),
        "{label}: clock with the term"
    );
    for (name, x, y) in [
        ("rho", a.rho_m, w.rho_m),
        ("tau", a.tau_s, w.tau_s),
        ("el", a.el_rad, w.el_rad),
        ("iono", a.iono_m, w.iono_m),
        ("tropo", a.tropo_m, w.tropo_m),
    ] {
        assert_eq!(x.to_bits(), y.to_bits(), "{label}: {name}");
    }
    let ulp = f64::from_bits(a.p_hat_m.abs().to_bits() + 1) - a.p_hat_m.abs();
    let moved = (w.p_hat_m - a.p_hat_m) + C_M_S * term;
    assert!(
        moved.abs() <= 3.0 * ulp,
        "{label}: p_hat moved by {} where -c·term is {}",
        w.p_hat_m - a.p_hat_m,
        -C_M_S * term
    );
}

fn esbc_broadcast_store() -> BroadcastStore {
    let nav = std::fs::read_to_string(fixture_path("nav/ESBC00DNK_R_20201770000_01D_MN.rnx"))
        .expect("read ESBC broadcast NAV fixture");
    BroadcastStore::from_nav(&nav).expect("parse ESBC broadcast NAV")
}

fn esbc_first_epoch_inputs(initial_guess: [f64; 4]) -> (SolveInputs, [f64; 3]) {
    let obs_text = std::fs::read_to_string(fixture_path(
        "obs/ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx",
    ))
    .expect("read ESBC OBS fixture");
    let obs = RinexObs::parse(&obs_text).expect("parse ESBC OBS fixture");
    let truth = obs
        .header()
        .approx_position_m
        .expect("ESBC OBS carries APPROX POSITION XYZ");
    let policy = SignalPolicy {
        codes: [(GnssSystem::Gps, vec!["C1C".to_string()])]
            .into_iter()
            .collect(),
    };
    let observations = pseudoranges(&obs, &obs.epochs()[0], &policy)
        .expect("valid pseudoranges")
        .into_iter()
        .map(|(satellite_id, pseudorange_m)| Observation {
            satellite_id,
            pseudorange_m,
        })
        .collect();

    (
        SolveInputs {
            observations,
            t_rx_j2000_s: 646_315_200.0,
            t_rx_second_of_day_s: 0.0,
            day_of_year: 177.0,
            initial_guess,
            corrections: Corrections {
                ionosphere: false,
                troposphere: true,
            },
            klobuchar: KlobucharCoeffs {
                alpha: [0.0; 4],
                beta: [72_000.0, 0.0, 0.0, 0.0],
            },
            beidou_klobuchar: None,
            galileo_nequick: None,
            sbas_iono: None,
            glonass_channels: std::collections::BTreeMap::new(),
            met: SurfaceMet {
                pressure_hpa: 1013.25,
                temperature_k: 288.15,
                relative_humidity: 0.5,
            },
            robust: None,
            pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
            qzss_clock: crate::spp::QzssClock::Gps,
            troposphere_model: crate::spp::TroposphereModel::Rtklib,
        },
        truth,
    )
}

#[allow(clippy::disallowed_methods)] // literal exponents
fn position_error_m(solution: &super::ReceiverSolution, truth: [f64; 3]) -> f64 {
    let p = solution.position.as_array();
    ((p[0] - truth[0]).powi(2) + (p[1] - truth[1]).powi(2) + (p[2] - truth[2]).powi(2)).sqrt()
}

fn assert_solution_bits_eq(left: &super::ReceiverSolution, right: &super::ReceiverSolution) {
    assert_eq!(left.position.x_m.to_bits(), right.position.x_m.to_bits());
    assert_eq!(left.position.y_m.to_bits(), right.position.y_m.to_bits());
    assert_eq!(left.position.z_m.to_bits(), right.position.z_m.to_bits());
    assert_eq!(left.geodetic, right.geodetic);
    assert_eq!(left.rx_clock_s.to_bits(), right.rx_clock_s.to_bits());
    assert_eq!(left.rx_clock_drift_s_s, right.rx_clock_drift_s_s);
    assert_eq!(left.system_clocks_s.len(), right.system_clocks_s.len());
    for ((left_system, left_clock), (right_system, right_clock)) in left
        .system_clocks_s
        .iter()
        .zip(right.system_clocks_s.iter())
    {
        assert_eq!(left_system, right_system);
        assert_eq!(left_clock.to_bits(), right_clock.to_bits());
    }
    assert_eq!(left.dop, right.dop);
    assert_eq!(
        left.position_covariance
            .ecef_m2
            .iter()
            .flatten()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        right
            .position_covariance
            .ecef_m2
            .iter()
            .flatten()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        left.position_covariance
            .enu_m2
            .iter()
            .flatten()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        right
            .position_covariance
            .enu_m2
            .iter()
            .flatten()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        left.residuals_m
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        right
            .residuals_m
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    );
    for (left, right) in [
        (
            &left.pseudorange_variances_m2,
            &right.pseudorange_variances_m2,
        ),
        (&left.weights, &right.weights),
    ] {
        assert_eq!(
            left.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
            right
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }
    assert_eq!(left.used_sats, right.used_sats);
    assert_eq!(left.rejected_sats, right.rejected_sats);
    assert_eq!(left.geometry_quality, right.geometry_quality);
    assert_eq!(left.metadata, right.metadata);
}

fn parse_prn(token: &str) -> GnssSatelliteId {
    let sys = GnssSystem::from_letter(token.chars().next().unwrap()).expect("known system letter");
    let prn: u8 = token[1..].parse().expect("prn digits");
    GnssSatelliteId::new(sys, prn).expect("valid satellite id")
}

fn arr3(v: &Value) -> [f64; 3] {
    let a = v.as_array().expect("array");
    [
        bits(a[0].as_str().unwrap()),
        bits(a[1].as_str().unwrap()),
        bits(a[2].as_str().unwrap()),
    ]
}

/// Read the level-independent inputs shared by every solve from a fixture.
struct Inputs {
    observations: Vec<Observation>,
    t_rx_j2000_s: f64,
    sod_s: f64,
    doy: f64,
    x0: [f64; 4],
    klobuchar: KlobucharCoeffs,
    met: SurfaceMet,
    corrections: Corrections,
}

fn corrections_for(level: &str) -> Corrections {
    match level {
        "L0_minimal" => Corrections::NONE,
        "L1_iono" => Corrections::IONO,
        "L2_tropo" | "L3_relativistic" => Corrections::IONO_TROPO,
        other => panic!("unknown level {other}"),
    }
}

fn load_inputs(doc: &Value, level: &str) -> Inputs {
    let f = &doc["fixture"];
    let inp = &f["inputs"];

    let observations = inp["observations"]
        .as_array()
        .expect("observations array")
        .iter()
        .map(|o| Observation {
            satellite_id: parse_prn(o["sat_id"].as_str().unwrap()),
            pseudorange_m: bits(o["p_meas_m"].as_str().unwrap()),
        })
        .collect();

    let alpha_v = inp["klobuchar_alpha"].as_array().unwrap();
    let beta_v = inp["klobuchar_beta"].as_array().unwrap();
    let klobuchar = KlobucharCoeffs {
        alpha: [
            bits(alpha_v[0].as_str().unwrap()),
            bits(alpha_v[1].as_str().unwrap()),
            bits(alpha_v[2].as_str().unwrap()),
            bits(alpha_v[3].as_str().unwrap()),
        ],
        beta: [
            bits(beta_v[0].as_str().unwrap()),
            bits(beta_v[1].as_str().unwrap()),
            bits(beta_v[2].as_str().unwrap()),
            bits(beta_v[3].as_str().unwrap()),
        ],
    };

    let met = SurfaceMet {
        pressure_hpa: bits(inp["met"]["pressure_hpa"].as_str().unwrap()),
        temperature_k: bits(inp["met"]["temperature_k"].as_str().unwrap()),
        relative_humidity: bits(inp["met"]["relative_humidity"].as_str().unwrap()),
    };

    let x0v = f["frozen"]["initial_guess_x0"].as_array().unwrap();
    let x0 = [
        bits(x0v[0].as_str().unwrap()),
        bits(x0v[1].as_str().unwrap()),
        bits(x0v[2].as_str().unwrap()),
        bits(x0v[3].as_str().unwrap()),
    ];

    Inputs {
        observations,
        t_rx_j2000_s: bits(inp["t_rx_j2000_s"].as_str().unwrap()),
        sod_s: bits(inp["t_rx_sod_s"].as_str().unwrap()),
        doy: bits(inp["doy"].as_str().unwrap()),
        x0,
        klobuchar,
        met,
        corrections: corrections_for(level),
    }
}

fn solve_inputs(i: &Inputs) -> SolveInputs {
    SolveInputs {
        observations: i.observations.clone(),
        t_rx_j2000_s: i.t_rx_j2000_s,
        t_rx_second_of_day_s: i.sod_s,
        day_of_year: i.doy,
        initial_guess: i.x0,
        corrections: i.corrections,
        klobuchar: i.klobuchar,
        beidou_klobuchar: None,
        galileo_nequick: None,
        sbas_iono: None,
        glonass_channels: std::collections::BTreeMap::new(),
        met: i.met,
        robust: None,
        pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
        qzss_clock: crate::spp::QzssClock::Gps,
        // The trace references model the troposphere as Saastamoinen with the fixture's
        // surface meteorology and Niell mapping.
        troposphere_model: crate::spp::TroposphereModel::SaastamoinenNiell,
    }
}

const LEVELS: &[&str] = &["L0_minimal", "L1_iono", "L2_tropo", "L3_relativistic"];
const TRACE_SCHEMA: &str = "sidereon-gnss/spp_trace.v1";

fn fixture_name(level: &str) -> String {
    format!("spp_trace_{level}.json")
}

// ---------------------------------------------------------------------------
// A known bit pattern must round-trip through the fixture parser.
// ---------------------------------------------------------------------------
#[test]
fn hex_bits_parser_round_trips() {
    let pi = std::f64::consts::PI;
    let hexed = format!("0x{:016x}", pi.to_bits());
    assert_eq!(
        bits(&hexed).to_bits(),
        pi.to_bits(),
        "bits parser round-trip broken"
    );
    // ULP distance of a value to itself is zero; to its neighbour is one.
    assert_eq!(ulp_distance(pi, pi), 0);
    let nxt = f64::from_bits(pi.to_bits() + 1);
    assert_eq!(ulp_distance(pi, nxt), 1);
    assert_eq!(ulp_distance(f64::NAN, 1.0), u64::MAX);
}

// ---------------------------------------------------------------------------
// Boundary cross-check: the meters/radians-native geodetic helper vs the core
// km/deg itrs_to_geodetic_compute. The 0-ULP claim is on the meters-native
// radians vs the recipe's recorded meters_native radians (both replicate the
// same Skyfield AU-internal algorithm); the core public deg API is checked
// against the recipe's recorded core_api_deg.
// ---------------------------------------------------------------------------
#[test]
fn geodetic_meters_native_zero_ulp() {
    let doc = read_fixture("spp_trace_L0_minimal.json");
    let cases = doc["geodetic_crosscheck"]["cases"]
        .as_array()
        .expect("cases");
    assert!(cases.len() >= 3, "expected >= 3 cross-check cases");

    let mut failures = Vec::new();
    let mut checks = 0usize;

    for case in cases {
        let km = arr3(&case["ecef_km"]);
        let g = test_support::geodetic_from_ecef_m_for_test(
            km[0] * 1000.0,
            km[1] * 1000.0,
            km[2] * 1000.0,
        );

        let mn = &case["meters_native"];
        let want_lat = bits(mn["lat_rad"].as_str().unwrap());
        let want_lon = bits(mn["lon_rad"].as_str().unwrap());
        let want_h = bits(mn["height_m"].as_str().unwrap());
        for (label, got, want) in [
            ("lat_rad", g.lat_rad, want_lat),
            ("lon_rad", g.lon_rad, want_lon),
            ("height_m", g.height_m, want_h),
        ] {
            checks += 1;
            let u = ulp_distance(got, want);
            if u != 0 {
                failures.push(format!("meters_native.{label}: {u} ULP"));
            }
        }

        // Core public deg API vs the recipe's recorded core_api_deg.
        let (lat_deg, lon_deg, alt_km) =
            test_support::itrs_to_geodetic_core_km(km[0], km[1], km[2]);
        let want_lat_deg = bits(case["core_api_deg"]["lat_deg"].as_str().unwrap());
        let want_lon_deg = bits(case["core_api_deg"]["lon_deg"].as_str().unwrap());
        let want_alt_km = bits(case["core_internal"]["alt_km"].as_str().unwrap());
        for (label, got, want) in [
            ("core.lat_deg", lat_deg, want_lat_deg),
            ("core.lon_deg", lon_deg, want_lon_deg),
            ("core.alt_km", alt_km, want_alt_km),
        ] {
            checks += 1;
            let u = ulp_distance(got, want);
            if u != 0 {
                failures.push(format!("{label}: {u} ULP"));
            }
        }
    }

    assert!(checks > 0, "no cross-check components asserted");
    assert!(
        failures.is_empty(),
        "geodetic boundary cross-check diverged on {} of {checks} components:\n  {}",
        failures.len(),
        failures.join("\n  ")
    );
}

// ---------------------------------------------------------------------------
// TRACK 1 (0 ULP): trace-replay of the per-satellite intermediates, the
// weighted residual vector, and the 2-point FD Jacobian at each recorded state.
// ---------------------------------------------------------------------------

fn used_sats(doc: &Value) -> Vec<GnssSatelliteId> {
    doc["fixture"]["used_sats"]
        .as_array()
        .expect("used_sats")
        .iter()
        .map(|s| parse_prn(s.as_str().unwrap()))
        .collect()
}

/// The weighted residual closure (`sqrt(w) * (P_meas - P_hat)`) used by the FD
/// Jacobian, mirroring what scipy differences and what `LeastSquaresProblem::
/// with_weights` scales.
fn weighted_residual_at(
    eph: &dyn super::EphemerisSource,
    used: &[GnssSatelliteId],
    obs_by_id: &[(GnssSatelliteId, f64)],
    sqrt_w: &[f64],
    inputs: &Inputs,
    x: &[f64; 4],
) -> DVector<f64> {
    let rx = [x[0], x[1], x[2]];
    let b = x[3];
    let glonass_channels = std::collections::BTreeMap::<u8, i8>::new();
    let env = SatModelEnv {
        eph,
        t_rx_j2000_s: inputs.t_rx_j2000_s,
        receive_epoch: None,
        t_rx_second_of_day_s: inputs.sod_s,
        day_of_year: inputs.doy,
        corrections: inputs.corrections,
        met: ModelMet::Stated(inputs.met),
        troposphere_model: crate::spp::TroposphereModel::SaastamoinenNiell,
        glonass_channels: &glonass_channels,
        model: SppModelRecipe::geometric_light_time_replay(),
        pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
        placement_pseudoranges_m: None,
    };
    let r: Vec<f64> = used
        .iter()
        .enumerate()
        .map(|(i, &sat)| {
            let p_meas = obs_by_id
                .iter()
                .find(|(id, _)| *id == sat)
                .map(|(_, p)| *p)
                .unwrap();
            let m = test_support::sat_model_for_test(&env, sat, rx, b, p_meas, &inputs.klobuchar)
                .expect("ephemeris present at trace state");
            sqrt_w[i] * (p_meas - m.p_hat_m)
        })
        .collect();
    DVector::from_vec(r)
}

fn trace_replay_level(level: &str) {
    let name = fixture_name(level);
    let doc = read_fixture(&name);
    assert_eq!(doc["schema"].as_str(), Some(TRACE_SCHEMA));
    let f = &doc["fixture"];
    let inputs = load_inputs(&doc, level);
    let sp3 = sp3();
    let reference = NoRelativityTerm(&sp3);
    let glonass_channels = std::collections::BTreeMap::<u8, i8>::new();
    let env = SatModelEnv {
        eph: &reference,
        t_rx_j2000_s: inputs.t_rx_j2000_s,
        receive_epoch: None,
        t_rx_second_of_day_s: inputs.sod_s,
        day_of_year: inputs.doy,
        corrections: inputs.corrections,
        met: ModelMet::Stated(inputs.met),
        troposphere_model: crate::spp::TroposphereModel::SaastamoinenNiell,
        glonass_channels: &glonass_channels,
        model: SppModelRecipe::geometric_light_time_replay(),
        pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
        placement_pseudoranges_m: None,
    };

    let used = used_sats(&doc);
    let obs_by_id: Vec<(GnssSatelliteId, f64)> = inputs
        .observations
        .iter()
        .map(|o| (o.satellite_id, o.pseudorange_m))
        .collect();

    // sqrt(weight) per used satellite, from the recorded frozen geometry.
    let geom = &f["used_sat_geometry"];
    let sqrt_w: Vec<f64> = used
        .iter()
        .map(|id| bits(geom[id.to_string()]["sqrt_weight"].as_str().unwrap()))
        .collect();

    let mut failures = Vec::new();
    let mut checks = 0usize;
    let mut check = |label: String, got: f64, want: f64, failures: &mut Vec<String>| {
        checks += 1;
        let u = ulp_distance(got, want);
        if u != 0 {
            failures.push(format!(
                "{label}: {u} ULP (rust=0x{:016x} ref=0x{:016x})",
                got.to_bits(),
                want.to_bits()
            ));
        }
    };

    let states = f["trace_states"].as_array().expect("trace_states");
    assert!(!states.is_empty(), "{level}: no trace states");

    for st in states {
        let ti = st["trace_index"].as_i64().unwrap();
        let xv = st["x"].as_array().unwrap();
        let x = [
            bits(xv[0].as_str().unwrap()),
            bits(xv[1].as_str().unwrap()),
            bits(xv[2].as_str().unwrap()),
            bits(xv[3].as_str().unwrap()),
        ];
        let rx = [x[0], x[1], x[2]];
        let b = x[3];

        // (1) Per-satellite named intermediates, bit-for-bit.
        let per_sat = st["per_sat"].as_array().unwrap();
        for (i, &sat) in used.iter().enumerate() {
            let ps = &per_sat[i];
            assert_eq!(
                ps["prn"].as_str().unwrap(),
                sat.to_string(),
                "{level}.state{ti}: per_sat order"
            );
            let p_meas = obs_by_id
                .iter()
                .find(|(id, _)| *id == sat)
                .map(|(_, p)| *p)
                .unwrap();
            let m = test_support::sat_model_for_test(&env, sat, rx, b, p_meas, &inputs.klobuchar)
                .expect("ephemeris present");

            let pfx = format!("{level}.state{ti}.{sat}");
            if ti == 0 {
                assert_only_the_relativity_term_differs(
                    &sp3,
                    &env,
                    sat,
                    rx,
                    b,
                    p_meas,
                    &inputs.klobuchar,
                    &pfx,
                );
                test_support::assert_only_the_transmit_epoch_differs(
                    &reference,
                    &env,
                    sat,
                    rx,
                    b,
                    p_meas,
                    &inputs.klobuchar,
                    &pfx,
                );
            }
            check(
                format!("{pfx}.tau_s"),
                m.tau_s,
                bits(ps["tau_s"].as_str().unwrap()),
                &mut failures,
            );
            check(
                format!("{pfx}.t_tx_j2000_s"),
                m.t_tx_j2000_s,
                bits(ps["t_tx_j2000_s"].as_str().unwrap()),
                &mut failures,
            );
            let se = arr3(&ps["sat_ecef_m"]);
            check(
                format!("{pfx}.sat_ecef_x"),
                m.sat_ecef_m[0],
                se[0],
                &mut failures,
            );
            check(
                format!("{pfx}.sat_ecef_y"),
                m.sat_ecef_m[1],
                se[1],
                &mut failures,
            );
            check(
                format!("{pfx}.sat_ecef_z"),
                m.sat_ecef_m[2],
                se[2],
                &mut failures,
            );
            check(
                format!("{pfx}.dt_sat_s"),
                m.dt_sat_s,
                bits(ps["dt_sat_s"].as_str().unwrap()),
                &mut failures,
            );
            check(
                format!("{pfx}.theta_rad"),
                m.theta_rad,
                bits(ps["theta_rad"].as_str().unwrap()),
                &mut failures,
            );
            let sr = arr3(&ps["sat_rot_ecef_m"]);
            check(
                format!("{pfx}.sat_rot_x"),
                m.sat_rot_ecef_m[0],
                sr[0],
                &mut failures,
            );
            check(
                format!("{pfx}.sat_rot_y"),
                m.sat_rot_ecef_m[1],
                sr[1],
                &mut failures,
            );
            check(
                format!("{pfx}.sat_rot_z"),
                m.sat_rot_ecef_m[2],
                sr[2],
                &mut failures,
            );
            check(
                format!("{pfx}.rho_m"),
                m.rho_m,
                bits(ps["rho_m"].as_str().unwrap()),
                &mut failures,
            );
            check(
                format!("{pfx}.az_rad"),
                m.az_rad,
                bits(ps["az_rad"].as_str().unwrap()),
                &mut failures,
            );
            check(
                format!("{pfx}.el_rad"),
                m.el_rad,
                bits(ps["el_rad"].as_str().unwrap()),
                &mut failures,
            );
            check(
                format!("{pfx}.iono_m"),
                m.iono_m,
                bits(ps["iono_m"].as_str().unwrap()),
                &mut failures,
            );
            check(
                format!("{pfx}.tropo_m"),
                m.tropo_m,
                bits(ps["tropo_m"].as_str().unwrap()),
                &mut failures,
            );
            check(
                format!("{pfx}.p_hat_m"),
                m.p_hat_m,
                bits(ps["p_hat_m"].as_str().unwrap()),
                &mut failures,
            );
            // The weighted residual the solver sees.
            let r_w = sqrt_w[i] * (p_meas - m.p_hat_m);
            check(
                format!("{pfx}.residual_m"),
                r_w,
                bits(ps["residual_m"].as_str().unwrap()),
                &mut failures,
            );
        }

        // (2) Weighted residual vector (used-sat order).
        let r = weighted_residual_at(&reference, &used, &obs_by_id, &sqrt_w, &inputs, &x);
        let res_v = st["residual"].as_array().unwrap();
        for (i, want) in res_v.iter().enumerate() {
            check(
                format!("{level}.state{ti}.residual[{i}]"),
                r[i],
                bits(want.as_str().unwrap()),
                &mut failures,
            );
        }

        // (3) 2-point FD Jacobian of the weighted residual at x. The fixture
        // records the FD rel_step; assert it equals the crate constant so the
        // step itself is pinned, then compare the assembled Jacobian.
        let fd = &st["fd_2point"];
        check(
            format!("{level}.state{ti}.fd_rel_step"),
            FD_REL_STEP_2POINT,
            bits(fd["rel_step"].as_str().unwrap()),
            &mut failures,
        );

        let f0 = r.clone();
        let x_vec = DVector::from_row_slice(&x);
        let resid_closure = |p: &DVector<f64>| -> DVector<f64> {
            let pa = [p[0], p[1], p[2], p[3]];
            weighted_residual_at(&reference, &used, &obs_by_id, &sqrt_w, &inputs, &pa)
        };
        let jac = jacobian_2point(resid_closure, &x_vec, &f0).expect("valid SPP jacobian");

        let jac_v = fd["jac"].as_array().unwrap();
        for (row, want_row) in jac_v.iter().enumerate() {
            let cols = want_row.as_array().unwrap();
            for (col, want) in cols.iter().enumerate() {
                check(
                    format!("{level}.state{ti}.jac[{row}][{col}]"),
                    jac[(row, col)],
                    bits(want.as_str().unwrap()),
                    &mut failures,
                );
            }
        }
    }

    assert!(checks > 0, "{level}: no components checked");
    assert!(
        failures.is_empty(),
        "{level}: SPP substrate diverged from the reference recipe on {} of {checks} components:\n  {}",
        failures.len(),
        failures.join("\n  ")
    );
}

/// Hex bits literal of an `f64` (Rust `f64::to_bits`), as the fixtures record it.
fn hexbits(v: f64) -> String {
    format!("0x{:016x}", v.to_bits())
}

#[test]
fn trace_replay_l0_minimal_zero_ulp() {
    trace_replay_level("L0_minimal");
}

#[test]
fn trace_replay_l1_iono_zero_ulp() {
    trace_replay_level("L1_iono");
}

#[test]
fn trace_replay_l2_tropo_zero_ulp() {
    trace_replay_level("L2_tropo");
}

#[test]
fn trace_replay_l3_relativistic_zero_ulp() {
    trace_replay_level("L3_relativistic");
}

/// The reference recipe's L3 adds no relativistic term, so its fixture reproduces
/// L2 bit-for-bit at every recorded per-satellite predicted range. Positioning
/// applies the `peph2pos` term at every level; the replay runs the recipe's no-term
/// model.
#[test]
fn relativistic_level_equals_tropo_level() {
    let l2 = read_fixture("spp_trace_L2_tropo.json");
    let l3 = read_fixture("spp_trace_L3_relativistic.json");
    let p2 = &l2["fixture"]["trace_states"][0]["per_sat"];
    let p3 = &l3["fixture"]["trace_states"][0]["per_sat"];
    let level2 = p2.as_array().unwrap();
    let level3 = p3.as_array().unwrap();
    assert_eq!(level2.len(), level3.len(), "L2/L3 used-sat count differs");
    for (s2, s3) in level2.iter().zip(level3) {
        assert_eq!(
            s2["p_hat_m"].as_str().unwrap(),
            s3["p_hat_m"].as_str().unwrap(),
            "L3 p_hat differs from L2 for {}",
            s2["prn"].as_str().unwrap()
        );
    }
}

/// Position and clock accuracy against the synthesized receiver.
const AGREEMENT_BOUND_M: f64 = 1.0e-6;

fn with_trace_residual<T>(
    level: &str,
    evaluate: impl FnOnce(&dyn Fn(&[f64]) -> Vec<f64>) -> T,
) -> T {
    let doc = read_fixture(&fixture_name(level));
    let inputs = load_inputs(&doc, level);
    let ephemeris = sp3();
    let reference = NoRelativityTerm(&ephemeris);
    let used = used_sats(&doc);
    let observations: Vec<_> = inputs
        .observations
        .iter()
        .map(|o| (o.satellite_id, o.pseudorange_m))
        .collect();
    let geometry = &doc["fixture"]["used_sat_geometry"];
    let weights: Vec<_> = used
        .iter()
        .map(|id| bits(geometry[id.to_string()]["sqrt_weight"].as_str().unwrap()))
        .collect();
    evaluate(&|parameters| {
        let x = parameters.try_into().expect("position and clock");
        weighted_residual_at(&reference, &used, &observations, &weights, &inputs, &x)
            .as_slice()
            .to_vec()
    })
}

#[test]
fn spp_trust_region_matches_netlib() {
    let numerics = trust_region_least_squares::NetlibNumerics::without_contraction();
    for level in LEVELS {
        let doc = read_fixture(&fixture_name(level));
        let fixture = &doc["fixture"];
        assert_trace_solution(level, &fixture["frozen"], &fixture["options"], &numerics);
    }
}

#[test]
fn explicit_legacy_solver_uses_nalgebra_lu() {
    use super::{solve_with_solver, ReceiverSolution};
    use crate::estimation::recipe::SolverRecipe;

    let doc = read_fixture("spp_trace_L0_minimal.json");
    let inputs = solve_inputs(&load_inputs(&doc, "L0_minimal"));
    let ephemeris = sp3();
    let reference = NoRelativityTerm(&ephemeris);
    let legacy =
        solve_with_solver(&reference, &inputs, true, SolverRecipe::NalgebraTrfLegacy).unwrap();
    let default = solve(&reference, &inputs, true).unwrap();
    let coordinates = |fit: &ReceiverSolution| {
        [
            fit.position.x_m,
            fit.position.y_m,
            fit.position.z_m,
            fit.rx_clock_s,
        ]
        .map(f64::to_bits)
    };
    assert_eq!(
        coordinates(&legacy),
        [
            0x4151_1b07_fd16_7e76,
            0x4120_cd6b_4d2a_5082,
            0x4151_1e62_1d66_7463,
            0x3f1a_3b84_3876_f13f,
        ]
    );
    assert_eq!(legacy.metadata.iterations, 9);
    assert_ne!(coordinates(&default), coordinates(&legacy));
    let policy = SolvePolicy::default();
    let validated = solve_with_policy(&reference, &inputs, true, policy).unwrap();
    assert_eq!(coordinates(&validated), coordinates(&default));
}

#[test]
fn ill_conditioned_spp_pins_trf_endpoint_and_selection_step() {
    use super::{
        clock_columns, rtklib_step_norm, select_at_state, selection_step, solve_selected,
        IterateState, PassEnd, RtklibPlacementQueryMemo, SppTrustRegion, SELECTION_STEP_TOL_M,
    };
    use crate::positioning::{spp_inputs_from_rinex_obs, RinexSppOptions};

    let fixture = read_fixture("spp_trf_solution.json");
    // Galileo rows in this case depend on the compact Galileo binary64
    // regression lock (enclosed against mpmath in `rtklib_wrapper_quality`).
    let stages = fixture["broadcast"]["difficult_settling"]
        .as_array()
        .unwrap();
    let used: Vec<_> = stages[0]["used"]
        .as_array()
        .unwrap()
        .iter()
        .map(|sat| parse_prn(sat.as_str().unwrap()))
        .collect();
    let mut nav = esbc_broadcast_store();
    nav.set_selection_policy(crate::ephemeris::BroadcastSelectionPolicy::RtklibNearestReference);
    let obs = RinexObs::parse(
        &std::fs::read_to_string(fixture_path(
            "obs/ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx",
        ))
        .unwrap(),
    )
    .unwrap();
    let options = RinexSppOptions::default_for(&obs)
        .unwrap()
        .with_corrections(Corrections::IONO_TROPO)
        .with_satellites(used.iter().copied())
        .with_galileo_ionosphere(crate::positioning::GalileoIonosphereModel::GpsKlobuchar)
        .with_troposphere_model(TroposphereModel::Rtklib);
    let inputs = &spp_inputs_from_rinex_obs(&obs, &nav, &options).unwrap()[0].inputs;
    let observations: Vec<_> = inputs
        .observations
        .iter()
        .map(|obs| (obs.satellite_id, obs.pseudorange_m))
        .collect();
    let model = SppModelRecipe::reference();
    let memo = RtklibPlacementQueryMemo::new(None, inputs.t_rx_j2000_s);
    let mut state = IterateState::from_initial_guess(inputs.initial_guess);
    let (initial, systems) = select_at_state(
        &nav,
        &crate::spp::Prepared::stated(inputs),
        model,
        None,
        &state,
        None,
        Some(&memo),
    )
    .unwrap();
    assert_eq!(initial.used, used);
    let PassEnd::Solved(report) = solve_selected(
        &nav,
        &crate::spp::Prepared::stated(inputs),
        model,
        None,
        SppTrustRegion::Netlib,
        &observations,
        &used,
        &systems,
        state.parameters(&systems),
        &initial.weights,
        None,
        Some(&memo),
    )
    .unwrap() else {
        panic!("trust-region solve lost coverage");
    };
    let expected_bits = |key: &Value| {
        key.as_array()
            .unwrap()
            .iter()
            .map(|v| bits(v.as_str().unwrap()).to_bits())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        report.x.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        expected_bits(&stages[0]["trf_x_m"])
    );
    assert_eq!(
        report.iterations as u64,
        stages[0]["iterations"].as_u64().unwrap()
    );
    let mut iterations = report.iterations;
    state.update(&systems, &report.x);
    assert!(stages.len() >= 2);
    for stage in &stages[1..] {
        let (selected, systems) = select_at_state(
            &nav,
            &crate::spp::Prepared::stated(inputs),
            model,
            None,
            &state,
            None,
            Some(&memo),
        )
        .unwrap();
        assert_eq!(selected.used, used);
        let columns = clock_columns(&used, &systems, inputs.qzss_clock);
        let step = selection_step(&selected, &columns, 3 + systems.len()).unwrap();
        assert_eq!(
            step.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected_bits(&stage["step_m"])
        );
        let norm = rtklib_step_norm(&step, &[(3, &systems)]);
        assert_eq!(
            norm.to_bits(),
            bits(stage["norm_m"].as_str().unwrap()).to_bits()
        );
        assert_eq!(
            norm < SELECTION_STEP_TOL_M,
            stage["settled"].as_bool().unwrap()
        );
        let x = state.parameters(&systems) + DVector::from_vec(step);
        state.update(&systems, &x);
        iterations += 1;
    }
    let solution = super::solve_trust_region(&nav, inputs, false).unwrap();
    assert!(solution.dop.unwrap().gdop > 30.0);
    assert_eq!(solution.metadata.iterations, iterations);
    assert_eq!(
        solution.position.as_array().map(f64::to_bits),
        state.rx_ecef_m.map(f64::to_bits)
    );
    for &(system, clock_s) in &solution.system_clocks_s {
        assert_eq!(
            clock_s.to_bits(),
            (state.clock_m(system) / super::C_M_S).to_bits()
        );
    }
}

#[test]
fn whitened_step_rejects_invalid_and_singular_inputs() {
    let los = [
        LineOfSight::new(1.0, 0.0, 0.0),
        LineOfSight::new(0.0, 1.0, 0.0),
        LineOfSight::new(0.0, 0.0, 1.0),
        LineOfSight::new(-1.0, -1.0, -1.0),
    ];
    let columns = [3; 4];
    let sigmas = [1.0; 4];
    let residuals = [0.1, -0.2, 0.3, -0.4];
    assert!(super::whitened_step(&los, &columns, 4, sigmas.into_iter(), &residuals).is_some());
    assert!(super::whitened_step(&los, &columns, 0, sigmas.into_iter(), &residuals).is_none());
    assert!(super::whitened_step(&los, &columns, 10, sigmas.into_iter(), &residuals).is_none());
    assert!(super::whitened_step(&los, &columns[..3], 4, sigmas.into_iter(), &residuals).is_none());
    assert!(super::whitened_step(&los, &columns, 4, sigmas.into_iter(), &residuals[..3]).is_none());
    assert!(super::whitened_step(&los, &columns, 4, [1.0; 3].into_iter(), &residuals).is_none());
    assert!(super::whitened_step(&los, &columns, 4, [1.0; 5].into_iter(), &residuals).is_none());
    assert!(super::whitened_step(&los, &[3, 3, 3, 4], 4, sigmas.into_iter(), &residuals).is_none());
    assert!(super::whitened_step(&los, &[2, 3, 3, 3], 4, sigmas.into_iter(), &residuals).is_none());
    for bad_sigma in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut s = sigmas;
        s[1] = bad_sigma;
        assert!(super::whitened_step(&los, &columns, 4, s.into_iter(), &residuals).is_none());
    }
    assert!(super::whitened_step(
        &los,
        &columns,
        4,
        sigmas.into_iter(),
        &[0.1, f64::NAN, 0.3, -0.4]
    )
    .is_none());
    let mut bad_los = los;
    bad_los[0] = LineOfSight::new(f64::INFINITY, 0.0, 0.0);
    assert!(super::whitened_step(&bad_los, &columns, 4, sigmas.into_iter(), &residuals).is_none());
    let rank_deficient = [LineOfSight::new(1.0, 0.0, 0.0); 4];
    for extreme_sigma in [1.0, 1.5e-154, 1.0e-200, 1.0e200] {
        assert!(super::whitened_step(
            &rank_deficient,
            &columns,
            4,
            [extreme_sigma; 4].into_iter(),
            &residuals
        )
        .is_none());
    }
}

#[test]
fn whitened_step_recovers_finite_steps_across_extreme_sigma_scales() {
    let angles_deg = [
        (0.0_f64, 15.0_f64),
        (90.0, 15.0),
        (180.0, 15.0),
        (270.0, 15.0),
        (0.0, 85.0),
    ];
    let los: Vec<LineOfSight> = angles_deg
        .iter()
        .map(|&(az_deg, el_deg)| {
            let az = az_deg.to_radians();
            let el = el_deg.to_radians();
            LineOfSight::new(
                libm::cos(el) * libm::sin(az),
                libm::cos(el) * libm::cos(az),
                libm::sin(el),
            )
        })
        .collect();
    let columns = [3usize; 5];

    // Exact pure-clock step [0, 0, 0, 1e-10]. At sigma = 1.5e-154, unscaled
    // normal[3][3] overflows to +inf while the other normal entries and rhs stay finite.
    let clock_residuals = [1.0e-10_f64; 5];
    let exact_clock = [0.0, 0.0, 0.0, 1.0e-10];
    let reference_clock =
        super::whitened_step(&los, &columns, 4, [1.0; 5].into_iter(), &clock_residuals)
            .expect("unit-sigma clock step");

    // Power-of-two uniform sigmas that trigger scaled recovery preserve the exact
    // whitened step bits of the unit-sigma solve.
    for exp in [-1074_i32, -660, -511, 520, 660, 1023] {
        let sigma = libm::scalbn(1.0, exp);
        let step =
            super::whitened_step(&los, &columns, 4, [sigma; 5].into_iter(), &clock_residuals)
                .unwrap_or_else(|| panic!("power-of-two sigma 2^{exp} should succeed"));
        assert_eq!(
            step.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            reference_clock
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "sigma = 2^{exp}"
        );
    }

    // Non-power-of-two extreme sigmas, including the +inf-pivot boundary at 1.5e-154
    // and subnormal normal-matrix entries at 2^511.
    let true_step = [1.25_f64, -2.5, 0.75, 1.0e-10];
    let general_residuals: Vec<f64> = los
        .iter()
        .map(|l| -l.e_x * true_step[0] - l.e_y * true_step[1] - l.e_z * true_step[2] + true_step[3])
        .collect();
    for sigma in [
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        1.0e-200,
        1.5e-154,
        1.0e160,
        1.0e200,
        f64::MAX,
    ] {
        let clock_step =
            super::whitened_step(&los, &columns, 4, [sigma; 5].into_iter(), &clock_residuals)
                .unwrap_or_else(|| panic!("clock step at sigma={sigma:e} should succeed"));
        for (i, (&actual, &expected)) in clock_step.iter().zip(&exact_clock).enumerate() {
            assert!(
                (actual - expected).abs() <= 1.0e-24,
                "clock_step[{i}] at sigma={sigma:e}: got {actual:e}, want {expected:e}"
            );
        }
        let step = super::whitened_step(
            &los,
            &columns,
            4,
            [sigma; 5].into_iter(),
            &general_residuals,
        )
        .unwrap_or_else(|| panic!("general step at sigma={sigma:e} should succeed"));
        for (i, (&actual, &expected)) in step.iter().zip(&true_step).enumerate() {
            assert!(
                (actual - expected).abs() <= 1.0e-14,
                "step[{i}] at sigma={sigma:e}: got {actual:e}, want {expected:e}"
            );
        }
    }

    // Extreme residuals where unscaled rhs overflows, yet the step itself is finite.
    let huge_residuals = [5.0e307_f64; 5];
    let huge_step = super::whitened_step(&los, &columns, 4, [1.0; 5].into_iter(), &huge_residuals)
        .expect("huge finite clock step");
    for (i, (&actual, &expected)) in huge_step.iter().zip(&[0.0, 0.0, 0.0, 5.0e307]).enumerate() {
        assert!(
            (actual - expected).abs() <= 1.0e293,
            "huge_step[{i}]: got {actual:e}, want {expected:e}"
        );
    }

    // Cross-constellation extreme sigma spread (5 GPS at 1e-200, 1 Galileo at 1e200).
    let mut multi_los = los.clone();
    multi_los.push(LineOfSight::new(0.0, 0.0, 1.0));
    let multi_cols = [3, 3, 3, 3, 3, 4];
    let multi_sigmas = [1.0e-200, 1.0e-200, 1.0e-200, 1.0e-200, 1.0e-200, 1.0e200];
    let multi_true = [1.25_f64, -2.5, 0.75, 0.5, -3.25];
    let multi_res: Vec<f64> = multi_los
        .iter()
        .zip(multi_cols)
        .map(|(l, col)| {
            -l.e_x * multi_true[0] - l.e_y * multi_true[1] - l.e_z * multi_true[2] + multi_true[col]
        })
        .collect();
    let multi_step = super::whitened_step(
        &multi_los,
        &multi_cols,
        5,
        multi_sigmas.into_iter(),
        &multi_res,
    )
    .expect("multi-system extreme sigma spread");
    for (i, (&actual, &expected)) in multi_step.iter().zip(&multi_true).enumerate() {
        assert!(
            (actual - expected).abs() <= 1.0e-13,
            "multi_step[{i}]: got {actual:e}, want {expected:e}"
        );
    }

    // Coplanar heavy GPS (4 sats at 15 deg, sigma=1e-200) plus 2 light Galileo
    // satellites (15 deg and 85 deg, sigma=1e200) supplying the missing z axis.
    let split_angles = [
        (0.0_f64, 15.0_f64, 3usize, 1.0e-200_f64),
        (90.0, 15.0, 3, 1.0e-200),
        (180.0, 15.0, 3, 1.0e-200),
        (270.0, 15.0, 3, 1.0e-200),
        (0.0, 15.0, 4, 1.0e200),
        (0.0, 85.0, 4, 1.0e200),
    ];
    let split_los: Vec<LineOfSight> = split_angles
        .iter()
        .map(|&(az_deg, el_deg, _, _)| {
            let az = az_deg.to_radians();
            let el = el_deg.to_radians();
            LineOfSight::new(
                libm::cos(el) * libm::sin(az),
                libm::cos(el) * libm::cos(az),
                libm::sin(el),
            )
        })
        .collect();
    let split_cols: Vec<usize> = split_angles.iter().map(|&(_, _, c, _)| c).collect();
    let split_sigmas: Vec<f64> = split_angles.iter().map(|&(_, _, _, s)| s).collect();
    let split_res: Vec<f64> = split_los
        .iter()
        .zip(&split_cols)
        .map(|(l, &col)| {
            -l.e_x * multi_true[0] - l.e_y * multi_true[1] - l.e_z * multi_true[2] + multi_true[col]
        })
        .collect();
    let split_step = super::whitened_step(
        &split_los,
        &split_cols,
        5,
        split_sigmas.into_iter(),
        &split_res,
    )
    .expect("coplanar heavy constellation + light vertical constellation");
    for (i, (&actual, &expected)) in split_step.iter().zip(&multi_true).enumerate() {
        assert!(
            (actual - expected).abs() <= 1.0e-13,
            "split_step[{i}]: got {actual:e}, want {expected:e}"
        );
    }

    // Same stiff split rotated into an oblique plane (no zero coordinate column).
    let (s_a, c_a) = (0.6_f64, 0.8_f64);
    let (s_b, c_b) = (0.28_f64, 0.96_f64);
    let oblique_los: Vec<LineOfSight> = split_los
        .iter()
        .map(|l| {
            let y1 = c_a * l.e_y - s_a * l.e_z;
            let z1 = s_a * l.e_y + c_a * l.e_z;
            let x2 = c_b * l.e_x + s_b * z1;
            let z2 = -s_b * l.e_x + c_b * z1;
            LineOfSight::new(x2, y1, z2)
        })
        .collect();
    let oblique_res: Vec<f64> = oblique_los
        .iter()
        .zip(&split_cols)
        .map(|(l, &col)| {
            -l.e_x * multi_true[0] - l.e_y * multi_true[1] - l.e_z * multi_true[2] + multi_true[col]
        })
        .collect();
    let oblique_sigmas: Vec<f64> = split_angles.iter().map(|&(_, _, _, s)| s).collect();
    let oblique_step = super::whitened_step(
        &oblique_los,
        &split_cols,
        5,
        oblique_sigmas.into_iter(),
        &oblique_res,
    )
    .expect("oblique stiff two-constellation step");
    for (i, (&actual, &expected)) in oblique_step.iter().zip(&multi_true).enumerate() {
        assert!(
            (actual - expected).abs() <= 1.0e-13,
            "oblique_step[{i}]: got {actual:e}, want {expected:e}"
        );
    }

    // Zero residuals at extreme sigmas return an exact finite zero step.
    for sigma in [1.5e-154, 1.0e200] {
        let zero_step = super::whitened_step(&los, &columns, 4, [sigma; 5].into_iter(), &[0.0; 5])
            .expect("zero-residual extreme sigma step");
        assert!(zero_step.iter().all(|&v| v == 0.0));
    }

    // Missing clock column at extreme sigma remains singular.
    assert!(super::whitened_step(
        &los,
        &columns,
        5,
        [1.0e-200; 5].into_iter(),
        &clock_residuals
    )
    .is_none());

    // Coplanar satellites rotated into an oblique plane without an out-of-plane
    // observation remain singular at extreme sigma spreads too.
    assert!(super::whitened_step(
        &oblique_los[..4],
        &[3; 4],
        4,
        [1.0e-200, 1.0e-200, 1.0e200, 1.0e200].into_iter(),
        &oblique_res[..4],
    )
    .is_none());

    // When the mathematical step genuinely overflows binary64, return None.
    let overflow_los = [
        LineOfSight::new(1.0e-20, 0.0, 0.0),
        LineOfSight::new(0.0, 1.0e-20, 0.0),
        LineOfSight::new(0.0, 0.0, 1.0e-20),
        LineOfSight::new(-1.0e-20, -1.0e-20, -1.0e-20),
    ];
    assert!(super::whitened_step(
        &overflow_los,
        &[3; 4],
        4,
        [1.0; 4].into_iter(),
        &[1.0e300, -1.0e300, 1.0e300, -1.0e300],
    )
    .is_none());
}

#[test]
fn whitened_step_stiff_spread_and_intermediate_tier_preserve_solution() {
    let unit_los = |az_deg: f64, el_deg: f64| {
        let az = az_deg.to_radians();
        let el = el_deg.to_radians();
        LineOfSight::new(
            libm::cos(el) * libm::sin(az),
            libm::cos(el) * libm::cos(az),
            libm::sin(el),
        )
    };
    let rotate = |l: LineOfSight| {
        let (s_a, c_a) = (0.6_f64, 0.8_f64);
        let (s_b, c_b) = (0.28_f64, 0.96_f64);
        let y1 = c_a * l.e_y - s_a * l.e_z;
        let z1 = s_a * l.e_y + c_a * l.e_z;
        let x2 = c_b * l.e_x + s_b * z1;
        let z2 = -s_b * l.e_x + c_b * z1;
        LineOfSight::new(x2, y1, z2)
    };
    let true_step = [1.25_f64, -2.5, 0.75, 0.5, -3.25];
    let make_res = |los: &[LineOfSight], cols: &[usize]| -> Vec<f64> {
        los.iter()
            .zip(cols)
            .map(|(l, &col)| {
                -l.e_x * true_step[0] - l.e_y * true_step[1] - l.e_z * true_step[2] + true_step[col]
            })
            .collect()
    };

    // Stiff spread under 480 bits (e.g. 1e-200 vs 1e-110, ~299 bits) where
    // forming scaled normal equations squares the ratio to ~598 bits and
    // obliterates the vertical constellation inside A^T A.
    let split_los: Vec<LineOfSight> = [
        (0.0, 15.0),
        (90.0, 15.0),
        (180.0, 15.0),
        (270.0, 15.0),
        (0.0, 15.0),
        (0.0, 85.0),
    ]
    .into_iter()
    .map(|(az, el)| rotate(unit_los(az, el)))
    .collect();
    let split_cols = [3usize, 3, 3, 3, 4, 4];
    let split_res = make_res(&split_los, &split_cols);
    for light_sigma in [1.0e-195_f64, 1.0e-180_f64, 1.0e-110_f64] {
        let sigmas = [
            1.0e-200,
            1.0e-200,
            1.0e-200,
            1.0e-200,
            light_sigma,
            light_sigma,
        ];
        let step = super::whitened_step(&split_los, &split_cols, 5, sigmas.into_iter(), &split_res)
            .unwrap_or_else(|| panic!("light_sigma={light_sigma:e} should succeed"));
        for (i, (&actual, &expected)) in step.iter().zip(&true_step).enumerate() {
            assert!(
                (actual - expected).abs() <= 1.0e-12,
                "light_sigma={light_sigma:e} step[{i}]: got {actual:e}, want {expected:e}"
            );
        }
    }

    // Intermediate-weight satellites across the tier boundary (27..60 bits
    // below the heaviest tier) must neither be dropped as rank-deficient nor
    // overridden by a far weaker constellation.
    let tier_los = [
        unit_los(0.0, 15.0),
        unit_los(90.0, 15.0),
        unit_los(180.0, 15.0),
        unit_los(270.0, 15.0),
        unit_los(0.0, 85.0),
        unit_los(0.0, 85.0),
    ];
    let tier_cols = [3usize, 3, 3, 3, 3, 4];
    let tier_res = make_res(&tier_los, &tier_cols);
    for mid_sigma in [1.0e-192_f64, 1.0e-188_f64, 1.0e-182_f64] {
        let tier_sigmas = [1.0e-200, 1.0e-200, 1.0e-200, 1.0e-200, mid_sigma, 1.0e200];
        let tier_step =
            super::whitened_step(&tier_los, &tier_cols, 5, tier_sigmas.into_iter(), &tier_res)
                .unwrap_or_else(|| panic!("mid_sigma={mid_sigma:e} must remain active"));
        for (i, (&actual, &expected)) in tier_step.iter().zip(&true_step).enumerate() {
            assert!(
                (actual - expected).abs() <= 1.0e-12,
                "mid_sigma={mid_sigma:e} tier_step[{i}]: got {actual:e}, want {expected:e}"
            );
        }
    }

    // With two much weaker Galileo satellites carrying a conflicting vertical
    // residual (weight 1e764x smaller than the 1e-182 GPS satellite), the GPS
    // satellite must still govern z.
    let mut compete_los = tier_los.to_vec();
    compete_los.push(unit_los(0.0, 15.0));
    let compete_cols = [3usize, 3, 3, 3, 3, 4, 4];
    let compete_sigmas = [
        1.0e-200, 1.0e-200, 1.0e-200, 1.0e-200, 1.0e-182, 1.0e200, 1.0e200,
    ];
    let mut compete_res = make_res(&compete_los, &compete_cols);
    compete_res[5] += 100.0;
    let compete_step = super::whitened_step(
        &compete_los,
        &compete_cols,
        5,
        compete_sigmas.into_iter(),
        &compete_res,
    )
    .expect("intermediate-tier GPS satellite governs z over 1e200 Galileo");
    for (i, (&actual, &expected)) in compete_step[..4].iter().zip(&true_step[..4]).enumerate() {
        assert!(
            (actual - expected).abs() <= 1.0e-12,
            "compete_step[{i}]: got {actual:e}, want {expected:e}"
        );
    }

    // Coplanar satellites rotated into an oblique plane remain singular even
    // when three heavy observations span the 2D plane and one or two light
    // observations lie in the same plane (rounding noise onto the normal must
    // not be rescaled into a bogus rank-1 tier).
    assert!(super::whitened_step(
        &split_los[..4],
        &[3; 4],
        4,
        [1.0e-200, 1.0e-200, 1.0e-200, 1.0e200].into_iter(),
        &split_res[..4],
    )
    .is_none());
    let coplanar_multi_los: Vec<LineOfSight> = [
        (0.0, 15.0),
        (90.0, 15.0),
        (180.0, 15.0),
        (270.0, 15.0),
        (45.0, 15.0),
        (135.0, 15.0),
    ]
    .into_iter()
    .map(|(az, el)| rotate(unit_los(az, el)))
    .collect();
    let coplanar_multi_res = make_res(&coplanar_multi_los, &split_cols);
    assert!(super::whitened_step(
        &coplanar_multi_los,
        &split_cols,
        5,
        [1.0e-200, 1.0e-200, 1.0e-200, 1.0e-200, 1.0e200, 1.0e200].into_iter(),
        &coplanar_multi_res,
    )
    .is_none());

    // Three distinct weight tiers in an oblique frame (tier 1 fixes 1 axis,
    // tier 2 fixes a 2nd axis, tier 3 fixes the 3rd axis).
    let three_tier_los: Vec<LineOfSight> = [(0.0, 15.0), (180.0, 15.0), (90.0, 15.0), (0.0, 85.0)]
        .into_iter()
        .map(|(az, el)| rotate(unit_los(az, el)))
        .collect();
    let three_tier_cols = [3usize; 4];
    let three_tier_res = make_res(&three_tier_los, &three_tier_cols);
    let three_tier_step = super::whitened_step(
        &three_tier_los,
        &three_tier_cols,
        4,
        [1.0e-200, 1.0e-200, 1.0e-182, 1.0e200].into_iter(),
        &three_tier_res,
    )
    .expect("three distinct weight tiers should recover exact 3D step");
    for (i, (&actual, &expected)) in three_tier_step.iter().zip(&true_step[..4]).enumerate() {
        assert!(
            (actual - expected).abs() <= 1.0e-12,
            "three_tier_step[{i}]: got {actual:e}, want {expected:e}"
        );
    }
}

#[test]
fn whitened_step_retains_partially_coupled_tier_rows_after_rank_drop() {
    // Four unit-norm satellites where rows 2 and 3 lie inside the 28-bit tier
    // window (ratio 1e8 ~ 2^26.6) while their x/y projection times the weight
    // ratio falls below the tier-1 QR column-norm threshold (~1e-16 < n*eps).
    // Exact 100-digit mpmath solution: [1.0, 1.0, 0.0, 0.0].
    let z_small = (1.0_f64 - 1.0e-16).sqrt();
    let los_4 = [
        LineOfSight::new(0.0, 0.0, -1.0),
        LineOfSight::new(0.0, 0.0, 1.0),
        LineOfSight::new(1.0e-8, 0.0, z_small),
        LineOfSight::new(0.0, 1.0e-8, z_small),
    ];
    let step_4 = super::whitened_step(
        &los_4,
        &[3; 4],
        4,
        [1.0e-200, 1.0e-200, 1.0e-192, 1.0e-192].into_iter(),
        &[0.0, 0.0, -1.0e-8, -1.0e-8],
    )
    .expect("partially coupled tier rows must re-enter orthogonal subspace");
    for (i, (&actual, &expected)) in step_4.iter().zip(&[1.0, 1.0, 0.0, 0.0]).enumerate() {
        assert!(
            (actual - expected).abs() <= 1.0e-14,
            "step_4[{i}]: got {actual:e}, want {expected:e}"
        );
    }

    // Same coupling with nonzero z and clock step, plus angle 1e-7 at sigma ratio 2^27.
    let true_nonzero = [1.0_f64, 1.0, 5.0, 10.0];
    let res_nonzero: Vec<f64> = los_4
        .iter()
        .map(|l| {
            -l.e_x * true_nonzero[0] - l.e_y * true_nonzero[1] - l.e_z * true_nonzero[2]
                + true_nonzero[3]
        })
        .collect();
    let step_nonzero = super::whitened_step(
        &los_4,
        &[3; 4],
        4,
        [1.0e-200, 1.0e-200, 1.0e-192, 1.0e-192].into_iter(),
        &res_nonzero,
    )
    .expect("nonzero z/clock partially coupled step");
    // Binary64 residuals of magnitude ~15 m divided by the 1e-8 lateral LOS component
    // have an unavoidable O(eps * 15 / 1e-8) ~ 3e-7 m input-rounding sensitivity.
    assert!(
        (step_nonzero[0] - 1.0).abs() <= 1.0e-6,
        "step_nonzero[0] = {:.17e}",
        step_nonzero[0]
    );
    assert!(
        (step_nonzero[1] - 1.0).abs() <= 1.0e-6,
        "step_nonzero[1] = {:.17e}",
        step_nonzero[1]
    );
    assert!(
        (step_nonzero[2] - 5.0).abs() <= 1.0e-14,
        "step_nonzero[2] = {:.17e}",
        step_nonzero[2]
    );
    assert!(
        (step_nonzero[3] - 10.0).abs() <= 1.0e-14,
        "step_nonzero[3] = {:.17e}",
        step_nonzero[3]
    );

    let z_1e7 = (1.0_f64 - 1.0e-14).sqrt();
    let los_1e7 = [
        LineOfSight::new(0.0, 0.0, -1.0),
        LineOfSight::new(0.0, 0.0, 1.0),
        LineOfSight::new(1.0e-7, 0.0, z_1e7),
        LineOfSight::new(0.0, 1.0e-7, z_1e7),
    ];
    let sigma_27 = libm::scalbn(1.0e-200, 27);
    let step_1e7 = super::whitened_step(
        &los_1e7,
        &[3; 4],
        4,
        [1.0e-200, 1.0e-200, sigma_27, sigma_27].into_iter(),
        &[0.0, 0.0, -1.0e-7, -1.0e-7],
    )
    .expect("angle 1e-7 with 2^27 sigma ratio must stay full rank");
    for (i, (&actual, &expected)) in step_1e7.iter().zip(&[1.0, 1.0, 0.0, 0.0]).enumerate() {
        assert!(
            (actual - expected).abs() <= 1.0e-14,
            "step_1e7[{i}]: got {actual:e}, want {expected:e}"
        );
    }

    // Adding two much weaker satellites (sigma=1e-180, weight 1e8x smaller in x, y than
    // the 1e-192 rows) must blend properly rather than dropping the 1e-192 rows and
    // returning [100, 100, ...].
    // Exact 100-digit mpmath WLS solution:
    //   x = y = 1.000000989999990100000406,
    //   z = -9.899999900999998922004127e-31,
    //   clock = 9.899999802000001011124908e-31.
    let mut los_6 = los_4.to_vec();
    los_6.push(LineOfSight::new(1.0, 0.0, 0.0));
    los_6.push(LineOfSight::new(0.0, 1.0, 0.0));
    let step_6 = super::whitened_step(
        &los_6,
        &[3; 6],
        4,
        [1.0e-200, 1.0e-200, 1.0e-192, 1.0e-192, 1.0e-180, 1.0e-180].into_iter(),
        &[0.0, 0.0, -1.0e-8, -1.0e-8, -100.0, -100.0],
    )
    .expect("partially coupled rows must dominate 1e-180 satellites");
    let mpmath_xy = 1.000_000_989_999_990_1_f64;
    assert!(
        (step_6[0] - mpmath_xy).abs() <= 1.0e-13,
        "step_6[0]: got {:e}, want {:e}",
        step_6[0],
        mpmath_xy
    );
    assert!(
        (step_6[1] - mpmath_xy).abs() <= 1.0e-13,
        "step_6[1]: got {:e}, want {:e}",
        step_6[1],
        mpmath_xy
    );
    // Tier-1 residual coupling onto z/clock is O((sigma_0/sigma_2)^2 * |r_2|) ~ 1e-24 << eps.
    assert!(
        step_6[2].abs() <= 1.0e-22,
        "step_6[2] should stay at O(1e-24), got {:e}",
        step_6[2]
    );
    assert!(
        step_6[3].abs() <= 1.0e-22,
        "step_6[3] should stay at O(1e-24), got {:e}",
        step_6[3]
    );
}

#[test]
fn whitened_step_rejects_clustered_oblique_coplanar_cones() {
    // Orthonormal basis around the oblique cone axis n = [1, 1, 1] / sqrt(3).
    let inv_s3 = 1.0_f64 / 3.0_f64.sqrt();
    let inv_s2 = 1.0_f64 / 2.0_f64.sqrt();
    let inv_s6 = 1.0_f64 / 6.0_f64.sqrt();
    let n = [inv_s3, inv_s3, inv_s3];
    let u = [inv_s2, -inv_s2, 0.0];
    let v = [inv_s6, inv_s6, -2.0 * inv_s6];

    for r in [1.0e-3_f64, 1.0e-4, 1.0e-5] {
        let c = (1.0 - r * r).sqrt();
        let angles = [0.0_f64, 1.6, 3.2, 4.9];
        let cone_los: Vec<LineOfSight> = angles
            .iter()
            .map(|&theta| {
                let ct = libm::cos(theta);
                let st = libm::sin(theta);
                LineOfSight::new(
                    c * n[0] + r * (ct * u[0] + st * v[0]),
                    c * n[1] + r * (ct * u[1] + st * v[1]),
                    c * n[2] + r * (ct * u[2] + st * v[2]),
                )
            })
            .collect();
        let res = [1.0_f64, -2.0, 3.0, -4.0];

        // All four satellites lie in the exact affine plane e . n = sqrt(1 - r^2),
        // so [-e_i, 1] has rank 3. Both cross-tier and same-tier stiff sigmas must
        // return None instead of amplifying subtraction noise onto n.
        for sigmas in [
            [1.0e-200, 1.0e-200, 1.0e-200, 1.0e200],
            [1.0e-200, 1.0e-200, 1.0e-200, 1.0e-195],
        ] {
            let got = super::whitened_step(&cone_los, &[3; 4], 4, sigmas.into_iter(), &res);
            assert!(
                got.is_none(),
                "coplanar oblique cone r={r:e} sigmas={sigmas:?} should be singular, got {got:?}"
            );
        }

        // Positive control: replacing the 4th satellite with the pole n gives a genuine
        // off-plane separation 1 - sqrt(1 - r^2) ~ r^2 / 2 >> 16 * eps, which must solve.
        let mut full_los = cone_los[..3].to_vec();
        full_los.push(LineOfSight::new(n[0], n[1], n[2]));
        let true_step = [1.25_f64, -2.5, 0.75, 0.5];
        let full_res: Vec<f64> = full_los
            .iter()
            .map(|l| {
                -l.e_x * true_step[0] - l.e_y * true_step[1] - l.e_z * true_step[2] + true_step[3]
            })
            .collect();
        let solved = super::whitened_step(
            &full_los,
            &[3; 4],
            4,
            [1.0e-200, 1.0e-200, 1.0e-200, 1.0e200].into_iter(),
            &full_res,
        )
        .unwrap_or_else(|| panic!("full-rank cone+pole r={r:e} must solve"));
        // Condition number along n grows as O(1 / r^2), amplifying binary64 residual
        // errors by O(eps / r^2) ~ 2e-16 / r^2.
        let tol = 1.0e-12 / (r * r);
        for (i, (&actual, &expected)) in solved.iter().zip(&true_step).enumerate() {
            assert!(
                (actual - expected).abs() <= tol,
                "cone+pole r={r:e} step[{i}]: got {actual:e}, want {expected:e} (tol {tol:e})"
            );
        }
    }
}

#[test]
fn whitened_step_preserves_small_constellation_step_beside_huge_clock_residual() {
    // 1 GPS observation (sigma=1e-200, r=1e300, fixing only the GPS clock) plus
    // 4 GLONASS observations (sigma=1e200, r~1e-100) with exact finite step
    // [1e-100, -2e-100, 3e-100, 1e300, 5e-100].
    let unit_los = |az_deg: f64, el_deg: f64| {
        let az = az_deg.to_radians();
        let el = el_deg.to_radians();
        LineOfSight::new(
            libm::cos(el) * libm::sin(az),
            libm::cos(el) * libm::cos(az),
            libm::sin(el),
        )
    };
    let los = [
        LineOfSight::new(0.0, 0.0, 1.0),
        unit_los(0.0, 15.0),
        unit_los(120.0, 15.0),
        unit_los(240.0, 15.0),
        unit_los(45.0, 80.0),
    ];
    let cols = [3usize, 4, 4, 4, 4];
    let exact = [1.0e-100_f64, -2.0e-100, 3.0e-100, 1.0e300, 5.0e-100];
    let mut residuals = Vec::with_capacity(5);
    residuals.push(exact[3]);
    for l in &los[1..] {
        residuals.push(-l.e_x * exact[0] - l.e_y * exact[1] - l.e_z * exact[2] + exact[4]);
    }

    // Both stiff cross-constellation sigmas and uniform extreme sigmas must preserve
    // the GLONASS position and clock components without underflowing them to zero.
    for sigmas in [
        [1.0e-200, 1.0e200, 1.0e200, 1.0e200, 1.0e200],
        [1.0e-200, 1.0e-200, 1.0e-200, 1.0e-200, 1.0e-200],
    ] {
        let step = super::whitened_step(&los, &cols, 5, sigmas.into_iter(), &residuals)
            .unwrap_or_else(|| panic!("sigmas={sigmas:?} should recover exact step"));
        for (i, (&actual, &expected)) in step.iter().zip(&exact).enumerate() {
            assert!(
                (actual - expected).abs() <= 1.0e-12 * expected.abs(),
                "sigmas={sigmas:?} step[{i}]: got {actual:e}, want {expected:e}"
            );
        }
    }

    // Two GPS observations with equal 1e300 residuals and stiff sigmas [1e-200, 1e200]
    // fix z = 0 and gps_clk = 1e300 with zero centered residual; three GLONASS
    // observations fix x, y, glo_clk at 1e-100 without 1-ULP leakage from 1e300.
    let anchor_los = [
        LineOfSight::new(0.0, 0.0, 1.0),
        LineOfSight::new(0.0, 0.0, -1.0),
        LineOfSight::new(1.0, 0.0, 0.0),
        LineOfSight::new(0.0, 1.0, 0.0),
        LineOfSight::new(-1.0, -1.0, 0.0),
    ];
    let anchor_cols = [3usize, 3, 4, 4, 4];
    let anchor_exact = [1.0e-100_f64, -2.0e-100, 0.0, 1.0e300, 5.0e-100];
    let mut anchor_res = vec![1.0e300, 1.0e300];
    for l in &anchor_los[2..] {
        anchor_res.push(
            -l.e_x * anchor_exact[0] - l.e_y * anchor_exact[1] - l.e_z * anchor_exact[2]
                + anchor_exact[4],
        );
    }
    let anchor_step = super::whitened_step(
        &anchor_los,
        &anchor_cols,
        5,
        [1.0e-200, 1.0e200, 1.0e200, 1.0e200, 1.0e200].into_iter(),
        &anchor_res,
    )
    .expect("anchor-centered huge equal clock residuals");
    assert!((anchor_step[0] - anchor_exact[0]).abs() <= 1.0e-112);
    assert!((anchor_step[1] - anchor_exact[1]).abs() <= 1.0e-112);
    assert_eq!(anchor_step[2], 0.0);
    assert!((anchor_step[3] - anchor_exact[3]).abs() <= 1.0e288);
    assert!((anchor_step[4] - anchor_exact[4]).abs() <= 1.0e-112);

    // Cross-tier position step spanning 400 orders of magnitude (tier 1 fixes z=1e-200,
    // tier 2 fixes x=1e200, y=-2e200).
    let span_exact = [1.0e200_f64, -2.0e200, 1.0e-200, 3.0e-200, 4.0e200];
    let span_res: Vec<f64> = anchor_los
        .iter()
        .zip(anchor_cols)
        .map(|(l, col)| {
            -l.e_x * span_exact[0] - l.e_y * span_exact[1] - l.e_z * span_exact[2] + span_exact[col]
        })
        .collect();
    let span_step = super::whitened_step(
        &anchor_los,
        &anchor_cols,
        5,
        [1.0e-200, 1.0e-200, 1.0e200, 1.0e200, 1.0e200].into_iter(),
        &span_res,
    )
    .expect("cross-tier 400-decade position step");
    for (i, (&actual, &expected)) in span_step.iter().zip(&span_exact).enumerate() {
        assert!(
            (actual - expected).abs() <= 1.0e-12 * expected.abs(),
            "span_step[{i}]: got {actual:e}, want {expected:e}"
        );
    }
}

/// Stiff designs against their 1500-digit weighted least-squares solution
/// (`tests/fixtures/spp_whitened_step_wls.json`, from
/// `fixtures-generators/generate_whitened_step_wls.py`, which derives each
/// component's bound from the row-wise condition number of the design): a light
/// row whose huge residual pulls a full-rank heavy tier, a weak outlier in the
/// clock of small heavy residuals, and two clocks with orthogonal geometry whose
/// residuals differ by four hundred decades.
#[test]
fn whitened_step_keeps_every_row_contribution_in_stiff_designs() {
    let fixture = read_fixture("spp_whitened_step_wls.json");
    let cases = fixture["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 8);
    let hex_list = |value: &Value| -> Vec<f64> {
        value
            .as_array()
            .expect("array")
            .iter()
            .map(|v| bits(v.as_str().expect("bits")))
            .collect()
    };
    let decimal_list = |value: &Value| -> Vec<f64> {
        value
            .as_array()
            .expect("array")
            .iter()
            .map(|v| v.as_str().expect("decimal").parse::<f64>().expect("f64"))
            .collect()
    };
    let mut failures = Vec::new();
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let n_params = case["n_params"].as_u64().expect("n_params") as usize;
        let columns: Vec<usize> = case["columns"]
            .as_array()
            .expect("columns")
            .iter()
            .map(|v| v.as_u64().expect("column") as usize)
            .collect();
        let los: Vec<LineOfSight> = case["los"]
            .as_array()
            .expect("los")
            .iter()
            .map(|l| {
                let e = hex_list(l);
                LineOfSight::new(e[0], e[1], e[2])
            })
            .collect();
        let sigmas = hex_list(&case["sigmas"]);
        let residuals = hex_list(&case["residuals"]);
        let expected = decimal_list(&case["expected"]);
        let bound = decimal_list(&case["bound"]);
        let Some(step) =
            super::whitened_step(&los, &columns, n_params, sigmas.into_iter(), &residuals)
        else {
            failures.push(format!("{name}: no step for a finite, defined solution"));
            continue;
        };
        assert_eq!(step.len(), n_params, "{name}");
        for (i, ((&actual, &want), &allowed)) in step.iter().zip(&expected).zip(&bound).enumerate()
        {
            // The decimal reference reads back within half an ulp of itself.
            let allowed = allowed + want.abs() * f64::EPSILON;
            let within = (actual - want).abs() <= allowed;
            if !within {
                failures.push(format!(
                    "{name} step[{i}]: got {actual:e}, want {want:e} (bound {allowed:e})"
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn assert_trace_solution(
    level: &str,
    frozen: &Value,
    options: &Value,
    numerics: &dyn trust_region_least_squares::trf::HostNumerics,
) {
    use trust_region_least_squares::trf::{jacobian_2point, trf_no_bounds, TrfOptions};

    let x0: Vec<_> = frozen["initial_guess_x0"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| bits(value.as_str().unwrap()))
        .collect();
    let opts = TrfOptions {
        ftol: bits(options["ftol"].as_str().unwrap()),
        gtol: bits(options["gtol"].as_str().unwrap()),
        xtol: bits(options["xtol"].as_str().unwrap()),
        max_nfev: Some(options["max_nfev_resolved"].as_u64().unwrap() as usize),
        ..TrfOptions::default()
    };
    let exact = read_fixture("spp_trf_solution.json");
    let expected = &exact[level];
    let report = with_trace_residual(level, |residual| {
        let mut scratch = Vec::new();
        trf_no_bounds(
            &mut |x, out| *out = residual(x),
            &mut |x, f, j| {
                jacobian_2point(&mut |p, out| *out = residual(p), x, f, j, &mut scratch)
                    .expect("finite-difference Jacobian");
            },
            &x0,
            numerics,
            &opts,
        )
        .expect("trust-region solve")
    });
    assert_eq!(report.x.len(), expected["x"].as_array().unwrap().len());
    for (got, want) in report.x.iter().zip(expected["x"].as_array().unwrap()) {
        assert_eq!(
            got.to_bits(),
            bits(want.as_str().unwrap()).to_bits(),
            "{level}"
        );
    }
    assert_eq!(report.status, expected["status"].as_i64().unwrap() as i32);
    assert_eq!(report.nfev, expected["nfev"].as_u64().unwrap() as usize);
    assert_eq!(report.njev, expected["njev"].as_u64().unwrap() as usize);
}

fn independent_solve_level(level: &str) {
    let name = fixture_name(level);
    let doc = read_fixture(&name);
    let f = &doc["fixture"];
    let inputs = load_inputs(&doc, level);
    let sp3 = sp3();
    let reference = NoRelativityTerm(&sp3);

    let sol = test_support::solve_with_model_for_test(
        &reference,
        &solve_inputs(&inputs),
        true,
        SppModelRecipe::geometric_light_time_replay(),
    )
    .expect("solve converges");

    // At the converged state, the model with the term differs from this one by the
    // term alone.
    {
        let glonass_channels = std::collections::BTreeMap::<u8, i8>::new();
        let env = SatModelEnv {
            eph: &reference,
            t_rx_j2000_s: inputs.t_rx_j2000_s,
            receive_epoch: None,
            t_rx_second_of_day_s: inputs.sod_s,
            day_of_year: inputs.doy,
            corrections: inputs.corrections,
            met: ModelMet::Stated(inputs.met),
            troposphere_model: crate::spp::TroposphereModel::SaastamoinenNiell,
            glonass_channels: &glonass_channels,
            model: SppModelRecipe::geometric_light_time_replay(),
            pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
            placement_pseudoranges_m: None,
        };
        let rx = [sol.position.x_m, sol.position.y_m, sol.position.z_m];
        let b = sol.rx_clock_s * super::C_M_S;
        for observation in &inputs.observations {
            if sol.used_sats.contains(&observation.satellite_id) {
                assert_only_the_relativity_term_differs(
                    &sp3,
                    &env,
                    observation.satellite_id,
                    rx,
                    b,
                    observation.pseudorange_m,
                    &inputs.klobuchar,
                    &format!("{level}.converged.{}", observation.satellite_id),
                );
                test_support::assert_only_the_transmit_epoch_differs(
                    &reference,
                    &env,
                    observation.satellite_id,
                    rx,
                    b,
                    observation.pseudorange_m,
                    &inputs.klobuchar,
                    &format!("{level}.converged.{}", observation.satellite_id),
                );
            }
        }
    }

    // used_sats / rejected_sats match the fixture exactly (deterministic order).
    let want_used = used_sats(&doc);
    assert_eq!(sol.used_sats, want_used, "{level}: used_sats order/content");

    let want_rej = f["rejected_sats"].as_array().unwrap();
    assert_eq!(
        sol.rejected_sats.len(),
        want_rej.len(),
        "{level}: rejected count"
    );
    for (got, want) in sol.rejected_sats.iter().zip(want_rej) {
        assert_eq!(
            got.satellite_id,
            parse_prn(want["id"].as_str().unwrap()),
            "{level}: rejected id"
        );
        let want_reason = match want["reason"].as_str().unwrap() {
            "no_ephemeris" => RejectionReason::NoEphemeris,
            "low_elevation" => RejectionReason::LowElevation,
            other => panic!("unexpected rejection reason {other}"),
        };
        assert_eq!(
            got.reason, want_reason,
            "{level}: rejected reason for {}",
            got.satellite_id
        );
    }

    let fs = &f["final_solution"];
    let got = [
        sol.position.x_m,
        sol.position.y_m,
        sol.position.z_m,
        sol.rx_clock_s * super::C_M_S,
    ];
    let exact = read_fixture("spp_trf_solution.json");
    let expected_default = &exact["default_solve"][level];
    let expected_x = expected_default["x"].as_array().unwrap();
    for (index, (&actual, expected)) in got[..3].iter().zip(&expected_x[..3]).enumerate() {
        let expected = bits(expected.as_str().unwrap());
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "{level} default SPP position component {index}: {actual:.17e} vs {expected:.17e}",
        );
    }
    assert_eq!(
        sol.rx_clock_s.to_bits(),
        bits(expected_default["rx_clock_s"].as_str().unwrap()).to_bits(),
        "{level} default SPP rx_clock_s",
    );
    assert_eq!(
        sol.metadata.iterations,
        expected_default["iterations"].as_u64().unwrap() as usize,
        "{level} default SPP iterations",
    );

    // Converged position and clock versus the synthesized truth.
    let tx = fs["truth_x"].as_array().unwrap();
    let truth = [
        bits(tx[0].as_str().unwrap()),
        bits(tx[1].as_str().unwrap()),
        bits(tx[2].as_str().unwrap()),
        bits(tx[3].as_str().unwrap()),
    ];
    for (k, (g, t)) in got.iter().zip(truth.iter()).enumerate() {
        assert!(
            (g - t).abs() <= AGREEMENT_BOUND_M,
            "{level}: component {k} disagrees with truth: |{g} - {t}| = {} > {AGREEMENT_BOUND_M} m",
            (g - t).abs()
        );
    }

    // The clock-second boundary: rx_clock_s == b_m / c.
    let want_clock_s = bits(fs["truth_rx_clock_s"].as_str().unwrap());
    assert!(
        (sol.rx_clock_s - want_clock_s).abs() <= AGREEMENT_BOUND_M / super::C_M_S,
        "{level}: rx_clock_s off by {}",
        (sol.rx_clock_s - want_clock_s).abs()
    );

    assert!(sol.metadata.converged, "{level}: solver did not converge");
    assert!(sol.dop.is_some(), "{level}: DOP missing");
}

#[test]
fn independent_solve_l0_agreement() {
    independent_solve_level("L0_minimal");
}

#[test]
fn independent_solve_l1_agreement() {
    independent_solve_level("L1_iono");
}

#[test]
fn independent_solve_l2_agreement() {
    independent_solve_level("L2_tropo");
}

#[test]
fn independent_solve_l3_agreement() {
    independent_solve_level("L3_relativistic");
}

fn dop_geometry_at_reference_solution(
    fixture: &Value,
    eph: &dyn super::EphemerisSource,
    inputs: &Inputs,
) -> (super::Selection, crate::frame::Wgs84Geodetic) {
    let x = fixture["final_solution"]["x"].as_array().unwrap();
    let [rx, ry, rz, clock]: [f64; 4] = std::array::from_fn(|axis| bits(x[axis].as_str().unwrap()));
    let position = [rx, ry, rz];
    let model = SppModelRecipe::geometric_light_time_replay();
    let selection = super::select_at(
        eph,
        &crate::spp::Prepared::stated(&solve_inputs(inputs)),
        model,
        None,
        position,
        &|_| clock,
    )
    .expect("reference selection");
    let geo = super::geodetic_from_ecef(model.frame, position);
    (selection, geo)
}

fn dop_geometry_bits(selection: &super::Selection, geo: crate::frame::Wgs84Geodetic) -> Value {
    serde_json::json!({
        "los_ecef": selection.lines_of_sight.iter()
            .map(|los| [los.e_x, los.e_y, los.e_z].map(hexbits))
            .collect::<Vec<_>>(),
        "latitude_rad": hexbits(geo.lat_rad),
        "longitude_rad": hexbits(geo.lon_rad),
    })
}

#[test]
fn dop_at_reference_solution_matches_bits() {
    for &level in LEVELS {
        let doc = read_fixture(&fixture_name(level));
        let inputs = load_inputs(&doc, level);
        let sp3 = sp3();
        let sol = test_support::solve_with_model_for_test(
            &NoRelativityTerm(&sp3),
            &solve_inputs(&inputs),
            false,
            SppModelRecipe::geometric_light_time_replay(),
        )
        .expect("solve");
        let dop = sol.dop.clone().expect("dop present");
        // With the term the solve lands elsewhere, so its DOP differs, but only through
        // the term: at one used satellite of this solution the two models differ by it.
        {
            let reference = NoRelativityTerm(&sp3);
            let glonass_channels = std::collections::BTreeMap::<u8, i8>::new();
            let env = SatModelEnv {
                eph: &reference,
                t_rx_j2000_s: inputs.t_rx_j2000_s,
                receive_epoch: None,
                t_rx_second_of_day_s: inputs.sod_s,
                day_of_year: inputs.doy,
                corrections: inputs.corrections,
                met: ModelMet::Stated(inputs.met),
                troposphere_model: crate::spp::TroposphereModel::SaastamoinenNiell,
                glonass_channels: &glonass_channels,
                model: SppModelRecipe::geometric_light_time_replay(),
                pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
                placement_pseudoranges_m: None,
            };
            let observation = inputs
                .observations
                .iter()
                .find(|o| sol.used_sats.contains(&o.satellite_id))
                .expect("a used satellite");
            assert_only_the_relativity_term_differs(
                &sp3,
                &env,
                observation.satellite_id,
                [sol.position.x_m, sol.position.y_m, sol.position.z_m],
                sol.rx_clock_s * super::C_M_S,
                observation.pseudorange_m,
                &inputs.klobuchar,
                &format!("{level}.dop.{}", observation.satellite_id),
            );
        }
        // The DOP reference uses the solve's frozen sin²(elevation) weights.
        // The reported DOP uses unit weights at the solver's converged position.
        let at_solution = test_support::selection_at_solution_for_test(
            &NoRelativityTerm(&sp3),
            &solve_inputs(&inputs),
            &sol,
            SppModelRecipe::geometric_light_time_replay(),
        )
        .expect("selection at solution");
        assert_eq!(
            at_solution.used, sol.used_sats,
            "{level}: selection at the solution"
        );
        let geo = super::geodetic_from_ecef(
            SppModelRecipe::geometric_light_time_replay().frame,
            sol.position.as_array(),
        );
        let fixture = &doc["fixture"];
        let (reference_selection, reference_geo) =
            dop_geometry_at_reference_solution(fixture, &NoRelativityTerm(&sp3), &inputs);
        assert_eq!(reference_selection.used, used_sats(&doc));
        assert_eq!(
            dop_geometry_bits(&reference_selection, reference_geo),
            fixture["dop_geometry"],
            "{level}: DOP geometry"
        );
        let weights: Vec<f64> = reference_selection
            .used
            .iter()
            .map(|id| {
                bits(
                    fixture["used_sat_geometry"][id.to_string()]["weight"]
                        .as_str()
                        .unwrap(),
                )
            })
            .collect();
        let recipe_dop =
            crate::dop::dop(&reference_selection.lines_of_sight, &weights, reference_geo)
                .expect("DOP with the recipe weights");
        let unit_weights = vec![1.0; at_solution.lines_of_sight.len()];
        let own_dop = crate::dop::dop(&at_solution.lines_of_sight, &unit_weights, geo)
            .expect("DOP at unit weight");
        let want = &doc["fixture"]["dop"];
        for (label, recipe, own, got) in [
            ("gdop", recipe_dop.gdop, own_dop.gdop, dop.gdop),
            ("pdop", recipe_dop.pdop, own_dop.pdop, dop.pdop),
            ("hdop", recipe_dop.hdop, own_dop.hdop, dop.hdop),
            ("vdop", recipe_dop.vdop, own_dop.vdop, dop.vdop),
            ("tdop", recipe_dop.tdop, own_dop.tdop, dop.tdop),
        ] {
            let w = bits(want[label].as_str().unwrap());
            assert_eq!(recipe.to_bits(), w.to_bits(), "{level}: {label}");
            let rel = (got - own).abs() / own.max(1.0);
            assert!(
                rel <= 1e-9,
                "{level}: {label} reported {got}, at unit weight {own}"
            );
        }
        assert!(
            (dop.gdop - recipe_dop.gdop).abs() > 1e-6,
            "{level}: the reported DOP is the recipe's weighted DOP"
        );
    }
}

/// The L0 GPS-only trust-region solve and the selection at its reported state.
/// The selection has the solution's satellites, weights and residuals bit for
/// bit, so its lines of sight are the final rows used to compute the DOPs.
fn one_system_final_rows() -> (
    super::ReceiverSolution,
    super::Selection,
    crate::frame::Wgs84Geodetic,
) {
    let doc = read_fixture("spp_trace_L0_minimal.json");
    let inputs = solve_inputs(&load_inputs(&doc, "L0_minimal"));
    let sp3 = sp3();
    let sol = super::solve_trust_region(&sp3, &inputs, false).expect("trust-region solve");
    assert_eq!(sol.metadata.systems, [GnssSystem::Gps]);
    let model = SppModelRecipe::reference();
    let rows = test_support::selection_at_solution_for_test(&sp3, &inputs, &sol, model)
        .expect("selection at solution");
    let words = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(rows.used, sol.used_sats);
    assert_eq!(words(&rows.weights), words(&sol.weights));
    assert_eq!(words(&rows.residuals_m), words(&sol.residuals_m));
    let geo = super::geodetic_from_ecef(model.frame, sol.position.as_array());
    (sol, rows, geo)
}

/// The rows `generate_spp_single_system_dop.py` reads.
#[test]
#[ignore = "input to generate_spp_single_system_dop.py"]
fn one_system_dop_geometry_input() {
    let (_, rows, geo) = one_system_final_rows();
    let path = std::env::var_os("SPP_DOP_GEOMETRY").expect("SPP_DOP_GEOMETRY");
    let text = serde_json::to_string_pretty(&dop_geometry_bits(&rows, geo)).unwrap();
    std::fs::write(path, text + "\n").unwrap();
}

/// A one-system solution has a single clock. `dop` and
/// `rtklib_single_clock_dop` both carry NumPy's GDOP, PDOP, HDOP, VDOP and
/// TDOP from the unit-weight ECEF inverse and its position block rotated into
/// ENU on the final rows. Only `dop` tags the clock with the solve's system,
/// so the two `Dop` values are unequal as wholes.
#[test]
fn one_system_dop_scalars_match_numpy_and_only_dop_tags_the_clock() {
    let (sol, rows, geo) = one_system_final_rows();
    let fixture = read_fixture("spp_single_system_dop.json");
    assert_eq!(
        dop_geometry_bits(&rows, geo),
        fixture["geometry"],
        "final rows"
    );
    let provenance = &fixture["provenance"];
    let build = &provenance["linear_algebra"]["build"];
    assert_eq!(provenance["numpy"], "2.5.5");
    assert_eq!(provenance["linear_algebra"]["lapack"], "3.12.1");
    assert_eq!(build["script"], "build_netlib_reference.sh");
    assert_eq!(build["fp_flags"], "-ffp-contract=off -fno-fast-math");
    assert_eq!(build["fused_multiply_add_instructions"], 0);
    let numpy = ["gdop", "pdop", "hdop", "vdop", "tdop"]
        .map(|name| bits(fixture["expect"][name].as_str().unwrap()).to_bits());
    let scalars = |d: &crate::dop::Dop| [d.gdop, d.pdop, d.hdop, d.vdop, d.tdop].map(f64::to_bits);
    let tagged = |tdops: &[(GnssSystem, f64)]| {
        tdops
            .iter()
            .map(|&(system, tdop)| (system, tdop.to_bits()))
            .collect::<Vec<_>>()
    };

    let dop = sol.dop.as_ref().expect("dop");
    let single = sol
        .rtklib_single_clock_dop
        .as_ref()
        .expect("rtklib_single_clock_dop");
    assert_eq!(scalars(dop), numpy, "dop");
    assert_eq!(scalars(single), numpy, "rtklib_single_clock_dop");

    assert_eq!(tagged(&dop.system_tdops), [(GnssSystem::Gps, numpy[4])]);
    assert_eq!(tagged(&sol.system_tdops), [(GnssSystem::Gps, numpy[4])]);
    assert!(single.system_tdops.is_empty());
    assert_ne!(dop, single, "whole-value equality compares the tags");
}

// ---------------------------------------------------------------------------
// Failure/rejection behavior.
// ---------------------------------------------------------------------------

fn assert_invalid_spp_input(inputs: SolveInputs, field: &'static str, kind: SppInputErrorKind) {
    let sp3 = sp3();
    match solve(&sp3, &inputs, false) {
        Err(SppError::InvalidInput {
            field: got_field,
            kind: got_kind,
        }) => {
            assert_eq!(got_field, field);
            assert_eq!(got_kind, kind);
        }
        other => panic!("expected InvalidInput({field}, {kind:?}), got {other:?}"),
    }
}

#[test]
fn invalid_spp_scalar_inputs_are_rejected_at_entry() {
    let doc = read_fixture("spp_trace_L0_minimal.json");
    let base = solve_inputs(&load_inputs(&doc, "L0_minimal"));

    let mut inputs = base.clone();
    inputs.t_rx_j2000_s = f64::NAN;
    assert_invalid_spp_input(inputs, "t_rx_j2000_s", SppInputErrorKind::NonFinite);

    let mut inputs = base.clone();
    inputs.t_rx_second_of_day_s = -1.0;
    assert_invalid_spp_input(
        inputs,
        "t_rx_second_of_day_s",
        SppInputErrorKind::OutOfRange,
    );

    let mut inputs = base.clone();
    inputs.t_rx_second_of_day_s = 300_000.0;
    assert_invalid_spp_input(
        inputs,
        "t_rx_second_of_day_s",
        SppInputErrorKind::OutOfRange,
    );

    let mut inputs = base.clone();
    inputs.day_of_year = f64::INFINITY;
    assert_invalid_spp_input(inputs, "day_of_year", SppInputErrorKind::NonFinite);

    let mut inputs = base.clone();
    inputs.day_of_year = 367.0;
    assert_invalid_spp_input(inputs, "day_of_year", SppInputErrorKind::OutOfRange);

    let mut inputs = base;
    inputs.initial_guess[1] = f64::NAN;
    assert_invalid_spp_input(inputs, "initial_guess", SppInputErrorKind::NonFinite);
}

#[test]
fn invalid_spp_model_inputs_are_rejected_at_entry() {
    let doc = read_fixture("spp_trace_L0_minimal.json");
    let base = solve_inputs(&load_inputs(&doc, "L0_minimal"));

    for (pseudorange_m, reason) in [
        (f64::NAN, RejectionReason::NonFinitePseudorange),
        (f64::INFINITY, RejectionReason::NonFinitePseudorange),
        (0.0, RejectionReason::NonPositivePseudorange),
        (-10.0, RejectionReason::NonPositivePseudorange),
    ] {
        let mut inputs = base.clone();
        let invalid_satellite = inputs.observations[0].satellite_id;
        inputs.observations[0].pseudorange_m = pseudorange_m;
        let solution = solve(&sp3(), &inputs, false).expect("remaining observations solve");
        assert!(solution.rejected_sats.iter().any(|rejected| {
            rejected.satellite_id == invalid_satellite && rejected.reason == reason
        }));
    }

    let mut inputs = base.clone();
    inputs.klobuchar.alpha[2] = f64::NAN;
    assert_invalid_spp_input(inputs, "klobuchar", SppInputErrorKind::NonFinite);

    let mut inputs = base.clone();
    inputs.beidou_klobuchar = Some(KlobucharCoeffs {
        alpha: [0.0; 4],
        beta: [0.0, f64::INFINITY, 0.0, 0.0],
    });
    assert_invalid_spp_input(inputs, "beidou_klobuchar", SppInputErrorKind::NonFinite);

    let mut inputs = base.clone();
    inputs.galileo_nequick = Some(GalileoNequickCoeffs {
        ai0: 0.0,
        ai1: f64::NAN,
        ai2: 0.0,
    });
    assert_invalid_spp_input(inputs, "galileo_nequick", SppInputErrorKind::NonFinite);

    let doc = read_fixture("spp_trace_L2_tropo.json");
    let mut inputs = solve_inputs(&load_inputs(&doc, "L2_tropo"));
    inputs.met.pressure_hpa = 0.0;
    assert_invalid_spp_input(inputs, "met.pressure_hpa", SppInputErrorKind::NotPositive);

    let mut inputs = solve_inputs(&load_inputs(&doc, "L2_tropo"));
    inputs.met.relative_humidity = 50.0;
    assert_invalid_spp_input(
        inputs,
        "met.relative_humidity",
        SppInputErrorKind::OutOfRange,
    );

    let mut inputs = base.clone();
    inputs.robust = Some(RobustConfig {
        max_outer: 0,
        ..RobustConfig::default()
    });
    assert_invalid_spp_input(inputs, "robust.max_outer", SppInputErrorKind::NotPositive);

    for (robust, field, kind) in crate::spp::invalid_robust_configs() {
        let mut inputs = base.clone();
        inputs.robust = Some(robust);
        assert_invalid_spp_input(inputs, field, kind);
    }
}

#[test]
fn bounded_spp_inputs_accept_valid_upper_edges() {
    let doc = read_fixture("spp_trace_L2_tropo.json");
    let mut inputs = solve_inputs(&load_inputs(&doc, "L2_tropo"));
    inputs.t_rx_second_of_day_s = 86_399.999;
    inputs.day_of_year = 366.999;
    inputs.met.relative_humidity = 1.0;

    solve(&sp3(), &inputs, false).expect("valid bounded SPP inputs");
}

#[test]
fn galileo_nequick_coeffs_are_publicly_nameable_for_solve_inputs() {
    let doc = read_fixture("spp_trace_L0_minimal.json");
    let mut inputs: crate::positioning::SolveInputs =
        solve_inputs(&load_inputs(&doc, "L0_minimal"));
    let atmosphere_coeffs = crate::atmosphere::ionosphere::GalileoNequickCoeffs {
        ai0: 66.25,
        ai1: -0.16406,
        ai2: -0.0024719,
    };
    let rinex_coeffs: crate::rinex::nav::GalileoNequickCoeffs = atmosphere_coeffs;
    let positioning_coeffs: crate::positioning::GalileoNequickCoeffs = rinex_coeffs;

    inputs.galileo_nequick = Some(positioning_coeffs);

    assert_eq!(inputs.galileo_nequick, Some(positioning_coeffs));
}

#[test]
fn galileo_ionosphere_takes_gps_klobuchar_unless_nequick_g_coefficients_are_supplied() {
    let doc = read_fixture("spp_trace_L1_iono.json");
    let fixture_inputs = load_inputs(&doc, "L1_iono");
    let mut solve_inputs = solve_inputs(&fixture_inputs);
    solve_inputs.corrections = Corrections::IONO;

    let sp3 = sp3();
    let glonass_channels = std::collections::BTreeMap::<u8, i8>::new();
    let env = SatModelEnv {
        eph: &sp3,
        t_rx_j2000_s: fixture_inputs.t_rx_j2000_s,
        receive_epoch: None,
        t_rx_second_of_day_s: fixture_inputs.sod_s,
        day_of_year: fixture_inputs.doy,
        corrections: Corrections::IONO,
        met: ModelMet::Stated(fixture_inputs.met),
        troposphere_model: crate::spp::TroposphereModel::SaastamoinenNiell,
        glonass_channels: &glonass_channels,
        model: SppModelRecipe::reference(),
        pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
        placement_pseudoranges_m: None,
    };
    let tr = doc["fixture"]["inputs"]["rx_truth_ecef_m"]
        .as_array()
        .unwrap();
    let rx = [
        bits(tr[0].as_str().unwrap()),
        bits(tr[1].as_str().unwrap()),
        bits(tr[2].as_str().unwrap()),
    ];
    let state = [rx[0], rx[1], rx[2], 0.0];
    let p_seed = 22_000_000.0;
    let gal_coeffs = GalileoNequickCoeffs {
        ai0: 66.25,
        ai1: -0.16406,
        ai2: -0.0024719,
    };

    let find_sat = |system, ionosphere| {
        (1..=64).find_map(|prn| {
            let sat = GnssSatelliteId::new(system, prn).ok()?;
            test_support::sat_model_with_ionosphere_for_test(&env, sat, rx, 0.0, p_seed, ionosphere)
                .map(|model| (sat, model))
        })
    };

    let (gal_sat, gal_model) = find_sat(GnssSystem::Galileo, SppIonosphere::NequickG(gal_coeffs))
        .expect("SP3 fixture has a Galileo satellite");
    // The NeQuick-G term is the group delay along the ray to the satellite's position
    // at transmission, at the UTC month and hour of the receive epoch. The fixture
    // epoch is 2020-06-24 12:00:00 GPS, which is 11:59:42 UTC (GPS - UTC = 18 s).
    assert_eq!(
        fixture_inputs.t_rx_j2000_s.to_bits(),
        646_272_000.0_f64.to_bits()
    );
    assert_eq!(fixture_inputs.sod_s.to_bits(), 43_200.0_f64.to_bits());
    let receiver = super::geodetic_from_ecef(SppModelRecipe::reference().frame, rx);
    let satellite =
        super::geodetic_from_ecef(SppModelRecipe::reference().frame, gal_model.sat_rot_ecef_m);
    let expected_delay = crate::ionex::nequick_g_delay_m(
        &gal_coeffs,
        &crate::ionex::NequickGRayEval {
            month: 6,
            utc_hours: 43_182.0 / 3600.0,
            station_lon_deg: receiver.lon_rad.to_degrees(),
            station_lat_deg: receiver.lat_rad.to_degrees(),
            station_height_m: receiver.height_m,
            satellite_lon_deg: satellite.lon_rad.to_degrees(),
            satellite_lat_deg: satellite.lat_rad.to_degrees(),
            satellite_height_m: satellite.height_m,
        },
        super::F_L1_HZ,
    )
    .expect("NeQuick-G delay");
    assert_eq!(gal_model.iono_m.to_bits(), expected_delay.to_bits());
    assert_eq!(
        gal_model.iono_variance_m2.to_bits(),
        (0.25 * expected_delay * expected_delay).to_bits()
    );
    let gal_klobuchar = test_support::sat_model_with_ionosphere_for_test(
        &env,
        gal_sat,
        rx,
        0.0,
        p_seed,
        SppIonosphere::Klobuchar(fixture_inputs.klobuchar),
    )
    .expect("same Galileo satellite is modeled with Klobuchar");
    assert_ne!(
        gal_model.iono_m.to_bits(),
        gal_klobuchar.iono_m.to_bits(),
        "Galileo NeQuick-G path must be distinct from GPS Klobuchar"
    );

    solve_inputs.observations = vec![Observation {
        satellite_id: gal_sat,
        pseudorange_m: p_seed,
    }];
    // Without Galileo coefficients Galileo takes the GPS Klobuchar delay, as RTKLIB
    // `ionocorr` does with `IONOOPT_BRDC`.
    solve_inputs.galileo_nequick = None;
    let default = super::residual_unweighted(
        &sp3,
        &[gal_sat],
        &[(gal_sat, p_seed)],
        &state,
        &crate::spp::Prepared::stated(&solve_inputs),
        SppModelRecipe::reference(),
    )
    .expect("Galileo residual evaluates");
    assert_eq!(
        default[0].to_bits(),
        (p_seed - gal_klobuchar.p_hat_m).to_bits(),
        "Galileo takes the GPS Klobuchar delay by default"
    );
    solve_inputs.galileo_nequick = Some(gal_coeffs);
    let got = super::residual_unweighted(
        &sp3,
        &[gal_sat],
        &[(gal_sat, p_seed)],
        &state,
        &crate::spp::Prepared::stated(&solve_inputs),
        SppModelRecipe::reference(),
    )
    .expect("Galileo residual evaluates");
    assert_eq!(
        got[0].to_bits(),
        (p_seed - gal_model.p_hat_m).to_bits(),
        "SolveInputs with GAL coefficients must dispatch Galileo to NeQuick-G"
    );
    assert_ne!(
        got[0].to_bits(),
        (p_seed - gal_klobuchar.p_hat_m).to_bits(),
        "Galileo residual must not use the GPS Klobuchar result"
    );

    let (gps_sat, gps_model) = find_sat(
        GnssSystem::Gps,
        SppIonosphere::Klobuchar(fixture_inputs.klobuchar),
    )
    .expect("SP3 fixture has a GPS satellite");
    solve_inputs.observations = vec![Observation {
        satellite_id: gps_sat,
        pseudorange_m: p_seed,
    }];
    let gps = super::residual_unweighted(
        &sp3,
        &[gps_sat],
        &[(gps_sat, p_seed)],
        &state,
        &crate::spp::Prepared::stated(&solve_inputs),
        SppModelRecipe::reference(),
    )
    .expect("GPS residual evaluates");
    assert_eq!(
        gps[0].to_bits(),
        (p_seed - gps_model.p_hat_m).to_bits(),
        "GPS must remain on Klobuchar even when Galileo coefficients are present"
    );
}

/// NeQuick-G's time inputs are the UTC month and UT hour. Ten seconds after GPS
/// midnight on 2020-07-01 is 2020-06-30 23:59:52 UTC (GPS - UTC = 18 s), so the
/// ray takes June and hour 86392 / 3600, not July and hour 10 / 3600.
#[test]
fn nequick_g_takes_the_utc_month_and_hour_across_gps_midnight() {
    let doc = read_fixture("spp_trace_L1_iono.json");
    let fixture_inputs = load_inputs(&doc, "L1_iono");
    let sp3 = sp3();
    let glonass_channels = std::collections::BTreeMap::<u8, i8>::new();
    let gps_epoch = crate::astro::time::RtklibEpoch::from_civil(2020, 7, 1, 0, 0, 10.0)
        .expect("GPS receive epoch");
    let (whole, fraction) = gps_epoch.parts();
    assert_eq!(fraction.to_bits(), 0.0_f64.to_bits());
    let env = SatModelEnv {
        eph: &sp3,
        t_rx_j2000_s: whole as f64,
        receive_epoch: None,
        t_rx_second_of_day_s: 10.0,
        day_of_year: 183.0,
        corrections: Corrections::IONO,
        met: ModelMet::Stated(fixture_inputs.met),
        troposphere_model: crate::spp::TroposphereModel::SaastamoinenNiell,
        glonass_channels: &glonass_channels,
        model: SppModelRecipe::reference(),
        pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
        placement_pseudoranges_m: None,
    };
    let coeffs = GalileoNequickCoeffs {
        ai0: 66.25,
        ai1: -0.16406,
        ai2: -0.0024719,
    };
    let frame = SppModelRecipe::reference().frame;
    let receiver_ecef = [4_027_893.0, 307_045.0, 4_919_475.0];
    let satellite_ecef = [15_600_000.0, 8_200_000.0, 22_700_000.0];
    let receiver = super::geodetic_from_ecef(frame, receiver_ecef);
    let satellite = super::geodetic_from_ecef(frame, satellite_ecef);
    let delay_at = |month: u8, utc_hours: f64| {
        crate::ionex::nequick_g_delay_m(
            &coeffs,
            &crate::ionex::NequickGRayEval {
                month,
                utc_hours,
                station_lon_deg: receiver.lon_rad.to_degrees(),
                station_lat_deg: receiver.lat_rad.to_degrees(),
                station_height_m: receiver.height_m,
                satellite_lon_deg: satellite.lon_rad.to_degrees(),
                satellite_lat_deg: satellite.lat_rad.to_degrees(),
                satellite_height_m: satellite.height_m,
            },
            super::F_L1_HZ,
        )
        .expect("NeQuick-G delay")
    };

    let got = super::nequick_g_slant_delay_m(
        &env,
        &coeffs,
        frame,
        receiver,
        satellite_ecef,
        super::F_L1_HZ,
    )
    .expect("NeQuick-G slant delay");

    let utc = delay_at(6, 86_392.0 / 3600.0);
    let gps_calendar = delay_at(7, 10.0 / 3600.0);
    assert_eq!(got.to_bits(), utc.to_bits(), "{got} vs {utc}");
    assert_ne!(utc.to_bits(), gps_calendar.to_bits());
}

#[test]
fn unused_met_is_ignored_without_troposphere_correction() {
    let doc = read_fixture("spp_trace_L0_minimal.json");
    let base = solve_inputs(&load_inputs(&doc, "L0_minimal"));
    assert_eq!(base.corrections, Corrections::NONE);

    let sp3 = sp3();
    let standard = solve(&sp3, &base, false).expect("solve with standard met");

    let mut zero_met = base;
    zero_met.met = SurfaceMet {
        pressure_hpa: 0.0,
        temperature_k: 0.0,
        relative_humidity: 0.0,
    };
    let placeholder = solve(&sp3, &zero_met, false).expect("solve with unused zero met");

    assert_eq!(
        placeholder.position.x_m.to_bits(),
        standard.position.x_m.to_bits()
    );
    assert_eq!(
        placeholder.position.y_m.to_bits(),
        standard.position.y_m.to_bits()
    );
    assert_eq!(
        placeholder.position.z_m.to_bits(),
        standard.position.z_m.to_bits()
    );
    assert_eq!(
        placeholder.rx_clock_s.to_bits(),
        standard.rx_clock_s.to_bits()
    );
    assert_eq!(
        placeholder.system_clocks_s.len(),
        standard.system_clocks_s.len()
    );
    for ((got_system, got_clock), (want_system, want_clock)) in placeholder
        .system_clocks_s
        .iter()
        .zip(&standard.system_clocks_s)
    {
        assert_eq!(got_system, want_system);
        assert_eq!(got_clock.to_bits(), want_clock.to_bits());
    }
    assert_eq!(placeholder.dop, standard.dop);
    assert_eq!(placeholder.residuals_m.len(), standard.residuals_m.len());
    for (got, want) in placeholder.residuals_m.iter().zip(&standard.residuals_m) {
        assert_eq!(got.to_bits(), want.to_bits());
    }
    assert_eq!(placeholder.used_sats, standard.used_sats);
    assert_eq!(placeholder.rejected_sats, standard.rejected_sats);
    assert_eq!(placeholder.geometry_quality, standard.geometry_quality);
    assert_eq!(placeholder.metadata, standard.metadata);
}

#[derive(Debug, Clone)]
struct SyntheticEphemeris {
    positions: Vec<(GnssSatelliteId, [f64; 3])>,
}

impl super::EphemerisSource for SyntheticEphemeris {
    fn position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        _t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        self.positions
            .iter()
            .find(|(id, _)| *id == sat)
            .map(|(_, position)| (*position, 0.0))
    }
}

fn normalized(v: [f64; 3]) -> [f64; 3] {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    [v[0] / n, v[1] / n, v[2] / n]
}

fn synthetic_spp_case(directions: &[[f64; 3]]) -> (SyntheticEphemeris, SolveInputs) {
    synthetic_spp_case_at([6_378_137.0, 0.0, 0.0], directions)
}

/// [`synthetic_spp_case`] for a receiver at `receiver`, the satellites in the ECEF
/// `directions` from it.
fn synthetic_spp_case_at(
    receiver: [f64; 3],
    directions: &[[f64; 3]],
) -> (SyntheticEphemeris, SolveInputs) {
    let range_m = 22_000_000.0;
    let positions = directions
        .iter()
        .enumerate()
        .map(|(idx, direction)| {
            let sat =
                GnssSatelliteId::new(GnssSystem::Gps, (idx + 1) as u8).expect("valid satellite id");
            let unit = normalized(*direction);
            (
                sat,
                [
                    receiver[0] + range_m * unit[0],
                    receiver[1] + range_m * unit[1],
                    receiver[2] + range_m * unit[2],
                ],
            )
        })
        .collect::<Vec<_>>();
    let eph = SyntheticEphemeris { positions };
    let env = SatModelEnv {
        eph: &eph,
        t_rx_j2000_s: 646_229_000.0,
        receive_epoch: None,
        t_rx_second_of_day_s: 200.0,
        day_of_year: 176.0,
        corrections: Corrections::NONE,
        met: ModelMet::Stated(SurfaceMet::STANDARD_SEA_LEVEL),
        troposphere_model: crate::spp::TroposphereModel::Rtklib,
        glonass_channels: &std::collections::BTreeMap::new(),
        model: SppModelRecipe::reference(),
        pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
        placement_pseudoranges_m: None,
    };
    let observations = eph
        .positions
        .iter()
        .map(|(sat, position)| {
            #[allow(clippy::disallowed_methods)] // literal exponents
            let mut pseudorange_m = ((position[0] - receiver[0]).powi(2)
                + (position[1] - receiver[1]).powi(2)
                + (position[2] - receiver[2]).powi(2))
            .sqrt();
            for _ in 0..100 {
                let next = super::sat_model(
                    &env,
                    *sat,
                    receiver,
                    0.0,
                    pseudorange_m,
                    SppIonosphere::Klobuchar(KlobucharCoeffs {
                        alpha: [0.0; 4],
                        beta: [0.0; 4],
                    }),
                )
                .expect("synthetic satellite is modeled")
                .p_hat_m;
                if next.to_bits() == pseudorange_m.to_bits() {
                    break;
                }
                pseudorange_m = next;
            }
            Observation {
                satellite_id: *sat,
                pseudorange_m,
            }
        })
        .collect();
    (
        eph,
        SolveInputs {
            observations,
            t_rx_j2000_s: 646_229_000.0,
            t_rx_second_of_day_s: 200.0,
            day_of_year: 176.0,
            initial_guess: [receiver[0], receiver[1], receiver[2], 0.0],
            corrections: Corrections::NONE,
            klobuchar: KlobucharCoeffs {
                alpha: [0.0; 4],
                beta: [72_000.0, 0.0, 0.0, 0.0],
            },
            beidou_klobuchar: None,
            galileo_nequick: None,
            sbas_iono: None,
            glonass_channels: std::collections::BTreeMap::new(),
            met: SurfaceMet::default(),
            robust: None,
            pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
            qzss_clock: crate::spp::QzssClock::Gps,
            troposphere_model: crate::spp::TroposphereModel::Rtklib,
        },
    )
}

/// Like an SSR source outside the UT1 table: one satellite's state is refused
/// under `Strict` and accepted with a reported departure under `Permissive`.
struct Ut1PolicyEphemeris {
    inner: SyntheticEphemeris,
    satellite: GnssSatelliteId,
    mode: crate::astro::time::ValidityMode,
}

impl super::EphemerisSource for Ut1PolicyEphemeris {
    fn position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        self.try_position_clock_at_j2000_s(sat, t_j2000_s)
            .ok()
            .flatten()
            .map(|state| state.value)
    }

    fn try_position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<Option<crate::astro::time::Validated<super::PositionClock>>, crate::Error> {
        use crate::astro::time::{DegradeReason, Validated, ValidityMode};
        let state = self.inner.position_clock_at_j2000_s(sat, t_j2000_s);
        if sat != self.satellite {
            return Ok(state.map(Validated::ok));
        }
        match self.mode {
            ValidityMode::Strict => Err(crate::Error::Ut1OutsideCoverage(
                DegradeReason::AfterCoverage,
            )),
            ValidityMode::Permissive => {
                Ok(state.map(|state| Validated::degraded(state, DegradeReason::AfterCoverage)))
            }
        }
    }
}

#[test]
fn spp_fails_on_a_ut1_refusal_instead_of_dropping_the_satellite() {
    use crate::astro::time::{DegradeReason, ValidityMode};
    // Six satellites: without the refused one the other five still solve, so
    // a solve that dropped it would return a solution.
    let directions = [
        [0.85, 0.20, 0.49],
        [0.60, -0.62, 0.50],
        [0.70, 0.62, -0.35],
        [0.92, -0.15, -0.36],
        [0.40, 0.10, 0.91],
        [0.55, 0.80, 0.24],
    ];
    let (eph, inputs) = synthetic_spp_case(&directions);
    let refused = eph.positions[0].0;
    let source = |mode| Ut1PolicyEphemeris {
        inner: eph.clone(),
        satellite: refused,
        mode,
    };

    let strict = source(ValidityMode::Strict);
    assert!(matches!(
        solve(&strict, &inputs, false),
        Err(SppError::Ut1OutsideCoverage(DegradeReason::AfterCoverage))
    ));
    let coarse = super::SolvePolicy {
        coarse_search_seeds: Some(4),
        ..super::SolvePolicy::default()
    };
    assert!(matches!(
        super::solve_with_policy(&strict, &inputs, false, coarse),
        Err(super::SolvePolicyError::Solve(
            SppError::Ut1OutsideCoverage(DegradeReason::AfterCoverage)
        ))
    ));

    let plain = solve(&eph, &inputs, false).expect("in-table SPP solves");
    assert_eq!(plain.metadata.ut1_degraded, None);

    let permissive =
        solve(&source(ValidityMode::Permissive), &inputs, false).expect("permissive SPP solves");
    assert!(permissive.used_sats.contains(&refused));
    assert_eq!(
        permissive.metadata.ut1_degraded,
        Some(DegradeReason::AfterCoverage)
    );
    // The accepted state is the same state, so the solution is unchanged.
    assert_eq!(
        permissive.position.as_array().map(f64::to_bits),
        plain.position.as_array().map(f64::to_bits)
    );
    assert_eq!(permissive.used_sats, plain.used_sats);
}

#[test]
fn geometry_quality_zero_redundancy_spp_emits_unvalidated_point() {
    //! Clean-room synthetic SPP geometry: four full-rank pseudorange equations
    //! for four receiver states, with pseudoranges generated by the same
    //! physical range model fixed point and no measurement noise.

    let directions = [
        [0.85, 0.20, 0.49],
        [0.60, -0.62, 0.50],
        [0.70, 0.62, -0.35],
        [0.92, -0.15, -0.36],
    ];
    let (eph, inputs) = synthetic_spp_case(&directions);

    let solution = solve(&eph, &inputs, false).expect("zero-redundancy SPP solves");

    assert_eq!(
        solution.geometry_quality.tier,
        ObservabilityTier::ZeroRedundancy
    );
    assert_eq!(solution.geometry_quality.redundancy, 0);
    assert!(!solution.geometry_quality.covariance_validated);
    assert!(!solution.geometry_quality.raim_checkable);
    assert_eq!(solution.metadata.redundancy, 0);
    assert!(!solution.metadata.raim_checkable);
    assert!(solution
        .residuals_m
        .iter()
        .all(|residual| residual.abs() <= f64::EPSILON));
}

#[test]
fn geometry_quality_weak_spp_emits_unclamped_large_gdop() {
    //! Clean-room synthetic SPP geometry with five clustered satellites. The
    //! design is full rank with one residual degree of freedom, but the geometry
    //! projection is deliberately large.

    let directions = [
        [0.44974122498328417, -0.8581153514788689, 0.2477314556265159],
        [0.20081904418348107, 0.5332143328087052, 0.8217993591994339],
        [0.43760604888398824, -0.4903647504582244, 0.7536865114145189],
        [
            0.2148508784686108,
            -0.9558725523345635,
            -0.20036657334663732,
        ],
        [0.30949187488876595, 0.3289789392404428, 0.8921813923827763],
    ];
    let (eph, inputs) = synthetic_spp_case(&directions);

    let solution = solve(&eph, &inputs, false).expect("weak SPP geometry still solves");
    let dop = solution.dop.as_ref().expect("weak full-rank DOP");

    assert_eq!(solution.geometry_quality.tier, ObservabilityTier::Weak);
    assert!(solution.geometry_quality.raim_checkable);
    assert!(solution.geometry_quality.covariance_validated);
    assert!(
        dop.gdop > 10.0,
        "GDOP should remain large, got {}",
        dop.gdop
    );
    assert_eq!(solution.geometry_quality.gdop.to_bits(), dop.gdop.to_bits());
}

fn degenerate_geometry_case() -> (crate::sp3::Sp3, SolveInputs) {
    let bytes = std::fs::read(fixture_path("sp3/degenerate_coincident_5sat.sp3"))
        .expect("read degenerate SP3");
    let sp3 = crate::sp3::Sp3::parse(&bytes).expect("parse degenerate SP3");

    // Identical pseudorange for every satellite, so the Sagnac rotation is the
    // same for all of them and the rows stay coincident (rank-deficient).
    let p = 20_181_863.0;
    let observations = (1..=5)
        .map(|prn| Observation {
            satellite_id: GnssSatelliteId::new(GnssSystem::Gps, prn).expect("valid satellite id"),
            pseudorange_m: p,
        })
        .collect();

    (
        sp3,
        SolveInputs {
            observations,
            // A receive epoch inside the product's [00:00, 00:15] window.
            t_rx_j2000_s: 646_229_000.0,
            t_rx_second_of_day_s: 200.0,
            day_of_year: 176.0,
            initial_guess: [6_378_137.0, 0.0, 0.0, 0.0],
            corrections: Corrections::NONE,
            klobuchar: KlobucharCoeffs {
                alpha: [0.0; 4],
                beta: [0.0; 4],
            },
            beidou_klobuchar: None,
            galileo_nequick: None,
            sbas_iono: None,
            glonass_channels: std::collections::BTreeMap::new(),
            met: SurfaceMet {
                pressure_hpa: 1013.25,
                temperature_k: 288.15,
                relative_humidity: 0.5,
            },
            robust: None,
            pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
            qzss_clock: crate::spp::QzssClock::Gps,
            troposphere_model: crate::spp::TroposphereModel::Rtklib,
        },
    )
}

/// Fewer than four usable satellites is the documented underdetermined failure.
#[test]
fn too_few_satellites_rejected() {
    let doc = read_fixture("spp_trace_L0_minimal.json");
    let mut inputs = load_inputs(&doc, "L0_minimal");
    // Keep only the first three used satellites' observations.
    let used = used_sats(&doc);
    let keep: Vec<_> = used.iter().take(3).copied().collect();
    inputs
        .observations
        .retain(|o| keep.contains(&o.satellite_id));
    let sp3 = sp3();
    match solve(&sp3, &solve_inputs(&inputs), false) {
        Err(SppError::TooFewSatellites { used, required }) => {
            // GPS-only here, so the requirement is the classic four.
            assert!(used < 4, "expected <4 usable, got {used}");
            assert_eq!(required, 4, "single-system solve requires 4 satellites");
        }
        other => panic!("expected TooFewSatellites, got {other:?}"),
    }
}

/// A satellite present in the observations but absent from the SP3 product is
/// rejected with `no_ephemeris` (the residual path must error/skip it, never
/// panic), and the solve still succeeds on the remaining satellites.
#[test]
fn no_ephemeris_satellite_is_rejected() {
    let doc = read_fixture("spp_trace_L0_minimal.json");
    let mut inputs = load_inputs(&doc, "L0_minimal");
    // GPS PRN 99 is not in the product, so it has no ephemeris at any epoch.
    let ghost = GnssSatelliteId {
        system: GnssSystem::Gps,
        prn: 99,
    };
    inputs.observations.push(Observation {
        satellite_id: ghost,
        pseudorange_m: 2.2e7,
    });

    let sp3 = sp3();
    let sol =
        solve(&sp3, &solve_inputs(&inputs), false).expect("solve succeeds on the real satellites");
    assert!(
        sol.rejected_sats
            .iter()
            .any(|r| r.satellite_id == ghost && r.reason == RejectionReason::NoEphemeris),
        "ghost satellite should be rejected with no_ephemeris; rejected = {:?}",
        sol.rejected_sats
    );
}

/// Duplicate observations for the same satellite are rejected deterministically
/// (by the smallest repeated id), so the result can never depend on input order.
#[test]
fn invalid_rejection_order_is_independent_of_observation_order() {
    let doc = read_fixture("spp_trace_L0_minimal.json");
    let mut inputs = solve_inputs(&load_inputs(&doc, "L0_minimal"));
    let source = sp3();
    let satellite_id = "G08".parse().unwrap();
    inputs.observations.push(Observation {
        satellite_id,
        pseudorange_m: f64::NAN,
    });
    inputs.observations.push(Observation {
        satellite_id,
        pseudorange_m: -1.0,
    });
    let first = solve(&source, &inputs, false).unwrap();
    let first_fde = crate::quality::fde_spp(&source, &inputs, false, &Default::default()).unwrap();
    inputs.observations.reverse();
    assert_eq!(
        format!("{:?}", solve(&source, &inputs, false).unwrap()),
        format!("{first:?}")
    );
    assert_eq!(
        format!(
            "{:?}",
            crate::quality::fde_spp(&source, &inputs, false, &Default::default()).unwrap()
        ),
        format!("{first_fde:?}")
    );
}

#[test]
fn invalid_duplicate_is_rejected_before_duplicate_validation() {
    let doc = read_fixture("spp_trace_L0_minimal.json");
    let mut inputs = load_inputs(&doc, "L0_minimal");
    let satellite = inputs.observations[0].satellite_id;
    inputs.observations.push(Observation {
        satellite_id: satellite,
        pseudorange_m: f64::NAN,
    });
    let source = sp3();
    let solution = solve(&source, &solve_inputs(&inputs), false)
        .expect("valid fixture observations still solve");
    assert!(solution
        .rejected_sats
        .iter()
        .any(|rejected| rejected.satellite_id == satellite
            && rejected.reason == RejectionReason::NonFinitePseudorange));
}

#[test]
fn invalid_duplicate_does_not_change_doppler_or_used_geometry() {
    use super::{evaluate_used, solve_with_doppler_velocity, DopplerObservation, IterateState};
    let doc = read_fixture("spp_trace_L0_minimal.json");
    let clean = solve_inputs(&load_inputs(&doc, "L0_minimal"));
    let source = sp3();
    let solution = solve(&source, &clean, false).unwrap();
    let doppler: Vec<_> = solution
        .used_sats
        .iter()
        .map(|&satellite_id| DopplerObservation {
            satellite_id,
            doppler_hz: 100.0,
            carrier_hz: 1_575_420_000.0,
            sat_clock_drift_s_s: 0.0,
        })
        .collect();
    let expected = solve_with_doppler_velocity(&source, &clean, &doppler, false).unwrap();
    assert!(expected.velocity.is_some());
    let state = IterateState::from_initial_guess(clean.initial_guess);
    let expected_geometry = evaluate_used(
        &source,
        &crate::spp::Prepared::stated(&clean),
        SppModelRecipe::reference(),
        None,
        &solution.used_sats,
        &state,
    )
    .unwrap()
    .unwrap();
    for first in [false, true] {
        let mut inputs = clean.clone();
        let invalid = Observation {
            satellite_id: solution.used_sats[0],
            pseudorange_m: f64::NAN,
        };
        if first {
            inputs.observations.insert(0, invalid);
        } else {
            inputs.observations.push(invalid);
        }
        let actual = solve_with_doppler_velocity(&source, &inputs, &doppler, false).unwrap();
        assert_eq!(actual.velocity, expected.velocity);
        assert!(actual
            .receiver
            .rejected_sats
            .iter()
            .any(|r| r.satellite_id == invalid.satellite_id
                && r.reason == RejectionReason::NonFinitePseudorange));
        let geometry = evaluate_used(
            &source,
            &crate::spp::Prepared::stated(&inputs),
            SppModelRecipe::reference(),
            None,
            &solution.used_sats,
            &state,
        )
        .unwrap()
        .unwrap();
        assert_eq!(geometry, expected_geometry);
    }
}

#[test]
fn duplicate_observation_is_rejected() {
    let doc = read_fixture("spp_trace_L0_minimal.json");
    let mut inputs = load_inputs(&doc, "L0_minimal");
    let dup = inputs.observations[0];
    // Push a second observation for the same satellite with a different range.
    inputs.observations.push(Observation {
        satellite_id: dup.satellite_id,
        pseudorange_m: dup.pseudorange_m + 1234.5,
    });

    let sp3 = sp3();
    match solve(&sp3, &solve_inputs(&inputs), false) {
        Err(SppError::DuplicateObservation { satellite }) => {
            assert_eq!(satellite, dup.satellite_id)
        }
        other => panic!("expected DuplicateObservation, got {other:?}"),
    }
}

/// The residual path returns `Err(satellite)` instead of panicking when a used
/// satellite cannot be modeled at the query state. This is the condition
/// `solve()` records in its closure and surfaces as `SppError::EphemerisLost`
/// if it occurs during a solver probe (the harder case where a satellite
/// survives selection and then drops). With real SP3 coverage a
/// selection-surviving satellite does not actually drop across the bounded
/// transmit-time probes, so the `Err` path itself is exercised directly here to
/// lock in the no-panic guarantee the solver relies on.
#[test]
fn residual_errs_instead_of_panicking_on_unmodelable_satellite() {
    let doc = read_fixture("spp_trace_L0_minimal.json");
    let si = solve_inputs(&load_inputs(&doc, "L0_minimal"));
    let sp3 = sp3();

    // A satellite with no ephemeris in the product, placed in the `used` set as
    // if it had survived selection; the residual must error on it, not panic.
    let ghost = GnssSatelliteId {
        system: GnssSystem::Gps,
        prn: 99,
    };
    let used = [ghost];
    let obs_by_id = [(ghost, 2.2e7)];
    let r = super::residual_unweighted(
        &sp3,
        &used,
        &obs_by_id,
        &si.initial_guess,
        &crate::spp::Prepared::stated(&si),
        SppModelRecipe::reference(),
    );
    assert_eq!(
        r,
        Err(ghost),
        "residual must return Err for an unmodelable used satellite, never panic"
    );
}

/// The solve's rejected set, reasons, and order match the fixture exactly. This
/// L0 geometry exercises the `low_elevation` mask; the `no_ephemeris` branch is
/// covered separately by `no_ephemeris_satellite_is_rejected`.
#[test]
fn rejection_reasons_match_fixture() {
    let doc = read_fixture("spp_trace_L0_minimal.json");
    let inputs = load_inputs(&doc, "L0_minimal");
    let sp3 = sp3();
    let sol = solve(&sp3, &solve_inputs(&inputs), false).expect("solve");

    let want: Vec<(GnssSatelliteId, RejectionReason)> = doc["fixture"]["rejected_sats"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            let id = parse_prn(r["id"].as_str().unwrap());
            let reason = match r["reason"].as_str().unwrap() {
                "no_ephemeris" => RejectionReason::NoEphemeris,
                "low_elevation" => RejectionReason::LowElevation,
                other => panic!("unexpected reason {other}"),
            };
            (id, reason)
        })
        .collect();

    let got: Vec<(GnssSatelliteId, RejectionReason)> = sol
        .rejected_sats
        .iter()
        .map(|r| (r.satellite_id, r.reason))
        .collect();
    assert_eq!(
        got, want,
        "rejected set/reasons/order diverged from fixture"
    );
    // At least one low-elevation rejection exists in this geometry.
    assert!(
        want.iter()
            .any(|(_, r)| *r == RejectionReason::LowElevation),
        "fixture should exercise the low-elevation mask"
    );
}

/// A degenerate geometry - several satellites at coincident positions, so every
/// line-of-sight row is identical and the design matrix is rank-deficient - must
/// route through the typed singular-geometry error and return no point.
#[test]
fn rank_deficient_spp_geometry_returns_singular_error() {
    let (sp3, inputs) = degenerate_geometry_case();

    match solve(&sp3, &inputs, false) {
        Err(SppError::Singular(_)) => {}
        other => panic!("expected SppError::Singular, got {other:?}"),
    }
}

#[test]
fn policy_rank_deficient_geometry_routes_singular_error() {
    let (sp3, inputs) = degenerate_geometry_case();

    match solve_with_policy(&sp3, &inputs, false, SolvePolicy::default()) {
        Err(SolvePolicyError::Solve(SppError::Singular(_))) => {}
        other => panic!("expected singular solve error, got {other:?}"),
    }
}

#[test]
fn policy_validation_applies_max_pdop() {
    let store = esbc_broadcast_store();
    let (inputs, _) = esbc_first_epoch_inputs([3_582_135.0, 532_569.0, 5_232_779.0, 0.0]);
    let policy = SolvePolicy {
        validation: SolutionValidationOptions {
            max_pdop: Some(0.1),
            ..SolutionValidationOptions::default()
        },
        coarse_search_seeds: None,
    };

    match solve_with_policy(&store, &inputs, false, policy) {
        Err(SolvePolicyError::Validation(SolutionValidationError::DegenerateGeometryPdop(
            pdop,
        ))) => assert!(pdop > 0.1, "PDOP ceiling should report the actual PDOP"),
        other => panic!("expected PDOP validation error, got {other:?}"),
    }
}

#[test]
fn exact_policy_preserves_validation_and_rejects_mismatched_receive_time() {
    let store = esbc_broadcast_store();
    let (inputs, _) = esbc_first_epoch_inputs([3_582_135.0, 532_569.0, 5_232_779.0, 0.0]);
    let receive_epoch = crate::astro::time::ExactEpoch::from_civil(2020, 6, 25, 0, 0, 0.0)
        .expect("valid receive label");
    let exact = super::ExactSolveInputs {
        inputs: inputs.clone(),
        receive_epoch,
    };
    let policy = SolvePolicy {
        validation: SolutionValidationOptions {
            max_pdop: Some(0.1),
            ..SolutionValidationOptions::default()
        },
        coarse_search_seeds: None,
    };

    let legacy_error = solve_with_policy(&store, &inputs, false, policy)
        .expect_err("legacy route enforces the PDOP ceiling");
    let exact_error = super::solve_with_exact_epoch_and_policy(&store, &exact, false, policy)
        .expect_err("exact route enforces the PDOP ceiling");
    match (legacy_error, exact_error) {
        (
            SolvePolicyError::Validation(SolutionValidationError::DegenerateGeometryPdop(legacy)),
            SolvePolicyError::Validation(SolutionValidationError::DegenerateGeometryPdop(exact)),
        ) => assert_eq!(legacy.to_bits(), exact.to_bits()),
        (legacy, exact) => panic!("policy error mismatch: legacy={legacy:?}, exact={exact:?}"),
    }

    let mismatched = super::ExactSolveInputs {
        inputs,
        receive_epoch: receive_epoch
            .checked_add_seconds(1.0)
            .expect("offset receive epoch"),
    };
    assert!(matches!(
        super::solve_with_exact_epoch(&store, &mismatched, false),
        Err(SppError::InvalidInput {
            field: "receive_epoch",
            kind: SppInputErrorKind::OutOfRange,
        })
    ));
}

/// RTKLIB `timeadd` on a `gtime_t` held as whole seconds and a fraction:
/// `t.sec += sec; tt = floor(t.sec); t.time += tt; t.sec -= tt`.
fn rtklib_timeadd(t: (i64, f64), sec: f64) -> (i64, f64) {
    let fraction = t.1 + sec;
    let whole = fraction.floor();
    (t.0 + whole as i64, fraction - whole)
}

/// The transmission epoch of a real pseudorange is RTKLIB `satposs`'s, bit for bit:
///
/// ```c
/// time[i] = timeadd(obs[i].time, -pr / CLIGHT);
/// ephclk(time[i], teph, obs[i].sat, nav, &dt);      /* eph2clk */
/// time[i] = timeadd(time[i], -dt);
/// ```
///
/// with the record selected at `teph`, the reception epoch, and `eph2clk`
/// `t = ts = timediff(time, toc)`, twice `t = ts - (f0 + f1 t + f2 t²)`,
/// and `f0 + f1 t + f2 t²`. The ESBC C1C pseudoranges of 2020-06-25 00:00:00 GPST are
/// placed on the ESBC broadcast records. The arithmetic is replayed on this crate's time
/// line, seconds since J2000 held in one double, and the SPP model reads its state at
/// that epoch.
///
/// RTKLIB holds the epoch as whole seconds and a fraction, which carries every bit of the
/// fraction; a double near 6.5e8 s holds it to 2^-23 s (1.2e-7 s, half a millimetre of
/// satellite motion). The same arithmetic on RTKLIB's `gtime_t` agrees within two such
/// steps, and its clock within the clock drift over them.
#[test]
fn transmit_epoch_is_rtklib_satposs_arithmetic_on_a_real_pseudorange() {
    let store = esbc_broadcast_store();
    let (inputs, truth) = esbc_first_epoch_inputs([0.0; 4]);
    let t_rx = inputs.t_rx_j2000_s;
    assert_eq!(t_rx.fract(), 0.0, "the ESBC epoch is a whole second");
    #[allow(clippy::disallowed_methods)] // literal exponent
    let epoch_step = 2.0_f64.powi(-23);
    let zero_klobuchar = KlobucharCoeffs {
        alpha: [0.0; 4],
        beta: [0.0; 4],
    };
    let env = SatModelEnv {
        eph: &store,
        t_rx_j2000_s: t_rx,
        receive_epoch: None,
        t_rx_second_of_day_s: inputs.t_rx_second_of_day_s,
        day_of_year: inputs.day_of_year,
        corrections: inputs.corrections,
        met: ModelMet::Stated(inputs.met),
        troposphere_model: inputs.troposphere_model,
        glonass_channels: &inputs.glonass_channels,
        model: SppModelRecipe::reference(),
        pseudorange_code: inputs.pseudorange_code,
        placement_pseudoranges_m: None,
    };
    // The GPS week of the reception epoch, in whole J2000 seconds, as RTKLIB's `toc`
    // is an absolute `gtime_t`.
    let (_, rx_sow, _) =
        crate::rinex_nav::query_native_time(inputs.observations[0].satellite_id, t_rx)
            .expect("GPS time of week");
    let week_start_j2000 = t_rx as i64 - rx_sow as i64;

    let mut checked = 0usize;
    for observation in &inputs.observations {
        let sat = observation.satellite_id;
        let pr = observation.pseudorange_m;

        // time[i] = timeadd(obs[i].time, -pr / CLIGHT), on this crate's time line.
        let t1 = t_rx + (-pr / C_M_S);
        // seleph(teph, ...): the record is selected at the reception epoch.
        let Some(record) = store.select_record_at(sat, t_rx) else {
            continue;
        };
        let clock = record.clock;
        assert_eq!(clock.toc_sow.fract(), 0.0, "{sat}: toc is a whole second");
        // eph2clk: t = ts = timediff(time, toc), twice t = ts - (f0 + f1 t + f2 t²).
        let (_, sow, _) = crate::rinex_nav::query_native_time(sat, t1).expect("time of week");
        let ts = sow - clock.toc_sow;
        assert!(ts.abs() < 302_400.0, "{sat}: toc in the same half week");
        let mut t = ts;
        for _ in 0..2 {
            t = ts - (clock.af0 + clock.af1 * t + clock.af2 * t * t);
        }
        let dt = clock.af0 + clock.af1 * t + clock.af2 * t * t;
        // time[i] = timeadd(time[i], -dt).
        let t_tx = t1 + (-dt);

        let placement_clock = store
            .transmit_epoch_clock_s(sat, t1, t_rx)
            .expect("broadcast clock at t_rx - P / c");
        assert_eq!(placement_clock.to_bits(), dt.to_bits(), "{sat}: ephclk");
        let placed = crate::observables::pseudorange_transmit_epoch_j2000_s(&store, sat, t_rx, pr)
            .expect("placed transmission epoch");
        assert_eq!(placed.to_bits(), t_tx.to_bits(), "{sat}: satposs epoch");
        let exact_tx = crate::astro::time::ExactEpoch::from_binary_j2000_seconds(t_rx)
            .expect("finite receive epoch")
            .checked_sub_binary_seconds(pr / C_M_S)
            .and_then(|epoch| epoch.checked_sub_binary_seconds(dt))
            .expect("exact transmit epoch");
        let model = test_support::sat_model_for_test(&env, sat, truth, 0.0, pr, &zero_klobuchar)
            .expect("SPP model");
        assert_eq!(
            model.clock_epoch_j2000_s.to_bits(),
            exact_tx.j2000_seconds().to_bits(),
            "{sat}: the SPP model reports the rounded exact epoch"
        );
        let (position, clock_s, group_delay) =
            super::EphemerisSource::try_position_clock_group_delay_selected_at_epoch_query(
                &store,
                sat,
                &exact_tx,
                &crate::astro::time::ExactEpoch::from_binary_j2000_seconds(t_rx)
                    .expect("finite exact selection query"),
            )
            .expect("no refusal")
            .map(|state| state.value)
            .expect("broadcast state at the transmission epoch");
        assert_eq!(
            model.sat_ecef_m.map(f64::to_bits),
            position.map(f64::to_bits)
        );
        let d = [
            position[0] - truth[0],
            position[1] - truth[1],
            position[2] - truth[2],
        ];
        let geodist = (d[2] * d[2] + d[1] * d[1] + d[0] * d[0]).sqrt()
            + super::OMEGA_E_DOT_RAD_S * (position[0] * truth[1] - position[1] * truth[0]) / C_M_S;
        assert_eq!(model.rho_m.to_bits(), geodist.to_bits(), "{sat}: geodist");
        let group_delay_s = group_delay.expect("GPS LNAV TGD");
        assert_eq!(
            model.dt_sat_s.to_bits(),
            (clock_s - group_delay_s).to_bits(),
            "{sat}: satpos clock at the transmission epoch, less TGD as prange takes it"
        );

        // The same arithmetic on RTKLIB's `gtime_t`.
        let rtk_t1 = rtklib_timeadd((t_rx as i64, 0.0), -pr / C_M_S);
        let toc = (week_start_j2000 + clock.toc_sow as i64, 0.0);
        let rtk_ts = ((rtk_t1.0 - toc.0) as f64 + rtk_t1.1) - toc.1;
        let mut rtk_t = rtk_ts;
        for _ in 0..2 {
            rtk_t = rtk_ts - (clock.af0 + clock.af1 * rtk_t + clock.af2 * rtk_t * rtk_t);
        }
        let rtk_dt = clock.af0 + clock.af1 * rtk_t + clock.af2 * rtk_t * rtk_t;
        let rtk_tx = rtklib_timeadd(rtk_t1, -rtk_dt);
        let rtk_tx_j2000 = rtk_tx.0 as f64 + rtk_tx.1;
        assert!(
            (t_tx - rtk_tx_j2000).abs() <= 2.0 * epoch_step,
            "{sat}: {t_tx} against RTKLIB's {rtk_tx_j2000}"
        );
        assert!(
            (dt - rtk_dt).abs()
                <= clock.af1.abs() * 2.0 * epoch_step + 4.0 * dt.abs() * f64::EPSILON,
            "{sat}: clock {dt} against RTKLIB's {rtk_dt}"
        );
        checked += 1;
    }
    assert!(checked >= 4, "only {checked} ESBC satellites were placed");
}

#[test]
fn rtklib_placement_query_memo_preserves_query_identity_and_clock_key() {
    let receive_epoch = crate::astro::time::ExactEpoch::from_binary_j2000_seconds(646_229_000.0)
        .expect("finite receive epoch");
    let memo = super::RtklibPlacementQueryMemo::new(Some(&receive_epoch), 0.0);
    let satellite = GnssSatelliteId::new(GnssSystem::Gps, 1).expect("valid satellite");
    let placement_pseudorange: f64 = 22_000_000.0;
    let pseudorange_bits = placement_pseudorange.to_bits();
    let first_clock_epoch = memo
        .clock_epoch(
            satellite,
            &receive_epoch,
            pseudorange_bits,
            placement_pseudorange / C_M_S,
        )
        .expect("clock query");
    let first_transmit_epoch = memo
        .transmit_epoch(
            satellite,
            &receive_epoch,
            pseudorange_bits,
            &first_clock_epoch.query,
            1.0e-6_f64.to_bits(),
            1.0e-6,
        )
        .expect("transmit query");
    let changed_clock_epoch = memo
        .clock_epoch(
            satellite,
            &receive_epoch,
            pseudorange_bits,
            placement_pseudorange / C_M_S,
        )
        .expect("same clock query");
    let changed_transmit_epoch = memo
        .transmit_epoch(
            satellite,
            &receive_epoch,
            pseudorange_bits,
            &changed_clock_epoch.query,
            2.0e-6_f64.to_bits(),
            2.0e-6,
        )
        .expect("transmit query for changed clock");
    assert_eq!(first_clock_epoch.query, changed_clock_epoch.query);
    assert_ne!(first_transmit_epoch, changed_transmit_epoch);
    let repeated_transmit_epoch = memo
        .transmit_epoch(
            satellite,
            &receive_epoch,
            pseudorange_bits,
            &changed_clock_epoch.query,
            2.0e-6_f64.to_bits(),
            2.0e-6,
        )
        .expect("repeated transmit query");
    assert_eq!(changed_transmit_epoch, repeated_transmit_epoch);

    let different_selection = receive_epoch
        .clone()
        .checked_add_binary_seconds(1.0)
        .expect("shifted selection");
    let distinct_clock_epoch = memo
        .clock_epoch(
            satellite,
            &different_selection,
            pseudorange_bits,
            placement_pseudorange / C_M_S,
        )
        .expect("query for distinct selection");
    assert_ne!(first_clock_epoch.query, distinct_clock_epoch.query);
    let entries = memo.entries.borrow();
    let distinct_entry = entries
        .iter()
        .find(|entry| entry.selection_epoch.as_ref() == &different_selection)
        .expect("entry retains the selection used to derive its query");
    assert_eq!(
        distinct_entry.clock_epoch.query.as_ref(),
        distinct_clock_epoch.query.as_ref()
    );
}

#[derive(Clone, Copy)]
enum PlacementClockFailure {
    TypedRefusal,
    Missing,
    NonFinite,
}

struct RefusingPlacementClockEphemeris {
    inner: SyntheticEphemeris,
    clock_calls: std::cell::Cell<usize>,
    failure: PlacementClockFailure,
}

impl super::EphemerisSource for RefusingPlacementClockEphemeris {
    fn position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        self.inner.position_clock_at_j2000_s(sat, t_j2000_s)
    }

    fn try_transmit_epoch_clock_at_epoch_query(
        &self,
        _sat: GnssSatelliteId,
        _epoch: &crate::astro::time::ExactEpochQuery,
        _selection_epoch: &crate::astro::time::ExactEpochQuery,
    ) -> Result<Option<crate::astro::time::Validated<f64>>, crate::Error> {
        self.clock_calls.set(self.clock_calls.get() + 1);
        match self.failure {
            PlacementClockFailure::TypedRefusal => Err(crate::Error::Ut1OutsideCoverage(
                crate::astro::time::DegradeReason::AfterCoverage,
            )),
            PlacementClockFailure::Missing => Ok(None),
            PlacementClockFailure::NonFinite => {
                Ok(Some(crate::astro::time::Validated::ok(f64::NAN)))
            }
        }
    }
}

#[test]
fn rtklib_placement_query_memo_does_not_cache_clock_failures() {
    let directions = [
        [0.85, 0.20, 0.49],
        [0.60, -0.62, 0.50],
        [0.70, 0.62, -0.35],
        [0.92, -0.15, -0.36],
    ];
    let (inner, inputs) = synthetic_spp_case(&directions);
    let receive_epoch =
        crate::astro::time::ExactEpoch::from_binary_j2000_seconds(inputs.t_rx_j2000_s)
            .expect("finite receive epoch");
    let observation = &inputs.observations[0];
    for failure in [
        PlacementClockFailure::TypedRefusal,
        PlacementClockFailure::Missing,
        PlacementClockFailure::NonFinite,
    ] {
        let source = RefusingPlacementClockEphemeris {
            inner: inner.clone(),
            clock_calls: std::cell::Cell::new(0),
            failure,
        };
        let env = super::model_env(&source, &inputs, SppModelRecipe::reference(), None);
        let query_memo =
            super::RtklibPlacementQueryMemo::new(Some(&receive_epoch), inputs.t_rx_j2000_s);
        for _ in 0..2 {
            assert!(matches!(
                super::sat_model_checked_with_query_memo(
                    &env,
                    observation.satellite_id,
                    inputs.initial_guess[..3]
                        .try_into()
                        .expect("three position coordinates"),
                    0.0,
                    observation.pseudorange_m,
                    SppIonosphere::Klobuchar(inputs.klobuchar),
                    Some(&query_memo),
                ),
                Err(super::SatModelGap::Other)
            ));
        }
        assert_eq!(source.clock_calls.get(), 2);
    }
}

#[test]
fn rtklib_placement_query_memo_keeps_model_outputs_bitwise() {
    let directions = [
        [0.85, 0.20, 0.49],
        [0.60, -0.62, 0.50],
        [0.70, 0.62, -0.35],
        [0.92, -0.15, -0.36],
    ];
    let (source, inputs) = synthetic_spp_case(&directions);
    let mut env = super::model_env(&source, &inputs, SppModelRecipe::reference(), None);
    let receive_epoch =
        crate::astro::time::ExactEpoch::from_binary_j2000_seconds(inputs.t_rx_j2000_s)
            .expect("finite receive epoch");
    env.receive_epoch = Some(receive_epoch.clone());
    let query_memo =
        super::RtklibPlacementQueryMemo::new(Some(&receive_epoch), inputs.t_rx_j2000_s);
    let observation = &inputs.observations[0];
    let receiver = [
        inputs.initial_guess[0],
        inputs.initial_guess[1],
        inputs.initial_guess[2],
    ];
    let ionosphere = SppIonosphere::Klobuchar(inputs.klobuchar);
    let uncached = super::sat_model_checked(
        &env,
        observation.satellite_id,
        receiver,
        0.0,
        observation.pseudorange_m,
        ionosphere,
    )
    .expect("uncached model");
    let assert_same_bits = |cached: super::SatModel| {
        assert_eq!(
            cached.sat_rot_ecef_m.map(f64::to_bits),
            uncached.sat_rot_ecef_m.map(f64::to_bits)
        );
        assert_eq!(cached.el_rad.to_bits(), uncached.el_rad.to_bits());
        assert_eq!(cached.p_hat_m.to_bits(), uncached.p_hat_m.to_bits());
        assert_eq!(cached.dt_sat_s.to_bits(), uncached.dt_sat_s.to_bits());
        assert_eq!(cached.rho_m.to_bits(), uncached.rho_m.to_bits());
        assert_eq!(cached.iono_m.to_bits(), uncached.iono_m.to_bits());
        assert_eq!(cached.tropo_m.to_bits(), uncached.tropo_m.to_bits());
        assert_eq!(
            cached.iono_variance_m2.to_bits(),
            uncached.iono_variance_m2.to_bits()
        );
        assert_eq!(
            cached.ephemeris_variance_m2.to_bits(),
            uncached.ephemeris_variance_m2.to_bits()
        );
        #[cfg(sidereon_repo_tests)]
        {
            assert_eq!(cached.az_rad.to_bits(), uncached.az_rad.to_bits());
            assert_eq!(cached.tau_s.to_bits(), uncached.tau_s.to_bits());
            assert_eq!(
                cached.t_tx_j2000_s.to_bits(),
                uncached.t_tx_j2000_s.to_bits()
            );
            assert_eq!(
                cached.sat_ecef_m.map(f64::to_bits),
                uncached.sat_ecef_m.map(f64::to_bits)
            );
            assert_eq!(cached.theta_rad.to_bits(), uncached.theta_rad.to_bits());
            assert_eq!(
                cached.clock_epoch_j2000_s.to_bits(),
                uncached.clock_epoch_j2000_s.to_bits()
            );
        }
    };
    for _ in 0..2 {
        let cached = super::sat_model_checked_with_query_memo(
            &env,
            observation.satellite_id,
            receiver,
            0.0,
            observation.pseudorange_m,
            ionosphere,
            Some(&query_memo),
        )
        .expect("cached model");
        assert_same_bits(cached);
    }
}

/// On the ESBC epoch, whose receiver clock is about half a millisecond, the SPP model
/// differs from the geometric light-time model only through the transmission epoch, at
/// the converged state, and the difference is decimetres: the geometric light time
/// leaves out the receiver clock and places each satellite `v · dtr` along its track.
#[test]
fn real_receiver_clock_moves_the_geometric_light_time_by_decimetres() {
    let store = esbc_broadcast_store();
    let (inputs, _) = esbc_first_epoch_inputs([3_582_135.0, 532_569.0, 5_232_779.0, 0.0]);
    let solution = solve(&store, &inputs, false).expect("ESBC SPP");
    let rx = solution.position.as_array();
    let b = solution.rx_clock_s * C_M_S;
    assert!(
        solution.rx_clock_s.abs() > 1.0e-4,
        "the ESBC receiver clock is {} s",
        solution.rx_clock_s
    );
    let replay_env = SatModelEnv {
        eph: &store,
        t_rx_j2000_s: inputs.t_rx_j2000_s,
        receive_epoch: None,
        t_rx_second_of_day_s: inputs.t_rx_second_of_day_s,
        day_of_year: inputs.day_of_year,
        corrections: inputs.corrections,
        met: ModelMet::Stated(inputs.met),
        troposphere_model: inputs.troposphere_model,
        glonass_channels: &inputs.glonass_channels,
        model: SppModelRecipe::geometric_light_time_replay(),
        pseudorange_code: inputs.pseudorange_code,
        placement_pseudoranges_m: None,
    };
    let rtklib_env = SatModelEnv {
        model: SppModelRecipe::reference(),
        receive_epoch: replay_env.receive_epoch.clone(),
        ..replay_env
    };
    let klobuchar = inputs.klobuchar;
    let mut largest_m = 0.0_f64;
    for observation in &inputs.observations {
        let sat = observation.satellite_id;
        if !solution.used_sats.contains(&sat) {
            continue;
        }
        let pr = observation.pseudorange_m;
        test_support::assert_only_the_transmit_epoch_differs(
            &store,
            &replay_env,
            sat,
            rx,
            b,
            pr,
            &klobuchar,
            &format!("ESBC.{sat}"),
        );
        let geometric = test_support::sat_model_for_test(&replay_env, sat, rx, b, pr, &klobuchar)
            .expect("geometric model");
        let rtklib = test_support::sat_model_for_test(&rtklib_env, sat, rx, b, pr, &klobuchar)
            .expect("RTKLIB model");
        largest_m = largest_m.max((rtklib.rho_m - geometric.rho_m).abs());
    }
    assert!(
        largest_m > 0.05,
        "the receiver clock moved no range by more than {largest_m} m"
    );
}

/// Without stated weather the solve takes the standard atmosphere at the receiver, and
/// stated weather takes effect.
#[test]
fn unstated_weather_is_the_standard_atmosphere_at_the_receiver() {
    let store = esbc_broadcast_store();
    let (mut inputs, truth) = esbc_first_epoch_inputs([0.0; 4]);
    assert_eq!(
        SolveInputs::default().troposphere_model,
        TroposphereModel::SaastamoinenNiell
    );
    inputs.troposphere_model = TroposphereModel::default();
    let fix = |met, model| {
        let mut inputs = inputs.clone();
        inputs.met = met;
        inputs.troposphere_model = model;
        solve(&store, &inputs, true)
    };
    let model = TroposphereModel::SaastamoinenNiell;
    let unstated = fix(SurfaceMet::default(), model).expect("no weather stated");
    assert_eq!(SurfaceMet::default(), SurfaceMet::UNSTATED);
    assert!(position_error_m(&unstated, truth) < 6.0);

    // The same weather stated gives the same fix: the height the solve iterates over
    // differs from that of the fix by less than a millimetre of delay.
    let height_m = unstated.geodetic.expect("geodetic").height_m;
    let at_receiver = crate::tropo::Met::standard(height_m, 0.5).expect("weather");
    let stated = SurfaceMet {
        pressure_hpa: at_receiver.pressure_hpa,
        temperature_k: at_receiver.temperature_k,
        relative_humidity: at_receiver.relative_humidity,
    };
    let same = fix(stated, model).expect("stated weather");
    assert!(position_error_m(&same, unstated.position.as_array()) < 1.0e-3);
    let low = SurfaceMet {
        pressure_hpa: stated.pressure_hpa - 100.0,
        ..stated
    };
    let moved = fix(low, model).expect("stated weather");
    assert!(position_error_m(&moved, unstated.position.as_array()) > 0.1);
    let rtklib = fix(low, TroposphereModel::Rtklib).expect("RTKLIB delays");
    assert!(position_error_m(&rtklib, unstated.position.as_array()) > 1.0e-3);

    // The sea-level values are weather like any other: they are not moved to the height
    // of the receiver, and the least change of them changes next to nothing.
    let sea_level = SurfaceMet::STANDARD_SEA_LEVEL;
    let at_sea_level = fix(sea_level, model).expect("stated weather");
    let apart_m = position_error_m(&at_sea_level, unstated.position.as_array());
    assert!(apart_m > 1.0e-3, "{apart_m} m");
    let beside = SurfaceMet {
        pressure_hpa: sea_level.pressure_hpa.next_up(),
        ..sea_level
    };
    let beside = fix(beside, model).expect("stated weather");
    assert!(position_error_m(&beside, at_sea_level.position.as_array()) < 1.0e-6);

    // Partly zero weather is a statement that cannot hold.
    let partly = SurfaceMet {
        temperature_k: 288.15,
        ..SurfaceMet::UNSTATED
    };
    assert!(matches!(
        fix(partly, model),
        Err(SppError::InvalidInput {
            field: "met.pressure_hpa",
            ..
        })
    ));
}

/// A position outside the area of the only ionosphere set is that of one start.
#[test]
fn coarse_search_goes_on_after_a_start_outside_the_area_of_the_ionosphere_set() {
    use crate::spp::{
        is_missing_gps_set, solve_under_policy, solve_without_limits, MISSING_GPS_SET,
    };
    let store = esbc_broadcast_store();
    let (inputs, _) = esbc_first_epoch_inputs([0.0, 0.0, 0.0, 0.0]);
    let policy = SolvePolicy {
        coarse_search_seeds: Some(24),
        ..SolvePolicy::default()
    };
    let error_of = |failure| SolvePolicyError::from(failure).into_spp_error();

    let calls = std::cell::Cell::new(0);
    let solution = solve_under_policy(&inputs, policy, |seeded| {
        calls.set(calls.get() + 1);
        if calls.get() == 1 {
            return Err(MISSING_GPS_SET);
        }
        solve_without_limits(&store, seeded, true)
    })
    .map_err(error_of)
    .expect("another start succeeds");
    assert_eq!(calls.get(), 25);
    assert!(solution.used_sats.len() > 4);

    // Without a fix it is the error, also where a later start fails otherwise.
    let calls = std::cell::Cell::new(0);
    let error = solve_under_policy(&inputs, policy, |_| {
        calls.set(calls.get() + 1);
        Err(match calls.get() {
            1 => MISSING_GPS_SET,
            _ => SppError::TooFewSatellites {
                used: 3,
                required: 4,
            },
        })
    })
    .map_err(error_of)
    .expect_err("no start succeeds");
    assert_eq!(calls.get(), 25);
    assert!(is_missing_gps_set(&error));

    // Any other invalid input still ends the search.
    let calls = std::cell::Cell::new(0);
    let invalid = SppError::InvalidInput {
        field: "klobuchar",
        kind: SppInputErrorKind::NonFinite,
    };
    let error = solve_under_policy(&inputs, policy, |_| {
        calls.set(calls.get() + 1);
        Err(invalid.clone())
    })
    .map_err(error_of)
    .expect_err("invalid input");
    assert_eq!(calls.get(), 1);
    assert_eq!(error.to_string(), invalid.to_string());
}

#[test]
fn policy_coarse_search_recovers_esbc_cold_start() {
    let store = esbc_broadcast_store();
    let (inputs, truth) = esbc_first_epoch_inputs([0.0, 0.0, 0.0, 0.0]);
    let policy = SolvePolicy {
        coarse_search_seeds: Some(24),
        ..SolvePolicy::default()
    };

    let sol = solve_with_policy(&store, &inputs, true, policy).expect("coarse search solves");
    let repeated =
        solve_with_policy(&store, &inputs, true, policy).expect("repeated coarse search solves");
    let sol_bits = [
        sol.position.x_m.to_bits(),
        sol.position.y_m.to_bits(),
        sol.position.z_m.to_bits(),
        sol.rx_clock_s.to_bits(),
    ];
    assert_eq!(
        sol_bits,
        [
            repeated.position.x_m.to_bits(),
            repeated.position.y_m.to_bits(),
            repeated.position.z_m.to_bits(),
            repeated.rx_clock_s.to_bits(),
        ],
        "x, y, z, clock bits: {:#x?}",
        sol_bits
    );
    assert_eq!(sol.used_sats, repeated.used_sats);
    assert_eq!(
        sol.residuals_m
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        repeated
            .residuals_m
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    );
    assert!(sol.metadata.converged);
    assert!(sol.metadata.redundancy >= 1);
    assert!(sol.metadata.raim_checkable);
    assert_eq!(sol.metadata.used_count, sol.used_sats.len());
    assert_eq!(sol.metadata.systems, vec![GnssSystem::Gps]);
    assert!(
        position_error_m(&sol, truth) < 6.0,
        "ESBC cold-start error was {} m",
        position_error_m(&sol, truth)
    );
    assert!(sol.geodetic.is_some(), "geodetic output was requested");
}

/// The P4 runtime selector dispatches the SPP reference strategy to the same
/// `solve_with_policy` entry point, so `estimate` produces a bit-identical
/// `ReceiverSolution`. This is the behavior-preserving proof for the facade: no
/// new numerics, only selection plus a verbatim forward.
#[test]
fn estimate_spp_reference_matches_solve_with_policy_bit_for_bit() {
    use crate::estimation::{
        estimate, EstimateError, EstimateInput, EstimateOptions, EstimateOutput, StrategyId,
        Technique,
    };

    let store = esbc_broadcast_store();
    let (inputs, _) = esbc_first_epoch_inputs([3_582_135.0, 532_569.0, 5_232_779.0, 0.0]);
    let policy = SolvePolicy::default();

    let direct = solve_with_policy(&store, &inputs, true, policy).expect("direct solve");
    let via = estimate(
        EstimateInput::Spp {
            eph: &store,
            inputs: &inputs,
            with_geodetic: true,
            policy,
        },
        EstimateOptions::default(),
    )
    .expect("estimate solve");
    let EstimateOutput::Spp(via) = via else {
        panic!("SPP input must dispatch to an SPP output, got {via:?}");
    };

    assert_eq!(via.position.x_m.to_bits(), direct.position.x_m.to_bits());
    assert_eq!(via.position.y_m.to_bits(), direct.position.y_m.to_bits());
    assert_eq!(via.position.z_m.to_bits(), direct.position.z_m.to_bits());
    assert_eq!(via.rx_clock_s.to_bits(), direct.rx_clock_s.to_bits());
    assert_eq!(via.residuals_m.len(), direct.residuals_m.len());
    for (v, d) in via.residuals_m.iter().zip(&direct.residuals_m) {
        assert_eq!(v.to_bits(), d.to_bits());
    }
    assert_eq!(via.used_sats, direct.used_sats);
    assert_eq!(
        via.system_clocks_s
            .iter()
            .map(|(s, c)| (*s, c.to_bits()))
            .collect::<Vec<_>>(),
        direct
            .system_clocks_s
            .iter()
            .map(|(s, c)| (*s, c.to_bits()))
            .collect::<Vec<_>>(),
    );

    // Selecting a strategy whose technique does not match the input is a
    // selection error, not a silent wrong-strategy solve.
    let mismatch = estimate(
        EstimateInput::Spp {
            eph: &store,
            inputs: &inputs,
            with_geodetic: false,
            policy,
        },
        EstimateOptions::new(StrategyId::rtk_reference()),
    )
    .expect_err("rtk strategy on spp input must error");
    assert!(matches!(
        mismatch,
        EstimateError::TechniqueMismatch {
            strategy: Technique::Rtk,
            input: Technique::Spp,
        }
    ));
}

/// Repeated owned solves and runtime strategy dispatch agree bit for bit.
/// The surveyed ESBC position
/// supplies a separate accuracy check; repeatability does not establish accuracy
/// or equality across CPU targets.
#[test]
fn owned_deterministic_solver_repeatability_and_dispatch() {
    use super::solve_with_solver;
    use crate::estimation::recipe::SolverRecipe;

    let store = esbc_broadcast_store();
    let (inputs, truth) = esbc_first_epoch_inputs([3_582_135.0, 532_569.0, 5_232_779.0, 0.0]);

    let reference = solve(&store, &inputs, false).expect("reference solve");

    let owned = solve_with_solver(&store, &inputs, true, SolverRecipe::OwnedDeterministicTrf)
        .expect("owned deterministic solve");
    assert_eq!(owned.used_sats, reference.used_sats);
    assert_eq!(owned.residuals_m.len(), reference.residuals_m.len());

    // Determinism: a second owned solve is bit-identical.
    let owned_again = solve_with_solver(&store, &inputs, true, SolverRecipe::OwnedDeterministicTrf)
        .expect("owned deterministic solve again");
    assert_eq!(
        owned.position.x_m.to_bits(),
        owned_again.position.x_m.to_bits()
    );
    assert_eq!(
        owned.position.y_m.to_bits(),
        owned_again.position.y_m.to_bits()
    );
    assert_eq!(
        owned.position.z_m.to_bits(),
        owned_again.position.z_m.to_bits()
    );
    assert_eq!(owned.rx_clock_s.to_bits(), owned_again.rx_clock_s.to_bits());
    assert_eq!(owned.used_sats, owned_again.used_sats);
    assert_eq!(
        owned
            .residuals_m
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        owned_again
            .residuals_m
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    );

    // Selectable via the runtime strategy selector, not only the opt-in helper:
    // driving `estimate` with the owned deterministic SPP strategy reaches the
    // same owned solver and yields bit-identical output.
    use crate::estimation::strategies::{estimate, EstimateInput, EstimateOptions, EstimateOutput};
    use crate::estimation::StrategyId;
    let via_strategy = match estimate(
        EstimateInput::Spp {
            eph: &store,
            inputs: &inputs,
            with_geodetic: true,
            policy: SolvePolicy::default(),
        },
        EstimateOptions::new(StrategyId::spp_owned_deterministic()),
    )
    .expect("owned deterministic solve via estimate")
    {
        EstimateOutput::Spp(solution) => *solution,
        _ => unreachable!("the SPP strategy yields an SPP solution"),
    };
    assert_eq!(
        via_strategy.position.x_m.to_bits(),
        owned.position.x_m.to_bits()
    );
    assert_eq!(
        via_strategy.position.y_m.to_bits(),
        owned.position.y_m.to_bits()
    );
    assert_eq!(
        via_strategy.position.z_m.to_bits(),
        owned.position.z_m.to_bits()
    );
    assert_eq!(
        via_strategy.rx_clock_s.to_bits(),
        owned.rx_clock_s.to_bits()
    );

    // The owned solution remains physically close to truth (a sanity bound,
    // not the bit-exact gate).
    assert!(
        position_error_m(&owned, truth) < 6.0,
        "owned solver error was {} m",
        position_error_m(&owned, truth)
    );
}

/// GPS satellite IDs sort in the same order as their zero-padded PRN strings.
#[test]
fn gnss_satellite_id_orders_like_zero_padded_prn_strings() {
    let mut ids: Vec<GnssSatelliteId> = (1..=12u8)
        .rev()
        .map(|prn| GnssSatelliteId::new(GnssSystem::Gps, prn).expect("valid satellite id"))
        .collect();
    ids.sort();
    let by_ord: Vec<String> = ids.iter().map(|s| s.to_string()).collect();

    let mut by_string = by_ord.clone();
    by_string.sort();

    assert_eq!(
        by_ord, by_string,
        "GnssSatelliteId Ord must match the zero-padded PRN string order"
    );
    assert_eq!(by_ord.first().map(String::as_str), Some("G01"));
    assert_eq!(by_ord.last().map(String::as_str), Some("G12"));
}

/// The opt-in Huber path is additive and default-off: with `robust = None` the
/// solve is byte-identical to today, and the new metadata reports no outer
/// iterations. With `robust = Some`, a large injected pseudorange outlier is
/// down-weighted, so the converged position moves AWAY from the corrupted-solve
/// fix and TOWARD the clean fix, and the outer loop reports having run. This
/// exercises the engage path against the real SP3 substrate without a new
/// fixture.
#[test]
fn huber_engages_on_outlier_and_is_off_by_default() {
    let doc = read_fixture(&fixture_name("L0_minimal"));
    let inputs = load_inputs(&doc, "L0_minimal");
    let sp3 = sp3();

    // Clean baseline (no outlier), static weighting.
    let base = solve_inputs(&inputs);
    let clean = solve(&sp3, &base, false).expect("clean solve");

    // robust=None must be byte-identical to today: no outer iterations, no scale.
    assert_eq!(clean.metadata.outer_iterations, 0);
    assert!(clean.metadata.final_robust_scale_m.is_none());

    // Inject a large bias into a USED satellite's pseudorange (the first
    // observation may be a masked/rejected satellite, so target one the solve
    // actually weights).
    let used0 = clean.used_sats[0];
    let mut corrupt = base.clone();
    let idx = corrupt
        .observations
        .iter()
        .position(|o| o.satellite_id == used0)
        .expect("used satellite has an observation");
    corrupt.observations[idx].pseudorange_m += 75.0;

    let corrupt_static = solve(&sp3, &corrupt, false).expect("corrupt static solve");
    // Byte-identical-off invariant on the corrupted inputs too.
    assert_eq!(corrupt_static.metadata.outer_iterations, 0);

    // Same corrupted inputs, Huber on.
    let mut corrupt_robust = corrupt.clone();
    corrupt_robust.robust = Some(RobustConfig {
        huber_k: 1.345,
        scale_floor_m: 1.0,
        max_outer: 5,
        outer_tol_m: 1e-4,
    });
    let robust = solve(&sp3, &corrupt_robust, false).expect("robust solve");

    // The outer loop ran and recorded a scale.
    assert!(
        robust.metadata.outer_iterations >= 1,
        "Huber outer loop did not run (outer_iterations={})",
        robust.metadata.outer_iterations
    );
    assert!(robust.metadata.final_robust_scale_m.is_some());

    // Down-weighting the outlier pulls the Huber fix closer to the clean fix
    // than the static-weighted corrupted fix is.
    let cp = clean.position.as_array();
    let sp = corrupt_static.position.as_array();
    let rp = robust.position.as_array();
    #[allow(clippy::disallowed_methods)] // literal exponents
    let d = |a: [f64; 3], b: [f64; 3]| {
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
    };
    let static_err = d(sp, cp);
    let robust_err = d(rp, cp);
    assert!(
        robust_err < static_err,
        "Huber did not move the outlier-corrupted fix toward the clean fix \
         (robust_err={robust_err:.3} m, static_err={static_err:.3} m)"
    );
}

fn covariance_at_solution(
    eph: &dyn super::EphemerisSource,
    inputs: &SolveInputs,
    solution: &super::ReceiverSolution,
    weights: &[f64],
) -> PositionCovariance {
    let model = SppModelRecipe::reference();
    let systems = clock_systems(&solution.used_sats, inputs.qzss_clock);
    let rx_ecef = solution.position.as_array();
    let clocks_m: Vec<_> = systems
        .iter()
        .map(|system| {
            let (_, clock_s) = solution
                .system_clocks_s
                .iter()
                .find(|(candidate, _)| candidate == system)
                .expect("solution carries every system clock");
            clock_s * C_M_S
        })
        .collect();
    let env = SatModelEnv {
        eph,
        t_rx_j2000_s: inputs.t_rx_j2000_s,
        receive_epoch: None,
        t_rx_second_of_day_s: inputs.t_rx_second_of_day_s,
        day_of_year: inputs.day_of_year,
        corrections: inputs.corrections,
        met: ModelMet::Stated(inputs.met),
        troposphere_model: inputs.troposphere_model,
        glonass_channels: &inputs.glonass_channels,
        model,
        pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
        placement_pseudoranges_m: None,
    };
    let mut los = Vec::with_capacity(solution.used_sats.len());
    let mut clock_columns = Vec::with_capacity(solution.used_sats.len());
    for &sat in &solution.used_sats {
        let p_meas = inputs
            .observations
            .iter()
            .find(|observation| observation.satellite_id == sat)
            .expect("used satellite has an observation")
            .pseudorange_m;
        let sat_clock_system = super::clock_system(sat.system, inputs.qzss_clock);
        let idx = systems
            .iter()
            .position(|system| *system == sat_clock_system)
            .expect("satellite system has a clock state");
        let model_row = super::sat_model(
            &env,
            sat,
            rx_ecef,
            clocks_m[idx],
            p_meas,
            super::ionosphere_for(sat.system, &crate::spp::Prepared::stated(inputs)),
        )
        .expect("used satellite remains modelable");
        let dx = model_row.sat_rot_ecef_m[0] - rx_ecef[0];
        let dy = model_row.sat_rot_ecef_m[1] - rx_ecef[1];
        let dz = model_row.sat_rot_ecef_m[2] - rx_ecef[2];
        let n = (dx * dx + dy * dy + dz * dz).sqrt();
        los.push(LineOfSight::new(dx / n, dy / n, dz / n));
        clock_columns.push(3 + idx);
    }
    let receiver = super::geodetic_from_ecef(model.frame, rx_ecef);
    super::spp_position_covariance(&los, &clock_columns, 3 + systems.len(), weights, receiver)
        .expect("full-rank covariance")
}

fn covariance_max_abs_diff(a: PositionCovariance, b: PositionCovariance) -> f64 {
    a.ecef_m2
        .iter()
        .flatten()
        .chain(a.enu_m2.iter().flatten())
        .zip(b.ecef_m2.iter().flatten().chain(b.enu_m2.iter().flatten()))
        .map(|(left, right)| (left - right).abs())
        .fold(0.0, f64::max)
}

#[test]
fn robust_position_covariance_uses_final_irls_weights() {
    let doc = read_fixture(&fixture_name("L0_minimal"));
    let inputs = load_inputs(&doc, "L0_minimal");
    let sp3 = sp3();
    let base = solve_inputs(&inputs);
    let clean = solve(&sp3, &base, false).expect("clean solve");

    let robust_config = RobustConfig {
        huber_k: 1.345,
        scale_floor_m: 1.0,
        max_outer: 2,
        outer_tol_m: f64::MIN_POSITIVE,
    };
    // A 75 m error on one used satellite, the first in id order whose residual the
    // static solve leaves beyond the Huber threshold. How much of an error a satellite's
    // own residual keeps depends on its weight against the others', so which satellites
    // show an error as an outlier depends on the weight model.
    let (corrupt, selected, final_weights, outlier_used_idx) = clean
        .used_sats
        .iter()
        .find_map(|&outlier_sat| {
            let mut corrupt = base.clone();
            let outlier_obs_idx = corrupt
                .observations
                .iter()
                .position(|observation| observation.satellite_id == outlier_sat)
                .expect("used satellite has an observation");
            corrupt.observations[outlier_obs_idx].pseudorange_m += 75.0;
            let static_corrupt = solve(&sp3, &corrupt, false).expect("corrupt static solve");
            // The robust loop starts from the settled solve, weighted at its position.
            let selected = test_support::selection_at_solution_for_test(
                &sp3,
                &corrupt,
                &static_corrupt,
                SppModelRecipe::reference(),
            )
            .expect("selection at solution");
            assert_eq!(selected.used, static_corrupt.used_sats);
            let scale = mad_scale(&static_corrupt.residuals_m, robust_config.scale_floor_m)
                .expect("valid robust residual scale");
            let final_weights: Vec<f64> = static_corrupt
                .residuals_m
                .iter()
                .zip(&selected.weights)
                .map(|(&residual_m, &base_weight)| {
                    base_weight * huber_weight(residual_m / scale, robust_config.huber_k)
                })
                .collect();
            let outlier_used_idx = selected.used.iter().position(|sat| *sat == outlier_sat)?;
            (final_weights[outlier_used_idx] < selected.weights[outlier_used_idx]).then_some((
                corrupt,
                selected,
                final_weights,
                outlier_used_idx,
            ))
        })
        .expect("a 75 m error on some used satellite is downweighted");
    let outlier_multiplier = final_weights[outlier_used_idx] / selected.weights[outlier_used_idx];
    assert!(
        outlier_multiplier < 1.0,
        "injected outlier must be downweighted, got multiplier {outlier_multiplier}"
    );

    let mut robust_inputs = corrupt.clone();
    robust_inputs.robust = Some(robust_config);
    let robust = solve(&sp3, &robust_inputs, false).expect("robust solve");
    assert_eq!(robust.metadata.outer_iterations, 1);

    let expected_final = covariance_at_solution(&sp3, &robust_inputs, &robust, &final_weights);
    let stale_base = covariance_at_solution(&sp3, &robust_inputs, &robust, &selected.weights);
    let final_delta = covariance_max_abs_diff(robust.position_covariance, expected_final);
    let stale_delta = covariance_max_abs_diff(robust.position_covariance, stale_base);
    assert!(
        final_delta <= 1.0e-12,
        "reported covariance must match final IRLS weights, max delta {final_delta}"
    );
    assert!(
        stale_delta > 1.0e-3,
        "base-weight covariance should visibly differ, max delta {stale_delta}"
    );
}

#[test]
fn robust_max_outer_counts_total_solves_and_preserves_early_convergence() {
    let doc = read_fixture(&fixture_name("L0_minimal"));
    let inputs = load_inputs(&doc, "L0_minimal");
    let sp3 = sp3();
    let base = solve_inputs(&inputs);
    let clean = solve(&sp3, &base, false).expect("clean solve");

    let used0 = clean.used_sats[0];
    let mut corrupt = base.clone();
    let idx = corrupt
        .observations
        .iter()
        .position(|o| o.satellite_id == used0)
        .expect("used satellite has an observation");
    corrupt.observations[idx].pseudorange_m += 75.0;
    let corrupt_static = solve(&sp3, &corrupt, false).expect("corrupt static solve");

    for (max_outer, expected_reweighted_solves) in [(1, 0), (2, 1), (5, 4)] {
        let mut capped = corrupt.clone();
        capped.robust = Some(RobustConfig {
            huber_k: 1.345,
            scale_floor_m: 1.0,
            max_outer,
            outer_tol_m: f64::MIN_POSITIVE,
        });
        let solution = solve(&sp3, &capped, false).expect("capped robust solve");
        assert_eq!(
            solution.metadata.outer_iterations, expected_reweighted_solves,
            "max_outer={max_outer} should leave room for only \
             {expected_reweighted_solves} reweighted solves"
        );
        assert_eq!(
            solution.metadata.outer_iterations + 1,
            max_outer,
            "max_outer={max_outer} must count the warm-start solve"
        );

        if max_outer == 1 {
            assert!(
                solution.metadata.final_robust_scale_m.is_none(),
                "warm-start-only robust solve must not record a reweighting scale"
            );
            assert_solution_bits_eq(&solution, &corrupt_static);
        } else {
            assert!(
                solution.metadata.final_robust_scale_m.is_some(),
                "reweighted robust solve should record a scale"
            );
        }
    }

    let mut early_stop_two = corrupt.clone();
    early_stop_two.robust = Some(RobustConfig {
        huber_k: 1.345,
        scale_floor_m: 1.0,
        max_outer: 2,
        outer_tol_m: f64::MAX,
    });
    let two = solve(&sp3, &early_stop_two, false).expect("early stop robust solve");
    assert_eq!(two.metadata.outer_iterations, 1);

    let mut early_stop_five = early_stop_two.clone();
    early_stop_five.robust = Some(RobustConfig {
        max_outer: 5,
        ..early_stop_two.robust.expect("robust config")
    });
    let five = solve(&sp3, &early_stop_five, false).expect("higher-cap robust solve");
    assert_eq!(five.metadata.outer_iterations, 1);
    assert_solution_bits_eq(&two, &five);
}

/// Bounded-tolerance band for canonical SPP vs the RTKLIB-conformant reference
/// SPP on a shared case. Canonical and reference implement the same physics and
/// differ only in op-order. Canonical iterates the geometric light time to
/// convergence from the reception epoch less the receiver clock, with the
/// closed-form Sagnac rotation, where the reference places the transmission epoch
/// from the pseudorange as RTKLIB `satposs` does and ranges it with `geodist`'s
/// first-order Sagnac term. The pseudorange carries the range, the receiver and
/// satellite clocks and the media delays; the receiver clock is the state's and the
/// satellite clock the placement's, so the two epochs differ by the media delays over
/// c: the broadcast ionosphere and the troposphere, together a few tens of metres at
/// most on this epoch, about 0.1 µs, which move a satellite's range by its range rate
/// times that, about 0.1 mm. The two Sagnac forms differ by under 0.1 mm.
/// Canonical also uses a meters-native WGS84 geodetic basis (vs the Skyfield
/// AU-scaled three-iteration solve), which perturbs only the atmospheric-correction
/// az/el geometry, whose geodetic basis agrees to ~13 microarcseconds (~0.4 mm on
/// the ground; see
/// `frames::tests::canonical_and_skyfield_geodetic_agree_to_sub_milliarcsecond`),
/// so the converged position can only cluster well inside a millimetre. The band
/// is held at 1 mm; a divergence beyond it is a canonical bug to root-cause, not
/// a tolerance to widen.
const CANONICAL_VS_REFERENCE_SPP_TOL_M: f64 = 1.0e-3;

/// Surveyed-truth sanity bound (m): the canonical converged position vs the ESBC
/// RINEX `APPROX POSITION XYZ`. This is the same physical-truth bound the
/// reference/owned SPP solves hold on this fixture (a broadcast single-frequency
/// solve), not a bit-exact gate.
const CANONICAL_SPP_TRUTH_BOUND_M: f64 = 6.0;

/// P6 increment 1: the canonical SPP strategy, an ADDITIVE selectable strategy
/// implementing the IERS-rigorous SPP op-order (full iterative light-time with
/// the closed-form Sagnac, a meters-native WGS84 geodetic basis, on the owned
/// deterministic solver). It does not touch the reference SPP path. Both
/// canonical bars are checked here against the real ESBC broadcast first epoch:
///
///   1. DETERMINISM: canonical is bit-reproducible run-to-run on this build (the
///      frozen-bits golden below, re-asserted on a second solve). Scope caveat,
///      the owned kernel uses fixed-order scalar assembly and factorization, so
///      these pinned bits are portable across CPU targets.
///   2. BOUNDED-TOLERANCE + TRUTH: canonical lands within
///      [`CANONICAL_VS_REFERENCE_SPP_TOL_M`] of the Skyfield-faithful reference
///      SPP on the shared case (same used satellites), and within
///      [`CANONICAL_SPP_TRUTH_BOUND_M`] of the surveyed RINEX truth.
#[test]
fn canonical_spp_is_deterministic_bounded_and_truthful() {
    use crate::estimation::strategies::{estimate, EstimateInput, EstimateOptions, EstimateOutput};
    use crate::estimation::{StrategyId, Technique};

    let store = esbc_broadcast_store();
    let (inputs, truth) = esbc_first_epoch_inputs([3_582_135.0, 532_569.0, 5_232_779.0, 0.0]);
    let policy = SolvePolicy::default();

    let run_canonical = || -> super::ReceiverSolution {
        match estimate(
            EstimateInput::Spp {
                eph: &store,
                inputs: &inputs,
                with_geodetic: true,
                policy,
            },
            EstimateOptions::new(StrategyId::Canonical {
                technique: Technique::Spp,
            }),
        )
        .expect("canonical SPP solves")
        {
            EstimateOutput::Spp(solution) => *solution,
            other => panic!("canonical SPP must yield an SPP solution, got {other:?}"),
        }
    };

    let canonical = run_canonical();
    // Reference SPP (RTKLIB-conformant) for the bounded-tolerance comparison;
    // this is the reference path, proving canonical is additive.
    let reference = solve_with_policy(&store, &inputs, true, policy).expect("reference SPP");

    // The bounded-tolerance bar only compares like with like: canonical and the
    // reference must select the same satellites (the geodetic basis difference is
    // far from the elevation-mask boundary, so the selection is identical).
    assert_eq!(
        canonical.used_sats, reference.used_sats,
        "canonical and reference SPP must select the same satellites on the shared case"
    );

    // BAR 2a: bounded tolerance vs the reference.
    let dpos = position_error_m(&canonical, reference.position.as_array());
    let dclock = (canonical.rx_clock_s - reference.rx_clock_s).abs() * super::C_M_S;
    assert!(
        dclock < CANONICAL_VS_REFERENCE_SPP_TOL_M,
        "canonical SPP clock diverged from reference by {dclock} m (> {CANONICAL_VS_REFERENCE_SPP_TOL_M} m)"
    );
    assert!(
        dpos < CANONICAL_VS_REFERENCE_SPP_TOL_M,
        "canonical SPP diverged from reference by {dpos} m (> {CANONICAL_VS_REFERENCE_SPP_TOL_M} m); root-cause, do not widen"
    );

    // BAR 2b: surveyed-truth sanity bound.
    let terr = position_error_m(&canonical, truth);
    assert!(
        terr < CANONICAL_SPP_TRUTH_BOUND_M,
        "canonical SPP truth error was {terr} m (> {CANONICAL_SPP_TRUTH_BOUND_M} m)"
    );

    // BAR 1: frozen-bits determinism golden (this build's reproducible output).
    // These values cover weights evaluated at the current iterate and
    // the solve ended with RTKLIB's least-squares step: the solution moved by 1e-5 m and
    // the clock by 2.5e-14 s. They also cover inverse RTKLIB
    // `rescode` variances: the solution moved by 0.32 m and the clock by -3.4e-10 s,
    // and RTKLIB `tropmodel`: 0.37 m and
    // -1.0e-9 s. The whole array is printed on a mismatch.
    let canonical_bits = [
        canonical.position.x_m.to_bits(),
        canonical.position.y_m.to_bits(),
        canonical.position.z_m.to_bits(),
        canonical.rx_clock_s.to_bits(),
    ];
    assert_eq!(
        canonical_bits,
        [
            0x414b544ca40207df,
            0x412040dc3278fdcc,
            0x4153f61db757335c,
            0x3f3f84e31057994c
        ],
        "x, y, z, clock bits: {:#x?}",
        canonical_bits
    );

    // Determinism: a second canonical solve is bit-identical.
    let again = run_canonical();
    assert_eq!(
        canonical.position.x_m.to_bits(),
        again.position.x_m.to_bits()
    );
    assert_eq!(
        canonical.position.y_m.to_bits(),
        again.position.y_m.to_bits()
    );
    assert_eq!(
        canonical.position.z_m.to_bits(),
        again.position.z_m.to_bits()
    );
    assert_eq!(canonical.rx_clock_s.to_bits(), again.rx_clock_s.to_bits());
}

mod batch;
mod modern_matrix;
mod nequick_arithmetic;
mod solve_options;
mod source_grid;

// ---------------------------------------------------------------------------
// GLONASS FDMA ionosphere-scaling: deterministic, position-solve-free unit
// tests of the measurement-model ionosphere term itself.
//
// The position-level RTKLIB oracle cannot see the FDMA scaling: its effect
// (~3% of the slant iono delay, ~10-16 cm) is absorbed by the free per-system
// GLONASS receiver clock and sits far below the meter-level cross-implementation
// agreement floor. These tests instead evaluate `sat_model` (the path that
// calls `klobuchar_native_unchecked` via `spp_iono_frequency_hz`) directly and
// assert the GLONASS iono delay is EXACTLY `(f_L1 / f_k)^2` times the GPS iono
// delay computed at the identical geometry, with no solver or BLAS in the loop.
// They fail if the scaling is removed or if GLONASS were to use the GPS L1
// carrier.
// ---------------------------------------------------------------------------

/// Ephemeris stub that returns the SAME satellite ECEF position and zero clock
/// for every satellite and every epoch. This forces a GPS and a GLONASS
/// satellite through bit-identical light-time / Sagnac / az-el geometry, so the
/// only difference in their modeled ionosphere delay is the carrier-frequency
/// scaling under test.
struct FixedSat {
    pos_ecef_m: [f64; 3],
}

impl super::EphemerisSource for FixedSat {
    fn position_clock_at_j2000_s(
        &self,
        _sat: GnssSatelliteId,
        _t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        Some((self.pos_ecef_m, 0.0))
    }
}

/// Nonzero broadcast Klobuchar coefficients (the ESBC00DNK nav header GPSA/GPSB
/// set) so the modeled delay is well clear of zero.
fn nonzero_klobuchar() -> KlobucharCoeffs {
    KlobucharCoeffs {
        alpha: [4.6566e-09, 1.4901e-08, -5.9605e-08, -1.1921e-07],
        beta: [8.1920e+04, 9.8304e+04, -6.5536e+04, -5.2429e+05],
    }
}

/// Receiver near the Earth's surface, and a satellite placed along the receiver
/// radial at GNSS altitude so it is high in the sky (a real, positive-elevation
/// geometry that produces a physically meaningful, nonzero Klobuchar delay).
fn fdma_geometry() -> ([f64; 3], FixedSat) {
    let rx = [3_582_110.0_f64, 532_590.0, 5_232_765.0];
    let rx_norm = (rx[0] * rx[0] + rx[1] * rx[1] + rx[2] * rx[2]).sqrt();
    let r_sat = 25_500_000.0_f64;
    let sat = FixedSat {
        pos_ecef_m: [
            rx[0] / rx_norm * r_sat,
            rx[1] / rx_norm * r_sat,
            rx[2] / rx_norm * r_sat,
        ],
    };
    (rx, sat)
}

/// Evaluate the SPP measurement model's ionosphere term for one satellite at the
/// fixed geometry, with the broadcast Klobuchar correction enabled.
fn iono_term_m(
    eph: &FixedSat,
    rx: [f64; 3],
    sat: GnssSatelliteId,
    klobuchar: KlobucharCoeffs,
    glonass_channels: &std::collections::BTreeMap<u8, i8>,
) -> f64 {
    iono_terms(eph, rx, sat, klobuchar, glonass_channels).0
}

fn iono_terms(
    eph: &FixedSat,
    rx: [f64; 3],
    sat: GnssSatelliteId,
    klobuchar: KlobucharCoeffs,
    glonass_channels: &std::collections::BTreeMap<u8, i8>,
) -> (f64, f64, f64) {
    let met = SurfaceMet {
        pressure_hpa: 1013.25,
        temperature_k: 288.15,
        relative_humidity: 0.5,
    };
    let env = SatModelEnv {
        eph,
        t_rx_j2000_s: 0.0,
        receive_epoch: None,
        t_rx_second_of_day_s: 43_200.0,
        day_of_year: 177.0,
        corrections: Corrections::IONO,
        met: ModelMet::Stated(met),
        troposphere_model: crate::spp::TroposphereModel::Rtklib,
        glonass_channels,
        model: SppModelRecipe::reference(),
        pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
        placement_pseudoranges_m: None,
    };
    let model = test_support::sat_model_with_ionosphere_for_test(
        &env,
        sat,
        rx,
        0.0,
        22_000_000.0,
        SppIonosphere::Klobuchar(klobuchar),
    )
    .expect("fixed-position ephemeris always models the satellite");
    (model.iono_m, model.iono_variance_m2, model.el_rad)
}

#[test]
#[allow(clippy::disallowed_methods)] // This test intentionally compares portable and platform sin.
fn rtklib_varerr_and_broadcast_ionosphere_variance_use_libm_sin_and_carrier_scaling() {
    let (rx, eph) = fdma_geometry();
    let klobuchar = nonzero_klobuchar();
    let gps = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
    let glonass = GnssSatelliteId::new(GnssSystem::Glonass, 7).unwrap();
    let empty = std::collections::BTreeMap::new();
    let mut channels = std::collections::BTreeMap::new();
    channels.insert(7, -7);
    let (gps_iono, gps_variance, elevation) = iono_terms(&eph, rx, gps, klobuchar, &empty);
    let (glo_iono, glo_variance, glo_elevation) =
        iono_terms(&eph, rx, glonass, klobuchar, &channels);
    assert_eq!(elevation.to_bits(), glo_elevation.to_bits());
    let gps_std = gps_iono * super::BROADCAST_IONOSPHERE_ERROR_FACTOR;
    assert_eq!(gps_variance.to_bits(), (gps_std * gps_std).to_bits());
    // RTKLIB `ionocorr` forms the variance from the L1 delay, and `rescode` carries it
    // to the carrier with `vion *= SQR(SQR(FREQL1 / freq))`.
    let ratio = crate::constants::F_L1_HZ / crate::frequencies::glonass_g1_frequency_hz(-7);
    assert_eq!(glo_iono.to_bits(), (gps_iono * (ratio * ratio)).to_bits());
    let ratio_squared = ratio * ratio;
    assert_eq!(
        glo_variance.to_bits(),
        (gps_variance * (ratio_squared * ratio_squared)).to_bits()
    );

    let libm_sine = libm::sin(elevation.max(super::ERROR_MODEL_MIN_ELEVATION_RAD));
    let platform_sine = elevation.max(super::ERROR_MODEL_MIN_ELEVATION_RAD).sin();
    assert!(libm_sine.to_bits().abs_diff(platform_sine.to_bits()) <= 1);
    for system in [
        GnssSystem::Gps,
        GnssSystem::Glonass,
        GnssSystem::Galileo,
        GnssSystem::BeiDou,
        GnssSystem::Qzss,
        GnssSystem::Navic,
        GnssSystem::Sbas,
    ] {
        let factor: f64 = match system {
            GnssSystem::Glonass | GnssSystem::Navic => 1.5,
            GnssSystem::Sbas => 3.0,
            _ => 1.0,
        };
        let mut expected = super::PHASE_ERROR_BASE_M * super::PHASE_ERROR_BASE_M
            + super::PHASE_ERROR_ELEVATION_M * super::PHASE_ERROR_ELEVATION_M / libm_sine;
        expected *= super::CODE_PHASE_ERROR_RATIO * super::CODE_PHASE_ERROR_RATIO;
        expected *= factor * factor;
        assert_eq!(
            super::code_error_variance_m2(
                system,
                elevation,
                crate::spp::PseudorangeCode::SingleFrequency,
            )
            .to_bits(),
            expected.to_bits()
        );
    }
}

#[test]
fn glonass_iono_is_exactly_fdma_scaled_gps_l1_delay() {
    let (rx, eph) = fdma_geometry();
    let klobuchar = nonzero_klobuchar();
    let empty = std::collections::BTreeMap::<u8, i8>::new();

    // GPS reference satellite: its carrier is L1, so the (f_L1 / f)^2 factor is
    // exactly 1 and its modeled iono delay is the base L1 slant delay.
    let gps = GnssSatelliteId::new(GnssSystem::Gps, 1).expect("valid GPS id");
    let gps_iono = iono_term_m(&eph, rx, gps, klobuchar, &empty);
    assert!(
        gps_iono > 0.5,
        "expected a clearly nonzero GPS L1 Klobuchar delay, got {gps_iono} m"
    );

    let f_l1 =
        crate::frequencies::frequency_hz(GnssSystem::Gps, crate::frequencies::CarrierBand::L1)
            .expect("canonical GPS L1 carrier");

    // For every valid FDMA channel, the GLONASS iono delay must equal the GPS L1
    // delay scaled by exactly (f_L1 / f_k)^2 -- bit for bit, because the only
    // difference along the identical geometry is this dispersive factor.
    for k in [-7_i8, -4, -1, 0, 3, 6] {
        let glonass = GnssSatelliteId::new(GnssSystem::Glonass, 7).expect("valid GLONASS id");
        let mut channels = std::collections::BTreeMap::new();
        channels.insert(7u8, k);
        let glo_iono = iono_term_m(&eph, rx, glonass, klobuchar, &channels);

        let f_k = crate::frequencies::glonass_g1_frequency_hz(k);
        let ratio = f_l1 / f_k;
        let expected = gps_iono * (ratio * ratio);
        assert_eq!(
            glo_iono.to_bits(),
            expected.to_bits(),
            "k={k}: GLONASS iono must be exactly (f_L1/f_k)^2 * GPS L1 iono \
             (got {glo_iono}, expected {expected})"
        );

        // Every GLONASS G1 carrier is above L1, so the scaled delay is strictly
        // smaller than the GPS L1 delay. If the scaling were removed or used the
        // GPS L1 carrier, these would be equal.
        assert!(
            glo_iono < gps_iono,
            "k={k}: GLONASS G1 (> L1) must scale the delay DOWN, got {glo_iono} >= {gps_iono}"
        );
    }
}

#[test]
fn glonass_iono_changes_monotonically_with_channel() {
    let (rx, eph) = fdma_geometry();
    let klobuchar = nonzero_klobuchar();

    let delay_for_channel = |k: i8| {
        let glonass = GnssSatelliteId::new(GnssSystem::Glonass, 7).expect("valid GLONASS id");
        let mut channels = std::collections::BTreeMap::new();
        channels.insert(7u8, k);
        iono_term_m(&eph, rx, glonass, klobuchar, &channels)
    };

    // A lower channel number means a lower G1 carrier, hence a LARGER (f_L1/f_k)^2
    // factor and a larger iono delay. The term must move in that direction and by
    // the channel-frequency ratio, not stay constant (which a non-FDMA model
    // would).
    let low = delay_for_channel(-7);
    let mid = delay_for_channel(0);
    let high = delay_for_channel(6);
    assert!(
        low > mid && mid > high,
        "iono delay must strictly decrease with channel: k=-7 {low}, k=0 {mid}, k=6 {high}"
    );

    // The ratio between two channels' delays must equal the ratio of their
    // squared carriers (the base L1 delay cancels).
    let f_low = crate::frequencies::glonass_g1_frequency_hz(-7);
    let f_high = crate::frequencies::glonass_g1_frequency_hz(6);
    // delay scales as 1/f^2, so delay(k=6)/delay(k=-7) = (f_low/f_high)^2.
    let expected_ratio = (f_low / f_high) * (f_low / f_high);
    let got_ratio = high / low;
    assert!(
        (got_ratio - expected_ratio).abs() < 1e-12,
        "delay ratio {got_ratio} must match carrier-squared ratio {expected_ratio}"
    );
}

// ---------------------------------------------------------------------------
// GLONASS channel validation in SPP selection: an observed GLONASS satellite
// whose FDMA channel is missing OR outside the `-7..=6` allocation cannot take
// the ionosphere correction, so with the ionosphere enabled it is excluded and
// reported as `RejectionReason::IonosphereCarrierUnresolved` - never scaled
// against a bogus-but-positive carrier - and the rest of the epoch is solved.
// ---------------------------------------------------------------------------

fn glonass_validation_inputs(channels: std::collections::BTreeMap<u8, i8>) -> SolveInputs {
    SolveInputs {
        observations: vec![Observation {
            satellite_id: GnssSatelliteId::new(GnssSystem::Glonass, 7).expect("valid GLONASS id"),
            pseudorange_m: 22_000_000.0,
        }],
        t_rx_j2000_s: 0.0,
        t_rx_second_of_day_s: 43_200.0,
        day_of_year: 177.0,
        initial_guess: [3_582_110.0, 532_590.0, 5_232_765.0, 0.0],
        corrections: Corrections::IONO,
        klobuchar: nonzero_klobuchar(),
        beidou_klobuchar: None,
        galileo_nequick: None,
        sbas_iono: None,
        glonass_channels: channels,
        met: SurfaceMet {
            pressure_hpa: 1013.25,
            temperature_k: 288.15,
            relative_humidity: 0.5,
        },
        robust: None,
        pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
        qzss_clock: crate::spp::QzssClock::Gps,
        troposphere_model: crate::spp::TroposphereModel::Rtklib,
    }
}

/// These used to assert that the whole solve failed with
/// `SppError::IonosphereUnsupported` when any one observed satellite had no
/// resolvable carrier. That asserted the wrong thing: one satellite's missing
/// carrier says nothing about the others, and failing the epoch discarded every
/// good measurement in it - on a real IGS file, every epoch that observes `R28`
/// with the channel `7` its header states. RTKLIB `pntpos` skips such a
/// satellite (`continue` when its carrier frequency is zero). The satellite is
/// now excluded and reported, and the remaining satellites solve.
#[test]
fn satellite_without_a_resolvable_carrier_is_excluded_and_the_rest_solve() {
    let directions = [
        [0.85, 0.20, 0.49],
        [0.60, -0.62, 0.50],
        [0.70, 0.62, -0.35],
        [0.92, -0.15, -0.36],
    ];
    let (base_eph, mut base_inputs) = synthetic_spp_case(&directions);
    base_inputs.corrections = Corrections::IONO;
    let gps_ids: Vec<GnssSatelliteId> = base_inputs
        .observations
        .iter()
        .map(|o| o.satellite_id)
        .collect();
    let reference = solve(&base_eph, &base_inputs, false).expect("four GPS satellites solve");

    let r07 = GnssSatelliteId::new(GnssSystem::Glonass, 7).expect("valid GLONASS id");
    let r28 = GnssSatelliteId::new(GnssSystem::Glonass, 28).expect("valid GLONASS id");
    // (satellite, its channel entry): out of the allocation above and below,
    // the `R28  7` real IGS headers carry, and no entry at all.
    let cases = [
        (r07, Some(99i8)),
        (r07, Some(-8)),
        (r28, Some(7)),
        (r07, None),
    ];
    // Well above the horizon, so ephemeris and elevation pass and the carrier
    // is the reason tested.
    let up = normalized([0.8, 0.3, 0.52]);
    let glonass_position = [
        6_378_137.0 + 22_000_000.0 * up[0],
        22_000_000.0 * up[1],
        22_000_000.0 * up[2],
    ];
    for (glonass, channel) in cases {
        let mut eph = base_eph.clone();
        eph.positions.push((glonass, glonass_position));
        let mut inputs = base_inputs.clone();
        inputs.observations.push(Observation {
            satellite_id: glonass,
            pseudorange_m: 22_000_000.0,
        });
        if let Some(k) = channel {
            inputs.glonass_channels.insert(glonass.prn, k);
        }

        let solution = solve(&eph, &inputs, false).unwrap_or_else(|err| {
            panic!("{glonass} channel {channel:?}: the epoch must still solve, got {err:?}")
        });
        assert_eq!(
            solution.used_sats, gps_ids,
            "{glonass} channel {channel:?}: the GPS satellites are used"
        );
        assert_eq!(
            solution.rejected_sats,
            vec![super::RejectedSat {
                satellite_id: glonass,
                reason: RejectionReason::IonosphereCarrierUnresolved,
            }],
            "{glonass} channel {channel:?}: the satellite is excluded and reported"
        );
        // The others solve exactly as they do alone.
        let label = format!("{glonass} channel {channel:?}");
        assert_eq!(
            [
                solution.position.x_m.to_bits(),
                solution.position.y_m.to_bits(),
                solution.position.z_m.to_bits(),
            ],
            [
                reference.position.x_m.to_bits(),
                reference.position.y_m.to_bits(),
                reference.position.z_m.to_bits(),
            ],
            "{label}: position"
        );
        let clock_bits = |clocks: &[(GnssSystem, f64)]| {
            clocks
                .iter()
                .map(|(system, clock)| (*system, clock.to_bits()))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            clock_bits(&solution.system_clocks_s),
            clock_bits(&reference.system_clocks_s),
            "{label}: receiver clocks, with no GLONASS clock added"
        );
        assert_eq!(
            solution
                .residuals_m
                .iter()
                .map(|r| r.to_bits())
                .collect::<Vec<_>>(),
            reference
                .residuals_m
                .iter()
                .map(|r| r.to_bits())
                .collect::<Vec<_>>(),
            "{label}: residuals"
        );
        assert_eq!(
            solution.metadata.iterations, reference.metadata.iterations,
            "{label}: iterations"
        );
        let dop_bits = |dop: &Option<crate::dop::Dop>| {
            dop.as_ref().map(|dop| {
                (
                    [
                        dop.gdop.to_bits(),
                        dop.pdop.to_bits(),
                        dop.hdop.to_bits(),
                        dop.vdop.to_bits(),
                        dop.tdop.to_bits(),
                    ],
                    clock_bits(&dop.system_tdops),
                )
            })
        };
        assert_eq!(
            dop_bits(&solution.dop),
            dop_bits(&reference.dop),
            "{label}: DOP"
        );

        inputs.corrections = Corrections::NONE;
        let uncorrected = solve(&eph, &inputs, false).expect("uncorrected epoch solves");
        assert!(uncorrected.metadata.iterations > 1);
        assert!(uncorrected.used_sats.contains(&glonass), "{label}");
    }
}

/// The carrier is the last reason tested, as in RTKLIB `rescode`: a satellite
/// with no carrier that also has no ephemeris, or is below the elevation mask,
/// is reported for that first.
#[test]
fn a_missing_carrier_is_reported_after_ephemeris_and_elevation() {
    let directions = [
        [0.85, 0.20, 0.49],
        [0.60, -0.62, 0.50],
        [0.70, 0.62, -0.35],
        [0.92, -0.15, -0.36],
    ];
    let (base_eph, mut base_inputs) = synthetic_spp_case(&directions);
    base_inputs.corrections = Corrections::IONO;
    let r07 = GnssSatelliteId::new(GnssSystem::Glonass, 7).expect("valid GLONASS id");
    // Below the horizon: the direction points away from local up.
    let down = normalized([-0.8, 0.3, 0.52]);
    let below = [
        6_378_137.0 + 22_000_000.0 * down[0],
        22_000_000.0 * down[1],
        22_000_000.0 * down[2],
    ];
    for (position, expected) in [
        (None, RejectionReason::NoEphemeris),
        (Some(below), RejectionReason::LowElevation),
    ] {
        let mut eph = base_eph.clone();
        if let Some(position) = position {
            eph.positions.push((r07, position));
        }
        let mut inputs = base_inputs.clone();
        inputs.observations.push(Observation {
            satellite_id: r07,
            pseudorange_m: 22_000_000.0,
        });
        let solution = solve(&eph, &inputs, false).expect("the GPS satellites solve");
        assert_eq!(
            solution.rejected_sats,
            vec![super::RejectedSat {
                satellite_id: r07,
                reason: expected,
            }]
        );
    }
}

/// Without the ionosphere correction no term of the model reads the carrier, so a
/// GLONASS satellite with no channel is used, not excluded for it. RTKLIB `rescode`
/// skips it whatever the ionosphere option; SPP reads the measurement it can.
#[test]
fn missing_carrier_excludes_nothing_when_the_ionosphere_is_off() {
    let (_rx, eph) = fdma_geometry();
    let mut inputs = glonass_validation_inputs(std::collections::BTreeMap::new());
    inputs.corrections = Corrections::NONE;
    let err = super::solve(&eph, &inputs, false).expect_err("one satellite cannot solve");
    assert!(
        matches!(err, SppError::TooFewSatellites { used: 1, .. }),
        "the satellite is used, so only the count is short (got {err:?})"
    );
}

/// When the excluded satellite was the only one, too few remain and the solve
/// fails with the ordinary under-determination error.
#[test]
fn excluding_the_only_satellite_leaves_too_few() {
    let (_rx, eph) = fdma_geometry();
    for channel in [Some(99i8), Some(-8), Some(7), None] {
        let mut channels = std::collections::BTreeMap::new();
        if let Some(k) = channel {
            channels.insert(7u8, k);
        }
        let err = super::solve(&eph, &glonass_validation_inputs(channels), false)
            .expect_err("no satellite remains");
        assert!(
            matches!(err, SppError::TooFewSatellites { used: 0, .. }),
            "channel {channel:?}: expected TooFewSatellites with none used, got {err:?}"
        );
    }
}

#[test]
fn glonass_boundary_channels_are_accepted_for_iono_scaling() {
    // The extremes of the allocation must resolve (no false exclusion). A
    // single-satellite solve is underdetermined, so it fails with
    // TooFewSatellites - with the satellite used, where an excluded one would
    // leave none.
    let (_rx, eph) = fdma_geometry();
    for k in [-7i8, 6i8] {
        let mut channels = std::collections::BTreeMap::new();
        channels.insert(7u8, k);
        let err = super::solve(&eph, &glonass_validation_inputs(channels), false)
            .expect_err("one satellite cannot determine a position");
        assert!(
            matches!(err, SppError::TooFewSatellites { used: 1, .. }),
            "valid channel k={k} must keep the satellite in the solve (got {err:?})"
        );
    }
}

/// A precise source's relativistic term is unavailable, not absent, within 1 ms of the
/// end of its position coverage: the position 1 ms later cannot be interpolated, where
/// RTKLIB `peph2pos` returns no state. The product clock itself stays readable there, and
/// 2 ms before the end the term is formed.
#[test]
fn precise_relativity_term_is_unavailable_within_1_ms_of_coverage_end() {
    let sp3 = sp3();
    let options = sp3.interpolation_options().with_extrapolate(true);
    let sp3 = sp3.with_interpolation_options(options);
    let nodes = sp3.epochs_j2000_seconds();
    let end = nodes[nodes.len() - 1] + (nodes[1] - nodes[0]);
    let sat = sp3
        .satellites()
        .iter()
        .copied()
        .find(|&sat| {
            sp3.position_at_j2000_seconds(sat, end)
                .is_ok_and(|state| state.clock_s.is_some())
                && sp3.position_at_j2000_seconds(sat, end + 0.0005).is_err()
        })
        .expect("a satellite covered to the end");
    let t = end - 0.0005;
    assert!(super::EphemerisSource::position_clock_at_j2000_s(&sp3, sat, t).is_some());
    assert_eq!(
        super::EphemerisSource::clock_relativity_s(&sp3, sat, t),
        super::ClockRelativity::Unavailable
    );
    assert!(matches!(
        super::EphemerisSource::clock_relativity_s(&sp3, sat, end - 0.002),
        super::ClockRelativity::Term(term) if term != 0.0
    ));
}

/// The SPP model declines a satellite whose relativistic term is unavailable, as RTKLIB
/// `peph2pos` returns no state for it, and keeps it when the term does not apply.
#[test]
fn spp_declines_a_satellite_whose_relativity_term_is_unavailable() {
    struct TermUnavailable<'a>(&'a crate::sp3::Sp3);

    impl super::EphemerisSource for TermUnavailable<'_> {
        fn position_clock_at_j2000_s(
            &self,
            sat: GnssSatelliteId,
            t_j2000_s: f64,
        ) -> Option<([f64; 3], f64)> {
            super::EphemerisSource::position_clock_at_j2000_s(self.0, sat, t_j2000_s)
        }

        fn clock_relativity_s(
            &self,
            _sat: GnssSatelliteId,
            _t_j2000_s: f64,
        ) -> super::ClockRelativity {
            super::ClockRelativity::Unavailable
        }
    }

    let doc = read_fixture(&fixture_name("L0_minimal"));
    let inputs = load_inputs(&doc, "L0_minimal");
    let sp3 = sp3();
    let sat = used_sats(&doc)[0];
    let p_meas = inputs
        .observations
        .iter()
        .find(|o| o.satellite_id == sat)
        .expect("observation")
        .pseudorange_m;
    let glonass_channels = std::collections::BTreeMap::<u8, i8>::new();
    let unavailable = TermUnavailable(&sp3);
    let no_term = NoRelativityTerm(&sp3);
    let model_with = |eph: &dyn super::EphemerisSource| {
        let env = SatModelEnv {
            eph,
            t_rx_j2000_s: inputs.t_rx_j2000_s,
            receive_epoch: None,
            t_rx_second_of_day_s: inputs.sod_s,
            day_of_year: inputs.doy,
            corrections: inputs.corrections,
            met: ModelMet::Stated(inputs.met),
            troposphere_model: crate::spp::TroposphereModel::SaastamoinenNiell,
            glonass_channels: &glonass_channels,
            model: SppModelRecipe::reference(),
            pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
            placement_pseudoranges_m: None,
        };
        let rx = [inputs.x0[0], inputs.x0[1], inputs.x0[2]];
        test_support::sat_model_for_test(&env, sat, rx, inputs.x0[3], p_meas, &inputs.klobuchar)
            .is_some()
    };
    assert!(model_with(&no_term));
    assert!(!model_with(&unavailable));
}

/// The ESBC first epoch solved from the geocentre, the all-zero cold start, settles on
/// the solution a start from the header position reaches, with the same satellites.
/// RTKLIB `satazel` puts every satellite at the zenith for a receiver at the geocentre,
/// so the first pass keeps every satellite with an ephemeris at its zenith weight; the
/// elevation mask applies from the next iterate on. Before the selection followed the
/// iterate, the mask and weights stayed at the geocentre for the whole solve, and the
/// cold solve kept satellites below the mask at the solution.
#[test]
fn cold_start_from_the_geocentre_settles_on_the_warm_start_solution() {
    let store = esbc_broadcast_store();
    let (cold_inputs, approx) = esbc_first_epoch_inputs([0.0; 4]);
    let (warm_inputs, _) = esbc_first_epoch_inputs([approx[0], approx[1], approx[2], 0.0]);

    let first = super::select_at(
        &store,
        &crate::spp::Prepared::stated(&cold_inputs),
        SppModelRecipe::reference(),
        None,
        [0.0; 3],
        &|_| 0.0,
    )
    .expect("initial selection");
    assert!(
        first
            .rejected
            .iter()
            .all(|rejected| rejected.reason == RejectionReason::NoEphemeris),
        "the geocentre masks nothing: {:?}",
        first.rejected
    );
    // Every satellite at the zenith: the ephemeris variance of its record, the code
    // bias, the uncorrected ionosphere, the troposphere model at `sin(el) = 1` and the
    // code error at the zenith, the ionosphere uncorrected in this solve.
    let zenith_code_m2 = super::code_error_variance_m2(
        GnssSystem::Gps,
        std::f64::consts::FRAC_PI_2,
        crate::spp::PseudorangeCode::SingleFrequency,
    );
    let tropo_std_m = super::TROPOSPHERE_MODEL_ERROR_M / (1.0 + 0.1);
    for (sat, &weight) in first.used.iter().zip(&first.weights) {
        let ephemeris_m2 = store
            .ephemeris_variance_m2(*sat, cold_inputs.t_rx_j2000_s)
            .expect("the used satellite has a record");
        let expected = 1.0
            / (ephemeris_m2
                + super::CODE_BIAS_ERROR_M * super::CODE_BIAS_ERROR_M
                + super::UNCORRECTED_IONOSPHERE_ERROR_M * super::UNCORRECTED_IONOSPHERE_ERROR_M
                + tropo_std_m * tropo_std_m
                + zenith_code_m2);
        assert!(
            (weight - expected).abs() <= 4.0 * f64::EPSILON * expected,
            "{sat}: weight {weight}, zenith weight {expected}"
        );
    }

    let cold = solve(&store, &cold_inputs, false).expect("cold start solves");
    let warm = solve(&store, &warm_inputs, false).expect("warm start solves");
    assert_eq!(cold.used_sats, warm.used_sats);
    assert_eq!(cold.rejected_sats, warm.rejected_sats);
    assert!(
        cold.rejected_sats
            .iter()
            .any(|rejected| rejected.reason == RejectionReason::LowElevation),
        "the solution masks satellites the geocentre kept"
    );
    assert!(cold.used_sats.len() < first.used.len());
    eprintln!(
        "the geocentre kept {} satellites, the solution uses {}",
        first.used.len(),
        cold.used_sats.len()
    );
    #[allow(clippy::disallowed_methods)] // literal exponents
    let apart_m = {
        let c = cold.position.as_array();
        let w = warm.position.as_array();
        ((c[0] - w[0]).powi(2) + (c[1] - w[1]).powi(2) + (c[2] - w[2]).powi(2)).sqrt()
    };
    assert!(
        apart_m < super::SELECTION_STEP_TOL_M,
        "cold and warm solutions are {apart_m} m apart"
    );
    assert!(((cold.rx_clock_s - warm.rx_clock_s) * C_M_S).abs() < super::SELECTION_STEP_TOL_M);

    // The coarse search, which prefers the candidate with the most satellites, lands on
    // the same solution.
    let coarse = solve_with_policy(
        &store,
        &cold_inputs,
        false,
        SolvePolicy {
            coarse_search_seeds: Some(24),
            ..SolvePolicy::default()
        },
    )
    .expect("coarse search solves");
    assert_eq!(coarse.used_sats, warm.used_sats);
    #[allow(clippy::disallowed_methods)] // literal exponents
    let coarse_apart_m = {
        let c = coarse.position.as_array();
        let w = warm.position.as_array();
        ((c[0] - w[0]).powi(2) + (c[1] - w[1]).powi(2) + (c[2] - w[2]).powi(2)).sqrt()
    };
    assert!(
        coarse_apart_m < super::SELECTION_STEP_TOL_M,
        "coarse and warm solutions are {coarse_apart_m} m apart"
    );
    eprintln!("cold and warm {apart_m:.3e} m apart, coarse and warm {coarse_apart_m:.3e} m");
}

struct EndpointStep {
    components_m: Vec<f64>,
    norm_m: f64,
}

fn checked_endpoint_step(
    lines_of_sight: &[LineOfSight],
    clock_columns: &[usize],
    weights: &[f64],
    residuals_m: &[f64],
    systems: &[GnssSystem],
    context: &str,
) -> EndpointStep {
    assert!(
        !lines_of_sight.is_empty(),
        "{context}: endpoint has no satellites"
    );
    assert_eq!(
        lines_of_sight.len(),
        clock_columns.len(),
        "{context}: clock columns"
    );
    assert_eq!(lines_of_sight.len(), weights.len(), "{context}: weights");
    assert_eq!(
        lines_of_sight.len(),
        residuals_m.len(),
        "{context}: residuals"
    );
    assert!(
        lines_of_sight
            .iter()
            .all(|los| { [los.e_x, los.e_y, los.e_z].into_iter().all(f64::is_finite) }),
        "{context}: non-finite line of sight"
    );
    assert!(
        weights
            .iter()
            .all(|weight| weight.is_finite() && *weight > 0.0),
        "{context}: weights must be finite and positive"
    );
    assert!(
        residuals_m.iter().all(|residual| residual.is_finite()),
        "{context}: non-finite residual"
    );
    let components_m =
        super::weighted_normal_step(lines_of_sight, clock_columns, 4, weights, residuals_m)
            .unwrap_or_else(|| {
                panic!("{context}: four-parameter weighted design is rank deficient")
            });
    assert_eq!(
        components_m.len(),
        4,
        "{context}: expected three position and one clock step"
    );
    assert!(
        components_m.iter().all(|component| component.is_finite()),
        "{context}: non-finite step"
    );
    let norm_m = super::rtklib_step_norm(&components_m, &[(3, systems)]);
    assert!(norm_m.is_finite(), "{context}: non-finite RTKLIB step norm");
    EndpointStep {
        components_m,
        norm_m,
    }
}

fn rtklib_oracle_next_step(states: &[Value], context: &str) -> EndpointStep {
    assert!(
        !states.is_empty(),
        "{context}: reference has no satellite rows"
    );
    let mut satellite_ids = std::collections::BTreeSet::new();
    let lines_of_sight: Vec<LineOfSight> = states
        .iter()
        .map(|state| {
            let satellite = state["sat"].as_str().expect("reference satellite id");
            assert!(
                satellite_ids.insert(satellite),
                "{context}: duplicate {satellite}"
            );
            let row = state["design_row"].as_array().expect("design_row");
            assert_eq!(row.len(), 4, "GPS reference design has four columns");
            assert_eq!(row[3].as_f64(), Some(1.0), "GPS receiver-clock column");
            LineOfSight::new(
                -row[0].as_f64().expect("design x"),
                -row[1].as_f64().expect("design y"),
                -row[2].as_f64().expect("design z"),
            )
        })
        .collect();
    let weights: Vec<f64> = states
        .iter()
        .map(|state| {
            1.0 / state["reference_variance_m2"]
                .as_f64()
                .expect("reference_variance_m2")
        })
        .collect();
    let residuals: Vec<f64> = states
        .iter()
        .map(|state| state["residual_m"].as_f64().expect("residual_m"))
        .collect();
    checked_endpoint_step(
        &lines_of_sight,
        &vec![3; states.len()],
        &weights,
        &residuals,
        &[GnssSystem::Gps],
        context,
    )
}

/// Pin the default broadcast solution to RTKLIB position and clock bits for all
/// 2,400 cases. The trust-region solutions also retain their endpoint certificate.
#[test]
fn spp_selection_matches_rtklib_pntpos_from_every_initial_position() {
    use crate::ephemeris::BroadcastEphemeris;
    use crate::positioning::{spp_inputs_from_rinex_obs, RinexSppOptions};
    use crate::rinex::observations::ObservationFile;

    let oracle = read_fixture("rtk/rtklib_spp_selection_oracle.json");
    assert_eq!(
        oracle["rtklib"].as_str(),
        Some("rtklibexplorer/RTKLIB demo5 75a2e56275485b21a67bd35bc94bbeb8936e1a74")
    );
    assert_eq!(
        oracle["arithmetic"].as_str(),
        Some("-ffp-contract=off -fno-fast-math; portable libm 0.2.16")
    );
    let runs = oracle["runs"].as_array().expect("runs");
    assert_eq!(runs.len(), 5);
    assert_eq!(
        runs.iter()
            .map(|run| run["label"].as_str().expect("label"))
            .collect::<std::collections::BTreeSet<_>>(),
        std::collections::BTreeSet::from([
            "esbc_iono_tropo",
            "esbc_tropo",
            "esbc_iono",
            "wtzr_iono_tropo",
            "wtzr_iono",
        ])
    );
    let nav_name = oracle["nav"].as_str().expect("nav");
    let nav = std::fs::read_to_string(fixture_path(nav_name)).expect("read nav fixture");
    let nav_hash = {
        use sha2::{Digest, Sha256};
        format!("{:x}", Sha256::digest(nav.as_bytes()))
    };
    assert_eq!(
        oracle["input_sha256"]["nav"].as_str(),
        Some(nav_hash.as_str()),
        "RTKLIB oracle navigation input hash"
    );
    let mut store = BroadcastEphemeris::from_nav(&nav).expect("parse nav fixture");
    store.set_selection_policy(crate::ephemeris::BroadcastSelectionPolicy::RtklibNearestReference);
    let policy = SignalPolicy {
        codes: [(GnssSystem::Gps, vec!["C1C".to_string()])]
            .into_iter()
            .collect(),
    };

    let mut cases = 0usize;
    let mut certificate_failures: std::collections::BTreeMap<String, (usize, String)> =
        std::collections::BTreeMap::new();
    let mut crossings: std::collections::BTreeMap<String, (usize, usize)> =
        std::collections::BTreeMap::new();
    let mut largest_rtklib_m: std::collections::BTreeMap<String, f64> =
        std::collections::BTreeMap::new();
    let mut largest_contraction = 0.0_f64;
    let mut largest_bound_m = 0.0_f64;
    let mut largest_oracle_endpoint_step_m = 0.0_f64;
    let mut largest_oracle_clock_step_m = 0.0_f64;
    for run in runs {
        let label = run["label"].as_str().expect("label");
        let obs_name = match label {
            "esbc_iono_tropo" | "esbc_tropo" | "esbc_iono" => {
                "obs/ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx"
            }
            "wtzr_iono_tropo" | "wtzr_iono" => {
                "obs/WTZR00DEU_R_20201770000_01D_30S_MO_120epoch.rnx"
            }
            other => panic!("unknown oracle run {other}"),
        };
        let obs = ObservationFile::parse(
            &std::fs::read_to_string(fixture_path(obs_name)).expect("read obs fixture"),
        )
        .expect("parse obs fixture");
        let obs_text = std::fs::read(fixture_path(obs_name)).expect("read obs bytes");
        let obs_hash = {
            use sha2::{Digest, Sha256};
            format!("{:x}", Sha256::digest(&obs_text))
        };
        let obs_key = if label.starts_with("esbc_") {
            "ESBC"
        } else {
            "WTZR"
        };
        assert_eq!(
            oracle["input_sha256"]["obs"][obs_key].as_str(),
            Some(obs_hash.as_str()),
            "RTKLIB oracle {obs_key} observation input hash"
        );
        let corrections = Corrections {
            ionosphere: run["ionosphere"].as_bool().expect("ionosphere"),
            troposphere: run["troposphere"].as_bool().expect("troposphere"),
        };
        let rtklib_cases = run["cases"].as_array().expect("cases");
        assert_eq!(rtklib_cases.len(), 480, "{label}: reference case count");
        let mut consumed_cases = std::collections::BTreeSet::new();
        let guesses = run["guesses"].as_object().expect("guesses");
        assert_eq!(
            guesses
                .keys()
                .map(String::as_str)
                .collect::<std::collections::BTreeSet<_>>(),
            std::collections::BTreeSet::from(["zero", "approx", "east", "west"])
        );
        for (guess_name, guess) in guesses {
            let guess = num3(guess);
            let options = RinexSppOptions::new(policy.clone())
                .with_corrections(corrections)
                .with_initial_guess([guess[0], guess[1], guess[2], 0.0])
                .with_troposphere_model(TroposphereModel::Rtklib);
            let epochs = spp_inputs_from_rinex_obs(&obs, &store, &options).expect("assemble");
            assert_eq!(epochs.len(), 120, "{label}");
            for epoch in epochs {
                let t = epoch.epoch;
                let key = format!(
                    "{}-{:02}-{:02}T{:02}:{:02}:{:010.7}",
                    t.year, t.month, t.day, t.hour, t.minute, t.second
                );
                let (case_index, rtklib) = rtklib_cases
                    .iter()
                    .enumerate()
                    .find(|(_, case)| {
                        case["guess"] == guess_name.as_str() && {
                            let e = case["epoch"].as_array().expect("epoch");
                            e[0].as_i64() == Some(i64::from(t.year))
                                && e[1].as_i64() == Some(i64::from(t.month))
                                && e[2].as_i64() == Some(i64::from(t.day))
                                && e[3].as_i64() == Some(i64::from(t.hour))
                                && e[4].as_i64() == Some(i64::from(t.minute))
                                && e[5].as_f64() == Some(t.second)
                        }
                    })
                    .unwrap_or_else(|| panic!("{label} {key} {guess_name}: no RTKLIB case"));
                assert!(
                    consumed_cases.insert(case_index),
                    "{label} {key} {guess_name}: reference case reused"
                );
                assert_eq!(
                    rtklib["stat"], 1,
                    "{label} {key} {guess_name}: RTKLIB solved"
                );
                let rtklib_used: Vec<GnssSatelliteId> = rtklib["used"]
                    .as_array()
                    .expect("used")
                    .iter()
                    .map(|sat| parse_prn(sat.as_str().expect("satellite")))
                    .collect();

                let broadcast = super::solve_with_exact_epoch(
                    &store,
                    &epoch.exact_solve_inputs().unwrap(),
                    false,
                )
                .unwrap_or_else(|error| panic!("{label} {key} {guess_name}: {error}"));
                assert_eq!(
                    broadcast.used_sats, rtklib_used,
                    "{label} {key} {guess_name}: broadcast used satellites"
                );
                assert_eq!(
                    broadcast.position.as_array().map(f64::to_bits),
                    num3(&rtklib["position_m"]).map(f64::to_bits),
                    "{label} {key} {guess_name}: broadcast position"
                );
                assert_eq!(
                    broadcast.rx_clock_s.to_bits(),
                    rtklib["clock_s"].as_f64().unwrap().to_bits(),
                    "{label} {key} {guess_name}: broadcast clock seconds"
                );
                let dop = broadcast.dop.as_ref().expect("broadcast DOP");
                let expected_dop = rtklib["pre_update_dop"].as_array().expect("RTKLIB DOP");
                for (actual, expected) in [dop.gdop, dop.pdop, dop.hdop, dop.vdop]
                    .into_iter()
                    .zip(expected_dop)
                {
                    assert_eq!(
                        actual.to_bits(),
                        expected.as_f64().unwrap().to_bits(),
                        "{label} {key} {guess_name}: broadcast DOP"
                    );
                }

                let solution = super::solve_trust_region(&store, &epoch.inputs, false)
                    .unwrap_or_else(|error| panic!("{label} {key} {guess_name}: {error}"));
                assert_eq!(
                    solution.used_sats, rtklib_used,
                    "{label} {key} {guess_name}: used satellites"
                );
                cases += 1;
                let diagnostics = match super::oracle_certificate::verify_case(
                    &store,
                    &epoch.inputs,
                    rtklib,
                    &solution,
                ) {
                    Ok(diagnostics) => diagnostics,
                    Err(error) => {
                        let failure = certificate_failures
                            .entry(error.to_string())
                            .or_insert_with(|| (0, format!("{label} {key} {guess_name}")));
                        failure.0 += 1;
                        continue;
                    }
                };
                assert_eq!(diagnostics.oracle_state_count, rtklib_used.len());
                assert!(diagnostics.native_state_count >= rtklib_used.len());
                assert_eq!(diagnostics.endpoint.used_satellites, rtklib_used.len());
                assert_eq!(
                    diagnostics.endpoint.candidate_satellites,
                    diagnostics.native_state_count
                );
                assert!(
                    diagnostics.endpoint.membership_distance_m
                        <= diagnostics.endpoint.endpoint_distance_bound_m
                );
                largest_contraction = largest_contraction.max(diagnostics.endpoint.contraction);
                largest_bound_m =
                    largest_bound_m.max(diagnostics.endpoint.endpoint_distance_bound_m);
                let rtklib_position = num3(&rtklib["position_m"]);
                let rtklib_error = position_error_m(&solution, rtklib_position);
                let run_largest = largest_rtklib_m.entry(label.to_string()).or_insert(0.0);
                *run_largest = run_largest.max(rtklib_error);
                let states = rtklib["satellite_states"]
                    .as_array()
                    .expect("independent RTKLIB satellite states");
                let endpoint_context = format!("{label} {key} {guess_name}");
                let oracle_step = rtklib_oracle_next_step(states, &endpoint_context);
                largest_oracle_endpoint_step_m =
                    largest_oracle_endpoint_step_m.max(oracle_step.norm_m);
                largest_oracle_clock_step_m =
                    largest_oracle_clock_step_m.max(oracle_step.components_m[3].abs());

                let at_start = super::select_at(
                    &store,
                    &crate::spp::Prepared::stated(&epoch.inputs),
                    SppModelRecipe::reference(),
                    None,
                    guess,
                    &|_| 0.0,
                )
                .expect("start selection");
                let risen = solution
                    .used_sats
                    .iter()
                    .filter(|satellite| !at_start.used.contains(satellite))
                    .count();
                let fallen = at_start
                    .used
                    .iter()
                    .filter(|satellite| !solution.used_sats.contains(satellite))
                    .count();
                let entry = crossings.entry(guess_name.clone()).or_insert((0, 0));
                entry.0 += risen;
                entry.1 += fallen;
            }
        }
        assert_eq!(
            consumed_cases.len(),
            rtklib_cases.len(),
            "{label}: every reference case consumed exactly once"
        );
        eprintln!(
            "{label}: checked {} reference cases; {} distinct certificate failures so far",
            consumed_cases.len(),
            certificate_failures.len()
        );
    }
    eprintln!(
        "{cases} cases: largest distance to RTKLIB per run {largest_rtklib_m:?} m, \
         largest certified contraction {largest_contraction:.3e}, \
         largest endpoint bound {largest_bound_m:.3e} m, \
         largest independent next-step norm {largest_oracle_endpoint_step_m:.3e} m, \
         largest independent next clock step {largest_oracle_clock_step_m:.3e} m, \
         (rose, set) per start {crossings:?}"
    );
    assert_eq!(cases, 2400);
    assert!(
        certificate_failures.is_empty(),
        "independent certificate failures (count, first case): {certificate_failures:#?}"
    );
    for start in ["east", "west"] {
        let (risen, fallen) = crossings[start];
        assert!(
            risen > 0 && fallen > 0,
            "{start}: {risen} satellites rose and {fallen} set between start and solution"
        );
    }
}

#[test]
fn broadcast_first_iterate_skips_media_and_rejects_unresolved_glonass() {
    use super::{EphemerisSource, RtklibPlacedSatellite, F_L1_HZ};
    use crate::astro::time::RtklibEpoch;
    use crate::estimation::substrate::frames::rtklib_geodist;
    use std::collections::BTreeMap;

    struct FixedBroadcast(BTreeMap<GnssSatelliteId, [f64; 3]>);

    impl EphemerisSource for FixedBroadcast {
        fn position_clock_at_j2000_s(
            &self,
            sat: GnssSatelliteId,
            _: f64,
        ) -> Option<([f64; 3], f64)> {
            self.0.get(&sat).map(|&position| (position, 0.0))
        }

        fn supports_rtklib_broadcast_spp(&self) -> bool {
            true
        }

        fn rtklib_placed_satellite(
            &self,
            sat: GnssSatelliteId,
            _: RtklibEpoch,
            _: f64,
        ) -> Option<RtklibPlacedSatellite> {
            self.0.get(&sat).map(|&position_m| RtklibPlacedSatellite {
                position_m,
                clock_s: 0.0,
                used_fallback_clock: false,
                variance_m2: 0.0,
                unhealthy: false,
                code_delay_m: 0.0,
                beidou_if_code_delay_m: 0.0,
                carrier_hz: F_L1_HZ,
            })
        }
    }

    let rx = [6_378_137.0, 0.0, 0.0];
    let offsets = [
        ("G01", [20.0, 0.0, 0.0]),
        ("G02", [12.0, 14.0, 8.0]),
        ("G03", [12.0, -14.0, 8.0]),
        ("G04", [16.0, 8.0, -14.0]),
        ("R02", [10.0, -13.0, -16.0]),
    ];
    let source = FixedBroadcast(
        offsets
            .into_iter()
            .map(|(token, offset)| {
                (
                    token.parse().unwrap(),
                    core::array::from_fn(|i| rx[i] + offset[i] * 1.0e6),
                )
            })
            .collect(),
    );
    let mut inputs = SolveInputs {
        observations: source
            .0
            .iter()
            .map(|(&satellite_id, &position)| Observation {
                satellite_id,
                pseudorange_m: rtklib_geodist(rx, position).unwrap().0,
            })
            .collect(),
        initial_guess: [rx[0], rx[1], rx[2], 0.0],
        corrections: Corrections::IONO_TROPO,
        klobuchar: KlobucharCoeffs::GPS_2004_01_01,
        ..SolveInputs::default()
    };

    let r02 = "R02".parse().unwrap();
    for channel in [None, Some(7), Some(0)] {
        inputs.glonass_channels = channel
            .map(|value| BTreeMap::from([(2, value)]))
            .unwrap_or_default();
        let solution = solve(&source, &inputs, false).unwrap();
        assert_eq!(solution.metadata.iterations, 1);
        assert!(!solution.metadata.ionosphere_applied);
        assert!(!solution.metadata.troposphere_applied);
        assert_eq!(
            solution.position.as_array().map(f64::to_bits),
            rx.map(f64::to_bits)
        );
        assert!(solution.residuals_m.iter().all(|&residual| residual == 0.0));
        if channel == Some(0) {
            assert!(solution.used_sats.contains(&r02));
        } else {
            assert!(!solution.used_sats.contains(&r02));
            assert!(solution.rejected_sats.iter().any(|row| {
                row.satellite_id == r02
                    && row.reason == RejectionReason::IonosphereCarrierUnresolved
            }));
        }
    }
}

/// The SPP Klobuchar evaluation at RTKLIB `pntpos` solutions, against RTKLIB
/// `ecef2pos`, `geodist`, `satazel` and `ionmodel` with `IONOOPT_BRDC`, bit for bit:
/// the navigation header's coefficients as the crate reads them, the GPS seconds
/// of week of the receive epoch as the solve forms them, and RTKLIB's geodetic
/// position (which the crate's `ecef2pos` reproduces) and look angles. The SPP
/// measurement model takes its geodetic position and look angles from its own
/// three-iteration frame instead, which differs from `ecef2pos` by a few 1e-11 rad
/// in latitude here, so the solve-level comparison with `pntpos` stays bounded.
#[test]
fn spp_klobuchar_matches_rtklib_ionmodel_on_spp_geometry() {
    use crate::astro::time::ExactEpoch;
    use crate::ephemeris::BroadcastEphemeris;

    let doc = read_fixture("rtklib_media.json");
    let geometry = &doc["spp_geometry"];
    let bits = |value: &Value| {
        let text = value.as_str().expect("hex-bit string");
        f64::from_bits(u64::from_str_radix(text.trim_start_matches("0x"), 16).expect("bits"))
    };
    let bits_n =
        |value: &Value| -> Vec<f64> { value.as_array().expect("array").iter().map(bits).collect() };
    let nav = std::fs::read_to_string(fixture_path(geometry["nav"].as_str().expect("nav")))
        .expect("read nav fixture");
    let header = BroadcastEphemeris::from_nav(&nav)
        .expect("parse nav fixture")
        .iono_corrections()
        .gps
        .expect("GPS Klobuchar coefficients");
    assert_eq!(header.alpha.to_vec(), bits_n(&geometry["alpha_bits"]));
    assert_eq!(header.beta.to_vec(), bits_n(&geometry["beta_bits"]));
    let params = crate::ionex::KlobucharParams {
        alpha: header.alpha,
        beta: header.beta,
    };

    let cases = geometry["cases"].as_array().expect("cases");
    assert!(cases.len() >= 40);
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let rx: [f64; 3] = bits_n(&case["receiver_ecef_m_bits"]).try_into().unwrap();
        let receiver = crate::estimation::substrate::frames::rtklib_ecef2pos(rx);
        let geodetic = bits_n(&case["rtklib_lat_lon_height_bits"]);
        let [az_rad, el_rad]: [f64; 2] = bits_n(&case["rtklib_az_el_bits"]).try_into().unwrap();
        assert!(el_rad > 0.0, "{name}: satellite above the horizon");
        for (what, got, want) in [
            ("latitude", receiver.lat_rad, geodetic[0]),
            ("longitude", receiver.lon_rad, geodetic[1]),
            ("height", receiver.height_m, geodetic[2]),
        ] {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{name} {what}: {got} vs {want}"
            );
        }

        let epoch: Vec<f64> = case["epoch"]
            .as_array()
            .expect("epoch")
            .iter()
            .map(|field| field.as_f64().expect("epoch field"))
            .collect();
        let [year, month, day, hour, minute] = [0, 1, 2, 3, 4].map(|i| epoch[i] as i32);
        let second = epoch[5];
        let receive_epoch = ExactEpoch::from_civil(year, month, day, hour, minute, second)
            .expect("receive epoch")
            .query();
        let tow = super::receive_epoch_gps_time_of_week_s(
            Some(&receive_epoch),
            crate::astro::time::civil::j2000_seconds(year, month, day, hour, minute, second),
            crate::astro::time::civil::second_of_day(hour, minute, second),
        );
        let delay = crate::ionex::klobuchar_unchecked(
            &params,
            receiver,
            az_rad,
            el_rad,
            tow,
            super::F_L1_HZ,
        );
        let want = bits(&case["rtklib_delay_l1_m_bits"]);
        assert_eq!(
            delay.to_bits(),
            want.to_bits(),
            "{name}: Klobuchar {delay} vs RTKLIB {want}"
        );
    }
}

/// `SolveInputs` carries the receive epoch in the ephemeris time scale and
/// `t_rx_second_of_day_s` as the GPS second of day. With the receive epoch in the
/// time scale of a UTC, GLONASS, BeiDou or TAI product, whole seconds from GPS
/// time, the SPP Klobuchar evaluation moves it to GPS time: its seconds of week
/// are RTKLIB `time2gpst`'s at the GPST epoch and its delay is RTKLIB `ionmodel`'s
/// there, bit for bit. The RTKLIB cases include local daytime, where the delay
/// changes with the time. In 2020 GPS time is UTC + 18 s, GLONASS time is
/// UTC + 3 h, BeiDou time is GPS - 14 s and TAI is GPS + 19 s; 00:00:00 GPST on
/// 2020-06-25, an SPP epoch, is 23:59:42 UTC the day before.
#[test]
fn spp_klobuchar_takes_the_gps_time_of_a_receive_epoch_in_another_time_scale() {
    use crate::astro::time::model::{Instant, JulianDateSplit, TimeScale};
    use crate::astro::time::{ExactEpoch, RtklibEpoch};

    let doc = read_fixture("rtklib_media.json");
    let bits = |value: &Value| {
        let text = value.as_str().expect("hex-bit string");
        f64::from_bits(u64::from_str_radix(text.trim_start_matches("0x"), 16).expect("bits"))
    };
    let bits_n =
        |value: &Value| -> Vec<f64> { value.as_array().expect("array").iter().map(bits).collect() };
    let scales = [
        ("UTC", -18_i64),
        ("GLONASS", 10_782),
        ("BeiDou", -14),
        ("TAI", 19),
    ];
    // The receive epoch `gps` moved into each time scale, given with and without
    // its label, with the GPS second of day.
    let tows = |gps: RtklibEpoch| -> Vec<(&'static str, f64)> {
        let (whole, fraction) = gps.parts();
        let second_of_day = (whole + 43_200).rem_euclid(86_400) as f64 + fraction;
        let mut tows = Vec::new();
        for (scale, minus_gps_s) in scales {
            let product = RtklibEpoch::new(whole + minus_gps_s, fraction).expect("product epoch");
            let label = product.into_epoch_query().expect("product label");
            let j2000_s = label.j2000_seconds();
            tows.push((
                scale,
                super::receive_epoch_gps_time_of_week_s(Some(&label), j2000_s, second_of_day),
            ));
            if fraction == 0.0 {
                tows.push((
                    scale,
                    super::receive_epoch_gps_time_of_week_s(None, j2000_s, second_of_day),
                ));
            }
        }
        tows
    };

    let cases = doc["klobuchar_instant"]
        .as_array()
        .expect("klobuchar_instant");
    let f_l1 = bits(&doc["constants"]["f_l1_hz_bits"]);
    let mut daytime = 0;
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let epoch = match case.get("nanos").and_then(Value::as_i64) {
            Some(nanos) => Instant::from_nanos(TimeScale::Gpst, i128::from(nanos)),
            None => Instant::from_julian_date(
                TimeScale::Gpst,
                JulianDateSplit::new(
                    bits(&case["jd_whole_bits"]),
                    bits(&case["jd_fraction_bits"]),
                )
                .expect("split"),
            ),
        };
        let gps = RtklibEpoch::from_instant(epoch).expect("epoch in whole seconds");
        let receiver = crate::frame::Wgs84Geodetic::new(
            bits(&case["lat_rad_bits"]),
            bits(&case["lon_rad_bits"]),
            bits(&case["height_m_bits"]),
        )
        .expect("receiver");
        let params = crate::ionex::KlobucharParams {
            alpha: bits_n(&case["alpha_bits"]).try_into().unwrap(),
            beta: bits_n(&case["beta_bits"]).try_into().unwrap(),
        };
        let (el, az) = (bits(&case["el_rad_bits"]), bits(&case["az_rad_bits"]));
        let want_tow = bits(&case["rtklib_gps_tow_s_bits"]);
        let want = bits(&case["rtklib_delay_l1_m_bits"]);
        let delay = |tow| crate::ionex::klobuchar_unchecked(&params, receiver, az, el, tow, f_l1);
        if el > 0.0 && delay(want_tow + 18.0) != want {
            daytime += 1;
        }
        for (scale, tow) in tows(gps) {
            assert_eq!(tow.to_bits(), want_tow.to_bits(), "{name} {scale}: {tow}");
            assert_eq!(delay(tow).to_bits(), want.to_bits(), "{name} {scale}");
        }
    }
    assert!(daytime >= 10, "{daytime} cases change over 18 s");

    // The SPP epochs, across midnight in UTC, give the GPS label's seconds of week.
    let mut epochs: Vec<Vec<f64>> = doc["spp_geometry"]["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .map(|case| {
            case["epoch"]
                .as_array()
                .expect("epoch")
                .iter()
                .map(|field| field.as_f64().expect("epoch field"))
                .collect()
        })
        .collect();
    epochs.sort_by(|a, b| a.partial_cmp(b).expect("finite epoch"));
    epochs.dedup();
    assert_eq!(epochs.len(), 3);
    for epoch in epochs {
        let [year, month, day, hour, minute] = [0, 1, 2, 3, 4].map(|i| epoch[i] as i32);
        let gps = ExactEpoch::from_civil(year, month, day, hour, minute, epoch[5]).expect("epoch");
        let want = super::receive_epoch_gps_time_of_week_s(
            Some(&gps.query()),
            gps.j2000_seconds(),
            crate::astro::time::civil::second_of_day(hour, minute, epoch[5]),
        );
        let gps = RtklibEpoch::from_epoch_query(&gps.query()).expect("epoch");
        for (scale, tow) in tows(gps) {
            assert_eq!(tow.to_bits(), want.to_bits(), "{epoch:?} {scale}: {tow}");
        }
    }

    // A fraction of a second is kept through the move.
    let gps = RtklibEpoch::from_epoch_query(
        &ExactEpoch::from_civil(2020, 6, 25, 0, 29, 30.1)
            .expect("epoch")
            .query(),
    )
    .expect("epoch");
    for (scale, tow) in tows(gps) {
        assert_eq!(
            tow.to_bits(),
            gps.gps_time_of_week().to_bits(),
            "{scale}: {tow}"
        );
    }

    // A GPS second of day that is not the receive epoch's own moved by whole
    // seconds is taken as given, on the receive epoch's GPS day (a Thursday).
    let gps = ExactEpoch::from_civil(2020, 6, 25, 0, 29, 30.0).expect("epoch");
    let at = |second_of_day| {
        super::receive_epoch_gps_time_of_week_s(
            Some(&gps.query()),
            gps.j2000_seconds(),
            second_of_day,
        )
    };
    assert_eq!(at(1_770.0), 4.0 * 86_400.0 + 1_770.0);
    assert_eq!(at(1_770.25), 4.0 * 86_400.0 + 1_770.25);
}

fn num3(v: &Value) -> [f64; 3] {
    let a = v.as_array().expect("array");
    [
        a[0].as_f64().expect("number"),
        a[1].as_f64().expect("number"),
        a[2].as_f64().expect("number"),
    ]
}

/// A direction `el` above the horizon and `az` east of north, from the synthetic
/// receiver at `[RE, 0, 0]`, where up is `+x`, east `+y` and north `+z`.
fn direction_el_az(el_rad: f64, az_rad: f64) -> [f64; 3] {
    [
        libm::sin(el_rad),
        libm::cos(el_rad) * libm::sin(az_rad),
        libm::cos(el_rad) * libm::cos(az_rad),
    ]
}

/// From the geocentre every satellite is overhead and no augmentation-grid delay
/// applies more than 100 m below the ellipsoid, so the first pass keeps a satellite
/// whose line of sight the grid does not cover. When the solve reaches a state where
/// that line of sight leaves the grid, the pass ends there and the next selection
/// rejects the satellite with `SbasIonoUncovered`, as the solve from the receiver
/// does, instead of failing as a lost ephemeris.
#[test]
fn sbas_coverage_lost_inside_a_pass_changes_the_selection() {
    use crate::sbas::{SbasIgp, SbasIonoGrid};
    let deg = std::f64::consts::PI / 180.0;
    // Five high satellites pierce the shell within 3 degrees of the receiver; the
    // low northern one pierces it about 7 degrees north, outside the grid.
    let directions = [
        direction_el_az(70.0 * deg, 0.0),
        direction_el_az(50.0 * deg, 90.0 * deg),
        direction_el_az(50.0 * deg, 180.0 * deg),
        direction_el_az(50.0 * deg, 270.0 * deg),
        direction_el_az(80.0 * deg, 45.0 * deg),
        direction_el_az(55.0 * deg, 135.0 * deg),
        direction_el_az(20.0 * deg, 0.0),
    ];
    let (eph, mut warm) = synthetic_spp_case(&directions);
    let uncovered = GnssSatelliteId::new(GnssSystem::Gps, 7).expect("valid id");
    let mut points = Vec::new();
    for lat in [-5.0, 0.0, 5.0] {
        for lon in [-5.0, 0.0, 5.0] {
            points.push(SbasIgp {
                lat_deg: lat,
                lon_deg: lon,
                vertical_delay_m: 2.0,
                give_variance_m2: Some(0.2994),
                t0_j2000_s: 0.0,
            });
        }
    }
    warm.corrections = Corrections::IONO;
    warm.sbas_iono = Some(SbasIonoGrid::new(points, 0));
    let mut cold = warm.clone();
    cold.initial_guess = [0.0; 4];

    let first = super::select_at(
        &eph,
        &crate::spp::Prepared::stated(&cold),
        SppModelRecipe::reference(),
        None,
        [0.0; 3],
        &|_| 0.0,
    )
    .expect("geocentre selection");
    assert!(
        first.used.contains(&uncovered),
        "the geocentre keeps {uncovered}"
    );

    let warm_solution = solve(&eph, &warm, false).expect("warm solve");
    let cold_solution = solve(&eph, &cold, false).expect("cold solve");
    // Regression lock for recovery with a user grid, which has no demo5 placement.
    let recovery = super::solve_trust_region(&eph, &cold, false).expect("grid recovery");
    assert_solution_bits_eq(&cold_solution, &recovery);
    assert!(warm_solution.metadata.ionosphere_applied);
    let expected = RejectedSat {
        satellite_id: uncovered,
        reason: RejectionReason::SbasIonoUncovered,
    };
    assert_eq!(warm_solution.rejected_sats, vec![expected]);
    assert_eq!(cold_solution.rejected_sats, vec![expected]);
    assert_eq!(cold_solution.used_sats, warm_solution.used_sats);
    let apart_m = position_error_m(&cold_solution, warm_solution.position.as_array());
    assert!(apart_m < super::SELECTION_STEP_TOL_M, "{apart_m} m apart");
    assert!(cold_solution.metadata.converged);
    assert_eq!(cold_solution.metadata.status, Status::SelectionSettled);
}

#[test]
fn generic_spp_weights_ephemeris_variance_above_rtklib_limit() {
    struct HighVariance(SyntheticEphemeris);

    impl super::EphemerisSource for HighVariance {
        fn position_clock_at_j2000_s(
            &self,
            sat: GnssSatelliteId,
            t_j2000_s: f64,
        ) -> Option<([f64; 3], f64)> {
            self.0.position_clock_at_j2000_s(sat, t_j2000_s)
        }

        fn ephemeris_variance_m2(&self, _: GnssSatelliteId, _: f64, _: f64) -> f64 {
            90_001.0
        }
    }

    let (eph, inputs) = synthetic_spp_case(&[
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, -0.5, 0.866],
        [1.0, -0.5, -0.866],
    ]);
    let solution = solve(&HighVariance(eph), &inputs, false).expect("weighted fix");
    assert_eq!(solution.used_sats.len(), 4);
    assert!(solution.rejected_sats.is_empty());
    assert!(position_error_m(&solution, [6_378_137.0, 0.0, 0.0]) < super::SELECTION_STEP_TOL_M);
    for variance in solution.pseudorange_variances_m2 {
        assert!(variance.is_finite() && variance > 90_001.0);
    }
}

#[test]
fn generic_spp_accepts_full_rank_geometry_above_rtklib_gdop_limit() {
    // One satellite is overhead. The other three are at 76° elevation,
    // spaced by 120° in azimuth, so the four rows resolve position and clock.
    let (eph, inputs) = synthetic_spp_case(&[
        [1.0, 0.0, 0.0],
        [1.0, 0.25, 0.0],
        [1.0, -0.125, 0.216_506_350_946_109_65],
        [1.0, -0.125, -0.216_506_350_946_109_65],
    ]);
    let solution = solve(&eph, &inputs, false).expect("full-rank fix");
    assert_eq!(solution.used_sats.len(), 4);
    assert!(solution.rejected_sats.is_empty());
    assert!(solution.estpos_diagnostics.is_some());
    let gdop = solution.dop.as_ref().expect("finite DOP").gdop;
    assert!(gdop.is_finite() && gdop > 30.0);
    assert!(solution
        .position_covariance
        .ecef_m2
        .iter()
        .flatten()
        .all(|value| value.is_finite()));
}

/// The step that ends a solve is measured as RTKLIB `estpos` measures it, over the
/// GPS clock and the inter-system biases: a GPS+Galileo step of 3 m on the GPS clock
/// and 7 m on the Galileo clock is a 4 m step of the Galileo bias. Without a GPS
/// clock RTKLIB's GPS clock parameter is held, and each system's clock step is its
/// bias step.
#[test]
fn step_norm_is_rtklib_estpos_norm_over_clock_and_inter_system_biases() {
    let gps_galileo = [GnssSystem::Gps, GnssSystem::Galileo];
    let dx = [1.0, 2.0, 2.0, 3.0, 7.0];
    let norm = super::rtklib_step_norm(&dx, &[(3, &gps_galileo)]);
    assert_eq!(
        norm.to_bits(),
        (1.0_f64 + 4.0 + 4.0 + 9.0 + 16.0).sqrt().to_bits()
    );
    let absolute = dx.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!(norm < absolute);

    let glonass_galileo = [GnssSystem::Glonass, GnssSystem::Galileo];
    let norm = super::rtklib_step_norm(&[0.0, 0.0, 0.0, 3.0, 7.0], &[(3, &glonass_galileo)]);
    assert_eq!(norm.to_bits(), (9.0_f64 + 49.0).sqrt().to_bits());

    // Two static epochs, each measured against its own GPS clock.
    let norm = super::rtklib_step_norm(
        &[0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 5.0],
        &[(3, &gps_galileo), (5, &gps_galileo)],
    );
    assert_eq!(norm.to_bits(), (1.0_f64 + 0.0 + 4.0 + 9.0).sqrt().to_bits());
}

/// A GPS+Galileo epoch with a 30 km inter-system bias settles from a start that
/// takes no bias, and the solution recovers the bias and the receiver.
#[test]
fn gps_galileo_solve_settles_with_an_inter_system_bias() {
    let deg = std::f64::consts::PI / 180.0;
    let directions = [
        direction_el_az(70.0 * deg, 0.0),
        direction_el_az(50.0 * deg, 90.0 * deg),
        direction_el_az(50.0 * deg, 180.0 * deg),
        direction_el_az(50.0 * deg, 270.0 * deg),
        direction_el_az(60.0 * deg, 45.0 * deg),
        direction_el_az(40.0 * deg, 225.0 * deg),
        direction_el_az(35.0 * deg, 315.0 * deg),
    ];
    let (gps_eph, mut inputs) = synthetic_spp_case(&directions);
    // The last three satellites become Galileo, their pseudoranges 30 km longer.
    let bias_m = 30_000.0;
    let mut positions = Vec::new();
    for (index, (sat, position)) in gps_eph.positions.iter().enumerate() {
        let id = if index >= 4 {
            GnssSatelliteId::new(GnssSystem::Galileo, sat.prn).expect("valid id")
        } else {
            *sat
        };
        positions.push((id, *position));
        if index >= 4 {
            inputs.observations[index].satellite_id = id;
            inputs.observations[index].pseudorange_m += bias_m;
        }
    }
    let eph = SyntheticEphemeris { positions };
    let solution = solve(&eph, &inputs, false).expect("GPS+Galileo solve");
    assert_eq!(solution.metadata.status, Status::SelectionSettled);
    assert!(solution.metadata.converged);
    assert_eq!(
        solution.metadata.systems,
        vec![GnssSystem::Gps, GnssSystem::Galileo]
    );
    let isb_m = (solution.system_clocks_s[1].1 - solution.system_clocks_s[0].1) * C_M_S;
    assert!((isb_m - bias_m).abs() < 1.0e-3, "bias {isb_m} m");
    assert!(position_error_m(&solution, [6_378_137.0, 0.0, 0.0]) < 1.0e-3);
}

/// The synthetic GPS case with its last three satellites turned into QZSS satellites,
/// their pseudoranges `qzss_offset_m` longer, and the inputs solving QZSS on
/// `qzss_clock`.
fn gps_qzss_case(
    qzss_offset_m: f64,
    qzss_clock: super::QzssClock,
) -> (SyntheticEphemeris, SolveInputs) {
    let deg = std::f64::consts::PI / 180.0;
    let directions = [
        direction_el_az(70.0 * deg, 0.0),
        direction_el_az(50.0 * deg, 90.0 * deg),
        direction_el_az(50.0 * deg, 180.0 * deg),
        direction_el_az(50.0 * deg, 270.0 * deg),
        direction_el_az(60.0 * deg, 45.0 * deg),
        direction_el_az(40.0 * deg, 225.0 * deg),
        direction_el_az(35.0 * deg, 315.0 * deg),
    ];
    let (gps_eph, mut inputs) = synthetic_spp_case(&directions);
    let mut positions = Vec::new();
    for (index, (sat, position)) in gps_eph.positions.iter().enumerate() {
        let id = if index >= 4 {
            GnssSatelliteId::new(GnssSystem::Qzss, sat.prn).expect("valid id")
        } else {
            *sat
        };
        positions.push((id, *position));
        if index >= 4 {
            inputs.observations[index].satellite_id = id;
            inputs.observations[index].pseudorange_m += qzss_offset_m;
        }
    }
    inputs.qzss_clock = qzss_clock;
    (SyntheticEphemeris { positions }, inputs)
}

/// QZSS system time is aligned with GPS time, so by default a QZSS pseudorange takes
/// the GPS receiver clock: a GPS and QZSS epoch solves one clock, and the QZSS
/// satellites count towards the GPS clock's redundancy.
#[test]
fn qzss_takes_the_gps_clock_by_default() {
    let (eph, inputs) = gps_qzss_case(0.0, super::QzssClock::default());
    assert_eq!(inputs.qzss_clock, super::QzssClock::Gps);
    let solution = solve(&eph, &inputs, false).expect("GPS+QZSS solve");
    assert_eq!(solution.metadata.status, Status::SelectionSettled);
    assert_eq!(solution.metadata.systems, vec![GnssSystem::Gps]);
    assert_eq!(solution.system_clocks_s.len(), 1);
    assert_eq!(solution.used_sats.len(), 7);
    assert_eq!(solution.metadata.redundancy, 3);
    assert!(position_error_m(&solution, [6_378_137.0, 0.0, 0.0]) < 1.0e-3);
    assert!((solution.rx_clock_s * C_M_S).abs() < 1.0e-3);
}

/// [`super::QzssClock::Separate`] solves QZSS on a clock of its own, as RTKLIB demo5
/// `pntpos` estimates a QZS-GPS offset with `QZSDT`: a 30 km QZSS offset is recovered
/// as the difference of the two clocks.
#[test]
fn qzss_separate_clock_recovers_a_qzss_offset() {
    let offset_m = 30_000.0;
    let (eph, inputs) = gps_qzss_case(offset_m, super::QzssClock::Separate);
    let solution = solve(&eph, &inputs, false).expect("GPS+QZSS solve");
    assert_eq!(solution.metadata.status, Status::SelectionSettled);
    assert_eq!(
        solution.metadata.systems,
        vec![GnssSystem::Gps, GnssSystem::Qzss]
    );
    assert_eq!(solution.metadata.redundancy, 2);
    let offset_solved_m = (solution.system_clocks_s[1].1 - solution.system_clocks_s[0].1) * C_M_S;
    assert!(
        (offset_solved_m - offset_m).abs() < 1.0e-3,
        "offset {offset_solved_m} m"
    );
    assert!(position_error_m(&solution, [6_378_137.0, 0.0, 0.0]) < 1.0e-3);
}

/// The synthetic receiver's inputs with one northern satellite just above the
/// elevation mask whose pseudorange is 500 m long. With it the solution moves
/// south, which takes it below the mask; without it the solution returns to the
/// receiver, where it is above the mask again.
fn oscillating_mask_case() -> (SyntheticEphemeris, SolveInputs, GnssSatelliteId) {
    let deg = std::f64::consts::PI / 180.0;
    let directions = [
        direction_el_az(70.0 * deg, 0.0),
        direction_el_az(50.0 * deg, 90.0 * deg),
        direction_el_az(50.0 * deg, 180.0 * deg),
        direction_el_az(50.0 * deg, 270.0 * deg),
        direction_el_az(80.0 * deg, 45.0 * deg),
        direction_el_az(super::ELEVATION_MASK_RAD + 1.0e-8, 0.0),
    ];
    let (eph, mut inputs) = synthetic_spp_case(&directions);
    let boundary = GnssSatelliteId::new(GnssSystem::Gps, 6).expect("valid id");
    let index = inputs
        .observations
        .iter()
        .position(|o| o.satellite_id == boundary)
        .expect("boundary satellite observed");
    inputs.observations[index].pseudorange_m += 500.0;
    (eph, inputs, boundary)
}

/// A satellite that each solve moves across the elevation mask keeps the selection
/// from settling: every pass is a new selection, and after `MAX_SELECTION_PASSES`
/// the solve fails, as RTKLIB `estpos` fails after `MAXITR` iterations.
#[test]
fn a_satellite_oscillating_across_the_mask_leaves_the_selection_unsettled() {
    let (eph, inputs, boundary) = oscillating_mask_case();
    let at_receiver = super::select_at(
        &eph,
        &crate::spp::Prepared::stated(&inputs),
        SppModelRecipe::reference(),
        None,
        [6_378_137.0, 0.0, 0.0],
        &|_| 0.0,
    )
    .expect("receiver selection");
    assert!(
        at_receiver.used.contains(&boundary),
        "above the mask at the receiver"
    );
    match solve(&eph, &inputs, false) {
        Err(SppError::SelectionUnsettled { passes }) => {
            assert_eq!(passes, super::MAX_SELECTION_PASSES)
        }
        other => panic!("expected an unsettled selection, got {other:?}"),
    }

    let options = crate::static_positioning::StaticSolveOptions::from_solve_inputs(&inputs, false);
    let epoch = crate::static_positioning::StaticEpoch::from_solve_inputs(inputs);
    match crate::static_positioning::solve_static(&eph, &[epoch.clone(), epoch], options) {
        Err(crate::static_positioning::StaticSolveError::SelectionUnsettled { passes }) => {
            assert_eq!(passes, super::MAX_SELECTION_PASSES)
        }
        other => panic!("expected an unsettled static selection, got {other:?}"),
    }
}

/// A pierce point one finite-difference probe inside the grid edge: the trust-region
/// solve's Jacobian probe moves the line of sight out of the grid, but no iterate
/// does. The pass ends at the last accepted iterate, the start, where the selection
/// is the same, so the next pass takes RTKLIB's step, which evaluates no probe, and
/// the solve settles with the satellite used. Ending the pass at the probe instead
/// dropped the satellite there, took it back at the solution, and lost it again at
/// the next probe, until the selection never settled.
#[test]
fn a_pierce_point_one_probe_inside_the_grid_edge_settles() {
    use crate::astro::math::least_squares::FD_REL_STEP_2POINT;
    use crate::sbas::{SbasIgp, SbasIonoGrid};
    let deg = std::f64::consts::PI / 180.0;
    // A receiver on the ellipsoid at 45 N 45 E, where the finite-difference steps of
    // all three coordinates are centimetres and move it across the ground.
    let (lat, lon) = (45.0 * deg, 45.0 * deg);
    let e2 = crate::constants::WGS84_E2;
    let a = crate::constants::WGS84_A_M;
    let n = a / (1.0 - e2 * libm::sin(lat) * libm::sin(lat)).sqrt();
    let receiver = [
        n * libm::cos(lat) * libm::cos(lon),
        n * libm::cos(lat) * libm::sin(lon),
        n * (1.0 - e2) * libm::sin(lat),
    ];
    let up = [
        libm::cos(lat) * libm::cos(lon),
        libm::cos(lat) * libm::sin(lon),
        libm::sin(lat),
    ];
    let east = [-libm::sin(lon), libm::cos(lon), 0.0];
    let north = [
        -libm::sin(lat) * libm::cos(lon),
        -libm::sin(lat) * libm::sin(lon),
        libm::cos(lat),
    ];
    let direction = |el: f64, az: f64| -> [f64; 3] {
        let (se, ce) = (libm::sin(el * deg), libm::cos(el * deg));
        let (sa, ca) = (libm::sin(az * deg), libm::cos(az * deg));
        [0, 1, 2].map(|i| se * up[i] + ce * (sa * east[i] + ca * north[i]))
    };
    let edge_sat = GnssSatelliteId::new(GnssSystem::Gps, 7).expect("valid id");
    // Six satellites pierce the shell between 40 N and 50 N east of 45 E; the edge
    // satellite, to the north-west, pierces it near 50 N 39 E.
    let case = |edge_el_deg: f64| {
        synthetic_spp_case_at(
            receiver,
            &[
                direction(70.0, 45.0),
                direction(50.0, 90.0),
                direction(50.0, 135.0),
                direction(80.0, 90.0),
                direction(60.0, 160.0),
                direction(40.0, 60.0),
                direction(edge_el_deg, 315.0),
            ],
        )
    };

    // The pierce-point latitude of the edge satellite, as the SBAS grid takes it, at
    // the receiver and at the southernmost forward-difference probe of the first
    // Jacobian. Each probe raises the receiver, which brings a pierce point towards
    // it.
    let pierce_lats_deg = |eph: &SyntheticEphemeris, inputs: &SolveInputs| -> (f64, f64) {
        let p_meas = inputs
            .observations
            .iter()
            .find(|o| o.satellite_id == edge_sat)
            .expect("observed")
            .pseudorange_m;
        let env = SatModelEnv {
            eph,
            t_rx_j2000_s: inputs.t_rx_j2000_s,
            receive_epoch: None,
            t_rx_second_of_day_s: inputs.t_rx_second_of_day_s,
            day_of_year: inputs.day_of_year,
            corrections: Corrections::NONE,
            met: ModelMet::Stated(inputs.met),
            troposphere_model: inputs.troposphere_model,
            glonass_channels: &inputs.glonass_channels,
            model: SppModelRecipe::reference(),
            pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
            placement_pseudoranges_m: None,
        };
        let pierce_lat_deg = |rx: [f64; 3]| -> f64 {
            let m = test_support::sat_model_for_test(
                &env,
                edge_sat,
                rx,
                0.0,
                p_meas,
                &KlobucharCoeffs {
                    alpha: [0.0; 4],
                    beta: [0.0; 4],
                },
            )
            .expect("modeled");
            let g = test_support::geodetic_from_ecef_m_for_test(rx[0], rx[1], rx[2]);
            let (lat_rad, _, _) =
                crate::sbas::store::rtklib_sbas_pierce_point(g, m.az_rad, m.el_rad)
                    .expect("pierces the shell");
            lat_rad / deg
        };
        let probed = (0..3)
            .map(|axis| {
                let mut rx = receiver;
                let h = FD_REL_STEP_2POINT * rx[axis].abs().max(1.0) * rx[axis].signum();
                rx[axis] += h;
                pierce_lat_deg(rx)
            })
            .fold(f64::INFINITY, f64::min);
        (pierce_lat_deg(receiver), probed)
    };

    // The edge satellite's cell is 50 N to 55 N, 35 E to 40 E. The cell south of it
    // has only its two 50 N corners, so a pierce point south of the 50 N row has no
    // delay there. Bisect the edge satellite's elevation until its pierce point at
    // the receiver is on or north of the row and one probe's is south of it.
    let (mut north_el_deg, mut south_el_deg) = (12.0, 30.0);
    let mut found = None;
    for _ in 0..80 {
        let el_deg = 0.5 * (north_el_deg + south_el_deg);
        let (eph, inputs) = case(el_deg);
        let (at_receiver, probed) = pierce_lats_deg(&eph, &inputs);
        if at_receiver < 50.0 {
            south_el_deg = el_deg;
        } else if probed >= 50.0 {
            north_el_deg = el_deg;
        } else {
            found = Some((eph, inputs));
            break;
        }
    }
    let (eph, mut inputs) = found.expect("an elevation puts the pierce point one probe inside");

    let mut corners = Vec::new();
    for lat_deg in [40.0, 45.0, 50.0] {
        for lon_deg in [45.0, 50.0, 55.0] {
            corners.push((lat_deg, lon_deg));
        }
    }
    corners.extend([(50.0, 35.0), (50.0, 40.0), (55.0, 35.0), (55.0, 40.0)]);
    let mut points = Vec::new();
    for (lat_deg, lon_deg) in corners {
        points.push(SbasIgp {
            lat_deg,
            lon_deg,
            vertical_delay_m: 0.0,
            give_variance_m2: Some(0.2994),
            t0_j2000_s: 0.0,
        });
    }
    inputs.corrections = Corrections::IONO;
    inputs.sbas_iono = Some(SbasIonoGrid::new(points, 0));

    let solution = solve(&eph, &inputs, false).expect("the solve settles");
    assert!(solution.used_sats.contains(&edge_sat), "{edge_sat} is used");
    assert!(solution.rejected_sats.is_empty());
    assert_eq!(solution.metadata.status, Status::SelectionSettled);
    assert!(position_error_m(&solution, receiver) < 1.0e-6);
}

#[test]
fn sbas_do229_variance_model_is_the_default_and_weights_spp() {
    use crate::sbas::{give_variance_m2_for_givei, SbasIgp, SbasIonoGrid, SbasIonoVarianceModel};

    let deg = std::f64::consts::PI / 180.0;
    let directions = [
        direction_el_az(70.0 * deg, 0.0),
        direction_el_az(50.0 * deg, 90.0 * deg),
        direction_el_az(50.0 * deg, 180.0 * deg),
        direction_el_az(50.0 * deg, 270.0 * deg),
        direction_el_az(80.0 * deg, 45.0 * deg),
        direction_el_az(55.0 * deg, 135.0 * deg),
    ];
    let (eph, mut do229_inputs) = synthetic_spp_case(&directions);
    let mut points = Vec::new();
    for lat in [-10.0, -5.0, 0.0, 5.0, 10.0] {
        for lon in [-10.0, -5.0, 0.0, 5.0, 10.0] {
            points.push(SbasIgp {
                lat_deg: lat,
                lon_deg: lon,
                vertical_delay_m: 1.5,
                give_variance_m2: give_variance_m2_for_givei(10),
                t0_j2000_s: do229_inputs.t_rx_j2000_s,
            });
        }
    }
    let grid = SbasIonoGrid::new(points, 0);
    do229_inputs.corrections = Corrections::IONO;
    do229_inputs.sbas_iono = Some(grid.clone());

    let mut rtklib_inputs = do229_inputs.clone();
    rtklib_inputs.sbas_iono =
        Some(grid.with_variance_model(SbasIonoVarianceModel::RtklibAgeScaled));

    let sol_rtklib = solve(&eph, &rtklib_inputs, false).expect("RTKLIB variance SBAS SPP");
    let sol_do229 = solve(&eph, &do229_inputs, false).expect("DO-229 SBAS SPP");

    // At t = t0, RtklibAgeScaled contributes 0.0 m^2 ionospheric variance whereas
    // Do229 adds F_pp^2 * 1.1974 m^2 per satellite, strictly increasing formal covariance.
    let trace = |cov: [[f64; 3]; 3]| cov[0][0] + cov[1][1] + cov[2][2];
    let tr_rtklib = trace(sol_rtklib.position_covariance.ecef_m2);
    let tr_do229 = trace(sol_do229.position_covariance.ecef_m2);
    assert!(
        tr_do229 > tr_rtklib * 1.1,
        "expected DO-229 variance to raise position covariance: do229={tr_do229}, rtklib={tr_rtklib}"
    );
}

#[test]
fn sbas_do229_missing_or_invalid_give_variance_rejects_satellite() {
    use crate::sbas::{give_variance_m2_for_givei, SbasIgp, SbasIonoGrid, SbasIonoVarianceModel};

    let deg = std::f64::consts::PI / 180.0;
    // Six high satellites pierce within [-5, 5] x [-5, 5] deg; G07 at 20 deg north
    // pierces near +7 deg latitude so its covering cell uses the lat = 10 deg row.
    let directions = [
        direction_el_az(70.0 * deg, 0.0),
        direction_el_az(50.0 * deg, 90.0 * deg),
        direction_el_az(50.0 * deg, 180.0 * deg),
        direction_el_az(50.0 * deg, 270.0 * deg),
        direction_el_az(80.0 * deg, 45.0 * deg),
        direction_el_az(55.0 * deg, 135.0 * deg),
        direction_el_az(20.0 * deg, 0.0),
    ];
    let (eph, base_inputs) = synthetic_spp_case(&directions);
    let northern = GnssSatelliteId::new(GnssSystem::Gps, 7).expect("G07");
    let expected_rejection = RejectedSat {
        satellite_id: northern,
        reason: RejectionReason::SbasIonoUncovered,
    };

    let t_rx = base_inputs.t_rx_j2000_s;
    let build_grid = |north_give_variance: Option<f64>, model: SbasIonoVarianceModel| {
        let mut points = Vec::new();
        for lat in [-5.0, 0.0, 5.0, 10.0] {
            for lon in [-5.0, 0.0, 5.0] {
                let give_variance_m2 = if lat == 10.0 {
                    north_give_variance
                } else {
                    give_variance_m2_for_givei(10)
                };
                points.push(SbasIgp {
                    lat_deg: lat,
                    lon_deg: lon,
                    vertical_delay_m: 1.5,
                    give_variance_m2,
                    t0_j2000_s: t_rx,
                });
            }
        }
        SbasIonoGrid::new(points, 0).with_variance_model(model)
    };

    // Under Do229, both missing (None) and negative GIVE variances must reject G07
    // through both the estpos path (solve) and the sat_model path (solve_trust_region / select_at),
    // rather than fabricating 0.0 m^2 variance.
    for invalid_give in [None, Some(-0.25)] {
        let mut inputs = base_inputs.clone();
        inputs.corrections = Corrections::IONO;
        inputs.sbas_iono = Some(build_grid(invalid_give, SbasIonoVarianceModel::Do229));

        let sol = solve(&eph, &inputs, false).expect("estpos solve with 6 valid satellites");
        assert!(!sol.used_sats.contains(&northern));
        assert_eq!(sol.rejected_sats, vec![expected_rejection]);

        let tr_sol = super::solve_trust_region(&eph, &inputs, false).expect("trust-region solve");
        assert!(!tr_sol.used_sats.contains(&northern));
        assert_eq!(tr_sol.rejected_sats, vec![expected_rejection]);

        let rx = [
            inputs.initial_guess[0],
            inputs.initial_guess[1],
            inputs.initial_guess[2],
        ];
        let sel = super::select_at(
            &eph,
            &crate::spp::Prepared::stated(&inputs),
            SppModelRecipe::reference(),
            None,
            rx,
            &|_| 0.0,
        )
        .expect("selection");
        assert!(!sel.used.contains(&northern));
        assert_eq!(sel.rejected, vec![expected_rejection]);
    }

    // Under RtklibAgeScaled, None GIVE variance keeps RTKLIB's 0.0 contribution
    // so G07 remains used.
    let mut rtklib_inputs = base_inputs;
    rtklib_inputs.corrections = Corrections::IONO;
    rtklib_inputs.sbas_iono = Some(build_grid(None, SbasIonoVarianceModel::RtklibAgeScaled));
    let rtklib_sol = solve(&eph, &rtklib_inputs, false).expect("RTKLIB variance solve");
    assert!(rtklib_sol.used_sats.contains(&northern));
    assert!(rtklib_sol.rejected_sats.is_empty());
}

// ---------------------------------------------------------------------------
// RAIM FDE and robust reweighting over a self-consistent set.
// ---------------------------------------------------------------------------

/// The eight GPS satellites of the L0 trace epoch the consistent scenario uses.
/// G08 carries a redundancy number of about 0.17 in this geometry: most of a
/// fault on it goes into the position and clock, and what reaches the
/// residuals is spread over the other seven.
const CONSISTENT_PRNS: [u8; 8] = [8, 10, 16, 18, 20, 21, 26, 27];

fn gps_sat(prn: u8) -> GnssSatelliteId {
    GnssSatelliteId::new(GnssSystem::Gps, prn).expect("valid GPS satellite")
}

/// The L0 trace epoch reduced to [`CONSISTENT_PRNS`], with no atmospheric
/// corrections, and its pseudoranges made self-consistent: each round subtracts
/// the post-fit residuals of the solve from the pseudoranges, and the rounds stop
/// when the largest residual no longer falls. Returns the consistent inputs and
/// their solution, which is the truth the faulted cases are measured against.
fn consistent_l0_scenario(eph: &crate::sp3::Sp3) -> (SolveInputs, super::ReceiverSolution) {
    let doc = read_fixture("spp_trace_L0_minimal.json");
    let mut inputs = solve_inputs(&load_inputs(&doc, "L0_minimal"));
    inputs.observations.retain(|ob| {
        ob.satellite_id.system == GnssSystem::Gps && CONSISTENT_PRNS.contains(&ob.satellite_id.prn)
    });
    assert_eq!(inputs.observations.len(), CONSISTENT_PRNS.len());

    let largest = |solution: &super::ReceiverSolution| {
        solution
            .residuals_m
            .iter()
            .fold(0.0_f64, |acc, residual| acc.max(residual.abs()))
    };
    let mut best = super::solve_trust_region(eph, &inputs, false).expect("L0 subset solves");
    let mut best_inputs = inputs.clone();
    for _ in 0..30 {
        assert_eq!(best.used_sats.len(), CONSISTENT_PRNS.len());
        let mut next = best_inputs.clone();
        for ob in &mut next.observations {
            let index = best
                .used_sats
                .iter()
                .position(|sat| *sat == ob.satellite_id)
                .expect("every satellite is used");
            ob.pseudorange_m -= best.residuals_m[index];
        }
        let solution =
            super::solve_trust_region(eph, &next, false).expect("consistent subset solves");
        if largest(&solution) >= largest(&best) {
            break;
        }
        best = solution;
        best_inputs = next;
    }
    // The consistent set fits to the solver's own step tolerance; a residual
    // left above a micrometre would mean the construction did not converge.
    assert!(
        largest(&best) < 1.0e-6,
        "largest residual {} m",
        largest(&best)
    );
    (best_inputs, best)
}

fn with_bias(inputs: &SolveInputs, satellite: GnssSatelliteId, bias_m: f64) -> SolveInputs {
    let mut faulted = inputs.clone();
    faulted
        .observations
        .iter_mut()
        .find(|ob| ob.satellite_id == satellite)
        .expect("faulted satellite is observed")
        .pseudorange_m += bias_m;
    faulted
}

fn without(inputs: &SolveInputs, satellite: GnssSatelliteId) -> SolveInputs {
    let mut subset = inputs.clone();
    subset
        .observations
        .retain(|ob| ob.satellite_id != satellite);
    subset
}

/// Distance bound, metres, between the solve of a consistent seven-satellite
/// subset and the consistent eight-satellite truth. Both solve the same
/// zero-residual system, so both stop within one final step of the same fixed
/// point; the step that ends a solve is below 1e-4 m and Gauss-Newton at zero
/// residual contracts it quadratically (by about the step over the 2e7 m
/// satellite range). What is left is f64 rounding of 6e6 m coordinates (about
/// 1e-9 m per operation) through the solve, far below this bound.
const CONSISTENT_RECOVERY_BOUND_M: f64 = 1.0e-6;

/// +5000 m on G08: the largest weighted residual of the faulted solve sits on a
/// healthy satellite, so removing it (the former rule) kept the fault and
/// ended unresolved. RTKLIB's leave-one-out rule removes G08 and recovers the
/// consistent position.
#[test]
fn fde_spp_excludes_a_low_redundancy_fault_the_largest_residual_hides() {
    use crate::quality::{fde_spp, raim_for_solution, FdeSppOptions, RaimOptions};

    let eph = sp3();
    let (clean, truth) = consistent_l0_scenario(&eph);
    let g08 = gps_sat(8);
    let faulted = with_bias(&clean, g08, 5_000.0);

    let flagged = super::solve_trust_region(&eph, &faulted, false).expect("faulted set solves");
    let detection = raim_for_solution(&flagged, &RaimOptions::default()).expect("raim");
    assert!(detection.fault_detected);
    assert_ne!(detection.worst_sat.as_deref(), Some("G08"));

    let result = fde_spp(&eph, &faulted, false, &FdeSppOptions::default())
        .expect("the fault on G08 is identified");
    assert_eq!(result.excluded, vec!["G08".to_string()]);
    assert_eq!(result.iterations, 1);
    assert!(!result.raim.fault_detected);
    assert!(result.raim.testable);
    assert_solution_bits_eq(
        &result.solution,
        &super::solve_trust_region(&eph, &without(&faulted, g08), false)
            .expect("solve without G08"),
    );
    let error_m = position_error_m(&result.solution, truth.position.as_array());
    assert!(
        error_m < CONSISTENT_RECOVERY_BOUND_M,
        "recovered position is {error_m} m from the consistent solution"
    );
}

/// A fault on each satellite of the consistent set, at three sizes, is
/// excluded and the consistent position recovered. Every satellite is
/// identifiable here: with eight satellites and four parameters, each
/// seven-satellite subset keeps three degrees of freedom, so a fault left in
/// any subset shows in its residuals while the subset without the faulted
/// satellite fits exactly.
#[test]
fn fde_spp_recovers_a_fault_on_every_satellite_of_the_consistent_set() {
    use crate::quality::{fde_spp, FdeSppOptions};

    let eph = sp3();
    let (clean, truth) = consistent_l0_scenario(&eph);
    for prn in CONSISTENT_PRNS {
        let satellite = gps_sat(prn);
        for bias_m in [5_000.0, 300.0, -300.0] {
            let faulted = with_bias(&clean, satellite, bias_m);
            let result = fde_spp(&eph, &faulted, false, &FdeSppOptions::default())
                .unwrap_or_else(|error| panic!("{satellite} {bias_m} m: {error:?}"));
            assert_eq!(
                result.excluded,
                vec![satellite.to_string()],
                "{satellite} {bias_m} m"
            );
            assert!(!result.raim.fault_detected, "{satellite} {bias_m} m");
            assert_solution_bits_eq(
                &result.solution,
                &super::solve_trust_region(&eph, &without(&faulted, satellite), false)
                    .expect("leave-one-out"),
            );
            let error_m = position_error_m(&result.solution, truth.position.as_array());
            assert!(
                error_m < CONSISTENT_RECOVERY_BOUND_M,
                "{satellite} {bias_m} m: {error_m} m from the consistent solution"
            );
        }
    }
}

/// A repeated robust state must include clocks and the IRLS weights, not only
/// position and selection. Shrinking revisits are allowed to continue.
#[test]
fn outer_cycle_detector_tells_a_cycle_from_a_damped_alternation() {
    let tol = 1.0e-4;
    let a = [0.0, 0.0, 0.0];
    let b = [3.0, 0.0, 0.0];
    let sample = |position_m, clock_m, selection, scale_m, weights| super::OuterCycleSample {
        position_m,
        clocks_m: vec![(super::OuterClockKey::System(GnssSystem::Gps), clock_m)],
        selection,
        scale_m,
        weights,
    };
    let mut cycle = super::OuterCycleDetector::new(sample(a, 4.0, 1u8, 2.0, vec![0.5]));
    assert!(!cycle.closes_cycle(sample(b, 4.0, 1, 2.0, vec![0.5]), 3.0, tol));
    // Back to `a` by a step as large as the one that led to `b`, but `a` is
    // the warm start, which no step led to.
    assert!(!cycle.closes_cycle(sample(a, 4.0, 1, 2.0, vec![0.5]), 3.0, tol));
    assert!(cycle.closes_cycle(sample(b, 4.0, 1, 2.0, vec![0.5]), 3.0, tol));

    let mut damped = super::OuterCycleDetector::new(sample(a, 4.0, 1u8, 2.0, vec![0.5]));
    let mut x = 0.0;
    let mut step = 1.0;
    let mut sign = 1.0;
    for _ in 0..200 {
        x += sign * step;
        assert!(!damped.closes_cycle(sample([x, 0.0, 0.0], 4.0, 1, 2.0, vec![0.5]), step, tol));
        step *= 0.9;
        sign = -sign;
    }

    let mut reselected = super::OuterCycleDetector::new(sample(a, 4.0, 1u8, 2.0, vec![0.5]));
    assert!(!reselected.closes_cycle(sample(b, 4.0, 1, 2.0, vec![0.5]), 3.0, tol));
    assert!(!reselected.closes_cycle(sample(a, 4.0, 2, 2.0, vec![0.5]), 3.0, tol));
    assert!(!reselected.closes_cycle(sample(b, 4.0, 2, 2.0, vec![0.5]), 3.0, tol));

    let mut changed_clock = super::OuterCycleDetector::new(sample(a, 4.0, 1u8, 2.0, vec![0.5]));
    assert!(!changed_clock.closes_cycle(sample(a, 5.0, 1, 2.0, vec![0.5]), 1.0, tol));
    assert!(!changed_clock.closes_cycle(sample(a, 4.0, 1, 2.0, vec![0.5]), 1.0, tol));
    assert!(!changed_clock.closes_cycle(sample(a, 4.0, 1, 2.0, vec![0.5]), 1.0, tol));

    let mut changed_weights = super::OuterCycleDetector::new(sample(a, 4.0, 1u8, 2.0, vec![0.5]));
    assert!(!changed_weights.closes_cycle(sample(a, 4.0, 1, 2.0, vec![0.6]), 1.0, tol));
    assert!(!changed_weights.closes_cycle(sample(a, 4.0, 1, 2.0, vec![0.7]), 1.0, tol));
    assert!(!changed_weights.closes_cycle(sample(a, 4.0, 1, 2.0, vec![0.8]), 1.0, tol));
}

#[test]
fn robust_settling_includes_receiver_clock_motion() {
    let position = [0.0, 0.0, 0.0];
    let clocks = |clock_m| vec![(super::OuterClockKey::System(GnssSystem::Gps), clock_m)];
    let tolerance_m = 1.0e-4;
    let step_m = super::outer_state_step_m(position, &clocks(10.0), position, &clocks(10.001));
    assert!(step_m > tolerance_m);
    assert!(!super::outer_state_settled(step_m, true, tolerance_m));
    assert!(!super::outer_state_settled(0.0, false, tolerance_m));
    assert!(super::outer_state_settled(0.0, true, tolerance_m));
}

/// Outer solves the default robust configuration runs, over every epoch of the
/// ESBC and WTZR 120-epoch arcs with either SPP seed (ionosphere and
/// troposphere corrected, from the header position), and for a static robust
/// solve over every fourth ESBC
/// epoch (the solve itself, without its leave-one-out influence re-solves).
/// Counts use the full-state position-and-clock settling criterion.
#[test]
fn robust_default_outer_solves_on_real_arcs() {
    use crate::ephemeris::BroadcastEphemeris;
    use crate::positioning::{spp_inputs_from_rinex_obs, RinexSppOptions};
    use crate::rinex::observations::ObservationFile;
    use crate::static_positioning::{
        solve_static_without_influence, StaticEpoch, StaticSolveOptions,
    };

    let nav = std::fs::read_to_string(fixture_path("nav/ESBC00DNK_R_20201770000_01D_MN.rnx"))
        .expect("read nav fixture");
    let mut store = BroadcastEphemeris::from_nav(&nav).expect("parse nav fixture");
    store.set_selection_policy(crate::ephemeris::BroadcastSelectionPolicy::RtklibNearestReference);
    let policy = SignalPolicy {
        codes: [(GnssSystem::Gps, vec!["C1C".to_string()])]
            .into_iter()
            .collect(),
    };
    let mut report = Vec::new();
    let mut static_result = None;
    for (label, obs_name) in [
        (
            "ESBC",
            "obs/ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx",
        ),
        (
            "WTZR",
            "obs/WTZR00DEU_R_20201770000_01D_30S_MO_120epoch.rnx",
        ),
    ] {
        let obs = ObservationFile::parse(
            &std::fs::read_to_string(fixture_path(obs_name)).expect("read obs fixture"),
        )
        .expect("parse obs fixture");
        let approx = obs
            .header()
            .approx_position_m
            .expect("approximate position");
        let options = RinexSppOptions::new(policy.clone())
            .with_corrections(Corrections::IONO_TROPO)
            .with_initial_guess([approx[0], approx[1], approx[2], 0.0])
            .with_troposphere_model(TroposphereModel::Rtklib);
        let epochs = spp_inputs_from_rinex_obs(&obs, &store, &options).expect("assemble");
        assert_eq!(epochs.len(), 120);
        for use_estpos in [false, true] {
            let mut histogram = std::collections::BTreeMap::new();
            for (index, epoch) in epochs.iter().enumerate() {
                let mut inputs = epoch.inputs.clone();
                inputs.robust = Some(RobustConfig::default());
                let solution = if use_estpos {
                    solve(&store, &inputs, false)
                } else {
                    super::solve_trust_region(&store, &inputs, false)
                }
                .expect("robust solve");
                let solves = solution.metadata.outer_iterations + 1;
                *histogram.entry(solves).or_insert(0usize) += 1;
                assert_eq!(
                    solution.metadata.status,
                    Status::SelectionSettled,
                    "{label} epoch {index}, estpos seed {use_estpos}"
                );
            }
            report.push(((label, use_estpos), histogram));
        }

        if label == "ESBC" {
            let static_epochs: Vec<StaticEpoch> = epochs
                .iter()
                .step_by(4)
                .map(|epoch| StaticEpoch::from_solve_inputs(epoch.inputs.clone()))
                .collect();
            let mut static_options =
                StaticSolveOptions::from_solve_inputs(&epochs[0].inputs, false);
            static_options.robust = Some(RobustConfig::default());
            let solution = solve_static_without_influence(&store, &static_epochs, static_options)
                .expect("robust static");
            eprintln!(
                "ESBC static robust ({} epochs): {} outer solves, status {:?}",
                static_epochs.len(),
                solution.metadata.outer_iterations + 1,
                solution.metadata.status
            );
            static_result = Some((
                static_epochs.len(),
                solution.metadata.status,
                solution.metadata.outer_iterations + 1,
            ));
        }
    }
    let (static_epoch_count, static_status, static_solves) =
        static_result.expect("ESBC static robust result");
    assert_eq!(static_epoch_count, 30);
    assert_eq!(static_status, Status::SelectionSettled);
    assert_eq!(static_solves, 7);
    type SolveCounts = [(usize, usize)];
    let pinned: [(&str, bool, &SolveCounts); 4] = [
        (
            "ESBC",
            false,
            &[(2, 21), (3, 80), (7, 2), (8, 1), (9, 1), (10, 15)],
        ),
        ("ESBC", true, &[(2, 21), (3, 80), (7, 2), (9, 2), (10, 15)]),
        (
            "WTZR",
            false,
            &[
                (2, 22),
                (3, 80),
                (9, 3),
                (10, 6),
                (11, 1),
                (12, 3),
                (13, 4),
                (14, 1),
            ],
        ),
        (
            "WTZR",
            true,
            &[
                (2, 23),
                (3, 79),
                (9, 2),
                (10, 7),
                (11, 1),
                (12, 2),
                (13, 4),
                (14, 2),
            ],
        ),
    ];
    for (((label, use_estpos), histogram), (pinned_label, pinned_estpos, pinned_histogram)) in
        report.iter().zip(pinned)
    {
        assert_eq!((*label, *use_estpos), (pinned_label, pinned_estpos));
        assert_eq!(
            histogram.iter().map(|(k, v)| (*k, *v)).collect::<Vec<_>>(),
            pinned_histogram,
            "{label}: outer solves per epoch, estpos seed {use_estpos}"
        );
        assert!(histogram
            .keys()
            .all(|&solves| solves < crate::spp::DEFAULT_ROBUST_MAX_OUTER));
    }
}

/// The default Huber budget runs the reweighting to its settled fixed point on
/// ordinary faults: +300 m on each satellite of the consistent set ends
/// `SelectionSettled`, bit-identical to a solve with an effectively unbounded
/// budget.
#[test]
fn robust_default_budget_settles_on_single_faults() {
    let eph = sp3();
    let (clean, _) = consistent_l0_scenario(&eph);
    for prn in CONSISTENT_PRNS {
        let satellite = gps_sat(prn);
        let mut inputs = with_bias(&clean, satellite, 300.0);
        inputs.robust = Some(RobustConfig::default());
        let default = solve(&eph, &inputs, false).expect("robust solve");
        eprintln!(
            "robust +300 m on {satellite}: {} outer solves, status {:?}",
            default.metadata.outer_iterations + 1,
            default.metadata.status
        );
        assert_eq!(
            default.metadata.status,
            Status::SelectionSettled,
            "{satellite}: the default budget must settle"
        );
        assert!(default.metadata.converged, "{satellite}");

        inputs.robust = Some(RobustConfig {
            max_outer: 10_000,
            ..RobustConfig::default()
        });
        let unbounded = solve(&eph, &inputs, false).expect("robust solve");
        assert_solution_bits_eq(&default, &unbounded);
    }
}

/// Every sampled ESBC fault checks the full broadcast fit, each carried
/// leave-one-out candidate, and the public exclusion result against demo5.
#[test]
fn fde_spp_matches_rtklib_raim_fde_on_faulted_epochs() {
    use crate::ephemeris::BroadcastEphemeris;
    use crate::positioning::{spp_inputs_from_rinex_obs, RinexSppOptions};
    use crate::quality::{
        chi2_isf, fde_spp, raim_for_solution, validate_receiver_solution, FdeError, FdeSppOptions,
        FdeUnresolvedReason, DEFAULT_FDE_MAX_EXCLUSION_RMS_M, FDE_MIN_CANDIDATE_SATELLITES,
    };
    use crate::rinex::observations::ObservationFile;

    let oracle = read_fixture("rtk/rtklib_spp_fde_oracle.json");
    assert_eq!(
        oracle["rtklib"].as_str(),
        Some("rtklibexplorer/RTKLIB demo5 75a2e56275485b21a67bd35bc94bbeb8936e1a74")
    );
    assert_eq!(
        oracle["arithmetic"].as_str(),
        Some("-ffp-contract=off -fno-fast-math; portable libm 0.2.16")
    );
    let sha256 = |bytes: &[u8]| {
        use sha2::{Digest, Sha256};
        format!("{:x}", Sha256::digest(bytes))
    };
    let nav_name = oracle["nav"].as_str().expect("nav");
    let nav = std::fs::read_to_string(fixture_path(nav_name)).expect("read nav fixture");
    assert_eq!(
        oracle["input_sha256"]["nav"].as_str(),
        Some(sha256(nav.as_bytes()).as_str())
    );
    let obs_name = oracle["obs"].as_str().expect("obs");
    let obs_text = std::fs::read_to_string(fixture_path(obs_name)).expect("read obs fixture");
    assert_eq!(
        oracle["input_sha256"]["obs"].as_str(),
        Some(sha256(obs_text.as_bytes()).as_str())
    );
    let mut store = BroadcastEphemeris::from_nav(&nav).expect("parse nav fixture");
    store.set_selection_policy(crate::ephemeris::BroadcastSelectionPolicy::RtklibNearestReference);
    let obs = ObservationFile::parse(&obs_text).expect("parse obs fixture");

    let run = &oracle["run"];
    assert_eq!(run["label"].as_str(), Some("esbc_iono_tropo"));
    assert_eq!(run["ionosphere"].as_bool(), Some(true));
    assert_eq!(run["troposphere"].as_bool(), Some(true));
    let stride = run["stride"].as_u64().expect("stride") as usize;
    let numbers = |key: &str| -> Vec<f64> {
        run[key]
            .as_array()
            .expect(key)
            .iter()
            .map(|bias| bias.as_f64().expect("bias"))
            .collect()
    };
    assert_eq!(numbers("biases_m"), vec![5000.0, 300.0, 30.0, 299_792.458]);
    assert_eq!(numbers("pair_biases_m"), vec![5000.0, 300.0, 30.0]);
    let cases_per_satellite = numbers("biases_m").len() + numbers("pair_biases_m").len();
    let guess = num3(&run["guess"]);
    let policy = SignalPolicy {
        codes: [(GnssSystem::Gps, vec!["C1C".to_string()])]
            .into_iter()
            .collect(),
    };
    let options = RinexSppOptions::new(policy)
        .with_corrections(Corrections::IONO_TROPO)
        .with_initial_guess([guess[0], guess[1], guess[2], 0.0])
        .with_troposphere_model(TroposphereModel::Rtklib);
    let epochs = spp_inputs_from_rinex_obs(&obs, &store, &options).expect("assemble");
    assert_eq!(epochs.len(), 120);
    let fde_options = FdeSppOptions::default();

    let rtklib_cases = run["cases"].as_array().expect("cases");
    // Choose close-runner-up coverage from the reference candidates alone:
    // the case with the smallest gap between its two best admissible RTKLIB
    // RMS values. Core output and fitted proximity thresholds do not select it.
    let reference_minimum_margin_case = rtklib_cases
        .iter()
        .enumerate()
        .filter_map(|(index, case)| {
            let mut admissible: Vec<_> = case["candidates"]
                .as_array()?
                .iter()
                .filter(|candidate| {
                    candidate["status"] == "solved"
                        && candidate["rms_m"]
                            .as_f64()
                            .is_some_and(|rms| rms <= DEFAULT_FDE_MAX_EXCLUSION_RMS_M)
                })
                .filter_map(|candidate| candidate["rms_m"].as_f64())
                .collect();
            admissible.sort_by(f64::total_cmp);
            let [best, runner_up, ..] = admissible[..] else {
                return None;
            };
            Some((index, runner_up - best))
        })
        .min_by(|left, right| left.1.total_cmp(&right.1))
        .expect("reference corpus has admissible candidate runner-ups");
    let closest_reference_case = &rtklib_cases[reference_minimum_margin_case.0];
    assert_eq!(closest_reference_case["mode"], "two_fault");
    assert_eq!(
        closest_reference_case["epoch"],
        serde_json::json!([2020, 6, 25, 0, 42, 0.0])
    );
    assert_eq!(
        closest_reference_case["faults"],
        serde_json::json!([
            {"sat": "G15", "bias_m": 30},
            {"sat": "G18", "bias_m": 30}
        ])
    );
    let satellites_in = |field: &Value| -> Vec<GnssSatelliteId> {
        field
            .as_array()
            .unwrap()
            .iter()
            .map(|id| parse_prn(id.as_str().unwrap()))
            .collect()
    };
    let mut consumed = 0;
    let mut compared_candidates = 0;
    let mut not_detected = 0;
    let mut full_failed = 0;
    let mut excluded_nothing = 0;
    let mut runner_up_cases = 0;
    let mut small_bias_cases = 0;
    let mut small_bias_runner_up_cases = 0;
    let mut two_fault_cases = 0;
    let mut one_ms_blunder_cases = 0;
    let mut cap_binding_cases = 0;
    let mut closest_reference_case_searched = false;
    for epoch in epochs.iter().step_by(stride) {
        let t = &epoch.epoch;
        let key = format!(
            "{}-{:02}-{:02}T{:02}:{:02}:{:010.7}",
            t.year, t.month, t.day, t.hour, t.minute, t.second
        );
        let clean = solve(&store, &epoch.inputs, false).expect("clean epoch solves");
        let epoch_cases: Vec<&Value> = rtklib_cases
            .iter()
            .filter(|case| {
                let e = case["epoch"].as_array().expect("epoch");
                e[0].as_i64() == Some(i64::from(t.year))
                    && e[1].as_i64() == Some(i64::from(t.month))
                    && e[2].as_i64() == Some(i64::from(t.day))
                    && e[3].as_i64() == Some(i64::from(t.hour))
                    && e[4].as_i64() == Some(i64::from(t.minute))
                    && e[5].as_f64() == Some(t.second)
            })
            .collect();
        assert_eq!(
            epoch_cases.len(),
            clean.used_sats.len() * cases_per_satellite,
            "{key}: one RTKLIB case per used satellite and fault"
        );
        for case in epoch_cases {
            let is_closest_reference_case =
                std::ptr::eq(case, &rtklib_cases[reference_minimum_margin_case.0]);
            consumed += 1;
            match case["mode"].as_str().expect("mode") {
                "small_bias" => small_bias_cases += 1,
                "two_fault" => two_fault_cases += 1,
                "one_millisecond_blunder" => one_ms_blunder_cases += 1,
                "single_fault" => {}
                mode => panic!("{key}: unknown FDE oracle mode {mode}"),
            }
            let mut faulted = epoch.inputs.clone();
            let mut context = key.clone();
            for fault in case["faults"].as_array().expect("faults") {
                let satellite = parse_prn(fault["sat"].as_str().expect("fault sat"));
                let bias_m = fault["bias_m"].as_f64().expect("fault bias");
                assert!(clean.used_sats.contains(&satellite), "{context}");
                faulted = with_bias(&faulted, satellite, bias_m);
                context.push_str(&format!(" {satellite} {bias_m:+} m"));
            }
            let placed = super::EstposEpoch::place(&store, &faulted).expect("place epoch");
            let mut full_seed = faulted.initial_guess[..3].try_into().unwrap();
            let full = placed.solve(&faulted, false, &mut full_seed);
            assert_eq!(
                full.is_ok(),
                case["full_estpos_stat"] == 1,
                "{context}: full fit"
            );
            let (full_valid, detected) = if let Ok(solution) = full {
                let expected_used = satellites_in(&case["full_used"]);
                let statistic =
                    u64::from_str_radix(case["full_chi_square_bits"].as_str().unwrap(), 16)
                        .expect("full statistic bits");
                let dof = expected_used.len() - 4;
                let detected = dof > 0
                    && f64::from_bits(statistic)
                        > chi2_isf(fde_options.fde.raim.p_fa, dof).unwrap();
                assert_eq!(solution.used_sats, expected_used, "{context}");
                assert_eq!(
                    solution.position.as_array().map(f64::to_bits),
                    num3(&case["full_position_m"]).map(f64::to_bits),
                    "{context}: full position"
                );
                let raim = raim_for_solution(&solution, &fde_options.fde.raim).unwrap();
                assert_eq!(raim.test_statistic.to_bits(), statistic, "{context}");
                assert_eq!(raim.fault_detected, detected, "{context}");
                (
                    validate_receiver_solution(&solution, fde_options.validation).is_ok(),
                    detected,
                )
            } else {
                full_failed += 1;
                assert_eq!(case["pntpos_stat"], case["stat"], "{context}");
                (false, false)
            };

            let mut candidate_seed = [0.0; 3];
            let mut admissible_rms = Vec::new();
            let mut cap_rejected = false;
            let candidates = case["candidates"].as_array().expect("candidates");
            let mut satellites: Vec<_> = faulted
                .observations
                .iter()
                .map(|observation| observation.satellite_id)
                .collect();
            satellites.sort_unstable();
            assert_eq!(candidates.len(), satellites.len(), "{context}");
            for (candidate, satellite) in candidates.iter().zip(satellites) {
                let prefix = format!("{context}: without {satellite}");
                assert_eq!(candidate["sat"], satellite.to_string().as_str(), "{prefix}");
                let reduced = without(&faulted, satellite);
                let fit = placed.solve(&reduced, false, &mut candidate_seed).ok();
                let status = candidate["status"].as_str().expect("candidate status");
                let Some(solution) = fit else {
                    assert_eq!(status, "failed", "{prefix}");
                    continue;
                };
                let used = solution.used_sats.len();
                assert_eq!(Some(used as u64), candidate["nvsat"].as_u64(), "{prefix}");
                assert_eq!(
                    solution.position.as_array().map(f64::to_bits),
                    num3(&candidate["position_m"]).map(f64::to_bits),
                    "{prefix}: carried position"
                );
                if used < FDE_MIN_CANDIDATE_SATELLITES {
                    assert_eq!(status, "too_few_satellites", "{prefix}");
                    continue;
                }
                assert_eq!(status, "solved", "{prefix}");
                let residuals = &solution.estpos_diagnostics.as_ref().unwrap().residuals_m;
                let sum = residuals.iter().map(|r| r * r).sum::<f64>();
                let rms = (sum / used as f64).sqrt();
                let expected_rms = candidate["rms_m"].as_f64().expect("candidate RMS");
                assert_eq!(
                    rms.to_bits(),
                    expected_rms.to_bits(),
                    "{prefix}: pre-update RMS"
                );
                compared_candidates += 1;
                if expected_rms <= DEFAULT_FDE_MAX_EXCLUSION_RMS_M {
                    assert!(
                        validate_receiver_solution(&solution, fde_options.validation).is_ok(),
                        "{prefix}: validation of a candidate within the RMS cap"
                    );
                    admissible_rms.push(expected_rms);
                } else {
                    cap_rejected = true;
                }
            }
            if cap_rejected && !admissible_rms.is_empty() {
                cap_binding_cases += 1;
            }
            admissible_rms.sort_by(f64::total_cmp);
            if let [best, runner_up, ..] = admissible_rms[..] {
                runner_up_cases += 1;
                if case["mode"] == "small_bias" {
                    small_bias_runner_up_cases += 1;
                }
                if is_closest_reference_case {
                    assert_eq!(
                        (runner_up - best).to_bits(),
                        reference_minimum_margin_case.1.to_bits()
                    );
                }
            }

            let result = fde_spp(&store, &faulted, false, &fde_options);
            if full_valid && !detected {
                not_detected += 1;
                let result = result.unwrap_or_else(|error| panic!("{context}: {error:?}"));
                assert!(result.excluded.is_empty(), "{context}");
                assert!(!result.raim.fault_detected, "{context}");
                assert_eq!(
                    result.solution.position.as_array().map(f64::to_bits),
                    num3(&case["full_position_m"]).map(f64::to_bits),
                    "{context}: accepted full position"
                );
                continue;
            }
            closest_reference_case_searched |= is_closest_reference_case;
            let Some(rtklib_excluded) = case["excluded"].as_str() else {
                excluded_nothing += 1;
                assert_eq!(case["stat"], 0, "{context}");
                match result {
                    Err(FdeError::FaultUnresolved(unresolved)) if full_valid => {
                        assert_eq!(
                            unresolved.reason,
                            FdeUnresolvedReason::NoAdmissibleExclusion,
                            "{context}"
                        );
                        assert!(unresolved.excluded.is_empty(), "{context}");
                    }
                    Err(FdeError::Solve(_)) if !full_valid => {}
                    other => panic!("{context}: RTKLIB excluded nothing, got {other:?}"),
                }
                continue;
            };
            assert_eq!(case["stat"], 1, "{context}");
            let (excluded, protected) = match result {
                Ok(result) => (result.excluded, result.solution),
                Err(FdeError::FaultUnresolved(unresolved)) => {
                    assert_eq!(
                        unresolved.reason,
                        FdeUnresolvedReason::ExclusionBudgetExhausted,
                        "{context}"
                    );
                    (unresolved.excluded, unresolved.solution)
                }
                Err(error) => panic!("{context}: {error:?}"),
            };
            assert_eq!(excluded, [rtklib_excluded], "{context}: exclusion");
            assert_eq!(
                protected.position.as_array().map(f64::to_bits),
                num3(&case["position_m"]).map(f64::to_bits),
                "{context}: protected position"
            );
            assert_eq!(
                protected.used_sats,
                satellites_in(&case["used"]),
                "{context}"
            );
        }
    }
    assert_eq!(consumed, rtklib_cases.len(), "every RTKLIB case consumed");
    eprintln!(
        "{consumed} faulted cases, {compared_candidates} exact candidate RMS comparisons, \
         {runner_up_cases} cases with admissible runner-ups, {not_detected} without detection, \
         {full_failed} failed full fits"
    );
    assert!(not_detected > 0, "quiet detection accepts the full fit");
    assert!(
        excluded_nothing > 0,
        "no candidate meets the cap for some paired faults"
    );
    assert!(
        full_failed > 0,
        "the 1 ms blunder reaches exclusion on a failed fit"
    );
    assert!(
        closest_reference_case_searched,
        "the closest runner-up reaches exclusion"
    );
    assert!(
        cap_binding_cases > 0,
        "the RMS cap rejects some solved candidates"
    );
    assert!(small_bias_cases > 0 && small_bias_runner_up_cases > 0);
    assert!(two_fault_cases > 0);
    assert!(one_ms_blunder_cases > 0);
}

/// Outward upper bound on the difference between a computed RMS and the exact
/// RMS of its residual inputs. `gamma_(2n+4)` bounds relative rounding in the
/// n products and additions, division, square root and the squared-result
/// comparison. For subnormal intermediates, use the mixed rounding model
/// `|fl(x)-x| <= u|x| + MIN_POSITIVE`: at most `2n+4` absolute errors, each
/// amplified by less than two; division by n cannot amplify, while squaring
/// the rounded square root adds a factor below two. Thus
/// `4*(2n+4)*MIN_POSITIVE` bounds the additive mean-square error. The final
/// additive RMS allowance is `sqrt(B/(1-gamma))`, evaluated outward. All
/// residual counts here are at most 64 and values are finite without overflow.
fn rms_rounding_bound_m(rms_m: f64, residual_count: usize) -> f64 {
    use super::interval_certificate::Interval;

    assert!(rms_m.is_finite() && rms_m >= 0.0);
    assert!((1..=64).contains(&residual_count));
    let unit_roundoff = Interval::point(f64::EPSILON).div(Interval::point(2.0));
    let operations = Interval::point((2 * residual_count + 4) as f64);
    let product = operations.mul(unit_roundoff);
    let gamma = product.div(Interval::point(1.0).sub(product));
    assert!(gamma.lower() >= 0.0 && gamma.upper() < 1.0);
    let relative_error = Interval::point(1.0)
        .add(gamma)
        .div(Interval::point(1.0).sub(gamma).sqrt())
        .sub(Interval::point(1.0));
    let relative_bound = Interval::point(rms_m).mul(relative_error).upper().max(0.0);
    let underflow_mean_bound = Interval::point(4.0)
        .mul(operations)
        .mul(Interval::point(f64::MIN_POSITIVE));
    let underflow_rms_bound = underflow_mean_bound
        .div(Interval::point(1.0).sub(gamma))
        .sqrt()
        .upper();
    Interval::point(relative_bound)
        .add(Interval::point(underflow_rms_bound))
        .upper()
}

fn interval_norm_upper(values: &[super::interval_certificate::Interval]) -> f64 {
    use super::interval_certificate::Interval;

    let squared_norm = values
        .iter()
        .copied()
        .fold(Interval::point(0.0), |sum, value| sum.add(value.square()));
    // The exact squared norm is nonnegative even when outward rounding of
    // the sum steps below zero.
    Interval::new(squared_norm.lower().max(0.0), squared_norm.upper())
        .sqrt()
        .upper()
}

#[test]
fn interval_norm_encloses_coincident_positions() {
    use super::interval_certificate::Interval;

    let position = Interval::point(6_000_000.0);
    let delta = position.sub(position);
    let upper = interval_norm_upper(&[delta; 3]);
    assert!((0.0..f64::MIN_POSITIVE.sqrt()).contains(&upper));
}

#[test]
fn rms_rounding_bound_encloses_high_precision_reference_values() {
    // These are upward-rounded 120-digit Decimal evaluations of
    // rms*((1+gamma)/sqrt(1-gamma)-1), with gamma=(2n+4)u/(1-(2n+4)u),
    // exact binary64 RMS inputs and u=2^-53. The underflow allowance is
    // separate and is covered by the final subnormal control below.
    let references = [
        (1.0e-9, 1, f64::from_bits(0x3af3_53cd_652b_b16e)),
        (1.0, 8, f64::from_bits(0x3cee_0000_0000_001e)),
        (1.0e8, 64, f64::from_bits(0x3ec2_70b0_1800_0079)),
    ];
    for (rms_m, residual_count, reference_upper_m) in references {
        assert!(
            rms_rounding_bound_m(rms_m, residual_count) >= reference_upper_m,
            "RMS allowance must enclose reference at n={residual_count}, rms={rms_m}"
        );
    }
    assert!(
        rms_rounding_bound_m(0.0, 1) >= f64::from_bits(0x1a70_0000_0000_0000),
        "the allowance must cover a nonzero residual whose square underflows"
    );
}

/// `RtklibPlacementClockEpoch` runs for every `EphemerisSource` evaluated under
/// `RangeRecipe::RtklibSatpossPseudorange` (SP3, broadcast, SSR, SBAS, and
/// tight-fusion observable sources), not only SP3. Pin that:
/// 1. Real multi-constellation broadcast SPP (`BroadcastEphemeris`) follows
///    split `timeadd` rounding bit for bit.
/// 2. Split `timeadd` rounding changes actual non-SP3 outputs (position and
///    clock bits on an equatorial SBAS broadcast record evaluated near `t0`,
///    and the scalar `j2000_seconds()` transmit epoch at a binary64 midpoint
///    as used by tight-fusion observable sources).
#[test]
fn rtklib_split_placement_epoch_applies_to_broadcast_spp() {
    use crate::astro::time::ExactEpoch;
    use crate::constants::C_M_S;
    use crate::ephemeris::BroadcastEphemeris;
    use crate::positioning::{spp_inputs_from_rinex_obs, RinexSppOptions};
    use crate::rinex::observations::ObservationFile;
    use crate::spp::{EphemerisSource, SppModelRecipe};

    let nav = std::fs::read_to_string(fixture_path("nav/ESBC00DNK_R_20201770000_01D_MN.rnx"))
        .expect("read ESBC broadcast nav");
    let store = BroadcastEphemeris::from_nav(&nav).expect("parse broadcast nav");
    let obs = ObservationFile::parse(
        &std::fs::read_to_string(fixture_path(
            "obs/ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx",
        ))
        .expect("read ESBC obs"),
    )
    .expect("parse ESBC obs");
    let policy = SignalPolicy {
        codes: [
            (GnssSystem::Gps, vec!["C1C".to_string()]),
            (GnssSystem::Galileo, vec!["C1C".to_string()]),
            (GnssSystem::Glonass, vec!["C1C".to_string()]),
            (GnssSystem::BeiDou, vec!["C2I".to_string()]),
        ]
        .into_iter()
        .collect(),
    };
    let options = RinexSppOptions::new(policy).with_corrections(Corrections::NONE);
    let assembled = spp_inputs_from_rinex_obs(&obs, &store, &options).expect("assemble ESBC");
    let rx = obs
        .header()
        .approx_position_m
        .expect("approx receiver ECEF");

    let inputs = &assembled[0].inputs;
    let selection_epoch = ExactEpoch::from_binary_j2000_seconds(inputs.t_rx_j2000_s)
        .expect("representable receive epoch");
    let env = SatModelEnv {
        eph: &store,
        t_rx_j2000_s: inputs.t_rx_j2000_s,
        receive_epoch: Some(selection_epoch.clone()),
        t_rx_second_of_day_s: inputs.t_rx_second_of_day_s,
        day_of_year: inputs.day_of_year,
        corrections: inputs.corrections,
        met: ModelMet::Stated(inputs.met),
        troposphere_model: crate::spp::TroposphereModel::SaastamoinenNiell,
        glonass_channels: &inputs.glonass_channels,
        model: SppModelRecipe::reference(),
        pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
        placement_pseudoranges_m: None,
    };

    let mut checked = 0usize;
    let mut moved_epochs = 0usize;
    for observation in &inputs.observations {
        let sat = observation.satellite_id;
        let p_meas_m = observation.pseudorange_m;
        let Some(model) =
            test_support::sat_model_for_test(&env, sat, rx, 0.0, p_meas_m, &inputs.klobuchar)
        else {
            continue;
        };

        let split_clk = super::RtklibPlacementClockEpoch::new(&selection_epoch, p_meas_m / C_M_S)
            .expect("split clock epoch");
        let dts_split = EphemerisSource::try_transmit_epoch_clock_at_epoch_query(
            &store,
            sat,
            &split_clk.query,
            &selection_epoch,
        )
        .expect("no refusal")
        .expect("broadcast clock")
        .value;
        let split_tx = split_clk
            .transmit_epoch(dts_split)
            .expect("split transmit epoch");
        let (pos_split, clk_split, gd_split) =
            EphemerisSource::try_position_clock_group_delay_selected_at_epoch_query(
                &store,
                sat,
                &split_tx,
                &selection_epoch,
            )
            .expect("no refusal")
            .expect("split broadcast state")
            .value;

        assert_eq!(
            model.sat_ecef_m.map(f64::to_bits),
            pos_split.map(f64::to_bits),
            "{sat}: broadcast SPP must use split-epoch placement"
        );
        assert_eq!(
            model.dt_sat_s.to_bits(),
            (clk_split - gd_split.unwrap_or(0.0)).to_bits(),
            "{sat}: broadcast clock (less TGD) must match split-epoch placement"
        );

        let exact_clk = selection_epoch
            .clone()
            .checked_sub_binary_seconds(p_meas_m / C_M_S)
            .expect("exact clock epoch");
        let dts_exact = EphemerisSource::try_transmit_epoch_clock_at_epoch_query(
            &store,
            sat,
            &exact_clk,
            &selection_epoch,
        )
        .expect("no refusal")
        .expect("broadcast clock")
        .value;
        let exact_tx = exact_clk
            .checked_sub_binary_seconds(dts_exact)
            .expect("exact transmit epoch");
        if split_tx != exact_tx {
            moved_epochs += 1;
        }
        checked += 1;
    }

    assert!(
        checked >= 20,
        "expected multi-constellation broadcast observations, got {checked}"
    );
    assert!(
        moved_epochs > 0,
        "split-epoch timeadd rounding must move broadcast transmit epochs"
    );

    // An equatorial SBAS broadcast record crossing z = 0 and af0 = 0 at t0:
    // near t0, |tk| ~ 0.127 s has binary64 ULP 2^-55 < 2^-53, so the split
    // timeadd rounding survives into tk and changes both the evaluated ECEF z
    // coordinate and the satellite clock relative to unrounded ExactEpochQuery
    // accumulation.
    let sbas_nav = concat!(
        "     3.04           N: GNSS NAV DATA    M: MIXED            RINEX VERSION / TYPE\n",
        "                                                            END OF HEADER\n",
        "S20 2020 06 25 00 01 36 0.000000000000e+00 1.000000000000e-11 3.456960000000e+05\n",
        "     4.063093080000e+04 1.200000000000e-03 1.000000000000e-07 0.000000000000e+00\n",
        "    -1.126480640000e+04-2.400000000000e-03 0.000000000000e+00 4.000000000000e+00\n",
        "     0.000000000000e+00 1.000000000000e-04 0.000000000000e+00 2.200000000000e+01\n",
    );
    let sbas_store = BroadcastEphemeris::from_nav(sbas_nav).expect("parse SBAS broadcast nav");
    let s20 = GnssSatelliteId::new(GnssSystem::Sbas, 20).expect("S20");
    let t0_j2000_s = 646_315_296.0_f64; // 2020-06-25 00:01:36 GPST
    let sbas_selection = ExactEpoch::from_binary_j2000_seconds(t0_j2000_s)
        .expect("representable SBAS receive epoch");
    let sbas_p_meas_m = 38_000_000.0_f64;
    let sbas_env = SatModelEnv {
        eph: &sbas_store,
        t_rx_j2000_s: t0_j2000_s,
        receive_epoch: Some(sbas_selection.clone()),
        t_rx_second_of_day_s: 96.0,
        day_of_year: 177.0,
        corrections: Corrections::NONE,
        met: ModelMet::Stated(inputs.met),
        troposphere_model: crate::spp::TroposphereModel::SaastamoinenNiell,
        glonass_channels: &inputs.glonass_channels,
        model: SppModelRecipe::reference(),
        pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
        placement_pseudoranges_m: None,
    };
    let sbas_model =
        test_support::sat_model_for_test(&sbas_env, s20, rx, 0.0, sbas_p_meas_m, &inputs.klobuchar)
            .expect("SBAS sat_model");

    let split_clk = super::RtklibPlacementClockEpoch::new(&sbas_selection, sbas_p_meas_m / C_M_S)
        .expect("SBAS split clock epoch");
    let dts_split = EphemerisSource::try_transmit_epoch_clock_at_epoch_query(
        &sbas_store,
        s20,
        &split_clk.query,
        &sbas_selection,
    )
    .expect("no refusal")
    .expect("SBAS split clock")
    .value;
    let split_tx = split_clk
        .transmit_epoch(dts_split)
        .expect("SBAS split transmit epoch");
    let (sbas_pos_split, sbas_clk_split, _) =
        EphemerisSource::try_position_clock_group_delay_selected_at_epoch_query(
            &sbas_store,
            s20,
            &split_tx,
            &sbas_selection,
        )
        .expect("no refusal")
        .expect("SBAS split state")
        .value;

    let exact_clk = sbas_selection
        .clone()
        .checked_sub_binary_seconds(sbas_p_meas_m / C_M_S)
        .expect("SBAS exact clock epoch");
    let dts_exact = EphemerisSource::try_transmit_epoch_clock_at_epoch_query(
        &sbas_store,
        s20,
        &exact_clk,
        &sbas_selection,
    )
    .expect("no refusal")
    .expect("SBAS exact clock")
    .value;
    let exact_tx = exact_clk
        .checked_sub_binary_seconds(dts_exact)
        .expect("SBAS exact transmit epoch");
    let (sbas_pos_exact, sbas_clk_exact, _) =
        EphemerisSource::try_position_clock_group_delay_selected_at_epoch_query(
            &sbas_store,
            s20,
            &exact_tx,
            &sbas_selection,
        )
        .expect("no refusal")
        .expect("SBAS exact state")
        .value;

    assert_eq!(
        sbas_model.sat_ecef_m.map(f64::to_bits),
        sbas_pos_split.map(f64::to_bits),
        "SBAS broadcast SPP must match split-epoch placement bit for bit"
    );
    assert_eq!(
        sbas_model.dt_sat_s.to_bits(),
        sbas_clk_split.to_bits(),
        "SBAS broadcast clock must match split-epoch placement bit for bit"
    );
    assert_ne!(
        sbas_pos_split[2].to_bits(),
        sbas_pos_exact[2].to_bits(),
        "split-epoch timeadd rounding changes SBAS broadcast ECEF z near the equatorial crossing"
    );
    assert_ne!(
        sbas_clk_split.to_bits(),
        sbas_clk_exact.to_bits(),
        "split-epoch timeadd rounding changes SBAS broadcast clock near af0 = 0"
    );
}

#[test]
fn estpos_rejects_overflowing_klobuchar_variance() {
    let deg = std::f64::consts::PI / 180.0;
    // Receiver at (lat=0, lon=0) near the Klobuchar morning terminator (x = -1.57
    // at t ≈ 32409.125 s with per = 72000 s): the eastern satellite pierces the
    // daytime side (|x| < 1.57, overflowing variance) while four western
    // satellites stay on the nighttime side with finite variances.
    let (eph, mut inputs) = synthetic_spp_case(&[
        direction_el_az(45.0 * deg, 90.0 * deg),
        direction_el_az(65.0 * deg, 210.0 * deg),
        direction_el_az(40.0 * deg, 245.0 * deg),
        direction_el_az(55.0 * deg, 285.0 * deg),
        direction_el_az(35.0 * deg, 325.0 * deg),
    ]);
    inputs.t_rx_j2000_s = 646_228_800.0 + 32_409.125;
    inputs.t_rx_second_of_day_s = 32_409.125;
    inputs.initial_guess[1] = 10.0;
    inputs.corrections = Corrections::IONO;
    inputs.klobuchar = KlobucharCoeffs {
        alpha: [1.0e155, 0.0, 0.0, 0.0],
        beta: [72_000.0, 0.0, 0.0, 0.0],
    };

    assert!(matches!(
        solve(&eph, &inputs, false),
        Err(SppError::Singular(
            crate::astro::math::least_squares::SolveError::SingularJacobian
        ))
    ));
}

#[test]
fn estpos_rejects_overflowing_ephemeris_variance_sum() {
    struct ExtremeVariance(SyntheticEphemeris);

    impl super::EphemerisSource for ExtremeVariance {
        fn position_clock_at_j2000_s(
            &self,
            sat: GnssSatelliteId,
            t_j2000_s: f64,
        ) -> Option<([f64; 3], f64)> {
            self.0.position_clock_at_j2000_s(sat, t_j2000_s)
        }

        fn ephemeris_variance_m2(&self, sat: GnssSatelliteId, _: f64, _: f64) -> f64 {
            if sat.prn == 1 {
                f64::MAX
            } else {
                0.0
            }
        }
    }

    let deg = std::f64::consts::PI / 180.0;
    let (eph, mut inputs) = synthetic_spp_case(&[
        direction_el_az(45.0 * deg, 90.0 * deg),
        direction_el_az(65.0 * deg, 210.0 * deg),
        direction_el_az(40.0 * deg, 245.0 * deg),
        direction_el_az(55.0 * deg, 285.0 * deg),
        direction_el_az(35.0 * deg, 325.0 * deg),
    ]);
    // At noon local time all pierce points are daytime; alpha = 1e153 keeps
    // iono_var finite (~1e306) so G02..G05 stay finite while G01 overflows
    // f64::MAX + iono_var.
    inputs.t_rx_j2000_s = 646_228_800.0 + 50_400.0;
    inputs.t_rx_second_of_day_s = 50_400.0;
    inputs.initial_guess[1] = 10.0;
    inputs.corrections = Corrections::IONO;
    inputs.klobuchar = KlobucharCoeffs {
        alpha: [1.0e153, 0.0, 0.0, 0.0],
        beta: [72_000.0, 0.0, 0.0, 0.0],
    };

    assert!(matches!(
        solve(&ExtremeVariance(eph), &inputs, false),
        Err(SppError::Singular(
            crate::astro::math::least_squares::SolveError::SingularJacobian
        ))
    ));
}

#[test]
fn estpos_rejects_non_finite_postfit_residual_after_final_update() {
    let deg = std::f64::consts::PI / 180.0;
    // G01 sits near zenith; G02..G05 sit in the western sky so they stay on the
    // nighttime side throughout.
    let (eph, mut inputs) = synthetic_spp_case(&[
        [1.0, 0.0, 0.0],
        direction_el_az(65.0 * deg, 210.0 * deg),
        direction_el_az(40.0 * deg, 245.0 * deg),
        direction_el_az(55.0 * deg, 285.0 * deg),
        direction_el_az(35.0 * deg, 325.0 * deg),
    ]);
    let receiver = [6_378_137.0, 0.0, 0.0];
    inputs.corrections = Corrections::IONO;
    inputs.klobuchar = KlobucharCoeffs {
        alpha: [0.0; 4],
        beta: [72_000.0, 0.0, 0.0, 0.0],
    };
    inputs.observations = super::test_support::estpos_consistent_observations_for_test(
        &eph,
        &inputs,
        receiver,
        &|_| 0.0,
    );
    // Start slightly west so the second-to-last iterate is west of the final
    // solved longitude and the final < 1e-4 m step moves east.
    inputs.initial_guess = [6_378_137.0, -50.0, 0.0, 0.0];

    let env = super::model_env(&eph, &inputs, SppModelRecipe::reference(), None);
    let (placed, _) = super::estpos_observations(&eph, &inputs, None, None).expect("place");
    let config = super::estpos::EstposConfig {
        inputs: &crate::spp::Prepared::stated(&inputs),
        gps_time_of_week_s: super::receive_gps_time_of_week_s(&env),
        sbas_epoch_s: inputs.t_rx_j2000_s,
        atmosphere: super::estpos::Atmosphere::Inputs(&env),
        native_placement: false,
        qzss_clock: inputs.qzss_clock,
        elevation_mask_rad: super::ELEVATION_MASK_RAD,
        code: inputs.pseudorange_code,
    };
    let mut seed = [
        inputs.initial_guess[0],
        inputs.initial_guess[1],
        inputs.initial_guess[2],
    ];
    let end = super::estpos::estimate(&placed, None, &config, &mut seed).expect("converge");
    assert!(end.iterations >= 2);

    // Find G01's subionospheric longitude at the pre-update state vs final x.
    // Re-evaluate the penultimate position by stepping backward from end.x using
    // the solved geometry: start from a slight displacement where one estpos
    // iteration is strictly below 1e-4 m (after iteration 0's media-free jump).
    // Even simpler: compute lambda_i at end.x and at the exact pre-update state
    // reached on iteration end.iterations - 1.
    let g01 = placed[0].satellite.expect("G01");
    let lambda_i = |pos: [f64; 3]| {
        let geo = crate::estimation::substrate::frames::rtklib_ecef2pos(pos);
        let (_, los) =
            crate::estimation::substrate::frames::rtklib_geodist(pos, g01.position_m).unwrap();
        let azel = crate::estimation::substrate::frames::rtklib_satazel(geo, los);
        let psi = 0.0137 / (azel[1] / std::f64::consts::PI + 0.11) - 0.022;
        let phi_i =
            (geo.lat_rad / std::f64::consts::PI + psi * libm::cos(azel[0])).clamp(-0.416, 0.416);
        geo.lon_rad / std::f64::consts::PI
            + psi * libm::sin(azel[0]) / libm::cos(phi_i * std::f64::consts::PI)
    };
    let final_lon = lambda_i([end.x[0], end.x[1], end.x[2]]);
    let t_boundary = 50_400.0 - 1.57 * 72_000.0 / (2.0 * std::f64::consts::PI);
    let tow_final = t_boundary - 43_200.0 * final_lon;
    // Choose a GPS second of day where the final solved position has |x| < 1.57
    // (daytime -> +inf delay under alpha = 1e305) while the pre-update iterate
    // stays at |x| >= 1.57 (nighttime -> finite delay).
    let mut crossing_sod = None;
    for k in -40..=40_i32 {
        let sod = tow_final + (k as f64) * 1.0e-10;
        let mut trial = inputs.clone();
        trial.t_rx_j2000_s = 646_228_800.0 + sod;
        trial.t_rx_second_of_day_s = sod;
        trial.klobuchar.alpha = [1.0e305, 0.0, 0.0, 0.0];
        let env = super::model_env(&eph, &trial, SppModelRecipe::reference(), None);
        let (placed_t, _) = super::estpos_observations(&eph, &trial, None, None).expect("place");
        let cfg = super::estpos::EstposConfig {
            inputs: &crate::spp::Prepared::stated(&trial),
            gps_time_of_week_s: super::receive_gps_time_of_week_s(&env),
            sbas_epoch_s: trial.t_rx_j2000_s,
            atmosphere: super::estpos::Atmosphere::Inputs(&env),
            native_placement: false,
            qzss_clock: trial.qzss_clock,
            elevation_mask_rad: super::ELEVATION_MASK_RAD,
            code: trial.pseudorange_code,
        };
        let mut seed_t = [
            trial.initial_guess[0],
            trial.initial_guess[1],
            trial.initial_guess[2],
        ];
        if let Ok(end_t) = super::estpos::estimate(&placed_t, None, &cfg, &mut seed_t) {
            let g01_sat = placed_t[0].satellite.unwrap();
            let pos = [end_t.x[0], end_t.x[1], end_t.x[2]];
            let geo = crate::estimation::substrate::frames::rtklib_ecef2pos(pos);
            let (_, los) =
                crate::estimation::substrate::frames::rtklib_geodist(pos, g01_sat.position_m)
                    .unwrap();
            let azel = crate::estimation::substrate::frames::rtklib_satazel(geo, los);
            let delay = crate::ionex::klobuchar_unchecked(
                &crate::ionex::KlobucharParams {
                    alpha: trial.klobuchar.alpha,
                    beta: trial.klobuchar.beta,
                },
                geo,
                azel[0],
                azel[1],
                cfg.gps_time_of_week_s,
                crate::constants::F_L1_HZ,
            );
            if !delay.is_finite() {
                crossing_sod = Some(sod);
                break;
            }
        }
    }
    let sod = crossing_sod.expect("found day/night crossing on the final update");
    inputs.t_rx_j2000_s = 646_228_800.0 + sod;
    inputs.t_rx_second_of_day_s = sod;
    inputs.klobuchar.alpha = [1.0e305, 0.0, 0.0, 0.0];

    assert!(matches!(
        solve(&eph, &inputs, false),
        Err(SppError::Singular(
            crate::astro::math::least_squares::SolveError::InvalidInput {
                field: "SPP residual",
                ..
            }
        ))
    ));
}

#[test]
fn estpos_rejects_overflowing_chi_square() {
    struct GroupDelayShifted<'a>(&'a SyntheticEphemeris, f64);

    impl super::EphemerisSource for GroupDelayShifted<'_> {
        fn position_clock_at_j2000_s(
            &self,
            sat: GnssSatelliteId,
            t_j2000_s: f64,
        ) -> Option<([f64; 3], f64)> {
            self.0.position_clock_at_j2000_s(sat, t_j2000_s)
        }

        fn single_frequency_group_delay_s(
            &self,
            sat: GnssSatelliteId,
            _t_j2000_s: f64,
        ) -> Option<f64> {
            match sat.prn {
                2 | 3 => Some(-self.1 / C_M_S),
                4 | 5 => Some(self.1 / C_M_S),
                _ => Some(0.0),
            }
        }
    }

    // Zenith plus four exact-symmetry 45-degree satellites: residuals
    // (0, +D, +D, -D, -D) cancel identically in H^T W v so iteration 0 takes a
    // zero step while chi_square overflows to infinity.
    let (eph, mut inputs) = synthetic_spp_case(&[
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 1.0],
        [1.0, 0.0, -1.0],
        [1.0, 1.0, 0.0],
        [1.0, -1.0, 0.0],
    ]);
    inputs.corrections = Corrections::NONE;
    inputs.initial_guess = [6_378_137.0, 0.0, 0.0, 0.0];

    // Confirm the same geometry converges cleanly for a finite chi-square
    // (delta = 1e100), then overflows chi_square at delta = 1e160.
    let finite = super::solve_without_limits(&GroupDelayShifted(&eph, 1.0e100), &inputs, false)
        .expect("finite chi_square converges");
    assert!(finite
        .estpos_diagnostics
        .as_ref()
        .unwrap()
        .chi_square
        .is_finite());

    let overflow = GroupDelayShifted(&eph, 1.0e160);
    assert!(matches!(
        solve(&overflow, &inputs, false),
        Err(SppError::Singular(
            crate::astro::math::least_squares::SolveError::SingularJacobian
        ))
    ));
}

#[test]
fn estpos_rejects_singular_troposphere_variance_below_horizon() {
    let deg = std::f64::consts::PI / 180.0;
    let singular_el = libm::asin(-0.1);
    let (eph, mut inputs) = synthetic_spp_case(&[
        direction_el_az(singular_el, 0.0),
        direction_el_az(70.0 * deg, 0.0),
        direction_el_az(45.0 * deg, 120.0 * deg),
        direction_el_az(45.0 * deg, 240.0 * deg),
        direction_el_az(60.0 * deg, 60.0 * deg),
    ]);
    inputs.corrections = Corrections {
        ionosphere: false,
        troposphere: true,
    };
    // Shift all pseudoranges by a pure clock offset so iteration 0 keeps the
    // exact receiver position and iteration 1 evaluates sin(el) + 0.1 == 0.0.
    for observation in &mut inputs.observations {
        observation.pseudorange_m += 100.0;
    }
    let (mut placed, _) = super::estpos_observations(&eph, &inputs, None, None).expect("place");
    // Ensure exact sin(azel[1]) + 0.1 == 0.0 at the receiver position.
    let receiver = [6_378_137.0, 0.0, 0.0];
    let g01 = placed[0].satellite.as_mut().unwrap();
    let range = 22_000_000.0_f64;
    let mut dy = (range * range - (0.1 * range) * (0.1 * range)).sqrt();
    let geo = crate::estimation::substrate::frames::rtklib_ecef2pos(receiver);
    for step in -4..=4_i32 {
        let candidate_dy = f64::from_bits((dy.to_bits() as i64 + step as i64) as u64);
        let pos = [receiver[0] - 0.1 * range, 0.0, candidate_dy];
        let (_, los) = crate::estimation::substrate::frames::rtklib_geodist(receiver, pos).unwrap();
        let azel = crate::estimation::substrate::frames::rtklib_satazel(geo, los);
        if libm::sin(azel[1]) + 0.1 == 0.0 {
            dy = candidate_dy;
            break;
        }
    }
    g01.position_m = [receiver[0] - 0.1 * range, 0.0, dy];
    let (_, los) =
        crate::estimation::substrate::frames::rtklib_geodist(receiver, g01.position_m).unwrap();
    let azel = crate::estimation::substrate::frames::rtklib_satazel(geo, los);
    assert_eq!(libm::sin(azel[1]) + 0.1, 0.0);
    g01.code_m = crate::estimation::substrate::frames::rtklib_geodist(receiver, g01.position_m)
        .unwrap()
        .0
        + 100.0;

    let env = super::model_env(&eph, &inputs, SppModelRecipe::reference(), None);
    let config = super::estpos::EstposConfig {
        inputs: &crate::spp::Prepared::stated(&inputs),
        gps_time_of_week_s: super::receive_gps_time_of_week_s(&env),
        sbas_epoch_s: inputs.t_rx_j2000_s,
        atmosphere: super::estpos::Atmosphere::Rtklib,
        native_placement: false,
        qzss_clock: inputs.qzss_clock,
        elevation_mask_rad: -0.5,
        code: inputs.pseudorange_code,
    };
    let mut seed = receiver;
    assert_eq!(
        super::estpos::estimate(&placed, None, &config, &mut seed).unwrap_err(),
        super::estpos::EstposError::Singular
    );
}

#[test]
fn estpos_state_covariance_rejects_overflow_and_preserves_cancelled_finite_entries() {
    let mut overflowing = [[0.0_f64; super::estpos::NX]; super::estpos::NX];
    overflowing[3][3] = 1.4e308;
    overflowing[3][5] = 0.2e308;
    overflowing[5][3] = 0.2e308;
    overflowing[5][5] = 0.5e308;
    let diag = super::EstposDiagnostics {
        used_sats: Vec::new(),
        residuals_m: Vec::new(),
        chi_square: 0.0,
        covariance: Box::new(overflowing),
    };
    assert!(diag
        .state_covariance(
            &[GnssSystem::Gps, GnssSystem::Galileo],
            super::QzssClock::Gps,
        )
        .is_none());

    // Opposite-sign intermediate overflows that cancel to a finite cross-system
    // covariance entry remain representable after power-of-two scaling.
    let mut cancelled = [[0.0_f64; super::estpos::NX]; super::estpos::NX];
    cancelled[3][3] = 1.0e308;
    cancelled[4][3] = 1.0e308;
    cancelled[3][4] = 1.0e308;
    cancelled[4][4] = -1.5e308;
    cancelled[3][5] = -1.0e308;
    cancelled[5][3] = -1.0e308;
    cancelled[5][5] = 1.5e308;
    cancelled[4][5] = -1.0e308;
    cancelled[5][4] = -1.0e308;
    let diag = super::EstposDiagnostics {
        used_sats: Vec::new(),
        residuals_m: Vec::new(),
        chi_square: 0.0,
        covariance: Box::new(cancelled),
    };
    let cov = diag
        .state_covariance(
            &[GnssSystem::Glonass, GnssSystem::Galileo],
            super::QzssClock::Gps,
        )
        .expect("cancelled cross-system covariance entry stays finite");
    assert!(cov.iter().flatten().all(|v| v.is_finite()));
    assert_eq!(cov[3][3], 1.5e308);
    assert_eq!(cov[4][4], 0.5e308);
    assert_eq!(cov[3][4], 0.0);
    assert_eq!(cov[4][3], 0.0);
}

#[test]
fn beidou_ionosphere_free_b1i_b3i_removes_broadcast_delay() {
    use crate::constants::{F_B1I_HZ, F_B3I_HZ};
    use crate::positioning::{spp_inputs_from_rinex_obs, RinexSppOptions};
    use crate::rinex::observations::ObservationFile;
    use crate::spp::{EphemerisSource, PseudorangeCode};
    use num_rational::BigRational;
    use num_traits::ToPrimitive;

    let store = BroadcastStore::from_nav(
        &std::fs::read_to_string(fixture_path("nav/ESBC00DNK_R_20201770000_01D_MN.rnx")).unwrap(),
    )
    .unwrap();
    let obs = ObservationFile::parse(
        &std::fs::read_to_string(fixture_path(
            "obs/ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx",
        ))
        .unwrap(),
    )
    .unwrap();
    let options = RinexSppOptions::default_for(&obs).unwrap();
    let epochs = spp_inputs_from_rinex_obs(&obs, &store, &options).unwrap();
    let mut checked = 0;
    let second_policy = SignalPolicy {
        codes: [(GnssSystem::BeiDou, vec!["C6I".to_owned()])]
            .into_iter()
            .collect(),
    };
    for epoch in epochs {
        let mut inputs = epoch.inputs;
        inputs.pseudorange_code = PseudorangeCode::IonosphereFree;
        let second: std::collections::BTreeMap<_, _> =
            pseudoranges(&obs, &obs.epochs()[epoch.epoch_index], &second_policy)
                .unwrap()
                .into_iter()
                .collect();
        inputs.observations.retain_mut(|observation| {
            let Some(&p3) = second.get(&observation.satellite_id) else {
                return false;
            };
            observation.pseudorange_m = crate::combinations::ionosphere_free(
                observation.pseudorange_m,
                p3,
                F_B1I_HZ,
                F_B3I_HZ,
            )
            .unwrap();
            true
        });
        let (placed, time) = super::estpos_observations(&store, &inputs, None, None).unwrap();
        for row in placed {
            if row.id.system != GnssSystem::BeiDou {
                continue;
            }
            let Ok(state) = row.satellite else { continue };
            let p = inputs
                .observations
                .iter()
                .find(|o| o.satellite_id == row.id)
                .unwrap()
                .pseudorange_m;
            let broadcast = store
                .rtklib_placed_satellite(row.id, time.unwrap(), p)
                .unwrap();
            if broadcast.code_delay_m == 0.0 {
                continue;
            }
            // B3I is the broadcast clock datum. The B1I coefficient is
            // f1²/(f1²-f3²). Compute the exact rational code and compare it
            // within four ulps: the relative error of the small correction
            // is below 16u (u = 2^-53), and |delay| < 100 m << |P|.
            let f1 = BigRational::from_float(F_B1I_HZ).unwrap();
            let f3 = BigRational::from_float(F_B3I_HZ).unwrap();
            let ratio = &f1 * &f1 / (&f1 * &f1 - &f3 * &f3);
            assert!(broadcast.code_delay_m.abs() < 100.0 && p > 1.0e7);
            let expected = BigRational::from_float(p).unwrap()
                - ratio * BigRational::from_float(broadcast.code_delay_m).unwrap();
            assert!(ulp_distance(state.code_m, expected.to_f64().unwrap()) <= 4);
            checked += 1;
        }
    }
    assert!(checked > 0);
}

#[test]
fn beidou_two_frequency_position_effect_on_esbc() {
    use crate::constants::{F_B1I_HZ, F_B3I_HZ, F_L1_HZ, F_L2_HZ};
    use crate::positioning::{spp_inputs_from_rinex_obs, RinexSppOptions};
    use crate::rinex::observations::ObservationFile;
    use crate::rinex_nav::BeidouSppSignal;
    use crate::spp::PseudorangeCode;

    let nav =
        std::fs::read_to_string(fixture_path("nav/ESBC00DNK_R_20201770000_01D_MN.rnx")).unwrap();
    let mut corrected = BroadcastStore::from_nav(&nav).unwrap();
    let mut uncorrected = BroadcastStore::from_nav(&nav).unwrap();
    uncorrected
        .set_beidou_spp_signals(BeidouSppSignal::B3i, BeidouSppSignal::B1c)
        .unwrap();
    let obs = ObservationFile::parse(
        &std::fs::read_to_string(fixture_path(
            "obs/ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx",
        ))
        .unwrap(),
    )
    .unwrap();
    let first = SignalPolicy {
        codes: [
            (GnssSystem::Gps, vec!["C1C".to_owned()]),
            (GnssSystem::BeiDou, vec!["C2I".to_owned()]),
        ]
        .into_iter()
        .collect(),
    };
    let options = RinexSppOptions::new(first).with_corrections(Corrections {
        ionosphere: false,
        troposphere: true,
    });
    let epochs = spp_inputs_from_rinex_obs(&obs, &corrected, &options).unwrap();
    for (signal, code, carrier) in [
        (BeidouSppSignal::B3i, "C6I", F_B3I_HZ),
        (
            BeidouSppSignal::B2i,
            "C7I",
            BeidouSppSignal::B2i.frequency_hz(),
        ),
    ] {
        corrected
            .set_beidou_spp_signals(BeidouSppSignal::B1i, signal)
            .unwrap();
        let second = SignalPolicy {
            codes: [
                (GnssSystem::Gps, vec!["C2W".to_owned()]),
                (GnssSystem::BeiDou, vec![code.to_owned()]),
            ]
            .into_iter()
            .collect(),
        };
        let mut sum_sq = 0.0;
        let mut max_shift = 0.0_f64;
        let mut count = 0;
        for epoch in &epochs {
            let mut inputs = epoch.inputs.clone();
            inputs.pseudorange_code = PseudorangeCode::IonosphereFree;
            let p2: std::collections::BTreeMap<_, _> =
                pseudoranges(&obs, &obs.epochs()[epoch.epoch_index], &second)
                    .unwrap()
                    .into_iter()
                    .collect();
            inputs.observations.retain_mut(|observation| {
                let Some(&p2) = p2.get(&observation.satellite_id) else {
                    return false;
                };
                let (f1, f2) = if observation.satellite_id.system == GnssSystem::BeiDou {
                    (F_B1I_HZ, carrier)
                } else {
                    (F_L1_HZ, F_L2_HZ)
                };
                observation.pseudorange_m =
                    crate::combinations::ionosphere_free(observation.pseudorange_m, p2, f1, f2)
                        .unwrap();
                true
            });
            let (Ok(a), Ok(b)) = (
                solve(&corrected, &inputs, false),
                solve(&uncorrected, &inputs, false),
            ) else {
                continue;
            };
            if !a.metadata.systems.contains(&GnssSystem::BeiDou) {
                continue;
            }
            let delta =
                crate::astro::math::vec3::sub3(a.position.as_array(), b.position.as_array());
            let shift = crate::astro::math::vec3::norm3(delta);
            max_shift = max_shift.max(shift);
            sum_sq += shift * shift;
            count += 1;
        }
        assert!(count > 0 && max_shift > 0.1);
        println!(
            "ESBC {signal:?}: {count} epochs, RMS {:.6} m, maximum {max_shift:.6} m",
            (sum_sq / f64::from(count)).sqrt()
        );
    }
}

#[test]
fn beidou_codes_match_rtklib_prange_bits() {
    use crate::astro::time::RtklibEpoch;
    use crate::positioning::{spp_inputs_from_rinex_obs, RinexSppOptions};
    use crate::rinex::observations::ObservationFile;
    use crate::rinex_nav::{BeidouSppSignal, BroadcastGroupDelays};
    use crate::spp::EphemerisSource;
    use num_rational::BigRational;
    use num_traits::ToPrimitive;

    let fixture: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture_path("rtk/beidou_codes.json")).unwrap(),
    )
    .unwrap();
    let rows = fixture["codes"].as_array().unwrap();
    assert!(!rows.is_empty());
    let mut store = BroadcastStore::from_nav(
        &std::fs::read_to_string(fixture_path("nav/ESBC00DNK_R_20201770000_01D_MN.rnx")).unwrap(),
    )
    .unwrap();
    let obs = ObservationFile::parse(
        &std::fs::read_to_string(fixture_path(
            "obs/ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx",
        ))
        .unwrap(),
    )
    .unwrap();
    let epochs =
        spp_inputs_from_rinex_obs(&obs, &store, &RinexSppOptions::default_for(&obs).unwrap())
            .unwrap();
    store
        .set_beidou_spp_signals(BeidouSppSignal::B2i, BeidouSppSignal::B3i)
        .unwrap();
    let mut placed_count = 0;
    for row in rows {
        let read = |value: &Value| {
            f64::from_bits(u64::from_str_radix(value.as_str().unwrap(), 16).unwrap())
        };
        let value = |key: &str| read(&row[key]);
        let pair = |key: &str, index: usize| read(&row[key][index]);
        let delays = BroadcastGroupDelays::beidou(pair("tgd", 0), pair("tgd", 1));
        let (p1, p2) = (pair("p", 0), pair("p", 1));
        assert_eq!(
            (p1 - delays.beidou_code_delay_m(BeidouSppSignal::B1i)).to_bits(),
            value("b1").to_bits()
        );
        assert_eq!(
            delays
                .beidou_ionosphere_free_code_m(BeidouSppSignal::B1i, BeidouSppSignal::B2i, p1, p2)
                .unwrap()
                .to_bits(),
            value("if").to_bits()
        );
        for code in ["b1cp", "b1cd"] {
            assert_eq!(
                (p1 - delays.beidou_code_delay_m(BeidouSppSignal::B1c)).to_bits(),
                value(code).to_bits()
            );
        }
        for code in ["b1cp_if", "b1cd_if"] {
            assert_eq!(
                delays
                    .beidou_ionosphere_free_code_m(
                        BeidouSppSignal::B1c,
                        BeidouSppSignal::B2i,
                        p1,
                        p2
                    )
                    .unwrap()
                    .to_bits(),
                value(code).to_bits()
            );
        }
        // B2I and B3I do not occupy the first slot in demo5. The D1/D2
        // broadcast datum defines B2I's delay as TGD2 and B3I's as zero.
        let b2_exact_m = BigRational::from_float(pair("tgd", 1)).unwrap()
            * BigRational::from_float(C_M_S).unwrap();
        assert_eq!(
            delays.beidou_code_delay_m(BeidouSppSignal::B2i).to_bits(),
            b2_exact_m.to_f64().unwrap().to_bits()
        );
        assert_eq!(
            delays.beidou_code_delay_m(BeidouSppSignal::B3i).to_bits(),
            0.0_f64.to_bits()
        );
        let sat = row["sat"]
            .as_str()
            .unwrap()
            .parse::<GnssSatelliteId>()
            .unwrap();
        let epoch = epochs
            .iter()
            .find(|epoch| {
                epoch.inputs.observations.iter().any(|observation| {
                    observation.satellite_id == sat
                        && observation.pseudorange_m.to_bits() == p1.to_bits()
                })
            })
            .unwrap();
        let time = RtklibEpoch::new(
            epoch.inputs.t_rx_j2000_s as i64,
            epoch.inputs.t_rx_j2000_s.fract(),
        )
        .unwrap();
        if let Some(placed) = store.rtklib_placed_satellite(sat, time, p2) {
            assert_eq!(
                placed.carrier_hz.to_bits(),
                BeidouSppSignal::B2i.frequency_hz().to_bits()
            );
            assert_eq!(
                placed.code_delay_m.to_bits(),
                delays.beidou_code_delay_m(BeidouSppSignal::B2i).to_bits()
            );
            placed_count += 1;
        }
    }
    assert!(placed_count > 0);
}

#[test]
fn beidou_extreme_group_delays_and_wrapped_signals() {
    use crate::astro::time::{ExactEpoch, RtklibEpoch};
    use crate::rinex_nav::{BeidouSppSignal as Signal, BroadcastGroupDelays};
    use crate::spp::{EphemerisSource, PseudorangeCode};
    use std::sync::Arc;

    let delays = BroadcastGroupDelays::beidou(5e299, 5e299);
    assert_eq!(
        delays.beidou_ionosphere_free_delay_m(Signal::B1i, Signal::B2i),
        Some(5e299 * C_M_S)
    );
    assert_eq!(
        BroadcastGroupDelays::beidou(0.0, 0.0).beidou_ionosphere_free_code_m(
            Signal::B1i,
            Signal::B2i,
            1.5e308,
            1.5e308
        ),
        Some(1.5e308)
    );
    let nav = BroadcastStore::from_nav(
        &std::fs::read_to_string(fixture_path("nav/ESBC00DNK_R_20201770000_01D_MN.rnx")).unwrap(),
    )
    .unwrap();
    let original = nav
        .records()
        .iter()
        .find(|r| r.satellite_id.system == GnssSystem::BeiDou)
        .unwrap();
    let sat = original.satellite_id;
    let mut record = *original;
    record.group_delays = BroadcastGroupDelays::beidou(1e-8, 1e305);
    let mut store = BroadcastStore::new(vec![record]).unwrap();
    store
        .set_beidou_spp_signals(Signal::B1i, Signal::B2i)
        .unwrap();
    let t = crate::rinex_nav::toe_native_j2000_s(&record) + 14.0;
    let epoch = ExactEpoch::from_binary_j2000_seconds(t).unwrap();
    let rtklib_epoch = RtklibEpoch::from_epoch_query(&epoch).unwrap();
    assert!(store
        .rtklib_placed_satellite(sat, rtklib_epoch, 22e6)
        .is_some());
    let delay = store
        .beidou_spp_group_delay_s(sat, &epoch, PseudorangeCode::IonosphereFree, Some(1e-8))
        .unwrap();
    assert!(!(delay * C_M_S).is_finite());
    let base = [3_582_105.291, 532_589.731_3, 5_232_754.805_4];
    let observation = [crate::dgnss::CodeObservation::new(sat.to_string(), 22e6)];
    let inputs = SolveInputs {
        t_rx_j2000_s: t,
        pseudorange_code: PseudorangeCode::IonosphereFree,
        ..SolveInputs::default()
    };
    assert!(matches!(
        crate::dgnss::solve_position(&store, base, &observation, &observation, inputs, false),
        Err(crate::dgnss::DgnssError::InvalidInput { .. })
    ));

    record.group_delays = BroadcastGroupDelays::beidou(5e299, 0.0);
    let large = BroadcastStore::new(vec![record]).unwrap();
    let placed = large
        .rtklib_placed_satellite(sat, rtklib_epoch, 22e6)
        .unwrap();
    assert!(placed.code_delay_m.is_finite());
    assert!(!placed.beidou_if_code_delay_m.is_finite());

    record.group_delays = BroadcastGroupDelays::beidou(1e-8, -2e-8);
    let mut store = BroadcastStore::new(vec![record]).unwrap();
    store
        .set_beidou_spp_signals(Signal::B2i, Signal::B3i)
        .unwrap();
    let store = Arc::new(store);
    let state = crate::observables::ObservableEphemerisSource::try_observable_state_group_delay_selected_at_j2000_s(
        store.as_ref(), sat, t, t,
    ).unwrap();
    assert_eq!(state.value.1, Some(-2e-8));
    let default_store = BroadcastStore::new(vec![record]).unwrap();
    let original =
        crate::dgnss::pseudorange_corrections(&default_store, base, &observation, t).unwrap();
    let configured =
        crate::dgnss::pseudorange_corrections(store.as_ref(), base, &observation, t).unwrap();
    // With identical placement and clock, only c*(TGD1 - TGD2) changes.
    // Subtraction from the range and then from the code loses at most four
    // ulps of a 50 Mm code or geometric range across the two corrections.
    let delta = configured[&sat.to_string()] - original[&sat.to_string()];
    assert!((delta - C_M_S * 3e-8).abs() <= 4.0 * (50e6_f64.next_up() - 50e6));
    let declared = crate::scenario::DeclaredScenarioSource::new(
        store.as_ref(),
        crate::scenario::ScenarioExternalProduct {
            kind: crate::scenario::ScenarioExternalProductKind::Broadcast,
            product_id: "broadcast".into(),
            content_digest: "broadcast".into(),
        },
    );
    let sbas = Arc::new(crate::sbas::SbasCorrectionStore::new());
    let geo = GnssSatelliteId {
        system: GnssSystem::Sbas,
        prn: 120,
    };
    let ssr = Arc::new(crate::ssr::SsrCorrectionStore::new());
    let sbas_borrowed =
        crate::sbas::SbasCorrectedEphemeris::new(store.as_ref(), sbas.as_ref(), geo);
    let sbas_owned =
        crate::sbas::SbasCorrectedEphemerisOwned::new(store.clone(), sbas.clone(), geo);
    let ssr_default = crate::ssr::SsrCorrectedEphemeris::new(store.as_ref(), ssr.as_ref());
    let fallback = crate::ssr::SsrFallbackPolicy {
        on_missing_correction: crate::ssr::MissingCorrectionAction::FallBackToBroadcast,
        ..Default::default()
    };
    let ssr_borrowed = ssr_default.clone().with_fallback(fallback.clone());
    let ssr_owned = crate::ssr::SsrCorrectedEphemerisOwned::new(store.clone(), ssr.clone())
        .with_fallback(fallback);
    let sources: [&dyn EphemerisSource; 6] = [
        &declared,
        &sbas_borrowed,
        &sbas_owned,
        &ssr_default,
        &ssr_borrowed,
        &ssr_owned,
    ];
    for source in sources {
        assert_eq!(source.beidou_spp_carrier_hz(), Signal::B2i.frequency_hz());
        for code in [
            PseudorangeCode::SingleFrequency,
            PseudorangeCode::IonosphereFree,
        ] {
            assert_eq!(
                source.beidou_spp_group_delay_s(sat, &epoch, code, Some(1e-8)),
                store.beidou_spp_group_delay_s(sat, &epoch, code, Some(1e-8))
            );
        }
    }
    let observable_sources: [&dyn crate::observables::ObservableEphemerisSource; 4] =
        [&sbas_borrowed, &sbas_owned, &ssr_borrowed, &ssr_owned];
    for source in observable_sources {
        let corrections =
            crate::dgnss::pseudorange_corrections(source, base, &observation, t).unwrap();
        assert_eq!(
            corrections[&sat.to_string()].to_bits(),
            configured[&sat.to_string()].to_bits()
        );
    }
}

#[test]
fn esbc_dual_frequency_positions_with_raw_placement() {
    use crate::constants::{F_B1I_HZ, F_L1_HZ, F_L2_HZ};
    use crate::positioning::{spp_inputs_from_rinex_obs, RinexSppOptions};
    use crate::rinex::observations::ObservationFile;
    use crate::rinex_nav::BeidouSppSignal as Signal;
    use crate::spp::{solve_with_placement_pseudoranges, PseudorangeCode, SppPlacementOptions};
    use std::collections::BTreeMap;

    let fixture: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture_path("rtk/dual_frequency_positions.json")).unwrap(),
    )
    .unwrap();
    let nav =
        std::fs::read_to_string(fixture_path("nav/ESBC00DNK_R_20201770000_01D_MN.rnx")).unwrap();
    let mut store = BroadcastStore::from_nav(&nav).unwrap();
    store.set_selection_policy(crate::ephemeris::BroadcastSelectionPolicy::RtklibNearestReference);
    store
        .set_beidou_spp_signals(Signal::B1i, Signal::B2i)
        .unwrap();
    let mut bias_free = BroadcastStore::from_nav(&nav).unwrap();
    bias_free
        .set_selection_policy(crate::ephemeris::BroadcastSelectionPolicy::RtklibNearestReference);
    bias_free
        .set_beidou_spp_signals(Signal::B3i, Signal::B1c)
        .unwrap();
    let obs = ObservationFile::parse(
        &std::fs::read_to_string(fixture_path(
            "obs/ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx",
        ))
        .unwrap(),
    )
    .unwrap();
    let first = SignalPolicy {
        codes: [
            (GnssSystem::Gps, vec!["C1C".to_owned()]),
            (GnssSystem::Galileo, vec!["C1C".to_owned()]),
            (GnssSystem::BeiDou, vec!["C2I".to_owned()]),
        ]
        .into_iter()
        .collect(),
    };
    let second = SignalPolicy {
        codes: [
            (GnssSystem::Gps, vec!["C2W".to_owned()]),
            (GnssSystem::Galileo, vec!["C7Q".to_owned()]),
            (GnssSystem::BeiDou, vec!["C7I".to_owned()]),
        ]
        .into_iter()
        .collect(),
    };
    let options = RinexSppOptions::new(first.clone())
        .with_corrections(Corrections {
            ionosphere: false,
            troposphere: true,
        })
        .with_troposphere_model(TroposphereModel::Rtklib);
    let epochs = spp_inputs_from_rinex_obs(&obs, &store, &options).unwrap();
    let read =
        |value: &Value| f64::from_bits(u64::from_str_radix(value.as_str().unwrap(), 16).unwrap());
    let vector = |value: &Value| [read(&value[0]), read(&value[1]), read(&value[2])];
    let position_delta = |a: [f64; 3], b: [f64; 3]| {
        crate::astro::math::vec3::norm3(crate::astro::math::vec3::sub3(a, b))
    };
    #[derive(Default)]
    struct Comparison {
        epochs: usize,
        precombined_matches: usize,
        raw_matches: usize,
        max_difference_m: f64,
        max_placement_effect_m: f64,
        correction_sum_sq: f64,
        reference_correction_sum_sq: f64,
    }
    let mut counts = BTreeMap::<String, Comparison>::new();
    for case in fixture["cases"].as_array().unwrap() {
        let name = case["system"].as_str().unwrap();
        let epoch_index = case["epoch"].as_u64().unwrap() as usize;
        let epoch = &epochs[epoch_index];
        let mut inputs = epoch.inputs.clone();
        let t = inputs.t_rx_j2000_s;
        let receive_epoch = crate::astro::time::RtklibEpoch::new(t as i64, t.fract()).unwrap();
        let seed = vector(&fixture["seed_m"]);
        inputs.initial_guess = [seed[0], seed[1], seed[2], 0.0];
        inputs.pseudorange_code = PseudorangeCode::IonosphereFree;
        let first_codes: BTreeMap<_, _> =
            pseudoranges(&obs, &obs.epochs()[epoch.epoch_index], &first)
                .unwrap()
                .into_iter()
                .collect();
        let second_codes: BTreeMap<_, _> =
            pseudoranges(&obs, &obs.epochs()[epoch.epoch_index], &second)
                .unwrap()
                .into_iter()
                .collect();
        let mut placement = BTreeMap::new();
        let mut reference_codes = BTreeMap::new();
        let mut used = Vec::new();
        inputs.observations.clear();
        for row in case["observations"].as_array().unwrap() {
            let sat: GnssSatelliteId = row["sat"].as_str().unwrap().parse().unwrap();
            let p1 = read(&row["raw"][0]);
            let p2 = read(&row["raw"][1]);
            assert_eq!(first_codes[&sat].to_bits(), p1.to_bits());
            assert_eq!(second_codes[&sat].to_bits(), p2.to_bits());
            let (f1, f2) = match sat.system {
                GnssSystem::Gps => (F_L1_HZ, F_L2_HZ),
                GnssSystem::Galileo => (F_L1_HZ, crate::frequencies::F_E5B_HZ),
                GnssSystem::BeiDou => (F_B1I_HZ, Signal::B2i.frequency_hz()),
                _ => unreachable!(),
            };
            let ratio = f1 / f2;
            let gamma = ratio * ratio;
            let combined = (p2 - gamma * p1) / (1.0 - gamma);
            let code = read(&row["code"]);
            let corrected = if sat.system == GnssSystem::BeiDou {
                match store.beidou_ionosphere_free_code_at(sat, receive_epoch, p1, p2) {
                    Some(value) => value,
                    None => {
                        assert!(!row["used"].as_bool().unwrap());
                        code
                    }
                }
            } else {
                combined
            };
            assert_eq!(corrected.to_bits(), code.to_bits());
            placement.insert(sat, p1);
            reference_codes.insert(sat, corrected);
            inputs.observations.push(Observation {
                satellite_id: sat,
                pseudorange_m: combined,
            });
            if row["used"].as_bool().unwrap() {
                used.push(sat);
            }
        }
        let reference = vector(&case["position_m"]);
        let mut placement_options = SppPlacementOptions::new(&placement);
        let normal =
            solve_with_placement_pseudoranges(&store, &inputs, placement_options, false).unwrap();
        let old_placement = solve(&store, &inputs, false).unwrap();
        let no_delay =
            solve_with_placement_pseudoranges(&bias_free, &inputs, placement_options, false)
                .unwrap();
        let mut corrected_inputs = inputs.clone();
        for ob in &mut corrected_inputs.observations {
            ob.pseudorange_m = reference_codes[&ob.satellite_id];
        }
        placement_options.beidou_if_bias_corrected = true;
        let reference_code_solution =
            solve_with_placement_pseudoranges(&store, &corrected_inputs, placement_options, false)
                .unwrap();
        assert_eq!(
            reference_code_solution
                .position
                .as_array()
                .map(f64::to_bits),
            reference.map(f64::to_bits),
            "{name} epoch {epoch_index}"
        );
        assert_eq!(reference_code_solution.used_sats, used);
        if name != "gps-beidou" {
            assert_eq!(
                normal.position.as_array().map(f64::to_bits),
                reference.map(f64::to_bits),
                "{name} epoch {epoch_index}"
            );
        }
        let stats = counts.entry(name.to_owned()).or_default();
        stats.epochs += 1;
        stats.precombined_matches += usize::from(
            normal.position.as_array().map(f64::to_bits) == reference.map(f64::to_bits),
        );
        stats.raw_matches += usize::from(
            reference_code_solution
                .position
                .as_array()
                .map(f64::to_bits)
                == reference.map(f64::to_bits),
        );
        stats.max_difference_m = stats
            .max_difference_m
            .max(position_delta(normal.position.as_array(), reference));
        stats.max_placement_effect_m = stats.max_placement_effect_m.max(position_delta(
            old_placement.position.as_array(),
            normal.position.as_array(),
        ));
        let correction = position_delta(normal.position.as_array(), no_delay.position.as_array());
        stats.correction_sum_sq += correction * correction;
        if !case["no_delay_m"].is_null() {
            let no_delay_reference = vector(&case["no_delay_m"]);
            assert_eq!(
                no_delay.position.as_array().map(f64::to_bits),
                no_delay_reference.map(f64::to_bits)
            );
            let reference_correction = position_delta(reference, no_delay_reference);
            stats.reference_correction_sum_sq += reference_correction * reference_correction;
        }
        assert_eq!(normal.used_sats, used, "{name} epoch {epoch_index}");
    }
    assert_eq!(counts.len(), 3);
    for (name, stats) in counts {
        assert_eq!(stats.epochs, 120);
        println!("{name}: {} epochs, {} position bit matches, {} with reference code, max difference {:.12} m, placement effect {:.12} m, correction RMS {:.9} m, RTKLIB RMS {:.9} m",
            stats.epochs, stats.precombined_matches, stats.raw_matches, stats.max_difference_m, stats.max_placement_effect_m, (stats.correction_sum_sq/stats.epochs as f64).sqrt(), (stats.reference_correction_sum_sq/stats.epochs as f64).sqrt());
    }
}

#[test]
fn residual_rms_recovers_overflowing_and_underflowing_squares() {
    assert_eq!(super::residual_rms(&[]).to_bits(), 0.0_f64.to_bits());
    assert_eq!(
        super::residual_rms(&[0.0, -0.0]).to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        super::residual_rms(&[3.0, 4.0]).to_bits(),
        ((9.0_f64 + 16.0) / 2.0).sqrt().to_bits()
    );
    assert_eq!(
        super::residual_rms(&[1.0e200, 1.0e200]).to_bits(),
        1.0e200_f64.to_bits()
    );
    assert_eq!(
        super::residual_rms(&[1.0e-200, 1.0e-200]).to_bits(),
        1.0e-200_f64.to_bits()
    );
    assert_eq!(
        super::residual_rms(&[f64::MAX, f64::MAX]).to_bits(),
        f64::MAX.to_bits()
    );
    assert_eq!(
        super::residual_rms(&[f64::MIN_POSITIVE, f64::MIN_POSITIVE]).to_bits(),
        f64::MIN_POSITIVE.to_bits()
    );
    let sub_sq = libm::scalbn(1.0, -537);
    assert_eq!(
        super::residual_rms(&[sub_sq, 0.0]).to_bits(),
        libm::scalbn(0.5_f64.sqrt(), -537).to_bits()
    );
    let sub_sq_15 = libm::scalbn(1.5, -537);
    assert_eq!(
        super::residual_rms(&[sub_sq_15, sub_sq_15]).to_bits(),
        sub_sq_15.to_bits()
    );
    assert!(super::residual_rms(&[f64::NAN]).is_nan());
    assert!(super::residual_rms(&[f64::INFINITY]).is_infinite());
}

#[test]
fn broadcast_fde_spp_matches_solve_with_consistent_and_default_second_of_day() {
    use crate::ephemeris::BroadcastEphemeris;
    use crate::positioning::{spp_inputs_from_rinex_obs, RinexSppOptions};
    use crate::quality::{fde_spp, FdeSppOptions};
    use crate::rinex::observations::ObservationFile;
    use crate::spp::{solve_with_placement_pseudoranges, SppPlacementOptions};

    let nav = std::fs::read_to_string(fixture_path("nav/ESBC00DNK_R_20201770000_01D_MN.rnx"))
        .expect("read nav fixture");
    let obs_text = std::fs::read_to_string(fixture_path(
        "obs/ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx",
    ))
    .expect("read obs fixture");
    let mut store = BroadcastEphemeris::from_nav(&nav).expect("parse nav fixture");
    store.set_selection_policy(crate::ephemeris::BroadcastSelectionPolicy::RtklibNearestReference);
    let obs = ObservationFile::parse(&obs_text).expect("parse obs fixture");
    let policy = SignalPolicy {
        codes: [(GnssSystem::Gps, vec!["C1C".to_string()])]
            .into_iter()
            .collect(),
    };
    let options = RinexSppOptions::new(policy)
        .with_corrections(Corrections::IONO_TROPO)
        .with_troposphere_model(TroposphereModel::Rtklib);
    let epochs = spp_inputs_from_rinex_obs(&obs, &store, &options).expect("assemble");
    // Epoch 84 is 2020-06-25 00:42:00 GPST (second of day = 2520.0 s, 42 minutes
    // past midnight so leaving `t_rx_second_of_day_s` at 0.0 would place
    // satellites thousands of kilometres away if placement read it).
    let base_inputs = &epochs[84].inputs;
    assert_eq!(base_inputs.t_rx_second_of_day_s, 2_520.0);
    let placement_map: std::collections::BTreeMap<_, _> = base_inputs
        .observations
        .iter()
        .map(|ob| (ob.satellite_id, ob.pseudorange_m))
        .collect();
    let shifted_placement_map: std::collections::BTreeMap<_, _> = base_inputs
        .observations
        .iter()
        .map(|ob| (ob.satellite_id, ob.pseudorange_m + 12.5))
        .collect();

    let fde_options = FdeSppOptions::default();
    for corrections in [Corrections::IONO_TROPO, Corrections::NONE] {
        for (label, sod) in [
            ("consistent", base_inputs.t_rx_second_of_day_s),
            ("default", 0.0),
        ] {
            let mut inputs = base_inputs.clone();
            inputs.corrections = corrections;
            inputs.t_rx_second_of_day_s = sod;

            let solved = solve(&store, &inputs, false)
                .unwrap_or_else(|err| panic!("solve {corrections:?} {label}: {err:?}"));
            let placed = solve_with_placement_pseudoranges(
                &store,
                &inputs,
                SppPlacementOptions::new(&placement_map),
                false,
            )
            .unwrap_or_else(|err| panic!("placed {corrections:?} {label}: {err:?}"));
            let fde = fde_spp(&store, &inputs, false, &fde_options)
                .unwrap_or_else(|err| panic!("fde_spp {corrections:?} {label}: {err:?}"));
            assert!(fde.excluded.is_empty(), "{corrections:?} {label}");
            assert_eq!(
                fde.solution.position.as_array().map(f64::to_bits),
                solved.position.as_array().map(f64::to_bits),
                "{corrections:?} {label} position"
            );
            assert_eq!(
                placed.position.as_array().map(f64::to_bits),
                solved.position.as_array().map(f64::to_bits),
                "{corrections:?} {label} placed position"
            );
            assert_eq!(
                fde.solution.rx_clock_s.to_bits(),
                solved.rx_clock_s.to_bits(),
                "{corrections:?} {label} rx_clock_s"
            );
            assert_eq!(
                placed.rx_clock_s.to_bits(),
                solved.rx_clock_s.to_bits(),
                "{corrections:?} {label} placed rx_clock_s"
            );
            assert_eq!(
                fde.solution.used_sats, solved.used_sats,
                "{corrections:?} {label} used_sats"
            );
            assert_eq!(
                fde.solution
                    .residuals_m
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                solved
                    .residuals_m
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                "{corrections:?} {label} residuals"
            );
            assert_eq!(
                fde.solution.residual_rms_m().to_bits(),
                solved.residual_rms_m().to_bits(),
                "{corrections:?} {label} residual_rms_m"
            );
        }
    }

    // With distinct raw placement codes and Corrections::NONE, leaving
    // `t_rx_second_of_day_s` at 0.0 must match consistent `t_rx_second_of_day_s`
    // bit for bit in `solve_with_placement_pseudoranges`.
    let mut placed_consistent_inputs = base_inputs.clone();
    placed_consistent_inputs.corrections = Corrections::NONE;
    let mut placed_default_inputs = placed_consistent_inputs.clone();
    placed_default_inputs.t_rx_second_of_day_s = 0.0;
    let placed_consistent = solve_with_placement_pseudoranges(
        &store,
        &placed_consistent_inputs,
        SppPlacementOptions::new(&shifted_placement_map),
        false,
    )
    .expect("shifted placement consistent");
    let placed_default = solve_with_placement_pseudoranges(
        &store,
        &placed_default_inputs,
        SppPlacementOptions::new(&shifted_placement_map),
        false,
    )
    .expect("shifted placement default");
    assert_eq!(
        placed_default.position.as_array().map(f64::to_bits),
        placed_consistent.position.as_array().map(f64::to_bits),
    );
    assert_eq!(
        placed_default.rx_clock_s.to_bits(),
        placed_consistent.rx_clock_s.to_bits(),
    );

    // Fractional-second GPST epoch: consistent `t_rx_second_of_day_s` keeps
    // RTKLIB's exact sub-second fraction in `solve`,
    // `solve_with_placement_pseudoranges`, and `fde_spp`, while leaving
    // `t_rx_second_of_day_s` at `0.0` places all three at `t_rx_j2000_s`.
    let edge_oracle = read_fixture("rtk/rtklib_spp_edge_cases.json");
    let frac_case = &edge_oracle["fractional_gps"][0];
    let mut frac_base = epochs[0].inputs.clone();
    frac_base.initial_guess = [
        edge_oracle["guess"][0].as_f64().unwrap(),
        edge_oracle["guess"][1].as_f64().unwrap(),
        edge_oracle["guess"][2].as_f64().unwrap(),
        0.0,
    ];
    frac_base.t_rx_j2000_s = crate::astro::time::j2000_seconds(2020, 6, 25, 0, 0, 30.1);
    frac_base.t_rx_second_of_day_s = crate::astro::time::second_of_day(0, 0, 30.1);
    frac_base.day_of_year = crate::astro::time::day_of_year(2020, 6, 25, 0, 0, 30.1);
    frac_base.observations = frac_case["observations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| Observation {
            satellite_id: row["id"].as_str().unwrap().parse().unwrap(),
            pseudorange_m: f64::from_bits(
                u64::from_str_radix(row["pseudorange_m_bits"].as_str().unwrap(), 16).unwrap(),
            ),
        })
        .collect();
    let frac_placement: std::collections::BTreeMap<_, _> = frac_base
        .observations
        .iter()
        .map(|ob| (ob.satellite_id, ob.pseudorange_m))
        .collect();
    let mut frac_fde_opts = FdeSppOptions::default();
    frac_fde_opts.fde.raim.p_fa = 1.0e-150;
    for (label, sod) in [
        ("consistent_frac", frac_base.t_rx_second_of_day_s),
        ("default_frac", 0.0),
    ] {
        let mut inputs = frac_base.clone();
        inputs.t_rx_second_of_day_s = sod;
        let solved = solve(&store, &inputs, false).expect("fractional solve");
        let placed = solve_with_placement_pseudoranges(
            &store,
            &inputs,
            SppPlacementOptions::new(&frac_placement),
            false,
        )
        .expect("fractional placed solve");
        let fde = fde_spp(&store, &inputs, false, &frac_fde_opts).expect("fractional fde_spp");
        assert!(fde.excluded.is_empty(), "{label}");
        assert_eq!(
            fde.solution.position.as_array().map(f64::to_bits),
            solved.position.as_array().map(f64::to_bits),
            "{label} position"
        );
        assert_eq!(
            placed.position.as_array().map(f64::to_bits),
            solved.position.as_array().map(f64::to_bits),
            "{label} placed position"
        );
        assert_eq!(
            fde.solution.rx_clock_s.to_bits(),
            solved.rx_clock_s.to_bits(),
            "{label} rx_clock_s"
        );
        assert_eq!(
            placed.rx_clock_s.to_bits(),
            solved.rx_clock_s.to_bits(),
            "{label} placed rx_clock_s"
        );
        if label == "consistent_frac" {
            let expected_pos: [u64; 3] = std::array::from_fn(|i| {
                u64::from_str_radix(frac_case["full_position_m_bits"][i].as_str().unwrap(), 16)
                    .unwrap()
            });
            let expected_clk =
                u64::from_str_radix(frac_case["full_clock_s_bits"].as_str().unwrap(), 16).unwrap();
            assert_eq!(solved.position.as_array().map(f64::to_bits), expected_pos);
            assert_eq!(solved.rx_clock_s.to_bits(), expected_clk);
            assert_eq!(placed.position.as_array().map(f64::to_bits), expected_pos);
            assert_eq!(placed.rx_clock_s.to_bits(), expected_clk);
        }
    }
}

#[test]
fn modern_navigation_station_epoch() {
    use crate::rinex_nav::BeidouSppSignal::{self, B1cPilot, B2aPilot, B3i};
    use crate::rinex_nav::BroadcastStore;
    use crate::spp::{solve_broadcast, Corrections, Observation, PseudorangeCode, SolveInputs};

    let mut store = BroadcastStore::from_nav(include_str!(
        "../../tests/fixtures/rinex_nav_modern/station.rnx"
    ))
    .unwrap();
    let mut lines = include_str!("../../tests/fixtures/rinex_nav_modern/station.tsv").lines();
    lines.next();
    let nominal: Vec<f64> = lines
        .next()
        .unwrap()
        .split_whitespace()
        .map(|value| value.parse().unwrap())
        .collect();
    let raw: Vec<_> = lines
        .map(|line| {
            let columns: Vec<_> = line.split_whitespace().collect();
            (
                columns[0].parse::<GnssSatelliteId>().unwrap(),
                columns[1].parse::<f64>().unwrap(),
                columns[2].parse::<f64>().unwrap(),
            )
        })
        .collect();
    let t_rx_j2000_s = crate::rinex_nav::week_tow_native_j2000_s(store.modern_records()[0].toe);
    let mut inputs = SolveInputs {
        t_rx_j2000_s,
        day_of_year: 4.0,
        initial_guess: [nominal[0] + 30.0, nominal[1] + 30.0, nominal[2] + 30.0, 0.0],
        corrections: Corrections {
            ionosphere: false,
            troposphere: true,
        },
        ..SolveInputs::default()
    };
    for (first, second, code) in [
        (B1cPilot, B3i, PseudorangeCode::SingleFrequency),
        (B2aPilot, B3i, PseudorangeCode::SingleFrequency),
        (B1cPilot, B2aPilot, PseudorangeCode::IonosphereFree),
    ] {
        store.set_beidou_spp_signals(first, second).unwrap();
        inputs.pseudorange_code = code;
        inputs.observations = raw
            .iter()
            .map(|&(satellite_id, p1, p2)| {
                let pseudorange_m = match code {
                    PseudorangeCode::SingleFrequency if first == B2aPilot => p2,
                    PseudorangeCode::SingleFrequency => p1,
                    PseudorangeCode::IonosphereFree => crate::combinations::ionosphere_free(
                        p1,
                        p2,
                        first.frequency_hz(),
                        second.frequency_hz(),
                    )
                    .unwrap(),
                };
                Observation {
                    satellite_id,
                    pseudorange_m,
                }
            })
            .collect();
        let solution = solve_broadcast(&store, &inputs, false).unwrap();
        let error_m = solution
            .position
            .as_array()
            .into_iter()
            .zip(&nominal)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        assert!(error_m < 40.0, "NICO {first:?} {code:?}: {error_m} m");
        eprintln!("NICO {first:?} {code:?}: {error_m} m");
    }
    store
        .set_beidou_spp_signals(B1cPilot, BeidouSppSignal::B2aData)
        .unwrap();
    assert!(matches!(
        solve_broadcast(&store, &inputs, false),
        Err(crate::spp::SppError::InvalidInput {
            kind: crate::spp::SppInputErrorKind::Missing,
            ..
        })
    ));
}

#[test]
fn modern_navigation_default_spp_and_rtklib_preference_on_mixed_files() {
    use crate::astro::time::{GnssWeekTow, RtklibEpoch, TimeScale};
    use crate::positioning::{
        solve_rtklib, spp_inputs_from_rinex_obs, PseudorangeCode, RinexSppOptions, RtklibSppOptions,
    };
    use crate::rinex::observations::ObservationFile;
    use crate::rinex_nav::{
        parse_nav_file, BeidouCnavFields, BeidouSatelliteType, BeidouSppSignal, BroadcastStore,
        ModernBroadcastRecord, ModernNavMessage, ModernNavParameters, NavEpoch,
        NavMessagePreference,
    };
    use crate::spp::{solve_with_solver, EphemerisSource, SolverRecipe};

    let nav = std::fs::read_to_string(fixture_path("nav/ESBC00DNK_R_20201770000_01D_MN.rnx"))
        .expect("read nav fixture");
    let obs_text = std::fs::read_to_string(fixture_path(
        "obs/ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx",
    ))
    .expect("read obs fixture");
    let obs = ObservationFile::parse(&obs_text).expect("parse obs fixture");
    let base_store = BroadcastStore::from_nav(&nav).expect("parse nav fixture");
    let policy = SignalPolicy {
        codes: [
            (GnssSystem::Gps, vec!["C1C".to_string()]),
            (GnssSystem::BeiDou, vec!["C2I".to_string()]),
        ]
        .into_iter()
        .collect(),
    };
    let options = RinexSppOptions::new(policy).with_corrections(Corrections::NONE);
    let epochs = spp_inputs_from_rinex_obs(&obs, &base_store, &options).expect("assemble");
    let epoch = epochs
        .iter()
        .find(|e| {
            e.inputs
                .observations
                .iter()
                .any(|o| o.satellite_id.system == GnssSystem::BeiDou)
        })
        .expect("epoch with BeiDou observation");
    let inputs = &epoch.inputs;
    let receive_epoch =
        RtklibEpoch::from_binary_seconds(inputs.t_rx_j2000_s).expect("rtklib receive epoch");
    let target_bds = inputs
        .observations
        .iter()
        .find(|o| o.satellite_id.system == GnssSystem::BeiDou)
        .expect("observed BeiDou satellite")
        .satellite_id;
    let d1_record = *base_store
        .select_record_at(target_bds, inputs.t_rx_j2000_s)
        .expect("legacy D1 record for observed BeiDou satellite");

    // Build a healthy CNV1 record for target_bds at the same epoch.
    let mut cnav_fields = BeidouCnavFields::new();
    cnav_fields.satellite_type = Some(BeidouSatelliteType::Meo);
    cnav_fields.integrity = Some(0);
    cnav_fields.sismai = Some(0);
    cnav_fields.tgd_b1cp_s = Some(8.0e-9);
    cnav_fields.tgd_b2ap_s = Some(1.5e-9);
    cnav_fields.iode = Some(0);
    cnav_fields.iodc = Some(0);
    let mut cnv1 = ModernBroadcastRecord::new(
        target_bds,
        ModernNavMessage::BeidouCnav1,
        NavEpoch {
            year: 2020,
            month: 6,
            day: 25,
            hour: 0,
            minute: 0,
            second: 0.0,
        },
        d1_record.toc,
        d1_record.toe,
        d1_record.elements,
        d1_record.clock,
        ModernNavParameters::Beidou(cnav_fields),
    )
    .unwrap();
    cnv1.adot_m_s = Some(0.0);
    cnv1.delta_n_dot_rad_s2 = Some(0.0);
    cnv1.health = Some(0);

    // 1) Default SPP on a mixed file where target_bds lacks a usable D1/D2 record
    //    (absent or unhealthy) while having a healthy CNV1 record must reject only
    //    target_bds rather than aborting the multi-GNSS epoch.
    let file = parse_nav_file(&nav).expect("parse nav file");
    let without_target_d1: Vec<_> = file
        .keplerian_records()
        .filter(|r| r.satellite_id != target_bds)
        .collect();
    let legacy_without_target = BroadcastStore::new(without_target_d1.clone()).unwrap();
    let mut mixed_absent_d1 = BroadcastStore::new(without_target_d1).unwrap();
    mixed_absent_d1
        .extend_modern_records([cnv1.clone()])
        .unwrap();

    let expected_solve = solve(&legacy_without_target, inputs, false).unwrap();
    let actual_solve = solve(&mixed_absent_d1, inputs, false).unwrap();
    assert_eq!(
        actual_solve.position.as_array().map(f64::to_bits),
        expected_solve.position.as_array().map(f64::to_bits)
    );
    assert!(!actual_solve.used_sats.contains(&target_bds));

    let expected_rtklib = solve_rtklib(
        &legacy_without_target,
        inputs,
        receive_epoch,
        RtklibSppOptions::default(),
    )
    .unwrap();
    let actual_rtklib = solve_rtklib(
        &mixed_absent_d1,
        inputs,
        receive_epoch,
        RtklibSppOptions::default(),
    )
    .unwrap();
    assert_eq!(
        actual_rtklib.position_m.map(f64::to_bits),
        expected_rtklib.position_m.map(f64::to_bits)
    );

    // Also when D1 is present but unhealthy in a store built from RINEX.
    let mut unhealthy_d1_records: Vec<_> = file.keplerian_records().collect();
    for rec in &mut unhealthy_d1_records {
        if rec.satellite_id == target_bds {
            rec.sv_health = 1.0;
        }
    }
    let mut mixed_unhealthy_d1 = BroadcastStore::new(unhealthy_d1_records).unwrap();
    mixed_unhealthy_d1
        .extend_modern_records([cnv1.clone()])
        .unwrap();
    let solved_unhealthy = solve(&mixed_unhealthy_d1, inputs, false).unwrap();
    assert!(!solved_unhealthy.used_sats.contains(&target_bds));
    assert!(solve_rtklib(
        &mixed_unhealthy_d1,
        inputs,
        receive_epoch,
        RtklibSppOptions::default()
    )
    .is_ok());

    // 2) Single-frequency B1I with a modern second signal (B1i, B2aPilot) must keep
    //    the healthy D1 record (not switch to CNV1 and fail).
    let mut mixed_both = BroadcastStore::new(file.keplerian_records().collect()).unwrap();
    mixed_both.extend_modern_records([cnv1.clone()]).unwrap();
    let baseline_solve = solve(&mixed_both, inputs, false).unwrap();
    let baseline_rtklib = solve_rtklib(
        &mixed_both,
        inputs,
        receive_epoch,
        RtklibSppOptions::default(),
    )
    .unwrap();
    assert!(baseline_solve.used_sats.contains(&target_bds));

    mixed_both
        .set_beidou_spp_signals(BeidouSppSignal::B1i, BeidouSppSignal::B2aPilot)
        .unwrap();
    let sf_solve = solve(&mixed_both, inputs, false).unwrap();
    assert_eq!(
        sf_solve.position.as_array().map(f64::to_bits),
        baseline_solve.position.as_array().map(f64::to_bits)
    );
    assert!(solve_with_solver(
        &mixed_both,
        inputs,
        false,
        SolverRecipe::OwnedDeterministicTrf
    )
    .is_ok());
    let sf_rtklib = solve_rtklib(
        &mixed_both,
        inputs,
        receive_epoch,
        RtklibSppOptions::default(),
    )
    .unwrap();
    assert_eq!(
        sf_rtklib.position_m.map(f64::to_bits),
        baseline_rtklib.position_m.map(f64::to_bits)
    );
    assert_eq!(
        mixed_both.single_frequency_group_delay_s(target_bds, inputs.t_rx_j2000_s),
        Some(d1_record.broadcast_clock_group_delay_s())
    );
    let mut if_inputs = inputs.clone();
    if_inputs.pseudorange_code = PseudorangeCode::IonosphereFree;
    assert!(matches!(
        solve(&mixed_both, &if_inputs, false),
        Err(SppError::InvalidInput {
            kind: SppInputErrorKind::Missing,
            ..
        })
    ));

    // 3) solve_rtklib ignores NavMessagePreference::PreferModern (matching GPS/QZSS CNAV)
    //    and keeps legacy D1/D2 without aborting with MissingGroupDelay.
    mixed_both
        .set_beidou_spp_signals(BeidouSppSignal::B1i, BeidouSppSignal::B3i)
        .unwrap();
    mixed_both.set_message_preference(NavMessagePreference::PreferModern);
    let rtklib_prefer_modern = solve_rtklib(
        &mixed_both,
        inputs,
        receive_epoch,
        RtklibSppOptions::default(),
    )
    .unwrap();
    assert_eq!(
        rtklib_prefer_modern.position_m.map(f64::to_bits),
        baseline_rtklib.position_m.map(f64::to_bits)
    );
    // And solve_rtklib also keeps legacy NavIC LNAV when L1NV is present under PreferModern.
    let navic_text = include_str!("../../tests/fixtures/rinex_nav_modern/navic.rnx");
    let navic_modern = parse_nav_file(navic_text)
        .unwrap()
        .modern_ephemerides()
        .next()
        .unwrap()
        .unwrap();
    let navic_sat = navic_modern.satellite_id;
    let navic_legacy = crate::rinex_nav::BroadcastRecord {
        satellite_id: navic_sat,
        message: crate::rinex_nav::NavMessage::NavicLnav,
        toc: navic_modern.toc,
        toe: navic_modern.toe,
        week: navic_modern.toe.week,
        elements: navic_modern.elements,
        clock: crate::broadcast::ClockPolynomial {
            af0: navic_modern.clock.af0 + 1.0e-5,
            ..navic_modern.clock
        },
        sv_health: 0.0,
        sv_accuracy_m: Some(2.4),
        fit_interval_s: None,
        group_delays: crate::rinex_nav::BroadcastGroupDelays::gps_lnav(5.0e-9),
        issue_of_data: None,
        cnav: None,
        stated: crate::rinex_nav::StatedNavFields::default(),
    };
    let mut navic_store = BroadcastStore::new(vec![navic_legacy]).unwrap();
    navic_store
        .extend_modern_records([navic_modern.clone()])
        .unwrap();
    let navic_epoch =
        RtklibEpoch::from_binary_seconds(crate::rinex_nav::week_tow_native_j2000_s(GnssWeekTow {
            system: TimeScale::Gpst,
            ..navic_modern.toe
        }))
        .unwrap();
    let legacy_rtk = navic_store
        .rtklib_spp_satellite(navic_sat, navic_epoch, 38_000_000.0)
        .unwrap();
    navic_store.set_message_preference(NavMessagePreference::PreferModern);
    let prefer_modern_rtk = navic_store
        .rtklib_spp_satellite(navic_sat, navic_epoch, 38_000_000.0)
        .unwrap();
    let prefer_modern_default = navic_store
        .rtklib_placed_satellite(navic_sat, navic_epoch, 38_000_000.0)
        .unwrap();
    assert_eq!(
        prefer_modern_rtk.clock.bias_s.to_bits(),
        legacy_rtk.clock.bias_s.to_bits()
    );
    assert_ne!(
        prefer_modern_default.clock_s.to_bits(),
        legacy_rtk.clock.bias_s.to_bits()
    );
}

#[test]
fn modern_navigation_missing_group_delay_errors_across_solvers_and_sources() {
    use crate::astro::time::{ExactEpoch, ExactEpochQuery, Validated};
    use crate::observables::{ObservableEphemerisSource, ObservablesError};
    use crate::rinex_nav::BeidouSppSignal::{B1cData, B1cPilot, B2aData, B2bI, B3i};
    use crate::rinex_nav::{
        parse_nav_file, BroadcastStore, ModernNavParameters, NavMessagePreference,
    };
    use crate::spp::{
        solve_with_policy, solve_with_solver, EphemerisSource, PositionClockGroupDelay,
        PseudorangeCode, ReceiverSolution, SolvePolicy, SolvePolicyError, SolverRecipe,
    };

    // A non-native EphemerisSource wrapper forwarding only public methods (bypasses
    // supports_rtklib_broadcast_spp and exercises placed_from_source).
    struct NonNativeWrapper<'a>(&'a BroadcastStore);
    impl EphemerisSource for NonNativeWrapper<'_> {
        fn position_clock_at_j2000_s(
            &self,
            sat: GnssSatelliteId,
            t_j2000_s: f64,
        ) -> Option<([f64; 3], f64)> {
            self.0.position_clock_at_j2000_s(sat, t_j2000_s)
        }
        fn single_frequency_group_delay_s(
            &self,
            sat: GnssSatelliteId,
            t_j2000_s: f64,
        ) -> Option<f64> {
            self.0.single_frequency_group_delay_s(sat, t_j2000_s)
        }
        fn beidou_spp_group_delay_s(
            &self,
            sat: GnssSatelliteId,
            selection_epoch: &ExactEpochQuery,
            code: PseudorangeCode,
            nominal_delay_s: Option<f64>,
        ) -> Option<f64> {
            self.0
                .beidou_spp_group_delay_s(sat, selection_epoch, code, nominal_delay_s)
        }
        fn beidou_spp_carrier_hz(&self) -> f64 {
            self.0.beidou_spp_carrier_hz()
        }
        fn query_time_scale(&self) -> Option<crate::astro::time::TimeScale> {
            self.0.query_time_scale()
        }
        fn try_position_clock_group_delay_selected_at_epoch_query(
            &self,
            sat: GnssSatelliteId,
            epoch: &ExactEpochQuery,
            selection_epoch: &ExactEpochQuery,
        ) -> crate::Result<Option<Validated<PositionClockGroupDelay>>> {
            self.0
                .try_position_clock_group_delay_selected_at_epoch_query(sat, epoch, selection_epoch)
        }
        fn try_transmit_epoch_clock_at_epoch_query(
            &self,
            sat: GnssSatelliteId,
            epoch: &ExactEpochQuery,
            selection_epoch: &ExactEpochQuery,
        ) -> crate::Result<Option<Validated<f64>>> {
            self.0
                .try_transmit_epoch_clock_at_epoch_query(sat, epoch, selection_epoch)
        }
        fn ephemeris_variance_at_epoch_query(
            &self,
            sat: GnssSatelliteId,
            state_epoch: &ExactEpochQuery,
            selection_epoch: &ExactEpochQuery,
        ) -> f64 {
            self.0
                .ephemeris_variance_at_epoch_query(sat, state_epoch, selection_epoch)
        }
    }

    let mut store = BroadcastStore::from_nav(include_str!(
        "../../tests/fixtures/rinex_nav_modern/station.rnx"
    ))
    .unwrap();
    let mut lines = include_str!("../../tests/fixtures/rinex_nav_modern/station.tsv").lines();
    lines.next();
    let nominal: Vec<f64> = lines
        .next()
        .unwrap()
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect();
    let observations: Vec<_> = lines
        .map(|line| {
            let cols: Vec<_> = line.split_whitespace().collect();
            Observation {
                satellite_id: cols[0].parse().unwrap(),
                pseudorange_m: cols[1].parse().unwrap(),
            }
        })
        .collect();
    let t_rx_j2000_s = crate::rinex_nav::week_tow_native_j2000_s(store.modern_records()[0].toe);
    let base_inputs = SolveInputs {
        observations,
        t_rx_j2000_s,
        day_of_year: 4.0,
        initial_guess: [nominal[0] + 30.0, nominal[1] + 30.0, nominal[2] + 30.0, 0.0],
        corrections: Corrections::NONE,
        ..SolveInputs::default()
    };
    let assert_missing_spp = |res: Result<ReceiverSolution, SppError>, label: &str| {
        assert!(
            matches!(
                res,
                Err(SppError::InvalidInput {
                    kind: SppInputErrorKind::Missing,
                    ..
                })
            ),
            "{label}: expected Missing, got {res:?}"
        );
    };

    // Case A: (B1cPilot, B2aData) IonosphereFree on CNV1-only store.
    store.set_beidou_spp_signals(B1cPilot, B2aData).unwrap();
    let mut if_inputs = base_inputs.clone();
    if_inputs.pseudorange_code = PseudorangeCode::IonosphereFree;
    let wrapper = NonNativeWrapper(&store);
    assert_missing_spp(solve(&store, &if_inputs, false), "IF solve");
    assert_missing_spp(solve(&wrapper, &if_inputs, false), "IF non-native wrapper");
    assert_missing_spp(
        solve_with_solver(
            &store,
            &if_inputs,
            false,
            SolverRecipe::OwnedDeterministicTrf,
        ),
        "IF solve_with_solver",
    );
    assert!(matches!(
        solve_with_policy(&store, &if_inputs, false, SolvePolicy::default()),
        Err(SolvePolicyError::Solve(SppError::InvalidInput {
            kind: SppInputErrorKind::Missing,
            ..
        }))
    ));
    assert!(matches!(
        solve_with_policy(&wrapper, &if_inputs, false, SolvePolicy::default()),
        Err(SolvePolicyError::Solve(SppError::InvalidInput {
            kind: SppInputErrorKind::Missing,
            ..
        }))
    ));
    #[cfg(sidereon_repo_tests)]
    assert!(matches!(
        super::solve_trust_region_with_doppler_velocity(&store, &if_inputs, &[], false),
        Err(SppError::InvalidInput {
            kind: SppInputErrorKind::Missing,
            ..
        })
    ));
    let dgnss_obs: Vec<_> = if_inputs
        .observations
        .iter()
        .map(|o| crate::dgnss::CodeObservation::new(o.satellite_id.to_string(), o.pseudorange_m))
        .collect();
    assert!(matches!(
        crate::dgnss::solve_position(
            &store,
            [nominal[0], nominal[1], nominal[2]],
            &dgnss_obs,
            &dgnss_obs,
            if_inputs.clone(),
            false,
        ),
        Err(crate::dgnss::DgnssError::InvalidInput { .. })
    ));

    // Case B: B2bI SingleFrequency on CNV1-only store.
    store.set_beidou_spp_signals(B2bI, B3i).unwrap();
    let wrapper = NonNativeWrapper(&store);
    let sat = base_inputs.observations[0].satellite_id;
    assert_missing_spp(solve(&store, &base_inputs, false), "B2bI solve");
    assert_missing_spp(
        solve(&wrapper, &base_inputs, false),
        "B2bI non-native wrapper",
    );
    assert_missing_spp(
        solve_with_solver(
            &store,
            &base_inputs,
            false,
            SolverRecipe::OwnedDeterministicTrf,
        ),
        "B2bI solve_with_solver",
    );
    assert!(matches!(
        store.try_observable_state_group_delay_selected_at_j2000_s(sat, t_rx_j2000_s, t_rx_j2000_s),
        Err(ObservablesError::Ephemeris(
            crate::Error::MissingBroadcastGroupDelay(_)
        ))
    ));

    // Case C: D1-only store paired with modern B1cData must never return Some(NaN)/Some(inf).
    let beidou_file = parse_nav_file(include_str!(
        "../../tests/fixtures/rinex_nav_modern/beidou.rnx"
    ))
    .unwrap();
    let mut d1_only = BroadcastStore::new(beidou_file.keplerian_records().collect()).unwrap();
    let d1_sat = d1_only.records()[0].satellite_id;
    let d1_t = crate::rinex_nav::toe_native_j2000_s(&d1_only.records()[0])
        + crate::constants::GPST_MINUS_BDT_S;
    let d1_epoch = ExactEpoch::from_binary_j2000_seconds(d1_t).unwrap();
    d1_only.set_beidou_spp_signals(B1cData, B3i).unwrap();
    assert_eq!(
        d1_only.beidou_spp_group_delay_s(
            d1_sat,
            &d1_epoch,
            PseudorangeCode::SingleFrequency,
            Some(1.0e-8)
        ),
        None
    );
    assert_eq!(
        d1_only.beidou_spp_group_delay_s(
            d1_sat,
            &d1_epoch,
            PseudorangeCode::IonosphereFree,
            Some(1.0e-8)
        ),
        None
    );
    assert!(matches!(
        d1_only.try_observable_state_group_delay_selected_at_j2000_s(d1_sat, d1_t, d1_t),
        Err(ObservablesError::Ephemeris(
            crate::Error::MissingBroadcastGroupDelay(_)
        ))
    ));
    let d1_inputs = SolveInputs {
        observations: vec![Observation {
            satellite_id: d1_sat,
            pseudorange_m: 23_000_000.0,
        }],
        t_rx_j2000_s: d1_t,
        corrections: Corrections::NONE,
        ..SolveInputs::default()
    };
    let d1_wrapper = NonNativeWrapper(&d1_only);
    assert_missing_spp(solve(&d1_only, &d1_inputs, false), "D1+B1cData solve");
    assert_missing_spp(
        solve(&d1_wrapper, &d1_inputs, false),
        "D1+B1cData non-native wrapper",
    );
    assert_missing_spp(
        solve_with_solver(
            &d1_only,
            &d1_inputs,
            false,
            SolverRecipe::OwnedDeterministicTrf,
        ),
        "D1+B1cData solve_with_solver",
    );

    // Case D: NavIC L1NV missing RSF/TGD must return Missing (not zero) across all paths.
    let navic_file = parse_nav_file(include_str!(
        "../../tests/fixtures/rinex_nav_modern/navic.rnx"
    ))
    .unwrap();
    let mut navic_rec = navic_file.modern_ephemerides().next().unwrap().unwrap();
    if let ModernNavParameters::Navic(ref mut f) = navic_rec.parameters {
        f.rsf = None;
        f.tgd_l1p_l5_s = None;
        f.tgd_s_l5_s = None;
    }
    let navic_sat = navic_rec.satellite_id;
    let navic_t = crate::rinex_nav::week_tow_native_j2000_s(navic_rec.toe);
    let mut navic_store = BroadcastStore::new(Vec::new()).unwrap();
    navic_store.set_message_preference(NavMessagePreference::PreferModern);
    navic_store.extend_modern_records([navic_rec]).unwrap();
    assert!(matches!(
        navic_store
            .try_observable_state_group_delay_selected_at_j2000_s(navic_sat, navic_t, navic_t),
        Err(ObservablesError::Ephemeris(
            crate::Error::MissingBroadcastGroupDelay(_)
        ))
    ));
    let navic_inputs = SolveInputs {
        observations: vec![Observation {
            satellite_id: navic_sat,
            pseudorange_m: 38_000_000.0,
        }],
        t_rx_j2000_s: navic_t,
        corrections: Corrections::NONE,
        ..SolveInputs::default()
    };
    let navic_wrapper = NonNativeWrapper(&navic_store);
    assert_missing_spp(
        solve(&navic_store, &navic_inputs, false),
        "NavIC missing RSF solve",
    );
    assert_missing_spp(
        solve(&navic_wrapper, &navic_inputs, false),
        "NavIC missing RSF non-native wrapper",
    );
    assert_missing_spp(
        solve_with_solver(
            &navic_store,
            &navic_inputs,
            false,
            SolverRecipe::OwnedDeterministicTrf,
        ),
        "NavIC missing RSF solve_with_solver",
    );
}

#[test]
fn modern_navigation_receive_time_matches_across_solve_placed_and_fde() {
    use crate::astro::time::GnssWeekTow;
    use crate::quality::{fde_spp, FdeSppOptions};
    use crate::rinex_nav::BeidouSppSignal::{B1cPilot, B3i};
    use crate::rinex_nav::BroadcastStore;
    use crate::spp::{solve_with_placement_pseudoranges, SppPlacementOptions};

    let mut store = BroadcastStore::from_nav(include_str!(
        "../../tests/fixtures/rinex_nav_modern/station.rnx"
    ))
    .unwrap();
    store.set_beidou_spp_signals(B1cPilot, B3i).unwrap();

    // Add a second modern epoch 2 hours later (02:00:00 BDT) so an epoch at
    // 01:42:00 GPST selects the 02:00:00 records rather than the 00:00:00 records.
    let shifted: Vec<_> = store
        .modern_records()
        .iter()
        .map(|rec| {
            let mut next = rec.clone();
            next.clock_epoch.hour = 2;
            next.toc =
                GnssWeekTow::new(rec.toc.system, rec.toc.week, rec.toc.tow_s + 7200.0).unwrap();
            next.toe =
                GnssWeekTow::new(rec.toe.system, rec.toe.week, rec.toe.tow_s + 7200.0).unwrap();
            next.clock.toc_sow += 7200.0;
            next.elements.toe_sow += 7200.0;
            next
        })
        .collect();
    store.extend_modern_records(shifted).unwrap();

    let mut lines = include_str!("../../tests/fixtures/rinex_nav_modern/station.tsv").lines();
    lines.next();
    let nominal: Vec<f64> = lines
        .next()
        .unwrap()
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect();
    let rx = [nominal[0], nominal[1], nominal[2]];
    let seed_obs: Vec<_> = lines
        .map(|line| {
            let cols: Vec<_> = line.split_whitespace().collect();
            Observation {
                satellite_id: cols[0].parse().unwrap(),
                pseudorange_m: cols[1].parse().unwrap(),
            }
        })
        .collect();

    // Non-midnight epoch: 2026-01-04 01:42:00 GPST (and fractional 01:42:00.1 GPST).
    for (whole_sec, frac_label) in [(0.0_f64, "whole"), (0.1_f64, "frac")] {
        let t_rx_j2000_s = crate::astro::time::j2000_seconds(2026, 1, 4, 1, 42, whole_sec);
        let consistent_sod = crate::astro::time::second_of_day(1, 42, whole_sec);
        // Confirm the store selects the 02:00:00 modern records at this epoch.
        let selected = store
            .select_modern_record_at(seed_obs[0].satellite_id, t_rx_j2000_s)
            .unwrap();
        assert_eq!(selected.clock_epoch.hour, 2);

        let mut gen_inputs = SolveInputs {
            observations: seed_obs.clone(),
            t_rx_j2000_s,
            t_rx_second_of_day_s: consistent_sod,
            day_of_year: 4.0,
            initial_guess: [rx[0] + 20.0, rx[1] - 15.0, rx[2] + 10.0, 0.0],
            corrections: Corrections::NONE,
            ..SolveInputs::default()
        };
        gen_inputs.observations = super::test_support::estpos_consistent_observations_for_test(
            &store,
            &gen_inputs,
            rx,
            &|_| 125.0,
        );
        let placement_map: std::collections::BTreeMap<_, _> = gen_inputs
            .observations
            .iter()
            .map(|ob| (ob.satellite_id, ob.pseudorange_m))
            .collect();
        let mut fde_opts = FdeSppOptions::default();
        fde_opts.fde.raim.p_fa = 1.0e-150;

        let mut consistent_pos = None;
        for (sod_label, sod) in [("consistent", consistent_sod), ("default", 0.0)] {
            let mut inputs = gen_inputs.clone();
            inputs.t_rx_second_of_day_s = sod;

            let solved = solve(&store, &inputs, false)
                .unwrap_or_else(|e| panic!("solve {frac_label} {sod_label}: {e:?}"));
            let placed = solve_with_placement_pseudoranges(
                &store,
                &inputs,
                SppPlacementOptions::new(&placement_map),
                false,
            )
            .unwrap_or_else(|e| panic!("placed {frac_label} {sod_label}: {e:?}"));
            let fde = fde_spp(&store, &inputs, false, &fde_opts)
                .unwrap_or_else(|e| panic!("fde {frac_label} {sod_label}: {e:?}"));

            assert!(fde.excluded.is_empty(), "{frac_label} {sod_label}");
            let pos_bits = solved.position.as_array().map(f64::to_bits);
            assert_eq!(
                placed.position.as_array().map(f64::to_bits),
                pos_bits,
                "{frac_label} {sod_label} placed position"
            );
            assert_eq!(
                fde.solution.position.as_array().map(f64::to_bits),
                pos_bits,
                "{frac_label} {sod_label} fde position"
            );
            assert_eq!(
                placed.rx_clock_s.to_bits(),
                solved.rx_clock_s.to_bits(),
                "{frac_label} {sod_label} placed clock"
            );
            assert_eq!(
                fde.solution.rx_clock_s.to_bits(),
                solved.rx_clock_s.to_bits(),
                "{frac_label} {sod_label} fde clock"
            );
            let error_m = solved
                .position
                .as_array()
                .into_iter()
                .zip(rx)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            assert!(error_m < 1.0e-3, "{frac_label} {sod_label}: {error_m} m");

            if sod_label == "consistent" {
                consistent_pos = Some(pos_bits);
            } else if whole_sec == 0.0 {
                // Whole-second epoch with Corrections::NONE: default sod=0.0 matches
                // consistent sod bit for bit.
                assert_eq!(pos_bits, consistent_pos.unwrap());
            }
        }
    }
}
