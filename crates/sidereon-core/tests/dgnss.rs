#![cfg(sidereon_repo_tests)]

use serde_json::Value;
use sidereon_core::astro::time::ExactEpoch;
use sidereon_core::constants::C_M_S;
use sidereon_core::dgnss::{
    apply_corrections, pseudorange_corrections, pseudorange_corrections_validated, solve_position,
    solve_position_with_policy, CodeObservation, DgnssError, DgnssPolicyError,
};
use sidereon_core::ephemeris::{BroadcastEphemeris, PreciseEphemerisSamples, Sp3};
use sidereon_core::observables::{
    predict, pseudorange_transmit_epoch_j2000_s, pseudorange_transmit_geometry,
    ObservableEphemerisSource, ObservableState, ObservablesError, PredictOptions,
};
use sidereon_core::positioning::{
    solve, ClockRelativity, Corrections, EphemerisSource, KlobucharCoeffs, Observation,
    SolveInputs, SolvePolicy, SolvePolicyError, SurfaceMet,
};
use sidereon_core::quality::{SolutionValidationError, SolutionValidationOptions};
use sidereon_core::{GnssSatelliteId, GnssSystem};
use std::collections::BTreeMap;

const GOLDEN: &str = include_str!("fixtures/sidereon_gnss_application_golden.json");
const T_RX_J2000_S: f64 = 646_272_000.0;

#[path = "support/dgnss_accuracy.rs"]
mod dgnss_accuracy;

struct ClocklessSatSource<'a> {
    inner: &'a Sp3,
    clockless: GnssSatelliteId,
}

impl ObservableEphemerisSource for ClocklessSatSource<'_> {
    fn observable_state_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<ObservableState, ObservablesError> {
        let mut state = self.inner.observable_state_at_j2000_s(sat, t_j2000_s)?;
        if sat == self.clockless {
            state.clock_s = None;
        }
        Ok(state)
    }
}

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

fn vec3(value: &Value) -> [f64; 3] {
    [hexf(&value[0]), hexf(&value[1]), hexf(&value[2])]
}

fn observations(value: &Value) -> Vec<CodeObservation> {
    value
        .as_array()
        .expect("observation array")
        .iter()
        .map(|row| CodeObservation::new(row["sat"].as_str().unwrap(), hexf(&row["pseudorange_m"])))
        .collect()
}

fn sp3_fixture() -> Sp3 {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3"
    );
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read SP3 fixture {path}: {e}"));
    Sp3::parse(&bytes).expect("parse SP3 fixture")
}

fn application_dgnss_golden() -> Value {
    let doc: Value = serde_json::from_str(GOLDEN).expect("parse application golden");
    doc["sp3_application"]["dgnss"].clone()
}

fn solve_inputs(observations: Vec<Observation>, initial_guess: [f64; 4]) -> SolveInputs {
    SolveInputs {
        observations,
        t_rx_j2000_s: T_RX_J2000_S,
        t_rx_second_of_day_s: 43_200.0,
        day_of_year: 176.5,
        initial_guess,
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
        pseudorange_code: sidereon_core::positioning::PseudorangeCode::SingleFrequency,
        qzss_clock: sidereon_core::positioning::QzssClock::Gps,
        troposphere_model: sidereon_core::positioning::TroposphereModel::Rtklib,
    }
}

fn sat_from_token(token: &str) -> GnssSatelliteId {
    let letter = token.chars().next().unwrap();
    let system = GnssSystem::from_letter(letter).unwrap();
    let prn = token[letter.len_utf8()..].parse::<u8>().unwrap();
    GnssSatelliteId::new(system, prn).expect("valid satellite id")
}

fn spp_observations(obs: &[CodeObservation]) -> Vec<Observation> {
    obs.iter()
        .map(|o| Observation {
            satellite_id: sat_from_token(&o.satellite_id),
            pseudorange_m: o.pseudorange_m,
        })
        .collect()
}

fn assert_dgnss_invalid_input(err: DgnssError, field: &'static str, reason: &'static str) {
    match err {
        DgnssError::InvalidInput {
            field: got_field,
            reason: got_reason,
        } => {
            assert_eq!(got_field, field);
            assert_eq!(got_reason, reason);
        }
        other => panic!("expected DGNSS invalid input, got {other:?}"),
    }
}

fn visible_gps(sp3: &Sp3, station: [f64; 3]) -> Vec<GnssSatelliteId> {
    sp3.satellites()
        .iter()
        .copied()
        .filter(|sat| sat.system == GnssSystem::Gps)
        .filter(|sat| {
            predict(sp3, *sat, station, T_RX_J2000_S, PredictOptions::default())
                .map(|obs| obs.elevation_deg >= 10.0)
                .unwrap_or(false)
        })
        .collect()
}

/// The base model of the DGNSS corrections for pseudorange `pseudorange_m`, formed as
/// `pseudorange_corrections` forms it: the transmission epoch placed from the pseudorange
/// as RTKLIB `satposs` places it, the `geodist` range there, and `c` times the satellite
/// clock with the `peph2pos` term and less the single-frequency group delay, all of the
/// record selected at the reception epoch.
fn placed_base_model_m(
    source: &dyn ObservableEphemerisSource,
    satellite: GnssSatelliteId,
    station: [f64; 3],
    receive_seconds: f64,
    pseudorange_m: f64,
) -> f64 {
    let transmit_seconds =
        pseudorange_transmit_epoch_j2000_s(source, satellite, receive_seconds, pseudorange_m)
            .expect("placed transmission epoch");
    let geometry = pseudorange_transmit_geometry(
        source,
        satellite,
        station,
        receive_seconds,
        transmit_seconds,
        true,
    )
    .expect("placed geometry");
    let satellite_clock = geometry.sat_clock_s.expect("satellite clock");
    let satellite_clock = match source.clock_relativity_s(satellite, transmit_seconds) {
        ClockRelativity::NotApplicable => satellite_clock,
        ClockRelativity::Term(term) => satellite_clock + term,
        ClockRelativity::Unavailable => panic!("{satellite}: no peph2pos term"),
    };
    let group_delay = source
        .try_observable_state_group_delay_selected_at_j2000_s(
            satellite,
            transmit_seconds,
            receive_seconds,
        )
        .expect("placed state")
        .value
        .1;
    let satellite_clock = match group_delay {
        Some(delay) => satellite_clock - delay,
        None => satellite_clock,
    };
    geometry.geometric_range_m - C_M_S * satellite_clock
}

fn exact_placed_state<S: EphemerisSource + ?Sized>(
    source: &S,
    sat: GnssSatelliteId,
    t_rx_j2000_s: f64,
    pseudorange_m: f64,
) -> ([f64; 3], f64, f64) {
    let receive_epoch =
        ExactEpoch::from_binary_j2000_seconds(t_rx_j2000_s).expect("finite receive epoch");
    let clock_epoch = receive_epoch
        .clone()
        .checked_sub_binary_seconds(pseudorange_m / C_M_S)
        .expect("finite clock epoch");
    let placement_clock_s = source
        .try_transmit_epoch_clock_at_epoch_query(sat, &clock_epoch, &receive_epoch)
        .expect("placement clock query")
        .expect("satellite clock")
        .value;
    let transmit_epoch = clock_epoch
        .checked_sub_binary_seconds(placement_clock_s)
        .expect("finite transmit epoch");
    let (satellite_position_m, sat_clock_s, group_delay_s) = source
        .try_position_clock_group_delay_selected_at_epoch_query(
            sat,
            &transmit_epoch,
            &receive_epoch,
        )
        .expect("placed state query")
        .expect("satellite state")
        .value;
    let sat_clock_s = match source.clock_relativity_for_state_at_epoch_query(
        sat,
        &transmit_epoch,
        satellite_position_m,
    ) {
        ClockRelativity::NotApplicable => sat_clock_s,
        ClockRelativity::Term(relativity_s) => sat_clock_s + relativity_s,
        ClockRelativity::Unavailable => panic!("{sat}: no peph2pos term"),
    };
    let sat_clock_s = match group_delay_s {
        Some(group_delay_s) => sat_clock_s - group_delay_s,
        None => sat_clock_s,
    };
    let variance = source.ephemeris_variance_at_epoch_query(sat, &transmit_epoch, &receive_epoch);
    (satellite_position_m, sat_clock_s, variance)
}

fn exact_placed_model_m(
    source: &Sp3,
    satellite: GnssSatelliteId,
    station: [f64; 3],
    pseudorange_m: f64,
) -> f64 {
    let (satellite_position_m, sat_clock_s, _) =
        exact_placed_state(source, satellite, T_RX_J2000_S, pseudorange_m);
    let line_of_sight_m = [
        satellite_position_m[0] - station[0],
        satellite_position_m[1] - station[1],
        satellite_position_m[2] - station[2],
    ];
    let geometric_range_m = libm::sqrt(
        line_of_sight_m[0] * line_of_sight_m[0]
            + line_of_sight_m[1] * line_of_sight_m[1]
            + line_of_sight_m[2] * line_of_sight_m[2],
    ) + sidereon_core::constants::OMEGA_E_DOT_RAD_S
        * (satellite_position_m[0] * station[1] - satellite_position_m[1] * station[0])
        / C_M_S;
    geometric_range_m - C_M_S * sat_clock_s
}

/// A pseudorange the positioning models reproduce: the fixed point of
/// `P = model(P) + c · rx_clock_s + extra_m`, with the model placing the transmission
/// epoch from `P` itself ([`placed_base_model_m`]). Each step moves the epoch by the
/// change in `P / c`, which moves the range by `rdot / c` of that change, so four steps
/// from the geometric prediction settle it.
fn synth_placed(
    source: &dyn ObservableEphemerisSource,
    sat: GnssSatelliteId,
    station: [f64; 3],
    t_rx_j2000_s: f64,
    rx_clock_s: f64,
    extra_m: f64,
) -> f64 {
    let seed = predict(
        source,
        sat,
        station,
        t_rx_j2000_s,
        PredictOptions::default(),
    )
    .expect("predict visible satellite");
    let mut pseudorange_m = seed.geometric_range_m + C_M_S * rx_clock_s + extra_m;
    for _ in 0..4 {
        pseudorange_m = placed_base_model_m(source, sat, station, t_rx_j2000_s, pseudorange_m)
            + C_M_S * rx_clock_s
            + extra_m;
    }
    pseudorange_m
}

fn synth(
    sp3: &Sp3,
    sats: &[GnssSatelliteId],
    station: [f64; 3],
    rx_clock_s: f64,
) -> Vec<CodeObservation> {
    sats.iter()
        .map(|sat| {
            let seed = predict(sp3, *sat, station, T_RX_J2000_S, PredictOptions::default())
                .expect("predict visible satellite");
            let mut pseudorange_m = seed.geometric_range_m + C_M_S * rx_clock_s;
            for _ in 0..4 {
                pseudorange_m =
                    exact_placed_model_m(sp3, *sat, station, pseudorange_m) + C_M_S * rx_clock_s;
            }
            CodeObservation::new(sat.to_string(), pseudorange_m)
        })
        .collect()
}

fn inject(obs: &[CodeObservation], errors: &[f64]) -> Vec<CodeObservation> {
    obs.iter()
        .zip(errors.iter())
        .map(|(obs, error)| {
            CodeObservation::new(obs.satellite_id.clone(), obs.pseudorange_m + error)
        })
        .collect()
}

#[allow(clippy::disallowed_methods)] // literal exponents
fn dist(position: [f64; 3], truth: [f64; 3]) -> f64 {
    ((position[0] - truth[0]).powi(2)
        + (position[1] - truth[1]).powi(2)
        + (position[2] - truth[2]).powi(2))
    .sqrt()
}

#[test]
fn dgnss_corrections_and_apply_match_application_oracle_bits() {
    let sp3 = sp3_fixture();
    let golden = application_dgnss_golden();
    let base = vec3(&golden["base_ecef_m"]);
    let base_obs = observations(&golden["base_observations"]);
    let rover_obs = observations(&golden["rover_observations"]);

    let corrections = pseudorange_corrections(&sp3, base, &base_obs, T_RX_J2000_S)
        .expect("compute DGNSS corrections");
    // The oracle's base model uses the SP3 clock as written, with no relativistic term,
    // and the geometric light time from the reception epoch with the transmission epoch
    // rounded to whole microseconds. The positioning models apply the term RTKLIB
    // `peph2pos` applies to a precise clock (see
    // `zim2_sp3_spp_with_the_peph2pos_relativity_term_is_closer_to_truth`), and place the
    // transmission epoch from the base pseudorange as RTKLIB `satposs` places it, with
    // the `geodist` range there. The oracle still certifies the rest of the model:
    // its correction is `P - (rho - c·clk)` from this crate's prediction, to within the
    // rounding of its transmission epoch. Ours is `P - (rho' - c·(clk' + term'))` at the
    // placed epoch, and differs from the oracle's with the term by the range rate times
    // the difference of the two epochs, within 0.5 mm: for a GPS orbit RTKLIB's first-order
    // Sagnac term and the closed-form rotation differ by about 0.1 mm.
    let base_pseudorange = base_obs
        .iter()
        .map(|o| (o.satellite_id.clone(), o.pseudorange_m))
        .collect::<std::collections::BTreeMap<_, _>>();
    let rover_pseudorange = rover_obs
        .iter()
        .map(|o| (o.satellite_id.clone(), o.pseudorange_m))
        .collect::<std::collections::BTreeMap<_, _>>();
    for (token, expected) in golden["corrections_m"].as_object().unwrap() {
        let sat = sat_from_token(token);
        let pseudorange_m = base_pseudorange[token];
        let prediction = predict(&sp3, sat, base, T_RX_J2000_S, PredictOptions::default())
            .expect("predict base satellite");
        let clock_s = prediction.sat_clock_s.expect("SP3 clock");
        let reference_model_m = pseudorange_m - (prediction.geometric_range_m - C_M_S * clock_s);
        // The legacy DGNSS golden used the 4.3.0 SP3 recipe and rounded the transmission
        // epoch to whole microseconds, which moves the range by the range rate times at
        // most half a microsecond. Default parsed `Sp3` states are pinned bit for bit
        // against compiled RTKLIB `pephpos` in `tests/rtklib_sp3_node_oracle.rs`, and the
        // prediction in `tests/rtklib_predict_oracle.rs`.
        let rounding_m = prediction.range_rate_m_s.abs() * 0.5e-6;
        assert!(
            (reference_model_m - hexf(expected)).abs() <= 1.0e-4 + rounding_m,
            "{token}: default SP3 base model {} vs golden {} (diff {})",
            reference_model_m,
            hexf(expected),
            reference_model_m - hexf(expected),
        );
        let relativity_s = ObservableEphemerisSource::clock_relativity_s(
            &sp3,
            sat,
            prediction.transmit_time_j2000_s,
        )
        .term()
        .expect("peph2pos relativistic term");
        let got = corrections
            .get(token)
            .unwrap_or_else(|| panic!("missing correction {token}"));
        let placed_m =
            pseudorange_m - placed_base_model_m(&sp3, sat, base, T_RX_J2000_S, pseudorange_m);
        assert_eq!(got.to_bits(), placed_m.to_bits(), "{token}: correction");
        let with_term_m =
            pseudorange_m - (prediction.geometric_range_m - C_M_S * (clock_s + relativity_s));
        let placed_epoch_s =
            pseudorange_transmit_epoch_j2000_s(&sp3, sat, T_RX_J2000_S, pseudorange_m)
                .expect("placed transmission epoch");
        let epoch_shift_s = placed_epoch_s - prediction.transmit_time_j2000_s;
        let moved_m = (got - with_term_m) + prediction.range_rate_m_s * epoch_shift_s;
        assert!(
            moved_m.abs() <= 5.0e-4,
            "{token}: the correction moved {} m where the epoch shift of {epoch_shift_s} s \
             moves the range by {} m",
            got - with_term_m,
            prediction.range_rate_m_s * epoch_shift_s
        );
    }

    let applied = apply_corrections(&rover_obs, &corrections).expect("apply DGNSS corrections");
    assert!(applied.dropped.is_empty());
    assert_eq!(applied.corrected.len(), rover_obs.len());
    for (obs, input) in applied.corrected.iter().zip(&rover_obs) {
        assert_eq!(obs.satellite_id, input.satellite_id);
        assert_eq!(
            obs.pseudorange_m.to_bits(),
            (rover_pseudorange[&obs.satellite_id] - corrections[&obs.satellite_id]).to_bits(),
            "{} corrected rover pseudorange",
            obs.satellite_id
        );
    }
}

fn assert_corrected_rows(actual: &[CodeObservation], expected: &[CodeObservation]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert_eq!(actual.satellite_id, expected.satellite_id);
        assert_eq!(
            actual.pseudorange_m.to_bits(),
            expected.pseudorange_m.to_bits()
        );
    }
}

#[test]
fn corrected_rows_require_complete_rover_order() {
    let expected = [
        CodeObservation::new("G04", 24.125),
        CodeObservation::new("G01", 29.5),
    ];
    let mut reversed = expected.clone();
    reversed.reverse();
    for invalid in [&expected[..1], &reversed[..]] {
        assert!(std::panic::catch_unwind(|| assert_corrected_rows(invalid, &expected)).is_err());
    }
}

#[test]
fn apply_corrections_preserves_application_regression_bits() {
    let lock = application_dgnss_golden();
    let corrections = lock["corrections_m"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(satellite, correction)| (satellite.clone(), hexf(correction)))
        .collect();
    let actual =
        apply_corrections(&observations(&lock["rover_observations"]), &corrections).unwrap();
    assert_corrected_rows(&actual.corrected, &observations(&lock["corrected_rover"]));
    assert!(actual.dropped.is_empty());
}

#[test]
fn corrections_belong_to_satellites_not_to_their_text() {
    let corrections = BTreeMap::from([
        ("G05".to_string(), 1.0),
        ("E1".to_string(), 2.0),
        ("base".to_string(), 3.0),
    ]);
    let rover =
        ["G5", "E01", "base", "BASE", "G06"].map(|token| CodeObservation::new(token, 2.0e7));
    let applied = apply_corrections(&rover, &corrections).unwrap();
    let corrected: Vec<_> = applied
        .corrected
        .iter()
        .map(|row| (row.satellite_id.as_str(), row.pseudorange_m))
        .collect();
    assert_eq!(
        corrected,
        [
            ("G5", 2.0e7 - 1.0),
            ("E01", 2.0e7 - 2.0),
            ("base", 2.0e7 - 3.0)
        ]
    );
    assert_eq!(applied.dropped, ["BASE", "G06"]);
}

#[test]
fn apply_corrections_preserves_rover_order_and_reports_each_missing_key() {
    let rover = [
        CodeObservation::new("G04", 24.0),
        CodeObservation::new("G03", 26.0),
        CodeObservation::new("G02", 28.0),
        CodeObservation::new("G01", 30.0),
    ];
    let corrections = [("G01", 0.5), ("G04", -0.125), ("G05", 1.0)]
        .map(|(satellite, correction)| (satellite.to_owned(), correction))
        .into();
    let actual = apply_corrections(&rover, &corrections).unwrap();
    assert_corrected_rows(
        &actual.corrected,
        &[
            CodeObservation::new("G04", 24.125),
            CodeObservation::new("G01", 29.5),
        ],
    );
    assert_eq!(actual.dropped, ["G03", "G02"]);
}

/// On a broadcast source the DGNSS corrections are what they were before the broadcast
/// clock left the TGD out: the base model subtracts the source's single-frequency group
/// delay from the `satposs` clock, which is the former TGD-inclusive clock bit for bit.
/// Each correction therefore recovers the error injected into the base pseudorange, and
/// the TGD-free clock alone would miss it by `c·TGD`.
#[test]
fn dgnss_corrections_on_a_broadcast_source_keep_the_group_delay() {
    let nav = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/nav/ESBC00DNK_R_20201770000_01D_MN.rnx"
    ))
    .expect("read NAV fixture");
    let store = BroadcastEphemeris::from_nav(&nav).expect("parse NAV fixture");
    let t_rx = 646_358_400.0;
    let base = [3_512_900.0, 780_500.0, 5_248_700.0];
    let mut base_obs = Vec::new();
    let mut expected = std::collections::BTreeMap::new();
    let mut largest_group_delay_m = 0.0_f64;
    for prn in 1..=32_u8 {
        let sat = GnssSatelliteId::new(GnssSystem::Gps, prn).expect("valid satellite id");
        let Ok(prediction) = predict(&store, sat, base, t_rx, PredictOptions::default()) else {
            continue;
        };
        if prediction.elevation_deg < 10.0 {
            continue;
        }
        let group_delay_s = ObservableEphemerisSource::single_frequency_group_delay_s(
            &store,
            sat,
            prediction.transmit_time_j2000_s,
        )
        .expect("GPS TGD");
        largest_group_delay_m = largest_group_delay_m.max((C_M_S * group_delay_s).abs());
        let injected_m = 3.0 + f64::from(prn) * 0.25;
        let pseudorange_m = synth_placed(&store, sat, base, t_rx, 0.0, injected_m);
        let modeled_m = placed_base_model_m(&store, sat, base, t_rx, pseudorange_m);
        base_obs.push(CodeObservation::new(sat.to_string(), pseudorange_m));
        expected.insert(sat.to_string(), (pseudorange_m - modeled_m, injected_m));
    }
    assert!(base_obs.len() >= 5, "need visible GPS satellites");
    assert!(largest_group_delay_m > 0.1, "{largest_group_delay_m} m");

    let corrections =
        pseudorange_corrections(&store, base, &base_obs, t_rx).expect("compute DGNSS corrections");
    assert_eq!(corrections.len(), expected.len());
    for (sat, (bits_expected, injected_m)) in &expected {
        let got = corrections[sat];
        assert_eq!(got.to_bits(), bits_expected.to_bits(), "{sat}");
        assert!(
            (got - injected_m).abs() < 1.0e-6,
            "{sat}: {got} vs {injected_m}"
        );
    }
}

#[test]
fn dgnss_corrections_exclude_satellite_with_missing_clock() {
    let sp3 = sp3_fixture();
    let golden = application_dgnss_golden();
    let base = vec3(&golden["base_ecef_m"]);
    let base_obs = observations(&golden["base_observations"]);
    let rover_obs = observations(&golden["rover_observations"]);
    let clockless_token = base_obs[0].satellite_id.clone();
    let clockless = sat_from_token(&clockless_token);
    let source = ClocklessSatSource {
        inner: &sp3,
        clockless,
    };

    let corrections = pseudorange_corrections(&source, base, &base_obs, T_RX_J2000_S)
        .expect("compute DGNSS corrections");

    assert!(!corrections.contains_key(&clockless_token));
    assert_eq!(corrections.len(), base_obs.len() - 1);
    let applied = apply_corrections(&rover_obs, &corrections).expect("apply DGNSS corrections");
    assert_eq!(applied.dropped, vec![clockless_token]);
}

/// The base correction reads no local angle, so a base at the geocentre, where the
/// angles are undefined, succeeds with both clock models. The parsed and
/// reconstructed linear sources share a regression lock.
#[test]
fn dgnss_corrections_from_a_geocentre_base_read_no_local_angle() {
    let sp3 = sp3_fixture();
    let records = sp3.precise_ephemeris_samples();
    let samples = PreciseEphemerisSamples::from_samples(records.iter().copied())
        .expect("build sample-backed SP3");
    let cubic = PreciseEphemerisSamples::from_cubic_clock_samples(records)
        .expect("build cubic clock source");
    let golden = application_dgnss_golden();
    let base_obs = observations(&golden["base_observations"]);

    let cubic_corrections = pseudorange_corrections(&cubic, [0.0; 3], &base_obs, T_RX_J2000_S)
        .expect("compute DGNSS corrections with cubic clocks");
    let cubic_bits = cubic_corrections
        .iter()
        .map(|(sat, correction_m)| (sat.as_str(), correction_m.to_bits()))
        .collect::<Vec<_>>();
    assert_eq!(
        cubic_bits,
        [
            ("G10", 0xC1491BE51FBA2E28),
            ("G16", 0xC1567DE336373D9C),
            ("G18", 0xC15470F0089C7850),
            ("G20", 0xC153420BA9345AD8),
            ("G21", 0xC15812E49A76F264),
            ("G26", 0xC151EB87B609339C),
            ("G27", 0xC153E0BA38F745C0),
        ]
    );

    let corrections = pseudorange_corrections(&sp3, [0.0; 3], &base_obs, T_RX_J2000_S)
        .expect("compute DGNSS corrections");
    let sample_corrections = pseudorange_corrections(&samples, [0.0; 3], &base_obs, T_RX_J2000_S)
        .expect("compute sample-backed DGNSS corrections");
    assert_eq!(
        sample_corrections
            .iter()
            .map(|(sat, correction)| (sat, correction.to_bits()))
            .collect::<Vec<_>>(),
        corrections
            .iter()
            .map(|(sat, correction)| (sat, correction.to_bits()))
            .collect::<Vec<_>>()
    );

    let bits = corrections
        .iter()
        .map(|(sat, correction_m)| (sat.as_str(), correction_m.to_bits()))
        .collect::<Vec<_>>();
    assert_eq!(
        bits,
        [
            ("G10", 0xC1491BE51FBA2D68),
            ("G16", 0xC1567DE336373CC0),
            ("G18", 0xC15470F0089C7A04),
            ("G20", 0xC153420BA9347648),
            ("G21", 0xC15812E49A76DC18),
            ("G26", 0xC151EB87B6093008),
            ("G27", 0xC153E0BA38F74874),
        ]
    );
}

#[test]
fn dgnss_helpers_reject_invalid_corrections_and_observations() {
    let sp3 = sp3_fixture();
    let golden = application_dgnss_golden();
    let base = vec3(&golden["base_ecef_m"]);
    let mut base_obs = observations(&golden["base_observations"]);
    base_obs[0].pseudorange_m = f64::NAN;

    let err = pseudorange_corrections(&sp3, base, &base_obs, T_RX_J2000_S)
        .expect_err("non-finite base observation should be rejected");
    assert_dgnss_invalid_input(err, "base_observation.pseudorange_m", "not finite");

    let mut corrections = std::collections::BTreeMap::new();
    corrections.insert("G01".to_string(), f64::INFINITY);
    let err = apply_corrections(&[CodeObservation::new("G01", 20_000_000.0)], &corrections)
        .expect_err("non-finite correction should be rejected");
    assert_dgnss_invalid_input(err, "pseudorange_correction_m", "not finite");

    let mut corrections = std::collections::BTreeMap::new();
    corrections.insert("G01".to_string(), 1.0);
    let err = apply_corrections(&[CodeObservation::new("G01", f64::NAN)], &corrections)
        .expect_err("non-finite rover observation should be rejected");
    assert_dgnss_invalid_input(err, "rover_observation.pseudorange_m", "not finite");

    let mut corrections = std::collections::BTreeMap::new();
    corrections.insert("G01".to_string(), -f64::MAX);
    let err = apply_corrections(&[CodeObservation::new("G01", f64::MAX)], &corrections)
        .expect_err("overflowed corrected pseudorange should be rejected");
    assert_dgnss_invalid_input(err, "corrected_pseudorange_m", "not finite");
}

#[test]
fn dgnss_refuses_a_fix_outside_the_default_limits_unless_told_otherwise() {
    let sp3 = sp3_fixture();
    let base = [3_512_900.0, 780_500.0, 5_248_700.0];
    let rover = [base[0] + 2_000.0, base[1] + 1_000.0, base[2] + 1_500.0];
    let sats = visible_gps(&sp3, base);
    let base_obs = synth(&sp3, &sats, base, 1.0e-6);
    let errors: Vec<f64> = (0..sats.len())
        .map(|k| if k % 2 == 0 { 1.0e5 } else { -1.0e5 })
        .collect();
    let rover_obs = inject(&synth(&sp3, &sats, rover, -2.0e-6), &errors);
    let inputs = || solve_inputs(Vec::new(), [rover[0], rover[1], rover[2], 0.0]);

    match solve_position(&sp3, base, &base_obs, &rover_obs, inputs(), false) {
        Err(DgnssError::Spp(error)) => assert_eq!(
            error.to_string(),
            "implausible fix: solution residual RMS is implausibly large"
        ),
        other => panic!("{other:?}"),
    }
    let with_policy = |initial_guess, policy| {
        solve_position_with_policy(
            &sp3,
            base,
            &base_obs,
            &rover_obs,
            solve_inputs(Vec::new(), initial_guess),
            false,
            policy,
        )
    };
    let near = inputs().initial_guess;
    let none = SolvePolicy::default().with_validation(SolutionValidationOptions::none());
    with_policy(near, none).expect("no limits");
    match with_policy(near, SolvePolicy::default()) {
        Err(DgnssPolicyError::Rover(SolvePolicyError::Validation(error))) => {
            assert!(matches!(error, SolutionValidationError::NoConvergence(_)));
        }
        other => panic!("{other:?}"),
    }

    // The coarse search reaches the fix from a guess on the other side of the Earth.
    let clean = synth(&sp3, &sats, rover, -2.0e-6);
    let far = [-rover[0], -rover[1], -rover[2], 0.0];
    let search = SolvePolicy::default().with_coarse_search_seeds(Some(12));
    let found = solve_position_with_policy(
        &sp3,
        base,
        &base_obs,
        &clean,
        solve_inputs(Vec::new(), far),
        false,
        search,
    )
    .expect("coarse search");
    let error_m = (0..3)
        .map(|k| found.solution.position.as_array()[k] - rover[k])
        .map(|d| d * d)
        .sum::<f64>()
        .sqrt();
    assert!(error_m < 0.01, "{error_m}");
}

#[test]
fn dgnss_common_mode_error_cancels_in_position_solve() {
    let sp3 = sp3_fixture();
    let base = [3_512_900.0, 780_500.0, 5_248_700.0];
    let rover = [base[0] + 2_000.0, base[1] + 1_000.0, base[2] + 1_500.0];

    let base_visible = visible_gps(&sp3, base);
    let rover_visible = visible_gps(&sp3, rover);
    let mut sats: Vec<GnssSatelliteId> = base_visible
        .into_iter()
        .filter(|sat| rover_visible.contains(sat))
        .collect();
    sats.sort_unstable();
    assert!(sats.len() >= 5);

    let base_clean = synth(&sp3, &sats, base, 1.0e-6);
    let rover_clean = synth(&sp3, &sats, rover, -2.0e-6);
    let errors: Vec<f64> = sats
        .iter()
        .enumerate()
        .map(|(idx, _)| (idx as f64 - 3.0) * 9.75)
        .collect();
    let base_obs = inject(&base_clean, &errors);
    let rover_obs = inject(&rover_clean, &errors);

    let absolute = solve(
        &sp3,
        &solve_inputs(
            spp_observations(&rover_obs),
            [rover[0], rover[1], rover[2], 0.0],
        ),
        false,
    )
    .expect("absolute SPP solve");
    let absolute_error = dist(absolute.position.as_array(), rover);

    let dgnss = solve_position(
        &sp3,
        base,
        &base_obs,
        &rover_obs,
        solve_inputs(Vec::new(), [rover[0], rover[1], rover[2], 0.0]),
        false,
    )
    .expect("DGNSS solve");
    let dgnss_error = dist(dgnss.solution.position.as_array(), rover);

    let clean = solve_position(
        &sp3,
        base,
        &base_clean,
        &rover_clean,
        solve_inputs(Vec::new(), [rover[0], rover[1], rover[2], 0.0]),
        false,
    )
    .expect("clean DGNSS solve");
    let clean_error = dist(clean.solution.position.as_array(), rover);

    let bit_fields = |result: &sidereon_core::dgnss::PositionSolution| {
        [
            (
                "position",
                result
                    .solution
                    .position
                    .as_array()
                    .map(f64::to_bits)
                    .to_vec(),
            ),
            ("rx_clock", vec![result.solution.rx_clock_s.to_bits()]),
            (
                "baseline_vector",
                result.baseline_vector_m.map(f64::to_bits).to_vec(),
            ),
            ("baseline", vec![result.baseline_m.to_bits()]),
            (
                "residuals",
                result
                    .solution
                    .residuals_m
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
            ),
        ]
    };
    let repeated = solve_position(
        &sp3,
        base,
        &base_clean,
        &rover_clean,
        solve_inputs(Vec::new(), [rover[0], rover[1], rover[2], 0.0]),
        false,
    )
    .expect("repeat clean DGNSS solve");
    assert_eq!(bit_fields(&clean), bit_fields(&repeated));
    dgnss_accuracy::assert_clean_solution(&sp3, base, rover, &base_clean, &rover_clean, &clean);

    assert!(absolute_error > 5.0);
    assert!((dgnss_error - clean_error).abs() <= 1.0e-3);
    assert!(dgnss_error < absolute_error / 100.0);
    assert_eq!(dgnss.dropped_sats, Vec::<String>::new());
    assert!((clean.baseline_m - dist(base, rover)).abs() <= 1.0e-2);
}

#[test]
fn dgnss_covariance_is_exactly_twice_the_spp_covariance_for_the_same_geometry() {
    // The single-difference correction sums rover and reference code noise, so
    // under the equal-independent-noise model the corrected observable carries
    // twice the variance of a raw pseudorange. The solver expresses that as a
    // 2x scale on the SPP-derived position covariance. SPP covariance depends
    // only on the converged geometry and the noise model, never on the
    // observation values, so on clean synthetic data (both solves converge to
    // the same rover position over the same satellites) the DGNSS covariance
    // must be the SPP covariance scaled by exactly two. If either side of the
    // model is dropped or double-counted, this ratio moves off 2.
    let sp3 = sp3_fixture();
    let base = [3_512_900.0, 780_500.0, 5_248_700.0];
    let rover = [base[0] + 2_000.0, base[1] + 1_000.0, base[2] + 1_500.0];

    let base_visible = visible_gps(&sp3, base);
    let rover_visible = visible_gps(&sp3, rover);
    let mut sats: Vec<GnssSatelliteId> = base_visible
        .into_iter()
        .filter(|sat| rover_visible.contains(sat))
        .collect();
    sats.sort_unstable();
    assert!(sats.len() >= 5);

    let base_clean = synth(&sp3, &sats, base, 1.0e-6);
    let rover_clean = synth(&sp3, &sats, rover, -2.0e-6);

    let spp = solve(
        &sp3,
        &solve_inputs(
            spp_observations(&rover_clean),
            [rover[0], rover[1], rover[2], 0.0],
        ),
        false,
    )
    .expect("clean SPP solve");

    let dgnss = solve_position(
        &sp3,
        base,
        &base_clean,
        &rover_clean,
        solve_inputs(Vec::new(), [rover[0], rover[1], rover[2], 0.0]),
        false,
    )
    .expect("clean DGNSS solve");

    let spp_cov = &spp.position_covariance;
    let dgnss_cov = &dgnss.solution.position_covariance;
    for row in 0..3 {
        for col in 0..3 {
            let expected_ecef = 2.0 * spp_cov.ecef_m2[row][col];
            let expected_enu = 2.0 * spp_cov.enu_m2[row][col];
            let scale_ecef = spp_cov.ecef_m2[row][row].max(spp_cov.ecef_m2[col][col]);
            let scale_enu = spp_cov.enu_m2[row][row].max(spp_cov.enu_m2[col][col]);
            assert!(
                (dgnss_cov.ecef_m2[row][col] - expected_ecef).abs() <= 1.0e-9 * scale_ecef,
                "ECEF[{row}][{col}]: dgnss {} vs 2x spp {}",
                dgnss_cov.ecef_m2[row][col],
                expected_ecef
            );
            assert!(
                (dgnss_cov.enu_m2[row][col] - expected_enu).abs() <= 1.0e-9 * scale_enu,
                "ENU[{row}][{col}]: dgnss {} vs 2x spp {}",
                dgnss_cov.enu_m2[row][col],
                expected_enu
            );
        }
    }
    // The unscaled covariances must genuinely differ, so the pin cannot pass
    // vacuously if the DGNSS scale is removed.
    assert!(
        (dgnss_cov.enu_m2[0][0] - spp_cov.enu_m2[0][0]).abs() > 0.4 * spp_cov.enu_m2[0][0],
        "scaled and unscaled covariance are indistinguishable; the pin is vacuous"
    );
}

/// The rover's satellites are placed from its raw pseudoranges, as RTKLIB `rtkpos` calls
/// `satposs` with the rover's own observations; the corrected pseudoranges form only the
/// residuals. A 1 µs base receiver clock shifts every correction by the same 300 m, which
/// the rover clock absorbs, and leaves each rover transmission epoch where it was: the
/// rover position does not move. Placed from the corrected code instead, each rover
/// satellite would move by 1 µs of its motion, about 4 mm, and the position by a
/// fraction of a millimetre, well above the 1 µm this test allows.
#[test]
fn dgnss_places_the_rover_from_its_raw_pseudoranges() {
    let sp3 = sp3_fixture();
    let base = [3_512_900.0, 780_500.0, 5_248_700.0];
    let rover = [base[0] + 2_000.0, base[1] + 1_000.0, base[2] + 1_500.0];
    let base_visible = visible_gps(&sp3, base);
    let mut sats: Vec<GnssSatelliteId> = visible_gps(&sp3, rover)
        .into_iter()
        .filter(|sat| base_visible.contains(sat))
        .collect();
    sats.sort_unstable();
    assert!(sats.len() >= 5);

    let rover_obs = synth(&sp3, &sats, rover, -2.0e-6);
    let solve_with_base_clock = |base_clock_s: f64| {
        solve_position(
            &sp3,
            base,
            &synth(&sp3, &sats, base, base_clock_s),
            &rover_obs,
            solve_inputs(Vec::new(), [rover[0], rover[1], rover[2], 0.0]),
            false,
        )
        .expect("DGNSS solve")
    };
    let steered = solve_with_base_clock(0.0);
    let offset = solve_with_base_clock(1.0e-6);

    let moved = dist(
        offset.solution.position.as_array(),
        steered.solution.position.as_array(),
    );
    assert!(
        moved < 1.0e-6,
        "the base clock moved the rover by {moved} m"
    );
    let clock_moved = offset.solution.rx_clock_s - steered.solution.rx_clock_s;
    assert!(
        (clock_moved + 1.0e-6).abs() < 1.0e-12,
        "the rover clock absorbs the base clock: moved {clock_moved} s"
    );
}

#[test]
fn dgnss_solve_position_rejects_overflowing_doubled_covariance() {
    struct HighVarianceSp3 {
        inner: Sp3,
        variance_m2: f64,
    }
    impl EphemerisSource for HighVarianceSp3 {
        fn position_clock_at_j2000_s(
            &self,
            sat: GnssSatelliteId,
            t_j2000_s: f64,
        ) -> Option<([f64; 3], f64)> {
            self.inner.position_clock_at_j2000_s(sat, t_j2000_s)
        }
        fn ephemeris_variance_at_epoch_query(
            &self,
            _sat: GnssSatelliteId,
            _transmit_epoch: &sidereon_core::astro::time::ExactEpochQuery,
            _receive_epoch: &sidereon_core::astro::time::ExactEpochQuery,
        ) -> f64 {
            self.variance_m2
        }
    }
    impl ObservableEphemerisSource for HighVarianceSp3 {
        fn observable_state_at_j2000_s(
            &self,
            sat: GnssSatelliteId,
            t_j2000_s: f64,
        ) -> Result<ObservableState, ObservablesError> {
            self.inner.observable_state_at_j2000_s(sat, t_j2000_s)
        }
    }

    let sp3 = sp3_fixture();
    let base = [3_512_900.0, 780_500.0, 5_248_700.0];
    let rover = [base[0] + 2_000.0, base[1] + 1_000.0, base[2] + 1_500.0];
    let sats: Vec<GnssSatelliteId> = [10_u8, 16, 18, 20, 21, 26, 27]
        .into_iter()
        .map(|prn| GnssSatelliteId::new(GnssSystem::Gps, prn).unwrap())
        .collect();
    let base_obs = synth(&sp3, &sats, base, 0.0);
    let rover_obs = synth(&sp3, &sats, rover, 0.0);

    // At 1e307 m^2 per-satellite variance, the rover SPP solve stays finite
    // while doubling the ENU covariance for single-difference noise overflows
    // binary64. `solve_position` must return an error rather than `Ok` with
    // infinite covariance entries.
    let source = HighVarianceSp3 {
        inner: sp3,
        variance_m2: 1.0e307,
    };
    let result = solve_position(
        &source,
        base,
        &base_obs,
        &rover_obs,
        solve_inputs(Vec::new(), [rover[0], rover[1], rover[2], 0.0]),
        false,
    );
    assert!(
        result.is_err(),
        "expected overflowed doubled covariance to fail, got {:?}",
        result.map(|sol| sol.solution.position_covariance)
    );
}

#[test]
fn duplicate_base_observations_are_rejected_through_every_entry_point() {
    let sp3 = sp3_fixture();
    let base = [3_512_900.0, 780_500.0, 5_248_700.0];
    let rover = [base[0] + 2_000.0, base[1] + 1_000.0, base[2] + 1_500.0];
    let sats: Vec<GnssSatelliteId> = [5_u8, 10, 16, 18, 20, 21, 26, 27]
        .into_iter()
        .map(|prn| GnssSatelliteId::new(GnssSystem::Gps, prn).unwrap())
        .collect();
    let base_obs = synth(&sp3, &sats, base, 0.0);
    let rover_obs = synth(&sp3, &sats, rover, 0.0);

    // Identical duplicate token and distinct spellings parsing to the same
    // satellite (`G05` vs `G5` and `G 5`), plus duplicates on an unavailable
    // satellite (`G99` vs `G 99`), each checked in both orders.
    let mut exact_dup = base_obs.clone();
    exact_dup.push(CodeObservation::new("G10", base_obs[1].pseudorange_m + 5.0));

    let mut alias_dup = base_obs.clone();
    alias_dup.push(CodeObservation::new("G5", base_obs[0].pseudorange_m + 5.0));

    let mut spaced_alias_dup = base_obs.clone();
    spaced_alias_dup.push(CodeObservation::new("G 5", base_obs[0].pseudorange_m + 5.0));

    let mut unavailable_dup = base_obs.clone();
    unavailable_dup.push(CodeObservation::new("G99", 22_000_000.0));
    unavailable_dup.push(CodeObservation::new("G 99", 22_000_005.0));

    for (label, mut case) in [
        ("exact_dup", exact_dup),
        ("alias_dup", alias_dup),
        ("spaced_alias_dup", spaced_alias_dup),
        ("unavailable_dup", unavailable_dup),
    ] {
        for order in ["forward", "reversed"] {
            if order == "reversed" {
                case.reverse();
            }
            let Err(err) = pseudorange_corrections(&sp3, base, &case, T_RX_J2000_S) else {
                panic!("{label} {order} pseudorange_corrections accepted duplicate");
            };
            assert_dgnss_invalid_input(err, "base_observations", "duplicate satellite observation");

            let Err(err) = pseudorange_corrections_validated(&sp3, base, &case, T_RX_J2000_S)
            else {
                panic!("{label} {order} pseudorange_corrections_validated accepted duplicate");
            };
            assert_dgnss_invalid_input(err, "base_observations", "duplicate satellite observation");

            let Err(err) = solve_position(
                &sp3,
                base,
                &case,
                &rover_obs,
                solve_inputs(Vec::new(), [rover[0], rover[1], rover[2], 0.0]),
                false,
            ) else {
                panic!("{label} {order} solve_position accepted duplicate");
            };
            assert_dgnss_invalid_input(err, "base_observations", "duplicate satellite observation");
        }
    }

    // Distinct keys parsing to the same satellite in a corrections map are also
    // refused by `apply_corrections`.
    let dup_map =
        std::collections::BTreeMap::from([("G05".to_string(), 1.0), ("G5".to_string(), 2.0)]);
    let err = apply_corrections(&rover_obs, &dup_map).expect_err("duplicate correction keys");
    assert_dgnss_invalid_input(err, "corrections", "duplicate satellite correction");
}
