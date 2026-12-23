#![cfg(sidereon_repo_tests)]
//! Prediction quality in receiver terms (`sidereon_core::prediction_quality`)
//! on public products.
//!
//! - A broadcast ephemeris against a precise product on the Earth-fixed frame
//!   reproduces `broadcast_comparison::compare` and the Earth-fixed
//!   `orbit_scoring::score_orbit` bit for bit, the signal-in-space range error
//!   included (ESBC00DNK broadcast against the COD final of 2020-06-25).
//! - A satellite a product states a position and no clock for is scored on
//!   its orbit, as those two functions score it: G21 of the IGS final of
//!   2026-04-30 against the broadcast ephemeris of that day, and every
//!   satellite at the last record of the COD final of 2020-06-25.
//! - The IGS ultra-rapid predictions of 2026-05-13 against the IGS final of
//!   that day: the orbit frame against `rtn_components` on states read from
//!   the products, the orbit statistics against `score_orbit`, and the
//!   line-of-sight statistics over the receiver grid against the
//!   signal-in-space range error and against the same statistics formed
//!   receiver by receiver from the public geometry functions.
//! - An SP3 prediction against a broadcast ephemeris as truth
//!   (BRDC00IGS of 2026-05-13).
//! - The continuity of two consecutive ultra-rapid issues over their overlap.

use serde_json::Value;
use sidereon_core::astro::math::vec3::dot3;
use sidereon_core::astro::time::model::{Instant, JulianDateSplit, TimeScale};
use sidereon_core::broadcast_comparison::{compare, EpochInputs};
use sidereon_core::constants::{C_M_S, OMEGA_E_DOT_RAD_S};
use sidereon_core::ephemeris::{
    BroadcastEphemeris, EphemerisSource, MmapPreciseEphemerisInterpolant,
    PreciseEphemerisInterpolant, Sp3,
};
use sidereon_core::geometry::azimuth_elevation_rtklib;
use sidereon_core::orbit_scoring::{
    inertial_velocity_from_earth_fixed, rtn_components, score_orbit, BroadcastOrbit, ClockDatum,
    ErrorStats, OrbitRegime, OrbitScoreOptions, PredictedSp3, ScoreEpochs, SisreWeights,
    TriadVelocity,
};
use sidereon_core::positioning::RinexSppSource;
use sidereon_core::prediction_quality::{
    assess_prediction, prediction_continuity, LineOfSightErrorStats, PredictionCoverage,
    PredictionEpochQuality, PredictionQualityOptions, PredictionQualityReport, PredictionSpan,
    ReceiverGrid, SatellitePredictionQuality,
};
use sidereon_core::scenario::{
    DeclaredScenarioSource, ScenarioExternalProduct, ScenarioExternalProductKind,
};
use sidereon_core::staleness::{select_sp3_over_range, DegradationKind, StalenessPolicy};
use sidereon_core::{GnssSatelliteId, GnssSystem};
use std::path::PathBuf;

const BROADCAST_GOLDEN: &str = include_str!("fixtures/broadcast_comparison_golden.json");

const FINAL_SP3: &str = "sp3/IGS0OPSFIN_20261330000_03H_15M_ORB.SP3";
const ULTRA_RAPID_1800: &str = "sp3/IGS0OPSULT_20261311800_02D_15M_ORB_2245_0415.SP3";
const ULTRA_RAPID_0000: &str = "sp3/IGS0OPSULT_20261320000_02D_15M_ORB_2145_0415.SP3";
const BROADCAST_2026: &str = "nav/BRDC00IGS_R_20261330000_ZIM2_GPS.rnx";
const FINAL_DAY_120_SP3: &str = "sp3/IGS0OPSFIN_20261200945_02H30M_15M_ORB.SP3";
const BROADCAST_DAY_120: &str = "nav/BRDC00WRD_2026120_0800-1400_GPS.rnx";

/// Seconds since J2000 of 2026-05-13 00:00 GPST, the first final record.
const FINAL_START_J2000_S: f64 = 831_902_400.0;
/// Record spacing of the 2026 products, seconds.
const STEP_S: f64 = 900.0;
/// Julian date of 2026-05-12 00:00 (MJD 61172).
const JD_2026_05_12: f64 = 2_461_172.5;
/// Julian date of 2026-04-30 00:00 (MJD 61160).
const JD_2026_04_30: f64 = 2_461_160.5;
/// Seconds since J2000 of 2026-04-30 00:00 GPST.
const DAY_120_J2000_S: f64 = 830_779_200.0;
/// Julian date of 2020-06-25 00:00 (MJD 59025).
const JD_2020_06_25: f64 = 2_459_025.5;

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn load_sp3(name: &str) -> Sp3 {
    let bytes = std::fs::read(fixture_path(name)).expect("read SP3 fixture");
    Sp3::parse(&bytes).expect("parse SP3 fixture")
}

fn load_nav(name: &str) -> BroadcastEphemeris {
    let text = std::fs::read_to_string(fixture_path(name)).expect("read NAV fixture");
    BroadcastEphemeris::from_nav(&text).expect("parse NAV fixture")
}

fn sat(token: &str) -> GnssSatelliteId {
    let mut chars = token.chars();
    let system =
        GnssSystem::from_letter(chars.next().expect("system letter")).expect("known system letter");
    let prn: u8 = chars.as_str().trim().parse().expect("satellite PRN");
    GnssSatelliteId::new(system, prn).expect("valid satellite id")
}

/// The three hours of the final product at its record spacing.
fn final_span() -> PredictionSpan {
    PredictionSpan::new(
        FINAL_START_J2000_S,
        FINAL_START_J2000_S + 12.0 * STEP_S,
        STEP_S,
    )
    .expect("span")
}

fn score(
    report: &PredictionQualityReport,
    satellite: GnssSatelliteId,
) -> &SatellitePredictionQuality {
    report
        .per_satellite
        .iter()
        .find(|score| score.satellite == satellite)
        .expect("satellite in report")
}

fn assert_coverage_closes(coverage: &PredictionCoverage) {
    assert_eq!(
        coverage.epochs,
        coverage.scored + coverage.truth_missing + coverage.predicted_missing
    );
    assert!(coverage.clocked <= coverage.scored);
}

fn close(value: f64, expected: f64, tolerance: f64, label: &str) {
    assert!(
        (value - expected).abs() <= tolerance,
        "{label}: {value:e} against {expected:e}, tolerance {tolerance:e}"
    );
}

fn golden_epochs() -> (Vec<GnssSatelliteId>, Vec<EpochInputs>, f64) {
    let doc: Value = serde_json::from_str(BROADCAST_GOLDEN).expect("parse golden");
    let inputs = &doc["inputs"];
    let hex = |value: &Value| {
        let raw = value.as_str().expect("hex bits");
        f64::from_bits(u64::from_str_radix(raw.trim_start_matches("0x"), 16).expect("hex bits"))
    };
    let satellites = inputs["satellites"]
        .as_array()
        .expect("satellites")
        .iter()
        .map(|token| sat(token.as_str().expect("satellite token")))
        .collect();
    let epochs = inputs["epochs"]
        .as_array()
        .expect("epochs")
        .iter()
        .map(|row| {
            let row = row.as_array().expect("epoch row");
            let split = |i: usize| {
                JulianDateSplit::new(hex(&row[i]), hex(&row[i + 1])).expect("valid split")
            };
            EpochInputs {
                broadcast_t_j2000_s: hex(&row[0]),
                precise: split(1),
                precise_plus: split(3),
                precise_minus: split(5),
            }
        })
        .collect();
    let half = inputs["velocity_half_s"].as_f64().expect("velocity_half_s");
    (satellites, epochs, half)
}

/// Assess `broadcast` against `precise` for GPS `satellites` on the Earth-fixed
/// frame at `epochs`, 900 s apart, and assert that every orbit, clock and
/// signal-in-space statistic is that of `broadcast_comparison::compare` and of
/// the Earth-fixed `orbit_scoring::score_orbit` at the same epochs and velocity
/// half step, bit for bit, under both clock datums. Returns the assessment
/// under `ClockDatum::Unadjusted`.
fn assert_reproduces_the_existing_comparisons(
    broadcast: &BroadcastEphemeris,
    precise: &Sp3,
    satellites: &[GnssSatelliteId],
    epochs: &[EpochInputs],
    half: f64,
) -> PredictionQualityReport {
    let expected = compare(broadcast, precise, satellites, epochs, half).expect("compare");

    let first = epochs[0].broadcast_t_j2000_s;
    let last = epochs[epochs.len() - 1].broadcast_t_j2000_s;
    let span = PredictionSpan::new(first, last, STEP_S).expect("span");
    let times = span.epochs_j2000_s();
    assert_eq!(times.len(), epochs.len());
    for (time, epoch) in times.iter().zip(epochs) {
        assert_eq!(time.to_bits(), epoch.broadcast_t_j2000_s.to_bits());
    }

    let instants: Vec<Instant> = epochs
        .iter()
        .map(|epoch| Instant::from_julian_date(TimeScale::Gpst, epoch.precise))
        .collect();
    let source = BroadcastOrbit::new(broadcast, instants[0]).expect("broadcast source");
    let mut score_options = OrbitScoreOptions::new(vec![-1.0e6, 1.0e6]);
    score_options.epochs = ScoreEpochs::Instants(instants);
    score_options.triad = TriadVelocity::EarthFixed;
    score_options.velocity_half_step_s = half;

    let mut options = PredictionQualityOptions::default();
    options.triad = TriadVelocity::EarthFixed;
    options.velocity_half_step_s = half;
    // The orbit and clock statistics do not depend on the grid.
    options.grid = ReceiverGrid::equal_area(4, 8).expect("grid");

    let bits = |value: Option<f64>| value.map(f64::to_bits);
    let rms = |stats: Option<ErrorStats>| stats.map(|stats| stats.rms_m);
    let max = |stats: Option<ErrorStats>| stats.map(|stats| stats.max_abs_m);
    let mut unadjusted = None;
    for datum in [ClockDatum::EpochSystemMedian, ClockDatum::Unadjusted] {
        options.clock_datum = datum;
        score_options.clock_datum = datum;
        let report =
            assess_prediction(broadcast, precise, satellites, &span, &options).expect("assess");
        let scored =
            score_orbit(&source, precise, satellites, &score_options).expect("score orbit");
        assert_eq!(report.per_satellite.len(), satellites.len());
        for ((satellite, stats), orbit_score) in
            expected.per_satellite.iter().zip(&scored.per_satellite)
        {
            let ours = score(&report, *satellite);
            assert_coverage_closes(&ours.coverage);
            assert_eq!(ours.coverage.scored, stats.count, "{satellite}");
            assert_eq!(ours.epochs.len(), stats.count, "{satellite}");

            assert_eq!(
                bits(rms(ours.orbit_3d)),
                bits(stats.orbit_3d_rms_m),
                "{satellite}"
            );
            assert_eq!(
                bits(max(ours.orbit_3d)),
                bits(stats.orbit_3d_max_m),
                "{satellite}"
            );
            assert_eq!(
                bits(rms(ours.radial)),
                bits(stats.radial_rms_m),
                "{satellite}"
            );
            assert_eq!(
                bits(max(ours.radial)),
                bits(stats.radial_max_m),
                "{satellite}"
            );
            assert_eq!(
                bits(rms(ours.transverse)),
                bits(stats.along_rms_m),
                "{satellite}"
            );
            assert_eq!(
                bits(max(ours.transverse)),
                bits(stats.along_max_m),
                "{satellite}"
            );
            assert_eq!(
                bits(rms(ours.normal)),
                bits(stats.cross_rms_m),
                "{satellite}"
            );
            assert_eq!(
                bits(max(ours.normal)),
                bits(stats.cross_max_m),
                "{satellite}"
            );
            let (clock_rms, clock_max) = match datum {
                ClockDatum::Unadjusted => (stats.clock_rms_m, stats.clock_max_m),
                _ => (
                    stats.clock_datum_removed_rms_m,
                    stats.clock_datum_removed_max_m,
                ),
            };
            assert_eq!(
                bits(rms(ours.clock)),
                bits(clock_rms),
                "{satellite} {datum:?}"
            );
            assert_eq!(
                bits(max(ours.clock)),
                bits(clock_max),
                "{satellite} {datum:?}"
            );

            // The orbit score: every statistic, the means and the
            // signal-in-space range errors included.
            assert_eq!(orbit_score.satellite, *satellite);
            let bin = orbit_score.bins[0];
            assert_eq!(bin.count, ours.coverage.scored, "{satellite}");
            assert_eq!(bin.clock_count, ours.coverage.clocked, "{satellite}");
            assert_eq!(ours.radial, bin.radial, "{satellite}");
            assert_eq!(ours.transverse, bin.transverse, "{satellite}");
            assert_eq!(ours.normal, bin.normal, "{satellite}");
            assert_eq!(ours.orbit_3d, bin.orbit_3d, "{satellite}");
            assert_eq!(ours.sisre_orbit, bin.sisre_orbit, "{satellite}");
            assert_eq!(ours.clock, bin.clock, "{satellite} {datum:?}");
            assert_eq!(ours.sisre, bin.sisre, "{satellite} {datum:?}");
            assert_eq!(ours.sisre_weights, orbit_score.sisre_weights, "{satellite}");
            assert_eq!(ours.orbit_regime, orbit_score.orbit_regime, "{satellite}");
            if ours.coverage.scored > 0 {
                assert_eq!(ours.orbit_regime, Some(OrbitRegime::Meo));
                assert_eq!(
                    ours.sisre_weights,
                    SisreWeights::montenbruck_2018(GnssSystem::Gps, OrbitRegime::Meo)
                );
            }
        }
        unadjusted = Some(report);
    }
    unadjusted.expect("two datums")
}

// A broadcast ephemeris against a precise product on the Earth-fixed frame, at
// the broadcast comparison's epochs and velocity half step, reproduces the
// broadcast comparison bit for bit, and the orbit score of the same pair with
// its signal-in-space range errors: the same states, the same differences, the
// same folds.
#[test]
fn broadcast_against_precise_reproduces_the_existing_comparisons() {
    let broadcast = load_nav("nav/ESBC00DNK_R_20201770000_01D_MN.rnx");
    let precise = load_sp3("sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3");
    let (satellites, epochs, half) = golden_epochs();
    let report = assert_reproduces_the_existing_comparisons(
        &broadcast,
        &precise,
        &satellites,
        &epochs,
        half,
    );
    // The comparison is not empty: most of 31 satellites over 95 epochs, each
    // with a clock.
    let scored: usize = report.per_satellite.iter().map(|s| s.coverage.scored).sum();
    let clocked: usize = report
        .per_satellite
        .iter()
        .map(|s| s.coverage.clocked)
        .sum();
    assert!(scored > 2_000, "{scored}");
    assert_eq!(clocked, scored);
}

/// A predicted source and a truth source.
type Pair<'a> = (&'a dyn EphemerisSource, &'a dyn EphemerisSource);

/// The bits of a position and an optional clock.
fn state_bits((position, clock): ([f64; 3], Option<f64>)) -> ([u64; 3], Option<u64>) {
    (position.map(f64::to_bits), clock.map(f64::to_bits))
}

// The IGS final of 2026-04-30 states a position and no clock for G21 at each
// of its 11 records, and both for the other 30 satellites. The reads that
// return a position and a clock together have no state for G21; the read with
// an optional clock returns its position, from the parsed product, from both
// forms of its interpolant, through the two sources that wrap a product and
// through a staleness selection of it, and for a satellite with a clock the
// state of the other reads bit for bit.
//
// Assessed against the broadcast ephemeris of that day, G21 is scored on its
// orbit at every record, bit for bit as `compare` and `score_orbit` score it,
// with no clock term; the other satellites keep theirs. The assessment with
// the selection in place of the product, as truth or as the prediction, is
// that with the product, bit for bit.
#[test]
fn a_satellite_without_a_clock_is_scored_on_its_orbit() {
    let broadcast = load_nav(BROADCAST_DAY_120);
    let products = [load_sp3(FINAL_DAY_120_SP3)];
    let precise = &products[0];
    let (g05, g21) = (sat("G05"), sat("G21"));
    // 09:45 through 12:15 GPST, the records of the product.
    let seconds_of_day: Vec<f64> = (0..11).map(|k| 35_100.0 + STEP_S * f64::from(k)).collect();
    let first = DAY_120_J2000_S + seconds_of_day[0];
    let last = DAY_120_J2000_S + seconds_of_day[10];

    let interpolant = PreciseEphemerisInterpolant::from_sp3(precise);
    let store = precise
        .precise_interpolant_store_bytes()
        .expect("interpolant store");
    let mapped = MmapPreciseEphemerisInterpolant::from_bytes(&store).expect("mapped interpolant");
    let spp_source = RinexSppSource::new(precise);
    let declared = DeclaredScenarioSource::new(
        precise,
        ScenarioExternalProduct {
            kind: ScenarioExternalProductKind::Sp3,
            product_id: FINAL_DAY_120_SP3.to_string(),
            content_digest: "unverified".to_string(),
        },
    );
    let selection = select_sp3_over_range(&products, first, last, StalenessPolicy::default())
        .expect("selection");
    assert_eq!(selection.metadata().kind, DegradationKind::Exact);
    for &seconds in &seconds_of_day {
        let t = DAY_120_J2000_S + seconds;
        let record = precise.position_at_j2000_seconds(g21, t).expect("position");
        assert_eq!(record.clock_s, None);
        let parsed = record.position.as_array();
        let sources: [(&dyn EphemerisSource, [f64; 3]); 6] = [
            (precise, parsed),
            (&spp_source, parsed),
            (&declared, parsed),
            (&selection, parsed),
            (
                &interpolant,
                interpolant
                    .position_at_j2000_seconds(g21, t)
                    .expect("position")
                    .position
                    .as_array(),
            ),
            (
                &mapped,
                mapped
                    .position_at_j2000_seconds(g21, t)
                    .expect("position")
                    .position
                    .as_array(),
            ),
        ];
        for (source, position) in sources {
            assert_eq!(source.position_clock_at_j2000_s(g21, t), None);
            assert!(source
                .try_position_clock_group_delay_selected_at_j2000_s(g21, t, t)
                .expect("read")
                .is_none());
            let state = source
                .try_position_optional_clock_selected_at_j2000_s(g21, t, t)
                .expect("read")
                .expect("position");
            assert_eq!(state_bits(state.value), state_bits((position, None)));

            // A satellite with a clock: the state of the other read.
            let (position, clock, _) = source
                .try_position_clock_group_delay_selected_at_j2000_s(g05, t, t)
                .expect("read")
                .expect("state")
                .value;
            let state = source
                .try_position_optional_clock_selected_at_j2000_s(g05, t, t)
                .expect("read")
                .expect("state");
            assert_eq!(state_bits(state.value), state_bits((position, Some(clock))));
        }
    }
    // A broadcast store has a clock wherever it has a position, and is read
    // through its position and clock.
    let t = DAY_120_J2000_S + seconds_of_day[0];
    let (position, clock) = broadcast
        .position_clock_at_j2000_s(g21, t)
        .expect("broadcast state");
    assert_eq!(
        broadcast
            .try_position_optional_clock_selected_at_j2000_s(g21, t, t)
            .expect("read")
            .map(|state| state_bits(state.value)),
        Some(state_bits((position, Some(clock))))
    );

    let half = 0.5;
    let split = |seconds: f64| {
        JulianDateSplit::new(JD_2026_04_30, seconds / 86_400.0).expect("valid split")
    };
    let epochs: Vec<EpochInputs> = seconds_of_day
        .iter()
        .map(|&seconds| EpochInputs {
            broadcast_t_j2000_s: DAY_120_J2000_S + seconds,
            precise: split(seconds),
            precise_plus: split(seconds + half),
            precise_minus: split(seconds - half),
        })
        .collect();
    let satellites = precise.satellites();
    assert_eq!(satellites.len(), 31);
    let report =
        assert_reproduces_the_existing_comparisons(&broadcast, precise, satellites, &epochs, half);

    let clockless = score(&report, g21);
    let coverage = clockless.coverage;
    assert_eq!(
        (coverage.epochs, coverage.scored, coverage.clocked),
        (11, 11, 0)
    );
    assert_eq!((coverage.truth_missing, coverage.predicted_missing), (0, 0));
    assert_eq!(clockless.clock, None);
    assert_eq!(clockless.sisre, None);
    assert_eq!(clockless.line_of_sight, None);
    // A broadcast orbit against a final one: decimeters to meters.
    let orbit_3d = clockless.orbit_3d.expect("orbit");
    assert!((0.1..5.0).contains(&orbit_3d.rms_m), "{orbit_3d:?}");
    assert!(clockless.sisre_orbit.expect("SISRE").rms_m < orbit_3d.rms_m);
    let stats = clockless.line_of_sight_orbit.expect("span");
    assert!(stats.range_max_abs_m > 0.0 && stats.range_max_abs_m <= orbit_3d.max_abs_m * 1.000_01);
    for epoch in &clockless.epochs {
        assert_eq!(epoch.clock_m, None);
        assert_eq!(epoch.clock_rate_m_s, None);
        assert_eq!(epoch.sisre_m, None);
        assert_eq!(epoch.line_of_sight, None);
        assert!(epoch.line_of_sight_orbit.is_some());
    }

    // The satellites with a clock in both keep every clock term.
    let mut clocked = 0;
    for score in &report.per_satellite {
        if score.satellite == g21 || score.coverage.scored == 0 {
            continue;
        }
        clocked += 1;
        assert_eq!(
            score.coverage.clocked, score.coverage.scored,
            "{}",
            score.satellite
        );
        assert!(score.line_of_sight.is_some(), "{}", score.satellite);
    }
    assert!(clocked >= 20, "{clocked}");

    // The selection in place of the product, as truth and as the prediction:
    // the same assessment bit for bit, G21 scored at every record. `Debug`
    // writes each `f64` as the shortest decimal that reads back to its bits.
    let span = PredictionSpan::new(first, last, STEP_S).expect("span");
    let mut options = PredictionQualityOptions::default();
    options.grid = ReceiverGrid::equal_area(4, 8).expect("grid");
    let cases: [(Pair, Pair); 2] = [
        ((&broadcast, &selection), (&broadcast, precise)),
        ((&selection, &broadcast), (precise, &broadcast)),
    ];
    for ((predicted, truth), (product_predicted, product_truth)) in cases {
        let selected =
            assess_prediction(predicted, truth, satellites, &span, &options).expect("assess");
        let direct = assess_prediction(
            product_predicted,
            product_truth,
            satellites,
            &span,
            &options,
        )
        .expect("assess");
        assert_eq!(format!("{selected:?}"), format!("{direct:?}"));
        let coverage = score(&selected, g21).coverage;
        assert_eq!((coverage.scored, coverage.clocked), (11, 0));
    }
}

// The COD final of 2020-06-25 ends with a record at 24:00 that has a position
// and no clock for every satellite. With that record added to the epochs of
// the broadcast comparison, each satellite the broadcast ephemeris reaches
// there is scored at it on its orbit, and every statistic stays that of
// `compare` and `score_orbit` bit for bit: one more orbit difference than
// clock differences.
#[test]
fn a_record_without_clocks_is_scored_on_its_orbit() {
    let broadcast = load_nav("nav/ESBC00DNK_R_20201770000_01D_MN.rnx");
    let precise = load_sp3("sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3");
    let (satellites, mut epochs, half) = golden_epochs();
    assert_eq!(half, 450.0);
    let last = epochs[epochs.len() - 1];
    // 24:00, and 450 s either side of it.
    let split = |day: f64, seconds: f64| {
        JulianDateSplit::new(JD_2020_06_25 + day, seconds / 86_400.0).expect("valid split")
    };
    epochs.push(EpochInputs {
        broadcast_t_j2000_s: last.broadcast_t_j2000_s + STEP_S,
        precise: split(0.0, 86_400.0),
        precise_plus: split(1.0, 450.0),
        precise_minus: split(0.0, 85_950.0),
    });
    let report = assert_reproduces_the_existing_comparisons(
        &broadcast,
        &precise,
        &satellites,
        &epochs,
        half,
    );

    let mut at_last_record = 0;
    for score in &report.per_satellite {
        let Some(epoch) = score.epochs.last().filter(|epoch| epoch.epoch_index == 95) else {
            continue;
        };
        at_last_record += 1;
        let t = epoch.t_j2000_s;
        let record = precise
            .position_at_j2000_seconds(score.satellite, t)
            .expect("position");
        assert_eq!(record.clock_s, None, "{}", score.satellite);
        assert_eq!(epoch.clock_m, None, "{}", score.satellite);
        assert_eq!(epoch.sisre_m, None);
        assert_eq!(epoch.line_of_sight, None);
        assert!(epoch.line_of_sight_orbit.is_some());
        assert!(
            epoch.orbit_3d_m > 0.0 && epoch.orbit_3d_m < 10.0,
            "{}",
            score.satellite
        );
        assert_eq!(score.coverage.clocked, score.coverage.scored - 1);
    }
    assert!(at_last_record >= 20, "{at_last_record}");
}

/// The 13 final record epochs for every satellite of the final product, the
/// ultra-rapid issued 2026-05-11 18:00 against the final.
fn ultra_rapid_report(options: &PredictionQualityOptions) -> PredictionQualityReport {
    let predicted = load_sp3(ULTRA_RAPID_1800);
    let truth = load_sp3(FINAL_SP3);
    assess_prediction(
        &predicted,
        &truth,
        truth.satellites(),
        &final_span(),
        options,
    )
    .expect("assess")
}

// The default frame is `rtn_components` of the inertial velocity
// `v + omega x r`, with `v` the centered difference of the truth positions
// over one second: formed here from the products' own states. The final
// product extrapolates half a second outside its first and last
// records here, so the difference is centered at every record.
#[test]
fn the_default_frame_is_the_qsw_projection_of_the_truth_state() {
    let predicted = load_sp3(ULTRA_RAPID_1800);
    let truth = load_sp3(FINAL_SP3);
    let options = truth.interpolation_options().with_extrapolate(true);
    let truth = truth.with_interpolation_options(options);
    let report = ultra_rapid_report(&PredictionQualityOptions::default());
    assert_eq!(report.epochs_j2000_s.len(), 13);
    assert_eq!(report.per_satellite.len(), 32);
    let position = |product: &Sp3, satellite, t: f64| {
        product
            .position_at_j2000_seconds(satellite, t)
            .ok()
            .map(|state| state.position.as_array())
    };
    for score in &report.per_satellite {
        assert_coverage_closes(&score.coverage);
        assert_eq!(score.coverage.scored, 13, "{}", score.satellite);
        for epoch in &score.epochs {
            let t = epoch.t_j2000_s;
            assert_eq!(t, report.epochs_j2000_s[epoch.epoch_index]);
            let r = position(&truth, score.satellite, t).expect("truth");
            let p = position(&predicted, score.satellite, t).expect("predicted");
            let plus = position(&truth, score.satellite, t + 0.5).expect("truth after");
            let minus = position(&truth, score.satellite, t - 0.5).expect("truth before");
            let v: [f64; 3] = std::array::from_fn(|i| plus[i] - minus[i]);
            let d: [f64; 3] = std::array::from_fn(|i| p[i] - r[i]);
            let inertial = inertial_velocity_from_earth_fixed(r, v).expect("inertial velocity");
            let expected = rtn_components(d, r, inertial).expect("components");
            assert_eq!(epoch.components, expected, "{} {t}", score.satellite);
            assert_eq!(
                epoch.components.radial_m.to_bits(),
                expected.radial_m.to_bits()
            );
            let length = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            assert_eq!(epoch.orbit_3d_m.to_bits(), length.to_bits());
        }
    }
}

// On the Earth-fixed frame the orbit statistics of two SP3 products are those
// of `score_orbit` bit for bit. The clock statistics differ by the difference
// of the two relativistic terms, which this module adds to each product clock
// and `score_orbit` leaves out of both: `2 (r_p . v_p - r_t . v_t) / c`
// meters, below 2 (2.7e7 m * 1e-3 m/s + 1 m * 3.9e3 m/s) / c = 2e-4 m for
// orbits within a meter and a millimeter per second of each other.
#[test]
fn two_sp3_products_reproduce_the_orbit_score() {
    let predicted = load_sp3(ULTRA_RAPID_1800);
    let truth = load_sp3(FINAL_SP3);
    let cutoff = Instant::from_julian_date(
        TimeScale::Gpst,
        JulianDateSplit::new(JD_2026_05_12, 0.75).expect("valid split"),
    );
    let source = PredictedSp3::with_cutoff(&predicted, cutoff).expect("cut-off");
    let mut score_options = OrbitScoreOptions::new(vec![0.0, 86_400.0]);
    score_options.triad = TriadVelocity::EarthFixed;

    let mut options = PredictionQualityOptions::default();
    options.triad = TriadVelocity::EarthFixed;
    options.grid = ReceiverGrid::equal_area(4, 8).expect("grid");
    for datum in [ClockDatum::EpochSystemMedian, ClockDatum::Unadjusted] {
        options.clock_datum = datum;
        score_options.clock_datum = datum;
        let report = ultra_rapid_report(&options);
        let scored =
            score_orbit(&source, &truth, truth.satellites(), &score_options).expect("score orbit");
        for (ours, theirs) in report.per_satellite.iter().zip(&scored.per_satellite) {
            assert_eq!(ours.satellite, theirs.satellite);
            let bin = theirs.bins[0];
            assert_eq!(bin.count, 13);
            assert_eq!(ours.radial, bin.radial);
            assert_eq!(ours.transverse, bin.transverse);
            assert_eq!(ours.normal, bin.normal);
            assert_eq!(ours.orbit_3d, bin.orbit_3d);
            assert_eq!(ours.sisre_orbit, bin.sisre_orbit);
            assert_eq!(ours.coverage.clocked, bin.clock_count);
            for (ours, theirs) in [(ours.clock, bin.clock), (ours.sisre, bin.sisre)] {
                let (ours, theirs) = (ours.expect("clock"), theirs.expect("clock"));
                close(ours.rms_m, theirs.rms_m, 2.0e-4, "RMS");
                close(ours.mean_m, theirs.mean_m, 2.0e-4, "mean");
                close(ours.max_abs_m, theirs.max_abs_m, 2.0e-4, "max");
            }
        }
    }
}

/// Where the rates of an epoch are differenced: half a second either side of
/// it, and from the epoch itself at the first and last epoch of the span.
fn rate_instants(epoch_index: usize, epoch_count: usize, t: f64) -> (f64, f64) {
    (
        if epoch_index == 0 { t } else { t - 0.5 },
        if epoch_index + 1 == epoch_count {
            t
        } else {
            t + 0.5
        },
    )
}

/// The orbit-only range and range-rate errors of one satellite at one epoch
/// for every receiver of `grid` that sees the truth position, formed apart
/// from the module and linearized in the position difference `d`:
///
/// ```text
/// range error      = e . d + omega_e (d_x u_y - d_y u_x) / c
/// range-rate error = e . d_dot + (d . v - (e . d)(e . v)) / rho
///                    + omega_e (d_dot_x u_y - d_dot_y u_x) / c
/// ```
///
/// with `e` the truth line of sight, `rho` the truth range, `v` the truth
/// velocity and `d_dot` the rate of `d`, both differenced over
/// `rate_instants`, and the elevation from `azimuth_elevation_rtklib`. The
/// second term of the rate is the turning of the line of sight,
/// `e_dot . d`.
fn linearized_errors(
    predicted: &Sp3,
    truth: &Sp3,
    satellite: GnssSatelliteId,
    (t, minus, plus): (f64, f64, f64),
    grid: &ReceiverGrid,
    mask_rad: f64,
) -> (Vec<f64>, Vec<f64>) {
    let position = |product: &Sp3, at: f64| {
        product
            .position_at_j2000_seconds(satellite, at)
            .expect("state")
            .position
            .as_array()
    };
    let difference = |at: f64| -> [f64; 3] {
        let (p, r) = (position(predicted, at), position(truth, at));
        std::array::from_fn(|i| p[i] - r[i])
    };
    let earth = OMEGA_E_DOT_RAD_S / C_M_S;
    let r = position(truth, t);
    let d = difference(t);
    let (d_plus, d_minus) = (difference(plus), difference(minus));
    let (r_plus, r_minus) = (position(truth, plus), position(truth, minus));
    let d_dot: [f64; 3] = std::array::from_fn(|i| (d_plus[i] - d_minus[i]) / (plus - minus));
    let v: [f64; 3] = std::array::from_fn(|i| (r_plus[i] - r_minus[i]) / (plus - minus));
    let mut ranges = Vec::new();
    let mut rates = Vec::new();
    for receiver in grid.positions_ecef_m() {
        let [_, elevation] = azimuth_elevation_rtklib(receiver, r);
        if elevation < mask_rad {
            continue;
        }
        let to_satellite: [f64; 3] = std::array::from_fn(|i| r[i] - receiver[i]);
        let rho = dot3(to_satellite, to_satellite).sqrt();
        let e = to_satellite.map(|c| c / rho);
        ranges.push(dot3(e, d) + earth * (d[0] * receiver[1] - d[1] * receiver[0]));
        rates.push(
            dot3(e, d_dot)
                + (dot3(d, v) - dot3(e, d) * dot3(e, v)) / rho
                + earth * (d_dot[0] * receiver[1] - d_dot[1] * receiver[0]),
        );
    }
    (ranges, rates)
}

fn plain_rms(values: &[f64]) -> f64 {
    (values.iter().map(|v| v * v).sum::<f64>() / values.len() as f64).sqrt()
}

fn plain_max(values: &[f64]) -> f64 {
    values.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
}

// The grid statistics of the ultra-rapid against the final, at every record
// and two masks, against the same statistics formed receiver by receiver from
// `linearized_errors`.
//
// The position differences are below 0.2 m and their rates below 1e-3 m/s.
// Range: the range difference is the projection `e . d` to `|d|^2 / (2 rho)`,
// 1e-9 m, and each `geodist` range is within a unit in the last place of
// 2.7e7 m, 3.7e-9 m: 2e-8 m between the two. Range rate: the difference of
// the two range rates is the linearized rate to
// `(|d| / rho) (|d_dot| + |d| |v| / rho)`, 1e-11 m/s: 1e-10 m/s between the
// two.
#[test]
fn grid_statistics_follow_the_line_of_sight_geometry() {
    let predicted = load_sp3(ULTRA_RAPID_1800);
    let truth = load_sp3(FINAL_SP3);
    let satellites = [sat("G05"), sat("G13"), sat("G21"), sat("G30")];
    let mut options = PredictionQualityOptions::default();
    for mask_deg in [0.0, 10.0] {
        options.elevation_mask_deg = mask_deg;
        let mask_rad = mask_deg * (std::f64::consts::PI / 180.0);
        let report = assess_prediction(
            &predicted,
            &truth,
            truth.satellites(),
            &final_span(),
            &options,
        )
        .expect("assess");
        for satellite in satellites {
            let score = score(&report, satellite);
            assert_eq!(score.epochs.len(), 13);
            for epoch in &score.epochs {
                assert!(epoch.orbit_3d_m < 0.2, "{satellite}");
                let t = epoch.t_j2000_s;
                let (minus, plus) = rate_instants(epoch.epoch_index, 13, t);
                let (ranges, rates) = linearized_errors(
                    &predicted,
                    &truth,
                    satellite,
                    (t, minus, plus),
                    &options.grid,
                    mask_rad,
                );
                let label = format!("{satellite} epoch {} mask {mask_deg}", epoch.epoch_index);
                let orbit = epoch.line_of_sight_orbit.expect("visible");
                assert_eq!(orbit.count, ranges.len(), "{label}");
                close(orbit.range_max_abs_m, plain_max(&ranges), 2.0e-8, &label);
                close(orbit.range_rms_m, plain_rms(&ranges), 2.0e-8, &label);
                close(
                    orbit.range_rate_max_abs_m_s,
                    plain_max(&rates),
                    1.0e-10,
                    &label,
                );
                close(orbit.range_rate_rms_m_s, plain_rms(&rates), 1.0e-10, &label);
                // The orbit rate errors are resolved: far above the tolerance.
                assert!(orbit.range_rate_max_abs_m_s > 1.0e-7, "{label}");

                // With the clock: the same errors less the clock difference
                // and its rate.
                let (clock_m, clock_rate_m_s) = (
                    epoch.clock_m.expect("clock"),
                    epoch.clock_rate_m_s.expect("clock rate"),
                );
                let less = |values: &[f64], offset: f64| -> Vec<f64> {
                    values.iter().map(|v| v - offset).collect()
                };
                let stats = epoch.line_of_sight.expect("clocked");
                assert_eq!(stats.count, ranges.len(), "{label}");
                let (ranges, rates) = (less(&ranges, clock_m), less(&rates, clock_rate_m_s));
                close(stats.range_max_abs_m, plain_max(&ranges), 2.0e-8, &label);
                close(stats.range_rms_m, plain_rms(&ranges), 2.0e-8, &label);
                close(
                    stats.range_rate_max_abs_m_s,
                    plain_max(&rates),
                    1.0e-10,
                    &label,
                );
                close(stats.range_rate_rms_m_s, plain_rms(&rates), 1.0e-10, &label);
            }
            // A 10 degree mask leaves fewer receivers than the horizon.
            let count = score.line_of_sight.expect("span").count;
            if mask_deg == 0.0 {
                assert!((12_600..13_000).contains(&count), "{satellite} {count}");
            } else {
                assert!((9_700..10_300).contains(&count), "{satellite} {count}");
            }
        }
    }
}

// The clock rate of each product is the slope of its clock between records,
// taken inside the span at its first and last epoch, where the final product
// has no record beyond and holds its clock constant.
#[test]
fn clock_rates_are_the_slopes_between_records() {
    let predicted = load_sp3(ULTRA_RAPID_1800);
    let truth = load_sp3(FINAL_SP3);
    let mut options = PredictionQualityOptions::default();
    options.clock_datum = ClockDatum::Unadjusted;
    options.grid = ReceiverGrid::equal_area(4, 8).expect("grid");
    let report = assess_prediction(
        &predicted,
        &truth,
        truth.satellites(),
        &final_span(),
        &options,
    )
    .expect("assess");
    let clock = |product: &Sp3, satellite, t: f64| {
        product
            .position_at_j2000_seconds(satellite, t)
            .expect("state")
            .clock_s
            .expect("clock")
    };
    let mut edge_slopes = Vec::new();
    for score in &report.per_satellite {
        for epoch in &score.epochs {
            let t = epoch.t_j2000_s;
            // The slope of the record interval inside the span at the ends,
            // the mean of the two adjacent slopes between.
            let slope = |product: &Sp3, from: f64, to: f64| {
                (clock(product, score.satellite, to) - clock(product, score.satellite, from))
                    / (to - from)
            };
            let slopes = |product: &Sp3| match epoch.epoch_index {
                0 => slope(product, t, t + STEP_S),
                12 => slope(product, t - STEP_S, t),
                _ => 0.5 * (slope(product, t - STEP_S, t) + slope(product, t, t + STEP_S)),
            };
            let expected = (slopes(&predicted) - slopes(&truth)) * C_M_S;
            // Each clock also carries the relativistic term RTKLIB `peph2pos`
            // forms from a velocity over 1 ms. The two products share its rate
            // to 1e-9 m/s, but the positions it is differenced from are
            // interpolated to about 4e-9 m, which is `2 r dv / c` = 1e-6 m of
            // clock in each term; over the half second to a second the rate is
            // differenced over, in two products, that is up to 6e-6 m/s.
            close(
                epoch.clock_rate_m_s.expect("clock rate"),
                expected,
                1.0e-5,
                &format!("{} epoch {}", score.satellite, epoch.epoch_index),
            );
            if matches!(epoch.epoch_index, 0 | 12) {
                edge_slopes.push(
                    slope(
                        &truth,
                        t.min(t_inside(epoch.epoch_index, t)),
                        t.max(t_inside(epoch.epoch_index, t)),
                    )
                    .abs()
                        * C_M_S,
                );
            }
        }
    }
    // A difference centered across the first or last record would be off by
    // half the slope of the final clock there, which for most satellites is
    // far above the tolerance.
    edge_slopes.sort_by(f64::total_cmp);
    assert_eq!(edge_slopes.len(), 64);
    assert!(edge_slopes[32] > 1.0e-4, "{}", edge_slopes[32]);
}

/// The record next to the first or last record of the final product, inside
/// it.
fn t_inside(epoch_index: usize, t: f64) -> f64 {
    if epoch_index == 0 {
        t + STEP_S
    } else {
        t - STEP_S
    }
}

// With a 0 degree mask the unweighted mean over the grid is the global
// average the SISRE weights are defined by: at every record of every
// satellite the grid root mean square is within 3 percent of the SISRE, orbit
// only and with the clock. The 3 percent is the quadrature of a 5 degree grid
// over a cap whose along-track and cross-track weight is largest at its edge.
// The largest range error is at least the root mean square and no larger than
// the position difference, which the line of sight projects.
#[test]
fn the_grid_average_is_the_signal_in_space_range_error() {
    let report = ultra_rapid_report(&PredictionQualityOptions::default());
    let mut compared = 0;
    for score in &report.per_satellite {
        assert_coverage_closes(&score.coverage);
        assert_eq!(score.coverage.scored, 13);
        assert_eq!(score.coverage.clocked, 13);
        for epoch in &score.epochs {
            let label = format!("{} epoch {}", score.satellite, epoch.epoch_index);
            let orbit = epoch.line_of_sight_orbit.expect("visible");
            let stats = epoch.line_of_sight.expect("clocked");
            assert!(
                (960..=1_010).contains(&orbit.count),
                "{label} {}",
                orbit.count
            );
            assert!(orbit.range_max_abs_m >= orbit.range_rms_m, "{label}");
            assert!(stats.range_max_abs_m >= stats.range_rms_m, "{label}");
            assert!(
                orbit.range_max_abs_m <= epoch.orbit_3d_m * (1.0 + 1.0e-5),
                "{label}"
            );
            if epoch.sisre_orbit_m > 1.0e-3 {
                close(
                    orbit.range_rms_m,
                    epoch.sisre_orbit_m,
                    0.03 * epoch.sisre_orbit_m,
                    &label,
                );
                compared += 1;
            }
            let sisre_m = epoch.sisre_m.expect("clocked");
            if sisre_m > 1.0e-3 {
                close(stats.range_rms_m, sisre_m, 0.03 * sisre_m, &label);
            }
        }

        // An IGS ultra-rapid 6 to 9 hours into its prediction: centimeters of
        // orbit, decimeters of clock (2 m for one satellite), so thousandths
        // of a C/A chip and a millihertz at L1.
        let orbit_3d = score.orbit_3d.expect("orbit");
        assert!(
            (0.005..0.15).contains(&orbit_3d.rms_m),
            "{}",
            score.satellite
        );
        assert!(
            score.clock.expect("clock").rms_m < 3.0,
            "{}",
            score.satellite
        );
        let stats = score.line_of_sight.expect("span");
        assert!(stats.range_max_abs_m < 4.0, "{}", score.satellite);
        assert!(stats.code_phase_max_abs_chips < 0.02, "{}", score.satellite);
        assert!(stats.doppler_max_abs_hz < 0.005, "{}", score.satellite);
        assert!(stats.doppler_max_abs_hz > 1.0e-5, "{}", score.satellite);
    }
    assert!(compared > 350, "{compared}");
}

// An SP3 prediction against a broadcast ephemeris as truth: the 13 satellites
// the ZIM2 navigation file of 2026-05-13 has usable records for. The broadcast
// position is the antenna phase centre and the SP3 position the centre of
// mass, 0.5 to 2.2 m farther from the Earth for these satellites, so the
// radial mean is that offset; the orbit and clock otherwise differ by the
// broadcast accuracy of about a meter. Exchanging the two sources negates the
// differences.
#[test]
fn a_precise_prediction_against_a_broadcast_truth() {
    let precise = load_sp3(ULTRA_RAPID_1800);
    let broadcast = load_nav(BROADCAST_2026);
    assert_eq!(precise.query_time_scale(), Some(TimeScale::Gpst));
    assert_eq!(broadcast.query_time_scale(), Some(TimeScale::Gpst));
    let satellites = precise.satellites();
    let mut options = PredictionQualityOptions::default();
    options.clock_datum = ClockDatum::Unadjusted;
    let forward = assess_prediction(&precise, &broadcast, satellites, &final_span(), &options)
        .expect("assess");
    let backward = assess_prediction(&broadcast, &precise, satellites, &final_span(), &options)
        .expect("assess");

    let mut scored = 0;
    for (ours, exchanged) in forward.per_satellite.iter().zip(&backward.per_satellite) {
        assert_coverage_closes(&ours.coverage);
        assert_coverage_closes(&exchanged.coverage);
        assert_eq!(ours.coverage.scored, exchanged.coverage.scored);
        if ours.coverage.scored == 0 {
            // The navigation file has nothing usable for the satellite.
            assert_eq!(ours.coverage.truth_missing, 13, "{}", ours.satellite);
            assert_eq!(exchanged.coverage.predicted_missing, 13);
            assert_eq!(ours.radial, None);
            assert_eq!(ours.line_of_sight_orbit, None);
            continue;
        }
        scored += 1;
        assert_eq!(ours.coverage.scored, 13, "{}", ours.satellite);
        assert_eq!(ours.coverage.clocked, 13, "{}", ours.satellite);
        let radial = ours.radial.expect("radial");
        assert!(
            (0.4..2.4).contains(&radial.mean_m),
            "{} {radial:?}",
            ours.satellite
        );
        let orbit_3d = ours.orbit_3d.expect("orbit");
        assert!(
            (0.4..3.0).contains(&orbit_3d.rms_m),
            "{} {orbit_3d:?}",
            ours.satellite
        );
        assert!(ours.clock.expect("clock").rms_m < 1.5, "{}", ours.satellite);
        let stats = ours.line_of_sight.expect("span");
        assert!(
            (0.3..4.0).contains(&stats.range_max_abs_m),
            "{}",
            ours.satellite
        );
        assert!(stats.code_phase_max_abs_chips < 0.014, "{}", ours.satellite);
        assert!(stats.doppler_max_abs_hz < 0.01, "{}", ours.satellite);

        for (a, b) in ours.epochs.iter().zip(&exchanged.epochs) {
            assert_eq!(a.epoch_index, b.epoch_index);
            assert_eq!(a.orbit_3d_m.to_bits(), b.orbit_3d_m.to_bits());
            assert_eq!(
                a.clock_m.map(f64::to_bits),
                b.clock_m.map(|clock_m| (-clock_m).to_bits())
            );
            assert_eq!(
                a.clock_rate_m_s.map(f64::to_bits),
                b.clock_rate_m_s.map(|rate| (-rate).to_bits())
            );
            // The frames of the two orbits are within 1e-7 rad of each other.
            close(
                a.components.radial_m,
                -b.components.radial_m,
                1.0e-6,
                "radial",
            );
        }
    }
    assert_eq!(scored, 13);

    // Referred to the median of the 13, one satellite is the datum at an
    // epoch and the clock differences shrink.
    options.clock_datum = ClockDatum::EpochSystemMedian;
    let referred = assess_prediction(&precise, &broadcast, satellites, &final_span(), &options)
        .expect("assess");
    let mean_square = |report: &PredictionQualityReport| {
        report
            .per_satellite
            .iter()
            .filter_map(|score| score.clock)
            .map(|clock| clock.rms_m * clock.rms_m)
            .sum::<f64>()
    };
    assert!(mean_square(&referred) < mean_square(&forward));
    for (referred, raw) in referred.per_satellite.iter().zip(&forward.per_satellite) {
        assert_eq!(referred.orbit_3d, raw.orbit_3d);
        assert_eq!(referred.line_of_sight_orbit, raw.line_of_sight_orbit);
    }
}

// Two consecutive ultra-rapid issues over the records both hold, 22:45 to
// 04:15: the later issue, six hours newer, against the earlier. The measure is
// the largest difference over the overlap, the same as the largest of the
// assessment of one against the other.
#[test]
fn continuity_of_two_ultra_rapid_issues() {
    let earlier = load_sp3(ULTRA_RAPID_1800);
    let later = load_sp3(ULTRA_RAPID_0000);
    let satellites = earlier.satellites();
    let options = PredictionQualityOptions::default();
    let start = FINAL_START_J2000_S - 5.0 * STEP_S;
    let end = FINAL_START_J2000_S + 17.0 * STEP_S;
    let span = PredictionSpan::new(start, end, STEP_S).expect("span");
    let report =
        prediction_continuity(&earlier, &later, satellites, &span, &options).expect("continuity");
    let assessed =
        assess_prediction(&later, &earlier, satellites, &span, &options).expect("assess");
    assert_eq!(report.epochs_j2000_s.len(), 23);
    assert_eq!(report.per_satellite.len(), 32);
    for (continuity, score) in report.per_satellite.iter().zip(&assessed.per_satellite) {
        let satellite = continuity.satellite;
        assert_eq!(satellite, score.satellite);
        assert_eq!(continuity.overlap_epochs, 23, "{satellite}");
        assert_eq!(continuity.overlap_start_j2000_s, Some(start));
        assert_eq!(continuity.overlap_end_j2000_s, Some(end));
        let largest = |value: fn(&PredictionEpochQuality) -> f64| {
            score.epochs.iter().map(value).fold(0.0_f64, f64::max)
        };
        assert_eq!(
            continuity.orbit_3d_max_m,
            Some(largest(|epoch| epoch.orbit_3d_m))
        );
        assert_eq!(
            continuity.clock_max_abs_m,
            Some(largest(|epoch| epoch.clock_m.expect("clock").abs()))
        );
        let stats = continuity.line_of_sight.expect("overlap");
        assert_eq!(
            stats.range_max_abs_m,
            largest(|epoch| epoch.line_of_sight.expect("clocked").range_max_abs_m)
        );
        assert_eq!(
            stats.doppler_max_abs_hz,
            largest(|epoch| epoch.line_of_sight.expect("clocked").doppler_max_abs_hz)
        );
        assert_eq!(continuity.line_of_sight, score.line_of_sight);
        assert_eq!(continuity.line_of_sight_orbit, score.line_of_sight_orbit);

        // Two issues six hours apart: centimeters of orbit, up to 2 m of
        // clock.
        let orbit = continuity.orbit_3d_max_m.expect("orbit");
        assert!((0.01..0.3).contains(&orbit), "{satellite} {orbit}");
        assert!(
            continuity.clock_max_abs_m.expect("clock") < 5.0,
            "{satellite}"
        );
        assert!(stats.code_phase_max_abs_chips < 0.02, "{satellite}");
        assert!(stats.doppler_max_abs_hz < 0.01, "{satellite}");
    }

    // The position and clock measures do not depend on the order.
    let exchanged =
        prediction_continuity(&later, &earlier, satellites, &span, &options).expect("continuity");
    for (a, b) in report.per_satellite.iter().zip(&exchanged.per_satellite) {
        assert_eq!(a.orbit_3d_max_m, b.orbit_3d_max_m);
        close(
            a.clock_max_abs_m.expect("clock"),
            b.clock_max_abs_m.expect("clock"),
            1.0e-9,
            "clock",
        );
    }

    // An SP3 product returns a state up to 900 s outside its records. A span
    // from the first record of the later issue, an hour before the first of
    // the earlier, finds the overlap one epoch before that first record, on a
    // position extrapolated from the earlier issue's interpolant.
    let wide_start = FINAL_START_J2000_S - 9.0 * STEP_S;
    let wide = PredictionSpan::new(wide_start, end, STEP_S).expect("span");
    let wide_report =
        prediction_continuity(&earlier, &later, satellites, &wide, &options).expect("continuity");
    for (wide, inside) in wide_report.per_satellite.iter().zip(&report.per_satellite) {
        assert_eq!(wide.overlap_epochs, 24);
        assert_eq!(wide.overlap_start_j2000_s, Some(start - STEP_S));
        assert!(wide.orbit_3d_max_m >= inside.orbit_3d_max_m);
    }
}

// The line-of-sight statistics have no reference implementation. These bits
// are a regression lock on the values
// `grid_statistics_follow_the_line_of_sight_geometry` derives to 2e-8 m and
// 1e-10 m/s from the public geometry functions: G05 over the three hours of
// the final product on the default grid and mask, the ultra-rapid issued
// 2026-05-11 18:00 against the final, and the two ultra-rapid issues against
// each other over 22:45 to 04:15.
#[test]
fn line_of_sight_statistics_regression_lock() {
    let options = PredictionQualityOptions::default();
    let report = ultra_rapid_report(&options);
    let g05 = score(&report, sat("G05"));
    let bits = |stats: LineOfSightErrorStats| {
        (
            stats.count,
            [
                stats.range_max_abs_m.to_bits(),
                stats.range_rms_m.to_bits(),
                stats.range_rate_max_abs_m_s.to_bits(),
                stats.range_rate_rms_m_s.to_bits(),
            ],
        )
    };
    // 0.4188 m and 0.3274 m; 9.904e-5 m/s and 4.915e-5 m/s.
    assert_eq!(
        bits(g05.line_of_sight.expect("span")),
        (
            12_827,
            [
                0x3fda_cde8_8802_0bd0,
                0x3fd4_f39e_59f2_be99,
                0x3f19_f653_29a0_2858,
                0x3f09_c52f_1b58_82ee,
            ]
        )
    );
    // 0.02851 m and 0.01231 m; 1.567e-4 m/s and 4.249e-5 m/s.
    assert_eq!(
        bits(g05.line_of_sight_orbit.expect("span")),
        (
            12_827,
            [
                0x3f9d_3174_c000_0000,
                0x3f89_3596_1a4a_8968,
                0x3f24_89d7_aa00_0000,
                0x3f06_4734_689e_fdbe,
            ]
        )
    );
    let stats = g05.line_of_sight.expect("span");
    // 0.4188 m is 1.429e-3 chips of C/A code; 9.904e-5 m/s is 5.204e-4 Hz at L1.
    close(stats.code_phase_max_abs_chips, 1.429_16e-3, 1.0e-8, "chips");
    close(stats.doppler_max_abs_hz, 5.204_48e-4, 1.0e-9, "Doppler");

    let earlier = load_sp3(ULTRA_RAPID_1800);
    let later = load_sp3(ULTRA_RAPID_0000);
    let span = PredictionSpan::new(
        FINAL_START_J2000_S - 5.0 * STEP_S,
        FINAL_START_J2000_S + 17.0 * STEP_S,
        STEP_S,
    )
    .expect("span");
    let continuity = prediction_continuity(&earlier, &later, &[sat("G05")], &span, &{
        // One satellite alone has no clock datum.
        let mut options = options.clone();
        options.clock_datum = ClockDatum::Unadjusted;
        options
    })
    .expect("continuity")
    .per_satellite[0];
    assert_eq!(continuity.overlap_epochs, 23);
    // 0.04014 m.
    assert_eq!(
        continuity.orbit_3d_max_m.map(f64::to_bits),
        Some(0x3fa4_8cdf_3352_268a)
    );
    let all = prediction_continuity(&earlier, &later, earlier.satellites(), &span, &options)
        .expect("continuity");
    let g05 = all
        .per_satellite
        .iter()
        .find(|continuity| continuity.satellite == sat("G05"))
        .expect("G05");
    assert_eq!(g05.orbit_3d_max_m, continuity.orbit_3d_max_m);
    assert_eq!(g05.line_of_sight_orbit, continuity.line_of_sight_orbit);
    // 0.2899 m of clock, 0.2914 m of range and 1.226e-4 m/s of range rate
    // under the constellation datum.
    let stats = g05.line_of_sight.expect("overlap");
    assert_eq!(
        [
            g05.clock_max_abs_m.expect("clock").to_bits(),
            stats.range_max_abs_m.to_bits(),
            stats.range_rate_max_abs_m_s.to_bits(),
        ],
        [
            0x3fd2_8db7_aad6_60ec,
            0x3fd2_a665_a6d6_60ec,
            0x3f20_10d1_b189_4d36,
        ]
    );
}
