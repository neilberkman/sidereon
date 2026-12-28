#![cfg(sidereon_repo_tests)]
//! Orbit scoring against final products (`sidereon_core::orbit_scoring`).
//!
//! - The radial/transverse/normal projection against Orekit 13.1.10
//!   `LOFType.QSW` and `LOFType.TNW` (`fixtures/orbit_scoring/orekit_lof.json`,
//!   written by `fixtures-generators/orekit_lof_oracle`): on identical inertial
//!   states, and end to end on the IGS ultra-rapid predicted records against
//!   the IGS final records of 2026-05-13, with full EOP via
//!   `score_orbit_with_earth_orientation` and
//!   `score_orbit_with_hermite_reference` and with zero daily EOP via the
//!   default `score_orbit`, as well as in the Earth-fixed frame.
//! - The orbit-only and clock SISRE against Montenbruck, Steigenberger and
//!   Hauschild (2018), and the clock datum against the per-epoch median formed
//!   from the SP3 records.
//! - A broadcast source scored on the Earth-fixed frame reproduces every
//!   statistic of `broadcast_comparison::compare` bit for bit.
//! - Prediction origins from SP3 flags and cut-offs, coverage accounting,
//!   per-epoch orientation caching, sparse satellite records, and the
//!   typed errors.
//! - Trajectory samples at record epochs found where the reference reads its
//!   records, on synthetic products whose epochs reduce off their whole
//!   seconds (2000-01-01) or carry a leap second (2016-12-31 23:59:60 UTC).

use serde_json::Value;
use sidereon_core::astro::frames::{Iers2010EarthOrientationProvider, Iers2010EopSample};
use sidereon_core::astro::math::vec3::{cross3, norm3};
use sidereon_core::astro::time::model::{Instant, JulianDateSplit, TimeScale};
use sidereon_core::astro::time::ValidityMode;
use sidereon_core::broadcast_comparison::{compare, CompareStats, EpochInputs};
use sidereon_core::constants::{C_M_S, OMEGA_E_DOT_RAD_S};
use sidereon_core::ephemeris::{
    BroadcastEphemeris, Sp3, Sp3FrameLabelSet, Sp3FrameReconciliationOptions,
    Sp3InterpolationOptions, Sp3TimeSystem,
};
use sidereon_core::frame_catalog::TerrestrialFrame;
use sidereon_core::orbit_scoring::{
    rtn_components, score_orbit, score_orbit_with_earth_orientation,
    score_orbit_with_hermite_reference, tnw_components, BroadcastOrbit, ClockDatum, ErrorStats,
    FrameAgreement, GapPolicy, HorizonBinStats, OrbitFrame, OrbitReferencePoint, OrbitRegime,
    OrbitScoreError, OrbitScoreOptions, OrbitScoreReport, OrbitSource, OrbitSourceState,
    OrbitTrajectory, PredictedSp3, RtnComponents, SatelliteScore, ScoreCoverage, ScoreEpochs,
    ScoredProduct, SisreWeights, TrajectorySample, TriadVelocity,
};
use sidereon_core::{GnssSatelliteId, GnssSystem};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::path::PathBuf;

const OREKIT_LOF: &str = include_str!("fixtures/orbit_scoring/orekit_lof.json");
const BROADCAST_GOLDEN: &str = include_str!("fixtures/broadcast_comparison_golden.json");

const FINAL_SP3: &str = "sp3/IGS0OPSFIN_20261330000_03H_15M_ORB.SP3";
const ULTRA_RAPID_1800: &str = "sp3/IGS0OPSULT_20261311800_02D_15M_ORB_2245_0415.SP3";
const ULTRA_RAPID_0000: &str = "sp3/IGS0OPSULT_20261320000_02D_15M_ORB_2145_0415.SP3";

/// Julian date of 2026-05-12 00:00 (MJD 61172).
const JD_2026_05_12: f64 = 2_461_172.5;
/// Seconds since J2000 of 2026-05-13 00:00 GPST, the first final record.
const FINAL_START_J2000_S: f64 = 831_902_400.0;
/// Record spacing of all three products, seconds.
const STEP_S: f64 = 900.0;

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn load_sp3(name: &str) -> Sp3 {
    let bytes = std::fs::read(fixture_path(name)).expect("read SP3 fixture");
    Sp3::parse(&bytes).expect("parse SP3 fixture")
}

fn fixture_text(name: &str) -> String {
    std::fs::read_to_string(fixture_path(name)).expect("read SP3 fixture")
}

fn parse_text(text: &str) -> Sp3 {
    Sp3::parse(text.as_bytes()).expect("parse SP3 text")
}

fn sat(token: &str) -> GnssSatelliteId {
    let mut chars = token.chars();
    let system =
        GnssSystem::from_letter(chars.next().expect("system letter")).expect("known system letter");
    let prn: u8 = chars.as_str().trim().parse().expect("satellite PRN");
    GnssSatelliteId::new(system, prn).expect("valid satellite id")
}

fn hex_float(value: &Value) -> f64 {
    f64::from_bits(u64::from_str_radix(value.as_str().expect("hexadecimal"), 16).expect("bits"))
}

fn vec3(value: &Value) -> [f64; 3] {
    let array = value.as_array().expect("3-vector");
    assert_eq!(array.len(), 3);
    std::array::from_fn(|i| hex_float(&array[i]))
}

fn orientation(doc: &Value) -> Iers2010EarthOrientationProvider {
    let samples = doc["eop"].as_array().expect("daily EOP");
    Iers2010EarthOrientationProvider::new(
        samples
            .iter()
            .map(|row| Iers2010EopSample {
                mjd_utc: row[0].as_i64().expect("MJD") as i32,
                xp_arcsec: hex_float(&row[1]),
                yp_arcsec: hex_float(&row[2]),
                ut1_minus_utc_s: hex_float(&row[3]),
                lod_s: hex_float(&row[4]),
                dx_arcsec: hex_float(&row[5]),
                dy_arcsec: hex_float(&row[6]),
                pole_rates_rad_s: (!row[7].is_null())
                    .then(|| [hex_float(&row[7]), hex_float(&row[8])]),
            })
            .collect(),
    )
    .expect("IERS 2010 orientation")
}

/// A GPST instant `days` whole days and `fraction` of a day after 2026-05-12
/// 00:00.
fn gpst(days: f64, fraction: f64) -> Instant {
    Instant::from_julian_date(
        TimeScale::Gpst,
        JulianDateSplit::new(JD_2026_05_12 + days, fraction).expect("valid split"),
    )
}

/// 2026-05-12 18:00 GPST: the end of the fitted half of the ultra-rapid issued
/// 2026-05-11 18:00 (the trimmed copy holds only predicted records).
fn ultra_rapid_1800_cutoff() -> Instant {
    gpst(0.0, 0.75)
}

fn orekit() -> Value {
    serde_json::from_str(OREKIT_LOF).expect("parse Orekit fixture")
}

/// Every pair asked for is in exactly one coverage count.
fn assert_coverage_closes(coverage: &ScoreCoverage) {
    assert_eq!(
        coverage.epochs,
        coverage.scored
            + coverage.outside_horizon_bins
            + coverage.no_prediction_origin
            + coverage.source_satellite_missing
            + coverage.source_epoch_missing
            + coverage.reference_satellite_missing
            + coverage.reference_epoch_missing,
        "coverage does not account for every pair: {coverage:?}"
    );
    assert!(coverage.clocked <= coverage.scored);
}

fn assert_report_coverage_closes(report: &OrbitScoreReport) {
    assert_coverage_closes(&report.coverage);
    for score in &report.per_satellite {
        assert_coverage_closes(&score.coverage);
    }
    for score in &report.per_system {
        assert_coverage_closes(&score.coverage);
    }
}

fn satellite_score(report: &OrbitScoreReport, satellite: GnssSatelliteId) -> &SatelliteScore {
    report
        .per_satellite
        .iter()
        .find(|score| score.satellite == satellite)
        .expect("satellite in report")
}

/// Bin edges that put each of the final product's 13 records in a bin of its
/// own, for a source whose prediction starts at `origin_j2000_s`.
fn one_record_per_bin_edges(origin_j2000_s: f64) -> Vec<f64> {
    let first = FINAL_START_J2000_S - origin_j2000_s;
    let mut edges = vec![first - 1.0];
    edges.extend((0..13).map(|k| first + STEP_S * k as f64));
    edges
}

fn per_record_report(
    source: &PredictedSp3<'_>,
    reference: &Sp3,
    origin_j2000_s: f64,
) -> OrbitScoreReport {
    let options = OrbitScoreOptions::new(one_record_per_bin_edges(origin_j2000_s));
    let report = score_orbit(source, reference, reference.satellites(), &options)
        .expect("score the predicted records");
    assert_report_coverage_closes(&report);
    report
}

/// The two ultra-rapid sources with their prediction origins, seconds since
/// J2000: the 18:00 issue from its cut-off, the 00:00 issue from its flags.
fn with_ultra_rapid_sources(mut check: impl FnMut(&str, &PredictedSp3<'_>, f64)) {
    let early = load_sp3(ULTRA_RAPID_1800);
    let early_source =
        PredictedSp3::with_cutoff(&early, ultra_rapid_1800_cutoff()).expect("cut-off");
    check(
        "IGS0OPSULT_20261311800_02D_15M_ORB_2245_0415.SP3",
        &early_source,
        FINAL_START_J2000_S - 6.0 * 3600.0,
    );

    let late = load_sp3(ULTRA_RAPID_0000);
    let late_source = PredictedSp3::from_prediction_flags(&late).expect("flags");
    check(
        "IGS0OPSULT_20261320000_02D_15M_ORB_2145_0415.SP3",
        &late_source,
        FINAL_START_J2000_S - STEP_S,
    );
}

fn orekit_states<'a>(doc: &'a Value, file: &str) -> &'a Vec<Value> {
    doc["sp3"]["sources"]
        .as_array()
        .expect("sources")
        .iter()
        .find(|source| source["file"] == file)
        .expect("source in fixture")["states"]
        .as_array()
        .expect("states")
}

#[test]
fn fixture_records_the_pinned_oracle() {
    let doc = orekit();
    let source = &doc["_source"];
    assert_eq!(source["orekit"], "13.1.10");
    assert_eq!(source["hipparchus"], "4.0.3");
    assert_eq!(source["java_runtime"], "21.0.13.1+2-LTS");
    assert_eq!(source["java_vendor"], "Eclipse Adoptium");
    assert_eq!(
        source["orekit_data_commit"],
        "2d6edc9118983d95c51303df05db16ada90b7ee2"
    );
    assert_eq!(
        doc["sp3"]["reference"],
        "IGS0OPSFIN_20261330000_03H_15M_ORB.SP3"
    );
}

/// `(name, r, v, d, Orekit QSW components)` of one identical-state case.
type IdenticalStateCase = (String, [f64; 3], [f64; 3], [f64; 3], [f64; 3]);

// The crate's frame is Orekit's QSW, component for component, on the same
// inertial state: synthetic Keplerian states and the GCRF states Orekit formed
// from the SP3 records.
#[test]
fn rtn_is_orekit_qsw_on_identical_states() {
    let doc = orekit();
    let mut cases: Vec<IdenticalStateCase> = Vec::new();
    for case in doc["synthetic"].as_array().expect("synthetic") {
        cases.push((
            case["name"].as_str().expect("name").to_string(),
            vec3(&case["r_m"]),
            vec3(&case["v_m_s"]),
            vec3(&case["d_m"]),
            vec3(&case["qsw_m"]),
        ));
    }
    for source in doc["sp3"]["sources"].as_array().expect("sources") {
        for state in source["states"].as_array().expect("states") {
            cases.push((
                format!("{} {}", state["satellite"], state["epoch"]),
                vec3(&state["r_gcrf_m"]),
                vec3(&state["v_gcrf_m_s"]),
                vec3(&state["d_gcrf_m"]),
                vec3(&state["qsw_gcrf_m"]),
            ));
        }
    }
    assert_eq!(cases.len(), 27 + 2 * 96);

    for (name, r, v, d, qsw) in cases {
        let rtn = rtn_components(d, r, v).expect("defined frame");
        assert_eq!(
            [rtn.radial_m, rtn.transverse_m, rtn.normal_m].map(f64::to_bits),
            qsw.map(f64::to_bits),
            "{name}",
        );
    }
}

#[test]
fn tnw_matches_orekit() {
    let doc = orekit();
    let mut largest_turn = 0.0_f64;
    for case in doc["synthetic"].as_array().expect("synthetic") {
        let name = case["name"].as_str().expect("name");
        let (r, v, d) = (vec3(&case["r_m"]), vec3(&case["v_m_s"]), vec3(&case["d_m"]));
        let tnw = tnw_components(d, r, v).expect("defined frame");
        assert_eq!(
            tnw.map(f64::to_bits),
            vec3(&case["tnw_m"]).map(f64::to_bits),
            "{name}"
        );
        let rtn = rtn_components(d, r, v).expect("defined frame");
        largest_turn = largest_turn.max((tnw[0] - rtn.transverse_m).abs() / norm3(d));
    }
    assert!(largest_turn > 0.3, "largest TNW/QSW turn {largest_turn}");
    for source in doc["sp3"]["sources"].as_array().expect("sources") {
        for state in source["states"].as_array().expect("states") {
            let tnw = tnw_components(
                vec3(&state["d_gcrf_m"]),
                vec3(&state["r_gcrf_m"]),
                vec3(&state["v_gcrf_m_s"]),
            )
            .expect("defined frame");
            assert_eq!(
                tnw.map(f64::to_bits),
                vec3(&state["tnw_gcrf_m"]).map(f64::to_bits)
            );
        }
    }
}

fn assert_single_sample_stats(actual: ErrorStats, expected: f64, label: &str) {
    assert_eq!(actual.mean_m.to_bits(), expected.to_bits(), "{label} mean");
    assert_eq!(
        actual.rms_m.to_bits(),
        expected.abs().to_bits(),
        "{label} rms"
    );
    assert_eq!(
        actual.max_abs_m.to_bits(),
        expected.abs().to_bits(),
        "{label} max"
    );
}

fn assert_orekit_scoring_bin(bin: &HorizonBinStats, row: &Value) {
    let index = row["reference_record"].as_u64().unwrap();
    assert_eq!(bin.count, 1, "record {index}");
    let [r, t, n] = vec3(&row["qsw_gcrf_m"]);
    for (actual, expected, component) in [
        (bin.radial, r, "R"),
        (bin.transverse, t, "T"),
        (bin.normal, n, "N"),
        (bin.orbit_3d, hex_float(&row["distance_m"]), "3D"),
    ] {
        assert_single_sample_stats(
            actual.unwrap(),
            expected,
            &format!("record {index} {component}"),
        );
    }
    if row["clock_m"].is_null() {
        assert_eq!(bin.clock_count, 0, "record {index}");
    } else {
        assert_eq!(bin.clock_count, 1, "record {index}");
        assert_single_sample_stats(
            bin.clock.unwrap(),
            hex_float(&row["clock_m"]),
            &format!("record {index} clock"),
        );
    }
}

fn series_stats(values: &[f64]) -> ErrorStats {
    let mean_m = values.iter().fold(-0.0_f64, |acc, &x| acc + x) / values.len() as f64;
    let rms_m = (values.iter().fold(0.0_f64, |acc, &x| acc + x * x) / values.len() as f64).sqrt();
    let max_abs_m = values
        .iter()
        .map(|v| v.abs())
        .reduce(f64::max)
        .expect("non-empty series");
    ErrorStats {
        rms_m,
        mean_m,
        max_abs_m,
    }
}

fn assert_stats_bits(actual: ErrorStats, expected: ErrorStats, label: &str) {
    assert_eq!(
        actual.rms_m.to_bits(),
        expected.rms_m.to_bits(),
        "{label} rms"
    );
    assert_eq!(
        actual.mean_m.to_bits(),
        expected.mean_m.to_bits(),
        "{label} mean"
    );
    assert_eq!(
        actual.max_abs_m.to_bits(),
        expected.max_abs_m.to_bits(),
        "{label} max"
    );
}

fn assert_option_stats_bits(actual: Option<ErrorStats>, expected: Option<ErrorStats>, label: &str) {
    match (actual, expected) {
        (Some(got), Some(want)) => assert_stats_bits(got, want, label),
        (None, None) => {}
        (got, want) => panic!("{label}: {got:?} vs {want:?}"),
    }
}

fn assert_bin_bits(actual: &HorizonBinStats, expected: &HorizonBinStats, label: &str) {
    assert_eq!(
        actual.horizon_start_s.to_bits(),
        expected.horizon_start_s.to_bits(),
        "{label} horizon_start_s"
    );
    assert_eq!(
        actual.horizon_end_s.to_bits(),
        expected.horizon_end_s.to_bits(),
        "{label} horizon_end_s"
    );
    assert_eq!(actual.count, expected.count, "{label} count");
    assert_eq!(
        actual.clock_count, expected.clock_count,
        "{label} clock_count"
    );
    assert_option_stats_bits(actual.radial, expected.radial, &format!("{label} R"));
    assert_option_stats_bits(
        actual.transverse,
        expected.transverse,
        &format!("{label} T"),
    );
    assert_option_stats_bits(actual.normal, expected.normal, &format!("{label} N"));
    assert_option_stats_bits(actual.orbit_3d, expected.orbit_3d, &format!("{label} 3D"));
    assert_option_stats_bits(
        actual.sisre_orbit,
        expected.sisre_orbit,
        &format!("{label} SISRE(orb)"),
    );
    assert_option_stats_bits(actual.clock, expected.clock, &format!("{label} clock"));
    assert_option_stats_bits(actual.sisre, expected.sisre, &format!("{label} SISRE"));
}

fn assert_report_bits(actual: &OrbitScoreReport, expected: &OrbitScoreReport, label: &str) {
    let edge_bits = |edges: &[f64]| edges.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        edge_bits(&actual.horizon_bin_edges_s),
        edge_bits(&expected.horizon_bin_edges_s),
        "{label} horizon_bin_edges_s"
    );
    assert_eq!(actual.frame, expected.frame, "{label} frame");
    assert_eq!(
        actual.source_reference_point, expected.source_reference_point,
        "{label} source_reference_point"
    );
    assert_eq!(actual.coverage, expected.coverage, "{label} coverage");
    assert_eq!(
        actual.per_satellite.len(),
        expected.per_satellite.len(),
        "{label} per_satellite.len"
    );
    for (got, want) in actual.per_satellite.iter().zip(&expected.per_satellite) {
        let sat_label = format!("{label} {}", want.satellite);
        assert_eq!(got.satellite, want.satellite, "{sat_label}");
        assert_eq!(
            got.prediction_origin_j2000_s.map(f64::to_bits),
            want.prediction_origin_j2000_s.map(f64::to_bits),
            "{sat_label} prediction_origin_j2000_s"
        );
        assert_eq!(
            got.orbit_regime, want.orbit_regime,
            "{sat_label} orbit_regime"
        );
        assert_eq!(
            got.sisre_weights.map(|w| (
                w.radial().to_bits(),
                w.transverse_normal_squared().to_bits()
            )),
            want.sisre_weights.map(|w| (
                w.radial().to_bits(),
                w.transverse_normal_squared().to_bits()
            )),
            "{sat_label} sisre_weights"
        );
        assert_eq!(got.coverage, want.coverage, "{sat_label} coverage");
        assert_eq!(got.bins.len(), want.bins.len(), "{sat_label} bins.len");
        for (index, (got_bin, want_bin)) in got.bins.iter().zip(&want.bins).enumerate() {
            assert_bin_bits(got_bin, want_bin, &format!("{sat_label} bin {index}"));
        }
    }
    assert_eq!(
        actual.per_system.len(),
        expected.per_system.len(),
        "{label} per_system.len"
    );
    for (got, want) in actual.per_system.iter().zip(&expected.per_system) {
        let sys_label = format!("{label} {:?}", want.system);
        assert_eq!(got.system, want.system, "{sys_label}");
        assert_eq!(got.coverage, want.coverage, "{sys_label} coverage");
        assert_eq!(got.bins.len(), want.bins.len(), "{sys_label} bins.len");
        for (index, (got_bin, want_bin)) in got.bins.iter().zip(&want.bins).enumerate() {
            assert_bin_bits(got_bin, want_bin, &format!("{sys_label} bin {index}"));
        }
    }
}

fn zero_daily_eop_provider(doc: &Value) -> Iers2010EarthOrientationProvider {
    let samples = doc["eop"].as_array().expect("daily EOP");
    Iers2010EarthOrientationProvider::new(
        samples
            .iter()
            .map(|row| Iers2010EopSample {
                mjd_utc: row[0].as_i64().expect("MJD") as i32,
                xp_arcsec: 0.0,
                yp_arcsec: 0.0,
                ut1_minus_utc_s: 0.0,
                lod_s: 0.0,
                dx_arcsec: 0.0,
                dy_arcsec: 0.0,
                pole_rates_rad_s: None,
            })
            .collect(),
    )
    .expect("zero daily EOP history")
}

/// Per-epoch median clock differences (meters) from the Orekit fixture states.
fn fixture_clock_datums(states: &[Value]) -> BTreeMap<usize, f64> {
    let mut by_record: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    for state in states {
        let record = state["reference_record"].as_u64().expect("record") as usize;
        if let (Some(src), Some(ref_clk)) = (
            state["source_clock_s"].as_str(),
            state["reference_clock_s"].as_str(),
        ) {
            let src = f64::from_bits(u64::from_str_radix(src, 16).expect("bits"));
            let ref_clk = f64::from_bits(u64::from_str_radix(ref_clk, 16).expect("bits"));
            by_record
                .entry(record)
                .or_default()
                .push((src - ref_clk) * C_M_S);
        }
    }
    by_record
        .into_iter()
        .filter(|(_, values)| values.len() >= 2)
        .map(|(record, values)| (record, median_of(values)))
        .collect()
}

/// Check the per-record scores of one source against the Orekit fixture states:
/// each state's satellite has one sample in the bin of its record.
fn compare_records(file: &str, report: &OrbitScoreReport, states: &[Value], orekit_key: &str) {
    let weights =
        SisreWeights::montenbruck_2018(GnssSystem::Gps, OrbitRegime::Meo).expect("GPS weights");
    let datums = fixture_clock_datums(states);
    assert_eq!(states.len(), 96, "{file}");
    for state in states {
        let satellite = sat(state["satellite"].as_str().expect("satellite"));
        let record = state["reference_record"].as_u64().expect("record") as usize;
        let [r, t, n] = vec3(&state[orekit_key]);
        let d = hex_float(&state["distance_m"]);
        let score = satellite_score(report, satellite);
        let bin = &score.bins[record];
        assert_eq!(bin.count, 1, "{file} {satellite} record {record}");
        let label = format!("{file} {satellite} record {record} {orekit_key}");

        assert_single_sample_stats(bin.radial.expect("radial"), r, &format!("{label} R"));
        assert_single_sample_stats(
            bin.transverse.expect("transverse"),
            t,
            &format!("{label} T"),
        );
        assert_single_sample_stats(bin.normal.expect("normal"), n, &format!("{label} N"));
        assert_single_sample_stats(bin.orbit_3d.expect("3D"), d, &format!("{label} 3D"));

        let rtn = RtnComponents {
            radial_m: r,
            transverse_m: t,
            normal_m: n,
        };
        let expected_sisre_orbit = weights.orbit_only_m(rtn).expect("finite SISRE");
        assert_single_sample_stats(
            bin.sisre_orbit.expect("orbit SISRE"),
            expected_sisre_orbit,
            &format!("{label} SISRE(orb)"),
        );

        let src_clk = hex_float(&state["source_clock_s"]);
        let ref_clk = hex_float(&state["reference_clock_s"]);
        let expected_clock = (src_clk - ref_clk) * C_M_S - datums[&record];
        assert_eq!(bin.clock_count, 1, "{label} clock count");
        assert_single_sample_stats(
            bin.clock.expect("clock"),
            expected_clock,
            &format!("{label} clock"),
        );
        let expected_sisre = weights
            .with_clock_m(rtn, expected_clock)
            .expect("finite SISRE with clock");
        assert_single_sample_stats(
            bin.sisre.expect("SISRE"),
            expected_sisre,
            &format!("{label} SISRE"),
        );
    }
}

#[test]
fn inertial_frame_matches_orekit_qsw_through_the_itrf_to_gcrf_transformation() {
    let reference = load_sp3(FINAL_SP3);
    let doc = orekit();
    let eop = orientation(&doc);
    let mjd = doc["eop_mjd"].as_i64().expect("May 13 MJD") as i32;
    with_ultra_rapid_sources(|file, source, origin| {
        let calls = Cell::new(0usize);
        let orientation_at = |epoch: Instant| {
            calls.set(calls.get() + 1);
            let utc_seconds =
                split_seconds(epoch.julian_date().expect("SP3 epoch")) - FINAL_START_J2000_S - 18.0;
            eop.orientation_at_utc_mjd(
                mjd + utc_seconds.div_euclid(86_400.0) as i32,
                utc_seconds.rem_euclid(86_400.0),
            )
        };
        let options = OrbitScoreOptions::new(one_record_per_bin_edges(origin));
        let report = score_orbit_with_hermite_reference(
            source,
            &reference,
            reference.satellites(),
            &options,
            Some(&orientation_at),
        )
        .expect("score in GCRF");
        assert_report_coverage_closes(&report);
        // Computed once per scored epoch, not once per satellite.
        assert_eq!(calls.get(), reference.epochs.len(), "{file}");
        compare_records(file, &report, orekit_states(&doc, file), "qsw_gcrf_m");
    });
}

#[test]
fn earth_fixed_frame_matches_orekit_qsw_of_the_earth_fixed_state() {
    let reference = load_sp3(FINAL_SP3);
    let doc = orekit();
    with_ultra_rapid_sources(|file, source, origin| {
        let mut options = OrbitScoreOptions::new(one_record_per_bin_edges(origin));
        options.triad = TriadVelocity::EarthFixed;
        let report = score_orbit_with_hermite_reference(
            source,
            &reference,
            reference.satellites(),
            &options,
            None,
        )
        .expect("score in ITRF");
        assert_report_coverage_closes(&report);
        compare_records(file, &report, orekit_states(&doc, file), "qsw_itrf_m");
    });
}

fn compare_multi_epoch_bin(
    file: &str,
    reference: &Sp3,
    multi: &OrbitScoreReport,
    states: &[Value],
    orekit_key: &str,
) {
    let weights =
        SisreWeights::montenbruck_2018(GnssSystem::Gps, OrbitRegime::Meo).expect("GPS weights");
    let datums = fixture_clock_datums(states);
    let mut sys_r = Vec::new();
    let mut sys_t = Vec::new();
    let mut sys_n = Vec::new();
    let mut sys_3d = Vec::new();
    let mut sys_so = Vec::new();
    let mut sys_clk = Vec::new();
    let mut sys_s = Vec::new();
    for &satellite in reference.satellites() {
        let mut vr = Vec::new();
        let mut vt = Vec::new();
        let mut vn = Vec::new();
        let mut v3d = Vec::new();
        let mut vso = Vec::new();
        let mut vclk = Vec::new();
        let mut vs = Vec::new();
        for state in states
            .iter()
            .filter(|s| sat(s["satellite"].as_str().expect("sat")) == satellite)
        {
            let record = state["reference_record"].as_u64().expect("record") as usize;
            let [r, t, n] = vec3(&state[orekit_key]);
            let d = hex_float(&state["distance_m"]);
            let rtn = RtnComponents {
                radial_m: r,
                transverse_m: t,
                normal_m: n,
            };
            let so = weights.orbit_only_m(rtn).expect("SISRE(orb)");
            let clk = (hex_float(&state["source_clock_s"])
                - hex_float(&state["reference_clock_s"]))
                * C_M_S
                - datums[&record];
            let s = weights.with_clock_m(rtn, clk).expect("SISRE");
            vr.push(r);
            vt.push(t);
            vn.push(n);
            v3d.push(d);
            vso.push(so);
            vclk.push(clk);
            vs.push(s);
        }
        let bin = &satellite_score(multi, satellite).bins[0];
        let label = format!("{file} {satellite} {orekit_key}");
        assert_eq!(bin.count, 3, "{label}");
        assert_eq!(bin.clock_count, 3, "{label}");
        assert_stats_bits(
            bin.radial.expect("R"),
            series_stats(&vr),
            &format!("{label} R"),
        );
        assert_stats_bits(
            bin.transverse.expect("T"),
            series_stats(&vt),
            &format!("{label} T"),
        );
        assert_stats_bits(
            bin.normal.expect("N"),
            series_stats(&vn),
            &format!("{label} N"),
        );
        assert_stats_bits(
            bin.orbit_3d.expect("3D"),
            series_stats(&v3d),
            &format!("{label} 3D"),
        );
        assert_stats_bits(
            bin.sisre_orbit.expect("SISRE(orb)"),
            series_stats(&vso),
            &format!("{label} SISRE(orb)"),
        );
        assert_stats_bits(
            bin.clock.expect("clk"),
            series_stats(&vclk),
            &format!("{label} clk"),
        );
        assert_stats_bits(
            bin.sisre.expect("SISRE"),
            series_stats(&vs),
            &format!("{label} SISRE"),
        );
        sys_r.extend_from_slice(&vr);
        sys_t.extend_from_slice(&vt);
        sys_n.extend_from_slice(&vn);
        sys_3d.extend_from_slice(&v3d);
        sys_so.extend_from_slice(&vso);
        sys_clk.extend_from_slice(&vclk);
        sys_s.extend_from_slice(&vs);
    }
    let sys_bin = &multi.per_system[0].bins[0];
    assert_eq!(sys_bin.count, 96, "{file} GPS {orekit_key}");
    assert_eq!(sys_bin.clock_count, 96, "{file} GPS {orekit_key}");
    assert_stats_bits(
        sys_bin.radial.expect("R"),
        series_stats(&sys_r),
        &format!("{file} GPS {orekit_key} R"),
    );
    assert_stats_bits(
        sys_bin.transverse.expect("T"),
        series_stats(&sys_t),
        &format!("{file} GPS {orekit_key} T"),
    );
    assert_stats_bits(
        sys_bin.normal.expect("N"),
        series_stats(&sys_n),
        &format!("{file} GPS {orekit_key} N"),
    );
    assert_stats_bits(
        sys_bin.orbit_3d.expect("3D"),
        series_stats(&sys_3d),
        &format!("{file} GPS {orekit_key} 3D"),
    );
    assert_stats_bits(
        sys_bin.sisre_orbit.expect("SISRE(orb)"),
        series_stats(&sys_so),
        &format!("{file} GPS {orekit_key} SISRE(orb)"),
    );
    assert_stats_bits(
        sys_bin.clock.expect("clk"),
        series_stats(&sys_clk),
        &format!("{file} GPS {orekit_key} clk"),
    );
    assert_stats_bits(
        sys_bin.sisre.expect("SISRE"),
        series_stats(&sys_s),
        &format!("{file} GPS {orekit_key} SISRE"),
    );
}

#[test]
fn default_score_orbit_matches_orekit_zero_eop_bit_for_bit() {
    let reference = load_sp3(FINAL_SP3);
    let doc = orekit();
    with_ultra_rapid_sources(|file, source, origin| {
        let states = orekit_states(&doc, file);
        let report = per_record_report(source, &reference, origin);
        compare_records(file, &report, states, "qsw_gcrf_zero_eop_m");

        // Multi-epoch bin covering the three Orekit fixture epochs: pin
        // per-satellite and per-constellation RMS, mean and max_abs bit for bit.
        let mut options = OrbitScoreOptions::new(vec![0.0, 100_000.0]);
        options.epochs = ScoreEpochs::Instants(vec![
            reference.epochs[0],
            reference.epochs[6],
            reference.epochs[12],
        ]);
        let multi = score_orbit(source, &reference, reference.satellites(), &options)
            .expect("multi-epoch default score");
        assert_report_coverage_closes(&multi);
        compare_multi_epoch_bin(file, &reference, &multi, states, "qsw_gcrf_zero_eop_m");
    });
}

#[test]
fn score_orbit_with_earth_orientation_matches_orekit_full_eop_bit_for_bit() {
    let reference = load_sp3(FINAL_SP3);
    let doc = orekit();
    let eop = orientation(&doc);
    with_ultra_rapid_sources(|file, source, origin| {
        let states = orekit_states(&doc, file);
        let options = OrbitScoreOptions::new(one_record_per_bin_edges(origin));
        let report = score_orbit_with_earth_orientation(
            source,
            &reference,
            reference.satellites(),
            &options,
            &eop,
        )
        .expect("score with full EOP provider");
        assert_report_coverage_closes(&report);
        compare_records(file, &report, states, "qsw_gcrf_m");

        let mut multi_options = OrbitScoreOptions::new(vec![0.0, 100_000.0]);
        multi_options.epochs = ScoreEpochs::Instants(vec![
            reference.epochs[0],
            reference.epochs[6],
            reference.epochs[12],
        ]);
        let multi = score_orbit_with_earth_orientation(
            source,
            &reference,
            reference.satellites(),
            &multi_options,
            &eop,
        )
        .expect("multi-epoch score with full EOP provider");
        assert_report_coverage_closes(&multi);
        compare_multi_epoch_bin(file, &reference, &multi, states, "qsw_gcrf_m");
    });
}

#[test]
fn score_orbit_with_zero_daily_eop_history_equals_score_orbit_bit_for_bit() {
    let reference = load_sp3(FINAL_SP3);
    let doc = orekit();
    let zero_eop = zero_daily_eop_provider(&doc);
    let strict_empty =
        Iers2010EarthOrientationProvider::new(Vec::new()).expect("empty strict provider");

    with_ultra_rapid_sources(|file, source, origin| {
        // Per-record bins: every satellite and record in its own bin.
        let per_record_options = OrbitScoreOptions::new(one_record_per_bin_edges(origin));
        let expected = score_orbit(
            source,
            &reference,
            reference.satellites(),
            &per_record_options,
        )
        .expect("default score");
        let actual = score_orbit_with_earth_orientation(
            source,
            &reference,
            reference.satellites(),
            &per_record_options,
            &zero_eop,
        )
        .expect("zero daily EOP score");
        assert_report_coverage_closes(&actual);
        assert_report_bits(&actual, &expected, &format!("{file} per-record"));

        // Multi-epoch horizon bins including empty bins and epochs outside the bins.
        let multi_bin_edges = if file.contains("20261320000") {
            vec![-3600.0, 0.0, 3600.0, 7200.0, 10_800.0]
        } else {
            vec![18_000.0, 25_200.0, 32_400.0]
        };
        let multi_bin_options = OrbitScoreOptions::new(multi_bin_edges);
        let expected_multi = score_orbit(
            source,
            &reference,
            reference.satellites(),
            &multi_bin_options,
        )
        .expect("default multi-bin score");
        let actual_multi = score_orbit_with_earth_orientation(
            source,
            &reference,
            reference.satellites(),
            &multi_bin_options,
            &zero_eop,
        )
        .expect("zero daily EOP multi-bin score");
        assert_report_bits(&actual_multi, &expected_multi, &format!("{file} multi-bin"));

        // Explicit evaluation instants.
        let mut instant_options = OrbitScoreOptions::new(vec![0.0, 100_000.0]);
        instant_options.epochs = ScoreEpochs::Instants(vec![
            reference.epochs[0],
            reference.epochs[6],
            reference.epochs[12],
        ]);
        let expected_instants =
            score_orbit(source, &reference, reference.satellites(), &instant_options)
                .expect("default instant score");
        let actual_instants = score_orbit_with_earth_orientation(
            source,
            &reference,
            reference.satellites(),
            &instant_options,
            &zero_eop,
        )
        .expect("zero daily EOP instant score");
        assert_report_bits(
            &actual_instants,
            &expected_instants,
            &format!("{file} instants"),
        );

        // EarthFixed ignores orientation and matches `score_orbit` bit for bit even
        // when given an empty strict provider.
        let mut earth_fixed = OrbitScoreOptions::new(one_record_per_bin_edges(origin));
        earth_fixed.triad = TriadVelocity::EarthFixed;
        let expected_ef = score_orbit(source, &reference, reference.satellites(), &earth_fixed)
            .expect("default EarthFixed");
        let actual_ef = score_orbit_with_earth_orientation(
            source,
            &reference,
            reference.satellites(),
            &earth_fixed,
            &strict_empty,
        )
        .expect("EarthFixed ignores orientation");
        assert_report_bits(&actual_ef, &expected_ef, &format!("{file} EarthFixed"));

        // On Inertial, a strict provider without coverage fails with EarthOrientation.
        assert!(matches!(
            score_orbit_with_earth_orientation(
                source,
                &reference,
                reference.satellites(),
                &per_record_options,
                &strict_empty,
            ),
            Err(OrbitScoreError::EarthOrientation(_))
        ));
    });

    // Displaced trajectory fixture under both clock datums.
    let trajectory = displaced_trajectory(&reference, "IGc20");
    let satellites = trajectory_satellites();
    for datum in [ClockDatum::EpochSystemMedian, ClockDatum::Unadjusted] {
        let mut options = OrbitScoreOptions::new(vec![0.0, 40_000.0]);
        options.clock_datum = datum;
        let expected = score_orbit(&trajectory, &reference, &satellites, &options)
            .expect("default trajectory score");
        let actual = score_orbit_with_earth_orientation(
            &trajectory,
            &reference,
            &satellites,
            &options,
            &zero_eop,
        )
        .expect("zero daily EOP trajectory score");
        assert_report_bits(&actual, &expected, &format!("trajectory {datum:?}"));
    }

    // Broadcast source on EarthFixed matches `score_orbit` bit for bit without
    // touching the orientation provider.
    let nav = std::fs::read_to_string(fixture_path("nav/ESBC00DNK_R_20201770000_01D_MN.rnx"))
        .expect("read broadcast fixture");
    let broadcast = BroadcastEphemeris::from_nav(&nav).expect("parse broadcast");
    let precise = load_sp3("sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3");
    let (broadcast_sats, epochs, half) = golden_epochs();
    let instants: Vec<Instant> = epochs
        .iter()
        .map(|epoch| Instant::from_julian_date(TimeScale::Gpst, epoch.precise))
        .collect();
    let source = BroadcastOrbit::new(&broadcast, instants[0]).expect("broadcast source");
    let mut options = OrbitScoreOptions::new(vec![-1.0e6, 1.0e6]);
    options.epochs = ScoreEpochs::Instants(instants);
    options.triad = TriadVelocity::EarthFixed;
    options.velocity_half_step_s = half;
    let expected =
        score_orbit(&source, &precise, &broadcast_sats, &options).expect("default broadcast");
    let actual = score_orbit_with_earth_orientation(
        &source,
        &precise,
        &broadcast_sats,
        &options,
        &strict_empty,
    )
    .expect("EarthFixed broadcast");
    assert_report_bits(&actual, &expected, "broadcast EarthFixed");
}

/// The median of a non-empty list, the two middle values averaged for an even
/// count.
fn median_of(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        (values[mid - 1] + values[mid]) / 2.0
    }
}

// The clock error is the clock difference less the median over the
// constellation's satellites at the epoch, formed here from the SP3 records,
// and the clock SISRE is that of Montenbruck et al. (2018).
#[test]
fn clock_error_removes_the_per_epoch_constellation_median() {
    let reference = load_sp3(FINAL_SP3);
    let weights =
        SisreWeights::montenbruck_2018(GnssSystem::Gps, OrbitRegime::Meo).expect("GPS weights");
    with_ultra_rapid_sources(|file, source, origin| {
        let report = per_record_report(source, &reference, origin);
        let product = source.product();
        let source_seconds = product.epochs_j2000_seconds();
        let mut checked = 0usize;
        for (record, &t) in reference.epochs_j2000_seconds().iter().enumerate() {
            let source_index = source_seconds
                .iter()
                .position(|&s| s == t)
                .expect("record epoch in source");
            let reference_states = reference.states_at(record).expect("record");
            let source_states = product.states_at(source_index).expect("record");
            let differences: Vec<(GnssSatelliteId, f64)> = reference_states
                .iter()
                .filter_map(|(satellite, state)| {
                    let source_clock = source_states.get(satellite)?.clock_s?;
                    Some((*satellite, (source_clock - state.clock_s?) * C_M_S))
                })
                .collect();
            assert!(differences.len() >= 2, "{file} record {record}");
            let datum = median_of(differences.iter().map(|(_, d)| *d).collect());
            for (satellite, difference) in differences {
                let bin = &satellite_score(&report, satellite).bins[record];
                assert_eq!(bin.clock_count, 1, "{file} {satellite} record {record}");
                let clock = bin.clock.expect("clock").mean_m;
                let expected_clock = difference - datum;
                assert_eq!(
                    clock.to_bits(),
                    expected_clock.to_bits(),
                    "{file} {satellite} record {record}: crate {clock:e}, records {expected_clock:e}"
                );
                let rtn = RtnComponents {
                    radial_m: bin.radial.expect("radial").mean_m,
                    transverse_m: bin.transverse.expect("transverse").mean_m,
                    normal_m: bin.normal.expect("normal").mean_m,
                };
                let expected = weights
                    .with_clock_m(rtn, expected_clock)
                    .expect("finite SISRE");
                let sisre = bin.sisre.expect("SISRE").mean_m;
                assert_eq!(
                    sisre.to_bits(),
                    expected.to_bits(),
                    "{file} {satellite} record {record} SISRE"
                );
                checked += 1;
            }
        }
        assert!(checked > 300, "{file}: {checked} clocks checked");
        assert_eq!(report.coverage.clocked, checked, "{file}");
    });
}

// The ultra-rapid issued 2026-05-12 00:00 flags its records from 00:00 on
// 2026-05-13 as predicted, so each satellite's prediction starts at its last
// fitted record, 23:45.
#[test]
fn ultra_rapid_flags_give_the_prediction_origin() {
    let reference = load_sp3(FINAL_SP3);
    let product = load_sp3(ULTRA_RAPID_0000);
    let source = PredictedSp3::from_prediction_flags(&product).expect("flags");
    let origin = product.epochs_j2000_seconds()[8];
    assert_eq!(origin, FINAL_START_J2000_S - STEP_S);

    let options = OrbitScoreOptions::new(vec![-3600.0, 0.0, 3600.0, 7200.0, 10_800.0]);
    let report = score_orbit(&source, &reference, reference.satellites(), &options).expect("score");
    assert_report_coverage_closes(&report);
    assert_eq!(report.frame, FrameAgreement::SameLabel);
    assert_eq!(
        report.source_reference_point,
        OrbitReferencePoint::CenterOfMass
    );

    let satellites = reference.satellites().len();
    assert_eq!(satellites, 32);
    for score in &report.per_satellite {
        assert_eq!(score.prediction_origin_j2000_s, Some(origin));
        // The final records start at 00:00, a horizon of 900 s; the last, at
        // 03:00, is 11 700 s out and outside the bins.
        assert_eq!(score.coverage.epochs, 13);
        assert_eq!(score.coverage.scored, 12, "{}", score.satellite);
        assert_eq!(score.coverage.outside_horizon_bins, 1);
        let counts: Vec<usize> = score.bins.iter().map(|bin| bin.count).collect();
        assert_eq!(counts, vec![0, 4, 4, 4]);
        assert!(score.bins[0].radial.is_none() && score.bins[0].sisre.is_none());
    }

    let gps = &report.per_system[0];
    assert_eq!(gps.system, GnssSystem::Gps);
    assert_eq!(gps.coverage.scored, 12 * satellites);
    for bin in &gps.bins[1..] {
        assert_eq!(bin.count, 4 * satellites);
        // An ultra-rapid prediction a few hours out is good to centimeters.
        let rms = bin.orbit_3d.expect("3D").rms_m;
        assert!(rms > 0.005 && rms < 0.15, "3D RMS {rms} m");
        let sisre = bin.sisre_orbit.expect("SISRE").rms_m;
        assert!(sisre < rms, "SISRE(orb) {sisre} m >= 3D {rms} m");
    }
}

// The trimmed copy of the 18:00 ultra-rapid holds predicted records only, so
// its flags give no origin; every pair is counted as such, and refused with
// the typed error under `GapPolicy::Refuse`. A cut-off scores it.
#[test]
fn predicted_records_without_a_fitted_record_need_a_cutoff() {
    let reference = load_sp3(FINAL_SP3);
    let product = load_sp3(ULTRA_RAPID_1800);
    let satellites = reference.satellites();

    let flagged = PredictedSp3::from_prediction_flags(&product).expect("flags");
    let mut options = OrbitScoreOptions::new(vec![18_000.0, 25_200.0, 32_400.0]);
    let report = score_orbit(&flagged, &reference, satellites, &options).expect("score");
    assert_report_coverage_closes(&report);
    assert_eq!(report.coverage.no_prediction_origin, 13 * satellites.len());
    assert_eq!(report.coverage.scored, 0);
    assert!(report
        .per_satellite
        .iter()
        .all(|score| score.prediction_origin_j2000_s.is_none() && score.sisre_weights.is_none()));

    options.gaps = GapPolicy::Refuse;
    assert_eq!(
        score_orbit(&flagged, &reference, satellites, &options),
        Err(OrbitScoreError::NoPredictionOrigin {
            satellite: satellites[0]
        })
    );

    let cut = PredictedSp3::with_cutoff(&product, ultra_rapid_1800_cutoff()).expect("cut-off");
    let report = score_orbit(&cut, &reference, satellites, &options).expect("score");
    assert_report_coverage_closes(&report);
    assert_eq!(report.coverage.scored, 13 * satellites.len());
    let gps = &report.per_system[0];
    // 00:00 to 01:00 is 6 to 7 hours past the cut-off, 01:15 to 03:00 is 7.25 to 9.
    assert_eq!(gps.bins[0].count, 5 * satellites.len());
    assert_eq!(gps.bins[1].count, 8 * satellites.len());
    for bin in &gps.bins {
        let rms = bin.orbit_3d.expect("3D").rms_m;
        assert!(rms > 0.005 && rms < 0.2, "3D RMS {rms} m");
    }
    let weights = report.per_satellite[0].sisre_weights.expect("weights");
    assert_eq!(weights.radial(), 0.98);
    assert_eq!(weights.transverse_normal_squared(), 1.0 / 49.0);
}

// A product with no predicted record has its last record as origin, so no
// epoch of it is at a positive horizon.
#[test]
fn a_product_without_predicted_records_has_no_positive_horizon() {
    let reference = load_sp3(FINAL_SP3);
    let source = PredictedSp3::from_prediction_flags(&reference).expect("flags");
    let options = OrbitScoreOptions::new(vec![-11_000.0, 0.0, 86_400.0]);
    let report = score_orbit(&source, &reference, reference.satellites(), &options).expect("score");
    assert_report_coverage_closes(&report);
    let last = *reference.epochs_j2000_seconds().last().expect("epochs");
    for score in &report.per_satellite {
        assert_eq!(score.prediction_origin_j2000_s, Some(last));
        assert_eq!(score.bins[0].count, 13);
        assert_eq!(score.bins[1].count, 0);
        // The product against itself.
        assert_eq!(score.bins[0].orbit_3d.expect("3D").max_abs_m, 0.0);
    }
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

fn split_seconds(split: JulianDateSplit) -> f64 {
    (split.jd_whole - 2_451_545.0) * 86_400.0 + split.fraction * 86_400.0
}

// A broadcast ephemeris scored on the Earth-fixed frame at the broadcast
// comparison's epochs reproduces its statistics bit for bit: the same
// differences, the same velocity, the same folds.
#[test]
fn broadcast_source_reproduces_the_broadcast_comparison_bit_for_bit() {
    let nav = std::fs::read_to_string(fixture_path("nav/ESBC00DNK_R_20201770000_01D_MN.rnx"))
        .expect("read broadcast fixture");
    let broadcast = BroadcastEphemeris::from_nav(&nav).expect("parse broadcast");
    let precise = load_sp3("sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3");
    let (satellites, epochs, half) = golden_epochs();

    // The comparison queries the broadcast store at `broadcast_t_j2000_s` and
    // the precise product at the split dates; on this whole-second grid they
    // are the same seconds, so scoring at the split dates queries both
    // products at exactly the instants the comparison does.
    for epoch in &epochs {
        let t = split_seconds(epoch.precise);
        assert_eq!(t.to_bits(), epoch.broadcast_t_j2000_s.to_bits());
        assert_eq!(
            split_seconds(epoch.precise_plus).to_bits(),
            (t + half).to_bits()
        );
        assert_eq!(
            split_seconds(epoch.precise_minus).to_bits(),
            (t - half).to_bits()
        );
    }

    let expected = compare(&broadcast, &precise, &satellites, &epochs, half).expect("compare");

    let instants: Vec<Instant> = epochs
        .iter()
        .map(|epoch| Instant::from_julian_date(TimeScale::Gpst, epoch.precise))
        .collect();
    let source = BroadcastOrbit::new(&broadcast, instants[0]).expect("broadcast source");
    let mut options = OrbitScoreOptions::new(vec![-1.0e6, 1.0e6]);
    options.epochs = ScoreEpochs::Instants(instants);
    options.triad = TriadVelocity::EarthFixed;
    options.velocity_half_step_s = half;

    let bits = |value: Option<f64>| value.map(f64::to_bits);
    for datum in [ClockDatum::Unadjusted, ClockDatum::EpochSystemMedian] {
        options.clock_datum = datum;
        let report = score_orbit(&source, &precise, &satellites, &options).expect("score");
        assert_report_coverage_closes(&report);
        assert_eq!(report.frame, FrameAgreement::BroadcastDatums);
        assert_eq!(
            report.source_reference_point,
            OrbitReferencePoint::AntennaPhaseCenter
        );

        let missing = |satellite: GnssSatelliteId| {
            expected
                .missing
                .iter()
                .find(|(s, _)| *s == satellite)
                .map_or(0, |(_, count)| *count)
        };
        let mut pairs: Vec<(String, &CompareStats, _)> = Vec::new();
        for (satellite, stats) in &expected.per_satellite {
            let score = satellite_score(&report, *satellite);
            assert_eq!(
                score.coverage.epochs - score.coverage.scored,
                missing(*satellite),
                "{satellite}"
            );
            pairs.push((satellite.to_string(), stats, score.bins[0]));
        }
        pairs.push((
            "GPS".to_string(),
            &expected.overall,
            report.per_system[0].bins[0],
        ));

        for (label, stats, bin) in pairs {
            assert_eq!(bin.count, stats.count, "{label}");
            let rms = |s: Option<ErrorStats>| s.map(|s| s.rms_m);
            let max = |s: Option<ErrorStats>| s.map(|s| s.max_abs_m);
            assert_eq!(
                bits(rms(bin.orbit_3d)),
                bits(stats.orbit_3d_rms_m),
                "{label} 3D"
            );
            assert_eq!(
                bits(max(bin.orbit_3d)),
                bits(stats.orbit_3d_max_m),
                "{label} 3D"
            );
            assert_eq!(bits(rms(bin.radial)), bits(stats.radial_rms_m), "{label} R");
            assert_eq!(bits(max(bin.radial)), bits(stats.radial_max_m), "{label} R");
            assert_eq!(
                bits(rms(bin.transverse)),
                bits(stats.along_rms_m),
                "{label} T"
            );
            assert_eq!(
                bits(max(bin.transverse)),
                bits(stats.along_max_m),
                "{label} T"
            );
            assert_eq!(bits(rms(bin.normal)), bits(stats.cross_rms_m), "{label} N");
            assert_eq!(bits(max(bin.normal)), bits(stats.cross_max_m), "{label} N");
            let (clock_rms, clock_max) = match datum {
                ClockDatum::Unadjusted => (stats.clock_rms_m, stats.clock_max_m),
                _ => (
                    stats.clock_datum_removed_rms_m,
                    stats.clock_datum_removed_max_m,
                ),
            };
            assert_eq!(
                bits(rms(bin.clock)),
                bits(clock_rms),
                "{label} clock {datum:?}"
            );
            assert_eq!(
                bits(max(bin.clock)),
                bits(clock_max),
                "{label} clock {datum:?}"
            );
        }
    }
}

/// The inertial orbit frame of `reference` at record `index`, expressed in ITRF
/// axes, using the zero-EOP IERS 2010 GCRF transformation.
fn reference_frame(
    reference: &Sp3,
    satellite: GnssSatelliteId,
    index: usize,
    t: f64,
) -> [[f64; 3]; 3] {
    // Beside the first and last records the differences reach past them.
    let options = reference.interpolation_options().with_extrapolate(true);
    let reference = &reference.clone().with_interpolation_options(options);
    let position = |t: f64| {
        reference
            .position_at_j2000_seconds(satellite, t)
            .expect("reference state")
            .position
            .as_array()
    };
    let r_itrf = reference
        .state(satellite, index)
        .expect("record")
        .position
        .as_array();
    let v_itrf = [
        (position(t + 0.5)[0] - position(t - 0.5)[0]),
        (position(t + 0.5)[1] - position(t - 0.5)[1]),
        (position(t + 0.5)[2] - position(t - 0.5)[2]),
    ];
    let provider = Iers2010EarthOrientationProvider::new(Vec::new())
        .expect("zero-EOP provider")
        .with_validity(ValidityMode::Permissive);
    let utc_seconds = t - FINAL_START_J2000_S - 18.0;
    let mjd = 61_173 + utc_seconds.div_euclid(86_400.0) as i32;
    let orientation = provider
        .orientation_at_utc_mjd(mjd, utc_seconds.rem_euclid(86_400.0))
        .expect("orientation");
    let (r, v) = orientation
        .itrf_to_gcrf_state_km(r_itrf, v_itrf)
        .expect("GCRF state");
    let unit = |a: [f64; 3]| {
        let n = norm3(a);
        [a[0] / n, a[1] / n, a[2] / n]
    };
    let radial = unit(r);
    let normal = unit(cross3(r, v));
    let transverse = cross3(normal, radial);
    [radial, transverse, normal].map(|axis| {
        orientation
            .gcrf_to_itrf_position_km(axis)
            .expect("ITRF axis")
    })
}

/// Offsets `(R, T, N)` in meters and a clock offset in seconds per satellite.
const OFFSETS: [(&str, [f64; 3], f64); 4] = [
    ("G01", [0.12, -0.34, 0.05], 1.0e-9),
    ("G02", [-0.08, 0.61, -0.22], 3.0e-9),
    ("G03", [0.31, 0.02, 0.17], -2.0e-9),
    ("G04", [0.0, -0.45, -0.09], 6.0e-9),
];

/// A trajectory that is the reference product displaced by [`OFFSETS`] on its
/// own orbit frame, at every reference record.
fn displaced_trajectory(reference: &Sp3, frame_label: &str) -> OrbitTrajectory {
    let seconds = reference.epochs_j2000_seconds();
    let mut samples = Vec::new();
    for (index, &t) in seconds.iter().enumerate() {
        for (token, offset, clock_offset_s) in OFFSETS {
            let satellite = sat(token);
            let state = reference.state(satellite, index).expect("reference state");
            let r = state.position.as_array();
            let axes = reference_frame(reference, satellite, index, t);
            let mut position = r;
            for (axis, amount) in axes.iter().zip(offset) {
                for k in 0..3 {
                    position[k] += amount * axis[k];
                }
            }
            samples.push(TrajectorySample {
                satellite,
                epoch: reference.epochs[index],
                position_ecef_m: position,
                clock_s: state.clock_s.map(|clock| clock + clock_offset_s),
            });
        }
    }
    OrbitTrajectory::new(frame_label, ultra_rapid_1800_cutoff(), samples).expect("trajectory")
}

fn trajectory_satellites() -> Vec<GnssSatelliteId> {
    OFFSETS.iter().map(|(token, _, _)| sat(token)).collect()
}

// A caller's trajectory displaced from the reference by known amounts on the
// orbit frame scores to those amounts: per-satellite RMS, mean and maximum of
// a constant are the constant, the clock difference is the offset less the
// per-epoch median of the four offsets.
#[test]
fn trajectory_offsets_are_recovered_on_the_orbit_frame() {
    let reference = load_sp3(FINAL_SP3);
    let trajectory = displaced_trajectory(&reference, "IGc20");
    let satellites = trajectory_satellites();
    assert_eq!(trajectory.satellites().collect::<Vec<_>>(), satellites);
    assert_eq!(trajectory.epochs(), reference.epochs);

    let mut options = OrbitScoreOptions::new(vec![0.0, 40_000.0]);
    let report = score_orbit(&trajectory, &reference, &satellites, &options).expect("score");
    assert_report_coverage_closes(&report);
    assert_eq!(report.coverage.scored, 13 * satellites.len());

    // The displaced positions are rounded to the f64 spacing of a 26 000 km
    // coordinate, 3.7e-9 m per axis.
    let tol = 2.0e-8;
    // Median of the clock offsets 1, 3, -2 and 6 ns: 2 ns.
    let median_clock_offset_s = 2.0e-9;
    for (token, offset, clock_offset_s) in OFFSETS {
        let score = satellite_score(&report, sat(token));
        let bin = &score.bins[0];
        assert_eq!(bin.count, 13);
        for (stats, expected) in [
            (bin.radial, offset[0]),
            (bin.transverse, offset[1]),
            (bin.normal, offset[2]),
        ] {
            let stats = stats.expect("stats");
            assert!((stats.mean_m - expected).abs() <= tol, "{token} mean");
            assert!((stats.rms_m - expected.abs()).abs() <= tol, "{token} RMS");
            assert!(
                (stats.max_abs_m - expected.abs()).abs() <= tol,
                "{token} max"
            );
        }
        let expected_3d = norm3(offset);
        assert!((bin.orbit_3d.expect("3D").mean_m - expected_3d).abs() <= tol);
        let clock = bin.clock.expect("clock");
        let expected_clock = (clock_offset_s - median_clock_offset_s) * C_M_S;
        // Adding the synthetic offset to a 3e-4 s SP3 clock rounds at the
        // spacing of a 3e-4 s float (5.4e-20 s), 1.6e-11 m after scaling by c.
        let clock_rounding_m = 1.0e-10;
        assert!(
            (clock.mean_m - expected_clock).abs() <= clock_rounding_m,
            "{token} clock"
        );
        assert!((clock.max_abs_m - expected_clock.abs()).abs() <= clock_rounding_m);
    }

    options.clock_datum = ClockDatum::Unadjusted;
    let report = score_orbit(&trajectory, &reference, &satellites, &options).expect("score");
    for (token, _, clock_offset_s) in OFFSETS {
        let clock = satellite_score(&report, sat(token)).bins[0]
            .clock
            .expect("clock");
        assert!(
            (clock.mean_m - clock_offset_s * C_M_S).abs() <= 1.0e-10,
            "{token}"
        );
    }
}

#[test]
fn time_systems_and_frames_must_match() {
    let reference = load_sp3(FINAL_SP3);
    let satellites = trajectory_satellites();
    let options = OrbitScoreOptions::new(vec![0.0, 40_000.0]);

    let utc_origin = Instant::from_julian_date(
        TimeScale::Utc,
        JulianDateSplit::new(JD_2026_05_12, 0.75).expect("valid split"),
    );
    let utc = OrbitTrajectory::new(
        "IGc20",
        utc_origin,
        [TrajectorySample {
            satellite: satellites[0],
            epoch: utc_origin,
            position_ecef_m: [2.0e7, 1.0e7, 1.0e7],
            clock_s: None,
        }],
    )
    .expect("trajectory");
    assert_eq!(
        score_orbit(&utc, &reference, &satellites, &options),
        Err(OrbitScoreError::TimeSystemMismatch {
            orbit_source: TimeScale::Utc,
            reference: TimeScale::Gpst,
        })
    );
    assert!(matches!(
        PredictedSp3::with_cutoff(&reference, utc_origin),
        Err(OrbitScoreError::InstantTimeSystemMismatch {
            field: "cutoff",
            found: TimeScale::Utc,
            expected: TimeScale::Gpst,
            ..
        })
    ));
    let nav = std::fs::read_to_string(fixture_path("nav/ESBC00DNK_R_20201770000_01D_MN.rnx"))
        .expect("read broadcast fixture");
    let broadcast = BroadcastEphemeris::from_nav(&nav).expect("parse broadcast");
    assert!(matches!(
        BroadcastOrbit::new(&broadcast, utc_origin),
        Err(OrbitScoreError::InstantTimeSystemMismatch {
            field: "prediction_origin",
            ..
        })
    ));
    let mut with_utc_epochs = options.clone();
    with_utc_epochs.epochs = ScoreEpochs::Instants(vec![utc_origin]);
    let gpst_trajectory = displaced_trajectory(&reference, "IGc20");
    assert!(matches!(
        score_orbit(&gpst_trajectory, &reference, &satellites, &with_utc_epochs),
        Err(OrbitScoreError::InstantTimeSystemMismatch {
            field: "epochs",
            index: 0,
            ..
        })
    ));

    // A trajectory labelled ITRF2014 against the IGc20 reference.
    let itrf2014 = displaced_trajectory(&reference, "ITRF2014");
    assert_eq!(
        score_orbit(&itrf2014, &reference, &satellites, &options),
        Err(OrbitScoreError::FrameMismatch {
            orbit_source: "ITRF2014".to_string(),
            reference: "IGc20".to_string(),
        })
    );

    let mut asserted = options.clone();
    asserted.frame_reconciliation.asserted_equivalent_label_sets =
        vec![Sp3FrameLabelSet::new(["ITRF2014", "IGc20"])];
    let report = score_orbit(&itrf2014, &reference, &satellites, &asserted).expect("asserted");
    assert_eq!(report.frame, FrameAgreement::AssertedEquivalent);
    let as_stated = satellite_score(&report, satellites[0]).bins[0]
        .radial
        .expect("radial")
        .mean_m;

    let mut helmert = options.clone();
    helmert.frame_reconciliation = Sp3FrameReconciliationOptions::helmert();
    let report = score_orbit(&itrf2014, &reference, &satellites, &helmert).expect("Helmert");
    assert_eq!(
        report.frame,
        FrameAgreement::Helmert {
            from: TerrestrialFrame::Itrf2014,
            to: TerrestrialFrame::Itrf2020,
        }
    );
    // The ITRF2014 to ITRF2020 transformation in 2026 moves a GNSS position by
    // millimeters, not by nothing and not by meters.
    let transformed = satellite_score(&report, satellites[0]).bins[0]
        .radial
        .expect("radial")
        .mean_m;
    let shift = (transformed - as_stated).abs();
    assert!(shift > 1.0e-5 && shift < 0.05, "Helmert shift {shift} m");

    let unknown = displaced_trajectory(&reference, "LOCAL");
    assert!(matches!(
        score_orbit(&unknown, &reference, &satellites, &helmert),
        Err(OrbitScoreError::FrameMismatch { .. })
    ));
}

#[test]
fn missing_satellites_and_epochs_are_counted_or_refused() {
    let reference = load_sp3(FINAL_SP3);
    let trajectory = displaced_trajectory(&reference, "IGc20");
    let g05 = sat("G05");
    let e01 = sat("E01");
    let g01 = sat("G01");
    let mut options = OrbitScoreOptions::new(vec![0.0, 40_000.0]);

    // G05 is in the reference only, E01 in neither: counted, not dropped.
    let report = score_orbit(&trajectory, &reference, &[g01, g05, e01], &options).expect("score");
    assert_report_coverage_closes(&report);
    assert_eq!(
        satellite_score(&report, g05)
            .coverage
            .source_satellite_missing,
        13
    );
    assert_eq!(
        satellite_score(&report, e01)
            .coverage
            .reference_satellite_missing,
        13
    );
    assert_eq!(report.coverage.scored, 13);
    assert_eq!(report.per_system.len(), 2);
    assert_eq!(report.per_system[1].system, GnssSystem::Galileo);
    assert_eq!(report.per_system[1].bins[0].count, 0);

    options.gaps = GapPolicy::Refuse;
    assert_eq!(
        score_orbit(&trajectory, &reference, &[g01, g05], &options),
        Err(OrbitScoreError::MissingSatellite {
            product: ScoredProduct::Source,
            satellite: g05,
        })
    );
    assert_eq!(
        score_orbit(&trajectory, &reference, &[e01], &options),
        Err(OrbitScoreError::MissingSatellite {
            product: ScoredProduct::Reference,
            satellite: e01,
        })
    );

    // An instant between two trajectory samples: the reference has it, the
    // trajectory does not.
    let between = gpst(1.0, 450.0 / 86_400.0);
    let mut between_options = OrbitScoreOptions::new(vec![0.0, 40_000.0]);
    between_options.epochs = ScoreEpochs::Instants(vec![reference.epochs[0], between]);
    let report = score_orbit(&trajectory, &reference, &[g01], &between_options).expect("score");
    assert_report_coverage_closes(&report);
    assert_eq!(report.coverage.source_epoch_missing, 1);
    assert_eq!(report.coverage.scored, 1);
    between_options.gaps = GapPolicy::Refuse;
    assert!(matches!(
        score_orbit(&trajectory, &reference, &[g01], &between_options),
        Err(OrbitScoreError::MissingEpoch {
            product: ScoredProduct::Source,
            epoch_index: 1,
            ..
        })
    ));

    // A day after the reference ends: the reference has no state.
    let late = gpst(2.0, 0.0);
    let mut late_options = OrbitScoreOptions::new(vec![0.0, 200_000.0]);
    late_options.epochs = ScoreEpochs::Instants(vec![late]);
    let report = score_orbit(&trajectory, &reference, &[g01], &late_options).expect("score");
    assert_eq!(report.coverage.reference_epoch_missing, 1);
    late_options.gaps = GapPolicy::Refuse;
    assert!(matches!(
        score_orbit(&trajectory, &reference, &[g01], &late_options),
        Err(OrbitScoreError::MissingEpoch {
            product: ScoredProduct::Reference,
            epoch_index: 0,
            ..
        })
    ));

    // An epoch outside every bin is not a gap, even under `Refuse`. The first
    // record is 21 600 s past the trajectory's origin.
    let mut narrow = OrbitScoreOptions::new(vec![0.0, 21_000.0]);
    narrow.gaps = GapPolicy::Refuse;
    let report = score_orbit(&trajectory, &reference, &[g01], &narrow).expect("score");
    assert_eq!(report.coverage.outside_horizon_bins, 13);
}

#[test]
fn invalid_inputs_are_refused() {
    let reference = load_sp3(FINAL_SP3);
    let trajectory = displaced_trajectory(&reference, "IGc20");
    let g01 = sat("G01");
    let refused = |options: &OrbitScoreOptions, satellites: &[GnssSatelliteId]| match score_orbit(
        &trajectory,
        &reference,
        satellites,
        options,
    ) {
        Err(OrbitScoreError::InvalidInput { field, .. }) => field,
        other => panic!("expected InvalidInput, got {other:?}"),
    };

    assert_eq!(
        refused(&OrbitScoreOptions::new(vec![0.0]), &[g01]),
        "horizon_bin_edges_s"
    );
    assert_eq!(
        refused(&OrbitScoreOptions::new(vec![0.0, f64::NAN]), &[g01]),
        "horizon_bin_edges_s"
    );
    assert_eq!(
        refused(&OrbitScoreOptions::new(vec![0.0, f64::INFINITY]), &[g01]),
        "horizon_bin_edges_s"
    );
    assert_eq!(
        refused(&OrbitScoreOptions::new(vec![0.0, 10.0, 10.0]), &[g01]),
        "horizon_bin_edges_s"
    );
    let mut options = OrbitScoreOptions::new(vec![0.0, 40_000.0]);
    options.triad = TriadVelocity::EarthFixed;
    for half in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        options.velocity_half_step_s = half;
        assert_eq!(refused(&options, &[g01]), "velocity_half_step_s");
    }
    options.triad = TriadVelocity::Inertial;
    options.velocity_half_step_s = 0.5;
    assert_eq!(refused(&options, &[g01, g01]), "satellites");
    options.epochs = ScoreEpochs::Instants(vec![reference.epochs[1], reference.epochs[0]]);
    assert_eq!(refused(&options, &[g01]), "epochs");

    let origin = ultra_rapid_1800_cutoff();
    let sample = TrajectorySample {
        satellite: g01,
        epoch: reference.epochs[0],
        position_ecef_m: [2.0e7, 1.0e7, 1.0e7],
        clock_s: None,
    };
    let field = |result: Result<OrbitTrajectory, OrbitScoreError>| match result {
        Err(OrbitScoreError::InvalidInput { field, .. }) => field,
        other => panic!("expected InvalidInput, got {other:?}"),
    };
    assert_eq!(field(OrbitTrajectory::new("IGc20", origin, [])), "samples");
    assert_eq!(
        field(OrbitTrajectory::new("IGc20", origin, [sample, sample])),
        "samples"
    );
    let mut bad = sample;
    bad.position_ecef_m[1] = f64::NAN;
    assert_eq!(
        field(OrbitTrajectory::new("IGc20", origin, [bad])),
        "samples.position_ecef_m"
    );
    let mut bad = sample;
    bad.clock_s = Some(f64::INFINITY);
    assert_eq!(
        field(OrbitTrajectory::new("IGc20", origin, [bad])),
        "samples.clock_s"
    );
}

/// A caller's source that returns one fixed state for every satellite and
/// instant.
struct FixedSource {
    state: OrbitSourceState,
    origin_j2000_s: Option<f64>,
    frame_label: &'static str,
    time_scale: TimeScale,
}

impl OrbitSource for FixedSource {
    fn time_scale(&self) -> TimeScale {
        self.time_scale
    }

    fn frame(&self) -> OrbitFrame {
        OrbitFrame::Label(self.frame_label.to_string())
    }

    fn state_at_j2000_s(
        &self,
        _satellite: GnssSatelliteId,
        _t_j2000_s: f64,
    ) -> Result<OrbitSourceState, sidereon_core::Error> {
        Ok(self.state)
    }

    fn prediction_origin_j2000_s(&self, _satellite: GnssSatelliteId) -> Option<f64> {
        self.origin_j2000_s
    }
}

// A source that hands back a non-finite state, an overflowing one, or a
// non-finite prediction origin is refused with a typed error, never scored
// into NaN statistics.
#[test]
fn non_finite_source_values_are_refused() {
    let reference = load_sp3(FINAL_SP3);
    let g01 = sat("G01");
    let options = OrbitScoreOptions::new(vec![-1.0e6, 1.0e6]);
    let origin = Some(FINAL_START_J2000_S);
    let source = |position_ecef_m: [f64; 3], clock_s: Option<f64>, origin_j2000_s| FixedSource {
        state: OrbitSourceState {
            position_ecef_m,
            clock_s,
        },
        origin_j2000_s,
        frame_label: "IGc20",
        time_scale: TimeScale::Gpst,
    };

    for state in [
        source([f64::NAN, 1.0e7, 1.0e7], None, origin),
        source([2.0e7, 1.0e7, 1.0e7], Some(f64::INFINITY), origin),
    ] {
        assert_eq!(
            score_orbit(&state, &reference, &[g01], &options),
            Err(OrbitScoreError::NonFiniteSourceState {
                satellite: g01,
                epoch_index: 0,
            })
        );
    }
    // A difference of 1.0e308 m per axis is 1.73e308 m long, a finite number,
    // and is scored; 1.7e308 m per axis is 2.9e308 m, beyond any `f64`.
    let report = score_orbit(
        &source([1.0e308, 1.0e308, 1.0e308], None, origin),
        &reference,
        &[g01],
        &options,
    )
    .expect("a finite difference is scored");
    let orbit_3d = report.per_satellite[0].bins[0].orbit_3d.expect("3D");
    assert!((orbit_3d.max_abs_m / (3.0_f64.sqrt() * 1.0e308) - 1.0).abs() < 1.0e-12);
    assert_eq!(
        score_orbit(
            &source([1.7e308, 1.7e308, 1.7e308], None, origin),
            &reference,
            &[g01],
            &options
        ),
        Err(OrbitScoreError::NonFiniteResult { satellite: g01 })
    );
    assert!(matches!(
        score_orbit(
            &source([2.0e7, 1.0e7, 1.0e7], None, Some(f64::NAN)),
            &reference,
            &[g01],
            &options
        ),
        Err(OrbitScoreError::InvalidInput {
            field: "prediction_origin",
            ..
        })
    ));
}

// A satellite one of the products has no records of is missing from that
// product, whatever the source states about its prediction origin. The
// ultra-rapid issued 2026-05-12 00:00 with G05's records taken out, read from
// its flags or with a cut-off, counts G05 as missing from the source and E01
// (in neither product) as missing from the reference, at every epoch, and
// refuses each under `GapPolicy::Refuse` with the product that lacks it.
#[test]
fn a_satellite_without_records_is_missing_not_unpredicted() {
    let reference = load_sp3(FINAL_SP3);
    let without_g05: String = fixture_text(ULTRA_RAPID_0000)
        .lines()
        .filter(|line| !line.starts_with("PG05"))
        .map(|line| format!("{line}\n"))
        .collect();
    let product = parse_text(&without_g05);
    let (g01, g05, e01) = (sat("G01"), sat("G05"), sat("E01"));
    let flagged = PredictedSp3::from_prediction_flags(&product).expect("flags");
    assert_eq!(flagged.prediction_origin_j2000_s(g05), None);
    // 2026-05-12 23:45, the flagged origin of the satellites that have one.
    let cut = PredictedSp3::with_cutoff(&product, gpst(0.0, 23.75 / 24.0)).expect("cut-off");

    for (label, source) in [("flags", &flagged), ("cut-off", &cut)] {
        let mut options = OrbitScoreOptions::new(vec![-3600.0, 0.0, 3600.0, 7200.0, 10_800.0]);
        let report = score_orbit(source, &reference, &[g01, g05, e01], &options).expect("score");
        assert_report_coverage_closes(&report);
        let g05_coverage = satellite_score(&report, g05).coverage;
        assert_eq!(g05_coverage.source_satellite_missing, 13, "{label}");
        assert_eq!(g05_coverage.no_prediction_origin, 0, "{label}");
        assert_eq!(g05_coverage.outside_horizon_bins, 0, "{label}");
        let e01_coverage = satellite_score(&report, e01).coverage;
        assert_eq!(e01_coverage.reference_satellite_missing, 13, "{label}");
        assert_eq!(satellite_score(&report, g01).coverage.scored, 12, "{label}");

        options.gaps = GapPolicy::Refuse;
        assert_eq!(
            score_orbit(source, &reference, &[g05], &options),
            Err(OrbitScoreError::MissingSatellite {
                product: ScoredProduct::Source,
                satellite: g05,
            }),
            "{label}"
        );
        assert_eq!(
            score_orbit(source, &reference, &[e01], &options),
            Err(OrbitScoreError::MissingSatellite {
                product: ScoredProduct::Reference,
                satellite: e01,
            }),
            "{label}"
        );
    }

    // The trimmed 18:00 issue states no origin for anything; a satellite in
    // neither product is still missing from the reference.
    let early = load_sp3(ULTRA_RAPID_1800);
    let unflagged = PredictedSp3::from_prediction_flags(&early).expect("flags");
    let options = OrbitScoreOptions::new(vec![18_000.0, 32_400.0]);
    let report = score_orbit(&unflagged, &reference, &[g01, e01], &options).expect("score");
    assert_eq!(
        satellite_score(&report, g01).coverage.no_prediction_origin,
        13
    );
    assert_eq!(
        satellite_score(&report, e01)
            .coverage
            .reference_satellite_missing,
        13
    );
}

/// One civil epoch label `(year, month, day, hour, minute, second)` and the
/// seconds of motion it is at.
type SyntheticEpoch = ((i32, u32, u32, u32, u32, f64), f64);

/// A synthetic SP3-c product in `time_system`: G01 and G02 on circular orbits
/// of 26 560 km inclined 55 degrees, one record each per label, the position
/// advanced by the label's seconds of motion and turned into the Earth-fixed
/// frame by the nominal Earth rotation over those seconds.
fn synthetic_sp3(time_system: &str, line2: &str, epochs: &[SyntheticEpoch]) -> Sp3 {
    parse_text(&synthetic_sp3_text(time_system, line2, epochs))
}

fn synthetic_sp3_text(time_system: &str, line2: &str, epochs: &[SyntheticEpoch]) -> String {
    let ((year, month, day, hour, minute, second), _) = epochs[0];
    let mut text = format!(
        "#cP{year:4} {month:2} {day:2} {hour:2} {minute:2} {second:11.8}     {count:3} ORBIT IGS14 FIT  TST\n\
         {line2}\n\
         +    2   G01G02  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0\n\
         ++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0\n\
         %c G  cc {time_system} ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n\
         %c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n\
         %f  1.2500000  1.025000000  0.00000000000  0.000000000000000\n\
         %f  0.0000000  0.000000000  0.00000000000  0.000000000000000\n\
         %i    0    0    0    0      0      0      0      0         0\n\
         %i    0    0    0    0      0      0      0      0         0\n\
         /* SYNTHETIC ORBIT SCORING FIXTURE\n",
        count = epochs.len()
    );
    let inclination = 55.0_f64.to_radians();
    let mean_motion = core::f64::consts::TAU / 43_082.0;
    for &((year, month, day, hour, minute, second), elapsed_s) in epochs {
        text.push_str(&format!(
            "*  {year:4} {month:2} {day:2} {hour:2} {minute:2} {second:11.8}\n"
        ));
        for (prn, phase) in [(1, 0.3), (2, 2.1)] {
            let u = phase + mean_motion * elapsed_s;
            let (xi, yi, z) = (
                26_560.0 * libm::cos(u),
                26_560.0 * libm::sin(u) * libm::cos(inclination),
                26_560.0 * libm::sin(u) * libm::sin(inclination),
            );
            let earth_angle = OMEGA_E_DOT_RAD_S * elapsed_s;
            let (x, y) = (
                libm::cos(earth_angle) * xi + libm::sin(earth_angle) * yi,
                libm::cos(earth_angle) * yi - libm::sin(earth_angle) * xi,
            );
            let clock_us = 10.0 * f64::from(prn) + 1.0e-6 * elapsed_s;
            text.push_str(&format!(
                "PG{prn:02}{x:14.6}{y:14.6}{z:14.6}{clock_us:14.6}\n"
            ));
        }
    }
    text.push_str("EOF\n");
    text
}

/// A trajectory that is `reference` offset by a fixed Earth-fixed vector, with
/// one sample per satellite at each of the reference's record epochs.
fn offset_trajectory(reference: &Sp3, offset_m: [f64; 3]) -> OrbitTrajectory {
    let mut samples = Vec::new();
    for (index, &epoch) in reference.epochs.iter().enumerate() {
        for satellite in [sat("G01"), sat("G02")] {
            let state = reference.state(satellite, index).expect("record");
            let r = state.position.as_array();
            samples.push(TrajectorySample {
                satellite,
                epoch,
                position_ecef_m: [r[0] + offset_m[0], r[1] + offset_m[1], r[2] + offset_m[2]],
                clock_s: state.clock_s,
            });
        }
    }
    OrbitTrajectory::new("IGS14", reference.epochs[0], samples).expect("trajectory")
}

/// Every record epoch of both satellites is scored, under either gap policy,
/// and the offset comes back as the 3D difference.
fn assert_every_record_scored(trajectory: &OrbitTrajectory, reference: &Sp3, offset_m: [f64; 3]) {
    let satellites = [sat("G01"), sat("G02")];
    let records = reference.epochs.len();
    for gaps in [GapPolicy::Count, GapPolicy::Refuse] {
        let mut options = OrbitScoreOptions::new(vec![-1.0e6, 1.0e6]);
        options.gaps = gaps;
        let report = score_orbit(trajectory, reference, &satellites, &options).expect("score");
        assert_report_coverage_closes(&report);
        assert_eq!(report.coverage.scored, 2 * records, "{gaps:?}");
        for score in &report.per_satellite {
            let orbit_3d = score.bins[0].orbit_3d.expect("3D");
            // The offset is added to positions of 2.7e7 m, which round at
            // 3.7e-9 m per axis.
            assert!(
                (orbit_3d.max_abs_m - norm3(offset_m)).abs() < 1.0e-7,
                "{} {}",
                score.satellite,
                orbit_3d.max_abs_m
            );
        }
    }
    // Scored at its own instants, the trajectory is found at every one too.
    let mut options = OrbitScoreOptions::new(vec![-1.0e6, 1.0e6]);
    options.epochs = ScoreEpochs::Instants(trajectory.epochs());
    let report = score_orbit(trajectory, reference, &satellites, &options).expect("score");
    assert_eq!(report.coverage.scored, 2 * records);
}

// On 2000-01-01 the split Julian dates of 06:10, 06:35 and 06:55 reduce to
// seconds a unit in the last place away from the whole seconds the reader
// puts the records at. A trajectory sampled at the record epochs is found at
// all thirteen.
#[test]
fn trajectory_samples_at_record_epochs_are_found_near_j2000() {
    let epochs: Vec<SyntheticEpoch> = (0..13)
        .map(|k| {
            (
                (2000, 1, 1, 6 + (k * 5) / 60, (k * 5) % 60, 0.0),
                300.0 * f64::from(k),
            )
        })
        .collect();
    let reference = synthetic_sp3(
        "GPS",
        "## 1042 540000.00000000   300.00000000 51544 0.2500000000000",
        &epochs,
    );
    let off_their_second = reference
        .epochs
        .iter()
        .zip(reference.epochs_j2000_seconds())
        .filter(|(epoch, t)| split_seconds(epoch.julian_date().expect("split")) != *t)
        .count();
    assert_eq!(off_their_second, 3);

    let offset_m = [1.0, -2.0, 0.5];
    let trajectory = offset_trajectory(&reference, offset_m);
    assert_every_record_scored(&trajectory, &reference, offset_m);
}

// A UTC product with a record at the leap second 2016-12-31 23:59:60. The
// reader puts that record one second after 23:59:59; a trajectory sampled at
// the record epochs has its 23:59:59 and 23:59:60 samples one second apart
// too, and is found at all sixteen records.
#[test]
fn trajectory_samples_at_a_leap_second_record_are_found() {
    let epochs: Vec<SyntheticEpoch> = (0..16)
        .map(|k| ((2016, 12, 31, 23, 59, 45.0 + f64::from(k)), f64::from(k)))
        .collect();
    let reference = synthetic_sp3(
        "UTC",
        "## 1929 604785.00000000     1.00000000 57753 0.9998263888889",
        &epochs,
    );
    let seconds = reference.epochs_j2000_seconds();
    assert_eq!(seconds[15] - seconds[14], 1.0);

    let offset_m = [0.25, 0.75, -1.5];
    let trajectory = offset_trajectory(&reference, offset_m);
    assert_eq!(trajectory.epochs().len(), 16);
    assert_every_record_scored(&trajectory, &reference, offset_m);
}

const UTC_SCORING_EPOCHS: [SyntheticEpoch; 5] = [
    ((2016, 12, 31, 23, 59, 58.0), 0.0),
    ((2016, 12, 31, 23, 59, 59.0), 1.0),
    ((2016, 12, 31, 23, 59, 60.0), 2.0),
    ((2016, 12, 31, 23, 59, 60.5), 2.5),
    ((2017, 1, 1, 0, 0, 0.0), 3.0),
];
const UTC_SCORING_HEADER: &str = "## 1929 604798.00000000     1.00000000 57753 0.9999768518519";

#[test]
fn inertial_scores_include_the_leap_second_and_following_midnight() {
    let utc = synthetic_sp3("UTC", UTC_SCORING_HEADER, &UTC_SCORING_EPOCHS);
    let g01 = sat("G01");
    let source = OrbitTrajectory::new(
        "IGS14",
        utc.epochs[1],
        utc.epochs.iter().map(|&epoch| TrajectorySample {
            satellite: g01,
            epoch,
            position_ecef_m: [25.0e6, 4.5e6, 6.5e6],
            clock_s: None,
        }),
    )
    .unwrap();
    assert_eq!(source.epochs(), utc.epochs);
    let provider = Iers2010EarthOrientationProvider::new(Vec::new())
        .unwrap()
        .with_validity(ValidityMode::Permissive);
    let mut options = OrbitScoreOptions::new(vec![-2.0, -1.0, 0.0, 1.0, 1.5, 2.0]);
    options.gaps = GapPolicy::Refuse;
    let oracle = orekit();
    let rows = oracle["scoring_regressions"]["utc_leap_second"]
        .as_array()
        .unwrap();
    for actual in [
        score_orbit(&source, &utc, &[g01], &options).unwrap(),
        score_orbit_with_earth_orientation(&source, &utc, &[g01], &options, &provider).unwrap(),
    ] {
        assert_eq!(actual.coverage.scored, 5);
        assert_eq!(rows.len(), actual.per_satellite[0].bins.len());
        for (bin, row) in actual.per_satellite[0].bins.iter().zip(rows) {
            assert_orekit_scoring_bin(bin, row);
        }
    }
}

#[test]
fn utc_cutoffs_and_flags_distinguish_leap_second_from_midnight() {
    let g01 = sat("G01");
    let utc = synthetic_sp3("UTC", UTC_SCORING_HEADER, &UTC_SCORING_EPOCHS);
    let cutoff = PredictedSp3::with_cutoff(&utc, utc.epochs[1]).unwrap();
    let mut options = OrbitScoreOptions::new(vec![0.0, 1.0, 1.5, 2.0]);
    options.gaps = GapPolicy::Refuse;
    let report = score_orbit(&cutoff, &utc, &[g01], &options).unwrap();
    assert_eq!(report.coverage.outside_horizon_bins, 2);
    for bin in &report.per_satellite[0].bins {
        assert_eq!(bin.count, 1);
        assert_single_sample_stats(bin.orbit_3d.unwrap(), 0.0, "coincident positions");
    }

    let labels = [
        UTC_SCORING_EPOCHS[0],
        UTC_SCORING_EPOCHS[1],
        UTC_SCORING_EPOCHS[2],
        UTC_SCORING_EPOCHS[4],
    ];
    let text = synthetic_sp3_text("UTC", UTC_SCORING_HEADER, &labels);
    let last_g01 = text.lines().rfind(|line| line.starts_with("PG01")).unwrap();
    let flagged = parse_text(&text.replace(last_g01, &format!("{last_g01:79}P")));
    let source = PredictedSp3::from_prediction_flags(&flagged).unwrap();
    assert_eq!(
        source.prediction_origin_instant(g01),
        Some(flagged.epochs[2])
    );
    let seconds = flagged.epochs_j2000_seconds();
    assert_eq!(seconds[2], seconds[3]);
    let mut options = OrbitScoreOptions::new(vec![0.0, 1.0]);
    options.gaps = GapPolicy::Refuse;
    let report = score_orbit(&source, &flagged, &[g01], &options).unwrap();
    assert_eq!(report.coverage.outside_horizon_bins, 3);
    assert_eq!(report.per_satellite[0].bins[0].count, 1);
}

// Positions of G01 are (26 000 km, 2t km, 0) and its clock is (8 + 16t) us.
fn linear_g01_sp3(
    system: &str,
    labels: &[SyntheticEpoch],
    mut clock_us: impl FnMut(f64) -> Option<f64>,
) -> String {
    let text = synthetic_sp3_text(system, UTC_SCORING_HEADER, labels);
    let mut elapsed = labels.iter().map(|&(_, t)| t);
    let mut result = String::new();
    for line in text.lines() {
        if line.starts_with("PG01") {
            let t = elapsed.next().unwrap();
            let y_km = 2.0 * t;
            let clock = clock_us(t).unwrap_or(999_999.999_999);
            result.push_str(&format!(
                "PG01{:14.6}{y_km:14.6}{:14.6}{clock:14.6}",
                26_000.0, 0.0
            ));
        } else {
            result.push_str(line);
        }
        result.push('\n');
    }
    result
}

#[test]
fn off_record_hermite_scores_with_or_without_an_interpolated_clock() {
    let g01 = sat("G01");
    let gps = [
        (2017, 1, 1, 0, 0, 0.0),
        (2017, 1, 1, 0, 0, 0.5),
        (2017, 1, 1, 0, 0, 1.0),
    ];
    let utc = [
        UTC_SCORING_EPOCHS[2].0,
        UTC_SCORING_EPOCHS[3].0,
        UTC_SCORING_EPOCHS[4].0,
    ];
    for (system, [first, middle, last]) in [("GPS", gps), ("UTC", utc)] {
        let epochs = [(first, 0.0), (last, 1.0)];
        let query = synthetic_sp3(system, UTC_SCORING_HEADER, &[(middle, 0.5)]).epochs[0];
        for have_clock in [true, false] {
            let reference = parse_text(&linear_g01_sp3(system, &epochs, |t| {
                (t == 0.0 || have_clock).then_some(8.0 + 16.0 * t)
            }));
            let source = OrbitTrajectory::new(
                "IGS14",
                reference.epochs[0],
                [TrajectorySample {
                    satellite: g01,
                    epoch: query,
                    position_ecef_m: [26_000_000.0, 1000.0, 3.0],
                    clock_s: Some(0.0),
                }],
            )
            .unwrap();
            let mut options = OrbitScoreOptions::new(vec![0.0, 0.5]);
            options.epochs = ScoreEpochs::Instants(vec![query]);
            options.triad = TriadVelocity::EarthFixed;
            options.clock_datum = ClockDatum::Unadjusted;
            options.gaps = GapPolicy::Refuse;
            let report =
                score_orbit_with_hermite_reference(&source, &reference, &[g01], &options, None)
                    .unwrap();
            let bin = &report.per_satellite[0].bins[0];
            assert_eq!(bin.count, 1, "{system}");
            assert_single_sample_stats(bin.orbit_3d.unwrap(), 3.0, system);
            assert_eq!(bin.clock_count, usize::from(have_clock), "{system}");
            if have_clock {
                assert_single_sample_stats(bin.clock.unwrap(), (-16.0 * 1.0e-6) * C_M_S, system);
            }
        }
    }
}

// Between records, the inertial reference clock is the linear product clock
// of the default SP3 evaluation. A spline through these quadratic clocks would
// return the quadratic's value instead.
#[test]
fn off_record_hermite_clock_is_the_default_product_clock() {
    let g01 = sat("G01");
    let labels: Vec<SyntheticEpoch> = (0..12)
        .map(|second| ((2017, 1, 1, 0, 0, f64::from(second)), f64::from(second)))
        .collect();
    let reference = parse_text(&linear_g01_sp3("GPS", &labels, |t| {
        Some(8.0 + 16.0 * t + 0.5 * t * t)
    }));
    let query =
        synthetic_sp3("GPS", UTC_SCORING_HEADER, &[((2017, 1, 1, 0, 0, 5.5), 5.5)]).epochs[0];
    let t = reference.epochs_j2000_seconds()[5] + 0.5;
    let expected = reference
        .position_at_j2000_seconds(g01, t)
        .unwrap()
        .clock_s
        .unwrap();
    // The record midpoint is 111.25 us; the quadratic gives 111.125 us.
    assert!((expected - 111.25e-6).abs() < 1.0e-18);
    let source = OrbitTrajectory::new(
        "IGS14",
        reference.epochs[0],
        [TrajectorySample {
            satellite: g01,
            epoch: query,
            position_ecef_m: [26_000_000.0, 11_000.0, 3.0],
            clock_s: Some(0.0),
        }],
    )
    .unwrap();
    let mut options = OrbitScoreOptions::new(vec![0.0, 10.0]);
    options.epochs = ScoreEpochs::Instants(vec![query]);
    options.triad = TriadVelocity::EarthFixed;
    options.clock_datum = ClockDatum::Unadjusted;
    options.gaps = GapPolicy::Refuse;
    let report =
        score_orbit_with_hermite_reference(&source, &reference, &[g01], &options, None).unwrap();
    let bin = &report.per_satellite[0].bins[0];
    assert_eq!(bin.clock_count, 1);
    assert_single_sample_stats(bin.clock.unwrap(), -expected * C_M_S, "linear clock");

    // The reference velocity comes from the Hermite interpolation, not from a
    // difference over half steps.
    options.velocity_half_step_s = 0.25;
    assert!(matches!(
        score_orbit_with_hermite_reference(&source, &reference, &[g01], &options, None),
        Err(OrbitScoreError::InvalidInput {
            field: "velocity_half_step_s",
            ..
        })
    ));
}

#[test]
fn utc_prediction_prefers_a_record_and_interpolates_a_missing_record() {
    let g01 = sat("G01");
    let mut labels: Vec<_> = (47..=60)
        .map(|second| {
            (
                (2016, 12, 31, 23, 59, f64::from(second)),
                f64::from(second - 47),
            )
        })
        .collect();
    labels.extend((0..=4).map(|second| {
        (
            (2017, 1, 1, 0, 0, f64::from(second)),
            f64::from(second + 14),
        )
    }));
    let clock_us = |t| Some(8.0 + 16.0 * t);
    let full = linear_g01_sp3("UTC", &labels, clock_us);
    let reference = parse_text(&full);
    let midnight = 14;
    let midnight_g01 = full
        .lines()
        .filter(|line| line.starts_with("PG01"))
        .nth(midnight)
        .unwrap();
    let mut stripped = labels;
    stripped.remove(midnight);
    for product in [
        parse_text(&full.replace(&format!("{midnight_g01}\n"), "")),
        parse_text(&linear_g01_sp3("UTC", &stripped, clock_us)),
    ] {
        let product =
            product.with_interpolation_options(Sp3InterpolationOptions::new(2.0).unwrap());
        let source = PredictedSp3::with_cutoff(&product, reference.epochs[0]).unwrap();
        let seconds = reference.epochs_j2000_seconds();
        assert_eq!(seconds[midnight - 1], seconds[midnight]);
        for (index, &second) in seconds
            .iter()
            .enumerate()
            .take(midnight + 1)
            .skip(midnight - 1)
        {
            let expected = reference.state(g01, index).unwrap();
            let actual = source
                .state_at_record_instant(g01, reference.epochs[index], second)
                .unwrap();
            assert_eq!(
                actual.position_ecef_m.map(f64::to_bits),
                expected.position.as_array().map(f64::to_bits)
            );
            assert_eq!(
                actual.clock_s.unwrap().to_bits(),
                expected.clock_s.unwrap().to_bits()
            );
        }
    }
}

// With records only to 00:00:02 the missing 00:00:00 record sits before the
// last two records of the clock arc, which is interpolated on the seconds
// after 00:00:00: -14 through -1, then 1 and 2, so its last interval is half
// the one before it. The clock there is SciPy `CubicSpline`'s on those nodes
// (`fixtures/sp3/scipy_clock_spline_endpoints.json`), 232 us, the clock the
// record would have carried.
#[test]
fn utc_prediction_interpolates_a_missing_record_before_the_clock_arc_end() {
    let doc: Value = serde_json::from_str(include_str!(
        "fixtures/sp3/scipy_clock_spline_endpoints.json"
    ))
    .unwrap();
    let case = doc["node_cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "utc_record_offsets_gap_before_arc_end")
        .unwrap();
    let nodes: Vec<f64> = (-14..0).chain(1..=2).map(f64::from).collect();
    let fixture_nodes: Vec<f64> = case["x_s"]
        .as_array()
        .unwrap()
        .iter()
        .map(|node| node.as_f64().unwrap())
        .collect();
    assert_eq!(fixture_nodes, nodes);
    assert_eq!(case["queries"][0]["t_s"].as_f64(), Some(0.0));
    let scipy_us = f64::from_bits(
        u64::from_str_radix(
            case["queries"][0]["clock_us_bits"]
                .as_str()
                .unwrap()
                .strip_prefix("0x")
                .unwrap(),
            16,
        )
        .unwrap(),
    );

    let g01 = sat("G01");
    let mut labels: Vec<_> = (47..=60)
        .map(|second| {
            (
                (2016, 12, 31, 23, 59, f64::from(second)),
                f64::from(second - 47),
            )
        })
        .collect();
    labels.extend((0..=2).map(|second| {
        (
            (2017, 1, 1, 0, 0, f64::from(second)),
            f64::from(second + 14),
        )
    }));
    let clock_us = |t| Some(8.0 + 16.0 * t);
    let full = linear_g01_sp3("UTC", &labels, clock_us);
    let reference = parse_text(&full);
    let midnight = 14;
    let midnight_g01 = full
        .lines()
        .filter(|line| line.starts_with("PG01"))
        .nth(midnight)
        .unwrap();
    let mut stripped = labels;
    stripped.remove(midnight);
    let seconds = reference.epochs_j2000_seconds();
    for product in [
        parse_text(&full.replace(&format!("{midnight_g01}\n"), "")),
        parse_text(&linear_g01_sp3("UTC", &stripped, clock_us)),
    ] {
        let product =
            product.with_interpolation_options(Sp3InterpolationOptions::new(2.0).unwrap());
        let source = PredictedSp3::with_cutoff(&product, reference.epochs[0]).unwrap();
        let actual = source
            .state_at_record_instant(g01, reference.epochs[midnight], seconds[midnight])
            .unwrap();
        assert_eq!(
            actual.clock_s.unwrap().to_bits(),
            (scipy_us * 1.0e-6).to_bits()
        );
        assert_eq!(
            actual.clock_s.unwrap().to_bits(),
            reference
                .state(g01, midnight)
                .unwrap()
                .clock_s
                .unwrap()
                .to_bits()
        );
    }
}

// A velocity half step below the spacing of `f64` seconds at the epochs
// (1.2e-7 s in 2026) leaves the finite difference no step on the Earth-fixed
// triad. It is refused.
#[test]
fn a_velocity_half_step_that_rounds_away_is_refused() {
    let reference = load_sp3(FINAL_SP3);
    let trajectory = displaced_trajectory(&reference, "IGc20");
    let mut options = OrbitScoreOptions::new(vec![0.0, 40_000.0]);
    options.triad = TriadVelocity::EarthFixed;
    for half_step_s in [1.0e-8, 5.0e-8] {
        options.velocity_half_step_s = half_step_s;
        assert!(matches!(
            score_orbit(&trajectory, &reference, &trajectory_satellites(), &options),
            Err(OrbitScoreError::InvalidInput {
                field: "velocity_half_step_s",
                ..
            })
        ));
    }
    // Two units of that spacing is a step, and is scored.
    options.velocity_half_step_s = 2.5e-7;
    let report =
        score_orbit(&trajectory, &reference, &trajectory_satellites(), &options).expect("score");
    assert_eq!(report.coverage.scored, 13 * 4);
}

// An SP3 product in IRNSS time is read on the GPS time axis but is not in GPS
// time. Scoring it against a GPS-time product, or a GPS-time source against
// it, is refused, as merging the two is; two IRNSS-time products score as two
// GPS-time ones do.
#[test]
fn irnss_time_is_not_gps_time() {
    let irnss =
        |name: &str| parse_text(&fixture_text(name).replacen("%c G  cc GPS", "%c G  cc IRN", 1));
    let reference = load_sp3(FINAL_SP3);
    let irnss_reference = irnss(FINAL_SP3);
    assert_eq!(irnss_reference.header.time_system, Sp3TimeSystem::Irnss);
    assert_eq!(irnss_reference.header.time_scale, TimeScale::Gpst);
    let options = OrbitScoreOptions::new(vec![-3600.0, 0.0, 3600.0, 7200.0, 10_800.0]);
    let satellites = reference.satellites();

    let gps_product = load_sp3(ULTRA_RAPID_0000);
    let irnss_product = irnss(ULTRA_RAPID_0000);
    let gps_source = PredictedSp3::from_prediction_flags(&gps_product).expect("flags");
    let irnss_source = PredictedSp3::from_prediction_flags(&irnss_product).expect("flags");
    assert_eq!(
        score_orbit(&irnss_source, &reference, satellites, &options),
        Err(OrbitScoreError::TimeSystemLabelMismatch {
            orbit_source: Sp3TimeSystem::Irnss,
            reference: Sp3TimeSystem::Gps,
        })
    );
    let gps_mismatch = Err(OrbitScoreError::TimeSystemLabelMismatch {
        orbit_source: Sp3TimeSystem::Gps,
        reference: Sp3TimeSystem::Irnss,
    });
    assert_eq!(
        score_orbit(&gps_source, &irnss_reference, satellites, &options),
        gps_mismatch
    );
    let trajectory = displaced_trajectory(&reference, "IGc20");
    assert_eq!(
        score_orbit(&trajectory, &irnss_reference, satellites, &options),
        gps_mismatch
    );
    let nav = std::fs::read_to_string(fixture_path("nav/ESBC00DNK_R_20201770000_01D_MN.rnx"))
        .expect("read broadcast fixture");
    let broadcast = BroadcastEphemeris::from_nav(&nav).expect("parse broadcast");
    let broadcast_source =
        BroadcastOrbit::new(&broadcast, ultra_rapid_1800_cutoff()).expect("broadcast source");
    assert_eq!(
        score_orbit(&broadcast_source, &irnss_reference, satellites, &options),
        gps_mismatch
    );

    let irnss_report =
        score_orbit(&irnss_source, &irnss_reference, satellites, &options).expect("score");
    let gps_report = score_orbit(&gps_source, &reference, satellites, &options).expect("score");
    assert_eq!(irnss_report, gps_report);
}

// A blank frame label states no frame. A trajectory is refused one; an
// asserted label set holding a blank label is refused, as the merge refuses
// it; and a source with a blank label never matches the reference.
#[test]
fn blank_frame_labels_are_refused() {
    let reference = load_sp3(FINAL_SP3);
    let g01 = sat("G01");
    let sample = TrajectorySample {
        satellite: g01,
        epoch: reference.epochs[0],
        position_ecef_m: [2.0e7, 1.0e7, 1.0e7],
        clock_s: None,
    };
    for label in ["", "   "] {
        assert!(matches!(
            OrbitTrajectory::new(label, ultra_rapid_1800_cutoff(), [sample]),
            Err(OrbitScoreError::InvalidInput {
                field: "frame_label",
                ..
            })
        ));
    }

    let blank = FixedSource {
        state: OrbitSourceState {
            position_ecef_m: [2.0e7, 1.0e7, 1.0e7],
            clock_s: None,
        },
        origin_j2000_s: Some(FINAL_START_J2000_S),
        frame_label: "",
        time_scale: TimeScale::Gpst,
    };
    let mut options = OrbitScoreOptions::new(vec![-1.0e6, 1.0e6]);
    assert_eq!(
        score_orbit(&blank, &reference, &[g01], &options),
        Err(OrbitScoreError::FrameMismatch {
            orbit_source: String::new(),
            reference: "IGc20".to_string(),
        })
    );
    for labels in [vec!["", "IGc20"], vec!["IGc20"]] {
        options.frame_reconciliation.asserted_equivalent_label_sets =
            vec![Sp3FrameLabelSet::new(labels)];
        assert!(matches!(
            score_orbit(&blank, &reference, &[g01], &options),
            Err(OrbitScoreError::InvalidInput {
                field: "frame_reconciliation.asserted_equivalent_label_sets",
                ..
            })
        ));
    }
}

/// A synthetic GPS-time product with records every 300 s from 11:00 to 13:00
/// on 2000-01-01, so that one record is at J2000 itself (`t = 0`).
fn j2000_reference() -> Sp3 {
    let epochs: Vec<SyntheticEpoch> = (0..25)
        .map(|k| {
            (
                (2000, 1, 1, 11 + (k * 5) / 60, (k * 5) % 60, 0.0),
                300.0 * f64::from(k),
            )
        })
        .collect();
    synthetic_sp3(
        "GPS",
        "## 1042 558000.00000000   300.00000000 51544 0.4583333333333",
        &epochs,
    )
}

// At J2000 the seconds axis is fine enough that `t +- h` stays apart from `t`
// for any half step. Far below the 1e-8 s resolution of SP3 epochs the
// interpolated positions, rounding at 3.7e-9 m, no longer resolve the motion:
// every step below 1e-8 s is refused as too short on the Earth-fixed finite-
// difference triad. On the inertial Hermite triad, `velocity_half_step_s` does
// not apply.
#[test]
fn a_velocity_half_step_below_the_sp3_epoch_resolution_is_refused() {
    let reference = j2000_reference();
    assert!(reference.epochs_j2000_seconds().contains(&0.0));
    let trajectory = offset_trajectory(&reference, [1.0, -2.0, 0.5]);
    let satellites = [sat("G01"), sat("G02")];
    for t_s in [0, 300] {
        let mut options = OrbitScoreOptions::new(vec![-1.0e6, 1.0e6]);
        options.epochs = ScoreEpochs::Instants(vec![Instant::from_nanos(
            TimeScale::Gpst,
            i128::from(t_s) * 1_000_000_000,
        )]);
        options.triad = TriadVelocity::EarthFixed;
        for half_step_s in [5.0e-9, 1.0e-11, 1.0e-12, 1.0e-300, 1.0e-310] {
            options.velocity_half_step_s = half_step_s;
            assert!(
                matches!(
                    score_orbit(&trajectory, &reference, &satellites, &options),
                    Err(OrbitScoreError::InvalidInput {
                        field: "velocity_half_step_s",
                        ..
                    })
                ),
                "t {t_s} s, h {half_step_s:e}"
            );
        }
        // At 1e-8 s the motion over the step is 2e4 times the rounding.
        options.velocity_half_step_s = 1.0e-8;
        let report = score_orbit(&trajectory, &reference, &satellites, &options).expect("score");
        assert_eq!(report.coverage.scored, 2, "t {t_s} s, EarthFixed");
    }
}

#[test]
fn local_orbital_frames_use_finite_subnormal_axis_norms() {
    let oracle = orekit();
    let rows = &oracle["scoring_regressions"];
    let tiny = libm::scalbn(1.0, -537);
    let huge = libm::scalbn(1.0, 540);
    let r = [tiny, tiny * 0.5, 0.0];
    let v = [0.0, huge, 0.0];
    let result = rtn_components([1.0, 0.0, 0.0], r, v).unwrap();
    assert_eq!(
        [result.radial_m, result.transverse_m, result.normal_m].map(f64::to_bits),
        vec3(&rows["qsw_subnormal_m"]).map(f64::to_bits),
    );
    let result =
        tnw_components([0.0, 1.0, 0.0], [huge, 0.0, 0.0], [0.0, tiny, tiny * 0.5]).unwrap();
    assert_eq!(
        result.map(f64::to_bits),
        vec3(&rows["tnw_subnormal_m"]).map(f64::to_bits),
    );
}

#[test]
fn hermite_uses_available_satellite_records() {
    let full_text = fixture_text(FINAL_SP3);
    let last_g01_line = full_text
        .lines()
        .enumerate()
        .filter(|(_, line)| line.starts_with("PG01"))
        .map(|(idx, _)| idx)
        .last()
        .expect("last PG01 record");
    let gapped_text: String = full_text
        .lines()
        .enumerate()
        .filter(|(idx, _)| *idx != last_g01_line)
        .map(|(_, line)| format!("{line}\n"))
        .collect();
    let reference = parse_text(&gapped_text);
    let source_product = load_sp3(ULTRA_RAPID_0000);
    let source = PredictedSp3::from_prediction_flags(&source_product).expect("flags");
    let g01 = sat("G01");

    let mut options = OrbitScoreOptions::new((0..=13).map(|i| f64::from(i) * STEP_S).collect());
    options.clock_datum = ClockDatum::Unadjusted;
    let report = score_orbit(&source, &reference, &[g01], &options).expect("counted gaps");
    assert_report_coverage_closes(&report);
    assert_eq!(report.coverage.scored, 12);
    assert_eq!(report.coverage.reference_epoch_missing, 1);
    assert_eq!(report.coverage.reference_satellite_missing, 0);
    let oracle = orekit();
    let rows = oracle["scoring_regressions"]["sparse_g01"]
        .as_array()
        .unwrap();
    assert_eq!(rows.len(), 12);
    for (bin, row) in report.per_satellite[0].bins[..12].iter().zip(rows) {
        assert_orekit_scoring_bin(bin, row);
    }

    options.gaps = GapPolicy::Refuse;
    assert_eq!(
        score_orbit(&source, &reference, &[g01], &options),
        Err(OrbitScoreError::MissingEpoch {
            product: ScoredProduct::Reference,
            satellite: g01,
            epoch_index: 12,
            error: sidereon_core::Error::UnknownSatellite(g01),
        })
    );
    options.triad = TriadVelocity::EarthFixed;
    assert_eq!(
        score_orbit_with_hermite_reference(&source, &reference, &[g01], &options, None),
        Err(OrbitScoreError::MissingEpoch {
            product: ScoredProduct::Reference,
            satellite: g01,
            epoch_index: 12,
            error: sidereon_core::Error::UnknownSatellite(g01),
        })
    );
}

#[test]
fn unadjusted_clock_mean_starts_at_positive_zero() {
    let text = fixture_text(FINAL_SP3).replacen("    276.154723", "      0.000000", 1);
    let reference = parse_text(&text);
    let g01 = sat("G01");
    let state = reference.state(g01, 0).unwrap();
    assert_eq!(state.clock_s.unwrap().to_bits(), 0.0_f64.to_bits());
    let source = FixedSource {
        state: OrbitSourceState {
            position_ecef_m: state.position.as_array(),
            clock_s: Some(-0.0),
        },
        origin_j2000_s: Some(FINAL_START_J2000_S - 1.0),
        frame_label: "IGc20",
        time_scale: TimeScale::Gpst,
    };
    let mut options = OrbitScoreOptions::new(vec![0.0, 1.0]);
    options.clock_datum = ClockDatum::Unadjusted;
    let report = score_orbit(&source, &reference, &[g01], &options).unwrap();
    let clock = report.per_satellite[0].bins[0].clock.unwrap();
    assert_eq!(clock.mean_m.to_bits(), 0.0_f64.to_bits());
}
