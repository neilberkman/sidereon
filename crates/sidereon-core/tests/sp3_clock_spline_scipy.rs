#![cfg(sidereon_repo_tests)]
//! Sample-backed SP3 clock interpolation against `scipy.interpolate.CubicSpline`
//! on clock sub-arcs whose two end intervals differ.
//!
//! `fixtures/sp3/scipy_clock_spline_endpoints.json` is written by
//! `fixtures-generators/generate_sp3_clock_spline.sh` with contraction disabled
//! in SciPy's polynomial evaluator and Reference BLAS/LAPACK. Each product case
//! is one satellite's clock series on a uniform GPS-time grid: a missing clock before the last
//! node or after the first, a clock event bounding the sub-arc with a missing
//! clock beside it, and sub-arcs of two, three and four nodes. The expected
//! values are SciPy's on the sub-arc nodes, in microseconds; the source's
//! clock is that value times `1e-6`.
//!
//! Parsed `Sp3` products evaluate clocks linearly as in RTKLIB `pephpos`
//! (pinned in `tests/rtklib_sp3_node_oracle.rs`), while cubic-clock sources
//! (`PreciseEphemerisSamples`, sample-built `PreciseEphemerisInterpolant`, and
//! Version 2 `MmapPreciseEphemerisInterpolant` stores) evaluate the per-arc
//! SciPy cubic clock spline.
//!
//! A case with gaps is built twice: once with the satellite's record left out
//! at each gap, once with the record kept and its clock set to the bad-clock
//! value. Both leave the same clock nodes. The position gap threshold is
//! widened so every query also has a position; it does not touch the clock.

use serde_json::Value;
use sidereon_core::astro::time::ExactEpoch;
use sidereon_core::ephemeris::{
    MmapPreciseEphemerisInterpolant, PreciseEphemerisInterpolant, PreciseEphemerisSamples, Sp3,
    Sp3InterpolationOptions,
};
use sidereon_core::{GnssSatelliteId, GnssSystem};

const FIXTURE: &str = include_str!("fixtures/sp3/scipy_clock_spline_endpoints.json");
const US_TO_S: f64 = 1.0e-6;

#[derive(Clone, Copy, Debug)]
enum Gap {
    MissingRecord,
    BadClock,
}

fn fixture() -> Value {
    serde_json::from_str(FIXTURE).expect("parse SciPy clock spline fixture")
}

fn hex_bits(value: &Value) -> f64 {
    let text = value.as_str().expect("hexadecimal bits");
    let digits = text.strip_prefix("0x").expect("0x prefix");
    f64::from_bits(u64::from_str_radix(digits, 16).expect("bits"))
}

fn indices(value: &Value) -> Vec<usize> {
    value
        .as_array()
        .expect("index list")
        .iter()
        .map(|index| index.as_u64().expect("index") as usize)
        .collect()
}

fn g01() -> GnssSatelliteId {
    GnssSatelliteId::new(GnssSystem::Gps, 1).expect("G01")
}

/// SP3-c text for `case`: G01 carries the case's clock series, G02 a record at
/// every epoch, from 2020-06-24 00:00:00 GPST at the case's interval.
fn product_text(case: &Value, gap: Gap) -> String {
    let interval_s = case["interval_s"].as_u64().expect("interval");
    let interval_f = interval_s as f64;
    let epochs = case["epochs"].as_u64().expect("epoch count") as usize;
    let gaps = indices(&case["gaps"]);
    let events = indices(&case["events"]);
    let clocks: Vec<&str> = case["clock_us"]
        .as_array()
        .expect("clock values")
        .iter()
        .map(|value| value.as_str().expect("clock text"))
        .collect();
    assert_eq!(clocks.len(), epochs);

    let mut text = format!(
        "#cP2020  6 24  0  0  0.00000000     {epochs:3} ORBIT IGS14 FIT  TST\n\
         ## 2111 259200.00000000 {interval_f:14.8} 59024 0.0000000000000\n\
         +    2   G01G02  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0\n\
         ++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0\n\
         %c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n\
         %c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n\
         %f  1.2500000  1.025000000  0.00000000000  0.000000000000000\n\
         %f  0.0000000  0.000000000  0.00000000000  0.000000000000000\n\
         %i    0    0    0    0      0      0      0      0         0\n\
         %i    0    0    0    0      0      0      0      0         0\n\
         /* SYNTHETIC SP3 CLOCK SUB-ARC FIXTURE\n"
    );
    for (index, clock) in clocks.iter().enumerate() {
        let elapsed_s = index as u64 * interval_s;
        let (hour, minute) = (elapsed_s / 3600, elapsed_s % 3600 / 60);
        let second = (elapsed_s % 60) as f64;
        text.push_str(&format!(
            "*  2020  6 24 {hour:2} {minute:2} {second:11.8}\n"
        ));
        let angle = elapsed_s as f64 * core::f64::consts::TAU / 43_082.0;
        let (x, y, z) = (
            26_560.0 * libm::cos(angle),
            26_560.0 * libm::sin(angle) * 0.6,
            26_560.0 * libm::sin(angle) * 0.8,
        );
        let is_gap = gaps.contains(&index);
        if !(is_gap && matches!(gap, Gap::MissingRecord)) {
            let clock = if is_gap { "999999.999999" } else { clock };
            let record = format!("PG01{x:14.6}{y:14.6}{z:14.6}{clock:>14}");
            if events.contains(&index) {
                text.push_str(&format!("{record:74}E\n"));
            } else {
                text.push_str(&record);
                text.push('\n');
            }
        }
        text.push_str(&format!(
            "PG02{:14.6}{:14.6}{:14.6}{:14.6}\n",
            -y,
            x,
            z,
            -45.5 + 1.0e-3 * index as f64
        ));
    }
    text.push_str("EOF\n");
    text
}

#[test]
fn clock_matches_scipy_on_sub_arcs_with_uneven_end_intervals() {
    let doc = fixture();
    let reference = &doc["provenance"];
    assert_eq!(reference["blas_lapack"], "Reference BLAS/LAPACK 3.12.1");
    for flags in ["scipy_ppoly_flags", "blas_lapack_flags"] {
        assert!(reference[flags]
            .as_str()
            .expect("reference compiler flags")
            .split_whitespace()
            .any(|flag| flag == "-ffp-contract=off"));
    }
    assert_eq!(doc["satellite"], "G01");
    assert_eq!(doc["first_epoch_gpst"], "2020-06-24T00:00:00");
    let cases = doc["cases"].as_array().expect("product cases");
    assert_eq!(cases.len(), 9);
    for case in cases {
        let name = case["name"].as_str().expect("case name");
        let forms: &[Gap] = if indices(&case["gaps"]).is_empty() {
            &[Gap::BadClock]
        } else {
            &[Gap::MissingRecord, Gap::BadClock]
        };
        for &gap in forms {
            let options = Sp3InterpolationOptions::new(2.5)
                .expect("options")
                .with_extrapolate(true);
            let product = Sp3::parse(product_text(case, gap).as_bytes())
                .expect("parse synthetic SP3")
                .with_interpolation_options(options);
            let samples = PreciseEphemerisSamples::from_cubic_clock_samples(
                product.precise_ephemeris_samples(),
            )
            .expect("build sample-backed source")
            .with_interpolation_options(options);
            let cached = PreciseEphemerisInterpolant::from_precise_ephemeris_samples(&samples);
            let store_bytes = cached.to_mmap_store_bytes().expect("write V2 store");
            let mapped = MmapPreciseEphemerisInterpolant::from_vec(store_bytes)
                .expect("open V2 store")
                .with_extrapolate(true);

            // The sub-arc SciPy was given is the product's own node axis.
            let seconds = product.epochs_j2000_seconds();
            let arc_x: Vec<f64> = case["arc_x_j2000_s"]
                .as_array()
                .expect("arc nodes")
                .iter()
                .map(|value| value.as_f64().expect("node seconds"))
                .collect();
            let arc_epochs = indices(&case["arc_epochs"]);
            assert_eq!(
                arc_epochs.iter().map(|&k| seconds[k]).collect::<Vec<_>>(),
                arc_x,
                "{name} {gap:?}"
            );

            for query in case["queries"].as_array().expect("queries") {
                let t = query["t_j2000_s"].as_f64().expect("query seconds");
                let expected = hex_bits(&query["sample_clock_us_bits"]) * US_TO_S;
                let exact_query = ExactEpoch::from_binary_j2000_seconds(t).expect("exact query");

                let scalar = samples
                    .position_at_j2000_seconds(g01(), t)
                    .unwrap_or_else(|error| panic!("{name} {gap:?} {t} samples: {error}"));
                assert_eq!(
                    scalar.clock_s.expect("clock").to_bits(),
                    expected.to_bits(),
                    "{name} {gap:?} {t} samples"
                );

                let cached_scalar = cached
                    .position_at_j2000_seconds(g01(), t)
                    .unwrap_or_else(|error| panic!("{name} {gap:?} {t} cached: {error}"));
                assert_eq!(
                    cached_scalar.clock_s.expect("clock").to_bits(),
                    expected.to_bits(),
                    "{name} {gap:?} {t} cached"
                );
                let cached_exact = cached
                    .position_at_epoch_query(g01(), &exact_query)
                    .unwrap_or_else(|error| panic!("{name} {gap:?} {t} cached exact: {error}"));
                assert_eq!(
                    cached_exact.clock_s.expect("clock").to_bits(),
                    expected.to_bits(),
                    "{name} {gap:?} {t} cached exact query"
                );

                let mapped_scalar = mapped
                    .position_at_j2000_seconds(g01(), t)
                    .unwrap_or_else(|error| panic!("{name} {gap:?} {t} mapped: {error}"));
                assert_eq!(
                    mapped_scalar.clock_s.expect("clock").to_bits(),
                    expected.to_bits(),
                    "{name} {gap:?} {t} mapped"
                );
                let mapped_exact = mapped
                    .position_at_epoch_query(g01(), &exact_query)
                    .unwrap_or_else(|error| panic!("{name} {gap:?} {t} mapped exact: {error}"));
                assert_eq!(
                    mapped_exact.clock_s.expect("clock").to_bits(),
                    expected.to_bits(),
                    "{name} {gap:?} {t} mapped exact query"
                );
            }
        }
    }
}
