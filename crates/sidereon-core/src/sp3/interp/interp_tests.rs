use super::{
    eval_cubic_spline_for_test as eval_spline, fit_clock_spline_arcs, instant_to_j2000_seconds,
    interpolate_fitted_clock, interpolate_fitted_clock_at_epoch_query,
    interpolate_position_neville, neville_window, precise_node_j2000_seconds_from_instant,
    PreciseQuery, DEFAULT_GAP_THRESHOLD_FACTOR, NEVILLE_POINTS,
};
use crate::astro::constants::time::SECONDS_PER_DAY_I64;
use crate::astro::time::civil::{J2000_JULIAN_DAY_NUMBER, J2000_NOON_OFFSET_S};
use crate::astro::time::j2000_seconds_from_split;
use crate::astro::time::model::{Instant, JulianDateSplit, TimeScale};
use crate::astro::time::scales::julian_day_number;
use crate::astro::time::ExactEpoch;
use crate::constants::{J2000_JD, SECONDS_PER_DAY};
use crate::tolerances::WHOLE_SECOND_EPS_S;
use crate::Error;

const KM_TO_M: f64 = 1_000.0;
const US_TO_S: f64 = 1.0e-6;

// --- shared cubic-spline evaluator coverage (clock channel) ---

/// SciPy `CubicSpline` values written by
/// `fixtures-generators/generate_sp3_clock_spline.py`.
const SCIPY_CLOCK_SPLINE: &str =
    include_str!("../../../tests/fixtures/sp3/scipy_clock_spline_endpoints.json");

/// The spline evaluator on the fixture's node cases against SciPy
/// `CubicSpline`, bit for bit: n == 2, where not-a-knot becomes the straight
/// Hermite through both nodes; n == 3, where SciPy solves the dense parabola
/// system with `scipy.linalg.solve`; and the record-offset axis a UTC
/// prediction source interpolates a missing record on, whose last interval is
/// half the one before it.
#[test]
fn small_node_count_special_cases() {
    let doc: serde_json::Value = serde_json::from_str(SCIPY_CLOCK_SPLINE).expect("fixture");
    let cases = doc["node_cases"].as_array().expect("node cases");
    assert_eq!(cases.len(), 3);
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let x: Vec<f64> = case["x_s"]
            .as_array()
            .expect("nodes")
            .iter()
            .map(|value| value.as_f64().expect("node seconds"))
            .collect();
        let y: Vec<f64> = case["clock_us"]
            .as_array()
            .expect("values")
            .iter()
            .map(|value| value.as_str().expect("value").parse().expect("clock us"))
            .collect();
        for query in case["queries"].as_array().expect("queries") {
            let t = query["t_s"].as_f64().expect("query");
            let digits = query["clock_us_bits"]
                .as_str()
                .and_then(|text| text.strip_prefix("0x"))
                .expect("hexadecimal bits");
            let expected = u64::from_str_radix(digits, 16).expect("bits");
            let actual = eval_spline(&x, &y, t).to_bits();
            assert_eq!(actual, expected, "{name} at {t}: {actual:#018x}");
        }
    }
}

/// Fitted clock spline sub-arcs match SciPy `CubicSpline` bit for bit on all
/// nine uneven-end-interval cases directly on the microsecond node axis, for
/// both scalar and `ExactEpochQuery` evaluation.
#[test]
fn clock_spline_matches_scipy_on_all_product_sub_arcs() {
    let doc: serde_json::Value = serde_json::from_str(SCIPY_CLOCK_SPLINE).expect("fixture");
    let cases = doc["cases"].as_array().expect("product cases");
    assert_eq!(cases.len(), 9);
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let interval_s = case["interval_s"].as_f64().expect("interval");
        let epochs = case["epochs"].as_u64().expect("epochs") as usize;
        let gaps: Vec<usize> = case["gaps"]
            .as_array()
            .expect("gaps")
            .iter()
            .map(|v| v.as_u64().expect("gap") as usize)
            .collect();
        let events: Vec<usize> = case["events"]
            .as_array()
            .expect("events")
            .iter()
            .map(|v| v.as_u64().expect("event") as usize)
            .collect();
        let arc_epochs: Vec<usize> = case["arc_epochs"]
            .as_array()
            .expect("arc_epochs")
            .iter()
            .map(|v| v.as_u64().expect("arc epoch") as usize)
            .collect();
        let first_s = case["arc_x_j2000_s"][0].as_f64().expect("first arc x")
            - arc_epochs[0] as f64 * interval_s;
        let clocks = case["clock_us"].as_array().expect("clock_us");
        let mut nodes = Vec::new();
        for epoch in 0..epochs {
            if !gaps.contains(&epoch) {
                let x = first_s + epoch as f64 * interval_s;
                let clock_us: f64 = clocks[epoch]
                    .as_str()
                    .expect("clock")
                    .parse()
                    .expect("clock f64");
                nodes.push((x, clock_us, events.contains(&epoch)));
            }
        }
        let arcs = fit_clock_spline_arcs(&nodes);
        for query in case["queries"].as_array().expect("queries") {
            let t = query["t_j2000_s"].as_f64().expect("query");
            let digits = query["clock_us_bits"]
                .as_str()
                .and_then(|text| text.strip_prefix("0x"))
                .expect("hexadecimal bits");
            let expected = (f64::from_bits(u64::from_str_radix(digits, 16).expect("bits"))
                * US_TO_S)
                .to_bits();
            let scalar = interpolate_fitted_clock(&arcs, t)
                .expect("scalar clock")
                .to_bits();
            assert_eq!(scalar, expected, "{name} scalar at {t}: {scalar:#018x}");
            let exact_query = ExactEpoch::from_binary_j2000_seconds(t).expect("exact query");
            let exact = interpolate_fitted_clock_at_epoch_query(&arcs, &exact_query)
                .expect("exact clock")
                .to_bits();
            assert_eq!(exact, expected, "{name} exact at {t}: {exact:#018x}");
        }
    }
}

#[test]
fn node_axis_snaps_split_roundoff_and_keeps_real_fraction() {
    let instant_from_j2000_seconds = |seconds: f64| {
        let day = (seconds / SECONDS_PER_DAY).floor();
        let fraction = (seconds - day * SECONDS_PER_DAY) / SECONDS_PER_DAY;
        Instant::from_julian_date(
            TimeScale::Gpst,
            JulianDateSplit::new(J2000_JD + day, fraction).expect("valid split"),
        )
    };

    assert_eq!(
        precise_node_j2000_seconds_from_instant(&instant_from_j2000_seconds(-21593.000000000004))
            .expect("split node"),
        -21593.0
    );
    assert_eq!(
        precise_node_j2000_seconds_from_instant(&instant_from_j2000_seconds(f64::from_bits(
            830_781_000.0f64.to_bits() - 1
        )))
        .expect("split node"),
        830_781_000.0
    );
    for seconds in [10.99999950, -10.00000050, 0.5, -0.5] {
        let node = precise_node_j2000_seconds_from_instant(&instant_from_j2000_seconds(seconds))
            .expect("fractional split node");
        assert!((node - seconds).abs() < 1.0e-10, "{seconds}: {node}");
    }
    for seconds in [830_781_000.5, 830_781_000.123, -830_781_000.75] {
        assert_eq!(
            precise_node_j2000_seconds_from_instant(&instant_from_j2000_seconds(seconds))
                .expect("fractional split node"),
            seconds
        );
    }
}

fn id_for(prn: &str) -> crate::id::GnssSatelliteId {
    use crate::id::{GnssSatelliteId, GnssSystem};
    let n: u8 = prn[1..].parse().expect("prn number");
    GnssSatelliteId::new(GnssSystem::Gps, n).expect("valid satellite id")
}

#[test]
fn position_rejects_epoch_scale_mismatch() {
    use super::super::Sp3;

    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3"
    );
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read IGS SP3 fixture {path}: {e}"));
    let sp3 = Sp3::parse(&bytes).expect("parse IGS SP3");
    assert_eq!(sp3.header.time_scale, TimeScale::Gpst);

    let gps_epoch = sp3.epochs[0];
    let utc_epoch =
        Instant::from_julian_date(TimeScale::Utc, gps_epoch.julian_date().expect("split JD"));

    let err = sp3
        .position(id_for("G01"), utc_epoch)
        .expect_err("UTC-tagged epoch must not be evaluated on a GPST product axis");
    match err {
        Error::InvalidInput(msg) => {
            assert!(msg.contains("UTC"), "{msg}");
            assert!(msg.contains("GPST"), "{msg}");
        }
        other => panic!("expected InvalidInput for scale mismatch, got {other:?}"),
    }
}

#[test]
fn position_same_scale_matches_direct_j2000_query() {
    use super::super::Sp3;

    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3"
    );
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read IGS SP3 fixture {path}: {e}"));
    let sp3 = Sp3::parse(&bytes).expect("parse IGS SP3");
    let sat = id_for("G01");
    let epoch = sp3.epochs[4];

    let via_instant = sp3
        .position(sat, epoch)
        .expect("same-scale instant query succeeds");
    let query = instant_to_j2000_seconds(&epoch).expect("split JD converts to J2000 seconds");
    let via_seconds = sp3
        .position_at_j2000_seconds(sat, query)
        .expect("direct J2000 query succeeds");

    assert_eq!(via_instant, via_seconds);
}

#[test]
fn parsed_epoch_axis_ignores_tiny_split_jd_roundoff() {
    use super::super::Sp3;

    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3"
    );
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read IGS SP3 fixture {path}: {e}"));
    let mut sp3 = Sp3::parse(&bytes).expect("parse IGS SP3");
    let sat = id_for("G01");
    let epoch_index = 6usize;
    let query = sp3.epochs_j2000_seconds()[epoch_index];
    let before = sp3.position_at_j2000_seconds(sat, query).unwrap();

    let split = sp3.epochs[epoch_index]
        .julian_date()
        .expect("SP3 epochs are Julian-date");
    let perturbed_fraction = split.fraction - 0.25 * WHOLE_SECOND_EPS_S / SECONDS_PER_DAY;
    sp3.epochs[epoch_index] = Instant::from_julian_date(
        TimeScale::Gpst,
        crate::astro::time::model::JulianDateSplit::new(split.jd_whole, perturbed_fraction)
            .expect("valid perturbed split"),
    );

    let got = sp3
        .position_at_j2000_seconds(sat, query)
        .expect("record-epoch interpolation");
    assert_eq!(
        got.position.as_array().map(f64::to_bits),
        before.position.as_array().map(f64::to_bits)
    );
    assert_eq!(
        got.clock_s.map(f64::to_bits),
        before.clock_s.map(f64::to_bits)
    );
}

/// A query inside the coverage gap itself (no contiguous run brackets it within
/// the margin) is rejected, never silently interpolated across the gap.
#[test]
fn position_inside_gap_is_rejected() {
    use super::super::Sp3;

    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/sp3/GAP_G01_20201760000_15M.sp3"
    );
    let bytes =
        std::fs::read(path).unwrap_or_else(|e| panic!("read gapped SP3 fixture {path}: {e}"));
    let sp3 = Sp3::parse(&bytes).expect("parse gapped SP3");
    let id = id_for("G01");
    // 08:45:00 GPST = 646260300 J2000 sec, deep inside the 07:30..10:00 G01 gap.
    let q = 646260300.0;
    assert!(
        sp3.position_at_j2000_seconds(id, q).is_err(),
        "query inside coverage gap must be rejected, not interpolated across"
    );
}

#[test]
fn position_gapped_product_edges_use_nominal_spacing() {
    use super::super::Sp3;

    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/sp3/GAP_G01_20201760000_15M.sp3"
    );
    let bytes =
        std::fs::read(path).unwrap_or_else(|e| panic!("read gapped SP3 fixture {path}: {e}"));
    let sp3 = Sp3::parse(&bytes).expect("parse gapped SP3");
    let id = id_for("G01");
    let axis = sp3.epochs_j2000_seconds();
    let first = axis[0];
    let last = axis[axis.len() - 1];

    for query in [first - 950.0, last + 950.0] {
        assert!(
            matches!(
                sp3.position_at_j2000_seconds(id, query),
                Err(Error::EpochOutOfRange)
            ),
            "gapped product edge query {query} must be rejected beyond one nominal cadence"
        );
    }
}

#[test]
fn position_gap_window_uses_right_arc_before_second_edge() {
    let x = [0.0, 10.0, 20.0, 100.0, 110.0, 120.0];
    let kx = [0.0; 6];
    let ky = [0.0; 6];
    let kz = [-3.0, -3.0, -3.0, 7.0, 7.0, 7.0];

    let window =
        |query: f64| neville_window(x.len(), 10.0, DEFAULT_GAP_THRESHOLD_FACTOR, query, |i| x[i]);
    assert_eq!(window(25.0), 0..3);
    let (_, _, left_z_m) =
        interpolate_position_neville(&x, &kx, &ky, &kz, PreciseQuery::at(25.0), window(25.0));
    assert_eq!(left_z_m.to_bits(), (-3_000.0f64).to_bits());

    assert_eq!(window(95.0), 3..6);
    let (_, _, right_z_m) =
        interpolate_position_neville(&x, &kx, &ky, &kz, PreciseQuery::at(95.0), window(95.0));
    assert_eq!(right_z_m.to_bits(), 7_000.0f64.to_bits());
}

#[test]
fn non_finite_direct_query_is_rejected() {
    use super::super::Sp3;

    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3"
    );
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read IGS SP3 fixture {path}: {e}"));
    let sp3 = Sp3::parse(&bytes).expect("parse IGS SP3");
    let id = id_for("G01");

    for query in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        match sp3.position_at_j2000_seconds(id, query) {
            Err(crate::Error::InvalidInput(message)) => {
                assert!(message.contains("query_j2000_s"));
                assert!(message.contains("not finite"));
            }
            other => panic!("expected invalid non-finite query, got {other:?}"),
        }
    }
}

#[test]
fn duplicate_epochs_are_rejected_without_panic() {
    use super::super::Sp3;

    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3"
    );
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read IGS SP3 fixture {path}: {e}"));
    let mut sp3 = Sp3::parse(&bytes).expect("parse IGS SP3");
    sp3.epochs[1] = sp3.epochs[0];

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        sp3.position_at_j2000_seconds(id_for("G01"), 646229250.0)
    }));

    assert!(result.is_ok(), "duplicate SP3 epochs must not panic");
    match result.expect("duplicate SP3 epochs should not unwind") {
        Err(crate::Error::InvalidInput(message)) => {
            assert!(message.contains("strictly increasing"));
        }
        other => panic!("expected invalid duplicate epochs, got {other:?}"),
    }
}

/// The product clock is available at an interior epoch.
#[test]
fn clock_channel_still_interpolates() {
    use super::super::Sp3;

    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3"
    );
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read IGS SP3 fixture {path}: {e}"));
    let sp3 = Sp3::parse(&bytes).expect("parse IGS SP3");
    let state = sp3
        .position_at_j2000_seconds(id_for("G01"), 646272420.0)
        .expect("position+clock");
    assert!(state.clock_s.is_some(), "clock should interpolate");
}

/// `epochs_j2000_seconds` returns the exact node axis: one value per epoch, in
/// the file's time scale, ascending, equal to the per-epoch Julian-date
/// conversion.
#[test]
fn epochs_j2000_seconds_is_the_exact_node_axis() {
    use super::super::Sp3;

    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3"
    );
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read IGS SP3 fixture {path}: {e}"));
    let sp3 = Sp3::parse(&bytes).expect("parse IGS SP3");

    let axis = sp3.epochs_j2000_seconds();
    assert_eq!(axis.len(), sp3.epoch_count(), "one value per epoch");
    assert!(
        axis.windows(2).all(|w| w[1] > w[0]),
        "epoch axis must be strictly ascending"
    );

    for (ep, &got) in sp3.epochs.iter().zip(axis.iter()) {
        let split = ep.julian_date().expect("SP3 epochs are Julian-date");
        let want = j2000_seconds_from_split(split.jd_whole, split.fraction);
        assert_eq!(got.to_bits(), want.to_bits(), "epoch axis not bit-exact");
    }
}

/// Direct exercise of the shared cubic-spline + unit-scaling path used by the
/// clock channel: a 1-D microsecond spline over a 9-node arc, * 1e-6 to seconds.
#[test]
fn clock_spline_unit_scaling() {
    const NODES: [f64; 9] = [
        646_228_800.0,
        646_229_700.0,
        646_230_600.0,
        646_231_500.0,
        646_232_400.0,
        646_233_300.0,
        646_234_200.0,
        646_235_100.0,
        646_236_000.0,
    ];
    const CLK_US: [f64; 9] = [
        123.456789, 123.966789, 124.496789, 125.046789, 125.616789, 126.206789, 126.816789,
        127.446789, 128.096789,
    ];
    let x = NODES.to_vec();
    let y = CLK_US.to_vec();
    // Interior query; the spline must lie between the bracketing node values.
    let c_s = eval_spline(&x, &y, 646_231_501.0) * US_TO_S;
    assert!(
        c_s > 125.0 * US_TO_S && c_s < 125.1 * US_TO_S,
        "clock spline out of expected interior range: {c_s}"
    );
    // km/us scaling constants are applied as single multiplies.
    let _ = KM_TO_M;
}

/// Pins the proven exactness bound of `instant_to_j2000_seconds` for the SP3
/// query path. The midnight term is an exact integer across the SP3 epoch
/// domain; the sub-second term round-trips to under 1 ULP at magnitude 86400.
#[test]
fn instant_to_j2000_seconds_query_exactness_bound() {
    const D: f64 = crate::constants::SECONDS_PER_DAY;

    let lo = julian_day_number(1994, 1, 1);
    let hi = julian_day_number(2100, 1, 1);
    #[allow(clippy::disallowed_methods)] // literal exponent
    let exact_limit = 2f64.powi(53);
    assert!(
        (hi as f64) < exact_limit,
        "jdn must be exactly representable"
    );
    for jd in lo..=hi {
        let jd_whole = jd as f64 - 0.5;
        let days_whole = jd_whole - J2000_JD;
        let midnight = days_whole * D;
        assert_eq!(
            midnight.fract(),
            0.0,
            "midnight term not integer for jdn {jd}"
        );
        let exact = (jd - J2000_JULIAN_DAY_NUMBER) * SECONDS_PER_DAY_I64 - J2000_NOON_OFFSET_S;
        assert_eq!(
            midnight, exact as f64,
            "midnight term != exact i64 for jdn {jd}"
        );
    }

    const BOUND_S: f64 = 7.3e-12;
    let mut worst = 0.0f64;
    for s in 0..86_400u32 {
        let ds = s as f64;
        let e = ((ds / D) * D - ds).abs();
        if e > worst {
            worst = e;
        }
    }
    for grid in [2u32, 10, 100, 1000] {
        for i in 0..(86_400 * grid) {
            let ds = i as f64 / grid as f64;
            let e = ((ds / D) * D - ds).abs();
            if e > worst {
                worst = e;
            }
        }
    }
    assert!(
        worst <= BOUND_S,
        "sub-second round-trip error {worst:e} s exceeds proven bound {BOUND_S:e} s"
    );
}

// --- coverage-gap policy on synthetic node axes ---
//
// The gap policy is two pieces of index arithmetic in `select_position_nodes`:
// the query gate (refuse a query deep inside a gap or beyond one nominal
// spacing of either edge) and the contiguous-run bracket (never let the
// Lagrange window cross a gap), which `interpolate_position_neville` reads.
// The public gapped-fixture tests above pin one interior gap on real data;
// these pin the remaining shapes on integer axes: no gap at all, a single
// node, a leading gap, a trailing gap, several gaps, and unsorted input.
//
// Node values are small integers on an integer axis, so Neville over any
// subset of a constant arc reproduces the constant exactly and the assertions
// are on bits. The contiguous case uses a quadratic instead: a falsely split
// run (one or two nodes) cannot reproduce it, a real run of three or more can.

fn gap_policy_state(x: &[f64], kz: &[f64], query: f64) -> crate::Result<f64> {
    let zeros = vec![0.0; x.len()];
    super::interpolate_precise_state(
        id_for("G01"),
        x,
        &zeros,
        &zeros,
        kz,
        &[],
        query,
        DEFAULT_GAP_THRESHOLD_FACTOR,
    )
    .map(|state| state.position.z_m)
}

fn assert_gap_policy_constant(x: &[f64], kz: &[f64], query: f64, want_km: f64) {
    let got_m = gap_policy_state(x, kz, query)
        .unwrap_or_else(|e| panic!("query {query} on axis {x:?} must evaluate, got {e:?}"));
    assert_eq!(
        got_m.to_bits(),
        (want_km * KM_TO_M).to_bits(),
        "query {query} on axis {x:?}: got {got_m} m, want {} m",
        want_km * KM_TO_M
    );
}

fn assert_gap_policy_rejects(x: &[f64], kz: &[f64], query: f64) {
    match gap_policy_state(x, kz, query) {
        Err(Error::EpochOutOfRange) => {}
        other => panic!("query {query} on axis {x:?} must be EpochOutOfRange, got {other:?}"),
    }
}

#[test]
fn contiguous_axis_has_no_false_gap() {
    // 21 nodes at a 10 s cadence, z = (x/10)^2 km: exact integers 0..=400.
    let x: Vec<f64> = (0..21).map(|i| f64::from(i) * 10.0).collect();
    let kz: Vec<f64> = (0..21).map(|i| f64::from(i * i)).collect();
    let nominal = 10.0;

    // Every node and every midpoint evaluates, and reproduces the quadratic to
    // round-off: the window is a real run of nodes, never a one-node "arc".
    let mut queries: Vec<f64> = x.clone();
    queries.extend(x.windows(2).map(|w| 0.5 * (w[0] + w[1])));
    queries.push(x[0] - nominal);
    queries.push(x[x.len() - 1] + nominal);
    for &q in &queries {
        let got_m = gap_policy_state(&x, &kz, q)
            .unwrap_or_else(|e| panic!("contiguous query {q} must evaluate, got {e:?}"));
        let want_m = (q / 10.0) * (q / 10.0) * KM_TO_M;
        assert!(
            (got_m - want_m).abs() <= 1e-6,
            "contiguous query {q}: got {got_m} m, want {want_m} m"
        );
    }

    // Beyond one nominal spacing of either edge is out of range.
    assert_gap_policy_rejects(&x, &kz, x[0] - nominal - 0.5);
    assert_gap_policy_rejects(&x, &kz, x[x.len() - 1] + nominal + 0.5);
}

#[test]
fn single_node_axis_is_out_of_range_and_empty_axis_is_unknown() {
    for q in [-5.0, 0.0, 5.0] {
        assert_gap_policy_rejects(&[0.0], &[3.0], q);
    }
    match gap_policy_state(&[], &[], 0.0) {
        Err(Error::UnknownSatellite(sat)) => assert_eq!(sat, id_for("G01")),
        other => panic!("empty axis must be UnknownSatellite, got {other:?}"),
    }
}

fn assert_gap_policy_insufficient(x: &[f64], kz: &[f64], query: f64, nodes: usize) {
    match gap_policy_state(x, kz, query) {
        Err(Error::InsufficientPreciseNodes {
            nodes: got,
            required: NEVILLE_POINTS,
            ..
        }) if got == nodes => {}
        other => panic!(
            "query {query} on axis {x:?} must be refused for a {nodes}-node run, got {other:?}"
        ),
    }
}

/// `count` nodes at a 10 s cadence from `first`, each `value` km.
fn run(first: f64, count: usize, value: f64) -> (Vec<f64>, Vec<f64>) {
    (
        (0..count).map(|i| first + 10.0 * i as f64).collect(),
        vec![value; count],
    )
}

#[test]
fn leading_gap_isolates_the_first_node_without_crossing() {
    // One node, a 100 s hole, then an eleven-node run at a 10 s cadence.
    let (mut x, mut kz) = (vec![0.0], vec![-3.0]);
    let (run_x, run_kz) = run(100.0, 11, 7.0);
    x.extend(run_x);
    kz.extend(run_kz);

    // The isolated first node is served nowhere: a one-node window is that
    // node's value, stale by up to a spacing, and RTKLIB pephpos takes eleven.
    // It never sees the run across the hole either.
    for q in [-10.0, -5.0, 0.0, 5.0, 10.0] {
        assert_gap_policy_insufficient(&x, &kz, q, 1);
    }
    // Deep inside the hole is out of range, up to one spacing short of the run.
    for q in [10.5, 50.0, 89.5] {
        assert_gap_policy_rejects(&x, &kz, q);
    }
    // From one spacing before the run onward, the run answers.
    for q in [90.0, 95.0, 100.0, 150.0, 200.0, 210.0] {
        assert_gap_policy_constant(&x, &kz, q, 7.0);
    }
    assert_gap_policy_rejects(&x, &kz, -10.5);
    assert_gap_policy_rejects(&x, &kz, 210.5);
}

#[test]
fn trailing_gap_isolates_the_last_node_without_crossing() {
    // An eleven-node run at a 10 s cadence, a 100 s hole, then one node.
    let (mut x, mut kz) = run(0.0, 11, 7.0);
    x.push(200.0);
    kz.push(-3.0);

    for q in [-10.0, 0.0, 55.0, 100.0, 105.0, 110.0] {
        assert_gap_policy_constant(&x, &kz, q, 7.0);
    }
    for q in [110.5, 150.0, 189.5] {
        assert_gap_policy_rejects(&x, &kz, q);
    }
    for q in [190.0, 195.0, 200.0, 205.0, 210.0] {
        assert_gap_policy_insufficient(&x, &kz, q, 1);
    }
    assert_gap_policy_rejects(&x, &kz, -10.5);
    assert_gap_policy_rejects(&x, &kz, 210.5);
}

#[test]
fn multiple_gaps_bracket_each_arc_independently() {
    // Three eleven-node arcs at a 10 s cadence separated by 100 s holes.
    let mut x = Vec::new();
    let mut kz = Vec::new();
    for (first, value) in [(0.0, -3.0), (200.0, 7.0), (400.0, 11.0)] {
        let (run_x, run_kz) = run(first, 11, value);
        x.extend(run_x);
        kz.extend(run_kz);
    }

    for q in [-10.0, 0.0, 55.0, 100.0, 110.0] {
        assert_gap_policy_constant(&x, &kz, q, -3.0);
    }
    for q in [110.5, 150.0, 189.5] {
        assert_gap_policy_rejects(&x, &kz, q);
    }
    for q in [190.0, 200.0, 255.0, 300.0, 310.0] {
        assert_gap_policy_constant(&x, &kz, q, 7.0);
    }
    for q in [310.5, 350.0, 389.5] {
        assert_gap_policy_rejects(&x, &kz, q);
    }
    for q in [390.0, 400.0, 455.0, 500.0, 510.0] {
        assert_gap_policy_constant(&x, &kz, q, 11.0);
    }
    assert_gap_policy_rejects(&x, &kz, -10.5);
    assert_gap_policy_rejects(&x, &kz, 510.5);
}

#[test]
fn a_complete_run_serves_a_two_spacing_gap_midpoint_beside_a_short_one() {
    // An eleven-node run, one missing node, then one node: at the midpoint
    // both runs are one spacing away. The later run is preferred there, and
    // being short it gives way to the complete earlier run, whose window is
    // the one the interpolation reads. One spacing past the earlier run is
    // out of its reach, so the short run's refusal stands.
    let (mut x, mut kz) = run(0.0, 11, 7.0);
    x.push(120.0);
    kz.push(-3.0);
    for q in [100.0, 105.0, 110.0 - 1.0e-6, 110.0] {
        assert_gap_policy_constant(&x, &kz, q, 7.0);
    }
    for q in [110.0 + 1.0e-6, 115.0, 120.0, 130.0] {
        assert_gap_policy_insufficient(&x, &kz, q, 1);
    }

    // Mirrored: the short run comes first. At the midpoint the later run is
    // preferred and complete; before it the short run is preferred and the
    // complete run is out of reach.
    let (mut x, mut kz) = (vec![0.0], vec![-3.0]);
    let (run_x, run_kz) = run(20.0, 11, 7.0);
    x.extend(run_x);
    kz.extend(run_kz);
    for q in [-10.0, 0.0, 5.0, 10.0 - 1.0e-6] {
        assert_gap_policy_insufficient(&x, &kz, q, 1);
    }
    for q in [10.0, 10.0 + 1.0e-6, 15.0, 20.0] {
        assert_gap_policy_constant(&x, &kz, q, 7.0);
    }
}

#[test]
fn a_run_shorter_than_the_window_is_refused_by_count() {
    // Ten nodes are one short of the eleven RTKLIB pephpos takes: every query
    // is refused by count, including one on a node. Eleven are served.
    let (x, kz) = run(0.0, 10, 7.0);
    for q in [0.0, 45.0, 90.0, 95.0] {
        assert_gap_policy_insufficient(&x, &kz, q, 10);
    }
    let (x, kz) = run(0.0, 11, 7.0);
    for q in [0.0, 45.0, 100.0, 105.0] {
        assert_gap_policy_constant(&x, &kz, q, 7.0);
    }
}

#[test]
fn unsorted_axis_is_rejected_before_any_gap_arithmetic() {
    let descending = [40.0, 30.0, 20.0, 10.0, 0.0];
    let one_swap = [0.0, 10.0, 30.0, 20.0, 40.0];
    let kz = [7.0; 5];
    for x in [descending, one_swap] {
        for q in [-100.0, 5.0, 25.0, 100.0] {
            match gap_policy_state(&x, &kz, q) {
                Err(Error::InvalidInput(message)) => {
                    assert!(
                        message.contains("strictly increasing"),
                        "axis {x:?} query {q}: {message}"
                    );
                }
                other => panic!("axis {x:?} query {q} must be InvalidInput, got {other:?}"),
            }
        }
    }
}
