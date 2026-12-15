#![cfg(sidereon_repo_tests)]
//! Hatch smoothing against Orekit 13.1.10's `SingleFrequencyHatchFilter`,
//! with RTKLIB demo5 `corr_meas` ionosphere-free code and phase for the
//! dual-frequency samples (`fixtures-generators/hatch_smoothing_oracle`).
//!
//! Orekit's counter `k` is 1 at the sample that constructs the filter and is
//! still 1 at the first update, so its update at sample `i` of an
//! uninterrupted arc uses `k = i` where the documented window is `i + 1`.
//! The `aligned` series set `k` to the documented window before each Orekit
//! `filterData` call. They are the running reference for the smoothed values.
//! The `smoother` and `native` series keep Orekit's own counter; they fix the
//! correspondence between the two counters and back the labelled policy
//! locks at the end of this file.

use serde_json::Value;
use sidereon_core::carrier_phase::{
    detect_cycle_slips, phase_meters, smooth_code, smooth_iono_free_code, ArcEpoch,
    CycleSlipOptions, SlipReason,
};

const FIXTURE: &str = include_str!("fixtures/hatch_smoothing_oracle.json");

/// Index of the first sample after the 100-sample window fills.
const CAP_REACHED: usize = 99;

fn fixture() -> Value {
    serde_json::from_str(FIXTURE).expect("parse Hatch smoothing fixture")
}

fn bits(value: &Value) -> Option<f64> {
    value
        .as_str()
        .map(|hex| f64::from_bits(u64::from_str_radix(hex, 16).expect("binary64 bits")))
}

fn arc(doc: &Value, name: &str) -> Vec<ArcEpoch> {
    doc["arcs"][name]["samples"]
        .as_array()
        .unwrap()
        .iter()
        .map(|sample| ArcEpoch {
            phi1_cycles: bits(&sample["phi1"]),
            phi2_cycles: bits(&sample["phi2"]),
            p1_m: bits(&sample["p1"]),
            p2_m: bits(&sample["p2"]),
            lli1: sample["lli1"].as_i64(),
            lli2: sample["lli2"].as_i64(),
            f1_hz: bits(&sample["f1"]),
            f2_hz: bits(&sample["f2"]),
            gap_time_s: bits(&sample["t"]),
            gap_epoch: None,
        })
        .collect()
}

fn plan(doc: &Value, arc: &str, band: &str) -> Vec<String> {
    doc["arcs"][arc]["plans"][band]
        .as_array()
        .unwrap()
        .iter()
        .map(|action| action.as_str().unwrap().to_owned())
        .collect()
}

/// RTKLIB ionosphere-free code and phase, metres, per sample.
fn rtklib_if(doc: &Value, arc: &str) -> Vec<Option<(f64, f64)>> {
    doc["arcs"][arc]["rtklib_if"]
        .as_array()
        .unwrap()
        .iter()
        .map(|pair| Some((bits(&pair["code"])?, bits(&pair["phase"])?)))
        .collect()
}

/// One Orekit filter step.
#[derive(Debug, Clone, Copy)]
struct Step {
    sample: usize,
    k_before: Option<usize>,
    k_after: usize,
    phase_m: f64,
    smoothed_m: Option<f64>,
    reset: bool,
    reset_next: bool,
}

fn series(doc: &Value, name: &str) -> Vec<Option<Step>> {
    let fields: Vec<_> = doc["record_fields"]
        .as_array()
        .unwrap()
        .iter()
        .map(|field| field.as_str().unwrap())
        .collect();
    assert_eq!(
        fields,
        [
            "sample",
            "k_before",
            "k_after",
            "phase_m",
            "smoothed_m",
            "reset",
            "reset_next"
        ]
    );
    doc["series"][name]
        .as_array()
        .unwrap_or_else(|| panic!("missing series {name}"))
        .iter()
        .map(|record| {
            let record = record.as_array()?;
            Some(Step {
                sample: record[0].as_u64().unwrap() as usize,
                k_before: record[1].as_u64().map(|k| k as usize),
                k_after: record[2].as_u64().unwrap() as usize,
                phase_m: bits(&record[3]).unwrap(),
                smoothed_m: bits(&record[4]),
                reset: record[5].as_bool().unwrap(),
                reset_next: record[6].as_bool().unwrap(),
            })
        })
        .collect()
}

fn b(value: Option<f64>) -> Option<u64> {
    value.map(f64::to_bits)
}

/// Smoothed value, window and reset flag of one output epoch.
type Output = (Option<f64>, usize, bool);

fn l1_outputs(arc: &[ArcEpoch], cap: usize) -> Vec<Output> {
    smooth_code(arc, CycleSlipOptions::default(), cap)
        .expect("valid smoothing")
        .into_iter()
        .map(|r| (r.p_smooth_m, r.window, r.reset))
        .collect()
}

fn if_outputs(arc: &[ArcEpoch], cap: usize) -> Vec<Output> {
    smooth_iono_free_code(arc, CycleSlipOptions::default(), cap)
        .expect("valid smoothing")
        .into_iter()
        .map(|r| (r.p_smooth_m, r.window, r.reset))
        .collect()
}

/// Compare each epoch with the aligned Orekit step for the same sample: the
/// same smoothed bits, the window Orekit was given, a reset exactly where
/// Orekit was given a slip and no output where the plan has none.
fn assert_follows_reference(
    label: &str,
    actual: &[Output],
    reference: &[Option<Step>],
    plan: &[String],
) {
    assert_eq!(actual.len(), reference.len(), "{label}");
    assert_eq!(actual.len(), plan.len(), "{label}");
    for (i, ((actual, step), action)) in actual.iter().zip(reference).zip(plan).enumerate() {
        let Some(step) = step else {
            assert_eq!(action, "absent", "{label} sample {i}");
            assert_eq!(b(actual.0), None, "{label} sample {i}");
            assert_eq!((actual.1, actual.2), (0, false), "{label} sample {i}");
            continue;
        };
        assert_eq!(step.sample, i, "{label}");
        let window = match action.as_str() {
            "start" | "slip" => 1,
            "update" => step.k_before.unwrap(),
            other => panic!("{label} sample {i}: unexpected plan {other}"),
        };
        assert_eq!(step.reset, action == "slip", "{label} sample {i}");
        assert_eq!(
            b(actual.0),
            b(step.smoothed_m),
            "{label} sample {i}: {:?} against Orekit {:?}",
            actual.0,
            step.smoothed_m
        );
        assert_eq!(actual.1, window, "{label} sample {i}");
        assert_eq!(actual.2, action == "slip", "{label} sample {i}");
    }
}

/// Explicit window and reset expectations from sample 99 to the arc's end.
/// Band-1 smoothing continues through the missing L2 at 111; ionosphere-free
/// smoothing has no output there and re-enters at 112. Both restart at the
/// L1 slip at 104, the 630 s gap at 108 and the L2 slip at 118, and re-enter
/// after the missing L1 phase at 114.
fn expected_tail(band: &str, cap: usize) -> Vec<(usize, bool)> {
    let w = |n: usize| (n.min(cap.max(1)), false);
    let slip = (1, true);
    let absent = (0, false);
    let mut tail = vec![w(100); 5];
    tail.extend([slip, w(2), w(3), w(4), slip, w(2), w(3)]);
    if band == "l1" {
        tail.extend([w(4), w(5), w(6)]);
    } else {
        tail.extend([absent, w(1), w(2)]);
    }
    tail.extend([absent, w(1), w(2), w(3), slip, w(2), w(3)]);
    tail
}

fn assert_windows(label: &str, actual: &[Output], band: &str, cap: usize) {
    for (i, output) in actual[..CAP_REACHED].iter().enumerate() {
        assert_eq!(
            (output.1, output.2),
            ((i + 1).min(cap.max(1)), false),
            "{label} {i}"
        );
    }
    let tail: Vec<_> = actual[CAP_REACHED..].iter().map(|o| (o.1, o.2)).collect();
    assert_eq!(tail, expected_tail(band, cap), "{label}");
}

#[test]
fn main_arc_slips_are_the_planned_events() {
    let doc = fixture();
    let arc = arc(&doc, "main");
    let slips = detect_cycle_slips(&arc, CycleSlipOptions::default()).unwrap();
    for (i, slip) in slips.iter().enumerate() {
        let expected: &[SlipReason] = match i {
            104 | 118 => &[SlipReason::Lli],
            108 => &[SlipReason::DataGap],
            _ => &[],
        };
        assert_eq!(slip.reasons, expected, "sample {i}");
        assert!(!slip.skipped, "sample {i}");
    }
}

#[test]
fn orekit_counter_lags_the_documented_window_by_one() {
    let doc = fixture();
    // Short L1 arc with a one-metre wavelength: codes 10, 12, 15 m and
    // phases 100, 101, 103 m. Orekit's own counter gives 10, 12, 14.5 m with
    // k = 1, 2; at the documented windows 2 and 3 it gives 10, 11.5, 14 m.
    let short = arc(&doc, "short_l1");
    let native = series(&doc, "short_l1/l1/native/100");
    let aligned = series(&doc, "short_l1/l1/aligned/100");
    let actual = l1_outputs(&short, 100);
    assert_eq!(
        native
            .iter()
            .map(|s| s.unwrap().smoothed_m)
            .collect::<Vec<_>>(),
        [Some(10.0), Some(12.0), Some(14.5)]
    );
    assert_eq!(
        aligned
            .iter()
            .map(|s| s.unwrap().smoothed_m)
            .collect::<Vec<_>>(),
        [Some(10.0), Some(11.5), Some(14.0)]
    );
    for (i, (native, aligned)) in native.iter().zip(&aligned).enumerate() {
        let (native, aligned) = (native.unwrap(), aligned.unwrap());
        assert_eq!(native.k_before.map(|k| k + 1), aligned.k_before, "{i}");
        assert_eq!(native.k_after, i + 1);
        assert_eq!(
            phase_meters(short[i].phi1_cycles.unwrap(), short[i].f1_hz.unwrap())
                .unwrap()
                .to_bits(),
            native.phase_m.to_bits()
        );
    }
    assert_follows_reference("short L1", &actual, &aligned, &plan(&doc, "short_l1", "l1"));

    // Giving Orekit the first sample twice puts its counter on the documented
    // window. Its own smoother then matches the aligned run bit for bit until
    // the window fills.
    let main = arc(&doc, "main");
    let repeated = series(&doc, "main/l1/smoother-repeated-first/100");
    let aligned = series(&doc, "main/l1/aligned/100");
    let actual = l1_outputs(&main, 100);
    assert_eq!(repeated[0].unwrap().k_after, 1);
    assert_eq!(repeated[1].unwrap().sample, 0);
    for i in 1..=CAP_REACHED {
        let (repeated, aligned) = (repeated[i + 1].unwrap(), aligned[i].unwrap());
        assert_eq!(repeated.sample, i);
        assert_eq!(repeated.k_before, Some(i + 1));
        assert_eq!(aligned.k_before, Some(i + 1));
        assert_eq!(b(repeated.smoothed_m), b(aligned.smoothed_m), "{i}");
        assert_eq!(actual[i].1, i + 1);
    }
}

#[test]
fn hatch_update_matches_orekit_at_the_matching_counter() {
    let doc = fixture();
    // Constant nonzero L1 phase with codes 5, 5 and 2 m. At window three
    // Orekit divides the combined numerator once, (2 + 2 * 5) / 3 = 4 m;
    // 2/3 + (2/3) * 5 gives the predecessor of 4 m.
    let l1 = arc(&doc, "constant_phase_l1");
    let aligned = series(&doc, "constant_phase_l1/l1/aligned/100");
    let native = series(&doc, "constant_phase_l1/l1/native/100");
    assert_eq!(aligned[2].unwrap().k_before, Some(3));
    assert_eq!(b(aligned[2].unwrap().smoothed_m), Some(4.0_f64.to_bits()));
    // Orekit's own counter reaches 3 only one sample later.
    assert_eq!(native[2].unwrap().k_before, Some(2));
    assert_eq!(native[2].unwrap().smoothed_m, Some(3.5));
    let actual = l1_outputs(&l1, 100);
    assert_eq!(b(actual[2].0), Some(4.0_f64.to_bits()));
    assert_follows_reference(
        "constant L1",
        &actual,
        &aligned,
        &plan(&doc, "constant_phase_l1", "l1"),
    );

    // The same check on ionosphere-free code and phase combined separately by
    // RTKLIB: codes 5, 5 and 2 m on both bands, constant phases.
    let dual = arc(&doc, "constant_phase_if");
    let combined = rtklib_if(&doc, "constant_phase_if");
    assert_eq!(
        combined
            .iter()
            .map(|pair| b(pair.map(|p| p.0)))
            .collect::<Vec<_>>(),
        [5.0, 5.0, 2.0].map(|code: f64| Some(code.to_bits()))
    );
    let aligned = series(&doc, "constant_phase_if/if/aligned/100");
    assert_eq!(b(aligned[2].unwrap().smoothed_m), Some(4.0_f64.to_bits()));
    let smoothed = smooth_iono_free_code(&dual, CycleSlipOptions::default(), 100).unwrap();
    for ((result, pair), step) in smoothed.iter().zip(&combined).zip(&aligned) {
        let (code, phase) = pair.unwrap();
        assert_eq!(b(result.p_if_m), Some(code.to_bits()));
        assert_eq!(b(result.l_if_m), Some(phase.to_bits()));
        assert_eq!(phase.to_bits(), step.unwrap().phase_m.to_bits());
    }
    let actual = if_outputs(&dual, 100);
    assert_eq!(b(actual[2].0), Some(4.0_f64.to_bits()));
    assert_follows_reference(
        "constant ionosphere-free",
        &actual,
        &aligned,
        &plan(&doc, "constant_phase_if", "if"),
    );
}

#[test]
fn single_frequency_smoothing_follows_orekit_through_the_cap() {
    let doc = fixture();
    let main = arc(&doc, "main");
    let plan = plan(&doc, "main", "l1");
    for cap in [1, 2, 100] {
        let label = format!("L1 cap {cap}");
        let reference = series(&doc, &format!("main/l1/aligned/{cap}"));
        let actual = l1_outputs(&main, cap);
        assert_follows_reference(&label, &actual, &reference, &plan);
        assert_windows(&label, &actual, "l1", cap);
        for (sample, step) in main.iter().zip(&reference) {
            if let Some(step) = step {
                let phase = phase_meters(sample.phi1_cycles.unwrap(), sample.f1_hz.unwrap());
                assert_eq!(phase.unwrap().to_bits(), step.phase_m.to_bits(), "{label}");
            }
        }
    }

    // Samples 99-102 at the default cap of 100.
    let reference = series(&doc, "main/l1/aligned/100");
    let actual = l1_outputs(&main, 100);
    for i in 99..=102 {
        let step = reference[i].unwrap();
        assert_eq!(step.k_before, Some(100), "{i}");
        assert_eq!(actual[i].1, 100, "{i}");
        assert!(!actual[i].2, "{i}");
        assert_eq!(b(actual[i].0), b(step.smoothed_m), "{i}");
    }
}

#[test]
fn ionosphere_free_smoothing_follows_orekit_through_the_cap() {
    let doc = fixture();
    let main = arc(&doc, "main");
    let plan = plan(&doc, "main", "if");
    let combined = rtklib_if(&doc, "main");
    for cap in [1, 2, 100] {
        let label = format!("ionosphere-free cap {cap}");
        let reference = series(&doc, &format!("main/if/aligned/{cap}"));
        let results = smooth_iono_free_code(&main, CycleSlipOptions::default(), cap).unwrap();
        for ((result, pair), step) in results.iter().zip(&combined).zip(&reference) {
            assert_eq!(b(result.p_if_m), b(pair.map(|p| p.0)), "{label}");
            assert_eq!(b(result.l_if_m), b(pair.map(|p| p.1)), "{label}");
            if let Some(step) = step {
                assert_eq!(b(result.l_if_m), Some(step.phase_m.to_bits()), "{label}");
            }
        }
        let actual = if_outputs(&main, cap);
        assert_follows_reference(&label, &actual, &reference, &plan);
        assert_windows(&label, &actual, "if", cap);
    }

    let reference = series(&doc, "main/if/aligned/100");
    let actual = if_outputs(&main, 100);
    for i in 99..=102 {
        let step = reference[i].unwrap();
        assert_eq!(step.k_before, Some(100), "{i}");
        assert_eq!((actual[i].1, actual[i].2), (100, false), "{i}");
        assert_eq!(b(actual[i].0), b(step.smoothed_m), "{i}");
    }
}

/// Regression lock: a cap of zero keeps the documented floor of one, so each
/// output is that epoch's code. Orekit has no reference here: with `N = 0`
/// its counter drops to zero after the first update and the next update
/// divides by it.
#[test]
fn cap_zero_keeps_the_documented_floor_of_one() {
    let doc = fixture();
    let main = arc(&doc, "main");
    let combined = rtklib_if(&doc, "main");
    let l1_plan = plan(&doc, "main", "l1");
    let if_plan = plan(&doc, "main", "if");
    let l1 = l1_outputs(&main, 0);
    let iono_free = if_outputs(&main, 0);
    for i in 0..main.len() {
        let expected = |action: &str, code: Option<f64>| match action {
            "absent" => (None, 0, false),
            _ => (b(code), 1, action == "slip"),
        };
        assert_eq!(
            (b(l1[i].0), l1[i].1, l1[i].2),
            expected(&l1_plan[i], main[i].p1_m),
            "L1 {i}"
        );
        assert_eq!(
            (b(iono_free[i].0), iono_free[i].1, iono_free[i].2),
            expected(&if_plan[i], combined[i].map(|p| p.0)),
            "ionosphere-free {i}"
        );
    }
    assert_windows("L1 cap 0", &l1, "l1", 0);
    assert_windows("ionosphere-free cap 0", &iono_free, "if", 0);
}

/// Regression locks for the policies in which the documented smoothing
/// departs from Orekit's smoother. They are not reference values.
#[test]
fn unmatched_orekit_policies_are_locked() {
    let doc = fixture();
    let main = arc(&doc, "main");
    let actual = l1_outputs(&main, 100);

    // Counter: Orekit's `k > N ? N : k + 1` alternates between N and N + 1
    // once the window fills, while the documented window stays at the cap.
    let native = series(&doc, "main/l1/smoother/100");
    let counters: Vec<_> = native[99..=104]
        .iter()
        .map(|s| (s.unwrap().k_before, s.unwrap().k_after))
        .collect();
    assert_eq!(
        counters,
        [
            (Some(99), 100),
            (Some(100), 101),
            (Some(101), 100),
            (Some(100), 101),
            (Some(101), 100),
            (Some(100), 1),
        ]
    );
    assert!(actual[99..=103].iter().all(|o| o.1 == 100));
    let repeated = series(&doc, "main/l1/smoother-repeated-first/100");
    let aligned = series(&doc, "main/l1/aligned/100");
    assert_eq!(repeated[101].unwrap().k_before, Some(101));
    assert_ne!(
        b(repeated[101].unwrap().smoothed_m),
        b(aligned[100].unwrap().smoothed_m)
    );
    for (cap, expected) in [
        (1, [None, Some(1), Some(2), Some(1), Some(2)]),
        (2, [None, Some(1), Some(2), Some(3), Some(2)]),
    ] {
        let native = series(&doc, &format!("main/l1/smoother/{cap}"));
        let counters: Vec<_> = native[..5].iter().map(|s| s.unwrap().k_before).collect();
        assert_eq!(counters, expected, "cap {cap}");
    }

    // Reset: Orekit's smoother resets only on L1 LLI bit 0. It runs through
    // the 630 s gap at 108; band-1 smoothing restarts there.
    assert!(native[104].unwrap().reset);
    assert!(!native[108].unwrap().reset);
    assert_eq!((actual[108].1, actual[108].2), (1, true));
    // A missing L1 phase leaves Orekit's reset flag set, so every later
    // update restarts. Band-1 smoothing re-enters and grows its window.
    assert_eq!(native[114].unwrap().smoothed_m, None);
    for step in &native[114..] {
        let step = step.unwrap();
        assert!(step.reset_next && step.reset && step.k_after == 1);
    }
    assert_eq!(
        actual[114..].iter().map(|o| (o.1, o.2)).collect::<Vec<_>>(),
        [
            (0, false),
            (1, false),
            (2, false),
            (3, false),
            (1, true),
            (2, false),
            (3, false)
        ]
    );
    // L2 LLI bit 0 at 118 restarts band-1 smoothing when L2 is tracked;
    // Orekit's single-frequency filter reads only the L1 indicator.
    assert_eq!(main[118].lli1, Some(0));
    assert_eq!(main[118].lli2, Some(1));
    assert!(actual[118].2);

    // Ionosphere-free: Orekit's dual-frequency filter smooths with the
    // divergence-free phase, so the reference applies its single-frequency
    // update to RTKLIB's ionosphere-free code and phase. The resets on LLI of
    // either band, the data gap and the geometry-free and Melbourne-Wubbena
    // steps are this library's dual-frequency detector's.
    let iono_free = if_outputs(&main, 100);
    assert_eq!(
        iono_free[111..=113]
            .iter()
            .map(|o| (o.1, o.2))
            .collect::<Vec<_>>(),
        [(0, false), (1, false), (2, false)]
    );
}
