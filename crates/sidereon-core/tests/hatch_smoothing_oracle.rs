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

    // Reset: Orekit's filter restarts on L1 LLI bit 0, on its reset flag and
    // when its update departs from the code by more than its threshold
    // (`orekit_threshold_restart_is_locked`). It has no gap test and runs
    // through the 630 s gap at 108; band-1 smoothing restarts there.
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

/// Orekit's filter also restarts, returning the code, when its update departs
/// from the code by more than its threshold, 100 m in these runs. Band-1 and
/// ionosphere-free smoothing have no such test: on a band-1-only arc an
/// unflagged phase step keeps smoothing, which is a regression lock and not a
/// reference value. With band 2 tracked, the Melbourne-Wubbena step of the
/// same phase step restarts both smoothers where Orekit's threshold does; a
/// code step the detector does not see is the next test.
#[test]
fn orekit_threshold_restart_is_locked() {
    let doc = fixture();
    assert_eq!(bits(&doc["threshold_m"]), Some(100.0));

    // Band 1 only, one-metre wavelength: a constant 10 m code and an
    // unflagged phase step from 100 to 300 m at sample 3.
    let step = arc(&doc, "phase_step_l1");
    assert!(step
        .iter()
        .all(|ep| ep.lli1 == Some(0) && ep.f2_hz.is_none()));
    let native = series(&doc, "phase_step_l1/l1/native/100");
    let aligned = series(&doc, "phase_step_l1/l1/aligned/100");
    // Orekit's update at sample 3 is (10 + 2 (10 + 200)) / 3 m with its own
    // counter 3 and (10 + 3 (10 + 200)) / 4 = 160 m at the documented window
    // 4. Both depart from the code by more than 100 m, so the filter returns
    // the code and its next update starts again from it.
    for (reference, counters) in [
        (&native, [None, Some(1), Some(2), Some(3), Some(1), Some(2)]),
        (
            &aligned,
            [None, Some(2), Some(3), Some(4), Some(2), Some(3)],
        ),
    ] {
        let steps: Vec<_> = reference.iter().map(|s| s.unwrap()).collect();
        assert_eq!(
            steps.iter().map(|s| s.k_before).collect::<Vec<_>>(),
            counters
        );
        assert_eq!(
            steps.iter().map(|s| b(s.smoothed_m)).collect::<Vec<_>>(),
            [Some(10.0_f64.to_bits()); 6]
        );
        assert_eq!((steps[3].reset, steps[3].k_after), (true, 1));
        assert_eq!(steps.iter().filter(|s| s.reset).count(), 1);
    }
    // Band-1 smoothing keeps its window. At window n the update is
    // (10 + (n - 1) (S + dL)) / n: 10 m through window 3, then
    // (10 + 3 (10 + 200)) / 4 = 160 m, (10 + 4 * 160) / 5 = 130 m and
    // (10 + 5 * 130) / 6 = 110 m, each exactly representable.
    let actual = l1_outputs(&step, 100);
    let expected: Vec<_> = [10.0, 10.0, 10.0, 160.0, 130.0, 110.0]
        .into_iter()
        .zip(1..)
        .map(|(value, window)| (Some(f64::to_bits(value)), window, false))
        .collect();
    assert_eq!(
        actual
            .iter()
            .map(|o| (b(o.0), o.1, o.2))
            .collect::<Vec<_>>(),
        expected
    );
    let plan_l1 = plan(&doc, "phase_step_l1", "l1");
    assert_eq!(plan_l1[3], "threshold");
    assert_follows_reference(
        "phase step before the step",
        &actual[..3],
        &aligned[..3],
        &plan_l1[..3],
    );
    assert_ne!(b(actual[3].0), b(aligned[3].unwrap().smoothed_m));
    // Ionosphere-free smoothing has no output without band 2.
    assert!(if_outputs(&step, 100)
        .iter()
        .all(|o| (b(o.0), o.1, o.2) == (None, 0, false)));

    // Both bands: constant 20 m codes and the same unflagged step of 1540 L1
    // and 1200 L2 cycles, 293 m on each band. Orekit's own counter, with LLI
    // 0 throughout, restarts on its threshold at sample 3; the detector
    // restarts both smoothers there on the Melbourne-Wubbena step.
    let dual = arc(&doc, "phase_step_dual");
    assert!(dual
        .iter()
        .all(|ep| ep.lli1 == Some(0) && ep.lli2 == Some(0)));
    let slips = detect_cycle_slips(&dual, CycleSlipOptions::default()).unwrap();
    for (i, slip) in slips.iter().enumerate() {
        let expected: &[SlipReason] = if i == 3 {
            &[SlipReason::MelbourneWubbena]
        } else {
            &[]
        };
        assert_eq!(slip.reasons, expected, "sample {i}");
    }
    let combined = rtklib_if(&doc, "phase_step_dual");
    let windows = [
        (1, false),
        (2, false),
        (3, false),
        (1, true),
        (2, false),
        (3, false),
    ];
    for band in ["l1", "if"] {
        let native = series(&doc, &format!("phase_step_dual/{band}/native/100"));
        let aligned = series(&doc, &format!("phase_step_dual/{band}/aligned/100"));
        let code = if band == "l1" {
            dual[3].p1_m
        } else {
            combined[3].map(|pair| pair.0)
        };
        let restart = native[3].unwrap();
        assert_eq!((restart.k_before, restart.reset), (Some(3), true), "{band}");
        assert_eq!(b(restart.smoothed_m), b(code), "{band}");
        assert_eq!(
            native.iter().filter(|s| s.unwrap().reset).count(),
            1,
            "{band}"
        );
        let actual = if band == "l1" {
            l1_outputs(&dual, 100)
        } else {
            if_outputs(&dual, 100)
        };
        assert_eq!(
            actual.iter().map(|o| (o.1, o.2)).collect::<Vec<_>>(),
            windows,
            "{band}"
        );
        assert_eq!(b(actual[3].0), b(code), "{band}");
        assert_follows_reference(
            &format!("dual phase step {band}"),
            &actual,
            &aligned,
            &plan(&doc, "phase_step_dual", band),
        );
    }
}

/// Ionosphere-free smoothing has no threshold restart either. On both bands
/// with constant phases, an unflagged code step from 100 to 160 m on L1 and
/// from 100 to 23 m on L2 keeps the narrow-lane code, and so the
/// Melbourne-Wubbena combination, since 154 * 60 = 120 * 77; the detector
/// sees no slip. The ionosphere-free code steps by about 272 m. Orekit's
/// filter, given RTKLIB's ionosphere-free code and phase, restarts there on
/// its 100 m threshold, while ionosphere-free smoothing keeps its window: a
/// regression lock and not a reference value. The 60 m L1 step stays within
/// the threshold, and band-1 smoothing follows the reference throughout.
#[test]
fn ionosphere_free_smoothing_keeps_its_window_through_an_unflagged_code_step() {
    let doc = fixture();
    assert_eq!(bits(&doc["threshold_m"]), Some(100.0));
    let dual = arc(&doc, "code_step_dual");
    assert!(dual
        .iter()
        .all(|ep| ep.lli1 == Some(0) && ep.lli2 == Some(0)));
    let slips = detect_cycle_slips(&dual, CycleSlipOptions::default()).unwrap();
    assert!(slips.iter().all(|slip| slip.reasons.is_empty()));

    // Band 1: 100 m through window 3, then (160 + 3 * 100) / 4 = 115 m,
    // (160 + 4 * 115) / 5 = 124 m and (160 + 5 * 124) / 6 = 130 m.
    let actual = l1_outputs(&dual, 100);
    assert_follows_reference(
        "code step l1",
        &actual,
        &series(&doc, "code_step_dual/l1/aligned/100"),
        &plan(&doc, "code_step_dual", "l1"),
    );
    assert_eq!(
        actual
            .iter()
            .map(|o| (b(o.0), o.1, o.2))
            .collect::<Vec<_>>(),
        [100.0, 100.0, 100.0, 115.0, 124.0, 130.0]
            .into_iter()
            .zip(1..)
            .map(|(value, window)| (Some(f64::to_bits(value)), window, false))
            .collect::<Vec<_>>()
    );

    // Orekit restarts at sample 3 with its own counter 3 and at the
    // documented window 4, returning RTKLIB's ionosphere-free code.
    let combined = rtklib_if(&doc, "code_step_dual");
    let code = combined[3].unwrap().0;
    assert_eq!(code.to_bits(), 0x4077_3c3c_3c3c_3c3c);
    for (mode, counter) in [("aligned", 4), ("native", 3)] {
        let reference = series(&doc, &format!("code_step_dual/if/{mode}/100"));
        let restart = reference[3].unwrap();
        assert_eq!(
            (restart.k_before, restart.k_after, restart.reset),
            (Some(counter), 1, true),
            "{mode}"
        );
        assert_eq!(b(restart.smoothed_m), Some(code.to_bits()), "{mode}");
        assert_eq!(
            reference.iter().filter(|s| s.unwrap().reset).count(),
            1,
            "{mode}"
        );
    }

    let results = smooth_iono_free_code(&dual, CycleSlipOptions::default(), 100).unwrap();
    for (result, pair) in results.iter().zip(&combined) {
        assert_eq!(b(result.p_if_m), b(pair.map(|p| p.0)));
        assert_eq!(b(result.l_if_m), b(pair.map(|p| p.1)));
    }
    let actual = if_outputs(&dual, 100);
    let plan_if = plan(&doc, "code_step_dual", "if");
    assert_eq!(plan_if[3], "threshold");
    assert_follows_reference(
        "code step if before the step",
        &actual[..3],
        &series(&doc, "code_step_dual/if/aligned/100")[..3],
        &plan_if[..3],
    );
    // With the phase constant the update at window n is (P + (n - 1) S) / n
    // with P the stepped code: P / 4 + 75, (2 P + 300) / 5 and P / 2 + 50 m
    // in exact arithmetic, 167.94, 208.71 and 235.88 m in binary64.
    assert_eq!(
        actual
            .iter()
            .map(|o| (b(o.0), o.1, o.2))
            .collect::<Vec<_>>(),
        [
            (Some(100.0_f64.to_bits()), 1, false),
            (Some(100.0_f64.to_bits()), 2, false),
            (Some(100.0_f64.to_bits()), 3, false),
            (Some(0x4064_fe1e_1e1e_1e1e), 4, false),
            (Some(0x406a_1696_9696_9696), 5, false),
            (Some(0x406d_7c3c_3c3c_3c3c), 6, false),
        ]
    );
}
