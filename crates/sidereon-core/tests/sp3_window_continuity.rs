//! Window-scoped continuity over a real daily SP3 product and a writer-derived
//! consecutive day.
//!
//! Primary fixture provenance:
//! `COD0MGXFIN_20201770000_01D_05M_ORB.SP3`, public CODE MGEX final product,
//! 2020-06-25, retained from the repository's established IGS fixture set.
//! Canonical archive: `https://cddis.nasa.gov/archive/gnss/products/mgex/2111/`.
//! Committed bytes: SHA-256
//! `54b70fa009a840ecf8cec25fbd4d749c9aaef7c95bdf463484e115f74d802215`.
//! Verified with `shasum -a 256` on 2026-08-21.
//!
//! No consecutive daily pair is committed. Only the seam-injection test makes
//! a second day: it clones the real product, moves every public epoch to the
//! next civil day by adding one to its whole-day boundary, advances the line-2
//! day fields by the same day, serializes through [`Sp3::to_sp3_string`], and
//! reparses it. No derived file is treated as an external continuity oracle.

use sidereon_core::astro::time::model::{InstantRepr, JulianDateSplit};
use sidereon_core::ephemeris::{
    check_continuity, merge, CellSelection, ContinuityDefect, ContinuityOptions, ContinuityReport,
    EpochWindow, InterpolationNodes, MergeCombine, MergeContinuityCell, MergeContinuityCellRole,
    MergeContinuityReport, MergeContinuityViolation, MergeOptions, MergePrecedenceScope,
    OrbitClass, Sp3, Sp3InterpolationOptions, StencilExtent, WindowContinuityDecision,
};

const DAY_S: f64 = 86_400.0;

fn real_daily_product() -> Sp3 {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3");
    let bytes = std::fs::read(path).expect("read committed CODE final product");
    Sp3::parse(&bytes).expect("parse committed CODE final product")
}

fn writer_derived_next_day(product: &Sp3) -> Sp3 {
    let mut shifted = product.clone();
    for epoch in &mut shifted.epochs {
        match &mut epoch.repr {
            // Exactly the next civil day: one day added to the whole-day
            // boundary, the within-day fraction untouched. Adding the same day
            // as 86,400 seconds of *fraction* would carry through the fraction
            // and cost it low bits, moving each epoch by picoseconds onto an
            // instant no epoch record states - which the writer then refuses,
            // rather than a seam one day on from the real product.
            InstantRepr::JulianDate(split) => {
                *split = JulianDateSplit::new(split.jd_whole + 1.0, split.fraction)
                    .expect("shifted split epoch");
            }
            InstantRepr::Nanos(nanos) => *nanos += 86_400_000_000_000_i128,
        }
    }
    shifted.header.seconds_of_week += DAY_S;
    if shifted.header.seconds_of_week >= 604_800.0 {
        shifted.header.seconds_of_week -= 604_800.0;
        shifted.header.gnss_week += 1;
    }
    shifted.header.mjd += 1;

    let text = shifted.to_sp3_string().expect("serialize SP3 product");
    Sp3::parse(text.as_bytes()).expect("reparse writer-derived next day")
}

fn precedence_options() -> MergeOptions {
    let mut options = MergeOptions::default();
    options.combine = MergeCombine::Precedence;
    options.precedence_scope = MergePrecedenceScope::Cell;
    options.min_agree = 1;
    options
}

#[test]
fn real_product_window_query_preserves_global_attestation() {
    let product = real_daily_product();
    let epochs = product.epochs_j2000_seconds();
    let report = check_continuity(
        &product.precise_ephemeris_samples(),
        &ContinuityOptions::for_orbit_class(OrbitClass::MeoGnss),
    )
    .expect("valid continuity options");
    assert!(report.attested(), "real product must attest globally");

    let window = EpochWindow::new(epochs[72], epochs[216]).expect("daytime window");
    let stencil = StencilExtent::for_sp3(&product).expect("product stencil");
    let verdict = report.verdict_for_window(window, stencil);

    assert_eq!(verdict.decision, WindowContinuityDecision::Accept);
    assert!(verdict.influencing_defects.is_empty());
    assert!(verdict.all_defects.is_empty());
}

/// A merge verdict reads the nodes each window's interpolations actually
/// select, so it flips exactly where those nodes reach the seam record.
///
/// For a query on a node the interpolator pivots on the node before it (RTKLIB
/// pephpos) and takes eleven nodes starting five before the pivot, so a query
/// on the node five spacings before the seam reaches only the node before the
/// seam, and any query past it reaches the seam.
#[test]
fn merged_daily_window_verdict_flips_where_the_selected_nodes_reach_the_seam() {
    let first = real_daily_product();
    let second = writer_derived_next_day(&first);
    let first_epochs = first.epochs_j2000_seconds();
    let seam = *first_epochs.last().expect("first-day terminal epoch");
    let sat = first.satellites()[0];

    let (merged, mut merge_report) =
        merge(&[first, second], &precedence_options()).expect("merge consecutive daily products");
    assert!(
        merged.epochs_j2000_seconds().first().copied().unwrap() < seam
            && merged.epochs_j2000_seconds().last().copied().unwrap() > seam,
        "merged product must cover both sides of the seam"
    );
    assert_eq!(merged.header.epoch_interval_s, 300.0);

    let defect = ContinuityDefect::SpeedBound {
        sat,
        from_j2000_s: seam,
        to_j2000_s: seam + merged.header.epoch_interval_s,
        interval_s: merged.header.epoch_interval_s,
        displacement_m: 3_000_000.0,
        implied_speed_m_s: 10_000.0,
        bound_m_s: 6_000.0,
    };
    merge_report.continuity = Some(MergeContinuityReport {
        report: ContinuityReport {
            defects: vec![defect.clone()],
            ..ContinuityReport::default()
        },
        violations: vec![MergeContinuityViolation {
            defect,
            from_sources: vec![0],
            to_sources: vec![1],
            cells: vec![
                MergeContinuityCell {
                    epoch_j2000_s: seam,
                    role: MergeContinuityCellRole::PairEnd,
                    selection: Some(CellSelection::SingleSource { source: 0 }),
                },
                MergeContinuityCell {
                    epoch_j2000_s: seam + merged.header.epoch_interval_s,
                    role: MergeContinuityCellRole::PairEnd,
                    selection: Some(CellSelection::SingleSource { source: 1 }),
                },
            ],
            sources: vec![0, 1],
            crosses_contributors: true,
        }],
        nodes: InterpolationNodes::for_sp3(&merged),
    });

    let inside_one_day =
        EpochWindow::new(seam - 18.0 * 3_600.0, seam - 6.0 * 3_600.0).expect("inside-day window");
    let inside_verdict = merge_report
        .continuity_verdict_for_window(inside_one_day)
        .expect("injected continuity report");
    assert_eq!(inside_verdict.decision, WindowContinuityDecision::Accept);
    assert!(inside_verdict.influencing_defects.is_empty());
    assert_eq!(inside_verdict.all_defects.len(), 1);
    assert_eq!(inside_verdict.all_splices.len(), 1);

    let straddles = EpochWindow::new(seam - 600.0, seam + 600.0).expect("straddling window");
    let straddling_verdict = merge_report
        .continuity_verdict_for_window(straddles)
        .expect("injected continuity report");
    assert_eq!(
        straddling_verdict.decision,
        WindowContinuityDecision::Refuse
    );
    assert_eq!(straddling_verdict.influencing_defects.len(), 1);
    assert_eq!(straddling_verdict.influencing_splices.len(), 1);

    let misses_seam =
        EpochWindow::new(seam - 7_200.0, seam - 1_500.0).expect("window ending on a node");
    assert_eq!(
        merge_report
            .continuity_verdict_for_window(misses_seam)
            .expect("injected continuity report")
            .decision,
        WindowContinuityDecision::Accept,
        "a query on the node five spacings before the seam selects nodes up to the one before it"
    );

    let reaches_seam =
        EpochWindow::new(seam - 7_200.0, seam - 1_499.999).expect("window just past that node");
    assert_eq!(
        merge_report
            .continuity_verdict_for_window(reaches_seam)
            .expect("injected continuity report")
            .decision,
        WindowContinuityDecision::Refuse,
        "a query past it selects the seam record"
    );

    // The stencil extent still bounds the reach for plain continuity reports:
    // ten 300 s steps plus the 900 s default product extrapolation reach.
    let stencil = StencilExtent::for_sp3(&merged).expect("merged-product stencil");
    assert_eq!(stencil.before_s(), 3_900.0);
    assert_eq!(stencil.after_s(), 3_900.0);
}

#[test]
fn window_and_stencil_constructors_reject_invalid_axes() {
    assert!(EpochWindow::new(f64::NAN, 1.0).is_err());
    assert!(EpochWindow::new(2.0, 1.0).is_err());

    let mut product = real_daily_product();
    product.header.epoch_interval_s = 0.0;
    assert!(StencilExtent::for_sp3(&product).is_err());
}

/// A defect that only the run-edge stencil can reach must still refuse.
///
/// The interpolator centers its 11 nodes on the query only in the interior of
/// a run. For a query in the last interval it keeps the node count and slides
/// the window inward, so the earliest selected node sits up to ten intervals
/// back rather than five, and a query served one spacing past a run reaches
/// eleven. A reach derived from the centered stencil reported 1,500 s here, and
/// a defect 1,800 s before the window fell outside it while sitting inside the
/// nodes the interpolator actually selects. That is the unsafe direction: the
/// verdict said Accept for a window the defect moves.
///
/// Demonstrated on this product by perturbing a node 1,650 s before a query in
/// the final interval and watching the interpolated position move by 3.36 m.
#[test]
fn a_defect_only_the_edge_stencil_reaches_still_refuses() {
    let product = real_daily_product();
    let epochs = product.epochs_j2000_seconds();
    let interval_s = product.header.epoch_interval_s;
    assert_eq!(interval_s, 300.0);
    let n = epochs.len();
    let sat = product.satellites()[0];

    // Queries anywhere in the product's final interval.
    let final_interval = EpochWindow::new(epochs[n - 2], epochs[n - 1]).expect("final interval");
    let stencil = StencilExtent::for_sp3(&product).expect("product stencil");

    // Six intervals before the window start: outside the centered five, inside
    // the eleven nodes the interpolator selects at the run end (indices
    // n-11 .. n-1 for any query past epochs[n-2]).
    let reached_by_edge_stencil = epochs[n - 2] - 6.0 * interval_s;
    let report = ContinuityReport {
        defects: vec![ContinuityDefect::DuplicateEpoch {
            sat,
            epoch_j2000_s: reached_by_edge_stencil,
            occurrences: 2,
        }],
        ..ContinuityReport::default()
    };
    let verdict = report.verdict_for_window(final_interval, stencil);
    assert_eq!(
        verdict.decision,
        WindowContinuityDecision::Refuse,
        "a node the edge stencil selects must count as influencing"
    );
    assert_eq!(verdict.influencing_defects.len(), 1);

    // Fourteen spacings (4,200 s) before the window start is beyond even the
    // widest stencil (ten 300 s steps plus 900 s extrapolation = 3,900 s), so
    // the reach does not refuse everything.
    let beyond_any_stencil = epochs[n - 2] - 14.0 * interval_s;
    let report = ContinuityReport {
        defects: vec![ContinuityDefect::DuplicateEpoch {
            sat,
            epoch_j2000_s: beyond_any_stencil,
            occurrences: 2,
        }],
        ..ContinuityReport::default()
    };
    let verdict = report.verdict_for_window(final_interval, stencil);
    assert_eq!(verdict.decision, WindowContinuityDecision::Accept);
    assert!(verdict.influencing_defects.is_empty());
    assert_eq!(
        verdict.all_defects.len(),
        1,
        "the finding is still reported"
    );
}

fn strip_sp3_epochs(sp3_text: &str, drop_range: core::ops::RangeInclusive<usize>) -> String {
    let mut out = String::with_capacity(sp3_text.len());
    let mut epoch_index: Option<usize> = None;
    let mut header_done = false;
    let mut kept_epochs = 0usize;
    let mut body = String::new();
    let mut header_lines = Vec::new();
    for line in sp3_text.lines() {
        if !header_done {
            if line.starts_with("* ") {
                header_done = true;
            } else {
                header_lines.push(line);
                continue;
            }
        }
        if line.starts_with("EOF") {
            body.push_str(line);
            body.push('\n');
            break;
        }
        if line.starts_with("* ") {
            let next = epoch_index.map_or(0, |i| i + 1);
            epoch_index = Some(next);
            if !drop_range.contains(&next) {
                kept_epochs += 1;
                body.push_str(line);
                body.push('\n');
            }
            continue;
        }
        if epoch_index.is_some_and(|i| !drop_range.contains(&i)) {
            body.push_str(line);
            body.push('\n');
        }
    }
    for (idx, line) in header_lines.iter().enumerate() {
        if idx == 0 && line.len() >= 39 {
            out.push_str(&line[..32]);
            out.push_str(&format!("{kept_epochs:7}"));
            out.push_str(&line[39..]);
        } else {
            out.push_str(line);
        }
        out.push('\n');
    }
    out.push_str(&body);
    out
}

fn perturb_sp3_x_km(sp3_text: &str, target_epoch: usize, sat_code: &str, delta_km: f64) -> String {
    let mut out = String::with_capacity(sp3_text.len());
    let mut epoch_index: Option<usize> = None;
    let prefix = format!("P{sat_code}");
    let mut patched = false;
    for line in sp3_text.lines() {
        if line.starts_with("* ") {
            epoch_index = Some(epoch_index.map_or(0, |i| i + 1));
            out.push_str(line);
            out.push('\n');
            continue;
        }
        if epoch_index == Some(target_epoch) && line.starts_with(&prefix) && line.len() >= 18 {
            let x_km: f64 = line[4..18].trim().parse().expect("parse x km");
            out.push_str(&line[..4]);
            out.push_str(&format!("{:14.6}", x_km + delta_km));
            out.push_str(&line[18..]);
            out.push('\n');
            patched = true;
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    assert!(
        patched,
        "expected record for {sat_code} at epoch {target_epoch}"
    );
    out
}

/// Across a whole-product gap, default SP3 interpolation reads nodes beyond the
/// gap; `InterpolationNodes`, `StencilExtent`, `ContinuityReport::verdict_for_window`,
/// and `MergeContinuityReport::violations_influencing` must all report those
/// nodes and refuse a defect sitting on them.
#[test]
fn whole_product_gap_nodes_stencil_and_verdicts_match_default_evaluator() {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3");
    let raw = std::fs::read_to_string(path).expect("read GRG SP3");

    // Remove product epochs 30..=40 (11 epochs = 10,800 s gap between epochs 29 and 30).
    let gapped_text = strip_sp3_epochs(&raw, 30..=40);
    let gapped = Sp3::parse(gapped_text.as_bytes()).expect("parse gapped GRG");
    let epochs = gapped.epochs_j2000_seconds();
    assert_eq!(epochs.len(), 85);
    let g01 = sidereon_core::GnssSatelliteId::new(sidereon_core::GnssSystem::Gps, 1).expect("G01");

    // Query 90 s after the last epoch before the gap.
    let query_s = epochs[29] + 90.0;
    let window = EpochWindow::new(query_s, query_s).expect("point window");

    // Fifth epoch after the gap is index 34 (14,310 s ahead of `query_s`).
    assert_eq!(epochs[34] - query_s, 14_310.0);

    // 1. Default evaluator reads index 34: perturbing G01 x by 1 km there moves x.
    let perturbed_text = perturb_sp3_x_km(&gapped_text, 34, "G01", 1.0);
    let perturbed = Sp3::parse(perturbed_text.as_bytes()).expect("parse perturbed gapped GRG");
    let base_pos = gapped
        .position_at_j2000_seconds(g01, query_s)
        .expect("baseline default position")
        .position;
    let moved_pos = perturbed
        .position_at_j2000_seconds(g01, query_s)
        .expect("perturbed default position")
        .position;
    let delta_x_m = (moved_pos.x_m - base_pos.x_m).abs();
    assert!(
        delta_x_m > 0.25,
        "perturbing the 5th post-gap node must move default x (~0.255 m), got {delta_x_m} m"
    );

    // 2. InterpolationNodes reports all 11 epochs spanning the gap (24..=34).
    let nodes = InterpolationNodes::for_sp3(&gapped);
    let selected = nodes.selected_nodes(g01, window);
    assert_eq!(selected, epochs[24..35].to_vec());
    assert!(selected.contains(&epochs[34]));

    // 3. StencilExtent covers both directions across the 10,800 s whole-product gap.
    let stencil = StencilExtent::for_sp3(&gapped).expect("gapped stencil");
    assert_eq!(stencil.before_s(), 15_300.0);
    assert_eq!(stencil.after_s(), 14_400.0);
    assert!(stencil.after_s() >= epochs[34] - query_s);

    // 4. ContinuityReport::verdict_for_window Refuses the defect at index 34.
    let cont_opts = ContinuityOptions::for_orbit_class(OrbitClass::MeoGnss);
    let report = check_continuity(&perturbed.precise_ephemeris_samples(), &cont_opts)
        .expect("valid continuity options");
    assert!(!report.attested(), "1 km perturbation must be flagged");
    let verdict = report.verdict_for_window(window, stencil);
    assert_eq!(verdict.decision, WindowContinuityDecision::Refuse);
    assert!(
        verdict.influencing_defects.iter().any(|defect| matches!(
            defect,
            ContinuityDefect::HoldOutResidual { sat, epoch_j2000_s, .. }
                if *sat == g01 && *epoch_j2000_s == epochs[34]
        )),
        "expected HoldOutResidual at post-gap node 34 in influencing defects"
    );

    // 5. MergeContinuityReport::violations_influencing and verdict_for_window Refuse too.
    let mut merge_opts = precedence_options();
    merge_opts.verify_continuity = Some(cont_opts);
    let (_combined, merge_report) = merge(std::slice::from_ref(&perturbed), &merge_opts)
        .expect("combine single gapped product");
    let merge_cont = merge_report
        .continuity
        .as_ref()
        .expect("continuity report requested");
    let influencing = merge_cont.violations_influencing(window);
    assert!(
        influencing.iter().any(|v| matches!(
            &v.defect,
            ContinuityDefect::HoldOutResidual { sat, epoch_j2000_s, .. }
                if *sat == g01 && *epoch_j2000_s == epochs[34]
        )),
        "violations_influencing must report the post-gap defect read by default interpolation"
    );
    assert_eq!(
        merge_cont.verdict_for_window(window).decision,
        WindowContinuityDecision::Refuse
    );
}

/// On a 300 s product, default SP3 interpolation extrapolates up to 900 s past
/// the final epoch and reads the final 11 epochs (up to 3,900 s away).
#[test]
fn extrapolation_reach_900s_on_300s_product_is_covered_by_nodes_and_stencil() {
    let product = real_daily_product();
    let epochs = product.epochs_j2000_seconds();
    let n = epochs.len();
    let sat = product.satellites()[0];
    let query_s = epochs[n - 1] + 900.0;
    let window = EpochWindow::new(query_s, query_s).expect("extrapolated point window");

    // Default evaluator serves 900 s past the end on a 300 s product and reads epochs[n - 11].
    let nodes = InterpolationNodes::for_sp3(&product);
    let selected = nodes.selected_nodes(sat, window);
    assert_eq!(selected, epochs[n - 11..n].to_vec());
    assert_eq!(query_s - selected[0], 3_900.0);

    let stencil = StencilExtent::for_sp3(&product).expect("product stencil");
    assert_eq!(stencil.before_s(), 3_900.0);
    assert_eq!(stencil.after_s(), 3_900.0);

    let report = ContinuityReport {
        defects: vec![ContinuityDefect::DuplicateEpoch {
            sat,
            epoch_j2000_s: epochs[n - 11],
            occurrences: 2,
        }],
        ..ContinuityReport::default()
    };
    let verdict = report.verdict_for_window(window, stencil);
    assert_eq!(verdict.decision, WindowContinuityDecision::Refuse);
    assert_eq!(verdict.influencing_defects.len(), 1);
}

fn slice_and_shift_sp3(
    sp3_text: &str,
    keep_range: core::ops::Range<usize>,
    sec_value: f64,
    sat_x_delta_km: Option<(&str, f64)>,
) -> String {
    let mut header_lines: Vec<String> = Vec::new();
    let mut header_done = false;
    let mut epoch_index: Option<usize> = None;
    let mut first_kept_epoch_fields: Option<String> = None;
    let mut kept_epochs = 0usize;
    let mut body = String::new();
    let sec_field = format!("{sec_value:11.8}");
    let sat_prefix = sat_x_delta_km.map(|(code, _)| format!("P{code}"));

    for line in sp3_text.lines() {
        if !header_done {
            if line.starts_with("* ") {
                header_done = true;
            } else {
                header_lines.push(line.to_string());
                continue;
            }
        }
        if line.starts_with("EOF") {
            body.push_str(line);
            body.push('\n');
            break;
        }
        if line.starts_with("* ") {
            let next = epoch_index.map_or(0, |i| i + 1);
            epoch_index = Some(next);
            if keep_range.contains(&next) {
                let shifted_line = format!("{}{sec_field}", &line[..20]);
                if first_kept_epoch_fields.is_none() {
                    first_kept_epoch_fields = Some(shifted_line[3..31].to_string());
                }
                kept_epochs += 1;
                body.push_str(&shifted_line);
                body.push('\n');
            }
            continue;
        }
        if epoch_index.is_some_and(|i| keep_range.contains(&i)) {
            if let (Some(prefix), Some((_, delta_km))) = (&sat_prefix, sat_x_delta_km) {
                if line.starts_with(prefix) && line.len() >= 18 {
                    let x_km: f64 = line[4..18].trim().parse().expect("parse x km");
                    body.push_str(&line[..4]);
                    body.push_str(&format!("{:14.6}", x_km + delta_km));
                    body.push_str(&line[18..]);
                    body.push('\n');
                    continue;
                }
            }
            body.push_str(line);
            body.push('\n');
        }
    }

    let first_fields = first_kept_epoch_fields.expect("at least one kept epoch");
    let line2_parts: Vec<&str> = header_lines[1].split_whitespace().collect();
    let base_week: u32 = line2_parts[1].parse().expect("parse week");
    let base_sow: f64 = line2_parts[2].parse().expect("parse sow");
    let interval_s: f64 = line2_parts[3].parse().expect("parse interval");
    let base_mjd: u32 = line2_parts[4].parse().expect("parse mjd");
    let base_mjd_frac: f64 = line2_parts[5].parse().expect("parse mjd frac");

    let offset_s = keep_range.start as f64 * interval_s + sec_value;
    let total_sow = base_sow + offset_s;
    let week = base_week + (total_sow / 604_800.0).floor() as u32;
    let sow = total_sow.rem_euclid(604_800.0);
    let total_frac = base_mjd_frac + offset_s / DAY_S;
    let mjd = base_mjd + total_frac.floor() as u32;
    let mjd_frac = total_frac.rem_euclid(1.0);

    let mut out = String::with_capacity(sp3_text.len());
    for (idx, line) in header_lines.iter().enumerate() {
        if idx == 0 {
            out.push_str(&line[..3]);
            out.push_str(&first_fields);
            out.push(' ');
            out.push_str(&format!("{kept_epochs:7}"));
            out.push_str(&line[39..]);
        } else if idx == 1 {
            out.push_str(&format!(
                "## {week:4} {sow:15.8} {interval_s:14.8} {mjd:5} {mjd_frac:15.13}"
            ));
        } else {
            out.push_str(line);
        }
        out.push('\n');
    }
    out.push_str(&body);
    out
}

/// On a fractional-second SP3 product (`.50000000` s), single-source defects
/// reported by `check_continuity` and `merge` with `verify_continuity` must
/// remain on the unfloored epoch axis so `MergeContinuityReport` refuses
/// windows whose selected nodes read the defective record.
#[test]
fn fractional_epoch_single_source_defect_refuses_merge_and_plain_window_verdicts() {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3");
    let raw = std::fs::read_to_string(path).expect("read GRG SP3");

    let shifted_text = slice_and_shift_sp3(&raw, 0..96, 0.5, None);
    let spiked_text = perturb_sp3_x_km(&shifted_text, 40, "G01", 10.0);
    let baseline = Sp3::parse(shifted_text.as_bytes()).expect("parse shifted GRG");
    let spiked = Sp3::parse(spiked_text.as_bytes()).expect("parse spiked shifted GRG");

    let epochs = spiked.epochs_j2000_seconds();
    assert_eq!(epochs[40], 646_264_800.5);
    let g01 = sidereon_core::GnssSatelliteId::new(sidereon_core::GnssSystem::Gps, 1).expect("G01");

    // Default evaluator reads the spiked record at epoch 40.
    let base_pos = baseline
        .position_at_j2000_seconds(g01, epochs[40])
        .expect("baseline position")
        .position;
    let spiked_pos = spiked
        .position_at_j2000_seconds(g01, epochs[40])
        .expect("spiked position")
        .position;
    assert!(
        (spiked_pos.x_m - base_pos.x_m - 10_000.0).abs() < 1.0e-6,
        "default evaluator must move x by 10 km at epoch 40"
    );

    let cont_opts = ContinuityOptions::for_orbit_class(OrbitClass::MeoGnss);
    let mut merge_opts = precedence_options();
    merge_opts.verify_continuity = Some(cont_opts.clone());

    let (_combined, merge_report) =
        merge(std::slice::from_ref(&spiked), &merge_opts).expect("combine single spiked product");
    let merge_cont = merge_report
        .continuity
        .as_ref()
        .expect("continuity report requested");

    let window = EpochWindow::new(epochs[40], epochs[40]).expect("point window at epoch 40");
    let selected = merge_cont.nodes.selected_nodes(g01, window);
    assert!(
        selected.contains(&epochs[40]),
        "selected nodes must include the spiked fractional epoch"
    );

    let influencing = merge_cont.violations_influencing(window);
    assert!(
        influencing.iter().any(|v| matches!(
            &v.defect,
            ContinuityDefect::HoldOutResidual { sat, epoch_j2000_s, .. }
                if *sat == g01 && *epoch_j2000_s == epochs[40]
        )),
        "violations_influencing must report the fractional-epoch defect at {}, got {:?}",
        epochs[40],
        merge_cont.violations
    );
    for violation in &influencing {
        assert_eq!(violation.from_sources, vec![0]);
        assert_eq!(violation.to_sources, vec![0]);
        assert!(
            violation
                .cells
                .iter()
                .all(|cell| cell.selection == Some(CellSelection::SingleSource { source: 0 })),
            "every cell must retain its merge selection: {:?}",
            violation.cells
        );
    }
    assert_eq!(
        merge_cont.verdict_for_window(window).decision,
        WindowContinuityDecision::Refuse
    );

    // Plain continuity report matches the merge continuity report's unfloored epochs.
    let plain = check_continuity(&spiked.precise_ephemeris_samples(), &cont_opts)
        .expect("valid continuity options");
    assert_eq!(plain, merge_cont.report);
}

/// On a fractional-second multi-source splice (`.50000000` s), windows whose
/// selected nodes start at the handover's earlier record (straddling the
/// handover) or include a defective held-out record must be refused.
#[test]
fn fractional_epoch_multi_source_splice_refuses_handover_and_fault_stencils() {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3");
    let raw = std::fs::read_to_string(path).expect("read CODE SP3");

    let src_a = Sp3::parse(slice_and_shift_sp3(&raw, 0..72, 0.5, None).as_bytes())
        .expect("parse shifted source A");
    let src_b = Sp3::parse(slice_and_shift_sp3(&raw, 60..84, 0.5, Some(("G01", 0.005))).as_bytes())
        .expect("parse shifted source B");

    let mut merge_opts = precedence_options();
    merge_opts.position_tolerance_m = 10.0;
    merge_opts.verify_continuity = Some(ContinuityOptions::for_orbit_class(OrbitClass::MeoGnss));

    let (combined, report) = merge(&[src_a, src_b], &merge_opts).expect("combine shifted sources");
    let epochs = combined.epochs_j2000_seconds();
    assert_eq!(epochs.len(), 84);
    assert_eq!(epochs[71], 646_336_500.5);
    assert_eq!(epochs[72], 646_336_800.5);

    let g01 = sidereon_core::GnssSatelliteId::new(sidereon_core::GnssSystem::Gps, 1).expect("G01");
    let merge_cont = report.continuity.as_ref().expect("continuity requested");
    assert!(
        merge_cont.splices().next().is_some(),
        "5 m splice across handover 71 -> 72 must be flagged"
    );

    // At idx = 77, selected nodes are epochs[71..=81], starting right on the
    // handover's earlier record (Source A) and straddling 71 -> 72 (Source B).
    let w77 = EpochWindow::new(epochs[77], epochs[77]).expect("window at 77");
    let sel77 = merge_cont.nodes.selected_nodes(g01, w77);
    assert_eq!(sel77.first(), Some(&epochs[71]));
    assert_eq!(sel77.last(), Some(&epochs[81]));
    let v77 = merge_cont.verdict_for_window(w77);
    assert_eq!(
        v77.decision,
        WindowContinuityDecision::Refuse,
        "stencil starting at the handover's earlier fractional epoch must refuse"
    );
    assert!(
        !v77.influencing_splices.is_empty(),
        "straddling stencil must report influencing splices"
    );

    // At idx = 78, selected nodes are epochs[72..=82], starting on the defective
    // held-out record at epoch 72 (646336800.5).
    let w78 = EpochWindow::new(epochs[78], epochs[78]).expect("window at 78");
    let sel78 = merge_cont.nodes.selected_nodes(g01, w78);
    assert_eq!(sel78.first(), Some(&epochs[72]));
    let v78 = merge_cont.verdict_for_window(w78);
    assert_eq!(
        v78.decision,
        WindowContinuityDecision::Refuse,
        "stencil reading the defective fractional epoch 72 must refuse"
    );
    assert!(!v78.influencing_defects.is_empty());

    // An early interior window well before the splice stays accepted.
    let w30 = EpochWindow::new(epochs[30], epochs[30]).expect("clean early window");
    assert_eq!(
        merge_cont.verdict_for_window(w30).decision,
        WindowContinuityDecision::Accept
    );
}

/// Near the stencil boundary of a fractional-second SP3 product, plain
/// `ContinuityReport::verdict_for_window` must agree with `StencilExtent` and
/// refuse a query whose default interpolation stencil reads a `SpeedBound`
/// defect record.
#[test]
fn fractional_epoch_stencil_boundary_plain_continuity_verdict_refuses() {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3");
    let raw = std::fs::read_to_string(path).expect("read GRG SP3");

    let prefix_text = slice_and_shift_sp3(&raw, 0..51, 0.5, None);
    // Offset epochs 40..51 together by +10,000 km on G01 x so pair (39, 40) is
    // the sole SpeedBound defect in the prefix.
    let mut step_text = prefix_text.clone();
    for epoch_idx in 40..51 {
        step_text = perturb_sp3_x_km(&step_text, epoch_idx, "G01", 10_000.0);
    }
    let options = Sp3InterpolationOptions::default().with_extrapolate(true);
    let stepped = Sp3::parse(step_text.as_bytes())
        .expect("parse stepped prefix")
        .with_interpolation_options(options);
    let epochs = stepped.epochs_j2000_seconds();
    assert_eq!(epochs.len(), 51);
    assert_eq!(epochs[40], 646_264_800.5);

    let g01 = sidereon_core::GnssSatelliteId::new(sidereon_core::GnssSystem::Gps, 1).expect("G01");
    let query_s = epochs[50] + 899.75;
    let window = EpochWindow::new(query_s, query_s).expect("boundary point window");

    // Default evaluator reads epoch 40 at query_s: perturbing only epoch 40
    // relative to the stepped prefix moves the evaluated position.
    let tweaked_text = perturb_sp3_x_km(&step_text, 40, "G01", 1.0);
    let tweaked = Sp3::parse(tweaked_text.as_bytes())
        .expect("parse tweaked prefix")
        .with_interpolation_options(options);
    let stepped_pos = stepped
        .position_at_j2000_seconds(g01, query_s)
        .expect("stepped extrapolated position")
        .position;
    let tweaked_pos = tweaked
        .position_at_j2000_seconds(g01, query_s)
        .expect("tweaked extrapolated position")
        .position;
    assert_ne!(tweaked_pos, stepped_pos, "default evaluator reads epoch 40");
    assert!(InterpolationNodes::for_sp3(&stepped)
        .selected_nodes(g01, window)
        .contains(&epochs[40]));

    let stencil = StencilExtent::for_sp3(&stepped).expect("prefix stencil");
    assert_eq!(stencil.before_s(), 9_900.0);

    let speed_only = ContinuityOptions::new(
        Some(sidereon_core::ephemeris::SpeedBound::OrbitClass(
            OrbitClass::MeoGnss,
        )),
        None,
    )
    .expect("valid speed-only options");
    let report =
        check_continuity(&stepped.precise_ephemeris_samples(), &speed_only).expect("valid options");
    assert_eq!(
        report.defects.len(),
        1,
        "step between epochs 39 and 40 must produce a single SpeedBound defect: {:?}",
        report.defects
    );
    let verdict = report.verdict_for_window(window, stencil);
    assert_eq!(
        verdict.decision,
        WindowContinuityDecision::Refuse,
        "stencil boundary query within 9,900 s of fractional SpeedBound record must refuse"
    );
    assert!(
        verdict.influencing_defects.iter().any(|defect| matches!(
            defect,
            ContinuityDefect::SpeedBound { sat, to_j2000_s, .. }
                if *sat == g01 && *to_j2000_s == epochs[40]
        )),
        "expected SpeedBound ending at {} in influencing defects, got {:?}",
        epochs[40],
        verdict.influencing_defects
    );
}

/// Sub-second cadence (`0.5 s`, sharing whole seconds) and non-dyadic
/// fractional epochs (`59.12345678 s`) must remain distinct in
/// `check_continuity` and align bit for bit with `MergeContinuityReport` and
/// `InterpolationNodes`.
#[test]
fn sub_second_cadence_and_non_dyadic_fractional_epochs_align_continuity_and_merge() {
    let build_subsecond_sp3 =
        |count: usize, step_s: f64, base_sec: f64, spike_idx: Option<usize>| {
            let mut text = format!(
                "#cP2020  6 25  0  0 {:11.8}     {count:3} ORBIT IGS14 FIT  TST\n\
             ## 2111 {:15.8} {:14.8} 59025 {:15.13}\n\
             +    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0\n\
             ++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0\n\
             %c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n\
             %c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n\
             %f  1.2500000  1.025000000  0.00000000000  0.000000000000000\n\
             %f  0.0000000  0.000000000  0.00000000000  0.000000000000000\n\
             %i    0    0    0    0      0      0      0      0         0\n\
             %i    0    0    0    0      0      0      0      0         0\n\
             /* SYNTHETIC SUB-SECOND SP3 FIXTURE\n",
                base_sec,
                345_600.0 + base_sec,
                step_s,
                base_sec / DAY_S
            );
            for index in 0..count {
                let t = base_sec + index as f64 * step_s;
                let whole_min = (t / 60.0).floor() as usize;
                let sec = t - whole_min as f64 * 60.0;
                let angle = t * core::f64::consts::TAU / 43_200.0;
                let spike_km = if spike_idx == Some(index) { 10.0 } else { 0.0 };
                let x = 26_560.0 * libm::cos(angle) + spike_km;
                let y = 26_560.0 * libm::sin(angle) * 0.6;
                let z = 26_560.0 * libm::sin(angle) * 0.8;
                text.push_str(&format!(
                    "*  2020  6 25 {:2}{:3} {:11.8}\nPG01{x:14.6}{y:14.6}{z:14.6}{:14.6}\n",
                    whole_min / 60,
                    whole_min % 60,
                    sec,
                    11.0
                ));
            }
            text.push_str("EOF\n");
            Sp3::parse(text.as_bytes()).expect("parse synthetic fractional SP3")
        };

    let cont_opts = ContinuityOptions::for_orbit_class(OrbitClass::MeoGnss);

    // 1. Clean 0.5 s cadence product attests with zero false DuplicateEpoch defects.
    let clean_half_s = build_subsecond_sp3(30, 0.5, 0.0, None);
    let clean_report = check_continuity(&clean_half_s.precise_ephemeris_samples(), &cont_opts)
        .expect("valid options");
    assert!(
        clean_report.attested(),
        "0.5 s cadence must not collapse into DuplicateEpoch: {:?}",
        clean_report.defects
    );

    // 2. Spiked 0.5 s cadence product and spiked non-dyadic 59.12345678 s product
    //    both refuse at the exact epoch in MergeContinuityReport.
    for (step_s, base_sec, spike_idx) in [(0.5, 0.0, 15usize), (300.0, 59.12345678, 15usize)] {
        let spiked = build_subsecond_sp3(30, step_s, base_sec, Some(spike_idx));
        let mut merge_opts = precedence_options();
        merge_opts.verify_continuity = Some(cont_opts.clone());
        let (combined, report) =
            merge(std::slice::from_ref(&spiked), &merge_opts).expect("combine fractional product");
        let epochs = combined.epochs_j2000_seconds();
        let target_epoch = epochs[spike_idx];
        let merge_cont = report.continuity.as_ref().expect("continuity requested");
        let window = EpochWindow::new(target_epoch, target_epoch).expect("target point window");
        assert_eq!(
            merge_cont.verdict_for_window(window).decision,
            WindowContinuityDecision::Refuse,
            "step_s={step_s}, base_sec={base_sec} must refuse at spiked epoch {target_epoch}"
        );
        assert!(
            merge_cont.violations_influencing(window).iter().any(|v| {
                v.cells
                    .iter()
                    .any(|c| c.epoch_j2000_s.to_bits() == target_epoch.to_bits() && c.selection.is_some())
            }),
            "cell epoch and merge selection must align bit for bit for step_s={step_s}, base_sec={base_sec}"
        );
    }
}
