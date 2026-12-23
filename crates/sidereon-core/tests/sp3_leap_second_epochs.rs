//! `:60` epochs of UTC and GLONASS products in the merge, the clock datum
//! functions, coverage, exact validation, the continuity check and the writer.
//!
//! The products are synthetic: one-second epochs around the leap second at the
//! end of 2016, three GPS satellites on circular paths that are functions of
//! elapsed time, so the `:60` record lies one second along the path from `:59`
//! and from `:00`.

use sidereon_core::astro::time::{Instant, TimeScale};
use sidereon_core::data::ProductDate;
use sidereon_core::ephemeris::{
    align_clock_reference, check_continuity, clock_reference_offset, merge, parse_exact_sp3,
    ContinuityDefect, ContinuityOptions, ExactSp3Coverage, ExactSp3Request,
    ExactSp3ValidationError, MergeCombine, MergeOptions, OrbitClass, Sp3,
    Sp3FrameReconciliationOptions,
};
use sidereon_core::{GnssSatelliteId, GnssSystem};

const SYSTEMS: [&str; 2] = ["UTC", "GLO"];

/// Label of the epoch `second` elapsed seconds after the `:59` before the leap
/// second: 0 is `:59`, 1 is `:60`, 2 is `:00`.
fn label(system: &str, second: i64) -> String {
    let (date, next, hour) = match system {
        "UTC" => ("2016 12 31", "2017  1  1", 23),
        "GLO" => ("2017  1  1", "2017  1  1", 2),
        other => panic!("{other}"),
    };
    if second <= 1 {
        let of_hour = 3599 + second;
        let (hour, minute, second) = if of_hour >= 3600 {
            (hour, 59, 60)
        } else {
            (
                hour + of_hour.div_euclid(3600),
                of_hour.rem_euclid(3600) / 60,
                of_hour.rem_euclid(60),
            )
        };
        format!("{date} {hour:2} {minute:2} {second:2}.00000000")
    } else {
        let after = second - 2;
        format!(
            "{next} {:2} {:2} {:2}.00000000",
            (hour + 1) % 24,
            after / 60,
            after % 60
        )
    }
}

fn sat(prn: u8) -> GnssSatelliteId {
    GnssSatelliteId::new(GnssSystem::Gps, prn).unwrap()
}

fn position_km(prn: u8, second: i64) -> [f64; 3] {
    let angle = f64::from(prn) + second as f64 * 1.0e-4;
    [
        26_560.0 * libm::cos(angle),
        26_560.0 * libm::sin(angle),
        1_000.0,
    ]
}

/// A product with epochs at `seconds` of [`label`]. `shift_m` moves the X
/// coordinate and `clock_us` is the clock of each satellite, by second.
fn product(
    system: &str,
    interval_s: f64,
    seconds: &[i64],
    shift_m: impl Fn(i64) -> f64,
    clock_us: impl Fn(i64) -> f64,
) -> Sp3 {
    Sp3::parse(text(system, interval_s, seconds, shift_m, clock_us).as_bytes()).unwrap()
}

fn text(
    system: &str,
    interval_s: f64,
    seconds: &[i64],
    shift_m: impl Fn(i64) -> f64,
    clock_us: impl Fn(i64) -> f64,
) -> String {
    let mut text = format!(
        "#cP{}  {:6} ORBIT IGS14 FIT  TST\n\
         ## 1929 {:14.8} {interval_s:14.8} 57753 {:.13}\n\
         +    3   G01G02G03  0  0  0  0  0  0  0  0  0  0  0  0  0  0\n",
        label(system, seconds[0]),
        seconds.len(),
        601_200.0,
        82_800.0 / 86_400.0
    );
    for _ in 0..4 {
        text.push_str("+          0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0\n");
    }
    for _ in 0..5 {
        text.push_str("++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0\n");
    }
    text.push_str(&format!(
        "%c G  cc {system} ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n\
         %c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n\
         %f  1.2500000  1.025000000  0.00000000000  0.000000000000000\n\
         %f  0.0000000  0.000000000  0.00000000000  0.000000000000000\n\
         %i    0    0    0    0      0      0      0      0         0\n\
         %i    0    0    0    0      0      0      0      0         0\n\
         /*\n/*\n/*\n/*\n"
    ));
    for &second in seconds {
        text.push_str(&format!("*  {}\n", label(system, second)));
        for prn in 1..=3 {
            let [x, y, z] = position_km(prn, second);
            text.push_str(&format!(
                "PG{prn:02}{:14.6}{y:14.6}{z:14.6}{:14.6}\n",
                x + shift_m(second) / 1000.0,
                clock_us(second)
            ));
        }
    }
    text.push_str("EOF\n");
    text
}

fn plain(system: &str, seconds: &[i64]) -> Sp3 {
    product(system, 1.0, seconds, |_| 0.0, |second| second as f64)
}

fn epoch_lines(product: &Sp3) -> Vec<String> {
    product
        .to_sp3_string()
        .unwrap()
        .lines()
        .filter_map(|line| line.strip_prefix("*  ").map(str::to_owned))
        .collect()
}

fn labels(system: &str, seconds: &[i64]) -> Vec<String> {
    seconds
        .iter()
        .map(|&second| label(system, second))
        .collect()
}

fn mean() -> MergeOptions {
    let mut options = MergeOptions::default();
    options.min_agree = 1;
    options.combine = MergeCombine::Mean;
    options
}

#[test]
fn merge_keeps_the_inserted_second_between_its_neighbours() {
    for system in SYSTEMS {
        let seconds = [-1, 0, 1, 2, 3];
        let input = plain(system, &seconds);
        let (combined, report) = merge(&[input.clone(), input.clone()], &mean()).unwrap();
        assert_eq!(combined.epochs, input.epochs);
        assert_eq!(combined.header.epoch_interval_s, 1.0);
        assert!(report.dropped_input_epochs.is_empty());
        assert_eq!(epoch_lines(&combined), labels(system, &seconds));
        for index in 0..seconds.len() {
            assert_eq!(
                combined.states_at(index).unwrap()[&sat(1)].position,
                input.states_at(index).unwrap()[&sat(1)].position
            );
        }
        let reread = Sp3::parse(combined.to_sp3_string().unwrap().as_bytes()).unwrap();
        assert_eq!(reread.epochs, combined.epochs);
        assert_eq!(
            reread.epochs_j2000_seconds(),
            combined.epochs_j2000_seconds()
        );

        let grid = combined.satellite_coverage().grid;
        assert_eq!(grid.interval_s, Some(1.0));
        assert!(grid.agrees_with_header);
        assert!(grid.out_of_order.is_empty());
        assert!(combined.satellite_coverage().satellites[0]
            .positions
            .is_complete());
    }
}

#[test]
fn merge_does_not_combine_the_inserted_second_with_the_one_before_it() {
    for system in SYSTEMS {
        let first = product(system, 1.0, &[-2, -1, 0], |_| 0.0, |_| 1.0);
        let second = product(system, 1.0, &[-2, -1, 1], |_| 0.01, |_| 1.0);
        let (combined, _) = merge(&[first.clone(), second.clone()], &mean()).unwrap();
        assert_eq!(epoch_lines(&combined), labels(system, &[-2, -1, 0, 1]));
        assert_eq!(
            combined.states_at(2).unwrap()[&sat(2)].position,
            first.states_at(2).unwrap()[&sat(2)].position
        );
        assert_eq!(
            combined.states_at(3).unwrap()[&sat(2)].position,
            second.states_at(2).unwrap()[&sat(2)].position
        );
    }
}

#[test]
fn a_target_grid_is_counted_on_the_labels() {
    for system in SYSTEMS {
        let combined_at = |inputs: &[Sp3], target_s: f64| {
            let mut options = mean();
            options.combine = MergeCombine::Precedence;
            options.target_epoch_interval_s = Some(target_s);
            let (combined, report) = merge(inputs, &options).unwrap();
            assert_eq!(combined.header.epoch_interval_s, target_s);
            // The written product lies on the grid it states, and merges again.
            let reread = Sp3::parse(combined.to_sp3_string().unwrap().as_bytes()).unwrap();
            assert_eq!(epoch_lines(&reread), epoch_lines(&combined));
            assert!(reread.satellite_coverage().grid.agrees_with_header);
            let (again, _) = merge(&[reread], &options).unwrap();
            assert_eq!(epoch_lines(&again), epoch_lines(&combined));
            (combined, report)
        };

        // 23:59:10 to 00:02:10 with every second: :10, :40, :10, ...
        let seconds: Vec<i64> = (-49..=132).collect();
        let fine = plain(system, &seconds);
        let (combined, report) = combined_at(std::slice::from_ref(&fine), 30.0);
        let expected = [-49, -19, 12, 42, 72, 102, 132];
        assert_eq!(epoch_lines(&combined), labels(system, &expected));
        assert_eq!(
            report.dropped_input_epochs.len(),
            seconds.len() - expected.len()
        );

        // The `:60` epoch is on a grid whose step divides one second only.
        let (combined, _) = combined_at(std::slice::from_ref(&fine), 1.0);
        assert_eq!(epoch_lines(&combined), labels(system, &seconds));
        let short = plain(system, &[-1, 0, 1, 2, 3, 4]);
        let (combined, report) = combined_at(&[short], 2.0);
        assert_eq!(epoch_lines(&combined), labels(system, &[-1, 2, 4]));
        assert!(report
            .dropped_input_epochs
            .iter()
            .any(|dropped| dropped.epoch_index == 2));

        // A 30 s product keeps every epoch beside one with every second.
        let coarse_seconds = [-59, -29, 2, 32, 62, 92, 122];
        let coarse = product(system, 30.0, &coarse_seconds, |_| 0.0, |_| 1.0);
        let every: Vec<i64> = (-59..=122).collect();
        let (combined, report) = combined_at(&[coarse, plain(system, &every)], 30.0);
        assert_eq!(epoch_lines(&combined), labels(system, &coarse_seconds));
        assert!(report
            .dropped_input_epochs
            .iter()
            .all(|dropped| dropped.source == 1));

        // From a `:60` start the grid is counted from the `:00` after it.
        let (combined, _) = combined_at(&[plain(system, &(1..=62).collect::<Vec<_>>())], 30.0);
        assert_eq!(epoch_lines(&combined), labels(system, &[2, 32, 62]));
        let mut options = mean();
        options.target_epoch_interval_s = Some(30.0);
        assert!(merge(&[plain(system, &[1])], &options).is_err());
    }
}

#[test]
fn an_input_that_skips_the_leap_second_joins_one_that_has_it() {
    for system in SYSTEMS {
        // 30 s apart by their labels: 23:59:00, 23:59:30, 00:00:00, 00:00:30.
        let coarse_seconds = [-59, -29, 2, 32];
        let coarse = product(system, 30.0, &coarse_seconds, |_| 0.0, |_| 1.0);
        assert_eq!(coarse.satellite_coverage().grid.interval_s, Some(30.0));
        let (alone, _) = merge(&[coarse.clone(), coarse.clone()], &mean()).unwrap();
        assert_eq!(alone.header.epoch_interval_s, 30.0);
        assert_eq!(alone.epochs, coarse.epochs);

        let fine_seconds: Vec<i64> = (-3..=4).collect();
        let (combined, report) = merge(&[coarse, plain(system, &fine_seconds)], &mean()).unwrap();
        assert!(report.dropped_input_epochs.is_empty());
        assert_eq!(combined.header.epoch_interval_s, 1.0);
        let union: Vec<i64> = [-59, -29].into_iter().chain(-3..=4).chain([32]).collect();
        assert_eq!(epoch_lines(&combined), labels(system, &union));
    }
}

#[test]
fn clock_offsets_match_equal_labels_only() {
    for system in SYSTEMS {
        let reference = product(system, 1.0, &[-1, 0], |_| 0.0, |_| 1.0);
        let other = product(system, 1.0, &[-1, 1], |_| 0.0, |_| 3.0);
        let offsets = clock_reference_offset(&reference, &other, 1);
        assert_eq!(offsets.len(), 1);
        assert_eq!(offsets[0].epoch, reference.epochs[0]);
        let aligned = align_clock_reference(&reference, &other, 1);
        assert_eq!(aligned.states_at(0).unwrap()[&sat(1)].clock_s, Some(1.0e-6));
        assert_eq!(aligned.states_at(1).unwrap()[&sat(1)].clock_s, Some(3.0e-6));

        let whole = |clock_us: f64| product(system, 1.0, &[0, 1, 2], |_| 0.0, move |_| clock_us);
        let offsets = clock_reference_offset(&whole(1.0), &whole(3.0), 1);
        assert_eq!(
            offsets
                .iter()
                .map(|offset| offset.epoch)
                .collect::<Vec<_>>(),
            whole(1.0).epochs
        );
    }
}

#[test]
fn exact_validation_counts_the_inserted_second_in_the_span() {
    for system in SYSTEMS {
        let (date, start) = match system {
            "UTC" => (
                ProductDate {
                    year: 2016,
                    month: 12,
                    day: 31,
                },
                "2300",
            ),
            _ => (
                ProductDate {
                    year: 2017,
                    month: 1,
                    day: 1,
                },
                "0200",
            ),
        };
        let request = ExactSp3Request::new(date, Some(start), "01H", "01S").unwrap();
        let first = -3599;
        let read = |seconds: Vec<i64>| {
            let mut file = text(system, 1.0, &seconds, |_| 0.0, |_| 1.0);
            if system == "GLO" {
                file = file
                    .replace("## 1929 601200.00000000", "## 1930   7200.00000000")
                    .replace(
                        &format!("57753 {:.13}", 82_800.0 / 86_400.0),
                        &format!("57754 {:.13}", 7_200.0 / 86_400.0),
                    );
            }
            parse_exact_sp3(file.as_bytes(), &request).map(|(_, coverage)| coverage)
        };
        assert_eq!(
            read((first..=1).collect()),
            Ok(ExactSp3Coverage::HalfOpen),
            "{system}"
        );
        assert_eq!(read((first..=2).collect()), Ok(ExactSp3Coverage::Inclusive));
        assert!(matches!(
            read((first..=3).collect()),
            Err(ExactSp3ValidationError::SpanMismatch {
                parsed: 3603,
                half_open: 3601,
                inclusive: 3602
            })
        ));
        // A product without the `:60` epoch keeps the span between the labels.
        assert_eq!(
            read((first..=2).filter(|&second| second != 1).collect()),
            Ok(ExactSp3Coverage::Inclusive)
        );
    }
}

#[test]
fn continuity_measures_the_inserted_second() {
    let options = ContinuityOptions::for_orbit_class(OrbitClass::MeoGnss);
    for system in SYSTEMS {
        let seconds: Vec<i64> = (-20..=20).collect();
        let clean = plain(system, &seconds);
        let report = check_continuity(&clean.precise_ephemeris_samples(), &options).unwrap();
        assert!(report.defects.is_empty(), "{system}: {:?}", report.defects);
        assert_eq!(report.pairs_checked, 3 * 40);
        assert_eq!(report.residuals_checked, 3 * 39);

        // 30 m at the `:60` record alone.
        let shifted = product(
            system,
            1.0,
            &seconds,
            |second| if second == 1 { 30.0 } else { 0.0 },
            |_| 1.0,
        );
        let report = check_continuity(&shifted.precise_ephemeris_samples(), &options).unwrap();
        let stated = clean.epochs_j2000_seconds()[21];
        assert!(report.defects.iter().any(|defect| matches!(
            defect,
            ContinuityDefect::HoldOutResidual { epoch_j2000_s, residual_m, .. }
                if *epoch_j2000_s == stated && (residual_m - 30.0).abs() < 0.01
        )));
    }
}

#[test]
fn continuity_counts_a_leap_second_no_epoch_states() {
    let options = ContinuityOptions::for_orbit_class(OrbitClass::MeoGnss);
    for system in SYSTEMS {
        // Labels 30 s apart, `:30` and `:00`, on both sides of the leap second.
        let seconds: Vec<i64> = (-20..0)
            .map(|index| 1 + 30 * index)
            .chain((0..20).map(|index| 2 + 30 * index))
            .collect();
        let input = product(system, 30.0, &seconds, |_| 0.0, |_| 1.0);
        let report = check_continuity(&input.precise_ephemeris_samples(), &options).unwrap();
        assert!(report.attested(), "{system}: {:?}", report.defects);
        assert_eq!(report.residuals_checked, 3 * 38);

        let mut verified = mean();
        verified.verify_continuity = Some(options.clone());
        let (_, combined) = merge(&[input], &verified).unwrap();
        assert_eq!(combined.continuity.unwrap().report, report);

        // A finding after the leap second has the epoch of its record.
        let shifted = product(
            system,
            30.0,
            &seconds,
            |second| if second == 32 { 30.0 } else { 0.0 },
            |_| 1.0,
        );
        let report = check_continuity(&shifted.precise_ephemeris_samples(), &options).unwrap();
        let stated = shifted.epochs_j2000_seconds()[21];
        assert!(report.defects.iter().any(|defect| matches!(
            defect,
            ContinuityDefect::HoldOutResidual { epoch_j2000_s, residual_m, .. }
                if *epoch_j2000_s == stated && (residual_m - 30.0).abs() < 0.01
        )));
    }
}

#[test]
fn a_finding_at_the_inserted_second_names_the_input_it_came_from() {
    for system in SYSTEMS {
        let without: Vec<i64> = (-20..=20).filter(|&second| second != 1).collect();
        let good = plain(system, &without);
        let shifted = product(system, 1.0, &[0, 1], |_| 30.0, |_| 1.0);
        let mut options = mean();
        options.combine = MergeCombine::Precedence;
        options.verify_continuity = Some(ContinuityOptions::for_orbit_class(OrbitClass::MeoGnss));
        let (combined, report) = merge(&[good, shifted], &options).unwrap();
        assert_eq!(combined.epoch_count(), 41);
        let continuity = report.continuity.unwrap();
        let held_out = continuity
            .violations
            .iter()
            .find(|violation| {
                matches!(violation.defect, ContinuityDefect::HoldOutResidual { residual_m, .. }
                    if (residual_m - 30.0).abs() < 0.01)
            })
            .unwrap();
        assert_eq!(held_out.to_sources, vec![1], "{system}");
        assert_eq!(held_out.from_sources, vec![0], "{system}");
        assert_eq!(held_out.sources, vec![0, 1]);
        assert!(held_out.crosses_contributors);
    }
}

#[test]
fn a_product_that_starts_at_the_inserted_second_states_it_in_line_1() {
    for (system, line_2) in [
        (
            "UTC",
            "## 1930      0.00000000     1.00000000 57754 0.0000000000000",
        ),
        (
            "GLO",
            "## 1930  10800.00000000     1.00000000 57754 0.1250000000000",
        ),
    ] {
        let input = plain(system, &[1, 2, 3]);
        let (combined, _) = merge(&[input], &mean()).unwrap();
        let written = combined.to_sp3_string().unwrap();
        let mut lines = written.lines();
        assert!(lines
            .next()
            .unwrap()
            .starts_with(&format!("#cP{}", label(system, 1))));
        assert_eq!(lines.next().unwrap(), line_2);

        // Two inputs that disagree: no cell is accepted and no epoch written.
        let inputs = [
            product(system, 1.0, &[1], |_| 0.0, |_| 999_999.999_999),
            product(system, 1.0, &[1], |_| 500.0, |_| 999_999.999_999),
        ];
        let mut options = mean();
        options.min_agree = 2;
        let (empty, _) = merge(&inputs, &options).unwrap();
        assert_eq!(empty.epoch_count(), 0);
        let written = empty.to_sp3_string().unwrap();
        assert!(written.starts_with(&format!("#cP{}", label(system, 1))));
        let reread = Sp3::parse(written.as_bytes()).unwrap();
        assert_eq!(reread.to_sp3_string().unwrap(), written);
    }
}

#[test]
fn a_label_from_calendar_fields_is_the_same_epoch() {
    for (system, scale) in [("UTC", TimeScale::Utc), ("GLO", TimeScale::Glonasst)] {
        let input = plain(system, &[0, 1, 2]);
        let mut assigned = input.clone();
        let (year, month, day, hour) = match system {
            "UTC" => (2016, 12, 31, 23),
            _ => (2017, 1, 1, 2),
        };
        assigned.epochs[1] =
            Instant::from_calendar(scale, year, month, day, hour, 59, 60.0).unwrap();
        assert_ne!(assigned.epochs[1], input.epochs[1]);
        assert_eq!(
            assigned.to_sp3_string().unwrap(),
            input.to_sp3_string().unwrap()
        );
        assert!(assigned.satellite_coverage().grid.out_of_order.is_empty());
        assert_eq!(clock_reference_offset(&input, &assigned, 1).len(), 3);

        // The continuity check places both forms at the same time.
        let options = ContinuityOptions::for_orbit_class(OrbitClass::MeoGnss);
        let long = plain(system, &(-20..=20).collect::<Vec<_>>());
        let mut samples = long.precise_ephemeris_samples();
        let report = check_continuity(&samples, &options).unwrap();
        assert_eq!(report.defects, []);
        for sample in &mut samples {
            if sample.epoch == input.epochs[1] {
                sample.epoch = assigned.epochs[1];
            }
        }
        assert_ne!(samples, long.precise_ephemeris_samples());
        assert_eq!(check_continuity(&samples, &options), Ok(report));
    }
}

#[test]
fn a_label_from_calendar_fields_is_written_to_the_tick() {
    for (system, scale) in [("UTC", TimeScale::Utc), ("GLO", TimeScale::Glonasst)] {
        let mut product = plain(system, &[1]);
        let line = epoch_lines(&product).remove(0);
        let (year, month, day, hour) = match system {
            "UTC" => (2016, 12, 31, 23),
            _ => (2017, 1, 1, 2),
        };
        let at = |second: f64| {
            Instant::from_calendar(scale, year, month, day, hour, 59, second).unwrap()
        };
        // Ticks of the epoch line, 10 ns, over the inserted second.
        for tick in (0..100_000_000_u32)
            .step_by(1_234_567)
            .chain([1, 99_999_999])
        {
            let seconds = format!("60.{tick:08}");
            product.epochs[0] = at(seconds.parse().unwrap());
            assert_eq!(
                epoch_lines(&product),
                [line.replace("60.00000000", &seconds)]
            );
        }
        // Between two ticks no epoch line states the time.
        for second in [60.000_000_005, 60.123_456_785, 60.0_f64.next_up()] {
            product.epochs[0] = at(second);
            assert!(product.to_sp3_string().is_err(), "{system} {second}");
        }
    }
}

#[test]
fn a_frame_change_takes_the_inserted_second_at_the_start_of_the_next_year() {
    for (system, scale) in [("UTC", TimeScale::Utc), ("GLO", TimeScale::Glonasst)] {
        let year_of = |input: Sp3| {
            let target = Sp3::parse(
                input
                    .to_sp3_string()
                    .unwrap()
                    .replacen("IGS14", "IGS20", 1)
                    .as_bytes(),
            )
            .unwrap();
            let mut options = mean();
            options.frame_reconciliation = Sp3FrameReconciliationOptions::helmert();
            let (combined, report) = merge(&[target, input], &options).unwrap();
            let [change] = report.frame_reconciliations.as_slice() else {
                panic!("{:?}", report.frame_reconciliations);
            };
            let [first, last] = change.epoch_year_span.unwrap();
            assert_eq!(first, last);
            (first, combined)
        };
        let (before, _) = year_of(plain(system, &[0]));
        let (label, combined) = year_of(plain(system, &[1]));
        let (after, _) = year_of(plain(system, &[2]));
        // The civil clock gives the label the count of the second after it.
        assert_eq!(label, after, "{system}");
        assert!(before < label, "{system}");
        if scale == TimeScale::Utc {
            assert_eq!(label, 2017.0);
        }
        assert_eq!(epoch_lines(&combined), labels(system, &[1]));

        // The form of the calendar functions is the same time.
        let mut assigned = plain(system, &[1]);
        let (year, month, day, hour) = match system {
            "UTC" => (2016, 12, 31, 23),
            _ => (2017, 1, 1, 2),
        };
        assigned.epochs[0] =
            Instant::from_calendar(scale, year, month, day, hour, 59, 60.0).unwrap();
        assert_eq!(year_of(assigned).0, label);
    }
}
