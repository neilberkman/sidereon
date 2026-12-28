#![cfg(sidereon_repo_tests)]
//! Version 2.00 RINEX clock files with two samplings and with text past the columns of
//! their records. The files are made up (`fixtures/clk/PROVENANCE.md`).

use sidereon_core::rinex::clock::{civil_to_gps_seconds, RinexClock, RinexClockNotice};

fn fixture_text(name: &str) -> String {
    let path = format!("{}/tests/fixtures/clk/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("read {path}: {error}"))
}

/// Version 2.00 clock files read with the strict reader, and every satellite clock
/// series steps at the sampling of its file, 300 s and 30 s.
#[test]
fn version_200_clock_files_step_at_their_sampling() {
    for (name, (year, month, day), step_s) in [
        ("made_up_v200_300s.clk", (2014, 1, 1), 300.0),
        ("made_up_v200_30s.clk", (2017, 8, 13), 30.0),
    ] {
        let clock = RinexClock::parse(&fixture_text(name))
            .unwrap_or_else(|error| panic!("{name}: {error:?}"));
        assert!(
            clock.diagnostics().is_empty(),
            "{name}: {:?}",
            clock.diagnostics()
        );
        // Some published files flag satellite records with a letter in column 83, past
        // the 80 columns of a version 2.00 record: here C12 at 00:05 and 00:10.
        let trailing: Vec<&RinexClockNotice> = clock
            .notices()
            .iter()
            .filter(|notice| matches!(notice, RinexClockNotice::TrailingTextRecords { .. }))
            .collect();
        if name == "made_up_v200_300s.clk" {
            assert_eq!(
                trailing,
                [&RinexClockNotice::TrailingTextRecords {
                    records: 2,
                    first_line: 183,
                }],
                "{name}"
            );
            let c12 = &clock.series()["C12"];
            assert_eq!(c12.len(), 3, "{name}");
            assert_eq!(c12[1].bias_s.to_bits(), (-0.703452088062E-03_f64).to_bits());

            let (record_index, flagged) = clock
                .records()
                .enumerate()
                .find(|(_, record)| record.satellite() == Some("C12") && record.line() == Some(183))
                .expect("first flagged C12 record");
            let original = fixture_text(name);
            let original_line = original.lines().nth(182).expect("source line 183");
            let suffix = original_line.get(80..).expect("ASCII suffix");
            assert!(suffix.contains('E'), "{suffix:?}");
            assert_eq!(flagged.declared_count(), 2);
            let mut edited = clock.clone();
            let mut values = flagged.values().to_vec();
            values[0] += 1.0e-9;
            edited
                .set_record_values(record_index, values)
                .expect("edit flagged clock record");
            let written = edited.to_rinex_string().expect("write edited clock");
            let written_line = written.lines().nth(182).expect("written line 183");
            assert_ne!(&written_line[..80], &original_line[..80]);
            assert_eq!(&written_line[80..], suffix);
            let reparsed = RinexClock::parse(&written).expect("read edited clock");
            assert!(reparsed.notices().iter().any(|notice| matches!(
                notice,
                RinexClockNotice::TrailingTextRecords {
                    records: 2,
                    first_line: 183
                }
            )));

            let mut one_value_edit = clock.clone();
            one_value_edit
                .set_record_values(record_index, vec![flagged.values()[0] + 2.0e-9])
                .expect("reduce flagged clock record to one value");
            let one_value_text = one_value_edit
                .to_rinex_string()
                .expect("write one-value clock record");
            let one_value_line = one_value_text.lines().nth(182).expect("written line 183");
            assert_eq!(&one_value_line[79..], &original_line[79..]);
            let one_value_reparsed =
                RinexClock::parse(&one_value_text).expect("read one-value clock record");
            assert!(one_value_reparsed.notices().iter().any(|notice| matches!(
                notice,
                RinexClockNotice::TrailingTextRecords {
                    records: 2,
                    first_line: 183
                }
            )));
        } else {
            assert!(trailing.is_empty(), "{name}: {trailing:?}");
        }
        let midnight = civil_to_gps_seconds(year, month, day, 0, 0, 0.0).expect("midnight");
        let rows = clock.series_rows();
        assert!(rows.len() >= 60, "{name}: {} satellites", rows.len());
        let mut epochs = std::collections::BTreeSet::new();
        for (satellite, points) in &rows {
            assert!(!points.is_empty(), "{name} {satellite}");
            for pair in points.windows(2) {
                assert_eq!(pair[1].0 - pair[0].0, step_s, "{name} {satellite}");
            }
            for (t, _) in points {
                epochs.insert((t - midnight).to_bits());
            }
        }
        let expected: std::collections::BTreeSet<u64> = [0.0, step_s, 2.0 * step_s]
            .into_iter()
            .map(f64::to_bits)
            .collect();
        assert_eq!(epochs, expected, "{name}");
    }
}
