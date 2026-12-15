//! Scoreboard validation tests.
//!
//! Provenance: fixture layout follows the public SP3-c examples already carried
//! in this repository. The synthetic arc is generated from the public two-body
//! propagator and public frame transform APIs to validate the complete harness
//! path without network access.

use serde_json::Value;
use sidereon_core::astro::frames::EarthOrientation;
use sidereon_core::astro::math::least_squares::SolveOptions;
use sidereon_core::astro::propagator::{
    ForceModelKind, IntegratorKind, IntegratorOptions, StatePropagator,
};
use sidereon_core::astro::state::CartesianState;
use sidereon_core::astro::time::civil::j2000_seconds_from_split;
use sidereon_core::astro::time::civil::{
    civil_from_j2000_seconds, j2000_seconds, split_julian_date,
    split_julian_date_from_j2000_seconds, MJD_JD_OFFSET,
};
use sidereon_core::astro::time::gnss::{seconds_of_week_from_calendar, week_from_calendar};
use sidereon_core::astro::time::model::{Instant, JulianDateSplit, TimeScale};
use sidereon_core::data::{AnalysisCenter, ProductDate, ProductDateTime, ProductType};
use sidereon_core::ephemeris::{
    fit_precise_ephemeris_sample_orbit, fit_precise_ephemeris_state_sample_orbit,
    ExactSp3ValidationError, OrbitFitOptions, OrbitResidualStats,
    OrientedPreciseEphemerisStateSample, Sp3,
};
use sidereon_core::{
    EarthOrientationProvider, GnssSatelliteId, GnssSystem, TdbEarthOrientationProvider,
};
use sidereon_scoreboard::{
    parse_product_date, publication_status, resolve_latest_available_rapid_sp3, run_with_fetcher,
    score_sp3_bytes, FetchOutcome, HttpsFetcher, ListingFetcher, ListingOutcome, ProductCandidate,
    ProductFetcher, PublicationStatusOutcome, SatelliteFitReport, ScoreOptions, ScoreboardError,
    ScoreboardReport, ScoreboardStatus,
};
use std::collections::BTreeMap;

const SP3_POSITION_3D_QUANTIZATION_BOUND_M: f64 = 8.660_254_037_844_386e-4;

fn date(year: i32, month: u8, day: u8) -> ProductDate {
    ProductDate::new(year, month, day).expect("valid date")
}

#[test]
fn fixture_schema_is_exact_and_counts_add_up() {
    let bytes = include_bytes!("fixtures/minimal_sp3.sp3");
    let report = score_sp3_bytes(
        bytes,
        "fixture.sp3",
        date(2020, 6, 24),
        &ScoreOptions::default(),
    )
    .expect("fixture scores");
    let value = serde_json::to_value(&report).expect("report JSON");
    assert_keys(
        &value,
        &[
            "attempted_candidates",
            "date_utc",
            "notes",
            "per_constellation",
            "per_sat",
            "product",
            "sidereon_version",
            "status",
        ],
    );
    assert_eq!(value["status"], "scored");
    assert_keys(
        &value["product"],
        &["agency", "name", "parser_skipped_records"],
    );
    assert_keys(&value["per_sat"], &["bottom", "skipped", "top"]);
    let gps = &value["per_constellation"]["GPS"];
    assert_keys(
        gps,
        &[
            "fit_count",
            "median_rms_3d_m",
            "sat_count",
            "skipped",
            "worst_rms_3d_m",
        ],
    );
    let sat_count = gps["sat_count"].as_u64().unwrap();
    let fit_count = gps["fit_count"].as_u64().unwrap();
    let skipped = gps["skipped"].as_u64().unwrap();
    assert_eq!(fit_count + skipped, sat_count);
    assert_eq!(report.per_sat.skipped.len(), 1);
    assert_eq!(
        report
            .product
            .as_ref()
            .expect("scored report has product")
            .parser_skipped_records,
        0
    );
    let skipped = serde_json::to_value(&report.per_sat.skipped[0]).expect("skip row JSON");
    assert_keys(&skipped, &["constellation", "reason", "satellite"]);
}

#[test]
fn parser_skipped_records_are_visible() {
    // `L09` is an SP3-d Low-Earth Orbiter token: legal SP3, but no GNSS
    // constellation, so the parser skips and counts its declaration. (An
    // extended GLONASS slot such as `R28` is an ordinary satellite now and is
    // read, not skipped.)
    let bytes = include_str!("fixtures/minimal_sp3.sp3")
        .replace("+    1   G01  0", "+    2   G01L09  0")
        .into_bytes();
    let report = score_sp3_bytes(
        &bytes,
        "fixture-with-unsupported.sp3",
        date(2020, 6, 24),
        &ScoreOptions::default(),
    )
    .expect("fixture scores");

    assert_eq!(
        report
            .product
            .as_ref()
            .expect("scored report has product")
            .parser_skipped_records,
        1
    );
    assert!(report
        .notes
        .iter()
        .any(|note| note.contains("product.parser_skipped_records")));
}

#[test]
fn mocked_fetch_resolves_without_network() {
    struct MockFetcher;

    impl ProductFetcher for MockFetcher {
        fn fetch(
            &self,
            candidate: &ProductCandidate,
        ) -> Result<FetchOutcome, sidereon_scoreboard::ScoreboardError> {
            if candidate.name.contains("20261950000") {
                Ok(FetchOutcome::Available(exact_candidate_sp3(candidate)))
            } else {
                Ok(FetchOutcome::NotPosted { http_status: None })
            }
        }
    }

    let resolution = resolve_latest_available_rapid_sp3(date(2026, 7, 15), 1, &MockFetcher)
        .expect("previous day resolves");
    let resolved = resolution.resolved.expect("resolved product");
    assert!(resolved.candidate.name.contains("20261950000"));
    assert_eq!(resolved.bytes, exact_candidate_sp3(&resolved.candidate));
    assert!(resolution
        .attempted
        .iter()
        .any(|candidate| candidate.name == "IGS0OPSRAP_20261950000_01D_15M_ORB.SP3"));
}

#[test]
fn pretransition_candidate_dates_are_rejected_before_fetch() {
    struct MustNotFetch;

    impl ProductFetcher for MustNotFetch {
        fn fetch(&self, _candidate: &ProductCandidate) -> Result<FetchOutcome, ScoreboardError> {
            panic!("unsupported historical candidate must not be emitted")
        }
    }

    let error = resolve_latest_available_rapid_sp3(date(2020, 6, 25), 1, &MustNotFetch)
        .expect_err("historical rapid/ultra naming was not modeled");
    assert!(matches!(
        error,
        ScoreboardError::UnsupportedCandidateEra {
            gps_week: 2111,
            minimum_gps_week: 2238,
            ..
        }
    ));
}

#[test]
fn transition_week_target_skips_unsupported_lookback_dates() {
    struct Missing;

    impl ProductFetcher for Missing {
        fn fetch(&self, _candidate: &ProductCandidate) -> Result<FetchOutcome, ScoreboardError> {
            Ok(FetchOutcome::NotPosted {
                http_status: Some(404),
            })
        }
    }

    let transition_date = date(2022, 11, 27);
    let resolution = resolve_latest_available_rapid_sp3(transition_date, 4, &Missing)
        .expect("the first supported long-name date remains usable");

    assert!(resolution.resolved.is_none());
    assert_eq!(resolution.attempted.len(), 19);
    assert!(resolution
        .attempted
        .iter()
        .all(|candidate| candidate.date == transition_date));
}

#[test]
fn source_network_failure_falls_back_to_an_independent_archive() {
    struct SourceFallbackFetcher {
        bkg_attempts: std::cell::Cell<usize>,
    }

    impl ProductFetcher for SourceFallbackFetcher {
        fn fetch(
            &self,
            candidate: &ProductCandidate,
        ) -> Result<FetchOutcome, sidereon_scoreboard::ScoreboardError> {
            if candidate.source == "BKG IGS" {
                self.bkg_attempts.set(self.bkg_attempts.get() + 1);
                return Err(sidereon_scoreboard::ScoreboardError::Network {
                    archive_source: candidate.source.to_string(),
                    name: candidate.name.clone(),
                    url: candidate.url.clone(),
                    message: "simulated connection failure".to_string(),
                });
            }
            if candidate.source == "ESA" {
                return Ok(FetchOutcome::Available(exact_candidate_sp3(candidate)));
            }
            panic!("resolver should stop after the independent fallback succeeds");
        }
    }

    let fetcher = SourceFallbackFetcher {
        bkg_attempts: std::cell::Cell::new(0),
    };
    let resolution = resolve_latest_available_rapid_sp3(date(2026, 7, 15), 4, &fetcher)
        .expect("one source outage does not abort the scoreboard");

    assert!(resolution.resolved.is_some());
    assert_eq!(fetcher.bkg_attempts.get(), 1);
    assert_eq!(resolution.attempted.len(), 2);
    assert_eq!(resolution.attempted[0].source, "BKG IGS");
    assert!(resolution.attempted_errors[0]
        .as_deref()
        .is_some_and(|error| error.contains("simulated connection failure")));
    assert_eq!(resolution.attempted[1].source, "ESA");
    assert!(resolution.attempted_errors[1].is_none());
}

#[test]
fn missing_candidate_urls_are_no_data_report() {
    struct MissingFetcher;

    impl ProductFetcher for MissingFetcher {
        fn fetch(
            &self,
            _candidate: &ProductCandidate,
        ) -> Result<FetchOutcome, sidereon_scoreboard::ScoreboardError> {
            Ok(FetchOutcome::NotPosted {
                http_status: Some(404),
            })
        }
    }

    let report = run_with_fetcher(date(2026, 7, 5), 0, &MissingFetcher).expect("no-data report");
    assert_eq!(report.status, ScoreboardStatus::NoData);
    assert!(report.product.is_none());
    assert_eq!(report.attempted_candidates.len(), 19);
    assert!(report.per_constellation.is_empty());
    assert!(report.per_sat.top.is_empty());
    assert!(report
        .attempted_candidates
        .iter()
        .any(|candidate| candidate.url.contains("/products/2426/")));
    assert!(report
        .attempted_candidates
        .iter()
        .all(|candidate| candidate.http_status == Some(404)));
    assert!(report
        .notes
        .iter()
        .any(|note| note.contains("attempted URL")));
    let attempted =
        serde_json::to_value(&report.attempted_candidates[0]).expect("attempted candidate JSON");
    assert_keys(
        &attempted,
        &[
            "cadence",
            "date_utc",
            "http_status",
            "name",
            "source",
            "url",
        ],
    );
}

#[test]
fn candidate_urls_use_product_dates_gps_week() {
    struct CaptureFetcher;

    impl ProductFetcher for CaptureFetcher {
        fn fetch(
            &self,
            candidate: &ProductCandidate,
        ) -> Result<FetchOutcome, sidereon_scoreboard::ScoreboardError> {
            if candidate.name == "IGS0OPSRAP_20261850000_01D_15M_ORB.SP3" {
                Ok(FetchOutcome::Available(exact_candidate_sp3(candidate)))
            } else {
                Ok(FetchOutcome::NotPosted { http_status: None })
            }
        }
    }

    let resolution = resolve_latest_available_rapid_sp3(date(2026, 7, 5), 1, &CaptureFetcher)
        .expect("previous GPS week resolves");
    let resolved = resolution.resolved.expect("resolved product");
    assert_eq!(
        resolved.candidate.url,
        "https://igs.bkg.bund.de/root_ftp/IGS/products/2425/IGS0OPSRAP_20261850000_01D_15M_ORB.SP3.gz"
    );
}

#[test]
fn ordinary_not_posted_candidate_falls_back_to_next_candidate() {
    struct AbsentThenValid {
        calls: std::cell::Cell<usize>,
    }

    impl ProductFetcher for AbsentThenValid {
        fn fetch(&self, candidate: &ProductCandidate) -> Result<FetchOutcome, ScoreboardError> {
            let call = self.calls.get();
            self.calls.set(call + 1);
            match call {
                0 => Ok(FetchOutcome::NotPosted {
                    http_status: Some(404),
                }),
                1 => Ok(FetchOutcome::Available(exact_candidate_sp3(candidate))),
                _ => panic!("resolver continued after a valid candidate"),
            }
        }
    }

    let fetcher = AbsentThenValid {
        calls: std::cell::Cell::new(0),
    };
    let resolution = resolve_latest_available_rapid_sp3(date(2026, 7, 15), 0, &fetcher)
        .expect("ordinary absence permits the documented next candidate");

    assert_eq!(fetcher.calls.get(), 2);
    assert_eq!(resolution.attempted_http_statuses, vec![Some(404), None]);
    assert_eq!(
        resolution
            .resolved
            .expect("second candidate resolves")
            .candidate
            .name,
        "ESA0OPSRAP_20261960000_01D_05M_ORB.SP3"
    );
}

#[test]
fn ordinary_absence_permits_a_later_candidate_from_the_same_source() {
    let fetcher = ScriptedFetcher::new(
        &[("IGS0OPSULT_20261961800_02D_15M_ORB.SP3", Scripted::Exact)],
        Scripted::Absent(Some(404)),
    );
    let resolution = resolve_latest_available_rapid_sp3(date(2026, 7, 15), 0, &fetcher)
        .expect("absence does not skip the source");

    assert_eq!(
        fetcher.fetched(),
        [
            "IGS0OPSRAP_20261960000_01D_15M_ORB.SP3",
            "ESA0OPSRAP_20261960000_01D_05M_ORB.SP3",
            "GFZ0OPSRAP_20261960000_01D_05M_ORB.SP3",
            "GFZ0OPSULT_20261962100_02D_05M_ORB.SP3",
            "IGS0OPSULT_20261961800_02D_15M_ORB.SP3",
        ]
    );
    assert_eq!(
        resolution.attempted_http_statuses,
        [Some(404), Some(404), Some(404), Some(404), None]
    );
    assert_eq!(resolution.attempted_errors, [None, None, None, None, None]);
    let resolved = resolution.resolved.expect("BKG ultra-rapid resolves");
    assert_eq!(resolved.candidate.source, "BKG IGS");
    assert_eq!(resolved.bytes, exact_candidate_sp3(&resolved.candidate));
}

/// Every candidate of one product date, in request order, as
/// `(product code, issue time, span and sample)`.
const DATE_CANDIDATE_ORDER: [(&str, &str, &str); 19] = [
    ("IGS0OPSRAP", "0000", "01D_15M"),
    ("ESA0OPSRAP", "0000", "01D_05M"),
    ("GFZ0OPSRAP", "0000", "01D_05M"),
    ("GFZ0OPSULT", "2100", "02D_05M"),
    ("IGS0OPSULT", "1800", "02D_15M"),
    ("ESA0OPSULT", "1800", "02D_05M"),
    ("GFZ0OPSULT", "1800", "02D_05M"),
    ("GFZ0OPSULT", "1500", "02D_05M"),
    ("IGS0OPSULT", "1200", "02D_15M"),
    ("ESA0OPSULT", "1200", "02D_05M"),
    ("GFZ0OPSULT", "1200", "02D_05M"),
    ("GFZ0OPSULT", "0900", "02D_05M"),
    ("IGS0OPSULT", "0600", "02D_15M"),
    ("ESA0OPSULT", "0600", "02D_05M"),
    ("GFZ0OPSULT", "0600", "02D_05M"),
    ("GFZ0OPSULT", "0300", "02D_05M"),
    ("IGS0OPSULT", "0000", "02D_15M"),
    ("ESA0OPSULT", "0000", "02D_05M"),
    ("GFZ0OPSULT", "0000", "02D_05M"),
];

fn date_candidate_names(year_day: &str) -> Vec<String> {
    DATE_CANDIDATE_ORDER
        .iter()
        .map(|(code, issue, span_sample)| format!("{code}_{year_day}{issue}_{span_sample}_ORB.SP3"))
        .collect()
}

fn attempted_names(attempted: &[ProductCandidate]) -> Vec<String> {
    attempted
        .iter()
        .map(|candidate| candidate.name.clone())
        .collect()
}

#[test]
fn candidates_run_newest_date_first_with_rapids_before_ultra_rapids() {
    let fetcher = ScriptedFetcher::new(&[], Scripted::Absent(Some(404)));
    let resolution = resolve_latest_available_rapid_sp3(date(2026, 7, 15), 1, &fetcher)
        .expect("absence everywhere is no data");

    assert!(resolution.resolved.is_none());
    let mut expected = date_candidate_names("2026196");
    expected.extend(date_candidate_names("2026195"));
    assert_eq!(attempted_names(&resolution.attempted), expected);
    assert_eq!(fetcher.fetched(), expected);
    for (index, candidate) in resolution.attempted.iter().enumerate() {
        let expected_date = if index < 19 {
            date(2026, 7, 15)
        } else {
            date(2026, 7, 14)
        };
        assert_eq!(candidate.date, expected_date, "{}", candidate.name);
        let expected_source = match &candidate.name[..3] {
            "IGS" => "BKG IGS",
            "ESA" => "ESA",
            "GFZ" => "GFZ ISDC",
            other => panic!("unexpected producer {other}"),
        };
        assert_eq!(candidate.source, expected_source);
    }
    let urls = resolution.attempted[..4]
        .iter()
        .map(|candidate| candidate.url.as_str())
        .collect::<Vec<_>>();
    assert_eq!(
        urls,
        [
            "https://igs.bkg.bund.de/root_ftp/IGS/products/2427/IGS0OPSRAP_20261960000_01D_15M_ORB.SP3.gz",
            "https://navigation-office.esa.int/products/gnss-products/2427/ESA0OPSRAP_20261960000_01D_05M_ORB.SP3.gz",
            "https://isdc-data.gfz.de/gnss/products/rapid/w2427/GFZ0OPSRAP_20261960000_01D_05M_ORB.SP3.gz",
            "https://isdc-data.gfz.de/gnss/products/ultra/w2427/GFZ0OPSULT_20261962100_02D_05M_ORB.SP3.gz",
        ]
    );
    assert_eq!(
        resolution.attempted[4].url,
        "https://igs.bkg.bund.de/root_ftp/IGS/products/2427/IGS0OPSULT_20261961800_02D_15M_ORB.SP3.gz"
    );
    assert_eq!(
        resolution.attempted[5].url,
        "https://navigation-office.esa.int/products/gnss-products/2427/ESA0OPSULT_20261961800_02D_05M_ORB.SP3.gz"
    );
}

#[test]
fn todays_esa_rapid_wins_over_yesterdays_bkg_rapid() {
    let fetcher = ScriptedFetcher::new(
        &[
            ("IGS0OPSRAP_20261950000_01D_15M_ORB.SP3", Scripted::Exact),
            ("ESA0OPSRAP_20261960000_01D_05M_ORB.SP3", Scripted::Exact),
        ],
        Scripted::Absent(Some(404)),
    );
    let resolution = resolve_latest_available_rapid_sp3(date(2026, 7, 15), 1, &fetcher)
        .expect("today's ESA rapid resolves");

    let resolved = resolution.resolved.expect("resolved product");
    assert_eq!(
        resolved.candidate.name,
        "ESA0OPSRAP_20261960000_01D_05M_ORB.SP3"
    );
    assert_eq!(resolved.candidate.date, date(2026, 7, 15));
    assert_eq!(resolved.bytes, exact_candidate_sp3(&resolved.candidate));
    assert_eq!(
        fetcher.fetched(),
        [
            "IGS0OPSRAP_20261960000_01D_15M_ORB.SP3",
            "ESA0OPSRAP_20261960000_01D_05M_ORB.SP3",
        ]
    );
    assert_eq!(resolution.attempted_http_statuses, [Some(404), None]);
    assert_eq!(resolution.attempted_errors, [None, None]);
}

#[test]
fn todays_gfz_rapid_wins_over_todays_bkg_ultra_rapid() {
    let fetcher = ScriptedFetcher::new(
        &[
            ("IGS0OPSULT_20261961800_02D_15M_ORB.SP3", Scripted::Exact),
            ("IGS0OPSULT_20261960000_02D_15M_ORB.SP3", Scripted::Exact),
            ("GFZ0OPSRAP_20261960000_01D_05M_ORB.SP3", Scripted::Exact),
        ],
        Scripted::Absent(Some(404)),
    );
    let resolution = resolve_latest_available_rapid_sp3(date(2026, 7, 15), 1, &fetcher)
        .expect("today's GFZ rapid resolves");

    let resolved = resolution.resolved.expect("resolved product");
    assert_eq!(
        resolved.candidate.name,
        "GFZ0OPSRAP_20261960000_01D_05M_ORB.SP3"
    );
    assert_eq!(resolved.bytes, exact_candidate_sp3(&resolved.candidate));
    assert_eq!(
        fetcher.fetched(),
        [
            "IGS0OPSRAP_20261960000_01D_15M_ORB.SP3",
            "ESA0OPSRAP_20261960000_01D_05M_ORB.SP3",
            "GFZ0OPSRAP_20261960000_01D_05M_ORB.SP3",
        ]
    );
}

#[test]
fn later_gfz_ultra_rapid_issue_wins_over_bkg_issue() {
    let fetcher = ScriptedFetcher::new(
        &[
            ("IGS0OPSULT_20261961800_02D_15M_ORB.SP3", Scripted::Exact),
            ("GFZ0OPSULT_20261962100_02D_05M_ORB.SP3", Scripted::Exact),
        ],
        Scripted::Absent(Some(404)),
    );
    let resolution = resolve_latest_available_rapid_sp3(date(2026, 7, 15), 0, &fetcher)
        .expect("GFZ 21:00 resolves");

    let resolved = resolution.resolved.expect("resolved product");
    assert_eq!(
        resolved.candidate.name,
        "GFZ0OPSULT_20261962100_02D_05M_ORB.SP3"
    );
    assert_eq!(resolved.bytes, exact_candidate_sp3(&resolved.candidate));
    assert_eq!(
        attempted_names(&resolution.attempted),
        &date_candidate_names("2026196")[..4]
    );
}

#[test]
fn equal_ultra_rapid_issue_times_follow_bkg_esa_gfz_order() {
    let all_1800 = [
        ("IGS0OPSULT_20261961800_02D_15M_ORB.SP3", Scripted::Exact),
        ("ESA0OPSULT_20261961800_02D_05M_ORB.SP3", Scripted::Exact),
        ("GFZ0OPSULT_20261961800_02D_05M_ORB.SP3", Scripted::Exact),
    ];
    let cases = [
        (0, "IGS0OPSULT_20261961800_02D_15M_ORB.SP3"),
        (1, "ESA0OPSULT_20261961800_02D_05M_ORB.SP3"),
        (2, "GFZ0OPSULT_20261961800_02D_05M_ORB.SP3"),
    ];
    for (absent_before, expected) in cases {
        // The first `absent_before` 18:00 issues are withdrawn.
        let script = all_1800
            .iter()
            .enumerate()
            .map(|(index, (name, action))| {
                if index < absent_before {
                    (*name, Scripted::Absent(Some(404)))
                } else {
                    (*name, action.clone())
                }
            })
            .collect::<Vec<_>>();
        let fetcher = ScriptedFetcher::new(&script, Scripted::Absent(Some(404)));
        let resolution = resolve_latest_available_rapid_sp3(date(2026, 7, 15), 0, &fetcher)
            .expect("an 18:00 issue resolves");

        let resolved = resolution.resolved.expect("resolved product");
        assert_eq!(resolved.candidate.name, expected);
        assert_eq!(resolved.bytes, exact_candidate_sp3(&resolved.candidate));
        assert_eq!(
            attempted_names(&resolution.attempted),
            &date_candidate_names("2026196")[..5 + absent_before]
        );
    }
}

#[test]
fn lookback_limit_bounds_the_oldest_candidate_date() {
    let older = [("IGS0OPSRAP_20261940000_01D_15M_ORB.SP3", Scripted::Exact)];

    let fetcher = ScriptedFetcher::new(&older, Scripted::Absent(Some(404)));
    let resolution = resolve_latest_available_rapid_sp3(date(2026, 7, 15), 1, &fetcher)
        .expect("absence inside the window is no data");
    assert!(resolution.resolved.is_none());
    assert_eq!(resolution.attempted.len(), 38);
    assert!(fetcher
        .fetched()
        .iter()
        .all(|name| !name.contains("_2026194")));

    let fetcher = ScriptedFetcher::new(&older, Scripted::Absent(Some(404)));
    let resolution = resolve_latest_available_rapid_sp3(date(2026, 7, 15), 2, &fetcher)
        .expect("a wider window reaches the older product");
    let resolved = resolution.resolved.expect("resolved product");
    assert_eq!(resolved.candidate.date, date(2026, 7, 13));
    assert_eq!(
        resolved.candidate.name,
        "IGS0OPSRAP_20261940000_01D_15M_ORB.SP3"
    );
    assert_eq!(resolution.attempted.len(), 39);
}

#[test]
fn filename_era_cutoff_ends_the_lookback_at_gps_week_2238() {
    let fetcher = ScriptedFetcher::new(&[], Scripted::Absent(Some(404)));
    let resolution = resolve_latest_available_rapid_sp3(date(2022, 11, 28), 4, &fetcher)
        .expect("supported dates remain usable");

    assert!(resolution.resolved.is_none());
    let mut expected = date_candidate_names("2022332");
    expected.extend(date_candidate_names("2022331"));
    assert_eq!(attempted_names(&resolution.attempted), expected);
    assert_eq!(fetcher.fetched(), expected);
}

#[test]
fn attempts_record_absence_server_failure_and_success() {
    let script = [
        (
            "IGS0OPSRAP_20261960000_01D_15M_ORB.SP3",
            Scripted::Absent(Some(404)),
        ),
        (
            "ESA0OPSRAP_20261960000_01D_05M_ORB.SP3",
            Scripted::Absent(Some(410)),
        ),
        (
            "GFZ0OPSRAP_20261960000_01D_05M_ORB.SP3",
            Scripted::Status(503),
        ),
        ("GFZ0OPSULT_20261962100_02D_05M_ORB.SP3", Scripted::Exact),
        ("IGS0OPSULT_20261961800_02D_15M_ORB.SP3", Scripted::Exact),
    ];
    let gfz_error = "HTTP status 503 while fetching GFZ ISDC candidate \
        GFZ0OPSRAP_20261960000_01D_05M_ORB.SP3 at \
        https://isdc-data.gfz.de/gnss/products/rapid/w2427/GFZ0OPSRAP_20261960000_01D_05M_ORB.SP3.gz";

    let fetcher = ScriptedFetcher::new(&script, Scripted::Absent(Some(404)));
    let resolution = resolve_latest_available_rapid_sp3(date(2026, 7, 15), 0, &fetcher)
        .expect("the BKG ultra-rapid resolves after the GFZ failure");
    let expected_names = [
        "IGS0OPSRAP_20261960000_01D_15M_ORB.SP3",
        "ESA0OPSRAP_20261960000_01D_05M_ORB.SP3",
        "GFZ0OPSRAP_20261960000_01D_05M_ORB.SP3",
        "IGS0OPSULT_20261961800_02D_15M_ORB.SP3",
    ];
    assert_eq!(fetcher.fetched(), expected_names);
    assert_eq!(attempted_names(&resolution.attempted), expected_names);
    assert_eq!(
        resolution.attempted_http_statuses,
        [Some(404), Some(410), Some(503), None]
    );
    assert_eq!(
        resolution.attempted_errors,
        [None, None, Some(gfz_error.to_string()), None]
    );
    let resolved = resolution.resolved.expect("resolved product");
    assert_eq!(resolved.candidate.name, expected_names[3]);
    assert_eq!(resolved.bytes, exact_candidate_sp3(&resolved.candidate));

    let fetcher =
        ScriptedFetcher::new(&script, Scripted::Absent(Some(404))).with_missing_positions();
    let report = run_with_fetcher(date(2026, 7, 15), 0, &fetcher).expect("scored report");
    assert_eq!(report.status, ScoreboardStatus::Scored);
    assert_eq!(
        report.product.as_ref().map(|product| product.name.as_str()),
        expected_names.last().copied()
    );
    assert_eq!(fetcher.fetched(), expected_names);
    assert_eq!(
        serde_json::to_value(&report.attempted_candidates).expect("attempted candidate JSON"),
        serde_json::json!([
            {
                "date_utc": "2026-07-15",
                "cadence": "rapid",
                "source": "BKG IGS",
                "name": "IGS0OPSRAP_20261960000_01D_15M_ORB.SP3",
                "url": "https://igs.bkg.bund.de/root_ftp/IGS/products/2427/IGS0OPSRAP_20261960000_01D_15M_ORB.SP3.gz",
                "http_status": 404
            },
            {
                "date_utc": "2026-07-15",
                "cadence": "rapid",
                "source": "ESA",
                "name": "ESA0OPSRAP_20261960000_01D_05M_ORB.SP3",
                "url": "https://navigation-office.esa.int/products/gnss-products/2427/ESA0OPSRAP_20261960000_01D_05M_ORB.SP3.gz",
                "http_status": 410
            },
            {
                "date_utc": "2026-07-15",
                "cadence": "rapid",
                "source": "GFZ ISDC",
                "name": "GFZ0OPSRAP_20261960000_01D_05M_ORB.SP3",
                "url": "https://isdc-data.gfz.de/gnss/products/rapid/w2427/GFZ0OPSRAP_20261960000_01D_05M_ORB.SP3.gz",
                "http_status": 503,
                "error": gfz_error
            },
            {
                "date_utc": "2026-07-15",
                "cadence": "ultra_rapid",
                "source": "BKG IGS",
                "name": "IGS0OPSULT_20261961800_02D_15M_ORB.SP3",
                "url": "https://igs.bkg.bund.de/root_ftp/IGS/products/2427/IGS0OPSULT_20261961800_02D_15M_ORB.SP3.gz",
                "http_status": null
            }
        ])
    );
}

#[test]
fn attempts_record_statusless_absence_and_transport_failure() {
    let script = [
        (
            "IGS0OPSRAP_20261960000_01D_15M_ORB.SP3",
            Scripted::Absent(None),
        ),
        (
            "ESA0OPSRAP_20261960000_01D_05M_ORB.SP3",
            Scripted::Transport("connection reset"),
        ),
        ("IGS0OPSULT_20261961800_02D_15M_ORB.SP3", Scripted::Exact),
    ];
    let esa_error = "network error while fetching ESA candidate \
        ESA0OPSRAP_20261960000_01D_05M_ORB.SP3 at \
        https://navigation-office.esa.int/products/gnss-products/2427/ESA0OPSRAP_20261960000_01D_05M_ORB.SP3.gz: \
        connection reset";

    let fetcher = ScriptedFetcher::new(&script, Scripted::Absent(Some(404)));
    let resolution = resolve_latest_available_rapid_sp3(date(2026, 7, 15), 0, &fetcher)
        .expect("the BKG ultra-rapid resolves after the ESA failure");
    let expected_names = [
        "IGS0OPSRAP_20261960000_01D_15M_ORB.SP3",
        "ESA0OPSRAP_20261960000_01D_05M_ORB.SP3",
        "GFZ0OPSRAP_20261960000_01D_05M_ORB.SP3",
        "GFZ0OPSULT_20261962100_02D_05M_ORB.SP3",
        "IGS0OPSULT_20261961800_02D_15M_ORB.SP3",
    ];
    assert_eq!(fetcher.fetched(), expected_names);
    assert_eq!(attempted_names(&resolution.attempted), expected_names);
    assert_eq!(
        resolution.attempted_http_statuses,
        [None, None, Some(404), Some(404), None]
    );
    assert_eq!(
        resolution.attempted_errors,
        [None, Some(esa_error.to_string()), None, None, None]
    );
    let resolved = resolution.resolved.expect("resolved product");
    assert_eq!(resolved.bytes, exact_candidate_sp3(&resolved.candidate));

    let fetcher =
        ScriptedFetcher::new(&script, Scripted::Absent(Some(404))).with_missing_positions();
    let report = run_with_fetcher(date(2026, 7, 15), 0, &fetcher).expect("scored report");
    assert_eq!(report.status, ScoreboardStatus::Scored);
    assert_eq!(
        report.product.as_ref().map(|product| product.name.as_str()),
        expected_names.last().copied()
    );
    let entries =
        serde_json::to_value(&report.attempted_candidates).expect("attempted candidate JSON");
    let entries = entries.as_array().expect("attempted candidate array");
    assert_eq!(entries.len(), expected_names.len());
    let status_and_error = entries
        .iter()
        .map(|entry| (entry["http_status"].clone(), entry.get("error").cloned()))
        .collect::<Vec<_>>();
    assert_eq!(
        status_and_error,
        [
            (Value::Null, None),
            (Value::Null, Some(Value::from(esa_error))),
            (Value::from(404), None),
            (Value::from(404), None),
            (Value::Null, None),
        ]
    );
}

#[test]
fn source_failures_skip_the_source_and_the_first_is_returned() {
    let fetcher = ScriptedFetcher::new(
        &[
            (
                "IGS0OPSRAP_20261960000_01D_15M_ORB.SP3",
                Scripted::Status(503),
            ),
            (
                "ESA0OPSRAP_20261960000_01D_05M_ORB.SP3",
                Scripted::Transport("connection refused"),
            ),
        ],
        Scripted::Absent(Some(404)),
    );
    let error = resolve_latest_available_rapid_sp3(date(2026, 7, 15), 1, &fetcher)
        .expect_err("source failures cannot collapse into publication absence");

    assert!(matches!(
        error,
        ScoreboardError::HttpStatus {
            status: 503,
            ref name,
            ..
        } if name == "IGS0OPSRAP_20261960000_01D_15M_ORB.SP3"
    ));
    let fetched = fetcher.fetched();
    // Only GFZ ISDC candidates follow the two failures, on both dates.
    assert_eq!(fetched.len(), 2 + 2 * 9);
    assert!(fetched[2..].iter().all(|name| name.starts_with("GFZ0OPS")));
    assert_eq!(
        fetched
            .iter()
            .filter(|name| name.starts_with("IGS"))
            .count(),
        1
    );
    assert_eq!(
        fetched
            .iter()
            .filter(|name| name.starts_with("ESA"))
            .count(),
        1
    );
}

#[test]
fn present_invalid_bytes_are_terminal_before_a_later_valid_candidate() {
    let bkg_rapid = "IGS0OPSRAP_20261960000_01D_15M_ORB.SP3";
    let esa_rapid = "ESA0OPSRAP_20261960000_01D_05M_ORB.SP3";
    /// Script, the candidate holding invalid bytes, and the expected error.
    type InvalidBytesCase = (
        Vec<(&'static str, Scripted)>,
        &'static str,
        fn(&ExactSp3ValidationError) -> bool,
    );
    let cases: [InvalidBytesCase; 3] = [
        (vec![(bkg_rapid, Scripted::Malformed)], bkg_rapid, |error| {
            matches!(error, ExactSp3ValidationError::Parse(_))
        }),
        (
            vec![(bkg_rapid, Scripted::Agency("ESOC"))],
            bkg_rapid,
            |error| {
                matches!(
                    error,
                    ExactSp3ValidationError::AgencyMismatch { expected, actual }
                        if expected == "IGS" && actual == "ESOC"
                )
            },
        ),
        (
            vec![
                (bkg_rapid, Scripted::Absent(Some(404))),
                (esa_rapid, Scripted::Agency("GFZ")),
            ],
            esa_rapid,
            |error| {
                matches!(
                    error,
                    ExactSp3ValidationError::AgencyMismatch { expected, actual }
                        if expected == "ESOC" && actual == "GFZ"
                )
            },
        ),
    ];
    for (script, invalid_name, expected_error) in cases {
        // Every candidate the case does not name holds valid exact bytes.
        let fetcher = ScriptedFetcher::new(&script, Scripted::Exact);
        let error = resolve_latest_available_rapid_sp3(date(2026, 7, 15), 0, &fetcher)
            .expect_err("present invalid bytes are terminal");
        let fetched = fetcher.fetched();
        assert_eq!(fetched.last().map(String::as_str), Some(invalid_name));
        assert_eq!(fetched.len(), script.len());
        match error {
            ScoreboardError::ExactSp3Integrity { name, error, .. } => {
                assert_eq!(name, invalid_name);
                assert!(expected_error(&error), "{invalid_name}: {error:?}");
            }
            other => panic!("unexpected error for {invalid_name}: {other:?}"),
        }
    }
}

#[test]
fn exact_product_integrity_failures_are_terminal() {
    for invalid in [
        InvalidCandidateBytes::Malformed,
        InvalidCandidateBytes::ParseInvalid,
        InvalidCandidateBytes::Cadence,
        InvalidCandidateBytes::Span,
        InvalidCandidateBytes::Start,
        InvalidCandidateBytes::AgencySubstitution,
    ] {
        let fetcher = InvalidThenPanicFetcher {
            invalid,
            calls: std::cell::Cell::new(0),
        };
        let error = resolve_latest_available_rapid_sp3(date(2026, 7, 15), 0, &fetcher)
            .expect_err("integrity failure must not try a later valid candidate");
        assert_eq!(fetcher.calls.get(), 1, "case {invalid:?}");
        let exact_error = match error {
            ScoreboardError::ExactSp3Integrity { error, .. } => *error,
            other => panic!("unexpected error for {invalid:?}: {other:?}"),
        };
        match (invalid, exact_error) {
            (
                InvalidCandidateBytes::Malformed | InvalidCandidateBytes::ParseInvalid,
                ExactSp3ValidationError::Parse(_),
            ) => {}
            (InvalidCandidateBytes::Cadence, ExactSp3ValidationError::CadenceMismatch { .. }) => {}
            (InvalidCandidateBytes::Span, ExactSp3ValidationError::SpanMismatch { .. }) => {}
            (
                InvalidCandidateBytes::Start,
                ExactSp3ValidationError::DeclaredStartMismatch { .. },
            ) => {}
            (
                InvalidCandidateBytes::AgencySubstitution,
                ExactSp3ValidationError::AgencyMismatch { expected, actual },
            ) => {
                assert_eq!(expected, "IGS");
                assert_eq!(actual, "ESOC");
            }
            (_, other) => panic!("unexpected error for {invalid:?}: {other:?}"),
        }
    }
}

#[test]
fn absence_followed_by_integrity_failure_returns_the_integrity_failure() {
    struct AbsentThenInvalid {
        calls: std::cell::Cell<usize>,
    }

    impl ProductFetcher for AbsentThenInvalid {
        fn fetch(&self, candidate: &ProductCandidate) -> Result<FetchOutcome, ScoreboardError> {
            let call = self.calls.get();
            self.calls.set(call + 1);
            match call {
                0 => Ok(FetchOutcome::NotPosted {
                    http_status: Some(410),
                }),
                1 => Ok(FetchOutcome::Available(exact_candidate_sp3_custom(
                    candidate, 0, -1, None,
                ))),
                _ => panic!("resolver continued after an integrity failure"),
            }
        }
    }

    let fetcher = AbsentThenInvalid {
        calls: std::cell::Cell::new(0),
    };
    let error = resolve_latest_available_rapid_sp3(date(2026, 7, 15), 0, &fetcher)
        .expect_err("integrity failure after absence remains terminal");

    assert_eq!(fetcher.calls.get(), 2);
    assert!(matches!(
        error,
        ScoreboardError::ExactSp3Integrity { error, .. }
            if matches!(*error, ExactSp3ValidationError::SpanMismatch { .. })
    ));
}

#[test]
fn digest_failure_is_typed_and_terminal() {
    struct DigestFailure {
        calls: std::cell::Cell<usize>,
    }

    impl ProductFetcher for DigestFailure {
        fn fetch(&self, candidate: &ProductCandidate) -> Result<FetchOutcome, ScoreboardError> {
            let call = self.calls.get();
            self.calls.set(call + 1);
            if call != 0 {
                panic!("resolver continued after a digest failure");
            }
            Err(ScoreboardError::DigestMismatch {
                archive_source: candidate.source.to_string(),
                name: candidate.name.clone(),
                expected: "expected-digest".to_string(),
                actual: "actual-digest".to_string(),
            })
        }
    }

    let fetcher = DigestFailure {
        calls: std::cell::Cell::new(0),
    };
    let error = resolve_latest_available_rapid_sp3(date(2026, 7, 15), 0, &fetcher)
        .expect_err("digest mismatch must remain terminal");

    assert_eq!(fetcher.calls.get(), 1);
    assert!(matches!(error, ScoreboardError::DigestMismatch { .. }));
}

#[test]
fn first_nonabsence_fetch_error_is_not_reported_as_no_data() {
    struct OneNetworkFailureThenAbsent;

    impl ProductFetcher for OneNetworkFailureThenAbsent {
        fn fetch(&self, candidate: &ProductCandidate) -> Result<FetchOutcome, ScoreboardError> {
            if candidate.source == "BKG IGS" {
                Err(ScoreboardError::Network {
                    archive_source: candidate.source.to_string(),
                    name: candidate.name.clone(),
                    url: candidate.url.clone(),
                    message: "first transport failure".to_string(),
                })
            } else {
                Ok(FetchOutcome::NotPosted {
                    http_status: Some(404),
                })
            }
        }
    }

    let error =
        resolve_latest_available_rapid_sp3(date(2026, 7, 15), 0, &OneNetworkFailureThenAbsent)
            .expect_err("a transport failure cannot collapse into publication absence");

    match error {
        ScoreboardError::Network { message, .. } => {
            assert_eq!(message, "first transport failure");
        }
        other => panic!("expected the first transport failure, got {other:?}"),
    }
}

#[test]
fn nonabsence_status_cannot_be_injected_as_not_posted() {
    struct InvalidAbsenceStatus {
        calls: std::cell::Cell<usize>,
    }

    impl ProductFetcher for InvalidAbsenceStatus {
        fn fetch(&self, _candidate: &ProductCandidate) -> Result<FetchOutcome, ScoreboardError> {
            self.calls.set(self.calls.get() + 1);
            Ok(FetchOutcome::NotPosted {
                http_status: Some(403),
            })
        }
    }

    let fetcher = InvalidAbsenceStatus {
        calls: std::cell::Cell::new(0),
    };
    let error = resolve_latest_available_rapid_sp3(date(2026, 7, 15), 0, &fetcher)
        .expect_err("authorization failure is not publication absence");

    assert_eq!(fetcher.calls.get(), 1);
    assert!(matches!(
        error,
        ScoreboardError::HttpStatus { status: 403, .. }
    ));
}

#[test]
fn fetcher_authorization_error_is_terminal_without_later_fetch() {
    struct AuthorizationFailure {
        calls: std::cell::Cell<usize>,
    }

    impl ProductFetcher for AuthorizationFailure {
        fn fetch(&self, candidate: &ProductCandidate) -> Result<FetchOutcome, ScoreboardError> {
            let call = self.calls.get();
            self.calls.set(call + 1);
            if call != 0 {
                panic!("resolver continued after an authorization failure");
            }
            Err(ScoreboardError::HttpStatus {
                archive_source: candidate.source.to_string(),
                name: candidate.name.clone(),
                url: candidate.url.clone(),
                status: 403,
            })
        }
    }

    let fetcher = AuthorizationFailure {
        calls: std::cell::Cell::new(0),
    };
    let error = resolve_latest_available_rapid_sp3(date(2026, 7, 15), 0, &fetcher)
        .expect_err("authorization failure is terminal");

    assert_eq!(fetcher.calls.get(), 1);
    assert!(matches!(
        error,
        ScoreboardError::HttpStatus { status: 403, .. }
    ));
}

#[test]
#[ignore = "network test for current public SP3 archives"]
fn live_current_product_candidate_resolves() {
    let target = sidereon_scoreboard::utc_today().expect("UTC date");
    let resolution = resolve_latest_available_rapid_sp3(target, 4, &HttpsFetcher)
        .expect("live resolver does not fail");
    assert!(
        resolution.resolved.is_some(),
        "no posted product in {} attempts: {:#?}",
        resolution.attempted.len(),
        resolution
            .attempted
            .iter()
            .map(|candidate| &candidate.url)
            .collect::<Vec<_>>()
    );
}

#[test]
fn synthetic_state_arc_runs_full_path_to_near_zero_rms() {
    let start = j2000_seconds(2026, 6, 1, 0, 0, 0.0) as i64;
    let epochs: Vec<i64> = (0..=8).map(|step| start + step * 60).collect();
    let initial = CartesianState::new(start as f64, [7078.0, -30.0, 820.0], [0.20, 7.35, 1.05]);
    let sp3 = synthetic_sp3(initial, &epochs);
    let options = synthetic_fit_options();

    let report = score_sp3_bytes(sp3.as_bytes(), "synthetic.sp3", date(2026, 6, 1), &options)
        .expect("synthetic arc scores");
    let parsed = Sp3::parse(sp3.as_bytes()).expect("synthetic SP3 parses");
    assert_eq!(parsed.precise_ephemeris_state_samples().len(), epochs.len());
    assert!(!report
        .notes
        .iter()
        .any(|note| note.contains("position-sample fitter")));
    let top = report.per_sat.top.first().expect("fit row");
    let top_json = serde_json::to_value(top).expect("top row JSON");
    assert_keys(&top_json, FIT_ROW_KEYS);
    let bottom_json = serde_json::to_value(report.per_sat.bottom.first().expect("bottom row"))
        .expect("bottom row JSON");
    assert_keys(&bottom_json, FIT_ROW_KEYS);
    assert!(
        top.rms_3d_m < SP3_POSITION_3D_QUANTIZATION_BOUND_M,
        "synthetic RMS was {:.17e} m",
        top.rms_3d_m
    );
    assert!(report.per_sat.skipped.is_empty());
}

#[test]
fn partial_velocity_arc_is_reported_as_skip() {
    let start = j2000_seconds(2026, 6, 1, 0, 0, 0.0) as i64;
    let epochs: Vec<i64> = (0..=8).map(|step| start + step * 60).collect();
    let initial = CartesianState::new(start as f64, [7078.0, -30.0, 820.0], [0.20, 7.35, 1.05]);
    let sp3 = synthetic_sp3_arcs(
        &[SyntheticArc::new(
            1,
            initial,
            SyntheticRecords::PartialVelocity,
        )],
        &epochs,
    );
    let mut options = ScoreOptions::default();
    options.fit_options.force_model = ForceModelKind::two_body();

    let report = score_sp3_bytes(
        sp3.as_bytes(),
        "partial-velocity.sp3",
        date(2026, 6, 1),
        &options,
    )
    .expect("partial velocity arc scores");

    assert!(report.per_sat.top.is_empty());
    assert_eq!(report.per_sat.skipped.len(), 1);
    assert_eq!(
        report.per_sat.skipped[0].reason,
        "partial_velocity_samples:8/9"
    );
    let gps = report.per_constellation.get("GPS").expect("GPS report");
    assert_eq!(gps.sat_count, 1);
    assert_eq!(gps.fit_count, 0);
    assert_eq!(gps.skipped, 1);
}

#[test]
fn mixed_velocity_product_selects_the_fitter_per_satellite() {
    let epochs = synthetic_epochs();
    let arcs = mixed_velocity_arcs(epochs[0]);
    let [full, position_only, partial] = [arcs[0], arcs[1], arcs[2]];
    let sp3 = synthetic_sp3_arcs(&arcs, &epochs);
    let parsed = Sp3::parse(sp3.as_bytes()).expect("mixed SP3 parses");
    assert_eq!(
        parsed_sample_counts(&parsed),
        BTreeMap::from([(gps(1), (9, 9)), (gps(2), (9, 0)), (gps(3), (9, 8))])
    );
    let options = synthetic_fit_options();
    assert!(options.prefer_state_samples);

    let report = score_sp3_bytes(
        sp3.as_bytes(),
        "mixed-velocity.sp3",
        date(2026, 6, 1),
        &options,
    )
    .expect("mixed velocity product scores");

    // The full arc takes the state fitter and the position-only arc the
    // position fitter. Only the arc missing one velocity is skipped.
    let expected = [
        (
            full.sat,
            core_state_stats(&parsed, full.sat, &options.fit_options),
        ),
        (
            position_only.sat,
            core_position_stats(&parsed, position_only.sat, &options.fit_options),
        ),
    ];
    assert_fit_rows(&report, &expected);
    assert_gps_aggregate(&report, arcs.len(), 1, &expected);
    assert_eq!(
        serde_json::to_value(&report.per_sat.skipped).expect("skip JSON"),
        serde_json::json!([{
            "satellite": "G03",
            "constellation": "GPS",
            "reason": "partial_velocity_samples:8/9",
        }])
    );
    assert_eq!(
        report
            .product
            .as_ref()
            .expect("product")
            .parser_skipped_records,
        0
    );

    // Scored alone, the full arc is an all-state product and the
    // position-only arc an all-position product. Each gives the same row.
    let isolated_full = isolated_report(full, &epochs, &options);
    assert_eq!(position_fallback_note_count(&isolated_full), 0);
    assert_eq!(
        row_bits(fit_row(&report, full.sat)),
        row_bits(fit_row(&isolated_full, full.sat))
    );
    let isolated_position = isolated_report(position_only, &epochs, &options);
    assert_eq!(position_fallback_note_count(&isolated_position), 1);
    assert_eq!(
        row_bits(fit_row(&report, position_only.sat)),
        row_bits(fit_row(&isolated_position, position_only.sat))
    );
    let isolated_partial = isolated_report(partial, &epochs, &options);
    assert!(isolated_partial.per_sat.top.is_empty());
    assert_eq!(isolated_partial.per_sat.skipped, report.per_sat.skipped);

    // The position-only row adds the position-fallback note to the notes of
    // the all-state product.
    let mut expected_notes = isolated_full.notes.clone();
    expected_notes.push(POSITION_FALLBACK_NOTE.to_string());
    assert_eq!(report.notes, expected_notes);
}

#[test]
fn mixed_velocity_product_uses_position_fitter_when_state_samples_are_not_preferred() {
    let epochs = synthetic_epochs();
    let arcs = mixed_velocity_arcs(epochs[0]);
    let sp3 = synthetic_sp3_arcs(&arcs, &epochs);
    let parsed = Sp3::parse(sp3.as_bytes()).expect("mixed SP3 parses");
    assert_eq!(
        parsed_sample_counts(&parsed),
        BTreeMap::from([(gps(1), (9, 9)), (gps(2), (9, 0)), (gps(3), (9, 8))])
    );
    let mut options = synthetic_fit_options();
    options.prefer_state_samples = false;

    let report = score_sp3_bytes(
        sp3.as_bytes(),
        "mixed-velocity.sp3",
        date(2026, 6, 1),
        &options,
    )
    .expect("mixed velocity product scores");

    let expected = arcs
        .iter()
        .map(|arc| {
            (
                arc.sat,
                core_position_stats(&parsed, arc.sat, &options.fit_options),
            )
        })
        .collect::<Vec<_>>();
    assert_fit_rows(&report, &expected);
    assert_gps_aggregate(&report, arcs.len(), 0, &expected);
    assert!(report.per_sat.skipped.is_empty());
    assert_eq!(position_fallback_note_count(&report), 1);
    for arc in &arcs {
        let isolated = isolated_report(*arc, &epochs, &options);
        assert_eq!(position_fallback_note_count(&isolated), 1);
        assert_eq!(
            row_bits(fit_row(&report, arc.sat)),
            row_bits(fit_row(&isolated, arc.sat))
        );
    }
}

#[test]
fn satellite_without_positions_is_reported_beside_mixed_velocity_arcs() {
    let epochs = synthetic_epochs();
    let mut arcs = mixed_velocity_arcs(epochs[0]);
    arcs.push(SyntheticArc::new(
        4,
        arcs[0].initial,
        SyntheticRecords::Absent,
    ));
    let sp3 = synthetic_sp3_arcs(&arcs, &epochs);
    let parsed = Sp3::parse(sp3.as_bytes()).expect("SP3 with an absent satellite parses");
    assert_eq!(
        parsed.satellites(),
        [gps(1), gps(2), gps(3), gps(4)].as_slice()
    );
    assert_eq!(
        parsed_sample_counts(&parsed),
        BTreeMap::from([(gps(1), (9, 9)), (gps(2), (9, 0)), (gps(3), (9, 8))])
    );

    for prefer_state_samples in [true, false] {
        let mut options = synthetic_fit_options();
        options.prefer_state_samples = prefer_state_samples;
        let report = score_sp3_bytes(
            sp3.as_bytes(),
            "absent-satellite.sp3",
            date(2026, 6, 1),
            &options,
        )
        .expect("product with an absent satellite scores");

        let (expected, expected_skips) = if prefer_state_samples {
            (
                vec![
                    (
                        gps(1),
                        core_state_stats(&parsed, gps(1), &options.fit_options),
                    ),
                    (
                        gps(2),
                        core_position_stats(&parsed, gps(2), &options.fit_options),
                    ),
                ],
                vec![
                    ("G03", "partial_velocity_samples:8/9"),
                    ("G04", "missing_position_samples"),
                ],
            )
        } else {
            (
                arcs[..3]
                    .iter()
                    .map(|arc| {
                        (
                            arc.sat,
                            core_position_stats(&parsed, arc.sat, &options.fit_options),
                        )
                    })
                    .collect(),
                vec![("G04", "missing_position_samples")],
            )
        };
        assert_eq!(
            report
                .per_sat
                .skipped
                .iter()
                .map(|row| (row.satellite.as_str(), row.reason.as_str()))
                .collect::<Vec<_>>(),
            expected_skips,
            "prefer_state_samples = {prefer_state_samples}"
        );
        assert_fit_rows(&report, &expected);
        assert_gps_aggregate(&report, arcs.len(), expected_skips.len(), &expected);
        assert_eq!(position_fallback_note_count(&report), 1);
        assert_eq!(
            report
                .product
                .as_ref()
                .expect("product")
                .parser_skipped_records,
            0
        );
    }
}

#[test]
fn date_parser_rejects_extra_fields() {
    assert!(parse_product_date("2026-07-04-extra").is_err());
}

fn assert_keys(value: &Value, expected: &[&str]) {
    let object = value.as_object().expect("JSON object");
    let mut keys = object.keys().map(String::as_str).collect::<Vec<_>>();
    keys.sort_unstable();
    assert_eq!(keys, expected);
}

const FIT_ROW_KEYS: &[&str] = &[
    "along_rms_m",
    "constellation",
    "cross_rms_m",
    "low_sample_count",
    "n",
    "radial_rms_m",
    "rms_3d_m",
    "satellite",
];

#[derive(Debug, Clone, Copy)]
enum InvalidCandidateBytes {
    Malformed,
    ParseInvalid,
    Cadence,
    Span,
    Start,
    AgencySubstitution,
}

struct InvalidThenPanicFetcher {
    invalid: InvalidCandidateBytes,
    calls: std::cell::Cell<usize>,
}

impl ProductFetcher for InvalidThenPanicFetcher {
    fn fetch(&self, candidate: &ProductCandidate) -> Result<FetchOutcome, ScoreboardError> {
        let call = self.calls.get();
        self.calls.set(call + 1);
        if call != 0 {
            panic!("resolver continued after an integrity failure");
        }
        let bytes = match self.invalid {
            InvalidCandidateBytes::Malformed => b"<html>not an SP3 product</html>".to_vec(),
            InvalidCandidateBytes::ParseInvalid => b"#dP truncated header\nEOF\n".to_vec(),
            InvalidCandidateBytes::Cadence => {
                exact_candidate_sp3_custom(candidate, 0, 0, Some(60.0))
            }
            InvalidCandidateBytes::Span => exact_candidate_sp3_custom(candidate, 0, -1, None),
            InvalidCandidateBytes::Start => exact_candidate_sp3_custom(candidate, 300, 0, None),
            InvalidCandidateBytes::AgencySubstitution => {
                exact_candidate_sp3_custom_agency(candidate, 0, 0, None, Some("ESOC"))
            }
        };
        Ok(FetchOutcome::Available(bytes))
    }
}

/// Scripted answer for one candidate.
#[derive(Debug, Clone)]
enum Scripted {
    /// Exact bytes for the candidate.
    Exact,
    /// Exact bytes whose header names another agency.
    Agency(&'static str),
    /// Bytes that are not an SP3 product.
    Malformed,
    /// Ordinary publication absence, with or without an HTTP status.
    Absent(Option<u16>),
    /// HTTP failure status returned by the fetcher.
    Status(u16),
    /// Transport failure with the given message.
    Transport(&'static str),
}

/// Fetcher answering by candidate name and logging each fetched name.
struct ScriptedFetcher {
    script: Vec<(String, Scripted)>,
    otherwise: Scripted,
    missing_positions: bool,
    fetched: std::cell::RefCell<Vec<String>>,
}

impl ScriptedFetcher {
    fn new(script: &[(&str, Scripted)], otherwise: Scripted) -> Self {
        Self {
            script: script
                .iter()
                .map(|(name, action)| ((*name).to_string(), action.clone()))
                .collect(),
            otherwise,
            missing_positions: false,
            fetched: std::cell::RefCell::new(Vec::new()),
        }
    }

    /// Serve `Scripted::Exact` candidates with the SP3 missing-position value
    /// in every position record. The bytes keep the candidate's exact identity,
    /// and scoring skips the satellite without an orbit fit.
    fn with_missing_positions(mut self) -> Self {
        self.missing_positions = true;
        self
    }

    fn fetched(&self) -> Vec<String> {
        self.fetched.borrow().clone()
    }
}

impl ProductFetcher for ScriptedFetcher {
    fn fetch(&self, candidate: &ProductCandidate) -> Result<FetchOutcome, ScoreboardError> {
        self.fetched.borrow_mut().push(candidate.name.clone());
        let action = self
            .script
            .iter()
            .find(|(name, _)| *name == candidate.name)
            .map_or(&self.otherwise, |(_, action)| action);
        match action {
            Scripted::Exact if self.missing_positions => Ok(FetchOutcome::Available(
                exact_candidate_sp3_without_positions(candidate),
            )),
            Scripted::Exact => Ok(FetchOutcome::Available(exact_candidate_sp3(candidate))),
            Scripted::Agency(agency) => Ok(FetchOutcome::Available(
                exact_candidate_sp3_custom_agency(candidate, 0, 0, None, Some(agency)),
            )),
            Scripted::Malformed => Ok(FetchOutcome::Available(
                b"<html>not an SP3 product</html>".to_vec(),
            )),
            Scripted::Absent(http_status) => Ok(FetchOutcome::NotPosted {
                http_status: *http_status,
            }),
            Scripted::Status(status) => Err(ScoreboardError::HttpStatus {
                archive_source: candidate.source.to_string(),
                name: candidate.name.clone(),
                url: candidate.url.clone(),
                status: *status,
            }),
            Scripted::Transport(message) => Err(ScoreboardError::Network {
                archive_source: candidate.source.to_string(),
                name: candidate.name.clone(),
                url: candidate.url.clone(),
                message: (*message).to_string(),
            }),
        }
    }
}

fn exact_candidate_sp3(candidate: &ProductCandidate) -> Vec<u8> {
    exact_candidate_sp3_custom(candidate, 0, 0, None)
}

fn exact_candidate_sp3_without_positions(candidate: &ProductCandidate) -> Vec<u8> {
    let text = String::from_utf8(exact_candidate_sp3(candidate)).expect("fixture text");
    let record = "PG01  15000.000000 -20000.000000   5000.000000    123.456789\n";
    let missing = "PG01      0.000000      0.000000      0.000000    123.456789\n";
    assert!(text.contains(record));
    text.replace(record, missing).into_bytes()
}

fn exact_candidate_sp3_custom(
    candidate: &ProductCandidate,
    start_offset_s: i64,
    count_adjustment: isize,
    header_cadence_override_s: Option<f64>,
) -> Vec<u8> {
    exact_candidate_sp3_custom_agency(
        candidate,
        start_offset_s,
        count_adjustment,
        header_cadence_override_s,
        None,
    )
}

fn exact_candidate_sp3_custom_agency(
    candidate: &ProductCandidate,
    start_offset_s: i64,
    count_adjustment: isize,
    header_cadence_override_s: Option<f64>,
    agency_override: Option<&str>,
) -> Vec<u8> {
    let fields = candidate.name.split('_').collect::<Vec<_>>();
    assert_eq!(fields.len(), 5, "candidate must use a long product name");
    let date_issue = fields[1];
    assert_eq!(date_issue.len(), 11);
    let hour = date_issue[7..9].parse::<i32>().expect("issue hour");
    let minute = date_issue[9..11].parse::<i32>().expect("issue minute");
    let span_s = duration_token_seconds(fields[2]);
    let cadence_s = duration_token_seconds(fields[3]);
    let epoch_count = isize::try_from(span_s / cadence_s)
        .expect("fixture epoch count")
        .checked_add(count_adjustment)
        .and_then(|count| usize::try_from(count).ok())
        .expect("positive fixture epoch count");
    let start = j2000_seconds(
        candidate.date.year,
        i32::from(candidate.date.month),
        i32::from(candidate.date.day),
        hour,
        minute,
        0.0,
    ) as i64
        + start_offset_s;
    let (year, month, day, start_hour, start_minute, start_second) =
        civil_from_j2000_seconds(start);
    let gps_week = week_from_calendar(TimeScale::Gpst, year, month, day)
        .expect("post-transition fixture GPS week");
    let seconds_of_week =
        seconds_of_week_from_calendar(year, month, day, start_hour, start_minute, start_second)
            .expect("valid calendar seconds of week");
    let (jd_whole, mjd_fraction) = split_julian_date(
        i32::try_from(year).expect("fixture year"),
        i32::try_from(month).expect("fixture month"),
        i32::try_from(day).expect("fixture day"),
        i32::try_from(start_hour).expect("fixture hour"),
        i32::try_from(start_minute).expect("fixture minute"),
        start_second as f64,
    );
    let mjd = u32::try_from((jd_whole - MJD_JD_OFFSET) as i64).expect("fixture MJD");
    let expected_agency = match &candidate.name[..3] {
        "IGS" => "IGS",
        "ESA" => "ESOC",
        "GFZ" => "GFZ",
        other => panic!("unsupported fixture producer {other}"),
    };
    let agency = agency_override.unwrap_or(expected_agency);
    let mut text = format!(
        "#dP{} {epoch_count:>7} {:<5}{:>6}{:>4} {}\n",
        format_calendar(
            year,
            month,
            day,
            start_hour,
            start_minute,
            start_second as f64
        ),
        "ORBIT",
        "IGS20",
        "FIT",
        agency
    );
    text.push_str(&format!(
        "## {:>4} {:15.8} {:14.8} {:>5} {:.13}\n",
        gps_week,
        seconds_of_week,
        header_cadence_override_s.unwrap_or(cadence_s as f64),
        mjd,
        mjd_fraction
    ));
    text.push_str("+    1   G01");
    for _ in 1..17 {
        text.push_str("  0");
    }
    text.push('\n');
    for _ in 1..5 {
        text.push_str("+        ");
        for _ in 0..17 {
            text.push_str("  0");
        }
        text.push('\n');
    }
    for _ in 0..5 {
        text.push_str("++       ");
        for _ in 0..17 {
            text.push_str("  0");
        }
        text.push('\n');
    }
    text.push_str("%c M  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n");
    text.push_str("%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n");
    text.push_str("%f  1.2500000  1.025000000  0.00000000000  0.000000000000000\n");
    text.push_str("%f  0.0000000  0.000000000  0.00000000000  0.000000000000000\n");
    text.push_str("%i    0    0    0    0      0      0      0      0         0\n");
    text.push_str("%i    0    0    0    0      0      0      0      0         0\n");
    for _ in 0..4 {
        text.push_str("/* SCOREBOARD EXACT PRODUCT TEST FIXTURE\n");
    }
    for index in 0..epoch_count {
        let epoch = start + i64::try_from(index).expect("epoch index") * cadence_s;
        let (year, month, day, hour, minute, second) = civil_from_j2000_seconds(epoch);
        text.push_str(&format!(
            "*  {}\n",
            format_calendar(year, month, day, hour, minute, second as f64)
        ));
        text.push_str("PG01  15000.000000 -20000.000000   5000.000000    123.456789\n");
    }
    text.push_str("EOF\n");
    text.into_bytes()
}

fn duration_token_seconds(token: &str) -> i64 {
    let amount = token[..2].parse::<i64>().expect("duration amount");
    let unit = match token.as_bytes()[2] {
        b'M' => 60,
        b'H' => 3_600,
        b'D' => 86_400,
        other => panic!("unsupported fixture duration unit {other}"),
    };
    amount * unit
}

/// Notes line added when a satellite uses the position-sample fitter.
const POSITION_FALLBACK_NOTE: &str =
    "Position-only SP3 rows used the core position-sample fitter; no velocity was synthesized.";

/// Records written for one synthetic satellite at each epoch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SyntheticRecords {
    /// A position and a velocity.
    FullState,
    /// A position, with the missing-velocity sentinel as its velocity record.
    PositionOnly,
    /// A position, with the missing-velocity sentinel at the first epoch only.
    PartialVelocity,
    /// The missing-position and missing-velocity sentinels.
    Absent,
}

/// One synthetic satellite: its identity, arc-start GCRF state in kilometers
/// and kilometers per second, and the records written for it.
#[derive(Debug, Clone, Copy)]
struct SyntheticArc {
    sat: GnssSatelliteId,
    initial: CartesianState,
    records: SyntheticRecords,
}

impl SyntheticArc {
    fn new(prn: u8, initial: CartesianState, records: SyntheticRecords) -> Self {
        Self {
            sat: gps(prn),
            initial,
            records,
        }
    }
}

fn gps(prn: u8) -> GnssSatelliteId {
    GnssSatelliteId::new(GnssSystem::Gps, prn).expect("valid satellite")
}

/// Nine epochs one minute apart from 2026-06-01 00:00, J2000 seconds.
fn synthetic_epochs() -> Vec<i64> {
    let start = j2000_seconds(2026, 6, 1, 0, 0, 0.0) as i64;
    (0..=8).map(|step| start + step * 60).collect()
}

/// Three satellites with nine positions each and nine, zero and eight usable
/// velocities. The second and third orbits are the first turned a quarter and
/// a half turn about the z axis.
fn mixed_velocity_arcs(start_j2000_s: i64) -> Vec<SyntheticArc> {
    let epoch = start_j2000_s as f64;
    vec![
        SyntheticArc::new(
            1,
            CartesianState::new(epoch, [7078.0, -30.0, 820.0], [0.20, 7.35, 1.05]),
            SyntheticRecords::FullState,
        ),
        SyntheticArc::new(
            2,
            CartesianState::new(epoch, [30.0, 7078.0, 820.0], [-7.35, 0.20, 1.05]),
            SyntheticRecords::PositionOnly,
        ),
        SyntheticArc::new(
            3,
            CartesianState::new(epoch, [-7078.0, 30.0, 820.0], [-0.20, -7.35, 1.05]),
            SyntheticRecords::PartialVelocity,
        ),
    ]
}

/// Two-body fit options for the synthetic arcs.
fn synthetic_fit_options() -> ScoreOptions {
    let mut options = ScoreOptions::default();
    options.fit_options.force_model = ForceModelKind::two_body();
    options.fit_options.integrator = IntegratorKind::Dp54;
    let mut integrator_options = IntegratorOptions::default();
    integrator_options.abs_tol = 1.0e-12;
    integrator_options.rel_tol = 1.0e-13;
    integrator_options.initial_step = 10.0;
    integrator_options.max_step = 60.0;
    options.fit_options.integrator_options = integrator_options;
    let mut solver_options = SolveOptions::default();
    solver_options.gtol = 1.0e-15;
    solver_options.ftol = 1.0e-15;
    solver_options.xtol = 1.0e-15;
    solver_options.max_nfev = 1200;
    options.fit_options.solver_options = solver_options;
    options
}

/// Parsed position and velocity sample counts per satellite.
fn parsed_sample_counts(parsed: &Sp3) -> BTreeMap<GnssSatelliteId, (usize, usize)> {
    let mut counts = BTreeMap::new();
    for sample in parsed.precise_ephemeris_samples() {
        counts.entry(sample.sat).or_insert((0, 0)).0 += 1;
    }
    for sample in parsed.precise_ephemeris_state_samples() {
        counts.entry(sample.sat).or_insert((0, 0)).1 += 1;
    }
    counts
}

/// Score one arc as a single-satellite product.
fn isolated_report(arc: SyntheticArc, epochs: &[i64], options: &ScoreOptions) -> ScoreboardReport {
    let sp3 = synthetic_sp3_arcs(&[arc], epochs);
    score_sp3_bytes(
        sp3.as_bytes(),
        "isolated-arc.sp3",
        date(2026, 6, 1),
        options,
    )
    .expect("isolated arc scores")
}

/// Core position-sample fit of one satellite from all of a product's samples.
fn core_position_stats(
    parsed: &Sp3,
    sat: GnssSatelliteId,
    options: &OrbitFitOptions,
) -> OrbitResidualStats {
    let report =
        fit_precise_ephemeris_sample_orbit(&parsed.precise_ephemeris_samples(), sat, options)
            .expect("core position-sample fit");
    *report
        .ledger
        .per_sat
        .get(&sat)
        .expect("core position-sample ledger row")
}

/// Core state-sample fit of one satellite from all of a product's state
/// samples, oriented by the TDB Earth-orientation provider.
fn core_state_stats(
    parsed: &Sp3,
    sat: GnssSatelliteId,
    options: &OrbitFitOptions,
) -> OrbitResidualStats {
    let provider = TdbEarthOrientationProvider::new();
    let oriented = parsed
        .precise_ephemeris_state_samples()
        .into_iter()
        .map(|sample| {
            let seed = EarthOrientation::from_instant(sample.epoch).expect("seed orientation");
            let tdb_seconds = j2000_seconds_from_split(
                seed.time_scales().jd_whole,
                seed.time_scales().tdb_fraction,
            );
            let orientation = provider
                .orientation_at_tdb_seconds(tdb_seconds)
                .expect("state orientation");
            OrientedPreciseEphemerisStateSample::new(sample, orientation)
        })
        .collect::<Vec<_>>();
    let report = fit_precise_ephemeris_state_sample_orbit(&oriented, sat, options)
        .expect("core state-sample fit");
    *report
        .ledger
        .per_sat
        .get(&sat)
        .expect("core state-sample ledger row")
}

/// `n`, low-sample status, and the bits of the 3D, radial, along-track and
/// cross-track RMS.
type LedgerBits = (usize, bool, [u64; 4]);

fn row_bits(row: &SatelliteFitReport) -> LedgerBits {
    (
        row.n,
        row.low_sample_count,
        [
            row.rms_3d_m.to_bits(),
            row.radial_rms_m.to_bits(),
            row.along_rms_m.to_bits(),
            row.cross_rms_m.to_bits(),
        ],
    )
}

fn ledger_bits(stats: &OrbitResidualStats) -> LedgerBits {
    (
        stats.n,
        stats.low_sample_count,
        [
            stats.rms_3d_m.to_bits(),
            stats.radial_rms_m.to_bits(),
            stats.along_rms_m.to_bits(),
            stats.cross_rms_m.to_bits(),
        ],
    )
}

fn fit_row(report: &ScoreboardReport, sat: GnssSatelliteId) -> &SatelliteFitReport {
    let token = sat.to_string();
    report
        .per_sat
        .top
        .iter()
        .chain(&report.per_sat.bottom)
        .find(|row| row.satellite == token)
        .unwrap_or_else(|| panic!("no fit row for {token}"))
}

/// Check the ranked rows against the expected ledger rows. The report ranks
/// by ascending 3D RMS, then by satellite token.
fn assert_fit_rows(report: &ScoreboardReport, expected: &[(GnssSatelliteId, OrbitResidualStats)]) {
    assert!(
        expected.len() <= 3,
        "every fitted row appears in both rankings"
    );
    let mut ranked = expected.to_vec();
    ranked.sort_by(|a, b| {
        a.1.rms_3d_m
            .total_cmp(&b.1.rms_3d_m)
            .then_with(|| a.0.to_string().cmp(&b.0.to_string()))
    });
    let reversed = ranked.iter().rev().copied().collect::<Vec<_>>();
    for (rows, ranking) in [
        (&report.per_sat.top, &ranked),
        (&report.per_sat.bottom, &reversed),
    ] {
        assert_eq!(
            rows.iter()
                .map(|row| row.satellite.clone())
                .collect::<Vec<_>>(),
            ranking
                .iter()
                .map(|(sat, _)| sat.to_string())
                .collect::<Vec<_>>()
        );
        for (row, (sat, stats)) in rows.iter().zip(ranking) {
            assert_eq!(row.constellation, "GPS");
            assert_eq!(row_bits(row), ledger_bits(stats), "{sat} ledger row");
        }
    }
}

/// Check the GPS aggregate: counts, and the median and worst 3D RMS over the
/// expected fitted rows.
fn assert_gps_aggregate(
    report: &ScoreboardReport,
    sat_count: usize,
    skipped: usize,
    fitted: &[(GnssSatelliteId, OrbitResidualStats)],
) {
    let mut rms = fitted
        .iter()
        .map(|(_, stats)| stats.rms_3d_m)
        .collect::<Vec<_>>();
    rms.sort_by(f64::total_cmp);
    let mid = rms.len() / 2;
    let median = if rms.len() % 2 == 1 {
        rms[mid]
    } else {
        (rms[mid - 1] + rms[mid]) / 2.0
    };
    assert_eq!(report.per_constellation.len(), 1);
    let gps = report.per_constellation.get("GPS").expect("GPS aggregate");
    assert_eq!(gps.sat_count, sat_count);
    assert_eq!(gps.fit_count, fitted.len());
    assert_eq!(gps.skipped, skipped);
    assert_eq!(
        gps.median_rms_3d_m.map(f64::to_bits),
        Some(median.to_bits())
    );
    assert_eq!(
        gps.worst_rms_3d_m.map(f64::to_bits),
        rms.last().copied().map(f64::to_bits)
    );
}

fn position_fallback_note_count(report: &ScoreboardReport) -> usize {
    report
        .notes
        .iter()
        .filter(|note| *note == POSITION_FALLBACK_NOTE)
        .count()
}

fn synthetic_sp3(initial: CartesianState, epochs_j2000_s: &[i64]) -> String {
    synthetic_sp3_arcs(
        &[SyntheticArc::new(1, initial, SyntheticRecords::FullState)],
        epochs_j2000_s,
    )
}

/// Write an SP3-c position and velocity product from two-body truth arcs.
fn synthetic_sp3_arcs(arcs: &[SyntheticArc], epochs_j2000_s: &[i64]) -> String {
    assert!(arcs.len() <= 17, "one header satellite line");
    let mut options = IntegratorOptions::default();
    options.abs_tol = 1.0e-12;
    options.rel_tol = 1.0e-13;
    options.initial_step = 10.0;
    options.max_step = 60.0;
    let query_epochs = epochs_j2000_s
        .iter()
        .map(|&epoch| epoch as f64)
        .collect::<Vec<_>>();
    let arc_states = arcs
        .iter()
        .map(|arc| {
            let propagator = StatePropagator {
                initial: arc.initial,
                force_model: ForceModelKind::two_body(),
                integrator: IntegratorKind::Dp54,
                options,
                drag: None,
                space_weather: None,
            };
            propagator.ephemeris(&query_epochs).expect("truth arc")
        })
        .collect::<Vec<_>>();
    let provider = TdbEarthOrientationProvider::new();
    let mut out = String::new();
    out.push_str(&format!(
        "#cV{} {:>7} ORBIT IGS14 FIT  TST\n",
        format_calendar(2026, 6, 1, 0, 0, 0.0),
        epochs_j2000_s.len()
    ));
    out.push_str("## 2421  86400.00000000    60.00000000 61192 0.0000000000000\n");
    out.push_str(&format!("+  {:>3}   ", arcs.len()));
    for arc in arcs {
        out.push_str(&arc.sat.to_string());
    }
    for _ in arcs.len()..17 {
        out.push_str("  0");
    }
    out.push('\n');
    out.push_str("++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0\n");
    out.push_str("%c M  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n");
    out.push_str("%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n");
    out.push_str("%f  1.2500000  1.025000000  0.00000000000  0.000000000000000\n");
    out.push_str("%f  0.0000000  0.000000000  0.00000000000  0.000000000000000\n");
    out.push_str("%i    0    0    0    0      0      0      0      0         0\n");
    out.push_str("%i    0    0    0    0      0      0      0      0         0\n");
    for (epoch_index, &epoch) in epochs_j2000_s.iter().enumerate() {
        let (year, month, day, hour, minute, second) = civil_from_j2000_seconds(epoch);
        out.push_str(&format!(
            "*  {}\n",
            format_calendar(year, month, day, hour, minute, second as f64)
        ));
        let instant = instant_at(TimeScale::Gpst, epoch);
        let seed = EarthOrientation::from_instant(instant).expect("seed orientation");
        let tdb_seconds =
            j2000_seconds_from_split(seed.time_scales().jd_whole, seed.time_scales().tdb_fraction);
        let orientation = provider
            .orientation_at_tdb_seconds(tdb_seconds)
            .expect("orientation");
        for (arc, states) in arcs.iter().zip(&arc_states) {
            let sat = arc.sat;
            if arc.records == SyntheticRecords::Absent {
                out.push_str(&format!(
                    "P{sat}{:14.6}{:14.6}{:14.6}{:14.6}\n",
                    0.0, 0.0, 0.0, 999_999.999_999
                ));
                out.push_str(&format!(
                    "V{sat}{:14.6}{:14.6}{:14.6}{:14.6}\n",
                    0.0, 0.0, 0.0, 999_999.999_999
                ));
                continue;
            }
            let state = &states[epoch_index];
            let (position_itrf_km, velocity_itrf_km_s) = orientation
                .gcrf_to_itrf_state_km(state.position_array(), state.velocity_array())
                .expect("state transform");
            out.push_str(&format!(
                "P{sat}{:14.6}{:14.6}{:14.6}{:14.6}\n",
                position_itrf_km[0], position_itrf_km[1], position_itrf_km[2], 0.0
            ));
            let missing_velocity = match arc.records {
                SyntheticRecords::FullState => false,
                SyntheticRecords::PositionOnly => true,
                SyntheticRecords::PartialVelocity => epoch_index == 0,
                SyntheticRecords::Absent => unreachable!("written above"),
            };
            if missing_velocity {
                out.push_str(&format!(
                    "V{sat}{:14.6}{:14.6}{:14.6}{:14.6}\n",
                    0.0, 0.0, 0.0, 0.0
                ));
            } else {
                out.push_str(&format!(
                    "V{sat}{:14.6}{:14.6}{:14.6}{:14.6}\n",
                    velocity_itrf_km_s[0] * 10_000.0,
                    velocity_itrf_km_s[1] * 10_000.0,
                    velocity_itrf_km_s[2] * 10_000.0,
                    0.0
                ));
            }
        }
    }
    out.push_str("EOF\n");
    out
}

fn instant_at(scale: TimeScale, epoch_j2000_s: i64) -> Instant {
    let (jd_whole, fraction) = split_julian_date_from_j2000_seconds(epoch_j2000_s);
    Instant::from_julian_date(
        scale,
        JulianDateSplit::new(jd_whole, fraction).expect("valid split Julian date"),
    )
}

fn format_calendar(
    year: i64,
    month: i64,
    day: i64,
    hour: i64,
    minute: i64,
    seconds: f64,
) -> String {
    format!("{year:4} {month:>2} {day:>2} {hour:>2} {minute:>2} {seconds:11.8}")
}

fn core_listing_fixture(name: &str) -> String {
    let path = format!(
        "{}/../sidereon-core/tests/fixtures/listings/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("read {path}: {error}"))
}

/// Recorded 2026-08-04 GFZ ultra scenario: one bounded query answers the
/// newest published issue and its lag behind nominal without fetching any
/// product bytes.
#[test]
fn publication_status_answers_the_recorded_gfz_lag_scenario() {
    struct RecordedGfz {
        fetched: std::cell::RefCell<Vec<String>>,
    }
    impl ListingFetcher for RecordedGfz {
        fn fetch_listing(&self, url: &str) -> Result<ListingOutcome, ScoreboardError> {
            self.fetched.borrow_mut().push(url.to_string());
            assert_eq!(url, "https://isdc-data.gfz.de/gnss/products/ultra/w2430/");
            Ok(ListingOutcome::Available(core_listing_fixture(
                "gfz-ultra-w2430-20260804.html",
            )))
        }
    }

    let fetcher = RecordedGfz {
        fetched: std::cell::RefCell::new(Vec::new()),
    };
    let now = ProductDateTime::new(date(2026, 8, 4), 7, 8, 0).expect("query instant");
    let outcome = publication_status(AnalysisCenter::GfzUlt, ProductType::Sp3, now, &fetcher)
        .expect("supported line");

    match outcome {
        PublicationStatusOutcome::Published {
            product,
            listing_url,
            behind_nominal_minutes,
            next_issue,
        } => {
            let next_issue = next_issue.expect("cataloged GFZ ultra schedule");
            assert_eq!(product.date, date(2026, 8, 3));
            assert_eq!(product.issue, "0300");
            assert_eq!(product.filename, "GFZ0OPSULT_20262150300_02D_05M_ORB.SP3");
            assert_eq!(product.observed_at.as_deref(), Some("2026-08-04 08:20"));
            assert_eq!(
                listing_url,
                "https://isdc-data.gfz.de/gnss/products/ultra/w2430/"
            );
            assert_eq!(behind_nominal_minutes, 28 * 60 + 8);
            assert_eq!(next_issue.identity.date, date(2026, 8, 3));
            assert_eq!(next_issue.identity.issue.as_deref(), Some("0600"));
            assert_eq!(
                next_issue.due_at,
                ProductDateTime::new(date(2026, 8, 4), 8, 50, 0).unwrap()
            );
        }
        other => panic!("expected Published, got {other:?}"),
    }
    assert_eq!(
        fetcher.fetched.borrow().len(),
        1,
        "one listing GET answered the query"
    );
}

#[test]
fn publication_status_keeps_lines_without_a_nominal_schedule_queryable() {
    struct RecordedWum;
    impl ListingFetcher for RecordedWum {
        fn fetch_listing(&self, _url: &str) -> Result<ListingOutcome, ScoreboardError> {
            Ok(ListingOutcome::Available(
                "-rw-r--r-- 1 ftp ftp 123 Aug 4 00:30 WUM0MGXNRT_20262160000_02D_05M_ORB.SP3.gz\n"
                    .to_string(),
            ))
        }
    }

    let now = ProductDateTime::new(date(2026, 8, 4), 7, 8, 0).expect("query instant");
    let outcome = publication_status(AnalysisCenter::WumNrt, ProductType::Sp3, now, &RecordedWum)
        .expect("publication status remains available without a due schedule");
    match outcome {
        PublicationStatusOutcome::Published {
            product,
            behind_nominal_minutes,
            next_issue,
            ..
        } => {
            assert_eq!(product.issue, "0000");
            assert_eq!(behind_nominal_minutes, 7 * 60 + 8);
            assert!(next_issue.is_none());
        }
        other => panic!("expected Published, got {other:?}"),
    }
}

/// Recorded 2026-08-04 BKG state: the current week's directory does not
/// exist (authoritative 404), and the bounded walk-back answers from the
/// previous week's directory.
#[test]
fn publication_status_walks_back_when_the_current_week_directory_is_absent() {
    struct RecordedBkg;
    impl ListingFetcher for RecordedBkg {
        fn fetch_listing(&self, url: &str) -> Result<ListingOutcome, ScoreboardError> {
            match url {
                "https://igs.bkg.bund.de/root_ftp/IGS/products/2430/" => {
                    Ok(ListingOutcome::NotPosted(404))
                }
                "https://igs.bkg.bund.de/root_ftp/IGS/products/2429/" => Ok(
                    ListingOutcome::Available(core_listing_fixture("bkg-igs-2429-20260804.html")),
                ),
                other => panic!("unexpected listing URL {other}"),
            }
        }
    }

    let now = ProductDateTime::new(date(2026, 8, 4), 7, 8, 0).expect("query instant");
    let outcome = publication_status(AnalysisCenter::IgsUlt, ProductType::Sp3, now, &RecordedBkg)
        .expect("supported line");
    match outcome {
        PublicationStatusOutcome::Published {
            product,
            listing_url,
            ..
        } => {
            assert_eq!(product.date, date(2026, 7, 28));
            assert_eq!(product.issue, "1800");
            assert_eq!(
                listing_url,
                "https://igs.bkg.bund.de/root_ftp/IGS/products/2429/"
            );
        }
        other => panic!("expected Published, got {other:?}"),
    }
}

/// A transport failure is `Unreachable`, never `NothingPublished`, and never
/// falls back to an older directory whose answer would masquerade as lag.
#[test]
fn publication_status_reports_transport_failure_as_unreachable() {
    struct Down {
        calls: std::cell::RefCell<usize>,
    }
    impl ListingFetcher for Down {
        fn fetch_listing(&self, url: &str) -> Result<ListingOutcome, ScoreboardError> {
            *self.calls.borrow_mut() += 1;
            Err(ScoreboardError::InvalidArgument(format!(
                "connection refused fetching {url}"
            )))
        }
    }

    let fetcher = Down {
        calls: std::cell::RefCell::new(0),
    };
    let now = ProductDateTime::new(date(2026, 8, 4), 7, 8, 0).expect("query instant");
    let outcome = publication_status(AnalysisCenter::GfzUlt, ProductType::Sp3, now, &fetcher)
        .expect("supported line");
    match outcome {
        PublicationStatusOutcome::Unreachable {
            listing_url,
            reason,
        } => {
            assert_eq!(
                listing_url,
                "https://isdc-data.gfz.de/gnss/products/ultra/w2430/"
            );
            assert!(reason.contains("connection refused"), "{reason}");
        }
        other => panic!("expected Unreachable, got {other:?}"),
    }
    assert_eq!(*fetcher.calls.borrow(), 1, "no walk-back past an unknown");
}

/// Every listing answering with no objects of the line is the reachable
/// "nothing published" answer, carrying the URLs that were consulted.
#[test]
fn publication_status_distinguishes_nothing_published_from_unreachable() {
    struct EmptyWeeks;
    impl ListingFetcher for EmptyWeeks {
        fn fetch_listing(&self, _url: &str) -> Result<ListingOutcome, ScoreboardError> {
            Ok(ListingOutcome::NotPosted(404))
        }
    }

    let now = ProductDateTime::new(date(2026, 8, 4), 7, 8, 0).expect("query instant");
    let outcome = publication_status(AnalysisCenter::IgsUlt, ProductType::Sp3, now, &EmptyWeeks)
        .expect("supported line");
    assert_eq!(
        outcome,
        PublicationStatusOutcome::NothingPublished {
            listing_urls: vec![
                "https://igs.bkg.bund.de/root_ftp/IGS/products/2430/".to_string(),
                "https://igs.bkg.bund.de/root_ftp/IGS/products/2429/".to_string(),
            ],
        }
    );
}

/// A reachable archive serving an unrecognizable body (an error page, a
/// format change) is `Unreachable`, never `NothingPublished`: the closed
/// dialect detection refuses to convert "I cannot read this" into "nothing
/// is published here".
#[test]
fn publication_status_treats_an_unrecognizable_listing_as_unreachable() {
    struct ErrorPage;
    impl ListingFetcher for ErrorPage {
        fn fetch_listing(&self, _url: &str) -> Result<ListingOutcome, ScoreboardError> {
            Ok(ListingOutcome::Available(
                "<html><body><h1>503 Service Unavailable</h1></body></html>".to_string(),
            ))
        }
    }

    let now = ProductDateTime::new(date(2026, 8, 4), 7, 8, 0).expect("query instant");
    let outcome = publication_status(AnalysisCenter::GfzUlt, ProductType::Sp3, now, &ErrorPage)
        .expect("supported line");
    match outcome {
        PublicationStatusOutcome::Unreachable { reason, .. } => {
            assert!(reason.contains("unrecognized archive listing"), "{reason}");
        }
        other => panic!("expected Unreachable, got {other:?}"),
    }
}
