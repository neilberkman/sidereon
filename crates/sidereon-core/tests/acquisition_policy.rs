use serde_json::Value;
use sidereon_core::acquisition::{
    candidate_walk_step, catalog_source_action, product_request_target, resolve_product_redirect,
    summarize_catalog_sources, AcquisitionFailure, AcquisitionFailureKind, CandidateAttempt,
    CandidateWalkError, CandidateWalkStep, CenterAbsenceReason, CenterFailurePolicy,
    CenterIssueOutcome, CommonIssueError, CommonIssuePlan, CommonIssueRequirement, CommonIssueStep,
    ProductRequestRefusal, ProductRequestTarget, ProductSourceAction, ProductSourceOutcome,
    ProductSourceSummary, TransportFailureKind, MAX_PRODUCT_REDIRECTS,
};
use sidereon_core::data::{
    centers, product, AnalysisCenter, DataCatalogError, DistributionSource, ProductDate,
    ProductDateTime, ProductType, UltraIssue,
};

// --- Addresses ---------------------------------------------------------------

fn redirect_cases() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/acquisition/product_redirect_cases.json"
    );
    serde_json::from_slice(&std::fs::read(path).expect("case table")).expect("JSON")
}

fn text<'a>(case: &'a Value, field: &str) -> &'a str {
    case[field]
        .as_str()
        .unwrap_or_else(|| panic!("{field} in {case}"))
}

fn source(case: &Value) -> DistributionSource {
    [
        DistributionSource::Direct,
        DistributionSource::NasaCddis,
        DistributionSource::LocalFile,
        DistributionSource::InMemory,
    ]
    .into_iter()
    .find(|source| source.code() == text(case, "source"))
    .expect("source")
}

fn outcome(result: Result<ProductRequestTarget, ProductRequestRefusal>) -> Value {
    match result {
        Ok(target) => {
            assert!(target.url.starts_with("https://"), "{}", target.url);
            serde_json::json!({
                "url": target.url,
                "host": target.host,
                "credentials": target.credentials.code(),
                "upgraded_from_http": target.upgraded_from_http,
            })
        }
        Err(refusal) => serde_json::json!({ "refusal": refusal.code() }),
    }
}

#[test]
fn addresses_follow_the_case_table() {
    let table = redirect_cases();
    assert_eq!(table["max_redirects"], u64::from(MAX_PRODUCT_REDIRECTS));
    let first = table["first_requests"].as_array().expect("first requests");
    let redirects = table["redirects"].as_array().expect("redirects");
    assert_eq!((first.len(), redirects.len()), (23, 105));
    for case in first {
        let result = product_request_target(source(case), text(case, "url"));
        assert_eq!(outcome(result), case["expect"], "{case}");
    }
    for case in redirects {
        let followed =
            u8::try_from(case["redirects_followed"].as_u64().expect("count")).expect("small count");
        let result = resolve_product_redirect(
            source(case),
            text(case, "current"),
            text(case, "location"),
            followed,
        );
        assert_eq!(outcome(result), case["expect"], "{case}");
    }
}

#[test]
fn redirect_flows_end_as_the_case_table_says() {
    let table = redirect_cases();
    let flows = table["flows"].as_array().expect("flows");
    assert_eq!(flows.len(), 5);
    for flow in flows {
        let source = source(flow);
        let first = product_request_target(source, text(flow, "url")).expect("first request");
        let mut requested = vec![first];
        let mut refusal = Value::Null;
        for (followed, location) in flow["locations"]
            .as_array()
            .expect("list")
            .iter()
            .enumerate()
        {
            assert_eq!(refusal, Value::Null, "only the last location is refused");
            let current = &requested.last().expect("current").url;
            match resolve_product_redirect(
                source,
                current,
                location.as_str().expect("location"),
                u8::try_from(followed).expect("small count"),
            ) {
                Ok(target) => requested.push(target),
                Err(error) => refusal = error.code().into(),
            }
        }
        let urls: Vec<&str> = requested.iter().map(|target| target.url.as_str()).collect();
        let credentials: Vec<&str> = requested
            .iter()
            .map(|target| target.credentials.code())
            .collect();
        assert_eq!(serde_json::json!(urls), flow["expect"]["urls"], "{flow}");
        assert_eq!(
            serde_json::json!(credentials),
            flow["expect"]["credentials"],
            "{flow}"
        );
        assert_eq!(refusal, flow["expect"]["refusal"], "{flow}");
    }
}

/// Every string over a small set of URL pieces gives a refusal or an https
/// address on one of the two hosts, and a returned address is a fixed point.
#[test]
fn no_combination_of_url_pieces_leaves_https_or_the_two_hosts() {
    const PIECES: [&str; 16] = [
        "http",
        "https",
        ":",
        "/",
        "//",
        "@",
        "?",
        "#",
        ".",
        "..",
        "443",
        "80",
        "\\",
        "%2e",
        "cddis.nasa.gov",
        "example.org",
    ];
    let current = "https://urs.earthdata.nasa.gov/oauth/a?code=1";
    let mut accepted = 0;
    for length in 0..=5u32 {
        for number in 0..PIECES.len().pow(length) {
            let mut location = String::new();
            let mut rest = number;
            for _ in 0..length {
                location.push_str(PIECES[rest % PIECES.len()]);
                rest /= PIECES.len();
            }
            let Ok(target) =
                resolve_product_redirect(DistributionSource::NasaCddis, current, &location, 0)
            else {
                continue;
            };
            accepted += 1;
            let after_scheme = target.url.strip_prefix("https://").expect("https");
            let authority = after_scheme
                .split(['/', '?', '#'])
                .next()
                .expect("authority");
            assert_eq!(authority, target.host, "{location}");
            assert!(
                ["cddis.nasa.gov", "urs.earthdata.nasa.gov"].contains(&authority),
                "{location}"
            );
            assert!(!target.url.contains(['#', '\\']), "{location}");
            let again = product_request_target(DistributionSource::NasaCddis, &target.url)
                .expect("returned address is allowed");
            assert_eq!(again.url, target.url, "{location}");
        }
    }
    assert!(accepted > 1_000);
}

#[test]
fn every_cataloged_https_location_is_an_allowed_first_request() {
    let day = ProductDate::new(2026, 7, 12).expect("date");
    let mut checked = 0;
    for &center in centers() {
        for family in [
            ProductType::Sp3,
            ProductType::Clk,
            ProductType::Ionex,
            ProductType::Nav,
        ] {
            let sample = sidereon_core::data::default_sample(center, family);
            let Ok(sample) = sample else { continue };
            let Ok(product) = product(center, family, day, Some(sample), None)
                .or_else(|_| product(center, family, day, Some(sample), Some("0000")))
            else {
                continue;
            };
            for source in [DistributionSource::Direct, DistributionSource::NasaCddis] {
                let Ok(location) = product.distribution_location(source) else {
                    continue;
                };
                let url = location.original_url.expect("network source");
                if url.starts_with("ftp://") {
                    continue;
                }
                let target = product_request_target(source, &url).expect("allowed");
                assert_eq!(target.url, url);
                checked += 1;
            }
        }
    }
    assert!(checked >= 12, "{checked}");
}

#[test]
fn refusals_and_debug_output_hold_no_secret() {
    let current = "https://urs.earthdata.nasa.gov/oauth/a";
    for location in [
        "http://user:secret@cddis.nasa.gov/cb?code=secret",
        "https://secret.example.org/secret?code=secret",
        "https://cddis.nasa.gov:8443/secret",
        "secret://secret",
    ] {
        let refusal = resolve_product_redirect(DistributionSource::NasaCddis, current, location, 0)
            .expect_err("refused");
        assert!(!format!("{refusal} {refusal:?}").contains("secret"));
    }
    let target = resolve_product_redirect(
        DistributionSource::NasaCddis,
        current,
        "http://cddis.nasa.gov/cb?code=secret",
        0,
    )
    .expect("upgraded");
    assert_eq!(target.url, "https://cddis.nasa.gov/cb?code=secret");
    assert!(!format!("{target:?}").contains("secret"));
}

// --- Source order ------------------------------------------------------------

#[test]
fn only_a_rejection_a_failed_login_or_the_cache_stops_the_list() {
    use ProductSourceOutcome::*;
    for outcome in [NotPublished, OfflineMiss, Retired, NotCarried, Unavailable] {
        assert_eq!(
            catalog_source_action(outcome),
            ProductSourceAction::Continue
        );
    }
    for outcome in [Rejected, LoginFailed, CacheFailed] {
        assert_eq!(catalog_source_action(outcome), ProductSourceAction::Stop);
    }
}

#[test]
fn source_summary_table() {
    use ProductSourceOutcome::*;
    let absent = Some(ProductSourceSummary::Absent);
    let failed = |attempt| Some(ProductSourceSummary::Failed { attempt });
    let table: [(&[ProductSourceOutcome], Option<ProductSourceSummary>); 22] = [
        (&[], None),
        (&[NotPublished], absent),
        (&[OfflineMiss], absent),
        (&[NotCarried], failed(0)),
        (&[Retired], failed(0)),
        (&[Unavailable], failed(0)),
        (&[Rejected], failed(0)),
        (&[NotPublished, NotCarried], absent),
        (&[NotCarried, NotPublished], absent),
        (&[NotCarried, OfflineMiss], absent),
        (&[NotCarried, NotCarried], failed(0)),
        (&[NotPublished, Unavailable], failed(1)),
        (&[Unavailable, NotPublished, Unavailable], failed(0)),
        (&[NotPublished, Retired], failed(1)),
        (&[Retired, Unavailable], failed(1)),
        (&[Unavailable, Rejected], failed(1)),
        (&[Retired, NotPublished, Rejected], failed(2)),
        (&[LoginFailed], failed(0)),
        (&[NotPublished, LoginFailed], failed(1)),
        (&[Unavailable, LoginFailed], failed(1)),
        (&[CacheFailed], failed(0)),
        (&[NotPublished, CacheFailed], failed(1)),
    ];
    for (outcomes, summary) in table {
        assert_eq!(summarize_catalog_sources(outcomes), summary, "{outcomes:?}");
    }
}

#[test]
fn outcome_names() {
    let codes: Vec<&str> = ProductSourceOutcome::ALL
        .iter()
        .map(|outcome| outcome.code())
        .collect();
    assert_eq!(
        codes,
        [
            "not_published",
            "offline_miss",
            "retired",
            "not_carried",
            "unavailable",
            "rejected",
            "login_failed",
            "cache_failed",
        ]
    );
    for &outcome in ProductSourceOutcome::ALL {
        assert_eq!(
            ProductSourceOutcome::from_code(outcome.code()),
            Some(outcome)
        );
    }
    for code in ["", "Rejected", "absent"] {
        assert_eq!(ProductSourceOutcome::from_code(code), None);
    }
}

// --- Failures ----------------------------------------------------------------

#[test]
fn failure_names_are_the_ones_of_the_reports() {
    let codes: Vec<&str> = AcquisitionFailureKind::ALL
        .iter()
        .map(|kind| kind.code())
        .collect();
    assert_eq!(
        codes,
        [
            "authentication_required",
            "authentication_failed",
            "authorization_denied",
            "product_not_published",
            "retired_endpoint",
            "redirect_policy_failure",
            "malformed_url",
            "transport_failure",
            "http_client_failure",
            "http_status",
            "invalid_content_type",
            "error_document",
            "content_length_mismatch",
            "download_size_exceeded",
            "checksum_mismatch",
            "decompression_failure",
            "product_validation_failure",
            "cache_read_failure",
            "cache_write_failure",
            "offline_cache_miss",
            "unsupported_distribution",
            "unclassified_failure",
        ]
    );
    for &kind in AcquisitionFailureKind::ALL {
        assert_eq!(AcquisitionFailureKind::from_code(kind.code()), Some(kind));
        assert_eq!(kind.is_own_host(), kind.code().starts_with("cache_"));
    }
    for code in ["", "transport", "unclassified", "HTTP_STATUS"] {
        assert_eq!(AcquisitionFailureKind::from_code(code), None);
    }
}

#[test]
fn failure_of_an_http_status() {
    use AcquisitionFailureKind::*;
    let table = [
        (0, Some(Transport)),
        (99, Some(Transport)),
        (100, Some(HttpStatus)),
        (200, None),
        (299, None),
        (302, Some(RedirectPolicyFailure)),
        (400, Some(HttpStatus)),
        (403, Some(AuthorizationDenied)),
        (404, Some(ProductNotPublished)),
        (410, Some(RetiredEndpoint)),
        (429, Some(HttpStatus)),
        (599, Some(HttpStatus)),
        (600, Some(Transport)),
    ];
    for (status, kind) in table {
        for stated in [false, true] {
            assert_eq!(AcquisitionFailureKind::from_status(status, stated), kind);
        }
    }
    let of_401 = |stated| AcquisitionFailureKind::from_status(401, stated);
    assert_eq!(of_401(false), Some(AuthenticationRequired));
    assert_eq!(of_401(true), Some(AuthenticationFailed));
}

#[test]
fn transport_failure_names() {
    use TransportFailureKind::*;
    for (kind, code) in [
        (Timeout, "timeout"),
        (Connection, "connection"),
        (FtpRefused, "ftp_perm"),
        (Other, "other"),
        (InvalidStatus(0), "http_0"),
        (InvalidStatus(-1), "http_-1"),
        (InvalidStatus(600), "http_600"),
    ] {
        assert_eq!(kind.code(), code);
        assert_eq!(TransportFailureKind::from_code(code), Some(kind));
    }
    for code in ["", "http_", "http_503", "http_0600", "http_+600", "Timeout"] {
        assert_eq!(TransportFailureKind::from_code(code), None, "{code}");
    }
}

#[test]
fn outcome_of_every_failure() {
    use AcquisitionFailureKind as Kind;
    use DistributionSource::{Direct, NasaCddis};
    use ProductSourceOutcome::*;
    for &kind in Kind::ALL {
        let (direct, cddis) = match kind {
            Kind::ProductNotPublished => (NotPublished, NotPublished),
            Kind::OfflineCacheMiss => (OfflineMiss, OfflineMiss),
            Kind::RetiredEndpoint => (Retired, Retired),
            Kind::UnsupportedDistribution => (NotCarried, NotCarried),
            Kind::Transport => (Unavailable, Unavailable),
            Kind::AuthenticationRequired
            | Kind::AuthenticationFailed
            | Kind::AuthorizationDenied => (Rejected, LoginFailed),
            Kind::CacheRead | Kind::CacheWrite => (CacheFailed, CacheFailed),
            _ => (Rejected, Rejected),
        };
        let outcome = |source| AcquisitionFailure::new(kind, source).outcome();
        assert_eq!((outcome(Direct), outcome(NasaCddis)), (direct, cddis));
    }
    let of_status = |status| {
        AcquisitionFailure::new(Kind::HttpStatus, Direct)
            .with_status(Some(status))
            .outcome()
    };
    for status in [408, 429, 500, 503, 599] {
        assert_eq!(of_status(status), Unavailable, "{status}");
    }
    for status in [100, 400, 405, 451, 499] {
        assert_eq!(of_status(status), Rejected, "{status}");
    }
    let of_transport = |kind| {
        AcquisitionFailure::new(Kind::Transport, Direct)
            .with_transport(Some(kind))
            .outcome()
    };
    use TransportFailureKind as Transport;
    for kind in [Transport::Timeout, Transport::Connection, Transport::Other] {
        assert_eq!(of_transport(kind), Unavailable);
    }
    for kind in [Transport::FtpRefused, Transport::InvalidStatus(600)] {
        assert_eq!(of_transport(kind), Rejected);
    }
}

#[test]
fn a_web_page_from_the_login_host_is_a_failed_login() {
    use ProductSourceOutcome::{LoginFailed, Rejected};
    let login = "https://urs.earthdata.nasa.gov/oauth/authorize";
    for kind in [
        AcquisitionFailureKind::InvalidContentType,
        AcquisitionFailureKind::ErrorDocument,
    ] {
        for (source, url, outcome) in [
            (DistributionSource::NasaCddis, Some(login), LoginFailed),
            (DistributionSource::NasaCddis, None, Rejected),
            (
                DistributionSource::NasaCddis,
                Some("https://cddis.nasa.gov/archive/x"),
                Rejected,
            ),
            (
                DistributionSource::NasaCddis,
                Some("https://urs.earthdata.nasa.gov.example.org/"),
                Rejected,
            ),
            (DistributionSource::Direct, Some(login), Rejected),
        ] {
            let failure = AcquisitionFailure::new(kind, source).with_url(url);
            assert_eq!(failure.outcome(), outcome, "{failure:?}");
        }
    }
}

// --- Walk --------------------------------------------------------------------

/// Walk until a source gives the product or the walk ends. `answers` has the
/// outcomes of the sources for each candidate, `None` for the product.
fn walk(
    answers: &[&[Option<ProductSourceOutcome>]],
) -> (Vec<CandidateAttempt>, Option<CandidateWalkStep>) {
    let mut attempts = Vec::new();
    loop {
        let step = candidate_walk_step(answers.len(), answers[0].len(), &attempts).expect("step");
        let CandidateWalkStep::Ask { candidate, source } = step else {
            return (attempts, Some(step));
        };
        let Some(outcome) = answers[candidate][source] else {
            return (attempts, None);
        };
        attempts.push(CandidateAttempt::failed(candidate, source, outcome));
    }
}

#[test]
fn walk_over_candidates() {
    use ProductSourceOutcome::*;
    let absent = Some(CandidateWalkStep::Exhausted { failure: None });
    let result = |failure| {
        Some(CandidateWalkStep::Exhausted {
            failure: Some(failure),
        })
    };
    let stopped = |attempt| Some(CandidateWalkStep::Stopped { attempt });
    let (no, down, login) = (Some(NotPublished), Some(Unavailable), Some(LoginFailed));
    let (bad, cache, gone, offline, none) = (
        Some(Rejected),
        Some(CacheFailed),
        Some(Retired),
        Some(OfflineMiss),
        Some(NotCarried),
    );
    let product = None;
    type Row<'a> = (
        &'a [&'a [Option<ProductSourceOutcome>]],
        usize,
        Option<CandidateWalkStep>,
    );
    let table: &[Row<'_>] = &[
        // One source: only an answer that the candidate is not there goes on.
        (&[&[no], &[product]], 1, None),
        (&[&[no], &[no]], 2, absent),
        (&[&[offline], &[offline]], 2, absent),
        (&[&[down], &[product]], 1, stopped(0)),
        (&[&[login], &[product]], 1, stopped(0)),
        (&[&[gone], &[product]], 1, stopped(0)),
        (&[&[none], &[product]], 1, stopped(0)),
        (&[&[bad], &[product]], 1, stopped(0)),
        (&[&[no], &[down], &[product]], 2, stopped(1)),
        // One source does not have it and the other fails, in both orders.
        (&[&[no, down], &[product, product]], 2, None),
        (&[&[down, no], &[product, product]], 2, None),
        (&[&[no, login], &[product, product]], 2, None),
        (&[&[login, no], &[product, product]], 2, None),
        (&[&[no, gone], &[product, product]], 2, None),
        (&[&[gone, no], &[product, product]], 2, None),
        (&[&[no, none], &[product, product]], 2, None),
        (&[&[none, no], &[product, product]], 2, None),
        // A failed source is followed by the next one for the same candidate.
        (&[&[login, product]], 1, None),
        (&[&[down, product]], 1, None),
        // It is not asked again, a source without the product is.
        (&[&[no, down], &[no, product], &[no, product]], 4, result(1)),
        (
            &[&[login, no], &[product, no], &[product, no]],
            4,
            result(0),
        ),
        (&[&[no, gone], &[no, product]], 3, None),
        (&[&[no, gone], &[no, gone]], 4, result(1)),
        // The first failure is the result, not a later one.
        (&[&[no, login], &[down, product]], 3, stopped(1)),
        (&[&[no, gone], &[no, down]], 4, result(1)),
        // No source says that it is not there.
        (&[&[down, login], &[product, product]], 2, stopped(0)),
        (&[&[login, down], &[product, product]], 2, stopped(0)),
        (&[&[gone, gone], &[product, product]], 2, stopped(0)),
        (&[&[none, down], &[product, product]], 2, stopped(1)),
        (&[&[none, none], &[product, product]], 2, stopped(0)),
        (&[&[offline, down], &[product, product]], 2, stopped(1)),
        (&[&[offline, none], &[offline, none]], 4, absent),
        // A rejection ends the walk at once, with itself.
        (&[&[bad, product]], 1, stopped(0)),
        (&[&[bad, no], &[product, product]], 1, stopped(0)),
        (&[&[down, bad], &[product, product]], 2, stopped(1)),
        (&[&[login, bad], &[product, product]], 2, stopped(1)),
        (&[&[gone, bad], &[product, product]], 2, stopped(1)),
        (&[&[none, bad], &[product, product]], 2, stopped(1)),
        (&[&[no, login], &[bad, product]], 3, stopped(2)),
        (&[&[no, bad], &[bad, product]], 3, stopped(2)),
        // But not after a source that does not have the candidate.
        (&[&[no, bad], &[product, product]], 2, None),
        (&[&[no, bad], &[no, product]], 3, None),
        (&[&[no, bad], &[no, no]], 4, result(1)),
        (&[&[no, bad], &[no, bad]], 4, result(1)),
        (&[&[no, no], &[no, bad]], 4, result(3)),
        (&[&[no, bad], &[down, bad]], 4, stopped(3)),
        (&[&[no, bad], &[down, no], &[no, product]], 4, None),
        (
            &[&[login, no], &[product, bad], &[product, product]],
            3,
            stopped(2),
        ),
        // Without network access the cache lacks the candidate instead.
        (&[&[offline, bad], &[product, product]], 2, None),
        (&[&[offline, bad], &[offline, product]], 3, None),
        (&[&[offline, bad], &[offline, offline]], 4, result(1)),
        (&[&[offline, bad], &[bad, product]], 3, stopped(2)),
        (&[&[offline, bad], &[offline, cache]], 4, stopped(3)),
        (&[&[none, offline, bad], &[none, offline, product]], 5, None),
        (
            &[&[down, offline, bad], &[product, product, product]],
            3,
            stopped(2),
        ),
        // The next source is not asked for the rejected candidate.
        (&[&[no, bad, product], &[no, no, product]], 4, None),
        (&[&[down, no, bad], &[product, no, bad]], 5, result(0)),
        // A cache that cannot be used always ends the walk.
        (&[&[cache, product]], 1, stopped(0)),
        (&[&[no, cache], &[product, product]], 2, stopped(1)),
        (&[&[no, bad], &[cache, product]], 3, stopped(2)),
    ];
    for (answers, asked, end) in table {
        let (attempts, step) = walk(answers);
        assert_eq!((attempts.len(), step), (*asked, *end), "{answers:?}");
    }
}

/// The candidates of a common issue come one at a time.
#[test]
fn a_walk_can_get_more_candidates() {
    use ProductSourceOutcome::{LoginFailed, NotPublished};
    let mut attempts = vec![
        CandidateAttempt::failed(0, 0, LoginFailed),
        CandidateAttempt::delivered(0, 1),
    ];
    let exhausted = Ok(CandidateWalkStep::Exhausted { failure: Some(0) });
    assert_eq!(candidate_walk_step(1, 2, &attempts), exhausted);
    let ask = |candidate, source| Ok(CandidateWalkStep::Ask { candidate, source });
    assert_eq!(candidate_walk_step(2, 2, &attempts), ask(1, 1));
    attempts.push(CandidateAttempt::failed(1, 1, NotPublished));
    assert_eq!(candidate_walk_step(2, 2, &attempts), exhausted);
    assert_eq!(candidate_walk_step(3, 2, &attempts), ask(2, 1));
}

#[test]
fn a_walk_refuses_attempts_it_did_not_ask_for() {
    use ProductSourceOutcome::{NotPublished, Rejected, Unavailable};
    let failed = CandidateAttempt::failed;
    let unexpected = |attempt| Err(CandidateWalkError::UnexpectedAttempt { attempt });
    for (attempts, refusal) in [
        (vec![failed(0, 1, NotPublished)], unexpected(0)),
        (vec![failed(1, 0, NotPublished)], unexpected(0)),
        (
            vec![failed(0, 0, Rejected), failed(0, 1, NotPublished)],
            unexpected(1),
        ),
        // The source is not asked again.
        (
            vec![
                failed(0, 0, Unavailable),
                failed(0, 1, NotPublished),
                failed(1, 0, NotPublished),
            ],
            unexpected(2),
        ),
        (
            vec![
                failed(0, 0, Unavailable),
                failed(0, 1, Unavailable),
                failed(1, 0, NotPublished),
            ],
            unexpected(2),
        ),
        (
            vec![
                CandidateAttempt::delivered(0, 0),
                failed(0, 1, NotPublished),
            ],
            unexpected(1),
        ),
    ] {
        assert_eq!(
            candidate_walk_step(2, 2, &attempts),
            refusal,
            "{attempts:?}"
        );
    }
    let two = [failed(0, 0, NotPublished), failed(1, 0, NotPublished)];
    assert_eq!(candidate_walk_step(1, 1, &two), unexpected(1));
    assert_eq!(
        candidate_walk_step(1, 0, &[]),
        Err(CandidateWalkError::NoSources)
    );
    assert_eq!(
        candidate_walk_step(0, 1, &[]),
        Ok(CandidateWalkStep::Exhausted { failure: None })
    );
}

// --- Centers -----------------------------------------------------------------

#[test]
fn absence_reasons_have_the_names_of_the_failures() {
    use CenterAbsenceReason::*;
    for (reason, code, failure) in [
        (NoCandidate, "no_candidate", false),
        (CatalogUnavailable, "catalog_unavailable", false),
        (OfflineCacheMiss, "offline_cache_miss", false),
        (ProductNotPublished, "product_not_published", false),
        (ChecksumMismatch, "checksum_mismatch", true),
        (HttpStatus, "http_status", true),
        (Transport, "transport_failure", true),
        (AuthenticationFailed, "authentication_failed", true),
        (Unclassified, "unclassified_failure", true),
    ] {
        assert_eq!((reason.code(), reason.is_failure()), (code, failure));
    }
    for &reason in CenterAbsenceReason::ALL {
        assert_eq!(CenterAbsenceReason::from_code(reason.code()), Some(reason));
        let untried = matches!(reason, NoCandidate | CatalogUnavailable);
        assert_eq!(reason.failure().is_none(), untried);
    }
    for &kind in AcquisitionFailureKind::ALL {
        let reason = CenterAbsenceReason::from_failure(kind);
        assert_eq!(reason.is_none(), kind.is_own_host());
        assert_eq!(
            reason.and_then(CenterAbsenceReason::failure),
            reason.map(|_| kind)
        );
    }
    let earlier = CenterAbsenceReason::from_code("unclassified");
    assert_eq!(earlier, Some(Unclassified));
    assert_eq!(CenterAbsenceReason::from_code("cache_write_failure"), None);
    assert_eq!(CenterFailurePolicy::default(), CenterFailurePolicy::Stop);
}

// --- Common issue ------------------------------------------------------------

use AnalysisCenter::{CodUlt, Esa, EsaUlt, GfzUlt, Igs, IgsUlt, WumNrt};
use CenterIssueOutcome::{Absent, Available, Failed};
use CommonIssueRequirement::{All, AtLeast};

fn at(day: u8, hour: u8, minute: u8) -> ProductDateTime {
    let date = ProductDate::new(2026, 10, day).expect("date");
    ProductDateTime::new(date, hour, minute, 0).expect("time")
}

fn issue(day: u8, time: &str) -> UltraIssue {
    UltraIssue::new(ProductDate::new(2026, 10, day).expect("date"), time).expect("issue")
}

type Probes = Vec<(AnalysisCenter, u8, String)>;

/// Run a plan against an archive given as a function.
fn run(
    plan: &mut CommonIssuePlan,
    archive: impl Fn(AnalysisCenter, u8, &str) -> CenterIssueOutcome,
) -> (Probes, CommonIssueStep) {
    let mut probes = Vec::new();
    loop {
        match plan.step() {
            CommonIssueStep::Probe { center, issue } => {
                let probe = (center, issue.date.day, issue.issue.clone());
                assert!(!probes.contains(&probe), "asked twice: {probe:?}");
                let outcome = archive(center, issue.date.day, &issue.issue);
                plan.record(center, &issue, outcome).expect("current probe");
                probes.push(probe);
            }
            end => return (probes, end),
        }
    }
}

fn probes(list: &[(AnalysisCenter, u8, &str)]) -> Probes {
    list.iter()
        .map(|(center, day, issue)| (*center, *day, (*issue).to_string()))
        .collect()
}

fn selected(day: u8, time: &str, available: &[AnalysisCenter]) -> CommonIssueStep {
    CommonIssueStep::Selected {
        issue: issue(day, time),
        available: available.to_vec(),
    }
}

/// ESA has not published the 1800 issue yet.
fn late_esa(center: AnalysisCenter, day: u8, time: &str) -> CenterIssueOutcome {
    if center == EsaUlt && day == 30 && time == "1800" {
        Absent
    } else {
        Available
    }
}

#[test]
fn a_late_center_moves_all_centers_to_the_older_issue() {
    let mut plan = CommonIssuePlan::new(&[IgsUlt, EsaUlt], at(30, 20, 0), All).expect("plan");
    let (asked, end) = run(&mut plan, late_esa);
    assert_eq!(
        asked,
        probes(&[
            (IgsUlt, 30, "1800"),
            (EsaUlt, 30, "1800"),
            (IgsUlt, 30, "1200"),
            (EsaUlt, 30, "1200"),
        ])
    );
    assert_eq!(end, selected(30, "1200", &[IgsUlt, EsaUlt]));
}

#[test]
fn an_issue_that_one_center_does_not_catalog_is_not_asked_for() {
    // GFZ also has 2100, which ESA and IGS do not catalog.
    let centers = [GfzUlt, EsaUlt, IgsUlt];
    let mut plan = CommonIssuePlan::new(&centers, at(30, 23, 0), All).expect("plan");
    let (asked, end) = run(&mut plan, |_, _, _| Available);
    assert_eq!(
        asked,
        probes(&[
            (GfzUlt, 30, "1800"),
            (EsaUlt, 30, "1800"),
            (IgsUlt, 30, "1800"),
        ])
    );
    assert_eq!(end, selected(30, "1800", &centers));

    let mut plan = CommonIssuePlan::new(&centers, at(30, 23, 0), AtLeast(1)).expect("plan");
    let (asked, end) = run(&mut plan, |_, _, _| Available);
    assert_eq!(asked, probes(&[(GfzUlt, 30, "2100")]));
    assert_eq!(end, selected(30, "2100", &[GfzUlt]));
}

/// `wum_nrt` is no ultra-rapid center, but its catalog entry lists issues, so it is
/// asked and counted like the others.
#[test]
fn the_near_real_time_center_takes_part() {
    // Hourly issues: 2300 is Wuhan's alone, 1800 is the newest in common.
    let centers = [WumNrt, IgsUlt];
    let mut plan = CommonIssuePlan::new(&centers, at(30, 23, 30), All).expect("plan");
    let (asked, end) = run(&mut plan, |_, _, _| Available);
    assert_eq!(asked, probes(&[(WumNrt, 30, "1800"), (IgsUlt, 30, "1800")]));
    assert_eq!(end, selected(30, "1800", &centers));

    // An issue it lacks is not selected for all.
    let mut plan = CommonIssuePlan::new(&centers, at(30, 23, 30), All).expect("plan");
    let (_, end) = run(&mut plan, |center, _, time| {
        if center == WumNrt && time == "1800" {
            Absent
        } else {
            Available
        }
    });
    assert_eq!(end, selected(30, "1200", &centers));

    // It counts for a stated number, and is enough for a plan of its own.
    let mut plan = CommonIssuePlan::new(&centers, at(30, 23, 30), AtLeast(2)).expect("plan");
    let (_, end) = run(&mut plan, |_, _, _| Available);
    assert_eq!(end, selected(30, "1800", &centers));
    let mut plan = CommonIssuePlan::new(&[WumNrt], at(30, 23, 30), All).expect("plan");
    let (asked, end) = run(&mut plan, |_, _, _| Available);
    assert_eq!(asked, probes(&[(WumNrt, 30, "2300")]));
    assert_eq!(end, selected(30, "2300", &[WumNrt]));
}

#[test]
fn a_stated_number_still_asks_every_center_for_the_selected_issue() {
    let centers = [IgsUlt, GfzUlt, EsaUlt];
    let mut plan = CommonIssuePlan::new(&centers, at(30, 20, 0), AtLeast(2)).expect("plan");
    let (asked, end) = run(&mut plan, late_esa);
    assert_eq!(
        asked,
        probes(&[
            (IgsUlt, 30, "1800"),
            (GfzUlt, 30, "1800"),
            (EsaUlt, 30, "1800"),
        ])
    );
    assert_eq!(end, selected(30, "1800", &[IgsUlt, GfzUlt]));

    // Two late centers: the issue is left without asking the third one.
    let mut plan = CommonIssuePlan::new(&centers, at(30, 20, 0), AtLeast(2)).expect("plan");
    let (asked, end) = run(
        &mut plan,
        |_, _, time| {
            if time == "1800" {
                Absent
            } else {
                Available
            }
        },
    );
    // GFZ alone catalogs 1500, so nobody is asked for it.
    assert_eq!(
        asked,
        probes(&[
            (IgsUlt, 30, "1800"),
            (GfzUlt, 30, "1800"),
            (IgsUlt, 30, "1200"),
            (GfzUlt, 30, "1200"),
            (EsaUlt, 30, "1200"),
        ])
    );
    assert_eq!(end, selected(30, "1200", &centers));
}

#[test]
fn code_ultra_limits_all_to_the_midnight_issue() {
    let centers = [CodUlt, GfzUlt];
    let mut plan = CommonIssuePlan::new(&centers, at(30, 20, 0), All).expect("plan");
    let (asked, end) = run(&mut plan, |_, _, _| Available);
    assert_eq!(asked, probes(&[(CodUlt, 30, "0000"), (GfzUlt, 30, "0000")]));
    assert_eq!(end, selected(30, "0000", &centers));
}

#[test]
fn the_search_goes_on_to_the_day_before_and_ends_there() {
    let centers = [IgsUlt, EsaUlt];
    let mut plan = CommonIssuePlan::new(&centers, at(30, 0, 30), All).expect("plan");
    let (asked, end) = run(
        &mut plan,
        |_, day, _| if day == 30 { Absent } else { Available },
    );
    assert_eq!(
        asked,
        probes(&[
            (IgsUlt, 30, "0000"),
            (IgsUlt, 29, "1800"),
            (EsaUlt, 29, "1800"),
        ])
    );
    assert_eq!(end, selected(29, "1800", &centers));

    let mut plan = CommonIssuePlan::new(&centers, at(30, 0, 30), All).expect("plan");
    let (asked, end) = run(&mut plan, |_, _, _| Absent);
    // One center per issue is enough to leave it: 30 0000 and four of day 29.
    assert_eq!(asked.len(), 5);
    assert_eq!(end, CommonIssueStep::Exhausted);
}

#[test]
fn a_failed_center_leaves_the_plan() {
    let centers = [IgsUlt, EsaUlt, GfzUlt];
    let fail_esa = |center, _: u8, _: &str| if center == EsaUlt { Failed } else { Available };
    let mut plan = CommonIssuePlan::new(&centers, at(30, 20, 0), All).expect("plan");
    let (asked, end) = run(&mut plan, fail_esa);
    assert_eq!(asked.len(), 3);
    assert_eq!(end, selected(30, "1800", &[IgsUlt, GfzUlt]));

    // A stated number is not lowered.
    let mut plan = CommonIssuePlan::new(&centers, at(30, 20, 0), AtLeast(3)).expect("plan");
    let (asked, end) = run(&mut plan, fail_esa);
    assert_eq!(asked, probes(&[(IgsUlt, 30, "1800"), (EsaUlt, 30, "1800")]));
    assert_eq!(end, CommonIssueStep::Exhausted);

    let mut plan = CommonIssuePlan::new(&centers, at(30, 20, 0), All).expect("plan");
    let (asked, end) = run(&mut plan, |_, _, _| Failed);
    assert_eq!(asked.len(), 3);
    assert_eq!(end, CommonIssueStep::Exhausted);
}

#[test]
fn the_newest_issue_of_the_remaining_centers_is_selected_after_a_failure() {
    // ESA lacks 1800 and fails at 1200: IGS and GFZ have 1800 in common.
    let centers = [IgsUlt, EsaUlt, GfzUlt];
    let mut plan = CommonIssuePlan::new(&centers, at(30, 20, 0), All).expect("plan");
    let (asked, end) = run(&mut plan, |center, _, time| match (center, time) {
        (EsaUlt, "1800") => Absent,
        (EsaUlt, _) => Failed,
        _ => Available,
    });
    assert_eq!(
        asked,
        probes(&[
            (IgsUlt, 30, "1800"),
            (EsaUlt, 30, "1800"),
            (IgsUlt, 30, "1200"),
            (EsaUlt, 30, "1200"),
            (GfzUlt, 30, "1800"),
        ])
    );
    assert_eq!(end, selected(30, "1800", &[IgsUlt, GfzUlt]));
}

#[test]
fn only_the_current_probe_can_be_recorded() {
    let mut plan = CommonIssuePlan::new(&[IgsUlt, EsaUlt], at(30, 20, 0), All).expect("plan");
    let before = plan.step();
    for (center, issue) in [
        (EsaUlt, issue(30, "1800")),
        (IgsUlt, issue(30, "1200")),
        (IgsUlt, issue(29, "1800")),
        (GfzUlt, issue(30, "1800")),
    ] {
        assert_eq!(
            plan.record(center, &issue, Available),
            Err(CommonIssueError::UnexpectedOutcome)
        );
        assert_eq!(plan.step(), before);
    }
    let current = issue(30, "1800");
    assert_eq!(plan.record(IgsUlt, &current, Available), Ok(()));
    assert_eq!(
        plan.record(IgsUlt, &current, Available),
        Err(CommonIssueError::UnexpectedOutcome)
    );
    assert_eq!(plan.record(EsaUlt, &current, Available), Ok(()));
    assert_eq!(plan.step(), selected(30, "1800", &[IgsUlt, EsaUlt]));
    assert_eq!(
        plan.record(EsaUlt, &current, Absent),
        Err(CommonIssueError::UnexpectedOutcome)
    );
}

#[test]
fn plan_construction_checks_centers_requirement_and_time() {
    let target = at(30, 20, 0);
    let refused = |centers: &[AnalysisCenter], target, requirement| {
        CommonIssuePlan::new(centers, target, requirement).expect_err("refused")
    };
    assert_eq!(refused(&[], target, All), CommonIssueError::NoIssueCenters);
    assert_eq!(
        refused(&[Igs, Esa], target, All),
        CommonIssueError::NoIssueCenters
    );
    // Final lines and repeated centers do not count.
    let centers = [Igs, IgsUlt, IgsUlt, EsaUlt];
    for requirement in [AtLeast(0), AtLeast(3), AtLeast(usize::MAX)] {
        assert_eq!(
            refused(&centers, target, requirement),
            CommonIssueError::InvalidRequirement
        );
    }
    let mut plan = CommonIssuePlan::new(&centers, target, AtLeast(2)).expect("plan");
    let (asked, end) = run(&mut plan, |_, _, _| Available);
    assert_eq!(asked.len(), 2);
    assert_eq!(end, selected(30, "1800", &[IgsUlt, EsaUlt]));

    let before_gps = ProductDate::new(1979, 12, 1).expect("date");
    let before_gps = ProductDateTime::new(before_gps, 12, 0, 0).expect("time");
    let error = refused(&[IgsUlt], before_gps, All);
    assert!(matches!(
        error,
        CommonIssueError::Catalog(DataCatalogError::DateBeforeGpsEpoch(_))
    ));
    assert!(std::error::Error::source(&error).is_some());
}

#[test]
fn a_series_that_starts_later_is_absent_for_every_issue() {
    // The Wuhan hourly series starts after this day; GFZ has it already.
    let date = ProductDate::new(2022, 6, 1).expect("date");
    let target = ProductDateTime::new(date, 20, 0, 0).expect("time");
    let mut plan = CommonIssuePlan::new(&[WumNrt, GfzUlt], target, All).expect("plan");
    assert_eq!(plan.step(), CommonIssueStep::Exhausted);
    plan = CommonIssuePlan::new(&[WumNrt, GfzUlt], target, AtLeast(1)).expect("plan");
    let CommonIssueStep::Probe { center, issue } = plan.step() else {
        panic!("probe expected");
    };
    assert_eq!((center, issue.issue.as_str()), (GfzUlt, "1800"));
}
