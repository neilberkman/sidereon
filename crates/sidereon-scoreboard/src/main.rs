use std::io::Write;
use std::path::{Path, PathBuf};

use sidereon_core::data::{
    AnalysisCenter, NominalCoverageInterval, ProductDate, ProductDateTime, ProductType,
};
use sidereon_scoreboard::{
    default_lookback_days, parse_product_date, publication_status, report_json_pretty, run_default,
    utc_today, write_report_outputs, HttpsListingFetcher, PublicationStatusOutcome,
    ScoreboardError, ScoreboardReport,
};

const DEFAULT_OUTPUT: &str = "latest.json";
const DEFAULT_HISTORY: &str = "history.jsonl";

const HELP: &str = "\
Usage: sidereon-scoreboard [--output PATH] [--history PATH] [--date YYYY-MM-DD] [--lookback-days N]
       sidereon-scoreboard --stdout-only [--date YYYY-MM-DD] [--lookback-days N]
       sidereon-scoreboard --publication-status CENTER PRODUCT --at YYYY-MM-DDTHH:MM:SSZ

Scoring writes the report to --output (default latest.json), appends it to
--history (default history.jsonl) and prints it. --stdout-only prints it
without writing files and cannot be combined with --output or --history.
--publication-status requires --at and takes no scoring option. It prints
coverage as half-open UTC intervals [from, until).
";

fn main() {
    let stdout = std::io::stdout();
    let result = run(
        std::env::args().skip(1),
        &Network,
        Path::new(""),
        &mut stdout.lock(),
    );
    if let Err(error) = result {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

/// Networked operations behind the command forms.
trait Services {
    fn today(&self) -> Result<ProductDate, ScoreboardError>;

    fn score(
        &self,
        date: ProductDate,
        lookback_days: u32,
    ) -> Result<ScoreboardReport, ScoreboardError>;

    fn publication_status(
        &self,
        center: AnalysisCenter,
        product_type: ProductType,
        now: ProductDateTime,
    ) -> Result<PublicationStatusOutcome, ScoreboardError>;
}

struct Network;

impl Services for Network {
    fn today(&self) -> Result<ProductDate, ScoreboardError> {
        utc_today()
    }

    fn score(
        &self,
        date: ProductDate,
        lookback_days: u32,
    ) -> Result<ScoreboardReport, ScoreboardError> {
        run_default(date, lookback_days)
    }

    fn publication_status(
        &self,
        center: AnalysisCenter,
        product_type: ProductType,
        now: ProductDateTime,
    ) -> Result<PublicationStatusOutcome, ScoreboardError> {
        publication_status(center, product_type, now, &HttpsListingFetcher)
    }
}

/// Run one command. Relative output paths resolve against `dir`; an empty
/// `dir` leaves them relative to the process working directory.
fn run(
    args: impl IntoIterator<Item = String>,
    services: &impl Services,
    dir: &Path,
    stdout: &mut impl Write,
) -> Result<(), ScoreboardError> {
    match Command::parse(args)? {
        Command::Help => stdout.write_all(HELP.as_bytes())?,
        Command::PublicationStatus {
            center,
            product_type,
            at,
        } => {
            let outcome = services.publication_status(center, product_type, at)?;
            stdout
                .write_all(render_publication_status(center, product_type, &outcome).as_bytes())?;
        }
        Command::Score(score) => {
            let date = match score.date {
                Some(date) => date,
                None => services.today()?,
            };
            let report = services.score(date, score.lookback_days)?;
            let output = score.output.map(|path| dir.join(path));
            let history = score.history.map(|path| dir.join(path));
            write_report_outputs(&report, output.as_deref(), history.as_deref())?;
            writeln!(stdout, "{}", report_json_pretty(&report)?)?;
        }
    }
    stdout.flush()?;
    Ok(())
}

#[derive(Debug, PartialEq, Eq)]
enum Command {
    Help,
    Score(ScoreCommand),
    PublicationStatus {
        center: AnalysisCenter,
        product_type: ProductType,
        at: ProductDateTime,
    },
}

#[derive(Debug, PartialEq, Eq)]
struct ScoreCommand {
    output: Option<PathBuf>,
    history: Option<PathBuf>,
    date: Option<ProductDate>,
    lookback_days: u32,
}

impl Command {
    fn parse(args: impl IntoIterator<Item = String>) -> Result<Self, ScoreboardError> {
        let mut explicit = ExplicitArgs::default();
        let mut args = args.into_iter();
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--output" => explicit.output = Some(next_path(&mut args, "--output")?),
                "--history" => explicit.history = Some(next_path(&mut args, "--history")?),
                "--date" => explicit.date = Some(next_string(&mut args, "--date")?),
                "--lookback-days" => {
                    explicit.lookback_days = Some(next_string(&mut args, "--lookback-days")?);
                }
                "--stdout-only" => explicit.stdout_only = true,
                "--publication-status" => {
                    let center = next_string(&mut args, "--publication-status CENTER")?;
                    let product_type = next_string(&mut args, "--publication-status PRODUCT")?;
                    explicit.publication_status = Some((center, product_type));
                }
                "--at" => explicit.at = Some(next_string(&mut args, "--at")?),
                "--help" | "-h" => return Ok(Self::Help),
                other => {
                    return Err(ScoreboardError::InvalidArgument(format!(
                        "unknown argument {other}"
                    )));
                }
            }
        }
        explicit.into_command()
    }
}

/// Options exactly as given on the command line, before defaults apply.
#[derive(Debug, Default)]
struct ExplicitArgs {
    output: Option<PathBuf>,
    history: Option<PathBuf>,
    date: Option<String>,
    lookback_days: Option<String>,
    stdout_only: bool,
    publication_status: Option<(String, String)>,
    at: Option<String>,
}

impl ExplicitArgs {
    /// First scoring-only option given, in help order.
    fn first_scoring_option(&self) -> Option<&'static str> {
        [
            (self.output.is_some(), "--output"),
            (self.history.is_some(), "--history"),
            (self.date.is_some(), "--date"),
            (self.lookback_days.is_some(), "--lookback-days"),
            (self.stdout_only, "--stdout-only"),
        ]
        .into_iter()
        .find_map(|(given, flag)| given.then_some(flag))
    }

    fn into_command(self) -> Result<Command, ScoreboardError> {
        if let Some((center, product_type)) = &self.publication_status {
            if let Some(flag) = self.first_scoring_option() {
                return Err(ScoreboardError::InvalidArgument(format!(
                    "--publication-status cannot be combined with {flag}"
                )));
            }
            let at = self.at.as_deref().ok_or_else(|| {
                ScoreboardError::InvalidArgument(
                    "--publication-status requires --at YYYY-MM-DDTHH:MM:SSZ".to_string(),
                )
            })?;
            return Ok(Command::PublicationStatus {
                center: center.parse()?,
                product_type: product_type.parse()?,
                at: parse_product_datetime(at)?,
            });
        }
        if self.at.is_some() {
            return Err(ScoreboardError::InvalidArgument(
                "--at requires --publication-status".to_string(),
            ));
        }
        if self.stdout_only {
            for (given, flag) in [
                (self.output.is_some(), "--output"),
                (self.history.is_some(), "--history"),
            ] {
                if given {
                    return Err(ScoreboardError::InvalidArgument(format!(
                        "--stdout-only cannot be combined with {flag}"
                    )));
                }
            }
        }
        let (output, history) = if self.stdout_only {
            (None, None)
        } else {
            (
                Some(self.output.unwrap_or_else(|| PathBuf::from(DEFAULT_OUTPUT))),
                Some(
                    self.history
                        .unwrap_or_else(|| PathBuf::from(DEFAULT_HISTORY)),
                ),
            )
        };
        let date = self.date.as_deref().map(parse_product_date).transpose()?;
        let lookback_days = match self.lookback_days.as_deref() {
            Some(value) => value.parse::<u32>().map_err(|_| {
                ScoreboardError::InvalidArgument("--lookback-days must be an integer".to_string())
            })?,
            None => default_lookback_days(),
        };
        Ok(Command::Score(ScoreCommand {
            output,
            history,
            date,
            lookback_days,
        }))
    }
}

fn next_path(
    args: &mut impl Iterator<Item = String>,
    flag: &'static str,
) -> Result<PathBuf, ScoreboardError> {
    Ok(PathBuf::from(next_string(args, flag)?))
}

fn next_string(
    args: &mut impl Iterator<Item = String>,
    flag: &'static str,
) -> Result<String, ScoreboardError> {
    args.next()
        .ok_or_else(|| ScoreboardError::InvalidArgument(format!("{flag} requires a value")))
}

fn parse_product_datetime(value: &str) -> Result<ProductDateTime, ScoreboardError> {
    let (date_text, time_text) = value
        .split_once('T')
        .ok_or_else(|| ScoreboardError::InvalidArgument("datetime must contain T".to_string()))?;
    let time_text = time_text
        .strip_suffix('Z')
        .ok_or_else(|| ScoreboardError::InvalidArgument("datetime must end in Z".to_string()))?;
    let mut parts = time_text.split(':');
    let hour = parse_time_part(parts.next(), "hour")?;
    let minute = parse_time_part(parts.next(), "minute")?;
    let second = parse_time_part(parts.next(), "second")?;
    if parts.next().is_some() {
        return Err(ScoreboardError::InvalidArgument(
            "datetime has extra time fields".to_string(),
        ));
    }
    ProductDateTime::new(parse_product_date(date_text)?, hour, minute, second)
        .map_err(ScoreboardError::from)
}

fn parse_time_part(value: Option<&str>, name: &str) -> Result<u8, ScoreboardError> {
    value
        .ok_or_else(|| ScoreboardError::InvalidArgument(format!("datetime missing {name}")))?
        .parse::<u8>()
        .map_err(|_| ScoreboardError::InvalidArgument(format!("datetime {name} is invalid")))
}

fn render_publication_status(
    center: AnalysisCenter,
    product_type: ProductType,
    outcome: &PublicationStatusOutcome,
) -> String {
    let mut output = format!("line: {center}/{product_type}\n");
    match outcome {
        PublicationStatusOutcome::Published {
            product,
            listing_url,
            behind_nominal_minutes,
            next_issue,
        } => {
            output.push_str(&format!(
                "published: {}\nlisting_url: {}\nlag_minutes: {}\n",
                product.filename, listing_url, behind_nominal_minutes,
            ));
            if let Some(next_issue) = next_issue {
                output.push_str(&format!(
                    "next_due: {}\nnext_identity: {}\n",
                    next_issue.due_at, next_issue.identity.official_filename,
                ));
                if let Some(interval) = next_issue.covers.observed {
                    output.push_str(&render_coverage("next_observed", interval));
                }
                if let Some(interval) = next_issue.covers.predicted {
                    output.push_str(&render_coverage("next_predicted", interval));
                }
            } else {
                output.push_str("next_due: unavailable (nominal schedule not cataloged)\n");
            }
        }
        PublicationStatusOutcome::NothingPublished { listing_urls } => {
            output.push_str(&format!(
                "status: nothing_published\nlisting_urls: {}\n",
                listing_urls.join(",")
            ));
        }
        PublicationStatusOutcome::Unreachable {
            listing_url,
            reason,
        } => output.push_str(&format!(
            "status: unreachable\nlisting_url: {listing_url}\nreason: {reason}\n"
        )),
    }
    output
}

/// One coverage line in half-open `[from, until)` notation: `from` is the
/// first covered UTC instant and `until` the first instant not covered.
fn render_coverage(label: &str, interval: NominalCoverageInterval) -> String {
    format!("{label}: [{}, {})\n", interval.from, interval.until)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sidereon_core::data::{next_issue_due, NominalIssue, PublishedProduct};
    use sidereon_scoreboard::no_data_report;
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::fs;

    const AT: &str = "2026-08-04T07:08:00Z";

    const GFZ_ULTRA_STATUS: &str = "\
line: gfz_ult/sp3
published: GFZ0OPSULT_20262150300_02D_05M_ORB.SP3
listing_url: https://example.invalid/
lag_minutes: 1688
next_due: 2026-08-04T08:50:00Z
next_identity: GFZ0OPSULT_20262150600_02D_05M_ORB.SP3
next_observed: [2026-08-03T06:00:00Z, 2026-08-04T06:00:00Z)
next_predicted: [2026-08-04T06:00:00Z, 2026-08-05T06:00:00Z)
";

    fn date(year: i32, month: u8, day: u8) -> ProductDate {
        ProductDate::new(year, month, day).unwrap()
    }

    fn query_instant() -> ProductDateTime {
        ProductDateTime::new(date(2026, 8, 4), 7, 8, 0).unwrap()
    }

    fn published(
        date: ProductDate,
        issue: &str,
        filename: &str,
        behind_nominal_minutes: i64,
        next_issue: Option<NominalIssue>,
    ) -> PublicationStatusOutcome {
        PublicationStatusOutcome::Published {
            product: PublishedProduct {
                date,
                issue: issue.to_string(),
                filename: filename.to_string(),
                observed_at: None,
            },
            listing_url: "https://example.invalid/".to_string(),
            behind_nominal_minutes,
            next_issue: next_issue.map(Box::new),
        }
    }

    fn gfz_ultra_outcome() -> PublicationStatusOutcome {
        let next_issue =
            next_issue_due(AnalysisCenter::GfzUlt, ProductType::Sp3, query_instant()).unwrap();
        published(
            date(2026, 8, 3),
            "0300",
            "GFZ0OPSULT_20262150300_02D_05M_ORB.SP3",
            1_688,
            Some(next_issue),
        )
    }

    fn mock_report(date: ProductDate) -> ScoreboardReport {
        no_data_report(date, &[])
    }

    /// Records every networked call and answers from fixed data.
    struct Recorder {
        calls: RefCell<Vec<String>>,
    }

    impl Services for Recorder {
        fn today(&self) -> Result<ProductDate, ScoreboardError> {
            self.calls.borrow_mut().push("today".to_string());
            Ok(date(2026, 8, 5))
        }

        fn score(
            &self,
            date: ProductDate,
            lookback_days: u32,
        ) -> Result<ScoreboardReport, ScoreboardError> {
            self.calls
                .borrow_mut()
                .push(format!("score {date} {lookback_days}"));
            Ok(mock_report(date))
        }

        fn publication_status(
            &self,
            center: AnalysisCenter,
            product_type: ProductType,
            now: ProductDateTime,
        ) -> Result<PublicationStatusOutcome, ScoreboardError> {
            self.calls
                .borrow_mut()
                .push(format!("publication_status {center} {product_type} {now}"));
            Ok(gfz_ultra_outcome())
        }
    }

    struct Run {
        result: Result<(), ScoreboardError>,
        stdout: String,
        calls: Vec<String>,
    }

    fn run_in(dir: &Path, args: &[&str]) -> Run {
        let services = Recorder {
            calls: RefCell::new(Vec::new()),
        };
        let mut stdout = Vec::new();
        let result = run(
            args.iter().map(|arg| (*arg).to_string()),
            &services,
            dir,
            &mut stdout,
        );
        Run {
            result,
            stdout: String::from_utf8(stdout).unwrap(),
            calls: services.calls.into_inner(),
        }
    }

    fn empty_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "sidereon-scoreboard-cli-{name}-{}",
            std::process::id()
        ));
        if dir.exists() {
            fs::remove_dir_all(&dir).unwrap();
        }
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Every file in `dir` with its bytes.
    fn snapshot(dir: &Path) -> BTreeMap<String, Vec<u8>> {
        fs::read_dir(dir)
            .unwrap()
            .map(|entry| {
                let entry = entry.unwrap();
                (
                    entry.file_name().into_string().unwrap(),
                    fs::read(entry.path()).unwrap(),
                )
            })
            .collect()
    }

    /// The run failed with exactly this invalid-argument message, before any
    /// networked call, output or file change.
    fn assert_rejected(dir: &Path, args: &[&str], message: &str) {
        let before = snapshot(dir);
        let run = run_in(dir, args);
        match &run.result {
            Err(ScoreboardError::InvalidArgument(actual)) => {
                assert_eq!(actual, message, "{args:?}");
            }
            other => panic!("{args:?}: expected InvalidArgument, got {other:?}"),
        }
        assert!(run.calls.is_empty(), "{args:?}: {:?}", run.calls);
        assert!(run.stdout.is_empty(), "{args:?}: {}", run.stdout);
        assert_eq!(snapshot(dir), before, "{args:?}");
    }

    #[test]
    fn stdout_only_rejects_output_and_history_in_either_order() {
        let dir = empty_dir("stdout-only-conflict");
        fs::write(dir.join(DEFAULT_OUTPUT), b"sentinel latest\n").unwrap();
        for (flag, path) in [
            ("--output", DEFAULT_OUTPUT),
            ("--output", "explicit.json"),
            ("--history", DEFAULT_HISTORY),
            ("--history", "explicit.jsonl"),
        ] {
            let message = format!("--stdout-only cannot be combined with {flag}");
            assert_rejected(&dir, &["--stdout-only", flag, path], &message);
            assert_rejected(&dir, &[flag, path, "--stdout-only"], &message);
            assert_rejected(
                &dir,
                &["--date", "2026-08-04", flag, path, "--stdout-only"],
                &message,
            );
        }
        assert_rejected(
            &dir,
            &[
                "--history",
                "h.jsonl",
                "--stdout-only",
                "--output",
                "o.json",
            ],
            "--stdout-only cannot be combined with --output",
        );
        assert_eq!(
            snapshot(&dir),
            BTreeMap::from([(DEFAULT_OUTPUT.to_string(), b"sentinel latest\n".to_vec())])
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn stdout_only_prints_the_report_without_writing_files() {
        let with_files = empty_dir("stdout-only-sentinels");
        fs::write(with_files.join(DEFAULT_OUTPUT), b"sentinel latest\n").unwrap();
        fs::write(with_files.join(DEFAULT_HISTORY), b"{\"sentinel\":true}\n").unwrap();
        let without_files = empty_dir("stdout-only-absent");
        let report = mock_report(date(2026, 8, 4));
        let expected = format!("{}\n", report_json_pretty(&report).unwrap());
        for dir in [&with_files, &without_files] {
            let before = snapshot(dir);
            for args in [
                ["--stdout-only", "--date", "2026-08-04"],
                ["--date", "2026-08-04", "--stdout-only"],
            ] {
                let run = run_in(dir, &args);
                run.result.unwrap();
                assert_eq!(run.calls, ["score 2026-08-04 4"]);
                assert_eq!(run.stdout, expected);
                let printed: serde_json::Value = serde_json::from_str(&run.stdout).unwrap();
                assert_eq!(printed, serde_json::to_value(&report).unwrap());
                assert_eq!(printed["date_utc"], "2026-08-04");
                assert_eq!(snapshot(dir), before, "{args:?}");
            }
        }
        assert_eq!(
            fs::read(with_files.join(DEFAULT_OUTPUT)).unwrap(),
            b"sentinel latest\n"
        );
        assert_eq!(
            fs::read(with_files.join(DEFAULT_HISTORY)).unwrap(),
            b"{\"sentinel\":true}\n"
        );
        assert!(!without_files.join(DEFAULT_OUTPUT).exists());
        assert!(!without_files.join(DEFAULT_HISTORY).exists());
        fs::remove_dir_all(&with_files).unwrap();
        fs::remove_dir_all(&without_files).unwrap();
    }

    #[test]
    fn scoring_defaults_write_latest_and_append_history() {
        assert_eq!(default_lookback_days(), 4);
        let defaults = Command::Score(ScoreCommand {
            output: Some(PathBuf::from("latest.json")),
            history: Some(PathBuf::from("history.jsonl")),
            date: None,
            lookback_days: 4,
        });
        assert_eq!(Command::parse(Vec::new()).unwrap(), defaults);
        let explicit_defaults = [
            "--lookback-days",
            "4",
            "--history",
            "history.jsonl",
            "--output",
            "latest.json",
        ];
        assert_eq!(
            Command::parse(explicit_defaults.map(String::from)).unwrap(),
            defaults
        );

        let dir = empty_dir("scoring-defaults");
        let today = mock_report(date(2026, 8, 5));
        let first = run_in(&dir, &[]);
        first.result.unwrap();
        assert_eq!(first.calls, ["today", "score 2026-08-05 4"]);
        assert_eq!(
            first.stdout,
            format!("{}\n", report_json_pretty(&today).unwrap())
        );

        let dated = mock_report(date(2026, 8, 4));
        let second = run_in(&dir, &["--date", "2026-08-04"]);
        second.result.unwrap();
        assert_eq!(second.calls, ["score 2026-08-04 4"]);
        assert_eq!(
            second.stdout,
            format!("{}\n", report_json_pretty(&dated).unwrap())
        );
        let history = format!(
            "{}\n{}\n",
            serde_json::to_string(&today).unwrap(),
            serde_json::to_string(&dated).unwrap()
        );
        assert_eq!(
            snapshot(&dir),
            BTreeMap::from([
                (DEFAULT_HISTORY.to_string(), history.into_bytes()),
                (
                    DEFAULT_OUTPUT.to_string(),
                    report_json_pretty(&dated).unwrap().into_bytes()
                ),
            ])
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn scoring_uses_explicit_paths_date_and_lookback() {
        let dir = empty_dir("scoring-explicit");
        let history_path = dir.join("absolute-history.jsonl");
        fs::write(&history_path, b"{\"earlier\":true}\n").unwrap();
        let history_arg = history_path.to_str().unwrap();
        let args = [
            "--lookback-days",
            "2",
            "--history",
            history_arg,
            "--output",
            "explicit.json",
            "--date",
            "2026-08-04",
        ];
        let run = run_in(&dir, &args);
        run.result.unwrap();
        assert_eq!(run.calls, ["score 2026-08-04 2"]);
        let report = mock_report(date(2026, 8, 4));
        let pretty = report_json_pretty(&report).unwrap();
        assert_eq!(run.stdout, format!("{pretty}\n"));
        let history = format!(
            "{{\"earlier\":true}}\n{}\n",
            serde_json::to_string(&report).unwrap()
        );
        assert_eq!(
            snapshot(&dir),
            BTreeMap::from([
                ("absolute-history.jsonl".to_string(), history.into_bytes()),
                ("explicit.json".to_string(), pretty.into_bytes()),
            ])
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn publication_status_rejects_every_scoring_option_in_any_order() {
        let dir = empty_dir("publication-conflict");
        fs::write(dir.join(DEFAULT_OUTPUT), b"sentinel latest\n").unwrap();
        let publication = ["--publication-status", "gfz_ult", "sp3", "--at", AT];
        let scoring: [&[&str]; 8] = [
            &["--output", DEFAULT_OUTPUT],
            &["--output", "explicit.json"],
            &["--history", DEFAULT_HISTORY],
            &["--history", "explicit.jsonl"],
            &["--date", "2026-08-04"],
            &["--lookback-days", "4"],
            &["--lookback-days", "1"],
            &["--stdout-only"],
        ];
        for option in scoring {
            let message = format!("--publication-status cannot be combined with {}", option[0]);
            for args in [
                [option, &publication[..]].concat(),
                [&publication[..], option].concat(),
                [&publication[..3], option, &publication[3..]].concat(),
            ] {
                assert_rejected(&dir, &args, &message);
            }
        }
        assert_rejected(
            &dir,
            &["--stdout-only", "--publication-status", "gfz_ult", "sp3"],
            "--publication-status cannot be combined with --stdout-only",
        );
        assert_eq!(
            snapshot(&dir),
            BTreeMap::from([(DEFAULT_OUTPUT.to_string(), b"sentinel latest\n".to_vec())])
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn publication_status_and_at_require_each_other() {
        let dir = empty_dir("publication-at");
        let missing = "--publication-status requires --at YYYY-MM-DDTHH:MM:SSZ";
        let stray = "--at requires --publication-status";
        assert_rejected(&dir, &["--publication-status", "gfz_ult", "sp3"], missing);
        assert_rejected(&dir, &["--at", AT], stray);
        assert_rejected(&dir, &["--at", AT, "--date", "2026-08-04"], stray);
        assert_rejected(&dir, &["--output", "latest.json", "--at", AT], stray);
        assert_rejected(&dir, &["--at", AT, "--stdout-only"], stray);
        assert!(snapshot(&dir).is_empty());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn publication_status_prints_the_line_without_scoring_or_writing() {
        let dir = empty_dir("publication-plain");
        for args in [
            ["--publication-status", "gfz_ult", "sp3", "--at", AT],
            ["--at", AT, "--publication-status", "gfz_ult", "sp3"],
        ] {
            let run = run_in(&dir, &args);
            run.result.unwrap();
            assert_eq!(
                run.calls,
                ["publication_status gfz_ult sp3 2026-08-04T07:08:00Z"]
            );
            assert_eq!(run.stdout, GFZ_ULTRA_STATUS);
        }
        assert!(snapshot(&dir).is_empty());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn help_lists_the_exclusive_command_forms() {
        let dir = empty_dir("help");
        let run = run_in(&dir, &["--help"]);
        run.result.unwrap();
        assert!(run.calls.is_empty());
        assert_eq!(run.stdout, HELP);
        assert!(run.stdout.starts_with(
            "Usage: sidereon-scoreboard [--output PATH] [--history PATH] [--date YYYY-MM-DD] [--lookback-days N]\n       \
             sidereon-scoreboard --stdout-only [--date YYYY-MM-DD] [--lookback-days N]\n       \
             sidereon-scoreboard --publication-status CENTER PRODUCT --at YYYY-MM-DDTHH:MM:SSZ\n\n"
        ));
        assert!(snapshot(&dir).is_empty());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn publication_status_output_places_next_due_beside_lag() {
        let outcome = gfz_ultra_outcome();
        let rendered =
            render_publication_status(AnalysisCenter::GfzUlt, ProductType::Sp3, &outcome);
        assert_eq!(rendered, GFZ_ULTRA_STATUS);

        let PublicationStatusOutcome::Published {
            next_issue: Some(next_issue),
            ..
        } = &outcome
        else {
            panic!("expected a published line with a next issue: {outcome:?}");
        };
        let observed = next_issue.covers.observed.unwrap();
        let predicted = next_issue.covers.predicted.unwrap();
        assert_eq!(observed.until, predicted.from);
        let shared = observed.until.to_string();
        assert_eq!(shared, "2026-08-04T06:00:00Z");
        let line = |label: &str| {
            rendered
                .lines()
                .find(|line| line.starts_with(label))
                .unwrap()
                .to_string()
        };
        assert!(line("next_observed: ").ends_with(&format!(", {shared})")));
        assert!(line("next_predicted: ").starts_with(&format!("next_predicted: [{shared}, ")));
    }

    #[test]
    fn publication_status_output_prints_only_the_cataloged_coverage() {
        let now = query_instant();
        let rapid = next_issue_due(AnalysisCenter::Gfz, ProductType::Sp3, now).unwrap();
        assert!(rapid.covers.predicted.is_none());
        let outcome = published(
            date(2026, 8, 2),
            "0000",
            "GFZ0OPSRAP_20262140000_01D_05M_ORB.SP3",
            3_308,
            Some(rapid),
        );
        assert_eq!(
            render_publication_status(AnalysisCenter::Gfz, ProductType::Sp3, &outcome),
            "\
line: gfz/sp3
published: GFZ0OPSRAP_20262140000_01D_05M_ORB.SP3
listing_url: https://example.invalid/
lag_minutes: 3308
next_due: 2026-08-04T15:45:00Z
next_identity: GFZ0OPSRAP_20262150000_01D_05M_ORB.SP3
next_observed: [2026-08-03T00:00:00Z, 2026-08-04T00:00:00Z)
"
        );

        let prediction = next_issue_due(AnalysisCenter::CodPrd1, ProductType::Ionex, now).unwrap();
        assert!(prediction.covers.observed.is_none());
        let outcome = published(
            date(2026, 8, 5),
            "0000",
            "COD0OPSP0D_20262170000_01D_01H_GIM.INX",
            -1_012,
            Some(prediction),
        );
        assert_eq!(
            render_publication_status(AnalysisCenter::CodPrd1, ProductType::Ionex, &outcome),
            "\
line: cod_prd1/ionex
published: COD0OPSP0D_20262170000_01D_01H_GIM.INX
listing_url: https://example.invalid/
lag_minutes: -1012
next_due: 2026-08-05T00:00:00Z
next_identity: COD0OPSP0D_20262180000_01D_01H_GIM.INX
next_predicted: [2026-08-06T00:00:00Z, 2026-08-07T00:00:00Z)
"
        );
    }

    #[test]
    fn publication_status_output_without_a_next_issue() {
        let outcome = published(
            date(2026, 8, 4),
            "0000",
            "WUM0MGXNRT_20262160000_02D_05M_ORB.SP3",
            428,
            None,
        );
        assert_eq!(
            render_publication_status(AnalysisCenter::WumNrt, ProductType::Sp3, &outcome),
            "\
line: wum_nrt/sp3
published: WUM0MGXNRT_20262160000_02D_05M_ORB.SP3
listing_url: https://example.invalid/
lag_minutes: 428
next_due: unavailable (nominal schedule not cataloged)
"
        );
    }

    #[test]
    fn publication_status_datetime_parser_is_strict_utc() {
        assert_eq!(
            parse_product_datetime("2026-08-04T07:08:09Z").unwrap(),
            ProductDateTime::new(ProductDate::new(2026, 8, 4).unwrap(), 7, 8, 9).unwrap()
        );
        assert!(parse_product_datetime("2026-08-04 07:08:09Z").is_err());
        assert!(parse_product_datetime("2026-08-04T07:08:09").is_err());
    }
}
