use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use sidereon::positioning::SolvePolicy;
use sidereon::rinex::observations::ObsEpochTime;
use sidereon::{
    horizontal_radius_at, load_rinex_nav, load_rinex_obs, load_sp3, metrics_from_enu_covariance_m2,
    metrics_from_position_covariance, solve_spp, spherical_radius_at, spp_inputs_from_rinex_obs,
    vertical_radius_at, RinexSppOptions, RinexSppSource,
};
use sidereon_core::astro::angles::rad_to_deg_ref;
use sidereon_core::astro::time::model::TimeScale;
use sidereon_core::ephemeris::BroadcastSelectionPolicy;
use sidereon_core::estimation::recipe::SolverRecipe;
use sidereon_core::positioning::{solve_with_solver, GalileoIonosphereModel, TroposphereModel};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_sidereon")
}

fn fixture(parts: &[&str]) -> PathBuf {
    let mut path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../sidereon-core/tests/fixtures");
    for part in parts {
        path.push(part);
    }
    path
}

fn run(args: &[&str]) -> Output {
    Command::new(bin())
        .args(args)
        .output()
        .expect("run sidereon binary")
}

fn temp_text_file(name: &str, text: &str) -> PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system time")
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "sidereon-cli-test-{}-{nonce}-{name}",
        std::process::id()
    ));
    fs::write(&path, text).expect("write temp file");
    path
}

fn stdout(output: &Output) -> String {
    String::from_utf8(output.stdout.clone()).expect("stdout utf8")
}

fn stderr(output: &Output) -> String {
    String::from_utf8(output.stderr.clone()).expect("stderr utf8")
}

fn run_mcp(name: &str, arguments: Value) -> Value {
    let response = mcp_response(name, arguments);
    assert_eq!(response["result"]["isError"], false, "{response}");
    let result = response["result"]["structuredContent"].clone();
    let text = response["result"]["content"][0]["text"].as_str().unwrap();
    assert_eq!(serde_json::from_str::<Value>(text).unwrap(), result);
    result
}

fn mcp_response(name: &str, arguments: Value) -> Value {
    let mut child = Command::new(bin())
        .args(["serve-mcp", "--profile", "all"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start MCP server");
    let mut stdin = child.stdin.take().expect("MCP stdin");
    writeln!(
        stdin,
        "{}",
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        })
    )
    .expect("send MCP request");
    drop(stdin);
    let output = child.wait_with_output().expect("MCP response");
    assert!(
        output.status.success(),
        "{}: {}",
        output.status,
        stderr(&output)
    );
    let response: Value = serde_json::from_slice(&output.stdout).expect("MCP JSON");
    assert_eq!(response["id"], 1);
    response
}

const PROBABILITY: f64 = 0.95;
const TILTED_ENU: [[f64; 3]; 3] = [[4.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 1.0]];
const DIAGONAL_ENU: [[f64; 3]; 3] = [[4.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 16.0]];
const SMALL_COUPLING: f64 = 3.0 * f64::EPSILON;
const SMALL_TILT_ENU: [[f64; 3]; 3] = [
    [1.0, SMALL_COUPLING, 0.0],
    [SMALL_COUPLING, 2.0, 0.0],
    [0.0, 0.0, 1.0],
];

fn run_metrics(covariance: [[f64; 3]; 3]) -> Output {
    let csv = covariance
        .into_iter()
        .flatten()
        .map(|value| value.to_string())
        .collect::<Vec<_>>()
        .join(",");
    run(&["metrics", "--enu-cov", &csv, "--json"])
}

fn reference_bits(value: &Value) -> u64 {
    u64::from_str_radix(value.as_str().expect("hexadecimal binary64"), 16).unwrap()
}

fn float_bits(value: &Value) -> u64 {
    value.as_f64().expect("binary64 JSON number").to_bits()
}

fn read_fixture_json(name: &str) -> Value {
    serde_json::from_slice(&fs::read(fixture(&[name])).expect("reference fixture"))
        .expect("reference JSON")
}

fn ellipse_reference(fixtures: &Value, covariance: [[f64; 3]; 3]) -> &Value {
    let block = [covariance[0][0], covariance[0][1], covariance[1][1]];
    fixtures["ellipses"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| {
            // Either sign of zero denotes the same diagonal covariance.
            case["covariance"]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| f64::from_bits(reference_bits(value)))
                .eq(block)
                && reference_bits(&case["confidence"]) == PROBABILITY.to_bits()
        })
        .expect("NumPy covariance ellipse")
}

#[test]
fn direct_enu_ellipse_matches_independent_reference() {
    let ellipses = read_fixture_json("dop_multi_golden.json");
    for covariance in [TILTED_ENU, DIAGONAL_ENU, SMALL_TILT_ENU] {
        let metrics = metrics_from_enu_covariance_m2(covariance).unwrap();
        // NumPy eigh with Netlib DSYEVD and portable atan2 supply the reference.
        let ellipse = ellipse_reference(&ellipses, covariance);
        for (actual, field) in [
            (metrics.ellipse.semi_major_m, "unit_semi_major"),
            (metrics.ellipse.semi_minor_m, "unit_semi_minor"),
            (metrics.ellipse.orientation_rad, "orientation_rad"),
        ] {
            assert_eq!(actual.to_bits(), reference_bits(&ellipse[field]), "{field}");
        }
        let orientation = f64::from_bits(reference_bits(&ellipse["orientation_rad"]));
        if covariance == SMALL_TILT_ENU {
            assert_ne!(
                rad_to_deg_ref(orientation).to_bits(),
                orientation.to_degrees().to_bits()
            );
        }
    }
}

#[test]
fn direct_enu_radii_match_regression_locks() {
    // Exact regression locks for Sidereon's circular, spherical and vertical
    // Gaussian percentile radii.
    for (covariance, expected) in [
        (
            TILTED_ENU,
            [
                0x3fff_5f51_ffdd_935c,
                0x4011_7d09_552b_664e,
                0x4016_65bb_020c_4f74,
                0x4001_d44b_b0dc_857c,
                0x4012_0602_f83d_0d26,
                0x3fff_5c03_31ee_ff86,
            ],
        ),
        (
            DIAGONAL_ENU,
            [
                0x4007_6941_ccb7_798e,
                0x4019_7750_f75c_41ca,
                0x4020_2d17_a5b0_a562,
                0x4012_78b0_594e_47b4,
                0x4022_068b_79c7_59f2,
                0x401f_5c03_31ee_ff86,
            ],
        ),
        (
            SMALL_TILT_ENU,
            [
                0x3ff6_a42c_0e68_0f4c,
                0x4008_56f5_8a79_6498,
                0x400e_c473_3fd2_2a80,
                0x3ffb_f8ce_3f13_a6da,
                0x400a_4111_b656_aa9e,
                0x3fff_5c03_31ee_ff86,
            ],
        ),
    ] {
        let metrics = metrics_from_enu_covariance_m2(covariance).unwrap();
        let spherical = spherical_radius_at(covariance, PROBABILITY)
            .unwrap()
            .radius_m;
        let vertical = vertical_radius_at(covariance[2][2], PROBABILITY).unwrap();
        assert_eq!(
            [
                metrics.cep_m.radius_m.to_bits(),
                metrics.r95_m.radius_m.to_bits(),
                metrics.r99_m.radius_m.to_bits(),
                metrics.sep_m.radius_m.to_bits(),
                spherical.to_bits(),
                vertical.to_bits(),
            ],
            expected,
            "{covariance:?}"
        );
    }
}

#[test]
fn metrics_json_reports_expected_numeric_bounds() {
    let ellipses = read_fixture_json("dop_multi_golden.json");
    for covariance in [TILTED_ENU, DIAGONAL_ENU, SMALL_TILT_ENU] {
        let metrics = metrics_from_enu_covariance_m2(covariance).unwrap();
        let horizontal = horizontal_radius_at(covariance, PROBABILITY)
            .unwrap()
            .radius_m;
        let vertical = vertical_radius_at(covariance[2][2], PROBABILITY).unwrap();
        let spherical = spherical_radius_at(covariance, PROBABILITY)
            .unwrap()
            .radius_m;
        let ellipse = ellipse_reference(&ellipses, covariance);
        let reference_orientation = f64::from_bits(reference_bits(&ellipse["orientation_rad"]));
        let output = run_metrics(covariance);
        assert!(output.status.success(), "{}", stderr(&output));
        let cli: Value = serde_json::from_slice(&output.stdout).expect("metrics JSON");
        let mcp = run_mcp("error_metrics", json!({"enu_covariance_3x3": covariance}));
        assert_eq!(cli["enu_covariance_m2"], json!(covariance));
        assert_eq!(mcp["validity_flag"], true);
        assert_eq!(mcp["input"]["enu_covariance_3x3"], json!(covariance));
        assert_eq!(float_bits(&cli["probability"]), PROBABILITY.to_bits());
        assert_eq!(
            float_bits(&mcp["input"]["probability"]),
            PROBABILITY.to_bits()
        );
        for (field, expected) in [
            ("cep_m", metrics.cep_m.radius_m),
            ("r95_m", metrics.r95_m.radius_m),
            ("r99_m", metrics.r99_m.radius_m),
            ("sigma_e_m", metrics.sigma_e_m),
            ("sigma_n_m", metrics.sigma_n_m),
            ("sigma_u_m", metrics.sigma_u_m),
            ("ellipse_semi_major_m", metrics.ellipse.semi_major_m),
            ("ellipse_semi_minor_m", metrics.ellipse.semi_minor_m),
            (
                "ellipse_orientation_deg",
                rad_to_deg_ref(reference_orientation),
            ),
            ("drms_m", metrics.drms_m),
            ("two_drms_m", metrics.two_drms_m),
            ("vep_m", metrics.vep_m),
            ("sep_m", metrics.sep_m.radius_m),
            ("mrse_m", metrics.mrse_m),
            ("horizontal_radius_m", horizontal),
            ("vertical_radius_m", vertical),
            ("spherical_radius_m", spherical),
        ] {
            assert_eq!(float_bits(&cli[field]), expected.to_bits(), "CLI {field}");
            assert_eq!(
                float_bits(&mcp["metrics"][field]),
                expected.to_bits(),
                "MCP {field}"
            );
        }
    }
}

#[test]
fn metrics_reports_invalid_direct_covariance() {
    let coupling = 1.0 + f64::EPSILON;
    for covariance in [
        [[1.0, coupling, 0.0], [coupling, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0e-14]],
    ] {
        let error = metrics_from_enu_covariance_m2(covariance).unwrap_err();
        assert_eq!(error, sidereon::ErrorMetricsError::NotPositiveSemidefinite);
        let output = run_metrics(covariance);
        assert_eq!(output.status.code(), Some(1));
        assert!(stderr(&output).contains("compute covariance metrics: NotPositiveSemidefinite"));
        let mcp = run_mcp("error_metrics", json!({"enu_covariance_3x3": covariance}));
        assert_eq!(
            mcp,
            json!({
                "validity_flag": false,
                "input": {"enu_covariance_3x3": covariance, "probability": PROBABILITY},
                "error": "NotPositiveSemidefinite",
            })
        );
    }
}

const IDENTITY_CSV: &str = "1,0,0,0,1,0,0,0,1";

#[test]
fn metrics_argument_errors_are_usage_errors_before_the_covariance_is_read() {
    let absent = absent_path("covariance.json");
    let absent = absent.to_str().expect("path utf8");
    let enu_cov = |value: &str, detail: &str| {
        format!("error: invalid value '{value}' for '--enu-cov <ENU_COV>': {detail}")
    };
    let mut cases: Vec<(Vec<String>, String)> = Vec::new();
    for (value, detail) in [
        ("1,2,3", "ENU covariance requires exactly nine numbers"),
        ("-1,2,3", "ENU covariance requires exactly nine numbers"),
        (
            "1,0,0,0,1,0,0,0,1,0",
            "ENU covariance requires exactly nine numbers",
        ),
        (
            "abc",
            "parse covariance value \"abc\": invalid float literal",
        ),
        (
            "--json",
            "parse covariance value \"--json\": invalid float literal",
        ),
        (
            "1,0,0,0,1,0,0,0,x",
            "parse covariance value \"x\": invalid float literal",
        ),
    ] {
        cases.push((
            vec!["metrics".into(), "--enu-cov".into(), value.into()],
            enu_cov(value, detail),
        ));
    }
    // An out-of-domain probability is reported before the covariance file is
    // opened, so an absent file does not mask it. Both `--probability=<VAL>`
    // and space-separated `--probability <VAL>` name `--probability`.
    for probability in [
        "1", "1.5", "-0.5", "-.5", "-1", "nan", "-nan", "inf", "-inf",
    ] {
        for input in [["--enu-cov", IDENTITY_CSV], ["--json-file", absent]] {
            let expected = format!(
                "error: invalid value '{probability}' for '--probability <PROBABILITY>': \
                 must be at least 0 and less than 1"
            );
            cases.push((
                vec![
                    "metrics".into(),
                    input[0].into(),
                    input[1].into(),
                    format!("--probability={probability}"),
                ],
                expected.clone(),
            ));
            cases.push((
                vec![
                    "metrics".into(),
                    input[0].into(),
                    input[1].into(),
                    "--probability".into(),
                    probability.into(),
                ],
                expected,
            ));
        }
    }
    cases.push((
        vec![
            "metrics".into(),
            "--json-file".into(),
            absent.into(),
            "--probability".into(),
            "--json".into(),
        ],
        "error: invalid value '--json' for '--probability <PROBABILITY>': invalid float literal"
            .into(),
    ));
    for (args, expected) in &cases {
        let args = args.iter().map(String::as_str).collect::<Vec<_>>();
        let output = run(&args);
        assert_eq!(
            output.status.code(),
            Some(2),
            "{args:?}: {}",
            stderr(&output)
        );
        assert_eq!(stdout(&output), "", "{args:?}");
        assert_eq!(
            stderr(&output).lines().next(),
            Some(expected.as_str()),
            "{args:?}"
        );
    }
}

#[test]
fn metrics_accepts_its_probability_domain_and_reports_covariance_data_failures_with_1() {
    for probability in ["0", "-0.0", "-.0", "0.5", "0.999999"] {
        for args in [
            vec![
                "metrics".to_string(),
                "--enu-cov".to_string(),
                IDENTITY_CSV.to_string(),
                "--probability".to_string(),
                probability.to_string(),
                "--json".to_string(),
            ],
            vec![
                "metrics".to_string(),
                "--enu-cov".to_string(),
                IDENTITY_CSV.to_string(),
                format!("--probability={probability}"),
                "--json".to_string(),
            ],
        ] {
            let args_ref: Vec<&str> = args.iter().map(String::as_str).collect();
            let output = run(&args_ref);
            assert_eq!(
                output.status.code(),
                Some(0),
                "{args_ref:?}: {}",
                stderr(&output)
            );
            assert_eq!(stderr(&output), "", "{args_ref:?}");
            let report: Value = serde_json::from_slice(&output.stdout).expect("metrics JSON");
            assert_eq!(
                report["probability"].as_f64().map(f64::to_bits),
                Some(probability.parse::<f64>().expect("probability").to_bits()),
                "{args_ref:?}: {report}"
            );
        }
    }

    // Space-separated `--enu-cov` values starting with `-` parse as values, so
    // a finite positive-semidefinite covariance beginning with `-0.0` or `-.0`
    // succeeds just like `--enu-cov=...`.
    for csv in ["-0.0,0,0,0,1,0,0,0,1", "-.0,0,0,0,1,0,0,0,1"] {
        let output = run(&["metrics", "--enu-cov", csv, "--json"]);
        assert_eq!(output.status.code(), Some(0), "{csv}: {}", stderr(&output));
        assert_eq!(stderr(&output), "", "{csv}");
        let report: Value = serde_json::from_slice(&output.stdout).expect("metrics JSON");
        assert_eq!(
            report["enu_covariance_m2"][0][0].as_f64().map(f64::to_bits),
            Some((-0.0_f64).to_bits()),
            "{csv}: {report}"
        );
        assert_eq!(
            report["sigma_e_m"].as_f64().map(f64::to_bits),
            Some(0.0_f64.to_bits()),
            "{csv}: {report}"
        );
    }

    // Nine numbers make a well-formed `--enu-cov`; a covariance that is not
    // finite or not positive semidefinite is a data failure, as is any
    // `--json-file` that cannot be read or does not hold a covariance.
    let not_psd = temp_text_file("not-psd.json", "[1,0,0,0,1,0,0,0,-1]");
    let short = temp_text_file("short.json", "[1,2,3]");
    let absent = absent_path("covariance.json");
    let (not_psd, short, absent) = (
        not_psd.to_str().expect("path utf8"),
        short.to_str().expect("path utf8"),
        absent.to_str().expect("path utf8"),
    );
    for (args, expected) in [
        (
            vec!["metrics", "--enu-cov", "nan,0,0,0,1,0,0,0,1"],
            "error: compute covariance metrics: NonFinite\n".to_string(),
        ),
        (
            vec!["metrics", "--enu-cov", "-inf,0,0,0,1,0,0,0,1"],
            "error: compute covariance metrics: NonFinite\n".to_string(),
        ),
        (
            vec!["metrics", "--enu-cov", "-nan,0,0,0,1,0,0,0,1"],
            "error: compute covariance metrics: NonFinite\n".to_string(),
        ),
        (
            vec!["metrics", "--enu-cov", "-1,0,0,0,1,0,0,0,1"],
            "error: compute covariance metrics: NotPositiveSemidefinite\n".to_string(),
        ),
        (
            vec!["metrics", "--json-file", not_psd],
            "error: compute covariance metrics: NotPositiveSemidefinite\n".to_string(),
        ),
        (
            vec!["metrics", "--json-file", short],
            "error: covariance JSON must be a flat 9-array, 3x3 array, or object with \
             enu_covariance_m2\n"
                .to_string(),
        ),
        (
            vec!["metrics", "--json-file", absent],
            format!("error: read JSON covariance {absent}: "),
        ),
    ] {
        let output = run(&args);
        assert_eq!(
            output.status.code(),
            Some(1),
            "{args:?}: {}",
            stderr(&output)
        );
        assert_eq!(stdout(&output), "", "{args:?}");
        assert!(
            stderr(&output).starts_with(&expected),
            "{args:?}: {}",
            stderr(&output)
        );
    }
    let _ = fs::remove_file(not_psd);
    let _ = fs::remove_file(short);
}

#[test]
fn metrics_labels_read_back_as_the_requested_probability() {
    let csv = DIAGONAL_ENU
        .into_iter()
        .flatten()
        .map(|value| value.to_string())
        .collect::<Vec<_>>()
        .join(",");
    for (requested, label) in [("0.0001", "0.0001"), ("0.9999", "0.9999"), ("0.95", "0.95")] {
        let output = run(&[
            "metrics",
            "--enu-cov",
            &csv,
            "--probability",
            requested,
            "--json",
        ]);
        assert!(output.status.success(), "{}", stderr(&output));
        let report: Value = serde_json::from_slice(&output.stdout).expect("metrics JSON");
        let probability = float_bits(&report["probability"]);
        assert_eq!(probability, requested.parse::<f64>().unwrap().to_bits());

        let output = run(&["metrics", "--enu-cov", &csv, "--probability", requested]);
        assert!(output.status.success(), "{}", stderr(&output));
        let text = stdout(&output);
        for (bound, field) in [
            ("H", "horizontal_radius_m"),
            ("V", "vertical_radius_m"),
            ("S", "spherical_radius_m"),
        ] {
            let open = format!("{bound}(");
            let line = text
                .lines()
                .find(|line| line.starts_with(&open))
                .unwrap_or_else(|| panic!("{bound} row in:\n{text}"));
            let printed = line
                .split_whitespace()
                .next()
                .and_then(|name| name.strip_prefix(&open))
                .and_then(|name| name.strip_suffix(')'))
                .expect("probability label");
            assert_eq!(printed, label);
            assert_eq!(printed.parse::<f64>().unwrap().to_bits(), probability);
            let radius = report[field].as_f64().expect("radius");
            let name = format!("{open}{label})");
            assert_eq!(line, format!("{name:<28} {radius:>14.6}"));
        }
    }
}

#[test]
fn inspect_observation_fixture_reports_structure() {
    let obs = fixture(&["obs", "ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx"]);
    let output = run(&["inspect", obs.to_str().expect("fixture path utf8")]);
    assert!(
        output.status.success(),
        "status {:?}\nstderr:\n{}",
        output.status.code(),
        stderr(&output)
    );
    let stdout = stdout(&output);
    assert!(stdout.contains("type: RINEX OBS"));
    assert!(stdout.contains("epochs: 2"));
    assert!(stdout.contains("satellites:"));
    assert!(stdout.contains("G05"));
}

#[test]
fn inspect_tle_fixture_is_not_misclassified_as_antex() {
    let tle = fixture(&["celestrak", "stations.tle"]);
    let output = run(&["inspect", tle.to_str().expect("fixture path utf8")]);
    assert!(
        output.status.success(),
        "status {:?}\nstderr:\n{}",
        output.status.code(),
        stderr(&output)
    );
    let stdout = stdout(&output);
    assert!(stdout.contains("type: TLE"), "{stdout}");
    assert!(!stdout.contains("type: ANTEX"), "{stdout}");
    assert!(stdout.contains("tle_pairs:"), "{stdout}");
}

#[test]
fn inspect_empty_and_garbage_text_are_unrecognized() {
    for (name, text) in [("empty.txt", ""), ("garbage.txt", "not a gnss file\n")] {
        let path = temp_text_file(name, text);
        let output = run(&["inspect", path.to_str().expect("temp path utf8")]);
        assert!(
            !output.status.success(),
            "{name} should not inspect successfully\nstdout:\n{}\nstderr:\n{}",
            stdout(&output),
            stderr(&output)
        );
        assert!(
            stderr(&output).contains("unrecognized file type"),
            "{name} stderr:\n{}",
            stderr(&output)
        );
        let _ = fs::remove_file(path);
    }
}

const ISS_L1: &str = "1 25544U 98067A   18184.80969102  .00001614  00000-0  31745-4 0  9993";
const ISS_L2: &str = "2 25544  51.6414 295.8524 0003435 262.6267 204.2868 15.54005638121106";

fn first_lines(path: &PathBuf, count: usize) -> String {
    let text = fs::read_to_string(path).expect("read fixture");
    let mut out: String = text.lines().take(count).collect::<Vec<_>>().join("\n");
    out.push('\n');
    out
}

fn assert_parse_error_for(name: &str, text: &str, format: &str, detail: &str) {
    let path = temp_text_file(name, text);
    let output = run(&["inspect", path.to_str().expect("temp path utf8")]);
    let _ = fs::remove_file(&path);
    let stderr = stderr(&output);
    assert!(
        !output.status.success(),
        "{name} should not inspect successfully\nstdout:\n{}",
        stdout(&output)
    );
    assert!(
        stderr.contains(&format!("parse {format}")),
        "{name} stderr:\n{stderr}"
    );
    assert!(stderr.contains(detail), "{name} stderr:\n{stderr}");
    assert!(
        !stderr.contains("unrecognized file type"),
        "{name} stderr:\n{stderr}"
    );
}

#[test]
fn inspect_malformed_nav_reports_the_nav_parse_error() {
    let nav = fixture(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]);
    assert_parse_error_for(
        "header-only.rnx",
        &first_lines(&nav, 2),
        "RINEX NAV",
        "END OF HEADER",
    );
}

#[test]
fn inspect_malformed_sp3_reports_the_sp3_parse_error() {
    let sp3 = fixture(&["sp3", "COD0MGXFIN_20201770000_01D_05M_ORB.SP3"]);
    assert_parse_error_for(
        "line-one-only.sp3",
        &first_lines(&sp3, 1),
        "SP3",
        "header line 2",
    );
}

#[test]
fn inspect_malformed_obs_reports_the_obs_parse_error() {
    let obs = fixture(&["obs", "ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx"]);
    assert_parse_error_for(
        "header-only.obs",
        &first_lines(&obs, 2),
        "RINEX OBS",
        "END OF HEADER",
    );
}

fn absent_path(name: &str) -> PathBuf {
    std::env::temp_dir()
        .join(format!("sidereon-cli-test-absent-{}", std::process::id()))
        .join(name)
}

#[test]
fn help_and_version_exit_0_on_stdout() {
    let version = run(&["--version"]);
    assert_eq!(version.status.code(), Some(0), "{}", stderr(&version));
    assert_eq!(
        stdout(&version),
        concat!("sidereon ", env!("CARGO_PKG_VERSION"), "\n")
    );
    assert_eq!(stderr(&version), "");

    for args in [&["--help"][..], &["inspect", "--help"], &["tui", "--help"]] {
        let help = run(args);
        assert_eq!(help.status.code(), Some(0), "{args:?}: {}", stderr(&help));
        assert!(stdout(&help).contains("Usage: sidereon"), "{args:?}");
        assert_eq!(stderr(&help), "", "{args:?}");
    }
}

#[test]
fn inspect_help_states_the_sp3_only_inclusive_product_scale_window() {
    let short = run(&["inspect", "-h"]);
    assert_eq!(short.status.code(), Some(0), "{}", stderr(&short));
    assert!(
        stdout(&short).contains(
            "--window <FROM> <THROUGH>  SP3 files only: continuity over FROM THROUGH, \
             endpoints inclusive, in product-scale seconds since J2000\n"
        ),
        "{}",
        stdout(&short)
    );

    let long = run(&["inspect", "--help"]);
    assert_eq!(long.status.code(), Some(0), "{}", stderr(&long));
    let help = stdout(&long);
    for text in [
        "SP3 files only: continuity over FROM THROUGH, endpoints inclusive, \
         in product-scale seconds since J2000.",
        "Both endpoints are included in the window and are seconds since J2000 \
         counted from the SP3 epoch labels in the product's own time system. \
         Any other recognized file format is a usage error.",
    ] {
        assert!(help.contains(text), "missing {text:?} in:\n{help}");
    }
}

#[test]
fn inspect_window_on_a_non_sp3_file_is_a_usage_error_naming_the_format() {
    let nav = fixture(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]);
    let output = run(&[
        "inspect",
        nav.to_str().expect("fixture path utf8"),
        "--window",
        "0",
        "1",
    ]);
    assert_eq!(output.status.code(), Some(2), "{}", stderr(&output));
    assert_eq!(stdout(&output), "");
    assert_eq!(
        stderr(&output),
        format!(
            "error: --window is available only for SP3 products; {} is RINEX NAV\n",
            nav.display()
        )
    );
}

#[test]
fn inspect_invalid_window_is_a_usage_error_before_the_file_is_read() {
    let sp3 = fixture(&["sp3", "COD0MGXFIN_20201770000_01D_05M_ORB.SP3"]);
    let nav = fixture(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]);
    let absent = absent_path("orbits.sp3");
    let reversed = "error: --window: invalid input: \
                    SP3 continuity window start must not follow its end\n";
    let not_finite = "error: --window: invalid input: \
                      SP3 continuity window endpoints must be finite\n";
    let not_one_pair = "error: --window requires exactly FROM THROUGH\n";
    for (file, window, expected) in [
        (&absent, &["--window", "2", "1"][..], reversed),
        (&absent, &["--window", "2", "-1"][..], reversed),
        (&absent, &["--window", "-1", "-2"][..], reversed),
        (&absent, &["--window", "0", "-.5"][..], reversed),
        (&absent, &["--window", "-.1", "-.5"][..], reversed),
        (&absent, &["--window", "-inf", "0"][..], not_finite),
        (&absent, &["--window", "0", "-inf"][..], not_finite),
        (&absent, &["--window", "-nan", "0"][..], not_finite),
        (&absent, &["--window", "0", "-nan"][..], not_finite),
        (&sp3, &["--window", "2", "1"][..], reversed),
        (&sp3, &["--window", "2", "-1"][..], reversed),
        (&sp3, &["--window", "-1", "-2"][..], reversed),
        (&sp3, &["--window", "0", "nan"][..], not_finite),
        (&sp3, &["--window", "-inf", "0"][..], not_finite),
        (&sp3, &["--window", "0", "-nan"][..], not_finite),
        (
            &absent,
            &["--window", "1", "2", "--window", "3", "4"][..],
            not_one_pair,
        ),
        (
            &sp3,
            &["--window", "646358400", "646401600", "--window", "1", "2"][..],
            not_one_pair,
        ),
        (
            &nav,
            &["--window", "1", "2", "--window", "3", "4"][..],
            not_one_pair,
        ),
    ] {
        let mut args = vec!["inspect", file.to_str().expect("path utf8")];
        args.extend_from_slice(window);
        let output = run(&args);
        assert_eq!(
            output.status.code(),
            Some(2),
            "{args:?}: {}",
            stderr(&output)
        );
        assert_eq!(stdout(&output), "", "{args:?}");
        assert_eq!(stderr(&output), expected, "{args:?}");
    }

    // An omitted second `--window` value followed by another flag is rejected
    // as an invalid float naming `--window` before the file is read.
    let output = run(&[
        "inspect",
        absent.to_str().expect("path utf8"),
        "--window",
        "1",
        "--window",
    ]);
    assert_eq!(output.status.code(), Some(2), "{}", stderr(&output));
    assert_eq!(stdout(&output), "");
    assert_eq!(
        stderr(&output).lines().next(),
        Some("error: invalid value '--window' for '--window <FROM> <THROUGH>': invalid float literal"),
        "{}",
        stderr(&output)
    );
}

#[test]
fn inspect_unreadable_input_with_valid_arguments_exits_1() {
    let absent = absent_path("orbits.sp3");
    let path = absent.to_str().expect("path utf8");
    for args in [
        vec!["inspect", path],
        vec!["inspect", path, "--window", "646358400", "646401600"],
        vec!["inspect", path, "--window", "-100", "-50"],
        vec!["inspect", path, "--window", "-.5", "0"],
    ] {
        let output = run(&args);
        assert_eq!(output.status.code(), Some(1), "{args:?}");
        assert_eq!(stdout(&output), "", "{args:?}");
        assert!(
            stderr(&output).starts_with(&format!("error: read {path}: ")),
            "{args:?}: {}",
            stderr(&output)
        );
    }
}

#[test]
fn inspect_crinex_is_decoded_and_read_as_observations() {
    let crx = fixture(&["obs", "ESBC00DNK_R_20201770000_01D_30S_MO_trim.crx"]);
    let output = run(&["inspect", crx.to_str().expect("fixture path utf8")]);
    assert!(
        output.status.success(),
        "status {:?}\nstderr:\n{}",
        output.status.code(),
        stderr(&output)
    );
    let stdout = stdout(&output);
    assert!(stdout.contains("type: RINEX OBS (CRINEX)"), "{stdout}");
    assert!(stdout.contains("G05"), "{stdout}");
}

#[test]
fn inspect_tle_keeps_good_records_and_reports_bad_ones_by_line() {
    let text = format!(
        "ISS (ZARYA)\n{ISS_L1}\n{ISS_L2}\nBROKEN\n1 25544U not a real line\n2 25544 not a real line\n"
    );
    let path = temp_text_file("mixed.tle", &text);
    let output = run(&["inspect", path.to_str().expect("temp path utf8")]);
    let _ = fs::remove_file(&path);
    assert!(
        output.status.success(),
        "status {:?}\nstderr:\n{}",
        output.status.code(),
        stderr(&output)
    );
    let stdout = stdout(&output);
    assert!(stdout.contains("type: TLE"), "{stdout}");
    assert!(stdout.contains("tle_pairs: 1"), "{stdout}");
    assert!(stdout.contains("rejected_records: 1"), "{stdout}");
    assert!(stdout.contains("rejected: line 4 (BROKEN): "), "{stdout}");
}

#[test]
fn inspect_tle_reports_checksum_mismatches_with_their_record() {
    let bad_l1 = format!("{}0", &ISS_L1[..68]);
    let text = format!("ISS (ZARYA)\n{bad_l1}\n{ISS_L2}\n");
    let path = temp_text_file("checksum.tle", &text);
    let output = run(&["inspect", path.to_str().expect("temp path utf8")]);
    let _ = fs::remove_file(&path);
    assert!(output.status.success(), "stderr:\n{}", stderr(&output));
    let stdout = stdout(&output);
    assert!(stdout.contains("tle_pairs: 1"), "{stdout}");
    assert!(stdout.contains("checksum_warnings: 1"), "{stdout}");
    assert!(
        stdout.contains("checksum_warning: record at line 2: line 1 checksum digit 0"),
        "{stdout}"
    );
}

#[test]
fn inspect_tle_with_no_readable_record_fails_with_each_reason() {
    let text = "BROKEN\n1 25544U not a real line\n2 25544 not a real line\n";
    let path = temp_text_file("broken.tle", text);
    let output = run(&["inspect", path.to_str().expect("temp path utf8")]);
    let _ = fs::remove_file(&path);
    assert!(!output.status.success(), "stdout:\n{}", stdout(&output));
    let stderr = stderr(&output);
    assert!(stderr.contains("parse TLE"), "{stderr}");
    assert!(stderr.contains("no element set parsed"), "{stderr}");
    assert!(stderr.contains("rejected: line 1 (BROKEN): "), "{stderr}");
}

#[test]
fn inspect_nav_reports_compatible_time_bases_separately() {
    let nav = fixture(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]);
    let output = run(&["inspect", nav.to_str().expect("fixture path utf8")]);
    assert!(
        output.status.success(),
        "status {:?}\nstderr:\n{}",
        output.status.code(),
        stderr(&output)
    );
    let stdout = stdout(&output);
    assert!(stdout.contains("type: RINEX NAV"), "{stdout}");
    let span = report_value(&stdout, "span").expect("span");
    assert!(
        span.contains("GPST toe ") && span.contains(" week:tow from 1980-01-06"),
        "{span}"
    );
    if report_value(&stdout, "glonass_records") != Some("0") {
        assert!(span.contains("GLONASS UTC toe "), "{span}");
    }
    assert!(!span.contains("native"), "{span}");
}

/// The value of the `key: value` line of an `inspect` report.
fn report_value<'a>(stdout: &'a str, key: &str) -> Option<&'a str> {
    stdout
        .lines()
        .find_map(|line| line.strip_prefix(key)?.strip_prefix(": "))
}

fn assert_report_counts(stdout: &str, counts: &[(&str, usize)]) {
    for (key, count) in counts {
        assert_eq!(
            report_value(stdout, key),
            Some(count.to_string().as_str()),
            "{key}\n{stdout}"
        );
    }
}

fn assert_mcp_counts(report: &Value, counts: &[(&str, usize)]) {
    for (key, count) in counts {
        assert_eq!(report[*key], json!(count), "{key}\n{report}");
    }
}

/// Run `inspect` and MCP `inspect_file` on `text` and return the text report and
/// the MCP result.
fn inspect_both(name: &str, text: &str) -> (String, Value) {
    let path = temp_text_file(name, text);
    let path_text = path.to_str().expect("temp path utf8").to_string();
    let output = run(&["inspect", &path_text]);
    let report = run_mcp("inspect_file", json!({"path": path_text}));
    let _ = fs::remove_file(&path);
    assert!(
        output.status.success(),
        "status {:?}\nstderr:\n{}",
        output.status.code(),
        stderr(&output)
    );
    (stdout(&output), report)
}

fn antex_record(body: &str, label: &str) -> String {
    format!("{body:<60}{label}\n")
}

/// An ANTEX file with a recognized header and one antenna whose `NOAZI` row is
/// `pcv_row`.
fn antex_text(version: &str, pcv_row: &str) -> String {
    [
        antex_record(
            &format!("{version:>8}            M"),
            "ANTEX VERSION / SYST",
        ),
        antex_record("A", "PCV TYPE / REFANT"),
        antex_record("", "END OF HEADER"),
        antex_record("", "START OF ANTENNA"),
        antex_record("TESTANT             TESTSER", "TYPE / SERIAL NO"),
        antex_record("     0.0  10.0   5.0", "ZEN1 / ZEN2 / DZEN"),
        antex_record("G01", "START OF FREQUENCY"),
        antex_record("      0.00      0.00      0.00", "NORTH / EAST / UP"),
        format!("{pcv_row}\n"),
        antex_record("", "END OF FREQUENCY"),
        antex_record("", "END OF ANTENNA"),
    ]
    .concat()
}

/// A corrupt PCV value is skipped and the antenna kept; both inspectors report the
/// antenna and the skip, and a clean file reports zero skips.
#[test]
fn inspect_antex_keeps_the_antenna_and_counts_the_skipped_value() {
    for (row, skipped) in [
        ("   NOAZI    1.00     BAD    3.00", 1),
        ("   NOAZI    1.00    2.00    3.00", 0),
    ] {
        let text = antex_text("1.4", row);
        let antex = sidereon::parse_antex(&text).expect("forgiving parse");
        assert_eq!(antex.antennas.len(), 1);
        assert_eq!(antex.skipped_records(), skipped);

        let (stdout, report) = inspect_both("pcv.atx", &text);
        assert_eq!(report_value(&stdout, "type"), Some("ANTEX"), "{stdout}");
        let counts = [("antennas", 1), ("skipped_records", skipped)];
        assert_report_counts(&stdout, &counts);
        let antennas = report_value(&stdout, "satellites").expect("antenna ids");
        assert!(antennas.starts_with("TESTANT"), "{antennas}");
        assert_eq!(report["type"], "ANTEX");
        assert_mcp_counts(&report, &counts);
    }
}

/// A header value that cannot be read fails the file in both inspectors.
#[test]
fn inspect_antex_with_an_unreadable_version_is_an_error() {
    let text = antex_text("bad", "   NOAZI    1.00    2.00    3.00");
    assert!(matches!(
        sidereon::parse_antex(&text),
        Err(sidereon::Error::Antex(_))
    ));
    assert_parse_error_for(
        "version.atx",
        &text,
        "ANTEX",
        "ANTEX VERSION / SYST version",
    );

    let path = temp_text_file("version.atx", &text);
    let response = mcp_response(
        "inspect_file",
        json!({"path": path.to_str().expect("temp path utf8")}),
    );
    let _ = fs::remove_file(&path);
    assert_eq!(response["result"]["isError"], true, "{response}");
    let message = response["result"]["content"][0]["text"].as_str().unwrap();
    assert!(message.starts_with("parse ANTEX "), "{message}");
}

const G01_RINEX3: &[&str] = &[
    "G01 2020 06 25 04 00 00 1.604342833161e-05 7.048583938740e-12 0.000000000000e+00",
    "     5.800000000000e+01-3.968750000000e+01 4.304822170265e-09 6.342094507864e-01",
    "    -2.177432179451e-06 1.000394229777e-02 1.937150955200e-06 5.153707128525e+03",
    "     3.600000000000e+05-1.508742570877e-07 2.572838528869e+00 1.359730958939e-07",
    "     9.806518601091e-01 3.539687500000e+02 7.941703015008e-01-8.384634967987e-09",
    "    -5.714523747137e-11 1.000000000000e+00 2.111000000000e+03 0.000000000000e+00",
    "     2.000000000000e+00 0.000000000000e+00 5.122274160385e-09 5.800000000000e+01",
    "     3.561060000000e+05 4.000000000000e+00",
];

/// G01 under `token`, with its eccentricity unreadable when `corrupt`.
fn gps_rinex3_record(token: &str, corrupt: bool) -> String {
    let mut lines: Vec<String> = G01_RINEX3.iter().map(ToString::to_string).collect();
    lines[0].replace_range(0..3, token);
    if corrupt {
        lines[2].replace_range(23..42, "       not-a-number");
    }
    lines.join("\n") + "\n"
}

fn rinex3_nav(header_records: &[String], records: &[String]) -> String {
    let mut text = format!(
        "{:<60}RINEX VERSION / TYPE\n",
        "     3.05           NAVIGATION DATA     M"
    );
    for record in header_records {
        text.push_str(record);
    }
    text.push_str(&format!("{:<60}END OF HEADER\n", ""));
    text.extend(records.iter().cloned());
    text
}

/// An unreadable block is skipped and a header record whose value cannot be read is
/// a departure; each is counted on its own, zero included, and the readable G01 is
/// kept.
#[test]
fn inspect_nav_counts_skipped_blocks_and_departures_separately() {
    let bad_iono = format!("{:<60}IONOSPHERIC CORR\n", "GPSA not-a-float");
    let good = gps_rinex3_record("G01", false);
    let bad = |token: &str| gps_rinex3_record(token, true);
    let cases = [
        (vec![], vec![good.clone()], 0, 0),
        (vec![bad_iono.clone()], vec![good.clone()], 0, 1),
        (vec![], vec![good.clone(), bad("G02")], 1, 0),
        (
            vec![bad_iono.clone()],
            vec![bad("G02"), good.clone(), bad("G03")],
            2,
            1,
        ),
    ];
    for (header, records, skipped, departures) in cases {
        let text = rinex3_nav(&header, &records);
        let nav = sidereon::parse_rinex_nav(&text).expect("the header is readable");
        assert_eq!(nav.records().len(), 1);
        assert_eq!(nav.skipped().len(), skipped);
        assert_eq!(nav.departures().len(), departures);

        let (stdout, report) = inspect_both("diagnostics.rnx", &text);
        let counts = [
            ("records", 1),
            ("glonass_records", 0),
            ("sbas_records", 0),
            ("satellite_count", 1),
            ("skipped_records", skipped),
            ("departures", departures),
        ];
        assert_report_counts(&stdout, &counts);
        assert_eq!(report_value(&stdout, "satellites"), Some("G01"));
        assert_mcp_counts(&report, &counts);
        assert_eq!(report["satellites"], json!(["G01"]));
    }
}

fn kms_nav_lines() -> Vec<String> {
    let path = fixture(&["nav", "KMS300DNK_R_20221591000_01H_MN.rnx"]);
    fs::read_to_string(path)
        .expect("read KMS300DNK NAV")
        .lines()
        .map(str::to_string)
        .collect()
}

/// The RINEX 4.00 header of KMS300DNK, through `END OF HEADER` on line 4.
fn kms_header(lines: &[String]) -> Vec<String> {
    assert!(lines[3].ends_with("END OF HEADER       "), "{}", lines[3]);
    lines[..4].to_vec()
}

/// The first `count` blocks of KMS300DNK headed by the `marker` line, each through
/// the line before the next `>` record.
fn kms_blocks(lines: &[String], marker: &str, count: usize) -> Vec<Vec<String>> {
    let mut blocks = Vec::new();
    for (index, line) in lines.iter().enumerate() {
        if blocks.len() == count {
            break;
        }
        if line == marker {
            let end = lines[index + 1..]
                .iter()
                .position(|line| line.starts_with('>'))
                .map_or(lines.len(), |offset| index + 1 + offset);
            blocks.push(lines[index..end].to_vec());
        }
    }
    assert_eq!(blocks.len(), count, "{marker}");
    blocks
}

fn nav_text_from_lines(lines: impl IntoIterator<Item = String>) -> String {
    lines.into_iter().map(|line| line + "\n").collect()
}

fn coverage_f64(value: &Value) -> f64 {
    value.as_f64().expect("coverage time")
}

/// The S36 block alone under a valid header is one SBAS satellite with one record,
/// covered from its `t0` in GPS time.
#[test]
fn inspect_nav_reports_an_isolated_sbas_record() {
    let lines = kms_nav_lines();
    assert_eq!(lines[1411], "> EPH S36 SBAS");
    let text = nav_text_from_lines(
        kms_header(&lines)
            .into_iter()
            .chain(lines[1411..1416].to_vec()),
    );
    let nav = sidereon::parse_rinex_nav(&text).expect("S36");
    assert_eq!(nav.sbas_records().len(), 1);
    let t0 = nav.sbas_records()[0].t0_j2000_s();
    // 2022-06-08 10:00:00 GPST: 8194 days after 2000-01-01, less 12 h, plus 10 h.
    assert_eq!(t0.to_bits(), 707_954_400.0_f64.to_bits());

    let (stdout, report) = inspect_both("s36.rnx", &text);
    let counts = [
        ("records", 0),
        ("glonass_records", 0),
        ("sbas_records", 1),
        ("satellite_count", 1),
        ("skipped_records", 0),
        ("departures", 0),
    ];
    assert_report_counts(&stdout, &counts);
    assert_eq!(report_value(&stdout, "systems"), Some("SBAS"));
    assert_eq!(report_value(&stdout, "satellites"), Some("S36"));
    assert_eq!(
        report_value(&stdout, "span"),
        Some("SBAS GPST t0 707954400.000 to 707954400.000 j2000_s")
    );

    assert_mcp_counts(&report, &counts);
    assert_eq!(report["systems"], json!(["SBAS"]));
    assert_eq!(report["satellites"], json!(["S36"]));
    let coverage = report["coverage"].as_array().expect("coverage");
    assert_eq!(coverage.len(), 1, "{report}");
    assert_eq!(coverage[0]["family"], "sbas");
    assert_eq!(coverage[0]["scale"], "GPST");
    assert_eq!(coverage[0]["origin"], "J2000");
    assert_eq!(coverage[0]["records"], 1);
    for end in ["first", "last"] {
        assert_eq!(
            coverage_f64(&coverage[0][end]["j2000_s"]).to_bits(),
            t0.to_bits()
        );
    }
}

/// Two records each of G05, R04 and S36: every family counts its records, the
/// satellites count once each, and each family is covered in its own scale.
#[test]
fn inspect_nav_reports_each_record_family_with_duplicate_satellites() {
    let lines = kms_nav_lines();
    let mut text_lines = kms_header(&lines);
    for marker in ["> EPH G05 LNAV", "> EPH R04 FDMA", "> EPH S36 SBAS"] {
        text_lines.extend(kms_blocks(&lines, marker, 2).into_iter().flatten());
    }
    let text = nav_text_from_lines(text_lines);
    let nav = sidereon::parse_rinex_nav(&text).expect("mixed families");
    assert_eq!(nav.records().len(), 2);
    assert_eq!(nav.glonass_records().len(), 2);
    assert_eq!(nav.sbas_records().len(), 2);
    let toe: Vec<(u32, u64)> = nav
        .records()
        .iter()
        .map(|record| (record.toe.week, record.toe.tow_s.to_bits()))
        .collect();
    assert_eq!(
        toe,
        [
            (2213_u32, 295_200.0_f64.to_bits()),
            (2213_u32, 302_400.0_f64.to_bits())
        ]
    );
    let glonass: Vec<f64> = nav
        .glonass_records()
        .iter()
        .map(|record| record.toe_utc_j2000_s)
        .collect();
    let sbas: Vec<f64> = nav
        .sbas_records()
        .iter()
        .map(|record| record.t0_j2000_s())
        .collect();
    // R04 at 09:45:00 and 10:15:00 UTC, S36 at 10:00:00 and 10:02:08 GPST, 2022-06-08.
    assert_eq!(
        glonass.iter().map(|t| t.to_bits()).collect::<Vec<_>>(),
        [707_953_500.0_f64.to_bits(), 707_955_300.0_f64.to_bits()]
    );
    assert_eq!(
        sbas.iter().map(|t| t.to_bits()).collect::<Vec<_>>(),
        [707_954_400.0_f64.to_bits(), 707_954_528.0_f64.to_bits()]
    );

    let (stdout, report) = inspect_both("families.rnx", &text);
    let counts = [
        ("records", 2),
        ("glonass_records", 2),
        ("sbas_records", 2),
        ("satellite_count", 3),
        ("skipped_records", 0),
        ("departures", 0),
    ];
    assert_report_counts(&stdout, &counts);
    assert_eq!(report_value(&stdout, "systems"), Some("GLONASS,GPS,SBAS"));
    assert_eq!(report_value(&stdout, "satellites"), Some("G05,R04,S36"));
    assert_eq!(
        report_value(&stdout, "span"),
        Some(
            "GPST toe 2213:295200.000 to 2213:302400.000 week:tow from 1980-01-06; \
             GLONASS UTC toe 707953500.000 to 707955300.000 j2000_s; \
             SBAS GPST t0 707954400.000 to 707954528.000 j2000_s"
        )
    );

    assert_mcp_counts(&report, &counts);
    assert_eq!(report["systems"], json!(["GLONASS", "GPS", "SBAS"]));
    assert_eq!(report["satellites"], json!(["G05", "R04", "S36"]));
    let coverage = report["coverage"].as_array().expect("coverage");
    assert_eq!(coverage.len(), 3, "{report}");
    assert_eq!(
        coverage
            .iter()
            .map(|entry| (
                entry["family"].as_str().unwrap(),
                entry["scale"].as_str().unwrap(),
                entry["origin"].as_str().unwrap(),
                entry["records"].as_u64().unwrap(),
            ))
            .collect::<Vec<_>>(),
        [
            ("keplerian", "GPST", "1980-01-06", 2),
            ("glonass", "UTC", "J2000", 2),
            ("sbas", "GPST", "J2000", 2),
        ]
    );
    for (end, index) in [("first", 0), ("last", 1)] {
        assert_eq!(coverage[0][end]["week"], toe[index].0);
        assert_eq!(
            coverage_f64(&coverage[0][end]["tow_s"]).to_bits(),
            toe[index].1
        );
        assert_eq!(
            coverage_f64(&coverage[1][end]["j2000_s"]).to_bits(),
            glonass[index].to_bits()
        );
        assert_eq!(
            coverage_f64(&coverage[2][end]["j2000_s"]).to_bits(),
            sbas[index].to_bits()
        );
    }
}

/// One row of `rtklib_gpst_bdt.tsv`: a GPST week and time of week and the BDT week
/// and time of week of the same instant, as RTKLIB maps them.
struct GpstBdt {
    gps_week: u32,
    gps_tow: f64,
    bdt_week: u32,
    bdt_tow: f64,
}

fn rtklib_gpst_bdt() -> Vec<GpstBdt> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/rtklib_gpst_bdt.tsv");
    let bits = |text: &str| f64::from_bits(u64::from_str_radix(text, 16).expect("hex bits"));
    fs::read_to_string(path)
        .expect("read RTKLIB GPST/BDT fixture")
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| {
            let fields: Vec<&str> = line.split_whitespace().collect();
            assert_eq!(
                (fields[0], fields[3], fields[6], fields[9]),
                ("gps", "bdt", "back", "gpst_minus_bdt"),
                "{line}"
            );
            let row = GpstBdt {
                gps_week: fields[1].parse().expect("GPS week"),
                gps_tow: bits(fields[2]),
                bdt_week: fields[4].parse().expect("BDT week"),
                bdt_tow: bits(fields[5]),
            };
            // RTKLIB maps the BDT time back to the same GPST, 14 s after BDT.
            assert_eq!(fields[7].parse::<u32>().expect("week"), row.gps_week);
            assert_eq!(bits(fields[8]).to_bits(), row.gps_tow.to_bits());
            assert_eq!(bits(fields[10]).to_bits(), 14.0_f64.to_bits());
            row
        })
        .collect()
}

/// A C29 D1 block of KMS300DNK restated with its `toc` and `toe` at `toc_label`
/// (BDT) and `toe_field`.
fn beidou_block(lines: &[String], toc_label: &str, toe_field: &str) -> Vec<String> {
    let mut block = kms_blocks(lines, "> EPH C29 D1", 1).remove(0);
    assert_eq!(&block[1][4..23], "2022 06 08 09 00 00");
    block[1].replace_range(4..23, toc_label);
    assert_eq!(&block[4][4..23], " 2.916000000000E+05");
    block[4].replace_range(4..23, toe_field);
    block
}

/// The records of one `toe` scale at the two instants of `rtklib_gpst_bdt.tsv`.
struct ScaleToe {
    satellite: &'static str,
    scale: &'static str,
    origin: &'static str,
    /// Week and time of week at each instant, as RTKLIB states them.
    times: Vec<(u32, f64)>,
}

/// GPS and BeiDou records at the same instants: G05 at 10:00:00 and 12:00:00 GPST,
/// and C29 at the BDT times RTKLIB gives for them, 1356 weeks and 14 s apart on
/// their native counts. Each scale keeps its own week count and origin; nothing
/// spans the 26 years between the two week origins.
#[test]
fn inspect_nav_reports_gps_and_beidou_toe_in_their_own_scales() {
    let rtklib = rtklib_gpst_bdt();
    assert_eq!(rtklib.len(), 2);
    let lines = kms_nav_lines();
    let mut text_lines = kms_header(&lines);
    text_lines.extend(
        kms_blocks(&lines, "> EPH G05 LNAV", 2)
            .into_iter()
            .flatten(),
    );
    text_lines.extend(beidou_block(
        &lines,
        "2022 06 08 09 59 46",
        " 2.951860000000E+05",
    ));
    text_lines.extend(beidou_block(
        &lines,
        "2022 06 08 11 59 46",
        " 3.023860000000E+05",
    ));
    let text = nav_text_from_lines(text_lines);
    let nav = sidereon::parse_rinex_nav(&text).expect("GPS and BeiDou");
    let toe: Vec<(String, u32, u64)> = nav
        .records()
        .iter()
        .map(|record| {
            (
                record.satellite_id.to_string(),
                record.toe.week,
                record.toe.tow_s.to_bits(),
            )
        })
        .collect();
    let scales = [
        ScaleToe {
            satellite: "G05",
            scale: "GPST",
            origin: "1980-01-06",
            times: rtklib
                .iter()
                .map(|row| (row.gps_week, row.gps_tow))
                .collect(),
        },
        ScaleToe {
            satellite: "C29",
            scale: "BDT",
            origin: "2006-01-01",
            times: rtklib
                .iter()
                .map(|row| (row.bdt_week, row.bdt_tow))
                .collect(),
        },
    ];
    let expected: Vec<(String, u32, u64)> = scales
        .iter()
        .flat_map(|scale| {
            scale
                .times
                .iter()
                .map(move |(week, tow)| (scale.satellite.to_string(), *week, tow.to_bits()))
        })
        .collect();
    assert_eq!(toe, expected);

    let (stdout, report) = inspect_both("gps-beidou.rnx", &text);
    assert_report_counts(
        &stdout,
        &[
            ("records", 4),
            ("satellite_count", 2),
            ("skipped_records", 0),
        ],
    );
    let span = scales
        .iter()
        .map(
            |ScaleToe {
                 scale,
                 origin,
                 times,
                 ..
             }| {
                format!(
                    "{scale} toe {}:{:.3} to {}:{:.3} week:tow from {origin}",
                    times[0].0, times[0].1, times[1].0, times[1].1
                )
            },
        )
        .collect::<Vec<_>>()
        .join("; ");
    assert_eq!(report_value(&stdout, "span"), Some(span.as_str()));
    assert_eq!(
        span,
        "GPST toe 2213:295200.000 to 2213:302400.000 week:tow from 1980-01-06; \
         BDT toe 857:295186.000 to 857:302386.000 week:tow from 2006-01-01"
    );

    let coverage = report["coverage"].as_array().expect("coverage");
    assert_eq!(coverage.len(), 2, "{report}");
    for (
        entry,
        ScaleToe {
            scale,
            origin,
            times,
            ..
        },
    ) in coverage.iter().zip(&scales)
    {
        assert_eq!(entry["family"], "keplerian");
        assert_eq!(entry["scale"], *scale);
        assert_eq!(entry["origin"], *origin);
        assert_eq!(entry["records"], 2);
        for (end, (week, tow)) in ["first", "last"].into_iter().zip(times) {
            assert_eq!(entry[end]["week"], *week);
            assert_eq!(coverage_f64(&entry[end]["tow_s"]).to_bits(), tow.to_bits());
        }
        // Each scale spans the two hours between its own records.
        let elapsed_s = (entry["last"]["week"].as_f64().unwrap()
            - entry["first"]["week"].as_f64().unwrap())
            * 604_800.0
            + (coverage_f64(&entry["last"]["tow_s"]) - coverage_f64(&entry["first"]["tow_s"]));
        assert_eq!(elapsed_s.to_bits(), 7_200.0_f64.to_bits());
    }
}

/// A record whose stated week is the week before its `toc` is covered in the week
/// its `toe` is moved to, within half a week of `toc`.
#[test]
fn inspect_nav_reports_toe_in_the_week_adjusted_to_toc() {
    let lines = kms_nav_lines();
    let mut block = kms_blocks(&lines, "> EPH G05 LNAV", 1).remove(0);
    block[1].replace_range(4..23, "2022 06 12 00 00 00");
    assert_eq!(&block[4][4..23], " 2.952000000000E+05");
    block[4].replace_range(4..23, " 0.000000000000E+00");
    assert_eq!(&block[6][42..61], " 2.213000000000E+03");
    let text = nav_text_from_lines(kms_header(&lines).into_iter().chain(block));
    let nav = sidereon::parse_rinex_nav(&text).expect("G05");
    let record = nav.records()[0];
    assert_eq!(record.week, 2213);
    assert_eq!(
        (record.toe.week, record.toe.tow_s.to_bits()),
        (2214, 0.0_f64.to_bits())
    );

    let (stdout, report) = inspect_both("adjusted-week.rnx", &text);
    assert_eq!(
        report_value(&stdout, "span"),
        Some("GPST toe 2214:0.000 to 2214:0.000 week:tow from 1980-01-06")
    );
    for end in ["first", "last"] {
        assert_eq!(report["coverage"][0][end]["week"], 2214);
        assert_eq!(
            coverage_f64(&report["coverage"][0][end]["tow_s"]).to_bits(),
            0.0_f64.to_bits()
        );
    }
}

#[test]
fn inspect_sp3_window_prints_scoped_continuity_verdict() {
    let sp3 = fixture(&["sp3", "COD0MGXFIN_20201770000_01D_05M_ORB.SP3"]);
    let output = run(&[
        "inspect",
        sp3.to_str().expect("fixture path utf8"),
        "--window",
        "646358400",
        "646401600",
    ]);
    assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
    assert_eq!(stderr(&output), "");
    let stdout = stdout(&output);
    assert!(stdout.contains("continuity: attested"), "{stdout}");
    assert!(stdout.contains("window_continuity: accept"), "{stdout}");
    assert!(stdout.contains("stencil_before_s=3900"), "{stdout}");
    assert!(stdout.contains("stencil_after_s=3900"), "{stdout}");
}

#[test]
fn inspect_sp3_window_accepts_negative_j2000_endpoints() {
    let source = fs::read_to_string(fixture(&[
        "sp3",
        "COD0OPSFIN_20261200945_02H30M_15M_ORB_trim.SP3",
    ]))
    .expect("read trimmed SP3 fixture");
    // Relabel the 09:45-12:15 UTC arc onto 1999-12-31 (all negative J2000
    // seconds: -94500 to -85500) and onto 2000-01-01 (crossing J2000 noon:
    // -8100 to 900).
    let pre_j2000 = source.replace("2026  4 30", "1999 12 31").replace(
        "## 2416 345600.00000000   300.00000000 61160",
        "## 1042 432000.00000000   900.00000000 51543",
    );
    assert_ne!(pre_j2000, source);
    let pre_path = temp_text_file("pre-j2000.sp3", &pre_j2000);
    let output = run(&[
        "inspect",
        pre_path.to_str().expect("temp path utf8"),
        "--window",
        "-94500",
        "-85500",
    ]);
    let _ = fs::remove_file(&pre_path);
    assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
    assert_eq!(stderr(&output), "");
    let out = stdout(&output);
    assert_eq!(
        report_value(&out, "span"),
        Some("-94500.000 to -85500.000 j2000_s"),
        "{out}"
    );
    // Eleven epochs leave five or six for a prediction that needs eleven: no
    // sample can be judged, and nothing is found.
    assert!(out.contains("continuity: not_judged (defects=0,"), "{out}");
    assert!(
        out.contains("window_continuity: refuse (influencing_defects=0,"),
        "{out}"
    );

    let crossing_j2000 = source.replace("2026  4 30", "2000  1  1").replace(
        "## 2416 345600.00000000   300.00000000 61160",
        "## 1042 518400.00000000   900.00000000 51544",
    );
    assert_ne!(crossing_j2000, source);
    let crossing_path = temp_text_file("crossing-j2000.sp3", &crossing_j2000);
    for (from, through) in [("-8100", "900"), ("-.5", "0"), ("-.5", ".5")] {
        let output = run(&[
            "inspect",
            crossing_path.to_str().expect("temp path utf8"),
            "--window",
            from,
            through,
        ]);
        assert_eq!(
            output.status.code(),
            Some(0),
            "({from}, {through}): {}",
            stderr(&output)
        );
        assert_eq!(stderr(&output), "", "({from}, {through})");
        let out = stdout(&output);
        assert_eq!(
            report_value(&out, "span"),
            Some("-8100.000 to 900.000 j2000_s"),
            "{out}"
        );
        assert!(out.contains("continuity: not_judged (defects=0,"), "{out}");
        assert!(
            out.contains("window_continuity: refuse (influencing_defects=0,"),
            "{out}"
        );
    }
    let _ = fs::remove_file(&crossing_path);
}

#[test]
fn qc_json_includes_lint_counts_and_qc_report() {
    let obs = fixture(&["obs", "ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx"]);
    let output = run(&[
        "qc",
        "--obs",
        obs.to_str().expect("fixture path utf8"),
        "--json",
    ]);
    assert!(
        output.status.success(),
        "status {:?}\nstderr:\n{}",
        output.status.code(),
        stderr(&output)
    );
    let json: Value = serde_json::from_slice(&output.stdout).expect("qc JSON");
    assert!(json["lint"]["counts"]["fatal"].as_u64().is_some());
    assert!(
        json["qc"]["total_epoch_records"]
            .as_u64()
            .expect("total epochs")
            >= 2
    );
}

#[test]
fn qc_json_reports_unknown_zero_interval_without_panicking_or_using_it() {
    let obs = fixture(&["qc", "rinex_qc_repair_roundtrip-zero-interval-unknown.rnx"]);
    let output = run(&[
        "qc",
        "--obs",
        obs.to_str().expect("fixture path utf8"),
        "--json",
    ]);
    assert!(
        output.status.success(),
        "status {:?}\nstdout:\n{}\nstderr:\n{}",
        output.status.code(),
        stdout(&output),
        stderr(&output)
    );

    let json: Value = serde_json::from_slice(&output.stdout).expect("qc JSON");
    assert_eq!(json["parse_error"], Value::Null);
    assert_eq!(json["qc"]["interval_s"], Value::Null);
    assert_eq!(json["qc"]["interval_source"], "Unresolved");
    assert_eq!(json["lint"]["counts"]["info"], 1);
    assert!(json["lint"]["findings"]
        .as_array()
        .expect("lint findings")
        .iter()
        .any(|finding| {
            finding["code"] == "OBS-H19"
                && finding["severity"] == "info"
                && finding["at"]["field"] == "INTERVAL"
        }));
}

#[test]
fn esbc_sp3_trust_region_solve_matches_regression_lock() {
    let [obs, nav, sp3] = esbc_solve_paths();
    let actual: Vec<_> = core_esbc_solve(
        &obs,
        &nav,
        &sp3,
        Some(SolverRecipe::ScipyHostLapackReference),
    )
    .iter()
    .map(solve_epoch_bits)
    .collect();
    let reference: Value =
        serde_json::from_str(include_str!("fixtures/esbc_sp3_solve_bits.json")).unwrap();
    assert_eq!(&actual, reference["epochs"].as_array().unwrap());
}

#[test]
fn solve_json_reports_successful_epochs_and_metrics() {
    let [obs, nav, sp3] = esbc_solve_paths();
    let expected: Vec<_> = core_esbc_solve(&obs, &nav, &sp3, None)
        .iter()
        .map(solve_epoch_bits)
        .collect();
    let output = run(&[
        "solve",
        "--obs",
        obs.to_str().expect("fixture path utf8"),
        "--nav",
        nav.to_str().expect("fixture path utf8"),
        "--sp3",
        sp3.to_str().expect("fixture path utf8"),
        "--json",
    ]);
    assert!(
        output.status.success(),
        "status {:?}\nstdout:\n{}\nstderr:\n{}",
        output.status.code(),
        stdout(&output),
        stderr(&output)
    );
    let cli: Value = serde_json::from_slice(&output.stdout).expect("solve JSON");
    let mcp = run_mcp(
        "solve_rinex",
        json!({"obs_path": obs, "nav_path": nav, "sp3_path": sp3}),
    );
    for (label, report) in [("CLI", cli), ("MCP", mcp)] {
        assert_eq!(report["source"], "sp3", "{label}");
        assert_eq!(report["summary"]["assembled_epochs"], 2, "{label}");
        assert_eq!(report["summary"]["solved_count"], 2, "{label}");
        assert_eq!(report["summary"]["failed_count"], 0, "{label}");
        let actual: Vec<_> = report["epochs"]
            .as_array()
            .unwrap()
            .iter()
            .map(solve_epoch_bits)
            .collect();
        assert_eq!(actual, expected, "{label}");
    }
}

fn esbc_solve_paths() -> [PathBuf; 3] {
    [
        fixture(&["obs", "ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx"]),
        fixture(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]),
        fixture(&["sp3", "COD0MGXFIN_20201770000_01D_05M_ORB.SP3"]),
    ]
}

fn core_esbc_solve(
    obs_path: &Path,
    nav_path: &Path,
    sp3_path: &Path,
    solver: Option<SolverRecipe>,
) -> Vec<Value> {
    let obs = load_rinex_obs(obs_path).expect("ESBC observations");
    let mut nav = load_rinex_nav(nav_path).expect("ESBC broadcast context");
    let sp3 = load_sp3(&fs::read(sp3_path).unwrap()).expect("COD precise products");
    let mut options = RinexSppOptions::default_for(&obs).unwrap();
    if solver.is_some() {
        // The recorded bits come from RTKLIB's troposphere and record selection, and
        // from the GPS ionosphere set for every system.
        nav.set_selection_policy(BroadcastSelectionPolicy::RtklibNearestReference);
        options = options
            .with_troposphere_model(TroposphereModel::Rtklib)
            .with_galileo_ionosphere(GalileoIonosphereModel::GpsKlobuchar);
    }
    let source = RinexSppSource::with_broadcast_context(&sp3, &nav);
    let epochs = spp_inputs_from_rinex_obs(&obs, &source, &options).unwrap();
    let expected_times = ["2020-06-25T00:00:00.000", "2020-06-25T00:00:30.000"];
    assert_eq!(epochs.len(), expected_times.len());
    let mut solved = Vec::with_capacity(epochs.len());
    for (index, epoch) in epochs.iter().enumerate() {
        assert_eq!(epoch.epoch_index, index);
        let time = epoch.epoch;
        assert_eq!(
            (time.year, time.month, time.day, time.hour, time.minute),
            (2020, 6, 25, 0, 0)
        );
        assert_eq!(time.second.to_bits(), [0.0_f64, 30.0][index].to_bits());
        let solution = match solver {
            Some(recipe) => solve_with_solver(&source, &epoch.inputs, true, recipe).unwrap(),
            None => solve_spp(&source, &epoch.inputs, true, SolvePolicy::default()).unwrap(),
        };
        let geodetic = solution.geodetic.unwrap();
        let metrics = metrics_from_position_covariance(&solution.position_covariance).unwrap();
        let vertical_95 =
            vertical_radius_at(solution.position_covariance.enu_m2[2][2], PROBABILITY).unwrap();
        let satellites: Vec<_> = solution.used_sats.iter().map(ToString::to_string).collect();
        let systems: Vec<_> = solution
            .metadata
            .systems
            .iter()
            .map(ToString::to_string)
            .collect();
        solved.push(json!({
            "epoch_index": epoch.epoch_index,
            "time": expected_times[index],
            "solved": true,
            "error": null,
            "metrics_error": null,
            "lat_deg": rad_to_deg_ref(geodetic.lat_rad),
            "lon_deg": rad_to_deg_ref(geodetic.lon_rad),
            "height_m": geodetic.height_m,
            "ecef_m": solution.position.as_array(),
            "nsats": solution.used_sats.len(),
            "satellites": satellites,
            "systems": systems,
            "metrics": {
                "cep_m": metrics.cep_m.radius_m,
                "r95_m": metrics.r95_m.radius_m,
                "r99_m": metrics.r99_m.radius_m,
                "vertical_50_m": metrics.vep_m,
                "vertical_95_m": vertical_95,
                "sigma_e_m": metrics.sigma_e_m,
                "sigma_n_m": metrics.sigma_n_m,
                "sigma_u_m": metrics.sigma_u_m,
            },
        }));
    }
    solved
}

const SOLVE_FLOAT_FIELDS: &[&str] = &[
    "/lat_deg",
    "/lon_deg",
    "/height_m",
    "/ecef_m/0",
    "/ecef_m/1",
    "/ecef_m/2",
    "/metrics/cep_m",
    "/metrics/r95_m",
    "/metrics/r99_m",
    "/metrics/vertical_50_m",
    "/metrics/vertical_95_m",
    "/metrics/sigma_e_m",
    "/metrics/sigma_n_m",
    "/metrics/sigma_u_m",
];

fn solve_epoch_bits(epoch: &Value) -> Value {
    let mut epoch = epoch.clone();
    for field in SOLVE_FLOAT_FIELDS {
        let value = epoch.pointer_mut(field).expect("solve field");
        *value = json!(format!("{:016x}", float_bits(value)));
    }
    epoch
}

/// The trimmed ESBC observations with every label moved to another time system:
/// the same instants 18 s earlier in UTC and 14 s earlier in BeiDou time. Each
/// file is returned with the epoch times its reports keep.
fn equivalent_esbc_observations() -> Vec<(&'static str, PathBuf, [&'static str; 2])> {
    let text = fs::read_to_string(fixture(&[
        "obs",
        "ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx",
    ]))
    .expect("read ESBC observations");
    let relabel = |name: &str, scale: &str, seconds: [&str; 4]| {
        let [first, last, epoch0, epoch1] = seconds;
        let relabelled = text
            .replace(
                "  2020     6    25     0     0    0.0000000     GPS",
                &format!("  2020     6    24    23    59   {first}     {scale}"),
            )
            .replace(
                "  2020     6    25    23    59   30.0000000     GPS",
                &format!("  2020     6    25    23    59   {last}     {scale}"),
            )
            .replace(
                "> 2020 06 25 00 00 00.0000000",
                &format!("> 2020 06 24 23 59 {epoch0}"),
            )
            .replace(
                "> 2020 06 25 00 00 30.0000000",
                &format!("> 2020 06 25 00 00 {epoch1}"),
            );
        assert_ne!(relabelled, text);
        temp_text_file(name, &relabelled)
    };
    vec![
        (
            "GPS",
            fixture(&["obs", "ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx"]),
            ["2020-06-25T00:00:00.000", "2020-06-25T00:00:30.000"],
        ),
        (
            "UTC",
            relabel(
                "esbc-utc.rnx",
                "UTC",
                ["42.0000000", "12.0000000", "42.0000000", "12.0000000"],
            ),
            ["2020-06-24T23:59:42.000", "2020-06-25T00:00:12.000"],
        ),
        (
            "BDT",
            relabel(
                "esbc-bdt.rnx",
                "BDT",
                ["46.0000000", "16.0000000", "46.0000000", "16.0000000"],
            ),
            ["2020-06-24T23:59:46.000", "2020-06-25T00:00:16.000"],
        ),
    ]
}

/// The epochs of a solve report as bits, without their times, and the times.
fn report_bits_and_times(report: &Value) -> (Vec<Value>, Vec<String>) {
    report["epochs"]
        .as_array()
        .expect("report epochs")
        .iter()
        .map(|epoch| {
            let mut bits = solve_epoch_bits(epoch);
            let time = bits["time"].as_str().expect("epoch time").to_string();
            bits.as_object_mut().expect("epoch object").remove("time");
            (bits, time)
        })
        .unzip()
}

/// Equivalent observation files in GPS time, UTC and BeiDou time solve to the
/// same bits through the CLI and MCP, on broadcast and on SP3 products, and each
/// report keeps its own file's epoch labels.
#[test]
fn equivalent_observation_time_systems_solve_to_the_same_bits() {
    let [_, nav, sp3] = esbc_solve_paths();
    let files = equivalent_esbc_observations();
    for sp3 in [None, Some(&sp3)] {
        let mut reports = Vec::new();
        for (scale, obs, times) in &files {
            let mut args = vec![
                "solve",
                "--obs",
                obs.to_str().expect("path utf8"),
                "--nav",
                nav.to_str().expect("path utf8"),
                "--json",
            ];
            let mut arguments = json!({"obs_path": obs, "nav_path": nav});
            if let Some(sp3) = sp3 {
                args.extend(["--sp3", sp3.to_str().expect("path utf8")]);
                arguments["sp3_path"] = json!(sp3);
            }
            let output = run(&args);
            assert!(
                output.status.success(),
                "{scale}: status {:?}\nstderr:\n{}",
                output.status.code(),
                stderr(&output)
            );
            let cli: Value = serde_json::from_slice(&output.stdout).expect("solve JSON");
            let mcp = run_mcp("solve_rinex", arguments);
            for report in [cli, mcp] {
                assert_eq!(report["summary"]["solved_count"], 2, "{scale}");
                let (bits, labels) = report_bits_and_times(&report);
                assert_eq!(labels, times.to_vec(), "{scale}");
                reports.push(bits);
            }
        }
        assert!(
            reports.iter().all(|bits| bits == &reports[0]),
            "solutions differ across equivalent labels with SP3 {sp3:?}"
        );
    }
    for (scale, obs, _) in files {
        if scale != "GPS" {
            fs::remove_file(obs).expect("remove relabelled observations");
        }
    }
}

/// A civil label: year, month, day, hour, minute and second.
type CivilLabel = (i32, u8, u8, u8, u8, f64);

/// One epoch of a relabelled ESBC observation file.
struct RelabelledEpoch {
    /// The epoch line's civil label.
    label: CivilLabel,
    /// The ESBC epoch whose records it carries.
    block: usize,
    /// The one satellite whose record it keeps, or `None` for every record.
    only: Option<&'static str>,
}

/// The ESBC observations under new epoch labels. `TIME OF FIRST OBS` takes the
/// first label in `scale`, and `TIME OF LAST OBS` takes the last one when
/// `last_in_header` and is left out otherwise.
fn relabelled_esbc_obs(
    name: &str,
    scale: &str,
    last_in_header: bool,
    epochs: &[RelabelledEpoch],
) -> PathBuf {
    let time_of_obs = |(year, month, day, hour, minute, second): CivilLabel, which: &str| {
        format!(
            "{year:6}{month:6}{day:6}{hour:6}{minute:6}{second:13.7}     {scale:<3}         \
             TIME OF {which} OBS\n"
        )
    };
    let text = fs::read_to_string(&esbc_solve_paths()[0]).expect("ESBC observations");
    let mut lines = text.lines();
    let mut out = String::new();
    for line in lines.by_ref() {
        let record = line.trim_end();
        if record.ends_with("TIME OF FIRST OBS") {
            out.push_str(&time_of_obs(epochs[0].label, "FIRST"));
        } else if record.ends_with("TIME OF LAST OBS") {
            if last_in_header {
                out.push_str(&time_of_obs(epochs[epochs.len() - 1].label, "LAST"));
            }
        } else {
            out.push_str(line);
            out.push('\n');
        }
        if record.ends_with("END OF HEADER") {
            break;
        }
    }
    let mut blocks: Vec<Vec<&str>> = Vec::new();
    for line in lines {
        if line.starts_with('>') {
            blocks.push(Vec::new());
        } else {
            blocks.last_mut().expect("ESBC epoch").push(line);
        }
    }
    for epoch in epochs {
        let records: Vec<_> = blocks[epoch.block]
            .iter()
            .filter(|record| epoch.only.is_none_or(|sat| record.starts_with(sat)))
            .collect();
        let (year, month, day, hour, minute, second) = epoch.label;
        out.push_str(&format!(
            "> {year:04} {month:02} {day:02} {hour:02} {minute:02} {second:010.7}  0{:3}\n",
            records.len()
        ));
        for record in records {
            out.push_str(record);
            out.push('\n');
        }
    }
    temp_text_file(name, &out)
}

/// Checks that an epoch label `YYYY-MM-DDTHH:MM:SS.sss` names the parsed
/// epoch's minute and prints a second with two integer digits and at least
/// three fraction digits that reads back as the parsed binary64.
fn assert_label_is_epoch(label: &str, epoch: ObsEpochTime) {
    let (minute, second) = label.rsplit_once(':').expect("epoch label");
    assert_eq!(
        minute,
        format!(
            "{:04}-{:02}-{:02}T{:02}:{:02}",
            epoch.year, epoch.month, epoch.day, epoch.hour, epoch.minute
        ),
        "{label}"
    );
    let (whole, fraction) = second.split_once('.').expect("fractional second");
    assert_eq!(whole.len(), 2, "{label}");
    assert!(fraction.len() >= 3, "{label}");
    assert_eq!(
        second.parse::<f64>().unwrap().to_bits(),
        epoch.second.to_bits(),
        "{label}"
    );
}

fn parsed_epochs(obs: &Path) -> Vec<ObsEpochTime> {
    load_rinex_obs(obs)
        .expect("relabelled observations")
        .epochs()
        .iter()
        .map(|epoch| epoch.epoch.expect("epoch time"))
        .collect()
}

/// Labels at 59.9999 s, 1.0001 s and 1.0002 s in GPS minutes, which three
/// fixed fraction digits would print as `23:59:60.000`, `00:00:01.000` and
/// `00:00:01.000`.
const CIVIL_SECOND_LABELS: [&str; 3] = [
    "2020-06-24T23:59:59.9999",
    "2020-06-25T00:00:01.0001",
    "2020-06-25T00:00:01.0002",
];

/// GPS epochs at the [`CIVIL_SECOND_LABELS`]. The first two carry the records
/// of the ESBC epoch at 00:00:00 and solve; the last keeps one satellite and
/// does not.
fn civil_second_obs(name: &str) -> PathBuf {
    relabelled_esbc_obs(
        name,
        "GPS",
        true,
        &[
            RelabelledEpoch {
                label: (2020, 6, 24, 23, 59, 59.9999),
                block: 0,
                only: None,
            },
            RelabelledEpoch {
                label: (2020, 6, 25, 0, 0, 1.0001),
                block: 0,
                only: None,
            },
            RelabelledEpoch {
                label: (2020, 6, 25, 0, 0, 1.0002),
                block: 0,
                only: Some("G05"),
            },
        ],
    )
}

/// The report is written in full, and the failed epoch then sets the exit status.
fn assert_one_failed_solve(output: &Output) {
    assert_eq!(output.status.code(), Some(1), "{}", stderr(output));
    assert_eq!(stderr(output), "error: 1 epoch solves failed\n");
}

#[test]
fn solve_labels_keep_the_parsed_civil_second() {
    let obs = civil_second_obs("solve-civil-seconds.rnx");
    let [_, nav, _] = esbc_solve_paths();
    let epochs = parsed_epochs(&obs);
    assert_eq!(epochs.len(), CIVIL_SECOND_LABELS.len());
    for (label, epoch) in CIVIL_SECOND_LABELS.into_iter().zip(epochs) {
        assert_label_is_epoch(label, epoch);
    }
    let obs_arg = obs.to_str().expect("temp path utf8");
    let nav_arg = nav.to_str().expect("fixture path utf8");

    let output = run(&["solve", "--obs", obs_arg, "--nav", nav_arg, "--json"]);
    assert_one_failed_solve(&output);
    let cli: Value = serde_json::from_slice(&output.stdout).expect("solve JSON");
    let message = cli["epochs"][2]["error"]
        .as_str()
        .expect("failed epoch message")
        .to_string();
    let mcp = run_mcp("solve_rinex", json!({"obs_path": obs, "nav_path": nav}));
    for (source, report) in [("CLI", cli), ("MCP", mcp)] {
        let rows = report["epochs"].as_array().unwrap();
        let times: Vec<_> = rows
            .iter()
            .map(|row| row["time"].as_str().unwrap())
            .collect();
        assert_eq!(times, CIVIL_SECOND_LABELS, "{source}");
        let solved: Vec<_> = rows
            .iter()
            .map(|row| row["solved"].as_bool().unwrap())
            .collect();
        assert_eq!(solved, [true, true, false], "{source}");
        assert_eq!(
            report["errors"],
            json!([{
                "epoch_index": 2,
                "time": CIVIL_SECOND_LABELS[2],
                "message": message,
            }]),
            "{source}"
        );
    }

    let output = run(&["solve", "--obs", obs_arg, "--nav", nav_arg]);
    assert_one_failed_solve(&output);
    let text = stdout(&output);
    for label in CIVIL_SECOND_LABELS {
        assert!(
            text.lines()
                .any(|line| line.starts_with(&format!("{label} "))),
            "{label} row in:\n{text}"
        );
    }
    let error = format!("  epoch 2 {}: {message}", CIVIL_SECOND_LABELS[2]);
    assert!(
        text.lines().any(|line| line == error),
        "{error} in:\n{text}"
    );
}

#[test]
fn inspect_span_keeps_the_parsed_civil_second() {
    let obs = civil_second_obs("inspect-civil-seconds.rnx");
    let parsed = load_rinex_obs(&obs).expect("relabelled observations");
    let (first, first_scale) = parsed.header().time_of_first_obs.expect("first epoch");
    let (last, last_scale) = parsed.header().time_of_last_obs.expect("last epoch");
    assert_eq!(
        (first_scale, last_scale),
        (TimeScale::Gpst, TimeScale::Gpst)
    );
    assert_label_is_epoch(CIVIL_SECOND_LABELS[0], first);
    assert_label_is_epoch(CIVIL_SECOND_LABELS[2], last);

    let output = run(&["inspect", obs.to_str().expect("temp path utf8")]);
    assert!(output.status.success(), "{}", stderr(&output));
    let span = format!(
        "span: {} to {}",
        CIVIL_SECOND_LABELS[0], CIVIL_SECOND_LABELS[2]
    );
    let text = stdout(&output);
    assert!(text.lines().any(|line| line == span), "{span} in:\n{text}");
}

#[test]
fn inspect_span_keeps_leap_second_labels_to_utc() {
    // A UTC label inside the leap second is printed as given. A GPS label
    // 0.1 ms before the same midnight stays in its minute, and the span's last
    // end, which the header leaves out, comes from the last epoch line.
    for (scale, first_label, first_second, first_text) in [
        (TimeScale::Utc, "UTC", 60.1251, "2016-12-31T23:59:60.1251"),
        (TimeScale::Gpst, "GPS", 59.9999, "2016-12-31T23:59:59.9999"),
    ] {
        let obs = relabelled_esbc_obs(
            &format!("{first_label}-leap-second.rnx"),
            first_label,
            false,
            &[
                RelabelledEpoch {
                    label: (2016, 12, 31, 23, 59, first_second),
                    block: 0,
                    only: None,
                },
                RelabelledEpoch {
                    label: (2017, 1, 1, 0, 0, 0.0),
                    block: 1,
                    only: None,
                },
            ],
        );
        let labels = [first_text, "2017-01-01T00:00:00.000"];
        let parsed = load_rinex_obs(&obs).expect("relabelled observations");
        let (first, first_scale) = parsed.header().time_of_first_obs.expect("first epoch");
        assert_eq!(first_scale, scale);
        assert!(parsed.header().time_of_last_obs.is_none());
        assert_label_is_epoch(labels[0], first);
        let epochs = parsed_epochs(&obs);
        assert_eq!(epochs.len(), labels.len());
        for (label, epoch) in labels.into_iter().zip(epochs) {
            assert_label_is_epoch(label, epoch);
        }

        let output = run(&["inspect", obs.to_str().expect("temp path utf8")]);
        assert!(output.status.success(), "{}", stderr(&output));
        let span = format!("span: {} to {}", labels[0], labels[1]);
        let text = stdout(&output);
        assert!(text.lines().any(|line| line == span), "{span} in:\n{text}");
    }
}
