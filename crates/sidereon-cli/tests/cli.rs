use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use sidereon::positioning::SolvePolicy;
use sidereon::{
    horizontal_radius_at, load_rinex_nav, load_rinex_obs, load_sp3, metrics_from_enu_covariance_m2,
    metrics_from_position_covariance, solve_spp, spherical_radius_at, spp_inputs_from_rinex_obs,
    vertical_radius_at, RinexSppOptions, RinexSppSource,
};
use sidereon_core::astro::angles::rad_to_deg_ref;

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
    assert_eq!(response["result"]["isError"], false, "{response}");
    let result = response["result"]["structuredContent"].clone();
    let text = response["result"]["content"][0]["text"].as_str().unwrap();
    assert_eq!(serde_json::from_str::<Value>(text).unwrap(), result);
    result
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

#[test]
fn inspect_window_on_a_non_sp3_file_names_the_detected_format() {
    let nav = fixture(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]);
    let output = run(&[
        "inspect",
        nav.to_str().expect("fixture path utf8"),
        "--window",
        "0",
        "1",
    ]);
    assert!(!output.status.success());
    let stderr = stderr(&output);
    assert!(
        stderr.contains("--window is available only for SP3 products"),
        "{stderr}"
    );
    assert!(stderr.contains("RINEX NAV"), "{stderr}");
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
    assert!(stdout.contains("native_week_s"), "{stdout}");
    if !stdout.contains("glonass_records: 0") {
        assert!(stdout.contains("glonass_j2000_s"), "{stdout}");
    }
    assert!(!stdout.contains("native_s"), "{stdout}");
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
    assert!(
        output.status.success(),
        "status {:?}\nstderr:\n{}",
        output.status.code(),
        stderr(&output)
    );
    let stdout = stdout(&output);
    assert!(stdout.contains("continuity: attested"), "{stdout}");
    assert!(stdout.contains("window_continuity: accept"), "{stdout}");
    assert!(stdout.contains("stencil_before_s=3900"), "{stdout}");
    assert!(stdout.contains("stencil_after_s=3900"), "{stdout}");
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
fn esbc_sp3_core_solve_matches_regression_lock() {
    let [obs, nav, sp3] = esbc_solve_paths();
    let actual: Vec<_> = core_esbc_solve(&obs, &nav, &sp3)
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
    let expected: Vec<_> = core_esbc_solve(&obs, &nav, &sp3)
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

fn core_esbc_solve(obs_path: &Path, nav_path: &Path, sp3_path: &Path) -> Vec<Value> {
    let obs = load_rinex_obs(obs_path).expect("ESBC observations");
    let nav = load_rinex_nav(nav_path).expect("ESBC broadcast context");
    let sp3 = load_sp3(&fs::read(sp3_path).unwrap()).expect("COD precise products");
    let source = RinexSppSource::with_broadcast_context(&sp3, &nav);
    let options = RinexSppOptions::default_for(&obs).unwrap();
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
        let solution = solve_spp(&source, &epoch.inputs, true, SolvePolicy::default()).unwrap();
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
