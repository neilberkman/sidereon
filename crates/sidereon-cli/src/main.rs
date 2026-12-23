use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{anyhow, bail, Context, Result};
use clap::{ArgGroup, Parser, Subcommand};
use serde::Serialize;
use serde_json::Value;
use sidereon::antex::AntennaKind;
use sidereon::astro::sgp4::{parse_tle_file_with_policy, OpsMode, TleFile};
use sidereon::astro::tle::TlePolicy;
use sidereon::ephemeris::{
    assess_continuity, BroadcastEphemeris, ContinuityOptions, EpochWindow, OrbitClass, Sp3,
    StencilExtent,
};
use sidereon::positioning::{ReceiverSolution, SolvePolicy};
use sidereon::qc_obs::{observation_qc, render_text as render_obs_qc_text};
use sidereon::rinex::qc::{FindingRef, LintReport, Severity};
use sidereon::rinex::ObservationFile;
use sidereon::{
    decode_crinex, horizontal_radius_at, load_rinex_nav, load_rinex_obs, load_sp3,
    metrics_from_enu_covariance_m2, metrics_from_position_covariance, parse_antex, parse_rinex_nav,
    parse_rinex_obs, spherical_radius_at, spp_inputs_from_rinex_obs, vertical_radius_at,
    ErrorMetricsError, PercentileRadius, PositionErrorMetrics, RinexSppEpochInputs,
    RinexSppOptions, RinexSppSource,
};
use sidereon_core::astro::angles::rad_to_deg_ref as rad_to_deg;

mod inspect;
mod mcp;
mod msm_epoch;
mod transport;
mod tui;

use inspect::NavSummary;

#[derive(Parser)]
#[command(name = "sidereon", version)]
#[command(about = "GNSS file inspection, QC, SPP solving, and covariance metrics")]
#[command(
    after_long_help = "JSON output uses stable field names. solve: source, obs, nav, sp3, epochs, summary, errors. qc: obs, lint, qc, parse_error. inspect output is human text with path, type, span, counts, systems, satellites. metrics accepts JSON input through --json-file and emits JSON with --json. tui is an interactive replay monitor for RINEX OBS plus NAV."
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Solve RINEX observation epochs with broadcast NAV or SP3 precise orbits.
    Solve {
        /// RINEX observation file.
        #[arg(long)]
        obs: PathBuf,
        /// RINEX broadcast navigation file.
        #[arg(long)]
        nav: PathBuf,
        /// Optional SP3 precise-orbit file. Broadcast NAV is still used for ionosphere and GLONASS context.
        #[arg(long)]
        sp3: Option<PathBuf>,
        /// Emit JSON with stable fields: source, obs, nav, sp3, epochs, summary, errors.
        #[arg(long)]
        json: bool,
    },
    /// Lint a RINEX observation file and print observation QC rollups.
    Qc {
        /// RINEX observation file.
        #[arg(long)]
        obs: PathBuf,
        /// Emit JSON with stable fields: obs, lint, qc, parse_error.
        #[arg(long)]
        json: bool,
    },
    /// Compute position-error metrics from an ENU covariance.
    #[command(group(
        ArgGroup::new("input")
            .required(true)
            .args(["enu_cov", "json_file"])
    ))]
    Metrics {
        /// ENU covariance as nine comma-separated numbers, row-major.
        #[arg(long, allow_hyphen_values = true, value_parser = parse_enu_cov)]
        enu_cov: Option<[[f64; 3]; 3]>,
        /// JSON input: a flat 9-array, 3x3 array, or object with enu_covariance_m2.
        #[arg(long)]
        json_file: Option<PathBuf>,
        /// Additional percentile probability for horizontal, vertical, and spherical bounds.
        #[arg(
            long,
            default_value_t = 0.95,
            allow_hyphen_values = true,
            value_parser = parse_probability
        )]
        probability: f64,
        /// Emit JSON with stable fields for covariance and derived metrics.
        #[arg(long)]
        json: bool,
    },
    /// Recognize a file's format from its header or layout and read it with that parser.
    Inspect {
        /// File to inspect.
        file: PathBuf,
        /// SP3 files only: continuity over FROM THROUGH, endpoints inclusive, in product-scale seconds since J2000.
        ///
        /// Both endpoints are included in the window and are seconds since J2000
        /// counted from the SP3 epoch labels in the product's own time system.
        /// Any other recognized file format is a usage error.
        #[arg(
            long,
            num_args = 2,
            allow_hyphen_values = true,
            value_names = ["FROM", "THROUGH"]
        )]
        window: Option<Vec<f64>>,
    },
    /// Replay a RINEX OBS/NAV solve or watch a live RTCM stream.
    #[command(group(ArgGroup::new("nav_source").args(["nav", "ntrip_nav"])))]
    Tui {
        /// Replay input observation file. Required in replay mode.
        #[arg(long, required_unless_present_any = ["ntrip", "tcp"])]
        obs: Option<PathBuf>,
        /// Navigation file. Required in replay mode.
        #[arg(long, required_unless_present_any = ["ntrip", "tcp"])]
        nav: Option<PathBuf>,
        /// Live mode navigation file when `--nav` is not used.
        #[arg(long)]
        ntrip_nav: Option<PathBuf>,
        /// NTRIP caster: https://host[:port]/ (TLS, port 443 by default),
        /// http://host[:port]/ or host[:port] (plain TCP, port 2101 by default).
        /// Requires `--mount` and a navigation file.
        #[arg(
            long,
            conflicts_with = "tcp",
            requires = "mount",
            requires = "nav_source"
        )]
        ntrip: Option<String>,
        /// NTRIP mountpoint, with or without a leading `/`.
        #[arg(long)]
        mount: Option<String>,
        /// Read-only source host[:port] for raw TCP RTCM (port 2101 by default).
        /// Requires a navigation file.
        #[arg(long, requires = "nav_source")]
        tcp: Option<String>,
        /// NTRIP username.
        #[arg(long)]
        user: Option<String>,
        /// NTRIP password (or `SIDEREON_NTRIP_PASSWORD`).
        #[arg(long)]
        pass: Option<String>,
        /// Replay speed multiplier, finite and positive.
        #[arg(
            long,
            default_value_t = 10.0,
            allow_hyphen_values = true,
            value_parser = parse_speed
        )]
        speed: f64,
        /// Fixed GGA latitude for live NTRIP mode, degrees north in [-90, 90].
        /// Requires --gga-lon. The caster receives this position as soon as it
        /// accepts the stream, before the first fix.
        #[arg(
            long,
            requires = "gga_lon",
            allow_hyphen_values = true,
            value_parser = parse_gga_latitude
        )]
        gga_lat: Option<f64>,
        /// Fixed GGA longitude for live NTRIP mode, degrees east in [-180, 180].
        /// Requires --gga-lat.
        #[arg(
            long,
            requires = "gga_lat",
            allow_hyphen_values = true,
            value_parser = parse_gga_longitude
        )]
        gga_lon: Option<f64>,
        /// Start paused after loading the first epoch.
        #[arg(long)]
        paused: bool,
    },
    /// Serve MCP tools over stdio for typed capabilities.
    ServeMcp {
        /// Tool profile: gnss, astro, or all.
        #[arg(long, value_enum, default_value_t = mcp::Profile::All)]
        profile: mcp::Profile,
    },
}

/// A command-line usage error that can only be found after parsing, such as
/// an option the detected input format does not accept. It exits with status
/// 2, like the parser's own usage errors.
#[derive(Debug)]
struct UsageError(String);

impl std::fmt::Display for UsageError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for UsageError {}

fn usage_error(message: impl Into<String>) -> anyhow::Error {
    anyhow::Error::new(UsageError(message.into()))
}

/// Exit status for an error from a parsed command: 2 for usage errors, 1 for
/// read, parse and solve failures.
fn exit_status(error: &anyhow::Error) -> u8 {
    if error.chain().any(|cause| cause.is::<UsageError>()) {
        2
    } else {
        1
    }
}

fn main() -> ExitCode {
    match Cli::try_parse() {
        Ok(cli) => match run(cli) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("error: {error:#}");
                ExitCode::from(exit_status(&error))
            }
        },
        Err(error) => {
            let code = match error.kind() {
                clap::error::ErrorKind::DisplayHelp | clap::error::ErrorKind::DisplayVersion => 0,
                _ => 2,
            };
            let _ = error.print();
            ExitCode::from(code)
        }
    }
}

fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Command::Solve {
            obs,
            nav,
            sp3,
            json,
        } => solve_command(&obs, &nav, sp3.as_deref(), json),
        Command::Qc { obs, json } => qc_command(&obs, json),
        Command::Metrics {
            enu_cov,
            json_file,
            probability,
            json,
        } => metrics_command(enu_cov, json_file.as_deref(), probability, json),
        Command::Inspect { file, window } => inspect_command(&file, window.as_deref()),
        Command::Tui {
            obs,
            nav,
            ntrip_nav,
            ntrip,
            mount,
            tcp,
            user,
            pass,
            speed,
            gga_lat,
            gga_lon,
            paused,
        } => {
            // The parser has enforced the source, mount, GGA and navigation
            // file constraints, so each mode finds the arguments it needs.
            // Only NTRIP mode reads `--mount` and the credentials, so only
            // NTRIP mode validates them.
            let gga_fixed = fixed_gga_position(gga_lat, gga_lon)?;
            let mode = match (ntrip, tcp) {
                (Some(ntrip), _) => tui::LiveMode::Ntrip(ntrip_live_input(
                    &ntrip,
                    mount.as_deref(),
                    user,
                    pass,
                    gga_fixed,
                )?),
                (None, Some(tcp)) => {
                    let (host, port) = transport::parse_tcp_source(&tcp)
                        .map_err(|error| usage_error(format!("{error:#}")))?;
                    tui::LiveMode::Tcp(tui::TcpConfigInput { host, port })
                }
                (None, None) => tui::LiveMode::Replay,
            };
            let nav_path = nav
                .or(ntrip_nav)
                .ok_or_else(|| usage_error("--nav or --ntrip-nav is required"))?;
            tui::run_tui(obs.as_deref(), &nav_path, speed, paused, mode)
        }
        Command::ServeMcp { profile } => {
            mcp::serve_mcp_command(profile).context("start serve-mcp stdio server")
        }
    }
}

/// Reads `--gga-lat`: a finite latitude in degrees within [-90, 90].
fn parse_gga_latitude(text: &str) -> std::result::Result<f64, String> {
    parse_gga_degrees(text, 90.0, "latitude")
}

/// Reads `--gga-lon`: a finite longitude in degrees within [-180, 180].
fn parse_gga_longitude(text: &str) -> std::result::Result<f64, String> {
    parse_gga_degrees(text, 180.0, "longitude")
}

fn parse_gga_degrees(text: &str, limit: f64, name: &str) -> std::result::Result<f64, String> {
    let value = text
        .parse::<f64>()
        .map_err(|_| format!("{name} must be a number of degrees"))?;
    if !value.is_finite() || !(-limit..=limit).contains(&value) {
        return Err(format!(
            "{name} must be finite and within [-{limit}, {limit}] degrees"
        ));
    }
    Ok(value)
}

/// The fixed GGA position from `--gga-lat` and `--gga-lon`, which are given
/// together or not at all.
fn fixed_gga_position(
    lat_deg: Option<f64>,
    lon_deg: Option<f64>,
) -> Result<Option<tui::FixedGgaPosition>> {
    match (lat_deg, lon_deg) {
        (Some(lat_deg), Some(lon_deg)) => Ok(Some(tui::FixedGgaPosition { lat_deg, lon_deg })),
        (None, None) => Ok(None),
        _ => Err(usage_error(
            "--gga-lat and --gga-lon must be given together",
        )),
    }
}

/// The live NTRIP settings from `--ntrip`, `--mount` and the credentials,
/// read from `SIDEREON_NTRIP_USER` and `SIDEREON_NTRIP_PASSWORD` when the
/// flags are omitted. The caster address, mountpoint and active credentials
/// are checked here as usage errors, before any file, connection or terminal
/// is opened.
fn ntrip_live_input(
    ntrip: &str,
    mount: Option<&str>,
    user: Option<String>,
    pass: Option<String>,
    gga_fixed: Option<tui::FixedGgaPosition>,
) -> Result<tui::NtripConfigInput> {
    let caster =
        transport::parse_ntrip_caster(ntrip).map_err(|error| usage_error(format!("{error:#}")))?;
    let mountpoint = validate_ntrip_mountpoint(mount)?;
    let (user, user_from_flag) = resolve_ntrip_credential(user, "SIDEREON_NTRIP_USER");
    let (pass, pass_from_flag) = resolve_ntrip_credential(pass, "SIDEREON_NTRIP_PASSWORD");
    validate_active_ntrip_credentials(&user, user_from_flag, &pass, pass_from_flag)?;
    Ok(tui::NtripConfigInput {
        host: caster.host,
        port: caster.port,
        transport: caster.transport,
        mount: mountpoint,
        user,
        pass,
        gga_fixed,
    })
}

fn validate_ntrip_mountpoint(mount: Option<&str>) -> Result<String> {
    let mountpoint = match mount.map(|mount| mount.strip_prefix('/').unwrap_or(mount)) {
        Some(mount) if !mount.is_empty() => mount,
        _ => return Err(usage_error("--ntrip requires a non-empty --mount")),
    };
    if mountpoint
        .bytes()
        .any(|b| b.is_ascii_control() || b.is_ascii_whitespace() || b == b'/' || b == b'?')
    {
        return Err(usage_error(
            "--mount must not contain ASCII control bytes, whitespace, '/' or '?'",
        ));
    }
    Ok(mountpoint.to_string())
}

fn resolve_ntrip_credential(flag_value: Option<String>, env_var: &str) -> (String, bool) {
    match flag_value {
        Some(value) => (value, true),
        None => (
            std::env::var(env_var)
                .ok()
                .filter(|value| !value.is_empty())
                .unwrap_or_default(),
            false,
        ),
    }
}

fn validate_active_ntrip_credentials(
    user: &str,
    user_from_flag: bool,
    pass: &str,
    pass_from_flag: bool,
) -> Result<()> {
    if user.is_empty() || pass.is_empty() {
        return Ok(());
    }
    let user_label = if user_from_flag {
        "--user"
    } else {
        "--user (SIDEREON_NTRIP_USER)"
    };
    let pass_label = if pass_from_flag {
        "--pass"
    } else {
        "--pass (SIDEREON_NTRIP_PASSWORD)"
    };
    if user.contains(':') {
        return Err(usage_error(format!("{user_label} must not contain ':'")));
    }
    if user.bytes().any(|b| b == b'\r' || b == b'\n') {
        return Err(usage_error(format!(
            "{user_label} must not contain CR or LF"
        )));
    }
    if pass.bytes().any(|b| b == b'\r' || b == b'\n') {
        return Err(usage_error(format!(
            "{pass_label} must not contain CR or LF"
        )));
    }
    Ok(())
}

/// Parse `--probability` and check it with the radius functions' own test. A
/// zero up variance is always valid, so `vertical_radius_at` fails only for a
/// probability outside the domain all three radii share.
fn parse_probability(value: &str) -> Result<f64, String> {
    let probability = value.parse::<f64>().map_err(|error| error.to_string())?;
    match vertical_radius_at(0.0, probability) {
        Ok(_) => Ok(probability),
        Err(ErrorMetricsError::InvalidProbability) => {
            Err("must be at least 0 and less than 1".to_string())
        }
        Err(error) => Err(format!("{error:?}")),
    }
}

fn parse_speed(value: &str) -> Result<f64, String> {
    let speed = value.parse::<f64>().map_err(|error| error.to_string())?;
    if speed.is_finite() && speed > 0.0 {
        Ok(speed)
    } else {
        Err("must be a finite positive multiplier".to_string())
    }
}

fn solve_command(
    obs_path: &Path,
    nav_path: &Path,
    sp3_path: Option<&Path>,
    json: bool,
) -> Result<()> {
    let report = solve_rinex_report(obs_path, nav_path, sp3_path)?;
    if json {
        print_json(&report)?;
    } else {
        print_solve_human(&report);
    }
    if report.summary.failed_count > 0 {
        bail!("{} epoch solves failed", report.summary.failed_count);
    }
    Ok(())
}

pub(crate) fn solve_rinex_report(
    obs_path: &Path,
    nav_path: &Path,
    sp3_path: Option<&Path>,
) -> Result<SolveJson> {
    let obs =
        load_rinex_obs(obs_path).with_context(|| format!("load OBS {}", obs_path.display()))?;
    let nav =
        load_rinex_nav(nav_path).with_context(|| format!("load NAV {}", nav_path.display()))?;
    let options = RinexSppOptions::default_for(&obs).context("build default RINEX SPP options")?;

    let (source_label, assembled, solved) = if let Some(sp3_path) = sp3_path {
        let sp3_bytes =
            std::fs::read(sp3_path).with_context(|| format!("read SP3 {}", sp3_path.display()))?;
        let sp3 =
            load_sp3(&sp3_bytes).with_context(|| format!("parse SP3 {}", sp3_path.display()))?;
        let source = RinexSppSource::with_broadcast_context(&sp3, &nav);
        let assembled = spp_inputs_from_rinex_obs(&obs, &source, &options)
            .context("assemble RINEX SPP inputs")?;
        let solved = assembled
            .iter()
            .map(|epoch| sidereon::solve_spp(&source, &epoch.inputs, true, SolvePolicy::default()))
            .collect();
        ("sp3".to_string(), assembled, solved)
    } else {
        let assembled =
            spp_inputs_from_rinex_obs(&obs, &nav, &options).context("assemble RINEX SPP inputs")?;
        let solved = assembled
            .iter()
            .map(|epoch| sidereon::solve_spp(&nav, &epoch.inputs, true, SolvePolicy::default()))
            .collect();
        ("broadcast".to_string(), assembled, solved)
    };

    solve_report(
        source_label,
        obs_path,
        nav_path,
        sp3_path,
        &assembled,
        solved,
    )
}

fn solve_report(
    source: String,
    obs_path: &Path,
    nav_path: &Path,
    sp3_path: Option<&Path>,
    assembled: &[RinexSppEpochInputs],
    solved: Vec<sidereon::Result<ReceiverSolution>>,
) -> Result<SolveJson> {
    let mut epochs = Vec::with_capacity(assembled.len());
    let mut errors = Vec::new();
    let mut solved_count = 0usize;
    let mut nsats_total = 0usize;
    let mut metrics_count = 0usize;
    let mut cep_total = 0.0;
    let mut r95_total = 0.0;
    let mut vertical_total = 0.0;

    for (epoch_inputs, result) in assembled.iter().zip(solved) {
        match result {
            Ok(solution) => {
                solved_count += 1;
                nsats_total += solution.used_sats.len();
                let (metrics, metrics_error) = match solution_metrics(&solution) {
                    Ok(metrics) => {
                        metrics_count += 1;
                        cep_total += metrics.cep_m;
                        r95_total += metrics.r95_m;
                        vertical_total += metrics.vertical_95_m;
                        (Some(metrics), None)
                    }
                    Err(error) => (None, Some(error.to_string())),
                };
                epochs.push(SolveEpochJson {
                    epoch_index: epoch_inputs.epoch_index,
                    time: format_epoch(epoch_inputs.epoch),
                    solved: true,
                    error: None,
                    metrics_error,
                    lat_deg: solution.geodetic.map(|geo| rad_to_deg(geo.lat_rad)),
                    lon_deg: solution.geodetic.map(|geo| rad_to_deg(geo.lon_rad)),
                    height_m: solution.geodetic.map(|geo| geo.height_m),
                    ecef_m: Some(solution.position.as_array()),
                    nsats: solution.used_sats.len(),
                    satellites: solution.used_sats.iter().map(ToString::to_string).collect(),
                    systems: solution
                        .metadata
                        .systems
                        .iter()
                        .map(|system| system.to_string())
                        .collect(),
                    metrics,
                });
            }
            Err(error) => {
                let message = error.to_string();
                errors.push(SolveErrorJson {
                    epoch_index: epoch_inputs.epoch_index,
                    time: format_epoch(epoch_inputs.epoch),
                    message: message.clone(),
                });
                epochs.push(SolveEpochJson {
                    epoch_index: epoch_inputs.epoch_index,
                    time: format_epoch(epoch_inputs.epoch),
                    solved: false,
                    error: Some(message),
                    metrics_error: None,
                    lat_deg: None,
                    lon_deg: None,
                    height_m: None,
                    ecef_m: None,
                    nsats: 0,
                    satellites: Vec::new(),
                    systems: Vec::new(),
                    metrics: None,
                });
            }
        }
    }

    let summary = SolveSummaryJson {
        assembled_epochs: assembled.len(),
        solved_count,
        failed_count: errors.len(),
        mean_nsats: mean(nsats_total as f64, solved_count),
        mean_cep_m: mean(cep_total, metrics_count),
        mean_r95_m: mean(r95_total, metrics_count),
        mean_vertical_95_m: mean(vertical_total, metrics_count),
    };

    Ok(SolveJson {
        source,
        obs: obs_path.display().to_string(),
        nav: nav_path.display().to_string(),
        sp3: sp3_path.map(|path| path.display().to_string()),
        epochs,
        summary,
        errors,
    })
}

fn solution_metrics(solution: &ReceiverSolution) -> Result<SolveMetricsJson> {
    let metrics = metrics_from_position_covariance(&solution.position_covariance)
        .map_err(|err| anyhow!("compute position error metrics: {err:?}"))?;
    let vertical_95_m = vertical_radius_at(solution.position_covariance.enu_m2[2][2], 0.95)
        .map_err(|err| anyhow!("compute vertical 95 bound: {err:?}"))?;
    Ok(SolveMetricsJson {
        cep_m: metrics.cep_m.radius_m,
        r95_m: metrics.r95_m.radius_m,
        r99_m: metrics.r99_m.radius_m,
        vertical_50_m: metrics.vep_m,
        vertical_95_m,
        sigma_e_m: metrics.sigma_e_m,
        sigma_n_m: metrics.sigma_n_m,
        sigma_u_m: metrics.sigma_u_m,
    })
}

fn print_solve_human(report: &SolveJson) {
    println!("source: {}", report.source);
    println!("obs: {}", report.obs);
    println!("nav: {}", report.nav);
    if let Some(sp3) = &report.sp3 {
        println!("sp3: {sp3}");
    }
    println!(
        "{:<20} {:>11} {:>12} {:>9} {:>5} {:>9} {:>9} {:>9}",
        "time", "lat_deg", "lon_deg", "height_m", "nsat", "CEP_m", "R95_m", "V95_m"
    );
    for epoch in &report.epochs {
        if let Some(metrics) = &epoch.metrics {
            println!(
                "{:<20} {:>11.6} {:>12.6} {:>9.2} {:>5} {:>9.3} {:>9.3} {:>9.3}",
                epoch.time,
                epoch.lat_deg.unwrap_or(f64::NAN),
                epoch.lon_deg.unwrap_or(f64::NAN),
                epoch.height_m.unwrap_or(f64::NAN),
                epoch.nsats,
                metrics.cep_m,
                metrics.r95_m,
                metrics.vertical_95_m
            );
        } else if epoch.solved {
            println!(
                "{:<20} {:>11.6} {:>12.6} {:>9.2} {:>5} {:>9} {:>9} {:>9}",
                epoch.time,
                epoch.lat_deg.unwrap_or(f64::NAN),
                epoch.lon_deg.unwrap_or(f64::NAN),
                epoch.height_m.unwrap_or(f64::NAN),
                epoch.nsats,
                "ERR",
                "ERR",
                "ERR"
            );
        } else {
            println!(
                "{:<20} {:>11} {:>12} {:>9} {:>5} {:>9} {:>9} {:>9}",
                epoch.time, "ERR", "ERR", "ERR", 0, "ERR", "ERR", "ERR"
            );
        }
    }
    println!();
    println!("summary:");
    println!("  assembled epochs: {}", report.summary.assembled_epochs);
    println!("  solved epochs: {}", report.summary.solved_count);
    println!("  failed epochs: {}", report.summary.failed_count);
    if let Some(mean_nsats) = report.summary.mean_nsats {
        println!("  mean nsats: {mean_nsats:.1}");
    }
    if let Some(mean_cep) = report.summary.mean_cep_m {
        println!("  mean CEP: {mean_cep:.3} m");
    }
    if let Some(mean_r95) = report.summary.mean_r95_m {
        println!("  mean R95: {mean_r95:.3} m");
    }
    if let Some(mean_vertical) = report.summary.mean_vertical_95_m {
        println!("  mean vertical 95: {mean_vertical:.3} m");
    }
    if !report.errors.is_empty() {
        println!("errors:");
        for error in &report.errors {
            println!(
                "  epoch {} {}: {}",
                error.epoch_index, error.time, error.message
            );
        }
    }
    let metrics_errors: Vec<_> = report
        .epochs
        .iter()
        .filter_map(|epoch| {
            epoch
                .metrics_error
                .as_ref()
                .map(|error| (epoch.epoch_index, epoch.time.as_str(), error))
        })
        .collect();
    if !metrics_errors.is_empty() {
        println!("metric errors:");
        for (epoch_index, time, error) in metrics_errors {
            println!("  epoch {epoch_index} {time}: {error}");
        }
    }
}

fn qc_command(obs_path: &Path, json: bool) -> Result<()> {
    let report = qc_log_report(obs_path)?;
    if json {
        print_json(&report)?;
    } else {
        print_qc_human(&report);
    }

    if let Some(error) = &report.parse_error {
        bail!("RINEX OBS parse failed: {error}");
    }
    Ok(())
}

pub(crate) fn qc_log_report(obs_path: &Path) -> Result<QcJson> {
    let text = std::fs::read_to_string(obs_path)
        .with_context(|| format!("read OBS {}", obs_path.display()))?;
    let lint = sidereon::lint_rinex_obs(&text);
    let parsed = parse_rinex_obs(&text);
    let (qc, parse_error) = match parsed {
        Ok(obs) => (Some(observation_qc(&obs)), None),
        Err(error) => (None, Some(error.to_string())),
    };

    Ok(QcJson {
        obs: obs_path.display().to_string(),
        lint: lint_json(&lint),
        qc,
        parse_error,
    })
}

fn print_qc_human(report: &QcJson) {
    println!("obs: {}", report.obs);
    println!(
        "lint: fatal={} error={} warning={} info={} decoded_crinex={}",
        report.lint.counts.fatal,
        report.lint.counts.error,
        report.lint.counts.warning,
        report.lint.counts.info,
        report.lint.decoded_from_crinex
    );
    if report.lint.findings.is_empty() {
        println!("findings: none");
    } else {
        println!(
            "{:<8} {:<8} {:<12} {:<10} ref",
            "severity", "code", "satellite", "epoch"
        );
        for finding in &report.lint.findings {
            println!(
                "{:<8} {:<8} {:<12} {:<10} {}",
                finding.severity,
                finding.code,
                finding.at.satellite.as_deref().unwrap_or("-"),
                finding
                    .at
                    .epoch_index
                    .map(|idx| idx.to_string())
                    .unwrap_or_else(|| "-".to_string()),
                finding.spec_ref
            );
        }
    }
    if let Some(qc) = &report.qc {
        println!();
        print!("{}", render_obs_qc_text(qc));
    }
    if let Some(error) = &report.parse_error {
        println!("parse error: {error}");
    }
}

fn metrics_command(
    enu_cov: Option<[[f64; 3]; 3]>,
    json_file: Option<&Path>,
    probability: f64,
    json: bool,
) -> Result<()> {
    let covariance = if let Some(covariance) = enu_cov {
        covariance
    } else if let Some(path) = json_file {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("read JSON covariance {}", path.display()))?;
        parse_covariance_json(&text)?
    } else {
        bail!("missing covariance input");
    };
    let metrics = metrics_from_enu_covariance_m2(covariance)
        .map_err(|err| anyhow!("compute covariance metrics: {err:?}"))?;
    let horizontal = horizontal_radius_at(covariance, probability)
        .map_err(|err| anyhow!("compute horizontal radius: {err:?}"))?;
    let spherical = spherical_radius_at(covariance, probability)
        .map_err(|err| anyhow!("compute spherical radius: {err:?}"))?;
    let vertical = vertical_radius_at(covariance[2][2], probability)
        .map_err(|err| anyhow!("compute vertical radius: {err:?}"))?;

    let report = MetricsJson::from_parts(
        covariance,
        probability,
        &metrics,
        horizontal,
        vertical,
        spherical,
    );
    if json {
        print_json(&report)?;
    } else {
        print_metrics_human(
            covariance,
            probability,
            &metrics,
            horizontal,
            vertical,
            spherical,
        );
    }
    Ok(())
}

fn print_metrics_human(
    covariance: [[f64; 3]; 3],
    probability: f64,
    metrics: &PositionErrorMetrics,
    horizontal: PercentileRadius,
    vertical: f64,
    spherical: PercentileRadius,
) {
    println!("covariance ENU m^2:");
    for row in covariance {
        println!("  {:>12.6} {:>12.6} {:>12.6}", row[0], row[1], row[2]);
    }
    println!();
    println!("{:<28} {:>14}", "metric", "meters");
    println!("{:<28} {:>14.6}", "sigma east", metrics.sigma_e_m);
    println!("{:<28} {:>14.6}", "sigma north", metrics.sigma_n_m);
    println!("{:<28} {:>14.6}", "sigma up", metrics.sigma_u_m);
    println!(
        "{:<28} {:>14.6}",
        "ellipse semi-major", metrics.ellipse.semi_major_m
    );
    println!(
        "{:<28} {:>14.6}",
        "ellipse semi-minor", metrics.ellipse.semi_minor_m
    );
    println!(
        "{:<28} {:>14.6}",
        "ellipse orientation deg",
        rad_to_deg(metrics.ellipse.orientation_rad)
    );
    println!("{:<28} {:>14.6}", "CEP", metrics.cep_m.radius_m);
    println!("{:<28} {:>14.6}", "R95", metrics.r95_m.radius_m);
    println!("{:<28} {:>14.6}", "R99", metrics.r99_m.radius_m);
    println!("{:<28} {:>14.6}", "DRMS", metrics.drms_m);
    println!("{:<28} {:>14.6}", "2DRMS", metrics.two_drms_m);
    println!("{:<28} {:>14.6}", "VEP", metrics.vep_m);
    println!("{:<28} {:>14.6}", "SEP", metrics.sep_m.radius_m);
    println!("{:<28} {:>14.6}", "MRSE", metrics.mrse_m);
    // The shortest text that reads back as the requested probability, so a
    // label such as 0.0001 or 0.9999 is not rounded to 0.000 or 1.000.
    println!(
        "{:<28} {:>14.6}",
        format!("H({probability})"),
        horizontal.radius_m
    );
    println!("{:<28} {:>14.6}", format!("V({probability})"), vertical);
    println!(
        "{:<28} {:>14.6}",
        format!("S({probability})"),
        spherical.radius_m
    );
}

/// A file format recognized from its own identifying text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DetectedFormat {
    /// `RINEX VERSION / TYPE` header with file type `O`.
    RinexObs,
    /// `CRINEX VERS   / TYPE` header (Hatanaka-compressed observations).
    Crinex,
    /// `RINEX VERSION / TYPE` header with a navigation file type.
    RinexNav,
    /// `RINEX VERSION / TYPE` header with a file type inspect does not read.
    RinexOther(char),
    /// `ANTEX VERSION / SYST` header.
    Antex,
    /// SP3 first line: `#` followed by the lower-case version letter.
    Sp3,
    /// A `1 ` line followed by a `2 ` line.
    Tle,
}

impl DetectedFormat {
    pub(crate) fn label(self) -> String {
        match self {
            DetectedFormat::RinexObs => "RINEX OBS".to_string(),
            DetectedFormat::Crinex => "CRINEX".to_string(),
            DetectedFormat::RinexNav => "RINEX NAV".to_string(),
            DetectedFormat::RinexOther(kind) => format!("RINEX file type {kind:?}"),
            DetectedFormat::Antex => "ANTEX".to_string(),
            DetectedFormat::Sp3 => "SP3".to_string(),
            DetectedFormat::Tle => "TLE".to_string(),
        }
    }
}

/// Recognize a format from the text that identifies it: the header label in
/// columns 61-80 of the first line for RINEX, CRINEX and ANTEX, the `#`
/// version line for SP3, and a line 1 / line 2 pair for TLE. The parser for
/// that format then decides whether the file is well formed, so a malformed
/// file is reported with its own parse error rather than tried against other
/// formats.
pub(crate) fn detect_format(text: &str) -> Option<DetectedFormat> {
    let first = text.lines().find(|line| !line.trim().is_empty())?;
    let label = first.get(60..).unwrap_or("").trim_end();
    if label.starts_with("CRINEX VERS") {
        return Some(DetectedFormat::Crinex);
    }
    if label.starts_with("RINEX VERSION / TYPE") {
        let kind = first.chars().nth(20).unwrap_or(' ');
        return Some(match kind {
            'O' => DetectedFormat::RinexObs,
            // N: GPS or mixed (version 3/4), G: GLONASS, H: SBAS, L: Galileo
            // (version 2 navigation file types).
            'N' | 'G' | 'H' | 'L' => DetectedFormat::RinexNav,
            other => DetectedFormat::RinexOther(other),
        });
    }
    if label.starts_with("ANTEX VERSION / SYST") {
        return Some(DetectedFormat::Antex);
    }
    let bytes = first.as_bytes();
    if bytes.first() == Some(&b'#') && bytes.get(1).is_some_and(u8::is_ascii_lowercase) {
        return Some(DetectedFormat::Sp3);
    }
    if has_tle_pair(text) {
        return Some(DetectedFormat::Tle);
    }
    None
}

fn has_tle_pair(text: &str) -> bool {
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    lines
        .windows(2)
        .any(|pair| pair[0].starts_with("1 ") && pair[1].starts_with("2 "))
}

/// Check `--window FROM THROUGH` before the file is read.
fn inspect_window(endpoints: &[f64]) -> Result<EpochWindow> {
    let [from_j2000_s, through_j2000_s] = endpoints else {
        return Err(usage_error("--window requires exactly FROM THROUGH"));
    };
    EpochWindow::new(*from_j2000_s, *through_j2000_s)
        .map_err(|error| usage_error(format!("--window: {error}")))
}

fn inspect_command(path: &Path, window: Option<&[f64]>) -> Result<()> {
    let window = window.map(inspect_window).transpose()?;
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let Ok(text) = std::str::from_utf8(&bytes) else {
        bail!(
            "unrecognized file type: {} is not UTF-8 text",
            path.display()
        );
    };
    let Some(format) = detect_format(text) else {
        bail!("unrecognized file type: {}", path.display());
    };
    let parse_context = || format!("parse {} {}", format.label(), path.display());

    if let Some(window) = window {
        if format != DetectedFormat::Sp3 {
            return Err(usage_error(format!(
                "--window is available only for SP3 products; {} is {}",
                path.display(),
                format.label()
            )));
        }
        let sp3 = load_sp3(&bytes).with_context(parse_context)?;
        print_inspect(InspectReport::sp3(path, &sp3));
        print_window_continuity(&sp3, window)?;
        return Ok(());
    }

    match format {
        DetectedFormat::RinexObs => {
            let obs = parse_rinex_obs(text).with_context(parse_context)?;
            print_inspect(InspectReport::obs(path, &obs, "RINEX OBS"));
        }
        DetectedFormat::Crinex => {
            let decoded = decode_crinex(text).with_context(parse_context)?;
            let obs = parse_rinex_obs(&decoded).with_context(parse_context)?;
            print_inspect(InspectReport::obs(path, &obs, "RINEX OBS (CRINEX)"));
        }
        DetectedFormat::RinexNav => {
            let nav = parse_rinex_nav(text).with_context(parse_context)?;
            print_inspect(InspectReport::nav(path, &nav));
        }
        DetectedFormat::RinexOther(kind) => {
            bail!(
                "unsupported file type: {} is RINEX file type {kind:?}, which inspect does not read",
                path.display()
            );
        }
        DetectedFormat::Antex => {
            let antex = parse_antex(text).with_context(parse_context)?;
            print_inspect(InspectReport::antex(path, &antex));
        }
        DetectedFormat::Sp3 => {
            let sp3 = load_sp3(&bytes).with_context(parse_context)?;
            print_inspect(InspectReport::sp3(path, &sp3));
        }
        DetectedFormat::Tle => {
            let file = parse_tle_file_with_policy(text, OpsMode::Improved, TlePolicy::Lenient);
            let report = InspectReport::tle(path, &file);
            let rejected = tle_rejection_lines(&file);
            if file.satellites.is_empty() {
                bail!(
                    "{}: no element set parsed\n{}",
                    parse_context(),
                    rejected.join("\n")
                );
            }
            print_inspect(report);
            for line in rejected {
                println!("{line}");
            }
        }
    }
    Ok(())
}

pub(crate) fn tle_rejection_lines(file: &TleFile) -> Vec<String> {
    let mut lines = Vec::new();
    for satellite in &file.satellites {
        for warning in &satellite.checksum_warnings {
            lines.push(format!(
                "checksum_warning: record at line {}: {warning}",
                satellite.line_number
            ));
        }
    }
    for rejected in &file.rejected {
        let name = if rejected.name.is_empty() {
            String::new()
        } else {
            format!(" ({})", rejected.name)
        };
        lines.push(format!(
            "rejected: line {}{name}: {}",
            rejected.line_number, rejected.issue
        ));
    }
    lines
}

fn print_window_continuity(sp3: &Sp3, window: EpochWindow) -> Result<()> {
    let assessment = assess_continuity(
        &sp3.precise_ephemeris_samples(),
        &ContinuityOptions::for_orbit_class(OrbitClass::MeoGnss),
    )?;
    let stencil = StencilExtent::for_sp3(sp3)?;
    let verdict = assessment.verdict_for_window(window, stencil);
    let report = &assessment.report;
    println!(
        "continuity: {} (defects={}, pairs_checked={}, residuals_checked={}, residuals_skipped={})",
        if report.attested() {
            "attested"
        } else if report.defects.is_empty() {
            "not_judged"
        } else {
            "defects"
        },
        report.defects.len(),
        report.pairs_checked,
        report.residuals_checked,
        report.residuals_skipped,
    );
    println!(
        "window_continuity: {} (influencing_defects={}, influencing_not_judged={}, stencil_before_s={}, stencil_after_s={})",
        if verdict.accepted() {
            "accept"
        } else {
            "refuse"
        },
        verdict.influencing_defects.len(),
        assessment.untested_influencing(window, stencil).len(),
        stencil.before_s(),
        stencil.after_s(),
    );
    Ok(())
}

fn print_inspect(report: InspectReport) {
    println!("path: {}", report.path);
    println!("type: {}", report.file_type);
    if let Some(span) = report.span {
        println!("span: {span}");
    }
    for (key, value) in report.counts {
        println!("{key}: {value}");
    }
    if !report.systems.is_empty() {
        println!("systems: {}", report.systems.join(","));
    }
    if !report.satellites.is_empty() {
        println!("satellites: {}", compact_list(&report.satellites, 32));
    }
}

#[derive(Debug)]
struct InspectReport {
    path: String,
    file_type: &'static str,
    span: Option<String>,
    counts: Vec<(&'static str, String)>,
    systems: Vec<String>,
    satellites: Vec<String>,
}

impl InspectReport {
    fn obs(path: &Path, obs: &ObservationFile, file_type: &'static str) -> Self {
        let mut satellites = BTreeSet::new();
        let mut systems = BTreeSet::new();
        for epoch in obs.epochs() {
            for sat in epoch.sats.keys() {
                satellites.insert(sat.to_string());
                systems.insert(sat.system.to_string());
            }
        }
        let observation_epochs = obs.epochs().iter().filter(|epoch| epoch.flag <= 1).count();
        let event_records = obs.epochs().iter().filter(|epoch| epoch.flag > 1).count();
        Self {
            path: path.display().to_string(),
            file_type,
            span: obs_span(obs),
            counts: vec![
                ("version", format!("{:.2}", obs.header().version)),
                ("epochs", obs.epochs().len().to_string()),
                ("observation_epochs", observation_epochs.to_string()),
                ("event_records", event_records.to_string()),
                ("skipped_records", obs.skipped_records.to_string()),
                ("satellite_count", satellites.len().to_string()),
            ],
            systems: systems.into_iter().collect(),
            satellites: satellites.into_iter().collect(),
        }
    }

    fn nav(path: &Path, nav: &BroadcastEphemeris) -> Self {
        let summary = NavSummary::new(nav);
        Self {
            path: path.display().to_string(),
            file_type: "RINEX NAV",
            span: summary.span(),
            counts: vec![
                ("records", summary.records.to_string()),
                ("glonass_records", summary.glonass_records.to_string()),
                ("sbas_records", summary.sbas_records.to_string()),
                ("satellite_count", summary.satellites.len().to_string()),
                ("skipped_records", summary.skipped_records.to_string()),
                ("departures", summary.departures.to_string()),
            ],
            systems: summary.systems,
            satellites: summary.satellites,
        }
    }

    fn sp3(path: &Path, sp3: &Sp3) -> Self {
        let sats: Vec<_> = sp3.satellites().iter().map(ToString::to_string).collect();
        let systems = sp3
            .satellites()
            .iter()
            .map(|sat| sat.system.to_string())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let epochs = sp3.epochs_j2000_seconds();
        Self {
            path: path.display().to_string(),
            file_type: "SP3",
            span: span_from_numbers(epochs.first().copied(), epochs.last().copied(), "j2000_s"),
            counts: vec![
                ("epochs", sp3.epoch_count().to_string()),
                ("satellite_count", sp3.satellites().len().to_string()),
                ("skipped_records", sp3.skipped_records.to_string()),
                ("coordinate_system", sp3.header.coordinate_system.clone()),
                ("agency", sp3.header.agency.clone()),
                ("time_system", format!("{:?}", sp3.header.time_system)),
            ],
            systems,
            satellites: sats,
        }
    }

    fn antex(path: &Path, antex: &sidereon::antex::Antex) -> Self {
        let mut receiver_count = 0usize;
        let mut satellite_count = 0usize;
        let mut ids = Vec::new();
        for antenna in antex.antennas.values() {
            ids.push(antenna.id.clone());
            match antenna.kind {
                AntennaKind::Receiver => receiver_count += 1,
                AntennaKind::Satellite => satellite_count += 1,
            }
        }
        Self {
            path: path.display().to_string(),
            file_type: "ANTEX",
            span: None,
            counts: vec![
                ("antennas", antex.antennas.len().to_string()),
                ("receiver_antennas", receiver_count.to_string()),
                ("satellite_antennas", satellite_count.to_string()),
                ("skipped_records", antex.skipped_records().to_string()),
            ],
            systems: Vec::new(),
            satellites: ids,
        }
    }

    fn tle(path: &Path, file: &TleFile) -> Self {
        let checksum_warnings: usize = file
            .satellites
            .iter()
            .map(|satellite| satellite.checksum_warnings.len())
            .sum();
        Self {
            path: path.display().to_string(),
            file_type: "TLE",
            span: None,
            counts: vec![
                ("tle_pairs", file.satellites.len().to_string()),
                ("checksum_warnings", checksum_warnings.to_string()),
                ("rejected_records", file.rejected.len().to_string()),
            ],
            systems: Vec::new(),
            satellites: file
                .satellites
                .iter()
                .map(|satellite| {
                    satellite
                        .satellite
                        .line1()
                        .get(2..7)
                        .unwrap_or("")
                        .trim()
                        .to_string()
                })
                .collect(),
        }
    }
}

#[derive(Serialize)]
struct SolveJson {
    source: String,
    obs: String,
    nav: String,
    sp3: Option<String>,
    epochs: Vec<SolveEpochJson>,
    summary: SolveSummaryJson,
    errors: Vec<SolveErrorJson>,
}

#[derive(Serialize)]
struct SolveEpochJson {
    epoch_index: usize,
    time: String,
    solved: bool,
    error: Option<String>,
    metrics_error: Option<String>,
    lat_deg: Option<f64>,
    lon_deg: Option<f64>,
    height_m: Option<f64>,
    ecef_m: Option<[f64; 3]>,
    nsats: usize,
    satellites: Vec<String>,
    systems: Vec<String>,
    metrics: Option<SolveMetricsJson>,
}

#[derive(Serialize)]
struct SolveMetricsJson {
    cep_m: f64,
    r95_m: f64,
    r99_m: f64,
    vertical_50_m: f64,
    vertical_95_m: f64,
    sigma_e_m: f64,
    sigma_n_m: f64,
    sigma_u_m: f64,
}

#[derive(Serialize)]
struct SolveSummaryJson {
    assembled_epochs: usize,
    solved_count: usize,
    failed_count: usize,
    mean_nsats: Option<f64>,
    mean_cep_m: Option<f64>,
    mean_r95_m: Option<f64>,
    mean_vertical_95_m: Option<f64>,
}

#[derive(Serialize)]
struct SolveErrorJson {
    epoch_index: usize,
    time: String,
    message: String,
}

#[derive(Serialize)]
struct MetricsJson {
    enu_covariance_m2: [[f64; 3]; 3],
    probability: f64,
    sigma_e_m: f64,
    sigma_n_m: f64,
    sigma_u_m: f64,
    ellipse_semi_major_m: f64,
    ellipse_semi_minor_m: f64,
    ellipse_orientation_deg: f64,
    cep_m: f64,
    r95_m: f64,
    r99_m: f64,
    drms_m: f64,
    two_drms_m: f64,
    vep_m: f64,
    sep_m: f64,
    mrse_m: f64,
    horizontal_radius_m: f64,
    vertical_radius_m: f64,
    spherical_radius_m: f64,
}

impl MetricsJson {
    fn from_parts(
        enu_covariance_m2: [[f64; 3]; 3],
        probability: f64,
        metrics: &PositionErrorMetrics,
        horizontal: PercentileRadius,
        vertical: f64,
        spherical: PercentileRadius,
    ) -> Self {
        Self {
            enu_covariance_m2,
            probability,
            sigma_e_m: metrics.sigma_e_m,
            sigma_n_m: metrics.sigma_n_m,
            sigma_u_m: metrics.sigma_u_m,
            ellipse_semi_major_m: metrics.ellipse.semi_major_m,
            ellipse_semi_minor_m: metrics.ellipse.semi_minor_m,
            ellipse_orientation_deg: rad_to_deg(metrics.ellipse.orientation_rad),
            cep_m: metrics.cep_m.radius_m,
            r95_m: metrics.r95_m.radius_m,
            r99_m: metrics.r99_m.radius_m,
            drms_m: metrics.drms_m,
            two_drms_m: metrics.two_drms_m,
            vep_m: metrics.vep_m,
            sep_m: metrics.sep_m.radius_m,
            mrse_m: metrics.mrse_m,
            horizontal_radius_m: horizontal.radius_m,
            vertical_radius_m: vertical,
            spherical_radius_m: spherical.radius_m,
        }
    }
}

#[derive(Serialize)]
struct QcJson {
    obs: String,
    lint: LintJson,
    qc: Option<sidereon::qc_obs::ObservationQcReport>,
    parse_error: Option<String>,
}

#[derive(Serialize)]
struct LintJson {
    decoded_from_crinex: bool,
    clean: bool,
    counts: SeverityCountsJson,
    findings: Vec<FindingJson>,
}

#[derive(Serialize)]
struct SeverityCountsJson {
    fatal: usize,
    error: usize,
    warning: usize,
    info: usize,
}

#[derive(Serialize)]
struct FindingJson {
    code: String,
    severity: String,
    spec_ref: String,
    at: FindingRefJson,
}

#[derive(Serialize)]
struct FindingRefJson {
    epoch_index: Option<usize>,
    satellite: Option<String>,
    field: Option<String>,
}

fn lint_json(report: &LintReport) -> LintJson {
    LintJson {
        decoded_from_crinex: report.decoded_from_crinex,
        clean: report.is_clean(),
        counts: SeverityCountsJson {
            fatal: report.count(Severity::Fatal),
            error: report.count(Severity::Error),
            warning: report.count(Severity::Warning),
            info: report.count(Severity::Info),
        },
        findings: report
            .findings
            .iter()
            .map(|finding| FindingJson {
                code: finding.code().to_string(),
                severity: severity_label(finding.severity()).to_string(),
                spec_ref: finding.spec_ref().to_string(),
                at: finding_ref_json(finding.at()),
            })
            .collect(),
    }
}

fn finding_ref_json(at: &FindingRef) -> FindingRefJson {
    FindingRefJson {
        epoch_index: at.epoch_index,
        satellite: at.satellite.clone(),
        field: at.field.map(str::to_string),
    }
}

fn severity_label(severity: Severity) -> &'static str {
    match severity {
        Severity::Fatal => "fatal",
        Severity::Error => "error",
        Severity::Warning => "warning",
        Severity::Info => "info",
    }
}

/// Parse `--enu-cov`. A value that is not nine numbers is a usage error; the
/// covariance itself is checked when the metrics are computed.
fn parse_enu_cov(text: &str) -> Result<[[f64; 3]; 3], String> {
    text.split(',')
        .map(|part| {
            part.trim()
                .parse::<f64>()
                .with_context(|| format!("parse covariance value {part:?}"))
        })
        .collect::<Result<Vec<_>>>()
        .and_then(|values| covariance_from_flat(&values))
        .map_err(|error| format!("{error:#}"))
}

fn parse_covariance_json(text: &str) -> Result<[[f64; 3]; 3]> {
    let value: Value = serde_json::from_str(text).context("parse covariance JSON")?;
    let covariance_value = if let Some(value) = value.get("enu_covariance_m2") {
        value
    } else if let Some(value) = value.get("covariance_enu_m2") {
        value
    } else {
        &value
    };
    covariance_from_value(covariance_value)
}

fn covariance_from_value(value: &Value) -> Result<[[f64; 3]; 3]> {
    if let Some(rows) = value.as_array() {
        if rows.len() == 9 && rows.iter().all(Value::is_number) {
            let flat = rows
                .iter()
                .map(|value| value.as_f64().context("covariance entries must be numbers"))
                .collect::<Result<Vec<_>>>()?;
            return covariance_from_flat(&flat);
        }
        if rows.len() == 3 && rows.iter().all(Value::is_array) {
            let mut covariance = [[0.0; 3]; 3];
            for (row_index, row) in rows.iter().enumerate() {
                let row = row.as_array().context("covariance row must be an array")?;
                if row.len() != 3 {
                    bail!("covariance rows must have exactly three entries");
                }
                for (col_index, value) in row.iter().enumerate() {
                    covariance[row_index][col_index] = value
                        .as_f64()
                        .context("covariance entries must be numbers")?;
                }
            }
            return Ok(covariance);
        }
    }
    bail!("covariance JSON must be a flat 9-array, 3x3 array, or object with enu_covariance_m2")
}

fn covariance_from_flat(values: &[f64]) -> Result<[[f64; 3]; 3]> {
    if values.len() != 9 {
        bail!("ENU covariance requires exactly nine numbers");
    }
    Ok([
        [values[0], values[1], values[2]],
        [values[3], values[4], values[5]],
        [values[6], values[7], values[8]],
    ])
}

fn obs_span(obs: &ObservationFile) -> Option<String> {
    let first = obs
        .header()
        .time_of_first_obs
        .map(|(epoch, _)| format_epoch(epoch))
        .or_else(|| {
            obs.epochs()
                .iter()
                .find_map(|epoch| epoch.epoch)
                .map(format_epoch)
        })?;
    let last = obs
        .header()
        .time_of_last_obs
        .map(|(epoch, _)| format_epoch(epoch))
        .or_else(|| {
            obs.epochs()
                .iter()
                .rev()
                .find_map(|epoch| epoch.epoch)
                .map(format_epoch)
        })?;
    Some(format!("{first} to {last}"))
}

fn span_from_numbers(first: Option<f64>, last: Option<f64>, unit: &str) -> Option<String> {
    Some(format!("{:.3} to {:.3} {unit}", first?, last?))
}

fn compact_list(items: &[String], limit: usize) -> String {
    if items.len() <= limit {
        return items.join(",");
    }
    let mut out = items[..limit].join(",");
    let _ = write!(&mut out, ",...(+{})", items.len() - limit);
    out
}

/// Fewest fraction digits a civil second is printed with.
const CIVIL_SECOND_MIN_FRACTION_DIGITS: usize = 3;

/// A civil epoch as `YYYY-MM-DDTHH:MM:SS.sss`, in the epoch's own time scale.
fn format_epoch(epoch: sidereon::rinex::observations::ObsEpochTime) -> String {
    format_epoch_with_second(epoch, format_civil_second(epoch.second))
}

fn format_epoch_with_second(
    epoch: sidereon::rinex::observations::ObsEpochTime,
    second: impl std::fmt::Display,
) -> String {
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{second}",
        epoch.year, epoch.month, epoch.day, epoch.hour, epoch.minute
    )
}

/// The second of a civil epoch with two integer digits and at least three
/// fraction digits, and as many more as it takes for the text to read back as
/// the same binary64.
///
/// A fixed three digits would give 1.0001 s and 1.0002 s the same label and
/// print 59.9999 s as `60.000` inside an ordinary minute. The second is
/// printed as it was given, so a `:60` leap-second label stays one and no other
/// second becomes one.
fn format_civil_second(second: f64) -> String {
    if !second.is_finite() {
        return second.to_string();
    }
    // Every finite binary64 has a terminating decimal expansion, which reads
    // back exactly, so the digits stop growing by the time they reach it.
    let mut digits = CIVIL_SECOND_MIN_FRACTION_DIGITS;
    loop {
        let text = format!("{second:0width$.digits$}", width = digits + 3);
        if text
            .parse::<f64>()
            .is_ok_and(|parsed| parsed.to_bits() == second.to_bits())
        {
            return text;
        }
        digits += 1;
    }
}

fn mean(total: f64, count: usize) -> Option<f64> {
    (count > 0).then_some(total / count as f64)
}

fn print_json<T: Serialize>(value: &T) -> Result<()> {
    serde_json::to_writer_pretty(std::io::stdout(), value).context("write JSON")?;
    println!();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::error::ErrorKind;
    use sidereon::rinex::observations::ObsEpochTime;

    #[test]
    fn civil_seconds_read_back_as_the_same_binary64() {
        for (second, text) in [
            (0.0, "00.000"),
            (0.5, "00.500"),
            (30.0, "30.000"),
            (59.999, "59.999"),
            (1.0001, "01.0001"),
            (1.0002, "01.0002"),
            (59.9999, "59.9999"),
            (59.9999999, "59.9999999"),
            (60.1251, "60.1251"),
            (1.0e-7, "00.0000001"),
        ] {
            assert_eq!(format_civil_second(second), text);
            assert_eq!(text.parse::<f64>().unwrap().to_bits(), second.to_bits());
        }
        // Seconds no decimal label could have come from still read back.
        for second in [
            f64::from_bits(1),
            f64::MIN_POSITIVE,
            1.0_f64.next_up(),
            60.0_f64.next_down(),
        ] {
            let text = format_civil_second(second);
            assert_eq!(text.parse::<f64>().unwrap().to_bits(), second.to_bits());
            assert_eq!(text.split_once('.').unwrap().0.len(), 2, "{text}");
        }
    }

    #[test]
    fn epoch_labels_keep_their_minute() {
        let epoch = |minute: u8, second: f64| ObsEpochTime {
            year: 2020,
            month: 6,
            day: 25,
            hour: 0,
            minute,
            second,
        };
        assert_eq!(format_epoch(epoch(0, 0.0)), "2020-06-25T00:00:00.000");
        assert_eq!(format_epoch(epoch(0, 30.0)), "2020-06-25T00:00:30.000");
        assert_eq!(format_epoch(epoch(0, 1.0001)), "2020-06-25T00:00:01.0001");
        assert_eq!(format_epoch(epoch(0, 1.0002)), "2020-06-25T00:00:01.0002");
        assert_eq!(format_epoch(epoch(59, 59.9999)), "2020-06-25T00:59:59.9999");
    }

    /// Parses a live NTRIP `tui` command line ending in `gga_args` and returns
    /// the two GGA coordinates as parsed.
    fn parse_gga(gga_args: &[&str]) -> std::result::Result<(Option<f64>, Option<f64>), ErrorKind> {
        let mut argv = vec![
            "sidereon",
            "tui",
            "--ntrip",
            "https://caster.example.com/",
            "--mount",
            "/example",
            "--nav",
            "data/brdc.rnx",
        ];
        argv.extend_from_slice(gga_args);
        match Cli::try_parse_from(argv) {
            Ok(Cli {
                command: Command::Tui {
                    gga_lat, gga_lon, ..
                },
            }) => Ok((gga_lat, gga_lon)),
            Ok(_) => panic!("parsed a command other than tui"),
            Err(error) => Err(error.kind()),
        }
    }

    #[test]
    fn documented_gga_spelling_parses_to_the_given_pair() {
        let (lat, lon) =
            parse_gga(&["--gga-lat", "37.4220", "--gga-lon", "-122.0838"]).expect("parse");
        let fixed = fixed_gga_position(lat, lon)
            .expect("pair")
            .expect("fixed position");
        assert_eq!(fixed.lat_deg.to_bits(), 37.4220_f64.to_bits());
        assert_eq!(fixed.lon_deg.to_bits(), (-122.0838_f64).to_bits());

        let (lat, lon) = parse_gga(&["--gga-lat=-33.8568", "--gga-lon=151.2153"]).expect("parse");
        assert_eq!(lat.map(f64::to_bits), Some((-33.8568_f64).to_bits()));
        assert_eq!(lon.map(f64::to_bits), Some(151.2153_f64.to_bits()));

        for (lat_text, lon_text, lat_deg, lon_deg) in [
            ("-90", "-180", -90.0_f64, -180.0_f64),
            ("90", "180", 90.0, 180.0),
            ("-0", "0", -0.0, 0.0),
            ("-.5", "0", -0.5, 0.0),
            ("0", "-.5", 0.0, -0.5),
            ("-.0", "-.5", -0.0, -0.5),
        ] {
            let (lat, lon) =
                parse_gga(&["--gga-lat", lat_text, "--gga-lon", lon_text]).expect("parse");
            assert_eq!(lat.map(f64::to_bits), Some(lat_deg.to_bits()));
            assert_eq!(lon.map(f64::to_bits), Some(lon_deg.to_bits()));
        }
    }

    #[test]
    fn omitted_gga_pair_stays_valid() {
        let (lat, lon) = parse_gga(&[]).expect("parse");
        assert_eq!((lat, lon), (None, None));
        assert!(fixed_gga_position(lat, lon).expect("no pair").is_none());
    }

    #[test]
    fn lone_gga_coordinate_is_refused() {
        assert_eq!(
            parse_gga(&["--gga-lat", "37.4220"]),
            Err(ErrorKind::MissingRequiredArgument)
        );
        assert_eq!(
            parse_gga(&["--gga-lon", "-122.0838"]),
            Err(ErrorKind::MissingRequiredArgument)
        );
        let lat_only = fixed_gga_position(Some(37.4220), None).expect_err("lat without lon");
        assert_eq!(exit_status(&lat_only), 2);
        let lon_only = fixed_gga_position(None, Some(-122.0838)).expect_err("lon without lat");
        assert_eq!(exit_status(&lon_only), 2);
    }

    #[test]
    fn out_of_range_or_non_finite_gga_coordinates_are_refused() {
        for args in [
            ["--gga-lat", "90.0000001", "--gga-lon", "0"],
            ["--gga-lat", "-91", "--gga-lon", "0"],
            ["--gga-lat", "0", "--gga-lon", "180.0000001"],
            ["--gga-lat", "0", "--gga-lon", "-181"],
            ["--gga-lat", "NaN", "--gga-lon", "0"],
            ["--gga-lat", "-nan", "--gga-lon", "0"],
            ["--gga-lat", "0", "--gga-lon", "inf"],
            ["--gga-lat", "-inf", "--gga-lon", "0"],
            ["--gga-lat", "0", "--gga-lon", "-inf"],
            ["--gga-lat", "0", "--gga-lon", "-nan"],
            ["--gga-lat=-inf", "--gga-lon", "0", "--paused"],
            ["--gga-lat", "north", "--gga-lon", "0"],
        ] {
            assert_eq!(
                parse_gga(&args),
                Err(ErrorKind::ValueValidation),
                "{args:?}"
            );
        }
    }

    #[test]
    fn ntrip_mountpoint_validation_accepts_valid_and_refuses_forbidden_bytes() {
        assert_eq!(
            validate_ntrip_mountpoint(Some("/example")).unwrap(),
            "example"
        );
        assert_eq!(
            validate_ntrip_mountpoint(Some("example")).unwrap(),
            "example"
        );
        for empty in [None, Some(""), Some("/")] {
            let error = validate_ntrip_mountpoint(empty).expect_err("empty mount");
            assert_eq!(exit_status(&error), 2);
            assert_eq!(error.to_string(), "--ntrip requires a non-empty --mount");
        }
        for bad in [
            "//",
            "/a/b",
            "a/b",
            "bad mount",
            "bad\tmount",
            "bad\rmount",
            "bad\nmount",
            "bad\0mount",
            "bad\x1fmount",
            "bad\x7fmount",
            "bad?q=1",
        ] {
            let error = validate_ntrip_mountpoint(Some(bad)).expect_err(bad);
            assert_eq!(exit_status(&error), 2, "{bad:?}");
            assert_eq!(
                error.to_string(),
                "--mount must not contain ASCII control bytes, whitespace, '/' or '?'",
                "{bad:?}"
            );
        }
    }

    #[test]
    fn ntrip_active_credential_validation_checks_without_echoing() {
        assert!(validate_active_ntrip_credentials("user", true, "p:a:s:s", true).is_ok());
        assert!(validate_active_ntrip_credentials("a:b", true, "", true).is_ok());
        assert!(validate_active_ntrip_credentials("", true, "bad\npass", true).is_ok());

        for (user, user_from_flag, pass, pass_from_flag, expected) in [
            (
                "secret:user",
                true,
                "secret-pass",
                true,
                "--user must not contain ':'",
            ),
            (
                "secret:user",
                false,
                "secret-pass",
                true,
                "--user (SIDEREON_NTRIP_USER) must not contain ':'",
            ),
            (
                "secret\ruser",
                true,
                "secret-pass",
                true,
                "--user must not contain CR or LF",
            ),
            (
                "secret\nuser",
                false,
                "secret-pass",
                false,
                "--user (SIDEREON_NTRIP_USER) must not contain CR or LF",
            ),
            (
                "secret-user",
                true,
                "secret\rpass",
                true,
                "--pass must not contain CR or LF",
            ),
            (
                "secret-user",
                true,
                "secret\npass",
                false,
                "--pass (SIDEREON_NTRIP_PASSWORD) must not contain CR or LF",
            ),
        ] {
            let error =
                validate_active_ntrip_credentials(user, user_from_flag, pass, pass_from_flag)
                    .expect_err(expected);
            assert_eq!(exit_status(&error), 2);
            let message = error.to_string();
            assert_eq!(message, expected);
            assert!(!message.contains("secret"), "{message}");
        }
    }
}
