use std::error::Error;
use std::io::{ErrorKind, Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::Command;
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use portable_pty::{native_pty_system, Child, CommandBuilder, MasterPty, PtySize};

const PTY_ROWS: u16 = 30;
const PTY_COLS: u16 = 120;
const SCREEN_TIMEOUT: Duration = Duration::from_secs(20);
const EXIT_TIMEOUT: Duration = Duration::from_secs(10);

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

#[test]
fn replay_tui_runs_in_real_pty_and_restores_terminal() -> TestResult {
    let obs = fixture(&["obs", "ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx"]);
    let nav = fixture(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]);
    let mut session = spawn_pty(&[
        "tui",
        "--obs",
        obs.to_str().expect("utf-8 fixture path"),
        "--nav",
        nav.to_str().expect("utf-8 fixture path"),
        "--paused",
    ])?;

    let screen = session.wait_for_screen(SCREEN_TIMEOUT, |screen| {
        screen.contains("Solution") && screen.contains("CEP") && screen.contains("epoch 1/2")
    })?;
    assert!(
        screen.contains("solved"),
        "expected solved first replay frame, screen was:\n{screen}"
    );

    session.send_key(b" ")?;
    session.send_key(b"+")?;
    session.send_key(b"q")?;
    let status = session.wait_for_exit(EXIT_TIMEOUT)?;

    assert!(status.success(), "unexpected exit status: {status:?}");
    let output = session.output_string_lossy();
    assert!(
        output.contains("\u{1b}[?1049l"),
        "missing alternate-screen leave sequence"
    );
    assert!(
        output.contains("\u{1b}[?25h"),
        "missing cursor-show sequence"
    );
    Ok(())
}

#[test]
fn live_tcp_tui_reads_recorded_rtcm_in_real_pty() -> TestResult {
    // The MSM4 RTKLIB encodes from the first two epochs of the ESBC00DNK
    // observation file, with the navigation file of the same day.
    let nav = fixture(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]);
    let rtcm = fixture(&["rtcm", "families", "rtklib_encoded_msm4_esbc00dnk.rtcm3"]);
    let (port, server) = serve_live_rtcm(std::fs::read(&rtcm)?)?;

    let tcp = format!("127.0.0.1:{port}");
    let mut session = spawn_pty(&[
        "tui",
        "--tcp",
        &tcp,
        "--nav",
        nav.to_str().expect("utf-8 fixture path"),
    ])?;

    let screen = session.wait_for_screen(Duration::from_secs(30), |screen| {
        screen.contains("Solution")
            && screen.contains("tcp connected")
            && screen.contains("2020-06-25T00:00:")
            && screen.contains("solved")
            && screen.contains("station 0")
            && screen.contains("observations ")
    })?;
    assert!(
        screen.contains("G") || screen.contains("C"),
        "expected decoded live satellite rows, screen was:\n{screen}"
    );
    assert!(
        live_epoch(&screen).is_some(),
        "expected a live epoch without a total, screen was:\n{screen}"
    );

    session.send_key(b"q")?;
    let status = session.wait_for_exit(EXIT_TIMEOUT)?;
    assert!(status.success(), "unexpected exit status: {status:?}");
    server.join().expect("server thread panicked")?;
    Ok(())
}

/// Started paused on two complete epochs with GPS, GLONASS and BeiDou frames,
/// the monitor shows the first live epoch and waits; each step
/// shows the next, and resuming shows the last. Epochs carry no total.
#[test]
fn paused_live_tcp_tui_steps_through_every_epoch_in_real_pty() -> TestResult {
    let nav = fixture(&["nav", "KMS300DNK_R_20221591000_01H_MN.rnx"]);
    let rtcm = fixture(&["rtcm", "families", "rtk2go_ormalingen_msm5_sequences.rtcm3"]);
    let (port, server) = serve_live_rtcm(std::fs::read(&rtcm)?)?;

    let tcp = format!("127.0.0.1:{port}");
    let mut session = spawn_pty(&[
        "tui",
        "--tcp",
        &tcp,
        "--nav",
        nav.to_str().expect("utf-8 fixture path"),
        "--paused",
    ])?;

    let showing = |number: usize, paused: &'static str| {
        move |screen: &str| {
            live_epoch(screen) == Some(number)
                && screen.contains("station 0")
                && screen.contains(paused)
        }
    };
    session.wait_for_screen(SCREEN_TIMEOUT, showing(1, "paused yes"))?;
    session.send_key(b"\x1b[C")?;
    session.wait_for_screen(SCREEN_TIMEOUT, showing(2, "paused yes"))?;
    session.send_key(b"\x1b[B")?;
    session.wait_for_screen(SCREEN_TIMEOUT, showing(3, "paused yes"))?;
    session.send_key(b" ")?;
    session.wait_for_screen(SCREEN_TIMEOUT, showing(6, "paused no"))?;

    session.send_key(b"q")?;
    let status = session.wait_for_exit(EXIT_TIMEOUT)?;
    assert!(status.success(), "unexpected exit status: {status:?}");
    server.join().expect("server thread panicked")?;
    Ok(())
}

/// Send the capture, then keep the connection open until the monitor quits.
fn serve_live_rtcm(
    bytes: Vec<u8>,
) -> std::io::Result<(u16, thread::JoinHandle<std::io::Result<()>>)> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept()?;
        stream.write_all(&bytes)?;
        let mut sink = [0u8; 256];
        loop {
            match stream.read(&mut sink) {
                Ok(0) => return Ok(()),
                Ok(_) => {}
                Err(error) if error.kind() == ErrorKind::ConnectionReset => return Ok(()),
                Err(error) => return Err(error),
            }
        }
    });
    Ok((port, server))
}

/// The live epoch on screen, when it is shown without a total.
fn live_epoch(screen: &str) -> Option<usize> {
    let rest = &screen[screen.find("epoch ")? + "epoch ".len()..];
    let digits = rest
        .chars()
        .take_while(char::is_ascii_digit)
        .collect::<String>();
    if rest[digits.len()..].starts_with('/') {
        return None;
    }
    digits.parse().ok()
}

/// Paths that do not exist, so an argument check that ran after opening a
/// file would report the file instead of the usage error.
const ABSENT_OBS: &str = "no-such-directory/site.obs";
const ABSENT_NAV: &str = "no-such-directory/brdc.rnx";

const MISSING_ARGUMENTS: &str = "error: the following required arguments were not provided:";

#[test]
fn tui_usage_errors_exit_2_naming_the_flag_before_opening_inputs() -> TestResult {
    let missing_nav_source =
        format!("{MISSING_ARGUMENTS}\n  <--nav <NAV>|--ntrip-nav <NTRIP_NAV>>");
    let cases: Vec<(Vec<&str>, String)> = vec![
        // Replay without OBS or NAV.
        (
            vec!["tui"],
            format!("{MISSING_ARGUMENTS}\n  --obs <OBS>\n  --nav <NAV>"),
        ),
        (
            vec!["tui", "--nav", ABSENT_NAV, "--paused"],
            format!("{MISSING_ARGUMENTS}\n  --obs <OBS>"),
        ),
        (
            vec!["tui", "--obs", ABSENT_OBS],
            format!("{MISSING_ARGUMENTS}\n  --nav <NAV>"),
        ),
        // Both live sources.
        (
            vec![
                "tui",
                "--ntrip",
                "127.0.0.1:2101",
                "--mount",
                "/example",
                "--tcp",
                "127.0.0.1:2102",
                "--nav",
                ABSENT_NAV,
            ],
            "error: the argument '--ntrip <NTRIP>' cannot be used with '--tcp <TCP>'".to_string(),
        ),
        // Both navigation flags, in live and replay mode.
        (
            vec![
                "tui",
                "--tcp",
                "127.0.0.1:2102",
                "--nav",
                ABSENT_NAV,
                "--ntrip-nav",
                ABSENT_NAV,
            ],
            "error: the argument '--nav <NAV>' cannot be used with '--ntrip-nav <NTRIP_NAV>'"
                .to_string(),
        ),
        (
            vec![
                "tui",
                "--obs",
                ABSENT_OBS,
                "--nav",
                ABSENT_NAV,
                "--ntrip-nav",
                ABSENT_NAV,
            ],
            "error: the argument '--nav <NAV>' cannot be used with '--ntrip-nav <NTRIP_NAV>'"
                .to_string(),
        ),
        // Live mode without a navigation file.
        (
            vec!["tui", "--tcp", "127.0.0.1:2102"],
            missing_nav_source.clone(),
        ),
        (
            vec!["tui", "--ntrip", "127.0.0.1:2101", "--mount", "/example"],
            missing_nav_source,
        ),
        // NTRIP without a mountpoint.
        (
            vec!["tui", "--ntrip", "127.0.0.1:2101", "--nav", ABSENT_NAV],
            format!("{MISSING_ARGUMENTS}\n  --mount <MOUNT>"),
        ),
        (
            vec![
                "tui",
                "--ntrip",
                "127.0.0.1:2101",
                "--mount",
                "",
                "--nav",
                ABSENT_NAV,
            ],
            "error: --ntrip requires a non-empty --mount".to_string(),
        ),
        (
            vec![
                "tui",
                "--ntrip",
                "127.0.0.1:2101",
                "--mount=",
                "--ntrip-nav",
                ABSENT_NAV,
            ],
            "error: --ntrip requires a non-empty --mount".to_string(),
        ),
        (
            vec![
                "tui",
                "--ntrip",
                "127.0.0.1:2101",
                "--mount",
                "/",
                "--nav",
                ABSENT_NAV,
            ],
            "error: --ntrip requires a non-empty --mount".to_string(),
        ),
        // Live source addresses refused before opening inputs or sockets.
        (
            vec!["tui", "--tcp", "127.0.0.1:x", "--nav", ABSENT_NAV],
            "error: --tcp: invalid TCP port x".to_string(),
        ),
        (
            vec!["tui", "--tcp", "127.0.0.1:+5000", "--nav", ABSENT_NAV],
            "error: --tcp: invalid TCP port +5000".to_string(),
        ),
        (
            vec!["tui", "--tcp", "127.0.0.1:0", "--nav", ABSENT_NAV],
            "error: --tcp: invalid TCP port 0".to_string(),
        ),
        (
            vec!["tui", "--tcp", "2001:db8::5:5000", "--nav", ABSENT_NAV],
            "error: --tcp: write an IPv6 address in brackets, as [address]:port".to_string(),
        ),
        (
            vec!["tui", "--tcp", "[fe80::1%]:5000", "--nav", ABSENT_NAV],
            "error: --tcp: invalid IPv6 zone in [fe80::1%]".to_string(),
        ),
        (
            vec!["tui", "--tcp", "", "--nav", ABSENT_NAV],
            "error: --tcp must include a host".to_string(),
        ),
        (
            vec![
                "tui",
                "--ntrip",
                "2001:db8::5:5000",
                "--mount",
                "example",
                "--nav",
                ABSENT_NAV,
            ],
            "error: --ntrip: write an IPv6 address in brackets, as [address]:port".to_string(),
        ),
        (
            vec![
                "tui",
                "--ntrip",
                "https://127.0.0.1:+443/",
                "--mount",
                "example",
                "--nav",
                ABSENT_NAV,
            ],
            "error: --ntrip: invalid TCP port +443".to_string(),
        ),
        (
            vec![
                "tui",
                "--ntrip",
                "https://127.0.0.1:0/",
                "--mount",
                "example",
                "--nav",
                ABSENT_NAV,
            ],
            "error: --ntrip: invalid TCP port 0".to_string(),
        ),
        (
            vec![
                "tui",
                "--ntrip",
                "https://127.0.0.1:443/?q=1",
                "--mount",
                "example",
                "--nav",
                ABSENT_NAV,
            ],
            "error: --ntrip: a caster URL ends at its host and port; give the mountpoint with --mount"
                .to_string(),
        ),
        (
            vec![
                "tui",
                "--ntrip",
                "https://127.0.0.1:443/#frag",
                "--mount",
                "example",
                "--nav",
                ABSENT_NAV,
            ],
            "error: --ntrip: a caster URL ends at its host and port; give the mountpoint with --mount"
                .to_string(),
        ),
        (
            vec![
                "tui",
                "--ntrip",
                "https://dummy-user:dummy-secret@127.0.0.1:443/",
                "--mount",
                "example",
                "--nav",
                ABSENT_NAV,
            ],
            "error: --ntrip must not contain credentials; use --user and --pass, or SIDEREON_NTRIP_USER and SIDEREON_NTRIP_PASSWORD"
                .to_string(),
        ),
    ];
    for (args, expected) in &cases {
        assert_usage_error(args, expected)?;
    }

    for speed in [
        "0", "-0.0", "-.0", "-.5", "-1", "nan", "-nan", "inf", "-inf",
    ] {
        let expected = format!(
            "error: invalid value '{speed}' for '--speed <SPEED>': must be a finite positive multiplier"
        );
        let flag = format!("--speed={speed}");
        assert_usage_error(
            &["tui", "--obs", ABSENT_OBS, "--nav", ABSENT_NAV, &flag],
            &expected,
        )?;
        assert_usage_error(
            &[
                "tui", "--obs", ABSENT_OBS, "--nav", ABSENT_NAV, "--speed", speed,
            ],
            &expected,
        )?;
    }
    assert_usage_error(
        &[
            "tui", "--obs", ABSENT_OBS, "--nav", ABSENT_NAV, "--speed", "--paused",
        ],
        "error: invalid value '--paused' for '--speed <SPEED>': invalid float literal",
    )?;
    Ok(())
}

#[test]
fn tui_valid_arguments_reach_their_inputs_and_fail_at_runtime_with_1() -> TestResult {
    // Every live source accepts either navigation flag; the absent file is
    // then a runtime failure, reported before any connection is attempted.
    for live in [
        vec!["--tcp", "127.0.0.1:9"],
        vec!["--tcp", "[fe80::1%2]:5000"],
        vec!["--ntrip", "https://127.0.0.1:9/", "--mount", "/example"],
        vec!["--ntrip", "http://[fe80::1%2]:2101/", "--mount", "/example"],
    ] {
        for nav_flag in ["--nav", "--ntrip-nav"] {
            let mut args = vec!["tui"];
            args.extend(&live);
            args.extend([nav_flag, ABSENT_NAV]);
            let output = run_args(&args)?;
            assert_eq!(output.status.code(), Some(1), "{args:?}: {}", output.stderr);
            assert!(
                output
                    .stderr
                    .starts_with(&format!("error: load NAV {ABSENT_NAV}: ")),
                "{args:?} stderr was: {}",
                output.stderr
            );
            assert_eq!(output.stdout, "", "{args:?}");
        }
    }

    let output = run_args(&["tui", "--obs", ABSENT_OBS, "--nav", ABSENT_NAV, "--paused"])?;
    assert_eq!(output.status.code(), Some(1), "{}", output.stderr);
    assert!(
        output
            .stderr
            .starts_with(&format!("error: load OBS {ABSENT_OBS}: ")),
        "stderr was: {}",
        output.stderr
    );
    assert_eq!(output.stdout, "");
    Ok(())
}

#[test]
fn tui_ignores_an_empty_or_malformed_mount_outside_ntrip_mode() -> TestResult {
    // Only NTRIP mode reads `--mount`, so an empty or malformed one in replay
    // or TCP mode leaves the command to reach its inputs.
    for (args, load) in [
        (
            vec!["tui", "--obs", ABSENT_OBS, "--nav", ABSENT_NAV, "--mount="],
            format!("error: load OBS {ABSENT_OBS}: "),
        ),
        (
            vec![
                "tui", "--obs", ABSENT_OBS, "--nav", ABSENT_NAV, "--mount", "/",
            ],
            format!("error: load OBS {ABSENT_OBS}: "),
        ),
        (
            vec![
                "tui", "--obs", ABSENT_OBS, "--nav", ABSENT_NAV, "--mount", "//",
            ],
            format!("error: load OBS {ABSENT_OBS}: "),
        ),
        (
            vec![
                "tui",
                "--obs",
                ABSENT_OBS,
                "--nav",
                ABSENT_NAV,
                "--mount",
                "bad mount",
            ],
            format!("error: load OBS {ABSENT_OBS}: "),
        ),
        (
            vec![
                "tui",
                "--tcp",
                "127.0.0.1:9",
                "--nav",
                ABSENT_NAV,
                "--mount",
                "",
            ],
            format!("error: load NAV {ABSENT_NAV}: "),
        ),
        (
            vec![
                "tui",
                "--tcp",
                "127.0.0.1:9",
                "--nav",
                ABSENT_NAV,
                "--mount",
                "/",
            ],
            format!("error: load NAV {ABSENT_NAV}: "),
        ),
        (
            vec![
                "tui",
                "--tcp",
                "127.0.0.1:9",
                "--nav",
                ABSENT_NAV,
                "--mount",
                "/a/b",
            ],
            format!("error: load NAV {ABSENT_NAV}: "),
        ),
        (
            vec![
                "tui",
                "--tcp",
                "127.0.0.1:9",
                "--nav",
                ABSENT_NAV,
                "--mount",
                "bad?q=1",
            ],
            format!("error: load NAV {ABSENT_NAV}: "),
        ),
    ] {
        let output = run_args(&args)?;
        assert_eq!(output.status.code(), Some(1), "{args:?}: {}", output.stderr);
        assert!(
            output.stderr.starts_with(&load),
            "{args:?} stderr was: {}",
            output.stderr
        );
        assert_eq!(output.stdout, "", "{args:?}");
    }
    Ok(())
}

#[test]
fn paused_replay_arguments_open_the_monitor() -> TestResult {
    let obs = fixture(&["obs", "ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx"]);
    let nav = fixture(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]);
    let mut replay = spawn_pty(&[
        "tui",
        "--obs",
        obs.to_str().expect("utf-8 fixture path"),
        "--nav",
        nav.to_str().expect("utf-8 fixture path"),
        "--paused",
    ])?;
    let screen = replay.wait_for_screen(SCREEN_TIMEOUT, |screen| {
        screen.contains("Solution") && screen.contains("epoch 1/2")
    })?;
    assert!(
        !replay.output_string_lossy().contains("Usage: sidereon"),
        "valid replay args were rejected, screen was:\n{screen}"
    );
    replay.send_key(b"q")?;
    let status = replay.wait_for_exit(EXIT_TIMEOUT)?;
    assert!(status.success(), "unexpected exit status: {status:?}");

    Ok(())
}

/// Refused caster addresses fail with usage status 2 before any connection is
/// attempted, and a refused URL with user information is not repeated.
#[test]
fn refused_caster_addresses_never_reach_the_network() -> TestResult {
    let nav = fixture(&["nav", "KMS300DNK_R_20221591000_01H_MN.rnx"]);
    let nav = nav.to_str().expect("utf-8 fixture path");
    let listener = TcpListener::bind("127.0.0.1:0")?;
    listener.set_nonblocking(true)?;
    let port = listener.local_addr()?.port();
    let cases = [
        (
            format!("ftp://127.0.0.1:{port}/"),
            "--ntrip: unsupported URL scheme `ftp`",
        ),
        (
            format!("ntrip://127.0.0.1:{port}/"),
            "--ntrip: unsupported URL scheme `ntrip`",
        ),
        (format!("https://:{port}/"), "--ntrip must include a host"),
        ("http:///".to_string(), "--ntrip must include a host"),
        (
            format!("https://127.0.0.1:{port}/example"),
            "give the mountpoint with --mount",
        ),
        (
            format!("https://dummy-user:dummy-secret@127.0.0.1:{port}/"),
            "--ntrip must not contain credentials",
        ),
    ];
    for (value, expected) in &cases {
        let output = run_args(&["tui", "--ntrip", value, "--mount", "example", "--nav", nav])?;
        assert_eq!(output.status.code(), Some(2), "{value}: {}", output.stderr);
        assert_eq!(output.stdout, "", "{value}");
        assert!(
            output.stderr.contains(expected),
            "{value}: {}",
            output.stderr
        );
        assert!(!output.stderr.contains("dummy-secret"), "{}", output.stderr);
    }
    let tcp_url = run_args(&[
        "tui",
        "--tcp",
        &format!("https://127.0.0.1:{port}/"),
        "--nav",
        nav,
    ])?;
    assert_eq!(tcp_url.status.code(), Some(2));
    assert_eq!(tcp_url.stdout, "");
    assert!(
        tcp_url
            .stderr
            .contains("--tcp takes host[:port] for a raw RTCM stream"),
        "stderr was: {}",
        tcp_url.stderr
    );
    match listener.accept() {
        Err(error) if error.kind() == ErrorKind::WouldBlock => Ok(()),
        Ok((_, peer)) => Err(format!("a refused address connected from {peer}").into()),
        Err(error) => Err(error.into()),
    }
}

/// The README's HTTPS form against a local caster whose certificate chains to
/// the offline test root, which the binary does not trust: the handshake fails
/// as a connection failure, with no request, no plaintext retry and no
/// credential in the error.
#[test]
fn https_caster_outside_the_built_in_roots_fails_without_a_request() -> TestResult {
    let nav = fixture(&["nav", "KMS300DNK_R_20221591000_01H_MN.rnx"]);
    let config = caster_tls_config("localhost");
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    let caster = thread::spawn(move || -> std::io::Result<(bool, Vec<u8>, bool)> {
        let (socket, _) = listener.accept()?;
        socket.set_read_timeout(Some(Duration::from_secs(10)))?;
        let mut socket = RecordedSocket {
            socket,
            raw: Vec::new(),
        };
        let mut connection = rustls::ServerConnection::new(config).expect("caster connection");
        let mut handshake_complete = true;
        while connection.is_handshaking() {
            if connection.complete_io(&mut socket).is_err() {
                handshake_complete = false;
                break;
            }
        }
        let _ = socket.read_to_end(&mut Vec::new());
        listener.set_nonblocking(true)?;
        thread::sleep(Duration::from_millis(300));
        let retried = listener.accept().is_ok();
        Ok((handshake_complete, socket.raw, retried))
    });

    let output = Command::new(binary())
        .args([
            "tui",
            "--ntrip",
            &format!("https://localhost:{port}/"),
            "--mount",
            "/example",
            "--nav",
            nav.to_str().expect("utf-8 fixture path"),
            "--user",
            "dummy-user",
        ])
        .env("SIDEREON_NTRIP_PASSWORD", "dummy-secret")
        .env_remove("SIDEREON_NTRIP_USER")
        .current_dir(workspace_root())
        .output()?;
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "stderr was: {stderr}");
    assert_eq!(
        stderr.trim_end(),
        format!(
            "error: TLS handshake with localhost:{port}: invalid peer certificate: UnknownIssuer"
        )
    );

    let (handshake_complete, raw, retried) = caster.join().expect("caster thread")?;
    assert!(!handshake_complete);
    assert!(!retried, "the client retried after a refused handshake");
    assert_eq!(raw.first(), Some(&0x16), "the first record is a TLS hello");
    for clear in [
        b"GET ".as_slice(),
        b"Ntrip-Version",
        b"dummy-secret",
        // Base64 of `dummy-user:dummy-secret`.
        b"ZHVtbXktdXNlcjpkdW1teS1zZWNyZXQ=",
    ] {
        assert!(!raw.windows(clear.len()).any(|window| window == clear));
    }
    Ok(())
}

#[test]
fn fixed_gga_arguments_are_checked_before_connecting() -> TestResult {
    let nav = fixture(&["nav", "KMS300DNK_R_20221591000_01H_MN.rnx"]);
    let nav = nav.to_str().expect("utf-8 fixture path");
    let listener = TcpListener::bind("127.0.0.1:0")?;
    listener.set_nonblocking(true)?;
    let caster = format!("127.0.0.1:{}", listener.local_addr()?.port());

    let refused: [(&[&str], &str); 6] = [
        (
            &["--gga-lat", "37.4220"],
            "required arguments were not provided",
        ),
        (
            &["--gga-lon", "-122.0838"],
            "required arguments were not provided",
        ),
        (
            &["--gga-lat", "90.5", "--gga-lon", "-122.0838"],
            "latitude must be finite and within [-90, 90] degrees",
        ),
        (
            &["--gga-lat", "37.4220", "--gga-lon", "-180.5"],
            "longitude must be finite and within [-180, 180] degrees",
        ),
        (
            &["--gga-lat", "NaN", "--gga-lon", "-122.0838"],
            "latitude must be finite and within [-90, 90] degrees",
        ),
        (
            &["--gga-lat", "37.4220", "--gga-lon=-inf"],
            "longitude must be finite and within [-180, 180] degrees",
        ),
    ];
    for (gga, message) in refused {
        let mut args = vec![
            "tui", "--ntrip", &caster, "--mount", "example", "--nav", nav,
        ];
        args.extend_from_slice(gga);
        let output = run_args(&args)?;
        assert_eq!(output.status.code(), Some(2), "{gga:?}: {}", output.stderr);
        assert!(
            output.stderr.contains(message),
            "{gga:?}: {}",
            output.stderr
        );
    }

    // The documented spelling and leading-dot negative floats pass argument
    // checks and reach the navigation file, which is missing here.
    for (lat, lon) in [
        ("37.4220", "-122.0838"),
        ("-.5", "0"),
        ("0", "-.5"),
        ("-.0", "-.5"),
    ] {
        let accepted = run_args(&[
            "tui",
            "--ntrip",
            &caster,
            "--mount",
            "example",
            "--nav",
            "missing-navigation.rnx",
            "--gga-lat",
            lat,
            "--gga-lon",
            lon,
        ])?;
        assert_eq!(
            accepted.status.code(),
            Some(1),
            "({lat}, {lon}): {}",
            accepted.stderr
        );
        assert!(
            !accepted.stderr.contains("gga"),
            "({lat}, {lon}) stderr was: {}",
            accepted.stderr
        );
    }

    match listener.accept() {
        Err(error) if error.kind() == ErrorKind::WouldBlock => Ok(()),
        Ok((_, peer)) => Err(format!("the caster saw a connection from {peer}").into()),
        Err(error) => Err(error.into()),
    }
}

#[test]
fn tui_gga_argument_misuse_exits_2_naming_the_flag_before_opening_inputs() -> TestResult {
    for (gga, expected) in [
        (
            vec!["--gga-lat", "north", "--gga-lon", "-122.0838"],
            "error: invalid value 'north' for '--gga-lat <GGA_LAT>': latitude must be a number of degrees"
                .to_string(),
        ),
        (
            vec!["--gga-lat", "--paused", "--gga-lon", "0"],
            "error: invalid value '--paused' for '--gga-lat <GGA_LAT>': latitude must be a number of degrees"
                .to_string(),
        ),
        (
            vec!["--gga-lat", "37.4220", "--gga-lon", "west"],
            "error: invalid value 'west' for '--gga-lon <GGA_LON>': longitude must be a number of degrees"
                .to_string(),
        ),
        (
            vec!["--gga-lat", "90.5", "--gga-lon", "-122.0838"],
            "error: invalid value '90.5' for '--gga-lat <GGA_LAT>': latitude must be finite and within [-90, 90] degrees"
                .to_string(),
        ),
        (
            vec!["--gga-lat", "37.4220", "--gga-lon", "-180.5"],
            "error: invalid value '-180.5' for '--gga-lon <GGA_LON>': longitude must be finite and within [-180, 180] degrees"
                .to_string(),
        ),
        (
            vec!["--gga-lat", "NaN", "--gga-lon", "-122.0838"],
            "error: invalid value 'NaN' for '--gga-lat <GGA_LAT>': latitude must be finite and within [-90, 90] degrees"
                .to_string(),
        ),
        (
            vec!["--gga-lat", "-inf", "--gga-lon", "0"],
            "error: invalid value '-inf' for '--gga-lat <GGA_LAT>': latitude must be finite and within [-90, 90] degrees"
                .to_string(),
        ),
        (
            vec!["--gga-lat", "-nan", "--gga-lon", "0"],
            "error: invalid value '-nan' for '--gga-lat <GGA_LAT>': latitude must be finite and within [-90, 90] degrees"
                .to_string(),
        ),
        (
            vec!["--gga-lat", "37.4220", "--gga-lon=-inf"],
            "error: invalid value '-inf' for '--gga-lon <GGA_LON>': longitude must be finite and within [-180, 180] degrees"
                .to_string(),
        ),
        (
            vec!["--gga-lat", "0", "--gga-lon", "-inf"],
            "error: invalid value '-inf' for '--gga-lon <GGA_LON>': longitude must be finite and within [-180, 180] degrees"
                .to_string(),
        ),
        (
            vec!["--gga-lat", "0", "--gga-lon", "-nan"],
            "error: invalid value '-nan' for '--gga-lon <GGA_LON>': longitude must be finite and within [-180, 180] degrees"
                .to_string(),
        ),
        (
            vec!["--gga-lat", "37.4220"],
            format!("{MISSING_ARGUMENTS}\n  --gga-lon <GGA_LON>"),
        ),
        (
            vec!["--gga-lon", "-122.0838"],
            format!("{MISSING_ARGUMENTS}\n  --gga-lat <GGA_LAT>"),
        ),
    ] {
        let mut args = vec![
            "tui",
            "--ntrip",
            "127.0.0.1:2101",
            "--mount",
            "/example",
            "--nav",
            ABSENT_NAV,
        ];
        args.extend(&gga);
        assert_usage_error(&args, &expected)?;
    }
    Ok(())
}

#[test]
fn tui_malformed_ntrip_mount_and_credentials_exit_2_before_opening_inputs() -> TestResult {
    let bad_mount = "error: --mount must not contain ASCII control bytes, whitespace, '/' or '?'";
    for mount in [
        "//",
        "/a/b",
        "a/b",
        "bad mount",
        "bad\tmount",
        "bad\nmount",
        "bad\x1fmount",
        "bad\x7fmount",
        "bad?q=1",
    ] {
        let output = run_args_with_env(
            &[
                "tui",
                "--ntrip",
                "127.0.0.1:9",
                "--mount",
                mount,
                "--nav",
                ABSENT_NAV,
            ],
            &[],
        )?;
        assert_eq!(
            output.status.code(),
            Some(2),
            "{mount:?}: {}",
            output.stderr
        );
        assert_eq!(leading_diagnostic(&output.stderr), bad_mount, "{mount:?}");
        assert_eq!(output.stdout, "", "{mount:?}");
    }

    struct CredentialCase<'a> {
        extra_args: &'a [&'a str],
        envs: &'a [(&'a str, Option<&'a str>)],
        expected: &'a str,
        forbidden: &'a [&'a str],
    }

    // Active credentials whose username contains `:` or whose username or
    // password contains CR or LF are usage errors naming the flag, without
    // echoing the credential values.
    let credential_cases = [
        CredentialCase {
            extra_args: &["--user", "secret:user", "--pass", "secret-pass"],
            envs: &[],
            expected: "error: --user must not contain ':'",
            forbidden: &["secret:user", "secret-pass"],
        },
        CredentialCase {
            extra_args: &["--user", "secret\ruser", "--pass", "secret-pass"],
            envs: &[],
            expected: "error: --user must not contain CR or LF",
            forbidden: &["secret", "secret-pass"],
        },
        CredentialCase {
            extra_args: &["--user", "secret\nuser", "--pass", "secret-pass"],
            envs: &[],
            expected: "error: --user must not contain CR or LF",
            forbidden: &["secret", "secret-pass"],
        },
        CredentialCase {
            extra_args: &["--user", "secret-user", "--pass", "secret\rpass"],
            envs: &[],
            expected: "error: --pass must not contain CR or LF",
            forbidden: &["secret-user", "secret"],
        },
        CredentialCase {
            extra_args: &["--user", "secret-user", "--pass", "secret\npass"],
            envs: &[],
            expected: "error: --pass must not contain CR or LF",
            forbidden: &["secret-user", "secret"],
        },
        CredentialCase {
            extra_args: &["--pass", "secret-pass"],
            envs: &[("SIDEREON_NTRIP_USER", Some("secret:user"))],
            expected: "error: --user (SIDEREON_NTRIP_USER) must not contain ':'",
            forbidden: &["secret:user", "secret-pass"],
        },
        CredentialCase {
            extra_args: &[],
            envs: &[
                ("SIDEREON_NTRIP_USER", Some("secret\nuser")),
                ("SIDEREON_NTRIP_PASSWORD", Some("secret-pass")),
            ],
            expected: "error: --user (SIDEREON_NTRIP_USER) must not contain CR or LF",
            forbidden: &["secret", "secret-pass"],
        },
        CredentialCase {
            extra_args: &["--user", "secret-user"],
            envs: &[("SIDEREON_NTRIP_PASSWORD", Some("secret\npass"))],
            expected: "error: --pass (SIDEREON_NTRIP_PASSWORD) must not contain CR or LF",
            forbidden: &["secret-user", "secret"],
        },
    ];
    for case in &credential_cases {
        let mut args = vec![
            "tui",
            "--ntrip",
            "127.0.0.1:9",
            "--mount",
            "/example",
            "--nav",
            ABSENT_NAV,
        ];
        args.extend_from_slice(case.extra_args);
        let output = run_args_with_env(&args, case.envs)?;
        assert_eq!(
            output.status.code(),
            Some(2),
            "{args:?} {:?}: {}",
            case.envs,
            output.stderr
        );
        assert_eq!(
            leading_diagnostic(&output.stderr),
            case.expected,
            "{args:?} {:?}",
            case.envs
        );
        assert_eq!(output.stdout, "", "{args:?} {:?}", case.envs);
        for secret in case.forbidden {
            assert!(
                !output.stderr.contains(secret),
                "{args:?} echoed {secret:?} in stderr: {}",
                output.stderr
            );
        }
    }

    // With a valid NAV file and a live listener, malformed `--mount` and
    // active credentials still exit 2 before connecting or opening the
    // terminal, including under `--paused`.
    let nav = fixture(&["nav", "KMS300DNK_R_20221591000_01H_MN.rnx"]);
    let nav = nav.to_str().expect("utf-8 fixture path");
    let listener = TcpListener::bind("127.0.0.1:0")?;
    listener.set_nonblocking(true)?;
    let caster = format!("127.0.0.1:{}", listener.local_addr()?.port());

    let live_cases: Vec<(Vec<&str>, &str, &[&str])> = vec![
        (vec!["--mount", "//"], bad_mount, &[]),
        (vec!["--mount", "bad mount"], bad_mount, &[]),
        (
            vec![
                "--mount",
                "/example",
                "--user",
                "a:b",
                "--pass",
                "top-secret",
            ],
            "error: --user must not contain ':'",
            &["a:b", "top-secret"],
        ),
        (
            vec![
                "--mount",
                "/example",
                "--user",
                "alice",
                "--pass",
                "top\nsecret",
            ],
            "error: --pass must not contain CR or LF",
            &["alice", "top", "secret"],
        ),
    ];
    for (extra, expected, forbidden) in &live_cases {
        let mut args = vec!["tui", "--ntrip", &caster, "--nav", nav];
        args.extend_from_slice(extra);
        let output = run_args_with_env(&args, &[])?;
        assert_eq!(output.status.code(), Some(2), "{args:?}: {}", output.stderr);
        assert_eq!(leading_diagnostic(&output.stderr), *expected, "{args:?}");
        assert_eq!(output.stdout, "", "{args:?}");
        for secret in *forbidden {
            assert!(
                !output.stderr.contains(secret),
                "{args:?} echoed {secret:?}: {}",
                output.stderr
            );
        }

        args.push("--paused");
        let mut pty = spawn_pty(&args)?;
        let status = pty.wait_for_exit(EXIT_TIMEOUT)?;
        let pty_output = pty.output_string_lossy();
        assert_eq!(
            status.exit_code(),
            2,
            "{args:?} pty output was:\n{pty_output}"
        );
        assert!(
            !pty_output.contains("\u{1b}[?1049h"),
            "{args:?} entered alternate screen:\n{pty_output}"
        );
        assert!(
            pty_output.contains(expected),
            "{args:?} missing {expected:?} in: {pty_output:?}"
        );
        for secret in *forbidden {
            assert!(
                !pty_output.contains(secret),
                "{args:?} echoed {secret:?} in pty:\n{pty_output}"
            );
        }
    }

    match listener.accept() {
        Err(error) if error.kind() == ErrorKind::WouldBlock => {}
        Ok((_, peer)) => return Err(format!("a refused NTRIP config connected from {peer}").into()),
        Err(error) => return Err(error.into()),
    }

    // Inactive single-sided credentials are not sent in the request, so they
    // still reach the NAV file (exit 1).
    for (extra_args, envs) in [
        (vec!["--user", "a:b"], vec![]),
        (vec!["--pass", "bad\npass"], vec![]),
        (
            vec!["--user", "a:b", "--pass", ""],
            vec![("SIDEREON_NTRIP_PASSWORD", Some("secret"))],
        ),
    ] {
        let mut args = vec![
            "tui",
            "--ntrip",
            "127.0.0.1:9",
            "--mount",
            "/example",
            "--nav",
            ABSENT_NAV,
        ];
        args.extend_from_slice(&extra_args);
        let output = run_args_with_env(&args, &envs)?;
        assert_eq!(
            output.status.code(),
            Some(1),
            "{args:?} {envs:?}: {}",
            output.stderr
        );
        assert!(
            output
                .stderr
                .starts_with(&format!("error: load NAV {ABSENT_NAV}: ")),
            "{args:?} {envs:?} stderr was: {}",
            output.stderr
        );
        assert_eq!(output.stdout, "", "{args:?} {envs:?}");
    }
    Ok(())
}

/// Caster TLS settings presenting the offline fixture certificate `name`.
fn caster_tls_config(name: &str) -> Arc<rustls::ServerConfig> {
    let read = |file: String| {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/tls")
            .join(file);
        std::fs::read(&path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()))
    };
    let certificate = rustls::pki_types::CertificateDer::from(read(format!("{name}.der")));
    let key = rustls::pki_types::PrivateKeyDer::Pkcs8(rustls::pki_types::PrivatePkcs8KeyDer::from(
        read(format!("{name}.key.der")),
    ));
    let config = rustls::ServerConfig::builder_with_provider(Arc::new(
        rustls::crypto::ring::default_provider(),
    ))
    .with_safe_default_protocol_versions()
    .expect("protocol versions")
    .with_no_client_auth()
    .with_single_cert(vec![certificate], key)
    .expect("caster certificate");
    Arc::new(config)
}

/// A caster socket that keeps every byte the client sent on the wire.
struct RecordedSocket {
    socket: std::net::TcpStream,
    raw: Vec<u8>,
}

impl Read for RecordedSocket {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let size = self.socket.read(buf)?;
        self.raw.extend_from_slice(&buf[..size]);
        Ok(size)
    }
}

impl Write for RecordedSocket {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.socket.write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.socket.flush()
    }
}

fn assert_usage_error(args: &[&str], expected: &str) -> TestResult {
    let output = run_args(args)?;
    assert_eq!(
        output.status.code(),
        Some(2),
        "{args:?} stderr was: {}",
        output.stderr
    );
    assert_eq!(leading_diagnostic(&output.stderr), expected, "{args:?}");
    assert_eq!(output.stdout, "", "{args:?}");
    Ok(())
}

/// The diagnostic at the start of stderr, before the parser's usage line and
/// help hint.
fn leading_diagnostic(stderr: &str) -> &str {
    let end = stderr.find("\n\n").unwrap_or(stderr.len());
    stderr[..end].trim_end()
}

struct CommandOutput {
    status: std::process::ExitStatus,
    stdout: String,
    stderr: String,
}

fn run_args(args: &[&str]) -> TestResult<CommandOutput> {
    run_args_with_env(args, &[])
}

fn run_args_with_env(args: &[&str], envs: &[(&str, Option<&str>)]) -> TestResult<CommandOutput> {
    let mut command = Command::new(binary());
    command
        .args(args)
        .env_remove("SIDEREON_NTRIP_USER")
        .env_remove("SIDEREON_NTRIP_PASSWORD")
        .current_dir(workspace_root());
    for (key, value) in envs {
        match value {
            Some(value) => {
                command.env(key, value);
            }
            None => {
                command.env_remove(key);
            }
        }
    }
    let output = command.output()?;
    Ok(CommandOutput {
        status: output.status,
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    })
}

struct PtySession {
    _master: Box<dyn MasterPty + Send>,
    child: Option<Box<dyn Child + Send + Sync>>,
    writer: Box<dyn Write + Send>,
    rx: Receiver<Vec<u8>>,
    parser: vt100::Parser,
    output: Vec<u8>,
    cursor_report_replies: usize,
}

impl PtySession {
    fn send_key(&mut self, bytes: &[u8]) -> TestResult {
        self.writer.write_all(bytes)?;
        self.writer.flush()?;
        Ok(())
    }

    fn wait_for_screen<F>(&mut self, timeout: Duration, predicate: F) -> TestResult<String>
    where
        F: Fn(&str) -> bool,
    {
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(screen) = self.drain_matching(&predicate) {
                return Ok(screen);
            }
            let screen = self.parser.screen().contents();
            let now = Instant::now();
            if now >= deadline {
                return Err(format!("timed out waiting for screen, last screen:\n{screen}").into());
            }
            let wait = (deadline - now).min(Duration::from_millis(100));
            match self.rx.recv_timeout(wait) {
                Ok(chunk) => {
                    self.process_chunk(&chunk);
                    let screen = self.parser.screen().contents();
                    if predicate(&screen) {
                        return Ok(screen);
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(format!(
                        "pty output ended before expected screen, last screen:\n{screen}"
                    )
                    .into());
                }
            }
        }
    }

    fn wait_for_exit(&mut self, timeout: Duration) -> TestResult<portable_pty::ExitStatus> {
        let mut child = self.child.take().expect("child already waited");
        let mut killer = child.clone_killer();
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let _ = tx.send(child.wait());
        });
        let status = match rx.recv_timeout(timeout) {
            Ok(result) => result?,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let _ = killer.kill();
                rx.recv_timeout(Duration::from_secs(5))
                    .map_err(|_| "child did not exit after kill")??
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err("child wait thread disconnected".into());
            }
        };
        drop(std::mem::replace(
            &mut self.writer,
            Box::new(std::io::sink()),
        ));
        self.drain_for(Duration::from_millis(300));
        Ok(status)
    }

    fn output_string_lossy(&self) -> String {
        String::from_utf8_lossy(&self.output).into_owned()
    }

    fn drain_available(&mut self) {
        while let Ok(chunk) = self.rx.try_recv() {
            self.process_chunk(&chunk);
        }
    }

    fn drain_matching<F>(&mut self, predicate: &F) -> Option<String>
    where
        F: Fn(&str) -> bool,
    {
        let screen = self.parser.screen().contents();
        if predicate(&screen) {
            return Some(screen);
        }
        while let Ok(chunk) = self.rx.try_recv() {
            self.process_chunk(&chunk);
            let screen = self.parser.screen().contents();
            if predicate(&screen) {
                return Some(screen);
            }
        }
        None
    }

    fn drain_for(&mut self, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            match self.rx.recv_timeout(Duration::from_millis(20)) {
                Ok(chunk) => self.process_chunk(&chunk),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        self.drain_available();
    }

    fn process_chunk(&mut self, chunk: &[u8]) {
        self.output.extend_from_slice(chunk);
        let reports = count_subsequence(&self.output, b"\x1b[6n");
        while self.cursor_report_replies < reports {
            let _ = self.writer.write_all(b"\x1b[1;1R");
            let _ = self.writer.flush();
            self.cursor_report_replies += 1;
        }
        self.parser.process(chunk);
    }
}

impl Drop for PtySession {
    fn drop(&mut self) {
        if let Some(child) = self.child.as_mut() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn spawn_pty(args: &[&str]) -> TestResult<PtySession> {
    let mut last_error: Option<Box<dyn Error>> = None;
    for _ in 0..2 {
        match spawn_pty_once(args) {
            Ok(session) => return Ok(session),
            Err(error) => {
                last_error = Some(error);
                thread::sleep(Duration::from_millis(100));
            }
        }
    }
    Err(last_error.expect("spawn attempted"))
}

fn spawn_pty_once(args: &[&str]) -> TestResult<PtySession> {
    let pty_system = native_pty_system();
    let pair = pty_system.openpty(PtySize {
        rows: PTY_ROWS,
        cols: PTY_COLS,
        pixel_width: 0,
        pixel_height: 0,
    })?;
    let mut command = CommandBuilder::new(binary());
    command.args(args);
    command.cwd(workspace_root());
    command.env("TERM", "xterm-256color");
    command.env("RUST_BACKTRACE", "0");
    command.env_remove("SIDEREON_NTRIP_USER");
    command.env_remove("SIDEREON_NTRIP_PASSWORD");

    let child = pair.slave.spawn_command(command)?;
    let mut reader = pair.master.try_clone_reader()?;
    let writer = pair.master.take_writer()?;
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let mut buffer = [0_u8; 4096];
        loop {
            match reader.read(&mut buffer) {
                Ok(0) => break,
                Ok(size) => {
                    if tx.send(buffer[..size].to_vec()).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });

    Ok(PtySession {
        _master: pair.master,
        child: Some(child),
        writer,
        rx,
        parser: vt100::Parser::new(PTY_ROWS, PTY_COLS, 0),
        output: Vec::new(),
        cursor_report_replies: 0,
    })
}

fn count_subsequence(haystack: &[u8], needle: &[u8]) -> usize {
    haystack
        .windows(needle.len())
        .filter(|window| *window == needle)
        .count()
}

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_sidereon")
}

fn fixture(parts: &[&str]) -> PathBuf {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.push("../sidereon-core/tests/fixtures");
    for part in parts {
        path.push(part);
    }
    path
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|path| path.parent())
        .expect("workspace root")
        .to_path_buf()
}
