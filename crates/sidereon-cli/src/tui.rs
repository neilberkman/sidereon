use std::collections::{BTreeSet, VecDeque};
use std::io::{self, ErrorKind, Read, Write};
use std::path::Path;
use std::sync::{Arc, Once};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use crossterm::cursor::{Hide, Show};
use crossterm::event::{self, Event, KeyCode, KeyEventKind};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Cell, Paragraph, Row, Sparkline, Table};
use ratatui::{Frame, Terminal};
use rustls::ClientConfig;

use sidereon::constants::F_L1_HZ;
use sidereon::ephemeris::BroadcastEphemeris;
use sidereon::observables::{predict, ObservableEphemerisSource, PredictOptions};
use sidereon::positioning::{RinexSppOptions, SolveInputs, SolvePolicy};
use sidereon::rinex::observations::ObsEpochTime;
use sidereon::rinex::observations::SignalPolicy;
use sidereon::rtcm::{Message, MsmMessage, RtcmPolicy, SsrStreamAssembler};

use sidereon::{metrics_from_position_covariance, vertical_radius_at};
use sidereon_core::ntrip::{
    GgaPosition, NtripClientMachine, NtripConfig, NtripCredentials, NtripEvent, NtripVersion,
};
use sidereon_core::positioning::ReceiverSolution;

use crate::msm_epoch::RtcmEpochMapper;
use crate::transport::{self, Transport};
use crate::{format_epoch, format_epoch_with_second, rad_to_deg};

const TICK_RATE: Duration = Duration::from_millis(50);
const MAX_SPEED: f64 = 1024.0;
const MIN_SPEED: f64 = 0.25;
const CONVERGENCE_SAMPLES: usize = 48;
const MAX_ADVANCE_FRAMES_PER_TICK: usize = 8;
const READ_CHUNK: usize = 32 * 1024;
/// Seconds of monotonic time between GGA sentences on one connection. The
/// first sentence goes out as soon as the caster accepts the stream.
const NTRIP_GGA_INTERVAL_S: f64 = 10.0;
const LIVE_READ_TIMEOUT: Duration = Duration::from_millis(200);
/// GGA fix quality 1 (GPS SPS), the quality of a single-point solution. A
/// fixed position without a solve carries it as a placeholder.
const GGA_FIX_QUALITY: u8 = 1;
/// Placeholder GGA height without a solved epoch, metres.
const GGA_PLACEHOLDER_HEIGHT_M: f64 = 0.0;
/// Placeholder GGA satellites-used count without a solved epoch.
const GGA_PLACEHOLDER_SATELLITES: u8 = 10;
/// Placeholder GGA HDOP without a solved epoch, or when the solve has no DOP.
const GGA_PLACEHOLDER_HDOP: f64 = 1.0;
/// The largest satellites-used count GGA's two-digit field carries.
const GGA_MAX_SATELLITES: u8 = 99;

#[derive(Clone)]
pub(crate) struct NtripConfigInput {
    pub host: String,
    pub port: u16,
    pub transport: Transport,
    pub mount: String,
    pub user: String,
    pub pass: String,
    pub gga_fixed: Option<FixedGgaPosition>,
}

/// A position sent to the caster in GGA sentences in place of the solved one:
/// finite degrees, latitude in [-90, 90] and longitude in [-180, 180].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct FixedGgaPosition {
    pub lat_deg: f64,
    pub lon_deg: f64,
}

/// The clocks live mode reads. GGA pacing and reconnect delays use the
/// monotonic clock; the UTC time each GGA sentence carries comes from the wall
/// clock, which can be adjusted while the stream runs.
trait LiveClock {
    /// Time since a fixed origin. It never decreases.
    fn monotonic(&self) -> Duration;
    /// The current wall-clock time.
    fn utc(&self) -> SystemTime;
}

struct SystemLiveClock {
    origin: Instant,
}

impl LiveClock for SystemLiveClock {
    fn monotonic(&self) -> Duration {
        self.origin.elapsed()
    }

    fn utc(&self) -> SystemTime {
        SystemTime::now()
    }
}

/// A connection to an NTRIP caster or raw TCP source. Reads that time out
/// without data return `WouldBlock` or `TimedOut`.
trait LiveConnection: Read + Write {
    #[cfg(test)]
    fn is_tls(&self) -> bool {
        false
    }

    #[cfg(test)]
    fn peer_certificates(&self) -> Option<Vec<Vec<u8>>> {
        None
    }
}

impl LiveConnection for transport::LiveStream {
    #[cfg(test)]
    fn is_tls(&self) -> bool {
        transport::LiveStream::is_tls(self)
    }

    #[cfg(test)]
    fn peer_certificates(&self) -> Option<Vec<Vec<u8>>> {
        transport::LiveStream::peer_certificates(self)
    }
}

trait LiveConnector {
    fn connect(
        &mut self,
        host: &str,
        port: u16,
        tls: Option<Arc<ClientConfig>>,
    ) -> Result<Box<dyn LiveConnection>>;
}

struct TransportConnector;

impl LiveConnector for TransportConnector {
    fn connect(
        &mut self,
        host: &str,
        port: u16,
        tls: Option<Arc<ClientConfig>>,
    ) -> Result<Box<dyn LiveConnection>> {
        let stream = transport::LiveStream::connect(host, port, tls)?;
        stream.set_read_timeout(Some(LIVE_READ_TIMEOUT))?;
        Ok(Box::new(stream))
    }
}

/// The clocks and connector a [`LiveDriver`] uses.
struct LiveIo {
    clock: Box<dyn LiveClock>,
    connector: Box<dyn LiveConnector>,
}

impl LiveIo {
    fn system() -> Self {
        Self {
            clock: Box::new(SystemLiveClock {
                origin: Instant::now(),
            }),
            connector: Box::new(TransportConnector),
        }
    }
}

/// Shows every field but the password.
impl std::fmt::Debug for NtripConfigInput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NtripConfigInput")
            .field("host", &self.host)
            .field("port", &self.port)
            .field("transport", &self.transport)
            .field("mount", &self.mount)
            .field("user", &self.user)
            .field("pass", &"<redacted>")
            .field("gga_fixed", &self.gga_fixed)
            .finish()
    }
}

#[derive(Clone, Debug)]
pub(crate) struct TcpConfigInput {
    pub host: String,
    pub port: u16,
}

#[derive(Clone, Debug)]
enum LiveSourceConfig {
    Ntrip(NtripConfigInput),
    Tcp(TcpConfigInput),
}

#[derive(Clone, Debug)]
pub(crate) enum LiveMode {
    Replay,
    Ntrip(NtripConfigInput),
    Tcp(TcpConfigInput),
}

pub(crate) fn run_tui(
    obs_path: Option<&Path>,
    nav_path: &Path,
    speed: f64,
    paused: bool,
    mode: LiveMode,
) -> Result<()> {
    validate_speed(speed)?;
    let mut driver = match mode {
        LiveMode::Replay => {
            let obs = obs_path.context("replay mode requires --obs")?;
            TuiDriver::Replay(Box::new(ReplayDriver::from_files(
                obs, nav_path, speed, paused,
            )?))
        }
        LiveMode::Ntrip(config) => TuiDriver::Live(Box::new(LiveDriver::from_ntrip(
            nav_path,
            speed,
            paused,
            config,
            LiveIo::system(),
        )?)),
        LiveMode::Tcp(config) => TuiDriver::Live(Box::new(LiveDriver::from_tcp(
            nav_path,
            speed,
            paused,
            config,
            LiveIo::system(),
        )?)),
    };

    let obs_label = obs_path
        .map(compact_path)
        .unwrap_or_else(|| "live".to_string());
    let nav_label = compact_path(nav_path);

    let mut state = TuiState::new(
        &obs_label,
        &nav_label,
        driver.total_epochs(),
        driver.speed(),
        driver.is_paused(),
    );
    state.connection_status = driver.status_text();
    state.stream_health = driver.stream_health_text();

    if let Some(frame) = driver.step_forward()? {
        state.apply_frame(&frame);
        state.connection_status = driver.status_text();
        state.stream_health = driver.stream_health_text();
    }

    let mut terminal = TerminalSession::enter()?;
    let mut last_tick = Instant::now();

    loop {
        terminal.draw(|frame| render(frame, &state))?;

        let timeout = TICK_RATE
            .checked_sub(last_tick.elapsed())
            .unwrap_or(Duration::ZERO);
        if event::poll(timeout)? {
            if let Event::Key(key) = event::read()? {
                if key.kind == KeyEventKind::Release {
                    continue;
                }
                match key.code {
                    KeyCode::Char('q') => break,
                    KeyCode::Char(' ') => {
                        driver.toggle_pause();
                        state.set_paused(driver.is_paused());
                        state.connection_status = driver.status_text();
                        state.stream_health = driver.stream_health_text();
                        last_tick = Instant::now();
                    }
                    KeyCode::Char('+') | KeyCode::Char('=') => {
                        if let TuiDriver::Replay(driver) = &mut driver {
                            driver.speed_up();
                        }
                        state.set_speed(driver.speed());
                        state.connection_status = driver.status_text();
                        state.stream_health = driver.stream_health_text();
                    }
                    KeyCode::Char('-') => {
                        if let TuiDriver::Replay(driver) = &mut driver {
                            driver.speed_down();
                        }
                        state.set_speed(driver.speed());
                        state.connection_status = driver.status_text();
                        state.stream_health = driver.stream_health_text();
                    }
                    KeyCode::Right | KeyCode::Down if driver.is_paused() => {
                        if let Some(frame) = driver.step_forward()? {
                            state.apply_frame(&frame);
                            state.connection_status = driver.status_text();
                            state.stream_health = driver.stream_health_text();
                        }
                    }
                    KeyCode::Left | KeyCode::Up if driver.is_paused() => {
                        if let Some(frame) = driver.step_backward()? {
                            state.apply_frame(&frame);
                            state.connection_status = driver.status_text();
                            state.stream_health = driver.stream_health_text();
                        }
                    }
                    _ => {}
                }
            }
        }

        if last_tick.elapsed() >= TICK_RATE {
            let elapsed = last_tick.elapsed();
            last_tick = Instant::now();
            for frame in driver.advance(elapsed)? {
                state.apply_frame(&frame);
                state.connection_status = driver.status_text();
                state.stream_health = driver.stream_health_text();
            }
        }
    }
    Ok(())
}

enum TuiDriver {
    Replay(Box<ReplayDriver>),
    Live(Box<LiveDriver>),
}

impl TuiDriver {
    fn step_forward(&mut self) -> Result<Option<MonitorFrame>> {
        match self {
            Self::Replay(driver) => driver.step_forward(),
            Self::Live(driver) => driver.poll_live().map(|frames| frames.into_iter().next()),
        }
    }

    fn step_backward(&mut self) -> Result<Option<MonitorFrame>> {
        match self {
            Self::Replay(driver) => driver.step_backward(),
            Self::Live(_driver) => Ok(None),
        }
    }

    fn advance(&mut self, wall_delta: Duration) -> Result<Vec<MonitorFrame>> {
        match self {
            Self::Replay(driver) => driver.advance(wall_delta),
            Self::Live(driver) => {
                if wall_delta.is_zero() {
                    Ok(Vec::new())
                } else {
                    driver.poll_live()
                }
            }
        }
    }

    fn speed(&self) -> f64 {
        match self {
            Self::Replay(driver) => driver.speed(),
            Self::Live(driver) => driver.speed(),
        }
    }

    fn is_paused(&self) -> bool {
        match self {
            Self::Replay(driver) => driver.is_paused(),
            Self::Live(driver) => driver.is_paused(),
        }
    }

    fn toggle_pause(&mut self) {
        match self {
            Self::Replay(driver) => driver.toggle_pause(),
            Self::Live(driver) => driver.toggle_pause(),
        }
    }

    fn total_epochs(&self) -> usize {
        match self {
            Self::Replay(driver) => driver.len(),
            Self::Live(driver) => driver.len(),
        }
    }

    fn status_text(&self) -> String {
        match self {
            Self::Replay(driver) => driver.status_text(),
            Self::Live(driver) => driver.status_text(),
        }
    }

    fn stream_health_text(&self) -> String {
        match self {
            Self::Replay(_) => String::new(),
            Self::Live(driver) => driver.stream_health_text(),
        }
    }
}

struct TerminalSession {
    terminal: Terminal<CrosstermBackend<std::io::Stdout>>,
}

impl TerminalSession {
    fn enter() -> Result<Self> {
        install_panic_hook();
        enable_raw_mode().context("enable terminal raw mode")?;
        let mut stdout = io::stdout();
        if let Err(error) = execute!(stdout, EnterAlternateScreen, Hide) {
            let _ = disable_raw_mode();
            return Err(error).context("enter alternate screen");
        }
        let backend = CrosstermBackend::new(stdout);
        let mut terminal = match Terminal::new(backend) {
            Ok(terminal) => terminal,
            Err(error) => {
                restore_terminal_for_panic();
                return Err(error).context("create terminal");
            }
        };
        if let Err(error) = terminal.clear() {
            let _ = disable_raw_mode();
            let _ = execute!(terminal.backend_mut(), LeaveAlternateScreen, Show);
            return Err(error).context("clear terminal");
        }
        Ok(Self { terminal })
    }

    fn draw<F>(&mut self, draw: F) -> io::Result<()>
    where
        F: FnOnce(&mut Frame),
    {
        self.terminal.draw(draw).map(|_| ())
    }
}

impl Drop for TerminalSession {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(self.terminal.backend_mut(), LeaveAlternateScreen, Show);
        let _ = self.terminal.show_cursor();
    }
}

fn install_panic_hook() {
    static HOOK: Once = Once::new();
    HOOK.call_once(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            restore_terminal_for_panic();
            previous(info);
        }));
    });
}

fn restore_terminal_for_panic() {
    let _ = disable_raw_mode();
    let mut stdout = io::stdout();
    let _ = execute!(stdout, LeaveAlternateScreen, Show);
}

struct ReplayDriver {
    nav: BroadcastEphemeris,
    epochs: Vec<sidereon::positioning::RinexSppEpochInputs>,
    timeline: ReplayTimeline,
}

impl ReplayDriver {
    fn from_files(obs_path: &Path, nav_path: &Path, speed: f64, paused: bool) -> Result<Self> {
        validate_speed(speed)?;
        let obs = sidereon::load_rinex_obs(obs_path)
            .with_context(|| format!("load OBS {}", obs_path.display()))?;
        let nav = sidereon::load_rinex_nav(nav_path)
            .with_context(|| format!("load NAV {}", nav_path.display()))?;
        let options =
            RinexSppOptions::default_for(&obs).context("build default RINEX SPP options")?;
        let epochs = sidereon::spp_inputs_from_rinex_obs(&obs, &nav, &options)
            .context("assemble RINEX SPP inputs")?;
        if epochs.is_empty() {
            bail!("RINEX OBS has no replayable SPP epochs");
        }
        let epoch_times_s = epochs
            .iter()
            .map(|epoch| epoch.inputs.t_rx_j2000_s)
            .collect();
        Ok(Self {
            nav,
            epochs,
            timeline: ReplayTimeline::new(epoch_times_s, speed, paused)?,
        })
    }

    fn len(&self) -> usize {
        self.epochs.len()
    }

    fn speed(&self) -> f64 {
        self.timeline.speed()
    }

    fn is_paused(&self) -> bool {
        self.timeline.is_paused()
    }

    fn toggle_pause(&mut self) {
        self.timeline.set_paused(!self.timeline.is_paused())
    }

    fn speed_up(&mut self) {
        self.timeline.speed_up()
    }

    fn speed_down(&mut self) {
        self.timeline.speed_down()
    }

    fn step_forward(&mut self) -> Result<Option<MonitorFrame>> {
        self.timeline
            .step_forward()
            .map(|index| self.frame_at(index))
            .transpose()
    }

    fn step_backward(&mut self) -> Result<Option<MonitorFrame>> {
        self.timeline
            .step_backward()
            .map(|index| self.frame_at(index))
            .transpose()
    }

    fn advance(&mut self, wall_delta: Duration) -> Result<Vec<MonitorFrame>> {
        self.timeline
            .advance_wall_time(wall_delta)
            .into_iter()
            .map(|index| self.frame_at(index))
            .collect()
    }

    fn frame_at(&self, replay_index: usize) -> Result<MonitorFrame> {
        let epoch = self
            .epochs
            .get(replay_index)
            .with_context(|| format!("replay index {replay_index} out of range"))?;
        let solution = sidereon::solve_spp_batch_serial(
            &self.nav,
            std::slice::from_ref(&epoch.inputs),
            true,
            SolvePolicy::default(),
        )
        .into_iter()
        .next()
        .context("missing SPP solve result")?;
        let satellites = satellite_snapshots(&self.nav, &epoch.inputs, solution.as_ref().ok());
        Ok(MonitorFrame::Replay(ReplayFrame {
            replay_index,
            raw_epoch: Some(epoch.epoch_index),
            epoch: epoch.epoch,
            is_live: false,
            observation_count: epoch.inputs.observations.len(),
            solution,
            satellites,
        }))
    }

    fn status_text(&self) -> String {
        if self.is_paused() {
            "paused".to_string()
        } else {
            "replay".to_string()
        }
    }
}

struct LiveDriver {
    nav: BroadcastEphemeris,
    options: RinexSppOptions,
    timeline_speed: f64,
    paused: bool,
    status: String,
    source: LiveSourceConfig,
    /// TLS settings for an `https://` caster; `None` connects with plain TCP.
    tls: Option<Arc<ClientConfig>>,
    clock: Box<dyn LiveClock>,
    connector: Box<dyn LiveConnector>,
    stream: Option<Box<dyn LiveConnection>>,
    ntrip_machine: Option<NtripClientMachine>,
    assembler: SsrStreamAssembler,
    mapper: RtcmEpochMapper,
    epoch_buffer: Vec<MsmMessage>,
    reconnect_attempts: usize,
    /// Monotonic time at which the next reconnect may start.
    pending_reconnect_at: Option<Duration>,
    total_frames: usize,
    /// Frames the RTCM reader refused (truncated or malformed bodies, and
    /// departures from the format), counted rather than dropped.
    rtcm_errors: usize,
    /// The most recent refusal, shown in the connection status.
    last_rtcm_error: Option<String>,
    gga_fixed: Option<FixedGgaPosition>,
    /// The GGA fields of the most recent epoch, `None` when that epoch did not
    /// solve or none has been solved.
    gga_fix: Option<GgaFix>,
}

impl LiveDriver {
    fn from_ntrip(
        nav_path: &Path,
        speed: f64,
        paused: bool,
        input: NtripConfigInput,
        io: LiveIo,
    ) -> Result<Self> {
        let nav = sidereon::load_rinex_nav(nav_path)
            .with_context(|| format!("load NAV {}", nav_path.display()))?;
        let mapper = RtcmEpochMapper::new(&nav);
        let gga_fixed = input.gga_fixed;
        let host = input.host.clone();
        let port = input.port;
        let mount = input.mount.clone();
        let user = input.user.clone();
        let pass = input.pass.clone();
        let options =
            RinexSppOptions::new(SignalPolicy::default_for(3.05)?).with_initial_guess([0.0; 4]);
        let credentials = if user.is_empty() || pass.is_empty() {
            None
        } else {
            Some(NtripCredentials {
                username: user,
                password: pass,
            })
        };
        let mut ntrip_config = NtripConfig::default();
        ntrip_config.host = transport::host_without_zone(&host).into_owned();
        ntrip_config.port = port;
        ntrip_config.mountpoint = mount;
        ntrip_config.version = NtripVersion::Rev2;
        ntrip_config.credentials = credentials;
        ntrip_config.user_agent_product = format!("sidereon/{}", env!("CARGO_PKG_VERSION"));
        ntrip_config.gga_interval_s = Some(NTRIP_GGA_INTERVAL_S);
        let machine = NtripClientMachine::new(ntrip_config);
        let tls = match input.transport {
            Transport::Tls => Some(transport::tls_client_config(transport::mozilla_roots())?),
            Transport::Plain => None,
        };
        Ok(Self {
            nav,
            options,
            timeline_speed: speed,
            paused,
            status: "disconnected".to_string(),
            source: LiveSourceConfig::Ntrip(input),
            tls,
            clock: io.clock,
            connector: io.connector,
            stream: None,
            ntrip_machine: Some(machine),
            assembler: SsrStreamAssembler::with_policy(RtcmPolicy::Lenient),
            mapper,
            epoch_buffer: Vec::new(),
            reconnect_attempts: 0,
            pending_reconnect_at: None,
            total_frames: 0,
            rtcm_errors: 0,
            last_rtcm_error: None,
            gga_fixed,
            gga_fix: None,
        })
    }

    fn from_tcp(
        nav_path: &Path,
        speed: f64,
        paused: bool,
        input: TcpConfigInput,
        io: LiveIo,
    ) -> Result<Self> {
        let nav = sidereon::load_rinex_nav(nav_path)
            .with_context(|| format!("load NAV {}", nav_path.display()))?;
        let mapper = RtcmEpochMapper::new(&nav);
        let options =
            RinexSppOptions::new(SignalPolicy::default_for(3.05)?).with_initial_guess([0.0; 4]);
        Ok(Self {
            nav,
            options,
            timeline_speed: speed,
            paused,
            status: "disconnected".to_string(),
            source: LiveSourceConfig::Tcp(input),
            tls: None,
            clock: io.clock,
            connector: io.connector,
            stream: None,
            ntrip_machine: None,
            assembler: SsrStreamAssembler::with_policy(RtcmPolicy::Lenient),
            mapper,
            epoch_buffer: Vec::new(),
            reconnect_attempts: 0,
            pending_reconnect_at: None,
            total_frames: 0,
            rtcm_errors: 0,
            last_rtcm_error: None,
            gga_fixed: None,
            gga_fix: None,
        })
    }

    fn len(&self) -> usize {
        self.total_frames
    }

    fn speed(&self) -> f64 {
        self.timeline_speed
    }

    fn is_paused(&self) -> bool {
        self.paused
    }

    fn toggle_pause(&mut self) {
        self.paused = !self.paused;
    }

    fn status_text(&self) -> String {
        self.status.clone()
    }

    /// The RTCM stream counters: frames refused, CRC-24Q failures and
    /// departures from the format read under the lenient policy, with the
    /// latest refusal; then the MSM epochs not placed on GPS time, with the
    /// latest reason. Empty while the stream reads cleanly and every epoch is
    /// placed.
    fn stream_health_text(&self) -> String {
        let diagnostics = self.assembler.diagnostics();
        let crc_failures = diagnostics.crc_failures;
        let departures = diagnostics.departures.len();
        let mut parts = Vec::new();
        if self.rtcm_errors != 0 || crc_failures != 0 || departures != 0 {
            let mut text = format!(
                "rtcm errors {} | crc failures {crc_failures} | departures {departures}",
                self.rtcm_errors
            );
            if let Some(error) = &self.last_rtcm_error {
                text.push_str(&format!(" | last: {error}"));
            }
            parts.push(text);
        }
        let unplaced = self.mapper.unplaced();
        if unplaced != 0 {
            let mut text = format!("unplaced epochs {unplaced}");
            if let Some(error) = self.mapper.last_unplaced() {
                text.push_str(&format!(" | last: {error}"));
            }
            parts.push(text);
        }
        parts.join(" | ")
    }

    /// Queue an MSM message for the epoch solve, or count and keep a refused
    /// frame's error for the status line.
    fn absorb_parsed(&mut self, parsed: sidereon_core::Result<Message>) {
        match parsed {
            Ok(Message::Msm(message)) => self.epoch_buffer.push(message),
            Ok(_) => {}
            Err(error) => {
                self.rtcm_errors = self.rtcm_errors.saturating_add(1);
                self.last_rtcm_error = Some(error.to_string());
            }
        }
    }

    fn maybe_reconnect(&mut self) -> Result<()> {
        if self.stream.is_some() {
            return Ok(());
        }
        if let Some(at) = self.pending_reconnect_at {
            if self.clock.monotonic() < at {
                return Ok(());
            }
        }
        self.connect()
    }

    fn schedule_reconnect(&mut self, reason: impl std::fmt::Display) {
        self.stream = None;
        self.reconnect_attempts = self.reconnect_attempts.saturating_add(1);
        let mut delay = Duration::from_millis(500);
        for _ in 0..self.reconnect_attempts.min(6) {
            delay = delay.saturating_mul(2);
        }
        self.pending_reconnect_at = Some(self.clock.monotonic().saturating_add(delay));
        self.status = format!("reconnecting: {}", reason);
    }

    /// Opens the source with its transport. For NTRIP the request is built
    /// first, so a configuration error never reaches the network, and it is
    /// written only once the connection, and for `https://` the verified TLS
    /// handshake, has succeeded. Each connection reads its response afresh
    /// and restarts GGA pacing.
    fn connect(&mut self) -> Result<()> {
        let request = match &self.source {
            LiveSourceConfig::Ntrip(_) => {
                let Some(machine) = &mut self.ntrip_machine else {
                    bail!("missing ntrip machine");
                };
                // Each connection parses a new response and restarts GGA
                // pacing, so the first sentence goes out as soon as this
                // caster accepts the stream.
                machine.reset();
                Some(
                    machine
                        .connection_request()
                        .context("build ntrip request")?,
                )
            }
            LiveSourceConfig::Tcp(_) => None,
        };
        let (host, port) = match &self.source {
            LiveSourceConfig::Ntrip(config) => (config.host.as_str(), config.port),
            LiveSourceConfig::Tcp(config) => (config.host.as_str(), config.port),
        };
        let mut stream = self.connector.connect(host, port, self.tls.clone())?;
        match &self.source {
            LiveSourceConfig::Ntrip(_) => {
                let request = request.context("missing ntrip request")?;
                stream.write_all(&request).context("send ntrip request")?;
                self.status = "ntrip connecting".to_string();
            }
            LiveSourceConfig::Tcp(_) => {
                self.status = "tcp connected".to_string();
            }
        }
        self.stream = Some(stream);
        self.reconnect_attempts = 0;
        self.pending_reconnect_at = None;
        Ok(())
    }

    fn poll_live(&mut self) -> Result<Vec<MonitorFrame>> {
        if self.paused {
            return Ok(Vec::new());
        }
        if self.stream.is_none() {
            self.maybe_reconnect()?;
        }
        let Some(stream) = self.stream.as_mut() else {
            return Ok(Vec::new());
        };

        let mut chunk = vec![0u8; READ_CHUNK];
        let read = match stream.read(&mut chunk) {
            Ok(0) => {
                self.schedule_reconnect("stream ended");
                return Ok(Vec::new());
            }
            Ok(size) => size,
            // Nothing arrived within the read timeout.
            Err(error) if matches!(error.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => 0,
            Err(error) => {
                self.schedule_reconnect(error.to_string());
                return Ok(Vec::new());
            }
        };
        chunk.truncate(read);
        self.ingest(&chunk)
    }

    /// Passes received bytes, empty after an idle read, through the NTRIP
    /// response parser and the RTCM reader and solves the completed epochs.
    /// A due GGA sentence is sent before the solve, so a caster that waits for
    /// a position before streaming gets it as soon as it accepts, and again
    /// after the solve with the new epoch's fields.
    fn ingest(&mut self, chunk: &[u8]) -> Result<Vec<MonitorFrame>> {
        let payloads = match &self.source {
            LiveSourceConfig::Ntrip(_) => self.process_ntrip_bytes(chunk)?,
            LiveSourceConfig::Tcp(_) if chunk.is_empty() => Vec::new(),
            LiveSourceConfig::Tcp(_) => vec![chunk.to_vec()],
        };
        self.service_gga()?;

        for payload in payloads {
            for parsed in self.assembler.push(&payload) {
                self.absorb_parsed(parsed);
            }
        }

        if self.epoch_buffer.is_empty() {
            return Ok(Vec::new());
        }

        let messages = core::mem::take(&mut self.epoch_buffer);
        let frames = self.solve_rtcm_epoch_messages(messages)?;
        self.service_gga()?;
        Ok(frames)
    }

    fn process_ntrip_bytes(&mut self, chunk: &[u8]) -> Result<Vec<Vec<u8>>> {
        let Some(machine) = &mut self.ntrip_machine else {
            bail!("missing ntrip machine");
        };
        let mut payloads = Vec::new();
        if chunk.is_empty() {
            return Ok(payloads);
        }
        for event in machine.push(chunk) {
            match event {
                NtripEvent::Connected(_) => {
                    self.status = "streaming".to_string();
                }
                NtripEvent::Payload(payload) => payloads.push(payload),
                NtripEvent::Sourcetable(_) => {
                    self.status = "sourcetable".to_string();
                }
                NtripEvent::StreamEnded | NtripEvent::StreamCorrupted { .. } => {
                    self.schedule_reconnect("stream corrupted");
                }
                NtripEvent::Rejected(rejection) => {
                    self.schedule_reconnect(format!("rejected: {rejection:?}"));
                }
            }
        }
        Ok(payloads)
    }

    fn solve_rtcm_epoch_messages(
        &mut self,
        messages: Vec<MsmMessage>,
    ) -> Result<Vec<MonitorFrame>> {
        let epochs = sidereon::spp_inputs_from_rtcm_msm(
            &messages,
            &self.nav,
            &self.options,
            |system, raw| self.mapper.map_epoch(system, raw),
        )
        .context("convert RTCM MSM stream")?;

        let mut frames = Vec::new();
        for epoch in epochs {
            let mut solved = sidereon::solve_spp_batch_serial(
                &self.nav,
                std::slice::from_ref(&epoch.inputs),
                true,
                SolvePolicy::default(),
            )
            .into_iter();
            let solve_result = solved.next().context("missing solve result")?;

            self.total_frames = self.total_frames.saturating_add(1);
            self.gga_fix = GgaFix::from_solution(&solve_result);

            let satellites =
                satellite_snapshots(&self.nav, &epoch.inputs, solve_result.as_ref().ok());
            frames.push(MonitorFrame::Replay(ReplayFrame {
                replay_index: epoch.epoch_index,
                raw_epoch: Some(epoch.epoch_index),
                epoch: epoch.epoch,
                is_live: true,
                observation_count: epoch.inputs.observations.len(),
                solution: solve_result,
                satellites,
            }));
        }

        Ok(frames)
    }

    /// Sends the GGA sentence the caster is due on an NTRIP stream: on the
    /// first call after the caster accepts the stream, then once the
    /// monotonic clock has advanced the GGA interval. Paced by monotonic time;
    /// the sentence carries the wall clock's UTC time of day. Nothing is sent
    /// on a raw TCP source, before the caster accepts, or without a fixed
    /// position or solved epoch.
    fn service_gga(&mut self) -> Result<()> {
        let (Some(machine), Some(stream)) = (self.ntrip_machine.as_mut(), self.stream.as_mut())
        else {
            return Ok(());
        };
        let Some(position) = gga_position(self.gga_fixed, self.gga_fix.as_ref()) else {
            return Ok(());
        };
        let now_s = self.clock.monotonic().as_secs_f64();
        let utc_s = utc_seconds_of_day(self.clock.utc());
        write_due_gga(machine, stream.as_mut(), now_s, &position, utc_s)?;
        Ok(())
    }

    #[cfg(test)]
    fn poll_from_reader<R: Read>(&mut self, reader: &mut R) -> Result<Vec<MonitorFrame>> {
        let mut chunk = vec![0u8; READ_CHUNK];
        let read = match reader.read(&mut chunk) {
            Ok(0) => return Ok(Vec::new()),
            Ok(size) => size,
            Err(error) => {
                self.schedule_reconnect(error.to_string());
                return Ok(Vec::new());
            }
        };
        chunk.truncate(read);
        self.ingest(&chunk)
    }
}

/// The GGA fields of a solved epoch.
#[derive(Clone, Copy, Debug, PartialEq)]
struct GgaFix {
    /// Geodetic latitude, degrees.
    lat_deg: f64,
    /// Geodetic longitude, degrees east.
    lon_deg: f64,
    /// Ellipsoidal height, metres.
    height_m: f64,
    /// Satellites used in the solve, at most 99.
    satellites: u8,
    /// Horizontal DOP, `None` when the solve has no finite DOP.
    hdop: Option<f64>,
}

impl GgaFix {
    /// The fields of `solution`, or `None` for a failed solve or one without
    /// a geodetic position.
    fn from_solution(solution: &sidereon::Result<ReceiverSolution>) -> Option<Self> {
        let solution = solution.as_ref().ok()?;
        let geodetic = solution.geodetic?;
        let used = solution
            .used_sats
            .len()
            .min(usize::from(GGA_MAX_SATELLITES));
        Some(Self {
            lat_deg: rad_to_deg(geodetic.lat_rad),
            lon_deg: rad_to_deg(geodetic.lon_rad),
            height_m: geodetic.height_m,
            satellites: u8::try_from(used).unwrap_or(GGA_MAX_SATELLITES),
            hdop: solution
                .dop
                .as_ref()
                .map(|dop| dop.hdop)
                .filter(|hdop| hdop.is_finite() && *hdop >= 0.0),
        })
    }
}

/// The position and metadata of the GGA sentence sent to an NTRIP caster.
///
/// A fixed position is sent with the coordinates as given. A solved epoch
/// supplies its height, the number of satellites it used and its horizontal
/// DOP, and its latitude and longitude when no fixed position is set. A field
/// without a measurement carries a placeholder: height 0 m, 10 satellites and
/// HDOP 1.0 for a fixed position before or without a solved epoch, and HDOP
/// 1.0 for a solve without DOP. Fix quality is 1 (GPS SPS) throughout. With
/// neither a fixed position nor a solved epoch there is no sentence.
fn gga_position(fixed: Option<FixedGgaPosition>, fix: Option<&GgaFix>) -> Option<GgaPosition> {
    match (fixed, fix) {
        (None, None) => None,
        (Some(fixed), None) => Some(GgaPosition {
            lat_deg: fixed.lat_deg,
            lon_deg: fixed.lon_deg,
            height_m: GGA_PLACEHOLDER_HEIGHT_M,
            fix_quality: GGA_FIX_QUALITY,
            num_satellites: GGA_PLACEHOLDER_SATELLITES,
            hdop: GGA_PLACEHOLDER_HDOP,
        }),
        (fixed, Some(fix)) => Some(GgaPosition {
            lat_deg: fixed.map_or(fix.lat_deg, |fixed| fixed.lat_deg),
            lon_deg: fixed.map_or(fix.lon_deg, |fixed| fixed.lon_deg),
            height_m: fix.height_m,
            fix_quality: GGA_FIX_QUALITY,
            num_satellites: fix.satellites,
            hdop: fix.hdop.unwrap_or(GGA_PLACEHOLDER_HDOP),
        }),
    }
}

/// UTC seconds of day of the wall-clock time `time`, in [0, 86400). The
/// wall clock counts no leap seconds, so a leap second repeats or smears a
/// second of the day as the clock does.
fn utc_seconds_of_day(time: SystemTime) -> f64 {
    const DAY_NS: u128 = 86_400 * 1_000_000_000;
    let ns_of_day = match time.duration_since(UNIX_EPOCH) {
        Ok(after) => after.as_nanos() % DAY_NS,
        Err(before) => (DAY_NS - before.duration().as_nanos() % DAY_NS) % DAY_NS,
    };
    let ns_of_day = u64::try_from(ns_of_day).expect("nanoseconds of a day fit u64");
    Duration::from_nanos(ns_of_day).as_secs_f64()
}

/// Writes the GGA sentence `machine` reports due to `stream`. Returns whether
/// a sentence was written. Formatter errors for an invalid position or time,
/// and write failures, are returned as errors.
fn write_due_gga<W: Write + ?Sized>(
    machine: &mut NtripClientMachine,
    stream: &mut W,
    now_s: f64,
    position: &GgaPosition,
    utc_seconds_of_day: f64,
) -> Result<bool> {
    let Some(sentence) = machine
        .try_gga_message(now_s, position, utc_seconds_of_day)
        .context("format NTRIP GGA sentence")?
    else {
        return Ok(false);
    };
    stream
        .write_all(&sentence)
        .context("send NTRIP GGA sentence")?;
    Ok(true)
}

#[derive(Debug)]
enum MonitorFrame {
    Replay(ReplayFrame),
}

#[derive(Debug)]
struct ReplayFrame {
    replay_index: usize,
    raw_epoch: Option<usize>,
    epoch: ObsEpochTime,
    is_live: bool,
    observation_count: usize,
    solution: sidereon::Result<ReceiverSolution>,
    satellites: Vec<SatelliteSnapshot>,
}

fn validate_speed(speed: f64) -> Result<()> {
    if !speed.is_finite() || speed <= 0.0 {
        bail!("--speed must be a finite positive multiplier");
    }
    Ok(())
}

#[derive(Debug)]
pub(crate) struct ReplayTimeline {
    epoch_times_s: Vec<f64>,
    current_index: Option<usize>,
    accumulated_replay_s: f64,
    speed: f64,
    paused: bool,
}

impl ReplayTimeline {
    fn new(epoch_times_s: Vec<f64>, speed: f64, paused: bool) -> Result<Self> {
        validate_speed(speed)?;
        if epoch_times_s.is_empty() {
            bail!("replay timeline requires at least one epoch");
        }
        if epoch_times_s.iter().any(|value| !value.is_finite()) {
            bail!("replay timeline contains non-finite epoch time");
        }
        Ok(Self {
            epoch_times_s,
            current_index: None,
            accumulated_replay_s: 0.0,
            speed,
            paused,
        })
    }

    fn speed(&self) -> f64 {
        self.speed
    }

    fn is_paused(&self) -> bool {
        self.paused
    }

    fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
        self.accumulated_replay_s = 0.0;
    }

    fn speed_up(&mut self) {
        self.speed = (self.speed * 2.0).min(MAX_SPEED);
    }

    fn speed_down(&mut self) {
        self.speed = (self.speed / 2.0).max(MIN_SPEED);
    }

    fn step_forward(&mut self) -> Option<usize> {
        let next = self.current_index.map_or(0, |index| index + 1);
        if next >= self.epoch_times_s.len() {
            return None;
        }
        self.current_index = Some(next);
        self.accumulated_replay_s = 0.0;
        Some(next)
    }

    fn step_backward(&mut self) -> Option<usize> {
        let current = self.current_index?;
        let previous = current.checked_sub(1)?;
        self.current_index = Some(previous);
        self.accumulated_replay_s = 0.0;
        Some(previous)
    }

    fn advance_wall_time(&mut self, wall_delta: Duration) -> Vec<usize> {
        if self.paused {
            return Vec::new();
        }
        let mut emitted = Vec::new();
        if self.current_index.is_none() {
            self.current_index = Some(0);
            emitted.push(0);
        }
        self.accumulated_replay_s += wall_delta.as_secs_f64() * self.speed;

        while emitted.len() < MAX_ADVANCE_FRAMES_PER_TICK {
            let Some(current) = self.current_index else {
                break;
            };
            let next = current + 1;
            if next >= self.epoch_times_s.len() {
                break;
            }
            let gap_s = (self.epoch_times_s[next] - self.epoch_times_s[current]).max(0.0);
            if gap_s > self.accumulated_replay_s {
                break;
            }
            self.accumulated_replay_s -= gap_s;
            self.current_index = Some(next);
            emitted.push(next);
        }
        emitted
    }
}

#[derive(Debug)]
struct TuiState {
    obs_label: String,
    nav_label: String,
    total_epochs: usize,
    current_replay_epoch: Option<usize>,
    current_raw_epoch: Option<usize>,
    observation_count: usize,
    epoch_time: String,
    status: String,
    connection_status: String,
    /// RTCM stream counters and the latest refusal, empty while the stream
    /// reads cleanly; rendered beside the connection status.
    stream_health: String,
    speed: f64,
    paused: bool,
    lat_deg: Option<f64>,
    lon_deg: Option<f64>,
    height_m: Option<f64>,
    bounds: ErrorBounds,
    satellites: Vec<SatelliteSnapshot>,
    origin: Option<ConvergenceOrigin>,
    latest_horizontal_m: Option<f64>,
    convergence_m: VecDeque<f64>,
}

impl TuiState {
    fn new(
        obs_label: &str,
        nav_label: &str,
        total_epochs: usize,
        speed: f64,
        paused: bool,
    ) -> Self {
        Self {
            obs_label: obs_label.to_string(),
            nav_label: nav_label.to_string(),
            total_epochs,
            current_replay_epoch: None,
            current_raw_epoch: None,
            observation_count: 0,
            epoch_time: "n/a".to_string(),
            status: "ready".to_string(),
            connection_status: "ready".to_string(),
            stream_health: String::new(),
            speed,
            paused,
            lat_deg: None,
            lon_deg: None,
            height_m: None,
            bounds: ErrorBounds::empty(),
            satellites: Vec::new(),
            origin: None,
            latest_horizontal_m: None,
            convergence_m: VecDeque::new(),
        }
    }

    fn set_speed(&mut self, speed: f64) {
        self.speed = speed;
    }

    fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
    }

    fn apply_frame(&mut self, frame: &MonitorFrame) {
        match frame {
            MonitorFrame::Replay(frame) => {
                self.current_replay_epoch = Some(frame.replay_index + 1);
                self.current_raw_epoch = frame.raw_epoch;
                self.observation_count = frame.observation_count;
                self.epoch_time = if frame.is_live {
                    format_epoch_with_second(
                        frame.epoch,
                        format_args!("{:06.3}", frame.epoch.second),
                    )
                } else {
                    format_epoch(frame.epoch)
                };
                self.satellites = frame.satellites.clone();
                match &frame.solution {
                    Ok(solution) => {
                        self.status = if solution.metadata.converged {
                            "solved".to_string()
                        } else {
                            "not converged".to_string()
                        };
                        self.lat_deg = solution.geodetic.map(|geo| rad_to_deg(geo.lat_rad));
                        self.lon_deg = solution.geodetic.map(|geo| rad_to_deg(geo.lon_rad));
                        self.height_m = solution.geodetic.map(|geo| geo.height_m);
                        self.bounds = ErrorBounds::from_solution(solution);
                        self.push_convergence(solution);
                    }
                    Err(error) => {
                        self.status = format!("error: {error}");
                        self.lat_deg = None;
                        self.lon_deg = None;
                        self.height_m = None;
                        self.bounds = ErrorBounds::empty();
                    }
                }
            }
        }
    }

    fn push_convergence(&mut self, solution: &ReceiverSolution) {
        let ecef = solution.position.as_array();
        if self.origin.is_none() {
            if let Some(geo) = solution.geodetic {
                self.origin = Some(ConvergenceOrigin { ecef, geo });
            }
        }
        let Some(origin) = self.origin else {
            return;
        };
        let delta = [
            ecef[0] - origin.ecef[0],
            ecef[1] - origin.ecef[1],
            ecef[2] - origin.ecef[2],
        ];
        let enu = sidereon::dop::ecef_to_enu_rotation(origin.geo.lat_rad, origin.geo.lon_rad);
        let east_m = dot(delta, enu[0]);
        let north_m = dot(delta, enu[1]);
        let horizontal_m = libm::hypot(east_m, north_m);
        self.latest_horizontal_m = Some(horizontal_m);
        if self.convergence_m.len() == CONVERGENCE_SAMPLES {
            self.convergence_m.pop_front();
        }
        self.convergence_m.push_back(horizontal_m);
    }
}

#[derive(Clone, Copy, Debug)]
struct ConvergenceOrigin {
    ecef: [f64; 3],
    geo: sidereon::Wgs84Geodetic,
}

#[derive(Debug, Clone)]
struct ErrorBounds {
    cep_m: Option<f64>,
    r95_m: Option<f64>,
    vertical_95_m: Option<f64>,
    sigma_e_m: Option<f64>,
    sigma_n_m: Option<f64>,
    sigma_u_m: Option<f64>,
}

impl ErrorBounds {
    fn empty() -> Self {
        Self {
            cep_m: None,
            r95_m: None,
            vertical_95_m: None,
            sigma_e_m: None,
            sigma_n_m: None,
            sigma_u_m: None,
        }
    }

    fn from_solution(solution: &ReceiverSolution) -> Self {
        let metrics = metrics_from_position_covariance(&solution.position_covariance).ok();
        let vertical_95_m = metrics.as_ref().and_then(|_metrics| {
            vertical_radius_at(solution.position_covariance.enu_m2[2][2], 0.95).ok()
        });
        match (metrics, vertical_95_m) {
            (Some(metrics), Some(vertical_95_m)) => Self {
                cep_m: Some(metrics.cep_m.radius_m),
                r95_m: Some(metrics.r95_m.radius_m),
                vertical_95_m: Some(vertical_95_m),
                sigma_e_m: Some(metrics.sigma_e_m),
                sigma_n_m: Some(metrics.sigma_n_m),
                sigma_u_m: Some(metrics.sigma_u_m),
            },
            _ => Self::empty(),
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct SatelliteSnapshot {
    id: String,
    elevation_deg: Option<f64>,
    azimuth_deg: Option<f64>,
    used: bool,
}

fn satellite_snapshots(
    source: &dyn ObservableEphemerisSource,
    inputs: &SolveInputs,
    solution: Option<&ReceiverSolution>,
) -> Vec<SatelliteSnapshot> {
    let used: BTreeSet<sidereon::GnssSatelliteId> = solution
        .map(|solution| solution.used_sats.iter().copied().collect())
        .unwrap_or_default();
    let receiver_ecef = solution
        .map(|solution| solution.position.as_array())
        .unwrap_or([
            inputs.initial_guess[0],
            inputs.initial_guess[1],
            inputs.initial_guess[2],
        ]);

    inputs
        .observations
        .iter()
        .map(|observation| {
            let (azimuth_deg, elevation_deg) = predict(
                source,
                observation.satellite_id,
                receiver_ecef,
                inputs.t_rx_j2000_s,
                {
                    let mut options = PredictOptions::default();
                    options.carrier_hz = F_L1_HZ;
                    options.light_time = true;
                    options.sagnac = true;
                    options
                },
            )
            .map_or((None, None), |prediction| {
                (Some(prediction.azimuth_deg), Some(prediction.elevation_deg))
            });
            SatelliteSnapshot {
                id: observation.satellite_id.to_string(),
                elevation_deg,
                azimuth_deg,
                used: used.contains(&observation.satellite_id),
            }
        })
        .collect()
}

fn dot(left: [f64; 3], right: [f64; 3]) -> f64 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

fn render(frame: &mut Frame, state: &TuiState) {
    let root = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(9), Constraint::Min(12)])
        .split(frame.area());
    let top = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(62), Constraint::Percentage(38)])
        .split(root[0]);
    let bottom = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(62), Constraint::Percentage(38)])
        .split(root[1]);

    render_solution(frame, top[0], state);
    render_bounds(frame, top[1], state);
    render_satellites(frame, bottom[0], state);
    render_convergence(frame, bottom[1], state);
}

fn render_solution(frame: &mut Frame, area: Rect, state: &TuiState) {
    let epoch = state
        .current_replay_epoch
        .map(|epoch| format!("{epoch}/{}", state.total_epochs))
        .unwrap_or_else(|| format!("0/{}", state.total_epochs));
    let raw_epoch = state
        .current_raw_epoch
        .map(|epoch| epoch.to_string())
        .unwrap_or_else(|| "n/a".to_string());
    let lines = vec![
        Line::from(vec![
            Span::styled("time ", label_style()),
            Span::raw(state.epoch_time.clone()),
            Span::raw("   "),
            Span::styled("epoch ", label_style()),
            Span::raw(epoch),
            Span::raw("   "),
            Span::styled("raw ", label_style()),
            Span::raw(raw_epoch),
        ]),
        Line::from(vec![
            Span::styled("status ", label_style()),
            Span::styled(state.status.clone(), status_style(&state.status)),
        ]),
        Line::from(vec![
            Span::styled("conn ", label_style()),
            Span::styled(
                state.connection_status.clone(),
                status_style(&state.connection_status),
            ),
            Span::raw(if state.stream_health.is_empty() {
                ""
            } else {
                "  "
            }),
            Span::styled(
                state.stream_health.clone(),
                Style::default().fg(Color::Yellow),
            ),
        ]),
        Line::from(vec![
            Span::styled("lat ", label_style()),
            Span::raw(format_optional_deg(state.lat_deg)),
            Span::raw("   "),
            Span::styled("lon ", label_style()),
            Span::raw(format_optional_deg(state.lon_deg)),
            Span::raw("   "),
            Span::styled("height ", label_style()),
            Span::raw(format_optional_m(state.height_m)),
        ]),
        Line::from(vec![
            Span::styled("obs ", label_style()),
            Span::raw(state.obs_label.clone()),
        ]),
        Line::from(vec![
            Span::styled("nav ", label_style()),
            Span::raw(state.nav_label.clone()),
        ]),
        Line::from(vec![
            Span::styled("speed ", label_style()),
            Span::raw(format_speed(state.speed)),
            Span::raw("   "),
            Span::styled("paused ", label_style()),
            Span::raw(if state.paused { "yes" } else { "no" }),
            Span::raw("   "),
            Span::styled("observations ", label_style()),
            Span::raw(state.observation_count.to_string()),
        ]),
    ];
    let paragraph =
        Paragraph::new(lines).block(Block::default().title("Solution").borders(Borders::ALL));
    frame.render_widget(paragraph, area);
}

fn render_bounds(frame: &mut Frame, area: Rect, state: &TuiState) {
    let lines = vec![
        Line::from(vec![
            Span::styled("CEP ", label_style()),
            Span::raw(format_optional_m(state.bounds.cep_m)),
        ]),
        Line::from(vec![
            Span::styled("R95 ", label_style()),
            Span::raw(format_optional_m(state.bounds.r95_m)),
        ]),
        Line::from(vec![
            Span::styled("V95 ", label_style()),
            Span::raw(format_optional_m(state.bounds.vertical_95_m)),
        ]),
        Line::from(vec![
            Span::styled("sigma E ", label_style()),
            Span::raw(format_optional_m(state.bounds.sigma_e_m)),
        ]),
        Line::from(vec![
            Span::styled("sigma N ", label_style()),
            Span::raw(format_optional_m(state.bounds.sigma_n_m)),
        ]),
        Line::from(vec![
            Span::styled("sigma U ", label_style()),
            Span::raw(format_optional_m(state.bounds.sigma_u_m)),
        ]),
    ];
    let paragraph =
        Paragraph::new(lines).block(Block::default().title("Error Bounds").borders(Borders::ALL));
    frame.render_widget(paragraph, area);
}

fn render_satellites(frame: &mut Frame, area: Rect, state: &TuiState) {
    let rows = state.satellites.iter().map(|sat| {
        Row::new(vec![
            Cell::from(sat.id.clone()),
            Cell::from(format_optional_deg(sat.elevation_deg)),
            Cell::from(format_optional_deg(sat.azimuth_deg)),
            Cell::from(if sat.used { "yes" } else { "no" }),
        ])
    });
    let table = Table::new(
        rows,
        [
            Constraint::Length(8),
            Constraint::Length(12),
            Constraint::Length(12),
            Constraint::Length(8),
        ],
    )
    .header(
        Row::new(vec!["sat", "elevation", "azimuth", "used"]).style(
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        ),
    )
    .block(Block::default().title("Satellites").borders(Borders::ALL));
    frame.render_widget(table, area);
}

fn render_convergence(frame: &mut Frame, area: Rect, state: &TuiState) {
    let block = Block::default().title("Convergence").borders(Borders::ALL);
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let sections = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(3), Constraint::Min(1)])
        .split(inner);
    let latest = state
        .latest_horizontal_m
        .map(|value| format!("{value:.3} m"))
        .unwrap_or_else(|| "n/a".to_string());
    let sample_count = state.convergence_m.len();
    let paragraph = Paragraph::new(vec![
        Line::from(vec![
            Span::styled("latest horizontal scatter ", label_style()),
            Span::raw(latest),
        ]),
        Line::from(vec![
            Span::styled("samples ", label_style()),
            Span::raw(sample_count.to_string()),
        ]),
    ]);
    frame.render_widget(paragraph, sections[0]);

    let data = convergence_data(&state.convergence_m);
    let sparkline = Sparkline::default()
        .data(&data)
        .style(Style::default().fg(Color::Cyan));
    frame.render_widget(sparkline, sections[1]);
}

fn label_style() -> Style {
    Style::default()
        .fg(Color::Gray)
        .add_modifier(Modifier::BOLD)
}

fn status_style(status: &str) -> Style {
    if status == "solved" || status == "connected" || status == "streaming" {
        Style::default().fg(Color::Green)
    } else if status.starts_with("error") || status.starts_with("reconnecting") {
        Style::default().fg(Color::Red)
    } else {
        Style::default().fg(Color::Yellow)
    }
}

fn format_optional_deg(value: Option<f64>) -> String {
    value
        .map(|value| format!("{value:.3} deg"))
        .unwrap_or_else(|| "n/a".to_string())
}

fn format_optional_m(value: Option<f64>) -> String {
    value
        .map(|value| format!("{value:.3} m"))
        .unwrap_or_else(|| "n/a".to_string())
}

fn format_speed(speed: f64) -> String {
    if (speed.fract()).abs() < f64::EPSILON {
        format!("{speed:.0}x")
    } else {
        format!("{speed:.2}x")
    }
}

fn compact_path(path: &Path) -> String {
    path.file_name()
        .and_then(|name| name.to_str())
        .map(str::to_string)
        .unwrap_or_else(|| path.display().to_string())
}

fn convergence_data(values: &VecDeque<f64>) -> Vec<u64> {
    let max = values
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .fold(0.0_f64, f64::max);
    if max <= 0.0 {
        return vec![0; values.len().max(1)];
    }
    values
        .iter()
        .map(|value| ((*value / max) * 100.0).round().clamp(0.0, 100.0) as u64)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::backend::TestBackend;
    use sidereon::rtcm;
    use sidereon::GnssSystem;
    use sidereon_core::astro::angles::rad_to_deg_ref;
    use sidereon_core::ntrip::{format_gga, NtripState};
    use std::cell::{Cell, RefCell};
    use std::io::{Cursor, Error, ErrorKind, Read, Write};
    use std::rc::Rc;

    fn read_fixture(parts: &[&str]) -> std::path::PathBuf {
        let mut path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../sidereon-core/tests/fixtures");
        for part in parts {
            path.push(part);
        }
        path
    }

    #[test]
    fn timeline_advances_by_epoch_gap_and_speed() {
        let mut timeline =
            ReplayTimeline::new(vec![0.0, 30.0, 60.0], 10.0, false).expect("timeline");
        assert_eq!(timeline.advance_wall_time(Duration::from_secs(0)), vec![0]);
        assert!(timeline
            .advance_wall_time(Duration::from_millis(2900))
            .is_empty());
        assert_eq!(
            timeline.advance_wall_time(Duration::from_millis(100)),
            vec![1]
        );

        timeline.speed_up();
        assert_eq!(timeline.speed(), 20.0);
        assert!(timeline
            .advance_wall_time(Duration::from_millis(1499))
            .is_empty());
        assert_eq!(
            timeline.advance_wall_time(Duration::from_millis(1)),
            vec![2]
        );
    }

    #[test]
    fn timeline_steps_forward_and_backward_while_paused() {
        let mut timeline =
            ReplayTimeline::new(vec![10.0, 20.0, 30.0], 4.0, true).expect("timeline");
        assert!(timeline
            .advance_wall_time(Duration::from_secs(100))
            .is_empty());
        assert_eq!(timeline.step_forward(), Some(0));
        assert_eq!(timeline.step_forward(), Some(1));
        assert_eq!(timeline.step_backward(), Some(0));
        assert_eq!(timeline.step_backward(), None);
        timeline.speed_down();
        assert_eq!(timeline.speed(), 2.0);
    }

    #[test]
    fn timeline_caps_replay_work_per_tick() {
        let epochs = (0..64).map(|index| index as f64).collect();
        let mut timeline =
            ReplayTimeline::new(epochs, crate::tui::MAX_SPEED, false).expect("timeline");

        let first = timeline.advance_wall_time(Duration::from_secs(100));
        assert_eq!(first.len(), MAX_ADVANCE_FRAMES_PER_TICK);
        assert_eq!(first[0], 0);
        assert_eq!(first[MAX_ADVANCE_FRAMES_PER_TICK - 1], 7);

        let second = timeline.advance_wall_time(Duration::ZERO);
        assert_eq!(second.len(), MAX_ADVANCE_FRAMES_PER_TICK);
        assert_eq!(second[0], 8);
    }

    #[test]
    fn state_updates_from_fixture_replay_without_terminal() {
        let obs = read_fixture(&["obs", "ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx"]);
        let nav = read_fixture(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]);
        let mut driver = ReplayDriver::from_files(&obs, &nav, 10.0, true).expect("driver");
        let mut state = TuiState::new(
            &obs.display().to_string(),
            &nav.display().to_string(),
            driver.len(),
            driver.speed(),
            driver.is_paused(),
        );
        let frame = driver
            .step_forward()
            .expect("step result")
            .expect("first frame");
        state.apply_frame(&frame);

        assert_eq!(state.current_replay_epoch, Some(1));
        assert_eq!(state.status, "solved");
        assert!(state.lat_deg.expect("lat") > 50.0);
        assert!(state.bounds.cep_m.expect("CEP") > 0.0);
        assert!(state
            .satellites
            .iter()
            .any(|sat| sat.id == "G05" && sat.used));
        assert!(state
            .satellites
            .iter()
            .any(|sat| sat.elevation_deg.is_some() && sat.azimuth_deg.is_some()));
    }

    /// The trimmed ESBC observations labelled in UTC and BeiDou time replay the
    /// GPS-time file's instants: the same replay clock and solutions, with each
    /// frame keeping its file's own label.
    #[test]
    fn replay_of_equivalent_time_systems_solves_the_same_instants() {
        let obs = read_fixture(&["obs", "ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx"]);
        let nav = read_fixture(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]);
        let text = std::fs::read_to_string(&obs).expect("read ESBC observations");
        let relabel = |scale: &str, first: &str, last: &str, epoch0: &str, epoch1: &str| {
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
            let path = std::env::temp_dir().join(format!(
                "sidereon-replay-{}-{scale}.rnx",
                std::process::id()
            ));
            std::fs::write(&path, relabelled).expect("write relabelled observations");
            path
        };
        let utc = relabel(
            "UTC",
            "42.0000000",
            "12.0000000",
            "42.0000000",
            "12.0000000",
        );
        let bdt = relabel(
            "BDT",
            "46.0000000",
            "16.0000000",
            "46.0000000",
            "16.0000000",
        );
        let mut replays = Vec::new();
        for path in [&obs, &utc, &bdt] {
            let mut driver = ReplayDriver::from_files(path, &nav, 10.0, true).expect("driver");
            let mut frames = Vec::new();
            while let Some(MonitorFrame::Replay(frame)) = driver.step_forward().expect("frame") {
                let solution = frame.solution.expect("replay solve");
                frames.push((
                    frame.epoch,
                    solution.position.as_array().map(f64::to_bits),
                    solution.rx_clock_s.to_bits(),
                ));
            }
            let clock: Vec<u64> = driver
                .epochs
                .iter()
                .map(|epoch| epoch.inputs.t_rx_j2000_s.to_bits())
                .collect();
            replays.push((frames, clock));
        }
        std::fs::remove_file(utc).expect("remove UTC observations");
        std::fs::remove_file(bdt).expect("remove BDT observations");
        let (gps, gps_clock) = &replays[0];
        assert_eq!(gps.len(), 2);
        let mut labels = Vec::new();
        for (frames, clock) in &replays {
            assert_eq!(clock, gps_clock);
            assert_eq!(frames.len(), gps.len());
            for (frame, gps_frame) in frames.iter().zip(gps) {
                assert_eq!((frame.1, frame.2), (gps_frame.1, gps_frame.2));
                labels.push((frame.0.hour, frame.0.minute, frame.0.second.to_bits()));
            }
        }
        labels.sort_unstable();
        labels.dedup();
        assert_eq!(labels.len(), 6, "each file keeps its own labels");
    }

    #[test]
    fn replay_epoch_labels_keep_the_parsed_civil_second() {
        // Each epoch carries the records of the fixture's first epoch under a
        // new GPS label; three fixed fraction digits would print the labels
        // as 01.000, 01.000 and 60.000.
        let source = read_fixture(&["obs", "ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx"]);
        let nav = read_fixture(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]);
        let text = std::fs::read_to_string(&source).expect("ESBC observations");
        let first_epoch = text.find("\n>").expect("first epoch") + 1;
        let (header, body) = text.split_at(first_epoch);
        let records: Vec<_> = body
            .lines()
            .skip(1)
            .take_while(|line| !line.starts_with('>'))
            .collect();
        let mut relabelled = header.to_string();
        for label in ["01.0001000", "01.0002000", "59.9999000"] {
            relabelled.push_str(&format!(
                "> 2020 06 25 00 00 {label}  0{:3}\n",
                records.len()
            ));
            for record in &records {
                relabelled.push_str(record);
                relabelled.push('\n');
            }
        }
        let obs = std::env::temp_dir().join(format!(
            "sidereon-tui-test-{}-replay-civil-seconds.rnx",
            std::process::id()
        ));
        std::fs::write(&obs, relabelled).expect("write relabelled observations");

        let parsed = sidereon::load_rinex_obs(&obs).expect("relabelled observations");
        let seconds: Vec<_> = parsed
            .epochs()
            .iter()
            .map(|epoch| epoch.epoch.expect("epoch time").second.to_bits())
            .collect();
        let mut driver = ReplayDriver::from_files(&obs, &nav, 10.0, true).expect("driver");
        let mut state = TuiState::new(
            &obs.display().to_string(),
            &nav.display().to_string(),
            driver.len(),
            driver.speed(),
            driver.is_paused(),
        );
        let mut labels = Vec::new();
        for _ in 0..driver.len() {
            let frame = driver
                .step_forward()
                .expect("step result")
                .expect("replay frame");
            state.apply_frame(&frame);
            labels.push(state.epoch_time.clone());
        }
        std::fs::remove_file(&obs).expect("remove relabelled observations");

        assert_eq!(seconds.len(), 3);
        assert_eq!(
            labels,
            [
                "2020-06-25T00:00:01.0001",
                "2020-06-25T00:00:01.0002",
                "2020-06-25T00:00:59.9999",
            ]
        );
        for (label, second) in labels.iter().zip(seconds) {
            let printed = label.strip_prefix("2020-06-25T00:00:").expect("minute");
            assert_eq!(printed.parse::<f64>().unwrap().to_bits(), second);
        }

        let backend = TestBackend::new(100, 30);
        let mut terminal = Terminal::new(backend).expect("terminal");
        terminal.draw(|frame| render(frame, &state)).expect("draw");
        assert!(buffer_text(terminal.backend()).contains("2020-06-25T00:00:59.9999"));
    }

    #[test]
    fn rendering_smoke_test_has_panels_and_formatted_values() {
        let mut state = TuiState::new("site.obs", "brdc.rnx", 2, 10.0, true);
        state.current_replay_epoch = Some(1);
        state.current_raw_epoch = Some(0);
        state.observation_count = 7;
        state.epoch_time = "2020-06-25T00:00:00.000".to_string();
        state.connection_status = "streaming".to_string();
        state.status = "solved".to_string();
        state.lat_deg = Some(55.493575);
        state.lon_deg = Some(8.456829);
        state.height_m = Some(59.733);
        state.bounds = ErrorBounds {
            cep_m: Some(0.987),
            r95_m: Some(2.117),
            vertical_95_m: Some(3.477),
            sigma_e_m: Some(0.709),
            sigma_n_m: Some(0.977),
            sigma_u_m: Some(1.774),
        };
        state.satellites = vec![SatelliteSnapshot {
            id: "G05".to_string(),
            elevation_deg: Some(45.125),
            azimuth_deg: Some(123.456),
            used: true,
        }];
        state.latest_horizontal_m = Some(0.123);
        state.convergence_m.push_back(0.0);
        state.convergence_m.push_back(0.123);

        let backend = TestBackend::new(100, 30);
        let mut terminal = Terminal::new(backend).expect("terminal");
        terminal.draw(|frame| render(frame, &state)).expect("draw");
        let text = buffer_text(terminal.backend());

        assert!(text.contains("Solution"));
        assert!(text.contains("Satellites"));
        assert!(text.contains("Convergence"));
        assert!(text.contains("CEP"));
        assert!(text.contains("55.494 deg"));
        assert!(text.contains("0.987 m"));
        assert!(text.contains("G05"));
        assert!(text.contains("yes"));
        assert!(text.contains("streaming"));
    }

    fn offline_driver(nav: &Path) -> LiveDriver {
        LiveDriver::from_tcp(
            nav,
            1.0,
            false,
            TcpConfigInput {
                host: "offline".to_string(),
                port: 0,
            },
            LiveIo::system(),
        )
        .expect("driver")
    }

    /// The GPS week and time of week RTKLIB places one MSM message at.
    struct RtklibTime {
        system: GnssSystem,
        field: u32,
        week: i64,
        tow: f64,
    }

    /// The MSM4 RTKLIB encodes from the first two epochs of the ESBC00DNK
    /// observation file, its messages, and the time RTKLIB places each at.
    fn esbc_stream() -> (Vec<u8>, Vec<MsmMessage>, Vec<RtklibTime>) {
        let name = "rtklib_encoded_msm4_esbc00dnk.rtcm3";
        let bytes = std::fs::read(read_fixture(&["rtcm", "families", name])).expect("stream");
        let records = std::fs::read_to_string(read_fixture(&[
            "rtcm",
            "families",
            &format!("{name}.rtklib.jsonl"),
        ]))
        .expect("RTKLIB records");
        let messages: Vec<MsmMessage> = sidereon_core::rtcm::decode_messages(&bytes)
            .expect("frames")
            .into_iter()
            .map(|message| match message {
                Message::Msm(message) => message,
                other => panic!("not MSM: {other:?}"),
            })
            .collect();
        let times: Vec<_> = records
            .lines()
            .zip(&messages)
            .map(|(line, message)| {
                let record: serde_json::Value = serde_json::from_str(line).expect("record");
                assert_eq!(
                    record["type"].as_u64(),
                    Some(u64::from(message.message_number))
                );
                let tow = u64::from_str_radix(record["tow"].as_str().expect("tow"), 16)
                    .map(f64::from_bits)
                    .expect("tow bits");
                let week = record["week"].as_i64().expect("week");
                RtklibTime {
                    system: message.system,
                    field: message.header.epoch_time,
                    week,
                    tow,
                }
            })
            .collect();
        assert_eq!(times.len(), messages.len());
        (bytes, messages, times)
    }

    /// Each live frame against the direct core solve of the same messages
    /// assembled at the time RTKLIB places them, bit for bit; returns each
    /// frame's system.
    fn assert_frames_are_direct_solves(
        driver: &LiveDriver,
        frames: &[MonitorFrame],
        messages: &[MsmMessage],
        times: &[RtklibTime],
    ) -> Vec<GnssSystem> {
        let direct = sidereon::spp_inputs_from_rtcm_msm(
            messages,
            &driver.nav,
            &driver.options,
            |system, field| {
                let time = times
                    .iter()
                    .find(|time| time.system == system && time.field == field)
                    .expect("RTKLIB time");
                assert_eq!(time.tow.fract(), 0.0);
                let j2000_s = time.week * 604_800 + time.tow as i64 - 630_763_200;
                let (year, month, day, hour, minute, second) =
                    sidereon::astro::time::civil_from_j2000_seconds(j2000_s);
                Some((
                    j2000_s as f64,
                    ObsEpochTime {
                        year: year as i32,
                        month: month as u8,
                        day: day as u8,
                        hour: hour as u8,
                        minute: minute as u8,
                        second: second as f64,
                    },
                ))
            },
        )
        .expect("direct assembly");
        frames
            .iter()
            .map(|frame| {
                let MonitorFrame::Replay(frame) = frame;
                let epoch = direct
                    .iter()
                    .find(|epoch| epoch.epoch_index == frame.replay_index)
                    .expect("direct epoch");
                assert_eq!(frame.epoch, epoch.epoch);
                assert_eq!(frame.observation_count, epoch.inputs.observations.len());
                let solved = sidereon::solve_spp_batch_serial(
                    &driver.nav,
                    std::slice::from_ref(&epoch.inputs),
                    true,
                    SolvePolicy::default(),
                )
                .into_iter()
                .next()
                .expect("solve result")
                .expect("direct fix");
                let live = frame.solution.as_ref().expect("live fix");
                let position = |solution: &ReceiverSolution| {
                    [
                        solution.position.x_m.to_bits(),
                        solution.position.y_m.to_bits(),
                        solution.position.z_m.to_bits(),
                        solution.rx_clock_s.to_bits(),
                    ]
                };
                assert_eq!(position(live), position(&solved));
                let residuals = |solution: &ReceiverSolution| {
                    solution
                        .residuals_m
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>()
                };
                assert_eq!(residuals(live), residuals(&solved));
                assert_eq!(live.used_sats, solved.used_sats);
                epoch.inputs.observations[0].satellite_id.system
            })
            .collect()
    }

    /// The first two ESBC00DNK epochs as RTKLIB-encoded MSM4, with the
    /// navigation file of the same day: every GPS, Galileo and BeiDou epoch is
    /// placed where RTKLIB places it, 2020-06-25 00:00:00 and 00:00:30 GPS
    /// time (week 2111, 345 600 s and 345 630 s), and reaches a fix that is
    /// the direct solve of its inputs. The file holds no GLONASS record, so
    /// the GLONASS epochs are reported unplaced.
    #[test]
    fn live_driver_fixes_a_matched_stream_at_the_rtklib_time() {
        let (bytes, messages, times) = esbc_stream();
        let mut driver = offline_driver(&read_fixture(&[
            "nav",
            "ESBC00DNK_R_20201770000_01D_MN.rnx",
        ]));
        let frames = driver
            .poll_from_reader(&mut Cursor::new(bytes))
            .expect("poll");
        let systems = assert_frames_are_direct_solves(&driver, &frames, &messages, &times);
        use GnssSystem::{BeiDou, Galileo, Gps};
        assert_eq!(systems, [Gps, Galileo, BeiDou, Gps, Galileo, BeiDou]);

        let MonitorFrame::Replay(first) = &frames[0];
        let reference = ObsEpochTime {
            year: 2020,
            month: 6,
            day: 25,
            hour: 0,
            minute: 0,
            second: 0.0,
        };
        assert_eq!(first.epoch, reference);
        let MonitorFrame::Replay(last) = &frames[5];
        assert_eq!(last.epoch.second.to_bits(), 30.0_f64.to_bits());

        let mut mapper = RtcmEpochMapper::new(&driver.nav);
        let (t_rx_j2000_s, epoch) = mapper
            .map_epoch(GnssSystem::Gps, 345_600_000)
            .expect("placed");
        assert_eq!(t_rx_j2000_s.to_bits(), 646_315_200.0_f64.to_bits());
        assert_eq!(epoch, reference);

        assert_eq!(
            driver.stream_health_text(),
            "unplaced epochs 2 | last: no GLONASS navigation record for GLONASS epochs"
        );
    }

    #[test]
    fn live_epoch_labels_keep_the_stream_milliseconds() {
        let (_, messages, _) = esbc_stream();
        let nav = read_fixture(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]);
        let mut driver = offline_driver(&nav);
        let mut state = TuiState::new("live", "ESBC", 0, 1.0, false);
        for (system, seconds) in [
            (
                GnssSystem::Gps,
                ["00.000", "00.100", "00.200", "00.500", "17.123"],
            ),
            (
                GnssSystem::BeiDou,
                ["14.000", "14.100", "14.200", "14.500", "31.123"],
            ),
        ] {
            let source = messages.iter().find(|msg| msg.system == system).unwrap();
            for (offset_ms, second) in [0, 100, 200, 500, 17_123].into_iter().zip(seconds) {
                let mut message = source.clone();
                message.header.epoch_time = 345_600_000 + offset_ms;
                let frames = driver
                    .solve_rtcm_epoch_messages(vec![message])
                    .expect("live frames");
                let [frame] = frames.as_slice() else {
                    panic!("expected one live frame for {system:?} at {offset_ms} ms");
                };
                state.apply_frame(frame);
                assert_eq!(state.epoch_time, format!("2020-06-25T00:00:{second}"));
                if offset_ms == 100 {
                    // The binary64 epoch second retains the fraction from MSM placement.
                    let MonitorFrame::Replay(frame) = frame;
                    assert_ne!(
                        frame.epoch.second.to_bits(),
                        second.parse::<f64>().unwrap().to_bits()
                    );
                }
            }
        }
    }

    /// The same stream with the GLONASS-only navigation file of that day: the
    /// GLONASS epochs are placed from its GLONASS records at the time RTKLIB
    /// places them and reach a fix from all nine C1C pseudoranges; the GPS,
    /// Galileo and BeiDou epochs are reported unplaced.
    #[test]
    fn live_driver_fixes_glonass_from_glonass_only_navigation() {
        let (bytes, messages, times) = esbc_stream();
        let mut driver = offline_driver(&read_fixture(&[
            "nav",
            "ESBC00DNK_R_20201770000_01D_RN.rnx",
        ]));
        let frames = driver
            .poll_from_reader(&mut Cursor::new(bytes))
            .expect("poll");
        let systems = assert_frames_are_direct_solves(&driver, &frames, &messages, &times);
        assert_eq!(systems, [GnssSystem::Glonass, GnssSystem::Glonass]);
        for frame in &frames {
            let MonitorFrame::Replay(frame) = frame;
            assert_eq!(frame.observation_count, 9);
            let used = &frame.solution.as_ref().expect("fix").used_sats;
            assert!(used.len() >= 4);
            assert!(used.iter().all(|sat| sat.system == GnssSystem::Glonass));
        }
        let MonitorFrame::Replay(first) = &frames[0];
        assert_eq!(
            (
                first.epoch.year,
                first.epoch.month,
                first.epoch.day,
                first.epoch.hour
            ),
            (2020, 6, 25, 0)
        );
        assert_eq!(
            driver.stream_health_text(),
            "unplaced epochs 6 | last: no BeiDou navigation record for BeiDou epochs"
        );
    }

    /// A CRC-valid frame whose body the reader refuses is counted and shown
    /// beside the connection status, not dropped; so is a frame whose CRC
    /// fails, and a departure the lenient live reader reads. The connection
    /// status itself is unchanged, so its styling is too.
    #[test]
    fn live_driver_counts_and_shows_refused_rtcm_frames() {
        let nav = read_fixture(&["nav", "KMS300DNK_R_20221591000_01H_MN.rnx"]);
        let mut driver = LiveDriver::from_tcp(
            &nav,
            1.0,
            false,
            TcpConfigInput {
                host: "offline".to_string(),
                port: 0,
            },
            LiveIo::system(),
        )
        .expect("driver");
        assert_eq!(driver.stream_health_text(), "");
        // A 1005 body that ends after its message number.
        let truncated = rtcm::encode_frame(&[0x3E, 0xD0]).expect("frame");
        let mut corrupted = rtcm::encode_frame(&[0x4C, 0xEA, 0xBC, 0xD0]).expect("frame");
        let last = corrupted.len() - 1;
        corrupted[last] ^= 0x01;
        // A 1230 frame with nonzero reserved header bits, read and reported.
        let reserved =
            rtcm::encode_frame_with_reserved(&[0x4C, 0xEA, 0xBC, 0xD0], 1).expect("frame");
        let mut bytes = truncated.clone();
        bytes.extend_from_slice(&corrupted);
        bytes.extend_from_slice(&reserved);
        bytes.extend_from_slice(&truncated);
        let frames = driver
            .poll_from_reader(&mut Cursor::new(bytes))
            .expect("poll");
        assert!(frames.is_empty());
        assert_eq!(driver.rtcm_errors, 2);
        assert_eq!(driver.status_text(), "disconnected");
        let health = driver.stream_health_text();
        assert!(health.contains("rtcm errors 2"), "{health}");
        assert!(health.contains("crc failures 1"), "{health}");
        assert!(health.contains("departures 1"), "{health}");
        assert!(health.contains("truncated"), "{health}");

        let mut state = TuiState::new("site.obs", "brdc.rnx", 2, 10.0, true);
        state.connection_status = "streaming".to_string();
        state.stream_health = health.clone();
        let backend = TestBackend::new(200, 40);
        let mut terminal = Terminal::new(backend).expect("terminal");
        terminal.draw(|frame| render(frame, &state)).expect("draw");
        let text = buffer_text(terminal.backend());
        assert!(text.contains("streaming"), "{text}");
        assert!(text.contains("rtcm errors 2"), "{text}");
    }

    struct ScriptedRead {
        reads: Vec<std::io::Result<usize>>,
        index: usize,
    }

    impl ScriptedRead {
        fn with(reads: Vec<std::io::Result<usize>>) -> Self {
            Self { reads, index: 0 }
        }
    }

    impl Read for ScriptedRead {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.index >= self.reads.len() {
                return Ok(0);
            }
            let result = std::mem::replace(&mut self.reads[self.index], Ok(0));
            self.index += 1;
            match result {
                Ok(size) => {
                    for byte in buf.iter_mut().take(size) {
                        *byte = 0;
                    }
                    Ok(size)
                }
                Err(error) => Err(error),
            }
        }
    }

    #[test]
    fn live_reconnect_status_is_entered_after_stream_failure() {
        let nav = read_fixture(&["nav", "KMS300DNK_R_20221591000_01H_MN.rnx"]);
        let mut driver = LiveDriver::from_tcp(
            &nav,
            1.0,
            false,
            TcpConfigInput {
                host: "offline".to_string(),
                port: 0,
            },
            LiveIo::system(),
        )
        .expect("driver");
        let mut stream = ScriptedRead::with(vec![Err(Error::new(
            ErrorKind::ConnectionReset,
            "network down",
        ))]);
        let frames = driver.poll_from_reader(&mut stream).expect("poll");
        assert!(frames.is_empty());
        assert!(driver.status_text().contains("reconnecting"));
    }

    const DUMMY_USER: &str = "dummy-user";
    const DUMMY_PASS: &str = "dummy-secret";
    /// Base64 of `dummy-user:dummy-secret`, the `Authorization` credential.
    const DUMMY_TOKEN: &str = "ZHVtbXktdXNlcjpkdW1teS1zZWNyZXQ=";
    const GGA_LAT_DEG: f64 = 37.4220;
    const GGA_LON_DEG: f64 = -122.0838;
    const CASTER_TIMEOUT: Duration = Duration::from_secs(10);
    const LIVE_TEST_TIMEOUT: Duration = Duration::from_secs(30);

    fn live_nav() -> std::path::PathBuf {
        read_fixture(&["nav", "KMS300DNK_R_20221591000_01H_MN.rnx"])
    }

    fn tls_fixture(name: &str) -> Vec<u8> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/tls")
            .join(name);
        std::fs::read(&path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()))
    }

    /// A trust store holding only the offline test root.
    fn test_roots() -> rustls::RootCertStore {
        let mut roots = rustls::RootCertStore::empty();
        roots
            .add(rustls::pki_types::CertificateDer::from(tls_fixture(
                "ca.der",
            )))
            .expect("test root");
        roots
    }

    /// Caster TLS settings presenting the fixture certificate `name`.
    fn caster_tls_config(name: &str) -> Arc<rustls::ServerConfig> {
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let certificate =
            rustls::pki_types::CertificateDer::from(tls_fixture(&format!("{name}.der")));
        let key = rustls::pki_types::PrivateKeyDer::Pkcs8(
            rustls::pki_types::PrivatePkcs8KeyDer::from(tls_fixture(&format!("{name}.key.der"))),
        );
        let config = rustls::ServerConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .expect("protocol versions")
            .with_no_client_auth()
            .with_single_cert(vec![certificate], key)
            .expect("caster certificate");
        Arc::new(config)
    }

    fn contains(haystack: &[u8], needle: &[u8]) -> bool {
        haystack
            .windows(needle.len())
            .any(|window| window == needle)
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

    /// The caster side of one connection, decrypted for TLS.
    enum CasterIo {
        Plain(RecordedSocket),
        Tls(Box<rustls::StreamOwned<rustls::ServerConnection, RecordedSocket>>),
    }

    impl Read for CasterIo {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            match self {
                Self::Plain(socket) => socket.read(buf),
                Self::Tls(stream) => stream.read(buf),
            }
        }
    }

    impl Write for CasterIo {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            match self {
                Self::Plain(socket) => socket.write(buf),
                Self::Tls(stream) => stream.write(buf),
            }
        }

        fn flush(&mut self) -> std::io::Result<()> {
            match self {
                Self::Plain(socket) => socket.flush(),
                Self::Tls(stream) => stream.flush(),
            }
        }
    }

    /// What a local caster saw on one connection.
    #[derive(Debug, Default)]
    struct CasterSession {
        /// Every byte the client sent, as it crossed the socket.
        raw: Vec<u8>,
        handshake_complete: bool,
        /// The server name the client indicated in its TLS hello.
        server_name: Option<String>,
        /// The request, decrypted for TLS.
        request: Vec<u8>,
        /// The line the client sent after the request, decrypted for TLS.
        after_request: Vec<u8>,
    }

    /// How a local caster answers one connection.
    struct CasterScript {
        response: Vec<u8>,
        read_gga: bool,
        /// Bytes written only after reading the GGA sentence.
        after_gga: Vec<u8>,
        /// Keep the connection open until signalled.
        hold: Option<std::sync::mpsc::Receiver<()>>,
    }

    fn caster_response(rtcm: &[u8]) -> Vec<u8> {
        let mut response =
            b"HTTP/1.1 200 OK\r\nNtrip-Version: Ntrip/2.0\r\nContent-Type: gnss/data\r\n\r\n"
                .to_vec();
        response.extend_from_slice(rtcm);
        response
    }

    fn read_until(io: &mut CasterIo, terminator: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut buf = [0u8; 4096];
        while !contains(&out, terminator) {
            match io.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(size) => out.extend_from_slice(&buf[..size]),
            }
        }
        out
    }

    /// Serves one connection: for TLS, the handshake; then the request, the
    /// response and, if asked, one sentence from the client (followed by any
    /// payload gated on that sentence). A failed handshake ends the session
    /// after keeping whatever else the client sends on the socket.
    fn serve_caster_connection(
        listener: &std::net::TcpListener,
        tls: Option<Arc<rustls::ServerConfig>>,
        script: CasterScript,
    ) -> CasterSession {
        let (socket, _) = listener.accept().expect("accept");
        socket
            .set_read_timeout(Some(CASTER_TIMEOUT))
            .expect("read timeout");
        let mut socket = RecordedSocket {
            socket,
            raw: Vec::new(),
        };
        let mut session = CasterSession::default();
        let mut io = match tls {
            None => CasterIo::Plain(socket),
            Some(config) => {
                let mut connection = rustls::ServerConnection::new(config).expect("connection");
                while connection.is_handshaking() {
                    if connection.complete_io(&mut socket).is_err() {
                        let _ = socket.read_to_end(&mut Vec::new());
                        session.raw = socket.raw;
                        return session;
                    }
                }
                session.handshake_complete = true;
                session.server_name = connection.server_name().map(str::to_string);
                CasterIo::Tls(Box::new(rustls::StreamOwned::new(connection, socket)))
            }
        };
        session.request = read_until(&mut io, b"\r\n\r\n");
        io.write_all(&script.response).expect("write response");
        io.flush().expect("flush response");
        if script.read_gga {
            session.after_request = read_until(&mut io, b"\r\n");
            if !script.after_gga.is_empty() {
                io.write_all(&script.after_gga).expect("write after GGA");
                io.flush().expect("flush after GGA");
            }
        }
        if let Some(hold) = script.hold {
            let _ = hold.recv_timeout(CASTER_TIMEOUT);
        }
        session.raw = match io {
            CasterIo::Plain(socket) => socket.raw,
            CasterIo::Tls(mut stream) => {
                stream.conn.send_close_notify();
                let _ = stream.conn.complete_io(&mut stream.sock);
                stream.sock.raw
            }
        };
        session
    }

    /// The request the core NTRIP client builds for the test caster.
    fn core_request(host: &str, port: u16) -> Vec<u8> {
        let mut config = NtripConfig::default();
        config.host = host.to_string();
        config.port = port;
        config.mountpoint = "example".to_string();
        config.version = NtripVersion::Rev2;
        config.credentials = Some(NtripCredentials {
            username: DUMMY_USER.to_string(),
            password: DUMMY_PASS.to_string(),
        });
        config.user_agent_product = format!("sidereon/{}", env!("CARGO_PKG_VERSION"));
        let request = config.request_bytes().expect("core request");
        assert_eq!(
            String::from_utf8_lossy(&request),
            format!(
                "GET /example HTTP/1.1\r\nHost: {host}:{port}\r\nNtrip-Version: Ntrip/2.0\r\n\
                 User-Agent: NTRIP sidereon/{}\r\nAuthorization: Basic {DUMMY_TOKEN}\r\n\
                 Connection: close\r\n\r\n",
                env!("CARGO_PKG_VERSION")
            )
        );
        request
    }

    /// The core GGA sentence for `position`, at the time the received sentence
    /// carries.
    fn core_gga(received: &[u8], position: &GgaPosition) -> Vec<u8> {
        let text = std::str::from_utf8(received).expect("ASCII GGA");
        let time = text.split(',').nth(1).expect("GGA time field");
        let field = |range: std::ops::Range<usize>| -> f64 {
            time.get(range)
                .and_then(|part| part.parse().ok())
                .expect("GGA time")
        };
        // Half a centisecond keeps the centisecond floor on the written value.
        let utc = field(0..2) * 3600.0 + field(2..4) * 60.0 + field(4..time.len()) + 0.005;
        sidereon_core::ntrip::format_gga(position, utc).expect("core GGA")
    }

    /// One live run against a local caster: the first connection streams
    /// RTCM and receives the acceptance GGA sentence before the caster closes
    /// it; the driver then reconnects, streams again and sends another
    /// acceptance GGA sentence.
    struct LiveRun {
        transport: Transport,
        sessions: Vec<CasterSession>,
        expected_request: Vec<u8>,
        /// The core GGA sentence each connection should have received.
        expected_gga: Vec<Vec<u8>>,
        /// The caster chain the driver verified on each connection.
        peer_certificates: Vec<Option<Vec<Vec<u8>>>>,
    }

    fn run_live_caster(
        scheme: Option<&str>,
        host: &str,
        caster_tls: Option<Arc<rustls::ServerConfig>>,
    ) -> LiveRun {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("address").port();
        let rtcm = include_bytes!(
            "../../../crates/sidereon-core/tests/fixtures/rtcm/gmsd7_20121014.rtcm3"
        );
        let first = caster_response(&rtcm[..64 * 1024]);
        let second = caster_response(&rtcm[..8 * 1024]);
        let (release_first, hold_first) = std::sync::mpsc::channel();
        let (release_second, hold_second) = std::sync::mpsc::channel();
        let caster = std::thread::spawn(move || {
            let first = serve_caster_connection(
                &listener,
                caster_tls.clone(),
                CasterScript {
                    response: first,
                    read_gga: true,
                    after_gga: Vec::new(),
                    hold: Some(hold_first),
                },
            );
            let second = serve_caster_connection(
                &listener,
                caster_tls,
                CasterScript {
                    response: second,
                    read_gga: true,
                    after_gga: Vec::new(),
                    hold: Some(hold_second),
                },
            );
            vec![first, second]
        });

        let ntrip = match scheme {
            Some(scheme) => format!("{scheme}://{host}:{port}/"),
            None => format!("{host}:{port}"),
        };
        let input = crate::ntrip_live_input(
            &ntrip,
            Some("/example"),
            Some(DUMMY_USER.to_string()),
            Some(DUMMY_PASS.to_string()),
            Some(FIXED),
        )
        .expect("caster input");
        assert_eq!((input.host.as_str(), input.port), (host, port));
        let transport = input.transport;
        let mut driver = LiveDriver::from_ntrip(&live_nav(), 1.0, false, input, LiveIo::system())
            .expect("driver");
        assert_eq!(driver.tls.is_some(), transport == Transport::Tls);
        if driver.tls.is_some() {
            driver.tls = Some(transport::tls_client_config(test_roots()).expect("TLS config"));
        }
        let expected_request = core_request(host, port);
        let mut peer_certificates = Vec::new();

        let deadline = Instant::now() + LIVE_TEST_TIMEOUT;
        let mut frames = Vec::new();
        while frames.is_empty() {
            assert!(Instant::now() < deadline, "status {}", driver.status_text());
            frames.extend(driver.poll_live().expect("poll"));
        }
        assert_eq!(driver.status_text(), "streaming");
        // No live epoch solves against this NAV, so the acceptance GGA carries
        // the fixed coordinates with placeholder metadata.
        assert!(frames
            .iter()
            .all(|MonitorFrame::Replay(frame)| frame.solution.is_err()));
        let stream = driver.stream.as_ref().expect("connected");
        assert_eq!(stream.is_tls(), transport == Transport::Tls);
        peer_certificates.push(stream.peer_certificates());
        release_first.send(()).expect("release first connection");

        while !driver.status_text().starts_with("reconnecting") {
            assert!(Instant::now() < deadline, "status {}", driver.status_text());
            driver.poll_live().expect("poll");
        }
        assert_eq!(driver.status_text(), "reconnecting: stream ended");
        assert_eq!(driver.reconnect_attempts, 1);
        assert!(driver.pending_reconnect_at.is_some());
        assert!(driver.stream.is_none());

        while driver.status_text() != "streaming" {
            assert!(Instant::now() < deadline, "status {}", driver.status_text());
            driver.poll_live().expect("poll");
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(driver.reconnect_attempts, 0);
        let stream = driver.stream.as_ref().expect("reconnected");
        assert_eq!(stream.is_tls(), transport == Transport::Tls);
        peer_certificates.push(stream.peer_certificates());
        release_second.send(()).expect("release second connection");
        let sessions = caster.join().expect("caster thread");
        let expected_position = fixed_placeholder_position();
        let expected_gga = sessions
            .iter()
            .map(|session| core_gga(&session.after_request, &expected_position))
            .collect();
        LiveRun {
            transport,
            sessions,
            expected_request,
            expected_gga,
            peer_certificates,
        }
    }

    /// An `https://` caster gets a verified TLS handshake on every connection
    /// before the core request, and the response, RTCM and GGA all use it.
    #[test]
    fn https_caster_streams_over_verified_tls_and_reconnects_with_tls() {
        let run = run_live_caster(
            Some("https"),
            "localhost",
            Some(caster_tls_config("localhost")),
        );
        assert_eq!(run.transport, Transport::Tls);
        assert_eq!(run.sessions.len(), 2);
        let leaf = tls_fixture("localhost.der");
        for (session, chain) in run.sessions.iter().zip(&run.peer_certificates) {
            assert!(session.handshake_complete);
            assert_eq!(session.server_name.as_deref(), Some("localhost"));
            assert_eq!(chain.as_deref(), Some(std::slice::from_ref(&leaf)));
            assert_eq!(session.request, run.expected_request);
            // A TLS handshake record opens the connection, and nothing of the
            // request, credentials or GGA crosses the wire in the clear.
            assert_eq!(session.raw.first(), Some(&0x16));
            for clear in [
                b"GET /example".as_slice(),
                b"Ntrip-Version",
                b"localhost:",
                DUMMY_TOKEN.as_bytes(),
                DUMMY_PASS.as_bytes(),
                b"$GPGGA",
            ] {
                assert!(!contains(&session.raw, clear));
            }
        }
        for (session, gga) in run.sessions.iter().zip(&run.expected_gga) {
            assert_eq!(&session.after_request, gga);
        }
    }

    /// Without a fixed position, an `https://` caster receives the live solved
    /// GGA sentence (with solved coordinates, height, satellites and HDOP)
    /// over verified TLS once the first MSM epoch solves.
    #[test]
    fn verified_tls_caster_places_msm_epoch_and_sends_live_gga() {
        let (bytes, messages, times) = esbc_stream();
        let first = rtcm::decode_frame(&bytes).expect("first RTCM frame");
        let response = caster_response(&bytes[..first.frame_len]);
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("address").port();
        let caster = std::thread::spawn(move || {
            serve_caster_connection(
                &listener,
                Some(caster_tls_config("localhost")),
                CasterScript {
                    response,
                    read_gga: true,
                    after_gga: Vec::new(),
                    hold: None,
                },
            )
        });

        let input = crate::ntrip_live_input(
            &format!("https://localhost:{port}/"),
            Some("/example"),
            Some(DUMMY_USER.to_string()),
            Some(DUMMY_PASS.to_string()),
            None,
        )
        .expect("caster input");
        let nav = read_fixture(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]);
        let mut driver =
            LiveDriver::from_ntrip(&nav, 1.0, false, input, LiveIo::system()).expect("driver");
        driver.tls = Some(transport::tls_client_config(test_roots()).expect("TLS config"));
        let deadline = Instant::now() + LIVE_TEST_TIMEOUT;
        let frames = loop {
            assert!(Instant::now() < deadline, "status {}", driver.status_text());
            let frames = driver.poll_live().expect("poll");
            if !frames.is_empty() {
                break frames;
            }
        };

        let systems =
            assert_frames_are_direct_solves(&driver, &frames, &messages[..1], &times[..1]);
        assert_eq!(systems, [GnssSystem::Gps]);
        let MonitorFrame::Replay(frame) = &frames[0];
        let solution = frame.solution.as_ref().expect("live fix");
        let geodetic = solution.geodetic.expect("live geodetic fix");
        let expected_position = GgaPosition {
            lat_deg: rad_to_deg_ref(geodetic.lat_rad),
            lon_deg: rad_to_deg_ref(geodetic.lon_rad),
            height_m: geodetic.height_m,
            fix_quality: 1,
            num_satellites: u8::try_from(solution.used_sats.len()).expect("count"),
            hdop: solution.dop.as_ref().expect("dop").hdop,
        };
        let session = caster.join().expect("caster thread");
        assert!(session.handshake_complete);
        assert_eq!(session.request, core_request("localhost", port));
        assert_eq!(
            session.after_request,
            core_gga(&session.after_request, &expected_position)
        );
        assert!(!contains(&session.raw, b"$GPGGA"));
    }

    /// An `https://` caster that withholds RTCM data until it receives a GGA
    /// position gets the fixed position over verified TLS on acceptance,
    /// before any epoch solves, and its RTCM payload then solves normally.
    #[test]
    fn verified_tls_caster_withholding_data_receives_fixed_gga_on_accept() {
        let (bytes, messages, times) = esbc_stream();
        let first = rtcm::decode_frame(&bytes).expect("first RTCM frame");
        let payload = bytes[..first.frame_len].to_vec();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("address").port();
        let (release, hold) = std::sync::mpsc::channel();
        let caster = std::thread::spawn(move || {
            serve_caster_connection(
                &listener,
                Some(caster_tls_config("localhost")),
                CasterScript {
                    response: caster_response(b""),
                    read_gga: true,
                    after_gga: payload,
                    hold: Some(hold),
                },
            )
        });

        let input = crate::ntrip_live_input(
            &format!("https://localhost:{port}/"),
            Some("/example"),
            Some(DUMMY_USER.to_string()),
            Some(DUMMY_PASS.to_string()),
            Some(FIXED),
        )
        .expect("caster input");
        let nav = read_fixture(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]);
        let mut driver =
            LiveDriver::from_ntrip(&nav, 1.0, false, input, LiveIo::system()).expect("driver");
        driver.tls = Some(transport::tls_client_config(test_roots()).expect("TLS config"));
        let deadline = Instant::now() + LIVE_TEST_TIMEOUT;
        let frames = loop {
            assert!(Instant::now() < deadline, "status {}", driver.status_text());
            let frames = driver.poll_live().expect("poll");
            if !frames.is_empty() {
                break frames;
            }
        };
        release.send(()).expect("release caster");

        let systems =
            assert_frames_are_direct_solves(&driver, &frames, &messages[..1], &times[..1]);
        assert_eq!(systems, [GnssSystem::Gps]);
        let session = caster.join().expect("caster thread");
        assert!(session.handshake_complete);
        assert_eq!(session.server_name.as_deref(), Some("localhost"));
        assert_eq!(session.request, core_request("localhost", port));
        assert_eq!(
            session.after_request,
            core_gga(&session.after_request, &fixed_placeholder_position())
        );
        assert_eq!(session.raw.first(), Some(&0x16));
        for clear in [
            b"GET /example".as_slice(),
            b"Ntrip-Version",
            b"localhost:",
            DUMMY_TOKEN.as_bytes(),
            DUMMY_PASS.as_bytes(),
            b"$GPGGA",
        ] {
            assert!(!contains(&session.raw, clear));
        }
    }

    /// Without a fixed position, an `https://` reconnect completes a fresh
    /// verified TLS handshake and immediately sends the latest solved epoch's
    /// GGA sentence over TLS when the new caster accepts, before any epoch
    /// solves on that connection.
    #[test]
    fn verified_tls_caster_receives_latest_solved_gga_when_reconnect_is_accepted() {
        let (bytes, messages, times) = esbc_stream();
        let first = rtcm::decode_frame(&bytes).expect("first RTCM frame");
        let first_response = caster_response(&bytes[..first.frame_len]);
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("address").port();
        let caster_tls = caster_tls_config("localhost");
        let (release_first, hold_first) = std::sync::mpsc::channel();
        let (release_second, hold_second) = std::sync::mpsc::channel();
        let caster = std::thread::spawn(move || {
            let first = serve_caster_connection(
                &listener,
                Some(caster_tls.clone()),
                CasterScript {
                    response: first_response,
                    read_gga: true,
                    after_gga: Vec::new(),
                    hold: Some(hold_first),
                },
            );
            let second = serve_caster_connection(
                &listener,
                Some(caster_tls),
                CasterScript {
                    response: caster_response(b""),
                    read_gga: true,
                    after_gga: Vec::new(),
                    hold: Some(hold_second),
                },
            );
            vec![first, second]
        });

        let input = crate::ntrip_live_input(
            &format!("https://localhost:{port}/"),
            Some("/example"),
            Some(DUMMY_USER.to_string()),
            Some(DUMMY_PASS.to_string()),
            None,
        )
        .expect("caster input");
        let nav = read_fixture(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]);
        let mut driver =
            LiveDriver::from_ntrip(&nav, 1.0, false, input, LiveIo::system()).expect("driver");
        driver.tls = Some(transport::tls_client_config(test_roots()).expect("TLS config"));
        let expected_request = core_request("localhost", port);
        let leaf = tls_fixture("localhost.der");
        let deadline = Instant::now() + LIVE_TEST_TIMEOUT;

        let frames = loop {
            assert!(Instant::now() < deadline, "status {}", driver.status_text());
            let frames = driver.poll_live().expect("poll");
            if !frames.is_empty() {
                break frames;
            }
        };
        let systems =
            assert_frames_are_direct_solves(&driver, &frames, &messages[..1], &times[..1]);
        assert_eq!(systems, [GnssSystem::Gps]);
        assert_eq!(driver.total_frames, 1);
        let MonitorFrame::Replay(frame) = &frames[0];
        let expected_position = solved_gga_position(&frame.solution);
        let stream = driver.stream.as_ref().expect("connected");
        assert!(stream.is_tls());
        assert_eq!(
            stream.peer_certificates().as_deref(),
            Some(std::slice::from_ref(&leaf))
        );
        release_first.send(()).expect("release first connection");

        while !driver.status_text().starts_with("reconnecting") {
            assert!(Instant::now() < deadline, "status {}", driver.status_text());
            driver.poll_live().expect("poll");
        }
        assert_eq!(driver.status_text(), "reconnecting: stream ended");
        assert!(driver.stream.is_none());

        while driver.status_text() != "streaming" {
            assert!(Instant::now() < deadline, "status {}", driver.status_text());
            driver.poll_live().expect("poll");
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(driver.total_frames, 1);
        let stream = driver.stream.as_ref().expect("reconnected");
        assert!(stream.is_tls());
        assert_eq!(
            stream.peer_certificates().as_deref(),
            Some(std::slice::from_ref(&leaf))
        );
        release_second.send(()).expect("release second connection");

        let sessions = caster.join().expect("caster thread");
        assert_eq!(sessions.len(), 2);
        for session in &sessions {
            assert!(session.handshake_complete);
            assert_eq!(session.server_name.as_deref(), Some("localhost"));
            assert_eq!(session.request, expected_request);
            assert_eq!(
                session.after_request,
                core_gga(&session.after_request, &expected_position)
            );
            assert_eq!(session.raw.first(), Some(&0x16));
            for clear in [
                b"GET /example".as_slice(),
                b"Ntrip-Version",
                b"localhost:",
                DUMMY_TOKEN.as_bytes(),
                DUMMY_PASS.as_bytes(),
                b"$GPGGA",
            ] {
                assert!(!contains(&session.raw, clear));
            }
        }
    }

    /// A bare caster stays plain TCP on every connection: the core request
    /// and the GGA sentence are exactly the bytes on the wire.
    #[test]
    fn bare_caster_streams_over_plain_tcp_and_reconnects_in_plain_tcp() {
        let run = run_live_caster(None, "127.0.0.1", None);
        assert_eq!(run.transport, Transport::Plain);
        assert_eq!(run.sessions.len(), 2);
        assert_eq!(run.peer_certificates, vec![None, None]);
        for (session, gga) in run.sessions.iter().zip(&run.expected_gga) {
            assert!(!session.handshake_complete);
            assert_eq!(session.server_name, None);
            assert_eq!(session.request, run.expected_request);
            assert_eq!(&session.after_request, gga);
            assert_eq!(
                session.raw,
                [run.expected_request.as_slice(), gga.as_slice()].concat()
            );
        }
    }

    /// Connects a driver for `https://localhost:<port>/`, trusting only the
    /// test root, to a caster presenting `certificate`.
    fn refused_tls_connection(certificate: &str) -> (LiveDriver, u16, String, Vec<CasterSession>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("address").port();
        let config = caster_tls_config(certificate);
        let caster = std::thread::spawn(move || {
            let mut sessions = vec![serve_caster_connection(
                &listener,
                Some(config),
                CasterScript {
                    response: caster_response(b""),
                    read_gga: false,
                    after_gga: Vec::new(),
                    hold: None,
                },
            )];
            // Any later connection would be a retry without TLS.
            listener.set_nonblocking(true).expect("nonblocking");
            let deadline = Instant::now() + Duration::from_millis(500);
            while Instant::now() < deadline {
                if let Ok((mut socket, _)) = listener.accept() {
                    socket.set_nonblocking(false).expect("blocking");
                    socket
                        .set_read_timeout(Some(Duration::from_secs(1)))
                        .expect("read timeout");
                    let mut raw = Vec::new();
                    let _ = socket.read_to_end(&mut raw);
                    sessions.push(CasterSession {
                        raw,
                        ..CasterSession::default()
                    });
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            sessions
        });
        let input = crate::ntrip_live_input(
            &format!("https://localhost:{port}/"),
            Some("example"),
            Some(DUMMY_USER.to_string()),
            Some(DUMMY_PASS.to_string()),
            None,
        )
        .expect("caster input");
        let mut driver = LiveDriver::from_ntrip(&live_nav(), 1.0, false, input, LiveIo::system())
            .expect("driver");
        driver.tls = Some(transport::tls_client_config(test_roots()).expect("TLS config"));
        let error = driver.poll_live().expect_err("handshake is refused");
        let text = format!("{error:#}");
        let sessions = caster.join().expect("caster thread");
        (driver, port, text, sessions)
    }

    fn assert_refused_without_request(
        driver: &LiveDriver,
        port: u16,
        text: &str,
        sessions: &[CasterSession],
    ) {
        assert!(
            text.starts_with(&format!("TLS handshake with localhost:{port}: ")),
            "{text}"
        );
        assert_eq!(sessions.len(), 1, "a refused handshake is not retried");
        let session = &sessions[0];
        assert!(!session.handshake_complete);
        assert!(session.request.is_empty());
        assert_eq!(session.raw.first(), Some(&0x16));
        for clear in [
            b"GET ".as_slice(),
            b"HTTP/1.1",
            b"Ntrip-Version",
            DUMMY_TOKEN.as_bytes(),
            DUMMY_PASS.as_bytes(),
        ] {
            assert!(!contains(&session.raw, clear));
        }
        assert!(driver.stream.is_none());
        let status = driver.status_text();
        assert_eq!(status, "disconnected");
        for secret in [DUMMY_PASS, DUMMY_TOKEN] {
            assert!(!text.contains(secret), "{text}");
            assert!(!status.contains(secret), "{status}");
        }
    }

    #[test]
    fn https_caster_with_untrusted_certificate_is_a_connection_failure() {
        let (driver, port, text, sessions) = refused_tls_connection("untrusted");
        assert_eq!(
            text,
            format!("TLS handshake with localhost:{port}: invalid peer certificate: UnknownIssuer")
        );
        assert_refused_without_request(&driver, port, &text, &sessions);
    }

    #[test]
    fn https_caster_with_mismatched_name_is_a_connection_failure() {
        let (driver, port, text, sessions) = refused_tls_connection("mismatch");
        assert_eq!(
            text,
            format!(
                "TLS handshake with localhost:{port}: invalid peer certificate: certificate \
                 not valid for name \"localhost\"; certificate is only valid for \
                 DnsName(\"mismatch.invalid\")"
            )
        );
        assert_refused_without_request(&driver, port, &text, &sessions);
    }

    /// The README's `https://caster.example.com/` with `--mount /example`
    /// reaches the driver as TLS on port 443 with the core Rev2 request.
    #[test]
    fn readme_https_caster_reaches_driver_setup_as_tls_on_port_443() {
        use clap::Parser as _;

        let nav = live_nav();
        let cli = crate::Cli::try_parse_from([
            "sidereon",
            "tui",
            "--ntrip",
            "https://caster.example.com/",
            "--mount",
            "/example",
            "--nav",
            nav.to_str().expect("UTF-8 path"),
            "--user",
            DUMMY_USER,
            "--pass",
            DUMMY_PASS,
        ])
        .expect("README arguments");
        let crate::Command::Tui {
            ntrip,
            mount,
            user,
            pass,
            gga_lat,
            gga_lon,
            ..
        } = cli.command
        else {
            panic!("tui command");
        };
        let input = crate::ntrip_live_input(
            ntrip.as_deref().expect("--ntrip"),
            mount.as_deref(),
            user,
            pass,
            crate::fixed_gga_position(gga_lat, gga_lon).expect("gga pair"),
        )
        .expect("caster input");
        assert_eq!(
            (
                input.host.as_str(),
                input.port,
                input.transport,
                input.mount.as_str()
            ),
            ("caster.example.com", 443, Transport::Tls, "example")
        );
        let debug = format!("{input:?}");
        assert!(!debug.contains(DUMMY_PASS), "{debug}");

        let mut driver =
            LiveDriver::from_ntrip(&nav, 1.0, false, input, LiveIo::system()).expect("driver");
        assert!(driver.tls.is_some());
        assert!(driver.stream.is_none());
        assert_eq!(driver.status_text(), "disconnected");
        let request = driver
            .ntrip_machine
            .as_mut()
            .expect("NTRIP machine")
            .connection_request()
            .expect("request");
        assert_eq!(request, core_request("caster.example.com", 443));
    }

    /// A caster at a zoned IPv6 address keeps the zone for the connection,
    /// and the request's `Host` header names the address without it.
    #[test]
    fn zoned_ipv6_caster_sends_host_without_zone() {
        let input = crate::ntrip_live_input(
            "http://[fe80::1%eth0]:2101/",
            Some("example"),
            Some(DUMMY_USER.to_string()),
            Some(DUMMY_PASS.to_string()),
            None,
        )
        .expect("caster input");
        assert_eq!(
            (input.host.as_str(), input.port, input.transport),
            ("[fe80::1%eth0]", 2101, Transport::Plain)
        );
        let mut driver = LiveDriver::from_ntrip(&live_nav(), 1.0, false, input, LiveIo::system())
            .expect("driver");
        assert!(driver.tls.is_none());
        let request = driver
            .ntrip_machine
            .as_mut()
            .expect("NTRIP machine")
            .connection_request()
            .expect("request");
        assert_eq!(request, core_request("[fe80::1]", 2101));
    }

    /// Midnight UTC at the start of 2026-12-15, seconds since 1970-01-01T00:00:00Z.
    const DAY_START_S: u64 = 20_802 * 86_400;

    /// The wall-clock time `days` after 2026-12-15 at `hour:minute:second`
    /// and `millis` UTC.
    fn utc_on(days: u64, hour: u64, minute: u64, second: u64, millis: u32) -> SystemTime {
        UNIX_EPOCH
            + Duration::new(
                DAY_START_S + days * 86_400 + hour * 3_600 + minute * 60 + second,
                millis * 1_000_000,
            )
    }

    /// Monotonic and wall clocks set by the test. `advance` moves both;
    /// `set_utc` steps the wall clock alone, as an operator or time service
    /// adjusting it would.
    #[derive(Clone)]
    struct ManualClock(Rc<Cell<(Duration, SystemTime)>>);

    impl ManualClock {
        fn new(monotonic: Duration, utc: SystemTime) -> Self {
            Self(Rc::new(Cell::new((monotonic, utc))))
        }

        fn advance(&self, by: Duration) {
            let (monotonic, utc) = self.0.get();
            self.0.set((monotonic + by, utc + by));
        }

        fn set_utc(&self, utc: SystemTime) {
            let (monotonic, _) = self.0.get();
            self.0.set((monotonic, utc));
        }
    }

    impl LiveClock for ManualClock {
        fn monotonic(&self) -> Duration {
            self.0.get().0
        }

        fn utc(&self) -> SystemTime {
            self.0.get().1
        }
    }

    const CASTER_ACCEPT: &[u8] = b"HTTP/1.1 200 OK\r\nContent-Type: gnss/data\r\n\r\n";

    #[derive(Default)]
    struct CasterConnection {
        /// Each write the client made, in order; the first is its request.
        writes: Vec<Vec<u8>>,
        to_client: VecDeque<u8>,
        accepted: bool,
        payload_sent: bool,
        ended: bool,
    }

    /// A caster that answers each request with a data stream, or holds the
    /// answer until `FakeCaster::accept`, and withholds its payload on each
    /// connection until the client sends a GGA sentence. Reads with nothing
    /// to deliver are idle (`WouldBlock`) until the stream is ended.
    #[derive(Default)]
    struct FakeCasterScript {
        hold_acceptance: bool,
        fail_gga_writes: bool,
        payload: Vec<u8>,
        connections: Vec<CasterConnection>,
    }

    #[derive(Clone, Default)]
    struct FakeCaster(Rc<RefCell<FakeCasterScript>>);

    impl FakeCaster {
        fn with(setup: impl FnOnce(&mut FakeCasterScript)) -> Self {
            let caster = Self::default();
            setup(&mut caster.0.borrow_mut());
            caster
        }

        fn connections(&self) -> usize {
            self.0.borrow().connections.len()
        }

        fn writes(&self, connection: usize) -> Vec<Vec<u8>> {
            self.0.borrow().connections[connection].writes.clone()
        }

        fn accept(&self) {
            let mut script = self.0.borrow_mut();
            let connection = script.connections.last_mut().expect("a connection");
            connection.accepted = true;
            connection.to_client.extend(CASTER_ACCEPT);
        }

        fn send_payload(&self, payload: &[u8]) {
            let mut script = self.0.borrow_mut();
            let connection = script.connections.last_mut().expect("a connection");
            connection.to_client.extend(payload);
        }

        fn end_stream(&self) {
            let mut script = self.0.borrow_mut();
            script.connections.last_mut().expect("a connection").ended = true;
        }
    }

    impl LiveConnector for FakeCaster {
        fn connect(
            &mut self,
            _host: &str,
            _port: u16,
            _tls: Option<Arc<ClientConfig>>,
        ) -> Result<Box<dyn LiveConnection>> {
            let mut script = self.0.borrow_mut();
            script.connections.push(CasterConnection::default());
            Ok(Box::new(CasterStream {
                caster: self.clone(),
                connection: script.connections.len() - 1,
            }))
        }
    }

    struct CasterStream {
        caster: FakeCaster,
        connection: usize,
    }

    impl LiveConnection for CasterStream {}

    impl Read for CasterStream {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let mut script = self.caster.0.borrow_mut();
            let connection = &mut script.connections[self.connection];
            if connection.to_client.is_empty() {
                return if connection.ended {
                    Ok(0)
                } else {
                    Err(Error::new(ErrorKind::WouldBlock, "no data yet"))
                };
            }
            let size = buf.len().min(connection.to_client.len());
            for (slot, byte) in buf.iter_mut().zip(connection.to_client.drain(..size)) {
                *slot = byte;
            }
            Ok(size)
        }
    }

    impl Write for CasterStream {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            let mut script = self.caster.0.borrow_mut();
            let script = &mut *script;
            let connection = &mut script.connections[self.connection];
            let request = connection.writes.is_empty();
            if !request && script.fail_gga_writes {
                return Err(Error::new(ErrorKind::BrokenPipe, "caster closed"));
            }
            connection.writes.push(bytes.to_vec());
            if request {
                if !script.hold_acceptance {
                    connection.accepted = true;
                    connection.to_client.extend(CASTER_ACCEPT);
                }
            } else if connection.accepted
                && !connection.payload_sent
                && bytes.starts_with(b"$GPGGA,")
            {
                connection.payload_sent = true;
                connection.to_client.extend(script.payload.iter().copied());
            }
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    struct FailingWriter;

    impl Write for FailingWriter {
        fn write(&mut self, _bytes: &[u8]) -> std::io::Result<usize> {
            Err(Error::new(ErrorKind::BrokenPipe, "caster closed"))
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    const FIXED: FixedGgaPosition = FixedGgaPosition {
        lat_deg: GGA_LAT_DEG,
        lon_deg: GGA_LON_DEG,
    };

    /// The sentence fields for `FIXED` without a solved epoch.
    fn fixed_placeholder_position() -> GgaPosition {
        GgaPosition {
            lat_deg: GGA_LAT_DEG,
            lon_deg: GGA_LON_DEG,
            height_m: 0.0,
            fix_quality: 1,
            num_satellites: 10,
            hdop: 1.0,
        }
    }

    fn ntrip_driver(
        gga_fixed: Option<FixedGgaPosition>,
        caster: &FakeCaster,
        clock: &ManualClock,
    ) -> LiveDriver {
        let nav = read_fixture(&["nav", "KMS300DNK_R_20221591000_01H_MN.rnx"]);
        ntrip_driver_with_nav(&nav, gga_fixed, caster, clock)
    }

    fn ntrip_driver_with_nav(
        nav: &Path,
        gga_fixed: Option<FixedGgaPosition>,
        caster: &FakeCaster,
        clock: &ManualClock,
    ) -> LiveDriver {
        LiveDriver::from_ntrip(
            nav,
            1.0,
            false,
            NtripConfigInput {
                host: "caster.example.com".to_string(),
                port: 2101,
                transport: Transport::Plain,
                mount: "example".to_string(),
                user: String::new(),
                pass: String::new(),
                gga_fixed,
            },
            LiveIo {
                clock: Box::new(clock.clone()),
                connector: Box::new(caster.clone()),
            },
        )
        .expect("driver")
    }

    /// The solve of the first ESBC replay epoch, and a failed solve of that
    /// epoch cut to three pseudoranges.
    fn esbc_solves() -> (
        sidereon::Result<ReceiverSolution>,
        sidereon::Result<ReceiverSolution>,
    ) {
        let obs = read_fixture(&["obs", "ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx"]);
        let nav = read_fixture(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]);
        let replay = ReplayDriver::from_files(&obs, &nav, 10.0, true).expect("replay");
        let MonitorFrame::Replay(frame) = replay.frame_at(0).expect("frame");
        let mut inputs = replay.epochs[0].inputs.clone();
        inputs.observations.truncate(3);
        let failed = sidereon::solve_spp_batch_serial(
            &replay.nav,
            std::slice::from_ref(&inputs),
            true,
            SolvePolicy::default(),
        )
        .into_iter()
        .next()
        .expect("solve result");
        assert!(failed.is_err(), "three pseudoranges solved");
        (frame.solution, failed)
    }

    /// The sentence fields for a solved epoch without a fixed position.
    fn solved_gga_position(solved: &sidereon::Result<ReceiverSolution>) -> GgaPosition {
        let solution = solved.as_ref().expect("solved epoch");
        let geodetic = solution.geodetic.expect("geodetic position");
        GgaPosition {
            lat_deg: rad_to_deg_ref(geodetic.lat_rad),
            lon_deg: rad_to_deg_ref(geodetic.lon_rad),
            height_m: geodetic.height_m,
            fix_quality: 1,
            num_satellites: u8::try_from(solution.used_sats.len()).expect("count"),
            hdop: solution.dop.as_ref().expect("dop").hdop,
        }
    }

    fn assert_position_bits(actual: &GgaPosition, expected: &GgaPosition) {
        assert_eq!(actual.lat_deg.to_bits(), expected.lat_deg.to_bits());
        assert_eq!(actual.lon_deg.to_bits(), expected.lon_deg.to_bits());
        assert_eq!(actual.height_m.to_bits(), expected.height_m.to_bits());
        assert_eq!(actual.fix_quality, expected.fix_quality);
        assert_eq!(actual.num_satellites, expected.num_satellites);
        assert_eq!(actual.hdop.to_bits(), expected.hdop.to_bits());
    }

    /// Checks `sentence` against `expected`, the `format_gga` output for
    /// `position` at `utc_seconds_of_day`, and against the formatter itself.
    fn assert_sentence(
        sentence: &[u8],
        position: &GgaPosition,
        utc_seconds_of_day: f64,
        expected: &str,
    ) {
        assert_eq!(String::from_utf8_lossy(sentence), expected);
        let reference = format_gga(position, utc_seconds_of_day).expect("reference sentence");
        assert_eq!(sentence, reference.as_slice());
    }

    #[test]
    fn utc_seconds_of_day_reads_the_wall_clock_time_of_day() {
        for (time, expected) in [
            (utc_on(0, 12, 34, 56, 750), 45_296.75_f64),
            (utc_on(0, 0, 0, 0, 0), 0.0),
            (utc_on(0, 23, 59, 59, 750), 86_399.75),
            (utc_on(1, 0, 0, 0, 250), 0.25),
            (UNIX_EPOCH, 0.0),
            (UNIX_EPOCH - Duration::from_millis(250), 86_399.75),
            (UNIX_EPOCH - Duration::from_secs(86_400), 0.0),
        ] {
            assert_eq!(
                utc_seconds_of_day(time).to_bits(),
                expected.to_bits(),
                "{time:?}"
            );
        }
    }

    /// With a fixed position the first sentence goes out on the read that
    /// takes the caster's acceptance, before any epoch is solved, so a
    /// caster that waits for a position starts streaming.
    #[test]
    fn fixed_position_is_sent_when_the_caster_accepts() {
        let rtcm = include_bytes!(
            "../../../crates/sidereon-core/tests/fixtures/rtcm/gmsd7_20121014.rtcm3"
        );
        let caster = FakeCaster::with(|script| {
            script.hold_acceptance = true;
            script.payload = rtcm.to_vec();
        });
        let clock = ManualClock::new(Duration::from_millis(1_250), utc_on(0, 12, 34, 56, 750));
        let mut driver = ntrip_driver(Some(FIXED), &caster, &clock);

        assert!(driver.poll_live().expect("poll").is_empty());
        assert_eq!(caster.connections(), 1);
        let writes = caster.writes(0);
        assert_eq!(writes.len(), 1);
        assert!(writes[0].starts_with(b"GET /example HTTP/1.1\r\n"));
        clock.advance(Duration::from_secs(30));
        assert!(driver.poll_live().expect("poll").is_empty());
        assert_eq!(driver.status_text(), "ntrip connecting");
        assert_eq!(caster.writes(0).len(), 1);

        caster.accept();
        assert!(driver.poll_live().expect("poll").is_empty());
        assert_eq!(driver.status_text(), "streaming");
        assert_eq!(driver.total_frames, 0);
        let writes = caster.writes(0);
        assert_eq!(writes.len(), 2);
        assert_sentence(
            &writes[1],
            &fixed_placeholder_position(),
            45_326.75,
            "$GPGGA,123526.75,3725.3200000,N,12205.0280000,W,1,10,1.00,0.0,M,,,,*12\r\n",
        );

        let frames = driver.poll_live().expect("poll");
        let Some(MonitorFrame::Replay(last)) = frames.last() else {
            panic!("the payload after the sentence produced no epoch");
        };
        assert_eq!(driver.gga_fix, GgaFix::from_solution(&last.solution));
        assert_eq!(caster.writes(0).len(), 2);
    }

    #[test]
    fn ntrip_gga_carries_fields_from_a_placed_msm_epoch() {
        let (bytes, messages, times) = esbc_stream();
        let nav = read_fixture(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]);
        let caster = FakeCaster::with(|script| script.hold_acceptance = true);
        let clock = ManualClock::new(Duration::ZERO, utc_on(0, 12, 34, 56, 750));
        let mut driver = ntrip_driver_with_nav(&nav, None, &caster, &clock);

        assert!(driver.poll_live().expect("connect").is_empty());
        assert_eq!(caster.writes(0).len(), 1);
        caster.accept();
        assert!(driver.poll_live().expect("acceptance").is_empty());
        assert_eq!(driver.status_text(), "streaming");
        assert_eq!(caster.writes(0).len(), 1);

        clock.advance(Duration::from_millis(500));
        caster.send_payload(&bytes);
        let frames = driver.poll_live().expect("stream payload");
        let systems = assert_frames_are_direct_solves(&driver, &frames, &messages, &times);
        use GnssSystem::{BeiDou, Galileo, Gps};
        assert_eq!(systems, [Gps, Galileo, BeiDou, Gps, Galileo, BeiDou]);
        assert_eq!(driver.mapper.unplaced(), 2);

        let MonitorFrame::Replay(last) = frames.last().expect("last epoch");
        let solution = last.solution.as_ref().expect("live fix");
        let geodetic = solution.geodetic.expect("geodetic position");
        let expected = GgaPosition {
            lat_deg: rad_to_deg_ref(geodetic.lat_rad),
            lon_deg: rad_to_deg_ref(geodetic.lon_rad),
            height_m: geodetic.height_m,
            fix_quality: 1,
            num_satellites: u8::try_from(solution.used_sats.len()).expect("count"),
            hdop: solution.dop.as_ref().expect("dop").hdop,
        };
        let writes = caster.writes(0);
        assert_eq!(writes.len(), 2);
        assert_eq!(
            writes[1],
            format_gga(&expected, 45_297.25).expect("sentence")
        );

        caster.end_stream();
        assert!(driver.poll_live().expect("end of stream").is_empty());
        clock.advance(Duration::from_secs(1));
        assert!(driver.poll_live().expect("reconnect").is_empty());
        assert_eq!(caster.writes(1).len(), 1);
        caster.accept();
        assert!(driver.poll_live().expect("acceptance").is_empty());
        let writes = caster.writes(1);
        assert_eq!(writes.len(), 2);
        assert_eq!(
            writes[1],
            format_gga(&expected, 45_298.25).expect("sentence")
        );
    }

    /// Idle reads keep servicing the sentence. It is due once the monotonic
    /// clock has advanced ten seconds, whatever the wall clock does, and it
    /// carries the wall clock's UTC time of day. A new connection gets its
    /// first sentence as soon as the caster accepts it.
    #[test]
    fn gga_is_paced_by_monotonic_time_and_carries_utc() {
        let caster = FakeCaster::default();
        let clock = ManualClock::new(Duration::from_millis(1_250), utc_on(0, 23, 59, 50, 250));
        let mut driver = ntrip_driver(Some(FIXED), &caster, &clock);
        let position = fixed_placeholder_position();

        driver.poll_live().expect("poll");
        let writes = caster.writes(0);
        assert_eq!(writes.len(), 2);
        assert_sentence(
            &writes[1],
            &position,
            86_390.25,
            "$GPGGA,235950.25,3725.3200000,N,12205.0280000,W,1,10,1.00,0.0,M,,,,*1E\r\n",
        );

        clock.advance(Duration::from_nanos(9_999_999_999));
        driver.poll_live().expect("poll");
        assert_eq!(caster.writes(0).len(), 2);

        // Exactly ten seconds, across UTC midnight.
        clock.advance(Duration::from_nanos(1));
        driver.poll_live().expect("poll");
        let writes = caster.writes(0);
        assert_eq!(writes.len(), 3);
        assert_sentence(
            &writes[2],
            &position,
            0.25,
            "$GPGGA,000000.25,3725.3200000,N,12205.0280000,W,1,10,1.00,0.0,M,,,,*16\r\n",
        );

        // The wall clock is stepped an hour ahead three seconds later.
        clock.advance(Duration::from_secs(3));
        clock.set_utc(utc_on(1, 1, 0, 3, 250));
        driver.poll_live().expect("poll");
        assert_eq!(caster.writes(0).len(), 3);
        clock.advance(Duration::from_secs(7));
        driver.poll_live().expect("poll");
        let writes = caster.writes(0);
        assert_eq!(writes.len(), 4);
        assert_sentence(
            &writes[3],
            &position,
            3_610.25,
            "$GPGGA,010010.25,3725.3200000,N,12205.0280000,W,1,10,1.00,0.0,M,,,,*16\r\n",
        );

        // It is stepped two hours back, into the previous UTC day.
        clock.advance(Duration::from_secs(3));
        clock.set_utc(utc_on(0, 23, 0, 13, 250));
        driver.poll_live().expect("poll");
        assert_eq!(caster.writes(0).len(), 4);
        clock.advance(Duration::from_secs(7));
        driver.poll_live().expect("poll");
        let writes = caster.writes(0);
        assert_eq!(writes.len(), 5);
        assert_sentence(
            &writes[4],
            &position,
            82_820.25,
            "$GPGGA,230020.25,3725.3200000,N,12205.0280000,W,1,10,1.00,0.0,M,,,,*15\r\n",
        );

        // The caster ends the stream; the reconnect waits one second.
        caster.end_stream();
        clock.advance(Duration::from_millis(250));
        driver.poll_live().expect("poll");
        assert!(driver.status_text().starts_with("reconnecting"));
        clock.advance(Duration::from_millis(999));
        driver.poll_live().expect("poll");
        assert_eq!(caster.connections(), 1);
        clock.advance(Duration::from_millis(1));
        driver.poll_live().expect("poll");
        assert_eq!(caster.connections(), 2);
        assert_eq!(caster.writes(0).len(), 5);
        let writes = caster.writes(1);
        assert_eq!(writes.len(), 2);
        assert!(writes[0].starts_with(b"GET /example HTTP/1.1\r\n"));
        assert_sentence(
            &writes[1],
            &position,
            82_821.5,
            "$GPGGA,230021.50,3725.3200000,N,12205.0280000,W,1,10,1.00,0.0,M,,,,*16\r\n",
        );
    }

    /// Without a fixed position nothing is sent until an epoch solves, and
    /// nothing while the latest epoch failed.
    #[test]
    fn gga_waits_for_a_fixed_position_or_solved_epoch() {
        let caster = FakeCaster::default();
        let clock = ManualClock::new(Duration::from_millis(1_250), utc_on(0, 12, 34, 56, 750));
        let mut driver = ntrip_driver(None, &caster, &clock);
        driver.poll_live().expect("poll");
        assert_eq!(driver.status_text(), "streaming");
        for _ in 0..3 {
            clock.advance(Duration::from_secs(10));
            driver.poll_live().expect("poll");
        }
        assert_eq!(caster.writes(0).len(), 1);

        let (solved, failed) = esbc_solves();
        driver.gga_fix = GgaFix::from_solution(&failed);
        driver.poll_live().expect("poll");
        assert_eq!(caster.writes(0).len(), 1);

        driver.gga_fix = GgaFix::from_solution(&solved);
        clock.advance(Duration::from_millis(500));
        driver.poll_live().expect("poll");
        let writes = caster.writes(0);
        assert_eq!(writes.len(), 2);
        assert_sentence(
            &writes[1],
            &solved_gga_position(&solved),
            45_327.25,
            "$GPGGA,123527.25,5529.6145950,N,00827.4095691,E,1,24,0.59,59.1,M,,,,*35\r\n",
        );

        driver.gga_fix = GgaFix::from_solution(&failed);
        clock.advance(Duration::from_secs(10));
        driver.poll_live().expect("poll");
        assert_eq!(caster.writes(0).len(), 2);
    }

    /// Without a fixed position the latest solved epoch outlives a
    /// reconnect. The new connection is sent it, with the current UTC time
    /// of day, on the read that takes the caster's acceptance, before any
    /// epoch is solved on that connection and less than ten seconds after
    /// the previous connection's last sentence.
    #[test]
    fn latest_solved_epoch_is_sent_when_a_reconnect_is_accepted() {
        let caster = FakeCaster::with(|script| script.hold_acceptance = true);
        let clock = ManualClock::new(Duration::from_millis(1_250), utc_on(0, 12, 34, 56, 750));
        let mut driver = ntrip_driver(None, &caster, &clock);
        let (solved, _) = esbc_solves();
        let expected = solved_gga_position(&solved);

        driver.poll_live().expect("poll");
        caster.accept();
        driver.poll_live().expect("poll");
        assert_eq!(driver.status_text(), "streaming");
        assert_eq!(caster.writes(0).len(), 1);

        driver.gga_fix = GgaFix::from_solution(&solved);
        clock.advance(Duration::from_millis(500));
        driver.poll_live().expect("poll");
        let writes = caster.writes(0);
        assert_eq!(writes.len(), 2);
        assert_sentence(
            &writes[1],
            &expected,
            45_297.25,
            "$GPGGA,123457.25,5529.6145950,N,00827.4095691,E,1,24,0.59,59.1,M,,,,*33\r\n",
        );

        // The caster ends the stream two seconds later; the reconnect waits
        // one second and the new caster holds its answer five seconds more.
        caster.end_stream();
        clock.advance(Duration::from_secs(2));
        driver.poll_live().expect("poll");
        assert!(driver.status_text().starts_with("reconnecting"));
        clock.advance(Duration::from_secs(1));
        driver.poll_live().expect("poll");
        assert_eq!(caster.connections(), 2);
        clock.advance(Duration::from_secs(5));
        driver.poll_live().expect("poll");
        assert_eq!(driver.status_text(), "ntrip connecting");
        let writes = caster.writes(1);
        assert_eq!(writes.len(), 1);
        assert!(writes[0].starts_with(b"GET /example HTTP/1.1\r\n"));

        caster.accept();
        driver.poll_live().expect("poll");
        assert_eq!(driver.status_text(), "streaming");
        assert_eq!(driver.total_frames, 0);
        assert_eq!(caster.writes(0).len(), 2);
        let writes = caster.writes(1);
        assert_eq!(writes.len(), 2);
        assert_sentence(
            &writes[1],
            &expected,
            45_305.25,
            "$GPGGA,123505.25,5529.6145950,N,00827.4095691,E,1,24,0.59,59.1,M,,,,*35\r\n",
        );
    }

    #[test]
    fn gga_fields_come_from_the_fixed_pair_or_the_solved_epoch() {
        let (solved, failed) = esbc_solves();
        let solution = solved.as_ref().expect("solved epoch");
        let geodetic = solution.geodetic.expect("geodetic position");
        let hdop = solution.dop.as_ref().expect("dop").hdop;
        let used = solution.used_sats.len();
        assert_ne!(used, 10);
        assert_ne!(hdop.to_bits(), 1.0_f64.to_bits());
        let fix = GgaFix::from_solution(&solved).expect("fix");
        let solved_position = GgaPosition {
            lat_deg: rad_to_deg_ref(geodetic.lat_rad),
            lon_deg: rad_to_deg_ref(geodetic.lon_rad),
            height_m: geodetic.height_m,
            fix_quality: 1,
            num_satellites: u8::try_from(used).expect("count"),
            hdop,
        };

        let live = gga_position(None, Some(&fix)).expect("solved epoch");
        assert_position_bits(&live, &solved_position);

        let both = gga_position(Some(FIXED), Some(&fix)).expect("fixed and solved");
        assert_position_bits(
            &both,
            &GgaPosition {
                lat_deg: 37.4220,
                lon_deg: -122.0838,
                ..solved_position.clone()
            },
        );

        let fixed_only = gga_position(Some(FIXED), None).expect("fixed position");
        assert_position_bits(&fixed_only, &fixed_placeholder_position());

        let mut without_dop = solution.clone();
        without_dop.dop = None;
        let fix_without_dop = GgaFix::from_solution(&Ok(without_dop)).expect("fix");
        assert_eq!(fix_without_dop.hdop, None);
        assert_position_bits(
            &gga_position(None, Some(&fix_without_dop)).expect("solved epoch"),
            &GgaPosition {
                hdop: 1.0,
                ..solved_position.clone()
            },
        );

        let mut crowded = solution.clone();
        crowded.used_sats = vec![solution.used_sats[0]; 120];
        let crowded_fix = GgaFix::from_solution(&Ok(crowded)).expect("fix");
        assert_eq!(crowded_fix.satellites, 99);

        assert_eq!(GgaFix::from_solution(&failed), None);
        assert!(gga_position(None, None).is_none());
        assert_position_bits(
            &gga_position(Some(FIXED), GgaFix::from_solution(&failed).as_ref())
                .expect("fixed position"),
            &fixed_placeholder_position(),
        );
    }

    #[test]
    fn gga_formatter_and_write_failures_are_returned() {
        let mut config = NtripConfig::default();
        config.host = "caster.example.com".to_string();
        config.mountpoint = "example".to_string();
        config.gga_interval_s = Some(NTRIP_GGA_INTERVAL_S);
        let mut machine = NtripClientMachine::new(config);
        machine.connection_request().expect("request");
        machine.push(CASTER_ACCEPT);
        assert_eq!(machine.state(), NtripState::Streaming);
        let valid = GgaPosition {
            lat_deg: -33.8568,
            lon_deg: 151.2153,
            ..fixed_placeholder_position()
        };
        let mut sink = Vec::new();

        let invalid = GgaPosition {
            hdop: f64::NAN,
            ..valid.clone()
        };
        let error =
            write_due_gga(&mut machine, &mut sink, 5.0, &invalid, 3_600.0).expect_err("NaN HDOP");
        assert!(
            format!("{error:#}").contains("format NTRIP GGA sentence"),
            "{error:#}"
        );
        write_due_gga(&mut machine, &mut sink, 5.0, &valid, 86_400.0)
            .expect_err("UTC outside the day");
        assert!(sink.is_empty());

        assert!(write_due_gga(&mut machine, &mut sink, 5.0, &valid, 3_600.0).expect("due"));
        assert_sentence(
            &sink,
            &valid,
            3_600.0,
            "$GPGGA,010000.00,3351.4080000,S,15112.9180000,E,1,10,1.00,0.0,M,,,,*1D\r\n",
        );
        let written = sink.len();

        assert!(!write_due_gga(&mut machine, &mut sink, 14.75, &valid, 3_609.75).expect("not due"));
        assert_eq!(sink.len(), written);

        let error = write_due_gga(&mut machine, &mut FailingWriter, 15.0, &valid, 3_610.0)
            .expect_err("write failure");
        assert!(
            format!("{error:#}").contains("send NTRIP GGA sentence"),
            "{error:#}"
        );

        let caster = FakeCaster::with(|script| script.fail_gga_writes = true);
        let clock = ManualClock::new(Duration::from_millis(1_250), utc_on(0, 12, 34, 56, 750));
        let mut driver = ntrip_driver(Some(FIXED), &caster, &clock);
        let error = driver.poll_live().expect_err("write failure");
        assert!(
            format!("{error:#}").contains("send NTRIP GGA sentence"),
            "{error:#}"
        );
    }

    #[test]
    fn tcp_source_sends_no_gga() {
        let caster = FakeCaster::default();
        let clock = ManualClock::new(Duration::from_millis(1_250), utc_on(0, 12, 34, 56, 750));
        let nav = read_fixture(&["nav", "KMS300DNK_R_20221591000_01H_MN.rnx"]);
        let mut driver = LiveDriver::from_tcp(
            &nav,
            1.0,
            false,
            TcpConfigInput {
                host: "source.example.com".to_string(),
                port: 5000,
            },
            LiveIo {
                clock: Box::new(clock.clone()),
                connector: Box::new(caster.clone()),
            },
        )
        .expect("driver");
        let (solved, _) = esbc_solves();
        driver.gga_fix = GgaFix::from_solution(&solved);
        for _ in 0..3 {
            driver.poll_live().expect("poll");
            clock.advance(Duration::from_secs(10));
        }
        assert_eq!(driver.status_text(), "tcp connected");
        assert_eq!(caster.connections(), 1);
        assert!(caster.writes(0).is_empty());
    }

    fn buffer_text(backend: &TestBackend) -> String {
        let buffer = backend.buffer();
        let area = buffer.area;
        let mut out = String::new();
        for y in area.y..area.y + area.height {
            for x in area.x..area.x + area.width {
                out.push_str(buffer[(x, y)].symbol());
            }
            out.push('\n');
        }
        out
    }
}
