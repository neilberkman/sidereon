use sidereon_core::astro::constants::time::SECONDS_PER_DAY_I64;
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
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
use sidereon::GnssSystem;

use sidereon::{metrics_from_position_covariance, vertical_radius_at};
use sidereon_core::ntrip::{
    GgaPosition, NtripClientMachine, NtripConfig, NtripCredentials, NtripEvent, NtripVersion,
};
use sidereon_core::positioning::{Observation, ReceiverSolution};

use crate::msm_epoch::{EpochError, MsmEpoch, RtcmEpochMapper};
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
/// MSM messages one station's open sequence may hold; one more drops it.
const MAX_SEQUENCE_MESSAGES: usize = 64;
/// Stations with an open MSM sequence at once; one more drops the oldest.
const MAX_SEQUENCE_STATIONS: usize = 16;
/// Solved live frames held for display while it is paused; one more drops the
/// oldest.
const MAX_QUEUED_LIVE_FRAMES: usize = 4096;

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
    let driver = match mode {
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

    let mut monitor = Monitor::new(driver, &obs_label, &nav_label);
    monitor.start()?;

    let mut terminal = TerminalSession::enter()?;
    let mut last_tick = Instant::now();

    loop {
        terminal.draw(|frame| render(frame, &monitor.state))?;

        let timeout = TICK_RATE
            .checked_sub(last_tick.elapsed())
            .unwrap_or(Duration::ZERO);
        if event::poll(timeout)? {
            if let Event::Key(key) = event::read()? {
                if key.kind == KeyEventKind::Release {
                    continue;
                }
                match monitor.handle_key(key.code)? {
                    KeyOutcome::Quit => break,
                    KeyOutcome::PauseToggled => last_tick = Instant::now(),
                    KeyOutcome::Handled => {}
                }
            }
        }

        if last_tick.elapsed() >= TICK_RATE {
            let elapsed = last_tick.elapsed();
            last_tick = Instant::now();
            monitor.tick(elapsed)?;
        }
    }
    Ok(())
}

/// What a key did to the monitor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KeyOutcome {
    Quit,
    PauseToggled,
    Handled,
}

/// The driver and the display state it advances: at startup, on each tick and
/// on each key.
struct Monitor {
    driver: TuiDriver,
    state: TuiState,
    /// The epoch numbers of the frames applied to the display, in order.
    #[cfg(test)]
    shown: Vec<usize>,
}

impl Monitor {
    fn new(driver: TuiDriver, obs_label: &str, nav_label: &str) -> Self {
        let state = TuiState::new(
            obs_label,
            nav_label,
            driver.total_epochs(),
            driver.speed(),
            driver.is_paused(),
        );
        let mut monitor = Self {
            driver,
            state,
            #[cfg(test)]
            shown: Vec::new(),
        };
        monitor.refresh_status();
        monitor
    }

    /// Load the first replay epoch, or the live frames the first read
    /// completes: all of them, or only the first while paused.
    fn start(&mut self) -> Result<()> {
        let frames = self.driver.start()?;
        self.show(frames);
        Ok(())
    }

    /// Advance replay by the wall time since the last tick, or service the
    /// live source and show the frames the display takes.
    fn tick(&mut self, wall_delta: Duration) -> Result<()> {
        let frames = self.driver.advance(wall_delta)?;
        self.show(frames);
        Ok(())
    }

    fn handle_key(&mut self, code: KeyCode) -> Result<KeyOutcome> {
        match code {
            KeyCode::Char('q') => return Ok(KeyOutcome::Quit),
            KeyCode::Char(' ') => {
                self.driver.toggle_pause();
                self.state.set_paused(self.driver.is_paused());
                self.refresh_status();
                return Ok(KeyOutcome::PauseToggled);
            }
            KeyCode::Char('+') | KeyCode::Char('=') => {
                self.driver.speed_up();
                self.state.set_speed(self.driver.speed());
                self.refresh_status();
            }
            KeyCode::Char('-') => {
                self.driver.speed_down();
                self.state.set_speed(self.driver.speed());
                self.refresh_status();
            }
            KeyCode::Right | KeyCode::Down if self.driver.is_paused() => {
                let frame = self.driver.step_forward()?;
                self.show(frame);
            }
            KeyCode::Left | KeyCode::Up if self.driver.is_paused() => {
                let frame = self.driver.step_backward()?;
                self.show(frame);
            }
            _ => {}
        }
        Ok(KeyOutcome::Handled)
    }

    fn show(&mut self, frames: impl IntoIterator<Item = MonitorFrame>) {
        for frame in frames {
            self.state.apply_frame(&frame);
            #[cfg(test)]
            self.shown.push(frame.number());
        }
        self.refresh_status();
    }

    fn refresh_status(&mut self) {
        self.state.connection_status = self.driver.status_text();
        self.state.stream_health = self.driver.stream_health_lines();
    }
}

enum TuiDriver {
    Replay(Box<ReplayDriver>),
    Live(Box<LiveDriver>),
}

impl TuiDriver {
    fn start(&mut self) -> Result<Vec<MonitorFrame>> {
        match self {
            Self::Replay(driver) => Ok(driver.step_forward()?.into_iter().collect()),
            Self::Live(driver) => {
                driver.service()?;
                Ok(driver.take_display_frames())
            }
        }
    }

    fn step_forward(&mut self) -> Result<Option<MonitorFrame>> {
        match self {
            Self::Replay(driver) => driver.step_forward(),
            Self::Live(driver) => Ok(driver.step_forward()),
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
                driver.service()?;
                Ok(driver.take_display_frames())
            }
        }
    }

    fn speed(&self) -> f64 {
        match self {
            Self::Replay(driver) => driver.speed(),
            Self::Live(driver) => driver.speed(),
        }
    }

    fn speed_up(&mut self) {
        if let Self::Replay(driver) = self {
            driver.speed_up();
        }
    }

    fn speed_down(&mut self) {
        if let Self::Replay(driver) = self {
            driver.speed_down();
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

    /// The replay's epoch count; a live stream has no known total.
    fn total_epochs(&self) -> Option<usize> {
        match self {
            Self::Replay(driver) => Some(driver.len()),
            Self::Live(_) => None,
        }
    }

    fn status_text(&self) -> String {
        match self {
            Self::Replay(driver) => driver.status_text(),
            Self::Live(driver) => driver.status_text(),
        }
    }

    fn stream_health_lines(&self) -> Vec<String> {
        match self {
            Self::Replay(_) => Vec::new(),
            Self::Live(driver) => driver.stream_health_lines(),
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

type MsmEpochs = BTreeMap<(GnssSystem, u32), Result<MsmEpoch, EpochError>>;

/// One station's MSM messages for one physical epoch, complete.
#[derive(Debug)]
struct MsmSequence {
    station_id: u16,
    messages: Vec<MsmMessage>,
    epochs: MsmEpochs,
}

/// An open station sequence: the MSM messages of one physical epoch so far.
#[derive(Debug)]
struct PendingSequence {
    epoch_field: (GnssSystem, u32),
    /// Order in which the open sequences began.
    opened: u64,
    messages: Vec<MsmMessage>,
    epochs: MsmEpochs,
}

/// Assembles each reference station's MSM messages into complete sequences.
///
/// Every message of a station (DF003) for one physical epoch carries the
/// multiple message bit (DF393) set, except the last, which may be of another
/// system. A sequence is released once, with that last message, whatever reads
/// carried its bytes. A message for another epoch, a sequence that grows past
/// [`MAX_SEQUENCE_MESSAGES`], a station past [`MAX_SEQUENCE_STATIONS`] and the
/// end of a connection drop the open sequence, which is counted, so its
/// messages never join a later sequence.
#[derive(Debug)]
struct MsmSequenceAssembler {
    pending: BTreeMap<u16, PendingSequence>,
    opened: u64,
    dropped_sequences: usize,
    dropped_messages: usize,
    last_drop: Option<String>,
}

impl MsmSequenceAssembler {
    fn new() -> Self {
        Self {
            pending: BTreeMap::new(),
            opened: 0,
            dropped_sequences: 0,
            dropped_messages: 0,
            last_drop: None,
        }
    }

    /// Add a message to its station's sequence, returning the sequence when
    /// the message completes it.
    fn push(&mut self, message: MsmMessage, mapper: &mut RtcmEpochMapper) -> Option<MsmSequence> {
        let station_id = message.header.reference_station_id;
        let epoch_field = (message.system, message.header.epoch_time);
        if let Some(pending) = self.pending.get(&station_id) {
            if !mapper.same_epoch(station_id, pending.epoch_field, epoch_field) {
                self.drop_sequence(station_id, "epoch changed", mapper);
            } else if pending.messages.len() >= MAX_SEQUENCE_MESSAGES {
                self.drop_sequence(station_id, "too many messages", mapper);
            }
        }
        if !self.pending.contains_key(&station_id) {
            if self.pending.len() >= MAX_SEQUENCE_STATIONS {
                if let Some(oldest) = self
                    .pending
                    .iter()
                    .min_by_key(|(_, pending)| pending.opened)
                    .map(|(station, _)| *station)
                {
                    self.drop_sequence(oldest, "too many stations", mapper);
                }
            }
            self.pending.insert(
                station_id,
                PendingSequence {
                    epoch_field,
                    opened: self.opened,
                    messages: Vec::new(),
                    epochs: BTreeMap::new(),
                },
            );
            self.opened += 1;
        }
        let last = !message.header.multiple_message;
        let pending = self.pending.get_mut(&station_id)?;
        // Each received field advances the clock. Keep the first successful
        // placement for each group, and settle an unknown GLONASS day once a
        // later message in the sequence gives this station its receiver time.
        let placed = mapper.place_station_epoch(station_id, epoch_field.0, epoch_field.1);
        match pending.epochs.entry(epoch_field) {
            Entry::Vacant(entry) => {
                entry.insert(placed);
            }
            Entry::Occupied(mut entry) => {
                if entry.get().is_err() && placed.is_ok() {
                    *entry.get_mut() = placed;
                }
            }
        }
        if placed.is_ok() {
            for (&(system, field), slot) in &mut pending.epochs {
                if matches!(slot, Err(EpochError::GlonassDayUnsettled { .. })) {
                    if let Ok(resolved) = mapper.resolve_station_epoch(station_id, system, field) {
                        *slot = Ok(resolved);
                    }
                }
            }
        }
        pending.messages.push(message);
        if !last {
            return None;
        }
        self.pending.remove(&station_id).map(|pending| MsmSequence {
            station_id,
            messages: pending.messages,
            epochs: pending.epochs,
        })
    }

    /// Drop every open sequence, reporting any epochs in them that could not
    /// be placed.
    fn drop_all(&mut self, reason: &str, mapper: &mut RtcmEpochMapper) {
        let stations: Vec<u16> = self.pending.keys().copied().collect();
        for station_id in stations {
            self.drop_sequence(station_id, reason, mapper);
        }
    }

    fn drop_sequence(&mut self, station_id: u16, reason: &str, mapper: &mut RtcmEpochMapper) {
        if let Some(mut pending) = self.pending.remove(&station_id) {
            for message in &pending.messages {
                let key = (message.system, message.header.epoch_time);
                if let Some(Err(error)) = pending.epochs.remove(&key) {
                    mapper.solve_time(Err(error));
                }
            }
            self.dropped_sequences = self.dropped_sequences.saturating_add(1);
            self.dropped_messages = self.dropped_messages.saturating_add(pending.messages.len());
            self.last_drop = Some(format!("station {station_id}: {reason}"));
        }
    }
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

fn ntrip_machine(input: &NtripConfigInput) -> NtripClientMachine {
    let credentials = if input.user.is_empty() || input.pass.is_empty() {
        None
    } else {
        Some(NtripCredentials {
            username: input.user.clone(),
            password: input.pass.clone(),
        })
    };
    let mut ntrip_config = NtripConfig::default();
    ntrip_config.host = transport::host_without_zone(&input.host).into_owned();
    ntrip_config.port = input.port;
    ntrip_config.mountpoint = input.mount.clone();
    ntrip_config.version = NtripVersion::Rev2;
    ntrip_config.credentials = credentials;
    ntrip_config.user_agent_product = format!("sidereon/{}", env!("CARGO_PKG_VERSION"));
    ntrip_config.gga_interval_s = Some(NTRIP_GGA_INTERVAL_S);
    NtripClientMachine::new(ntrip_config)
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
    sequences: MsmSequenceAssembler,
    mapper: RtcmEpochMapper,
    /// Solved frames the display has not taken yet, oldest first.
    queue: VecDeque<MonitorFrame>,
    /// Frames the display has taken.
    displayed: usize,
    /// Frames dropped from the front of a full queue.
    dropped_frames: usize,
    reconnect_attempts: usize,
    /// Monotonic time at which the next reconnect may start.
    pending_reconnect_at: Option<Duration>,
    /// Live frames solved so far; the last one's epoch number.
    total_frames: usize,
    /// Frames the RTCM reader refused (truncated or malformed bodies, and
    /// departures from the format), counted rather than dropped.
    rtcm_errors: usize,
    /// The most recent refusal, shown in the connection status.
    last_rtcm_error: Option<String>,
    /// Connection ends that cut off a frame, whose bytes were discarded.
    cut_frames: usize,
    /// Bytes of the frames cut off by connection ends.
    cut_bytes: usize,
    /// Why the connection that cut off the latest frame ended.
    last_cut: Option<String>,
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
        Self::new(nav_path, speed, paused, LiveSourceConfig::Ntrip(input), io)
    }

    fn from_tcp(
        nav_path: &Path,
        speed: f64,
        paused: bool,
        input: TcpConfigInput,
        io: LiveIo,
    ) -> Result<Self> {
        Self::new(nav_path, speed, paused, LiveSourceConfig::Tcp(input), io)
    }

    fn new(
        nav_path: &Path,
        speed: f64,
        paused: bool,
        source: LiveSourceConfig,
        io: LiveIo,
    ) -> Result<Self> {
        let nav = sidereon::load_rinex_nav(nav_path)
            .with_context(|| format!("load NAV {}", nav_path.display()))?;
        let mapper = RtcmEpochMapper::new(&nav);
        let sequences = MsmSequenceAssembler::new();
        let options =
            RinexSppOptions::new(SignalPolicy::default_for(3.05)?).with_initial_guess([0.0; 4]);
        let (tls, ntrip_machine, gga_fixed) = match &source {
            LiveSourceConfig::Ntrip(input) => {
                let tls = match input.transport {
                    Transport::Tls => {
                        Some(transport::tls_client_config(transport::mozilla_roots())?)
                    }
                    Transport::Plain => None,
                };
                (tls, Some(ntrip_machine(input)), input.gga_fixed)
            }
            LiveSourceConfig::Tcp(_) => (None, None, None),
        };
        Ok(Self {
            nav,
            options,
            timeline_speed: speed,
            paused,
            status: "disconnected".to_string(),
            source,
            tls,
            clock: io.clock,
            connector: io.connector,
            stream: None,
            ntrip_machine,
            assembler: SsrStreamAssembler::with_policy(RtcmPolicy::Lenient),
            sequences,
            mapper,
            queue: VecDeque::new(),
            displayed: 0,
            dropped_frames: 0,
            reconnect_attempts: 0,
            pending_reconnect_at: None,
            total_frames: 0,
            rtcm_errors: 0,
            last_rtcm_error: None,
            cut_frames: 0,
            cut_bytes: 0,
            last_cut: None,
            gga_fixed,
            gga_fix: None,
        })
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

    /// RTCM frame refusals, CRC failures, format departures, unplaced epochs
    /// and discarded partial frames, sequences or queued frames, with the
    /// latest reasons.
    fn stream_health_lines(&self) -> Vec<String> {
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
        if self.cut_frames != 0 {
            let mut text = format!(
                "partial rtcm frames dropped {} ({} bytes",
                self.cut_frames, self.cut_bytes
            );
            if let Some(reason) = &self.last_cut {
                text.push_str(&format!("; last: {reason}"));
            }
            text.push(')');
            parts.push(text);
        }
        if self.sequences.dropped_sequences != 0 {
            let mut text = format!(
                "partial sequences dropped {} ({} messages",
                self.sequences.dropped_sequences, self.sequences.dropped_messages
            );
            if let Some(reason) = &self.sequences.last_drop {
                text.push_str(&format!("; last: {reason}"));
            }
            text.push(')');
            parts.push(text);
        }
        if self.dropped_frames != 0 {
            parts.push(format!(
                "paused queue dropped {} frames",
                self.dropped_frames
            ));
        }
        parts
    }

    /// Read once from the live source, connecting first when due, and queue
    /// the frames of every station sequence the bytes complete. A paused
    /// display does not stop this. Idle reads still service due NTRIP GGA
    /// sentences.
    fn service(&mut self) -> Result<()> {
        if self.stream.is_none() {
            self.maybe_reconnect()?;
        }
        let Some(stream) = self.stream.as_mut() else {
            return Ok(());
        };

        let mut chunk = vec![0u8; READ_CHUNK];
        let read = match stream.read(&mut chunk) {
            Ok(0) => return self.end_connection("stream ended"),
            Ok(size) => size,
            // Nothing arrived within the read timeout.
            Err(error)
                if matches!(
                    error.kind(),
                    ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted
                ) =>
            {
                0
            }
            Err(error) => return self.end_connection(error),
        };
        chunk.truncate(read);
        self.ingest(&chunk)
    }

    /// The frames the display takes now: every queued frame, in order, or
    /// while paused only the session's first frame, until one is shown.
    fn take_display_frames(&mut self) -> Vec<MonitorFrame> {
        let frames: Vec<MonitorFrame> = if !self.paused {
            self.queue.drain(..).collect()
        } else if self.displayed == 0 {
            self.queue.pop_front().into_iter().collect()
        } else {
            Vec::new()
        };
        self.displayed += frames.len();
        frames
    }

    /// One manual step: the next queued frame.
    fn step_forward(&mut self) -> Option<MonitorFrame> {
        let frame = self.queue.pop_front();
        self.displayed += usize::from(frame.is_some());
        frame
    }

    /// Feed bytes read from the source (empty after an idle read), through the
    /// NTRIP response parser for an NTRIP source, to the RTCM reader in the
    /// order they came. A due GGA sentence is sent before solving new payloads,
    /// so a caster that waits for a position before streaming gets it as soon
    /// as it accepts, and again after solving with the new epoch's fields.
    fn ingest(&mut self, bytes: &[u8]) -> Result<()> {
        if let LiveSourceConfig::Tcp(_) = &self.source {
            if !bytes.is_empty() {
                self.ingest_rtcm(bytes)?;
            }
            return Ok(());
        }
        let events = if bytes.is_empty() {
            Vec::new()
        } else {
            let Some(machine) = &mut self.ntrip_machine else {
                bail!("missing ntrip machine");
            };
            machine.push(bytes)
        };
        let mut payloads = Vec::new();
        let mut ended: Option<String> = None;
        for event in events {
            match event {
                NtripEvent::Connected(_) => {
                    self.status = "streaming".to_string();
                }
                NtripEvent::Payload(payload) => payloads.push(payload),
                NtripEvent::Sourcetable(_) => {
                    self.status = "sourcetable".to_string();
                }
                NtripEvent::StreamEnded => {
                    ended = Some("stream ended".to_string());
                    break;
                }
                NtripEvent::StreamCorrupted { .. } => {
                    ended = Some("stream corrupted".to_string());
                    break;
                }
                NtripEvent::Rejected(rejection) => {
                    ended = Some(format!("rejected: {rejection:?}"));
                    break;
                }
            }
        }
        if ended.is_none() {
            self.service_gga()?;
        }
        for payload in &payloads {
            self.ingest_rtcm(payload)?;
        }
        if let Some(reason) = ended {
            return self.end_connection(reason);
        }
        if !payloads.is_empty() {
            self.service_gga()?;
        }
        Ok(())
    }

    fn ingest_rtcm(&mut self, payload: &[u8]) -> Result<()> {
        for parsed in self.assembler.push(payload) {
            self.absorb_parsed(parsed)?;
        }
        Ok(())
    }

    /// Add an MSM message to its station's sequence and solve the sequence it
    /// completes, or count and keep a refused frame's error for the status
    /// line.
    fn absorb_parsed(&mut self, parsed: sidereon_core::Result<Message>) -> Result<()> {
        match parsed {
            Ok(Message::Msm(message)) => {
                if let Some(sequence) = self.sequences.push(message, &mut self.mapper) {
                    self.solve_sequence(sequence)?;
                }
            }
            Ok(_) => {}
            Err(error) => {
                self.rtcm_errors = self.rtcm_errors.saturating_add(1);
                self.last_rtcm_error = Some(error.to_string());
            }
        }
        Ok(())
    }

    /// Close the connection and schedule the next. Whole frames left in the
    /// RTCM carry buffer are read first, and the bytes of a frame the end cut
    /// off are discarded and counted; the station sequences still open can
    /// no longer complete and are dropped and counted, so nothing from this
    /// connection joins a sequence of the next.
    fn end_connection(&mut self, reason: impl std::fmt::Display) -> Result<()> {
        let reason = reason.to_string();
        self.stream = None;
        let skipped = self.assembler.diagnostics().resync_bytes;
        let parsed = self.assembler.finish();
        let cut = self
            .assembler
            .diagnostics()
            .resync_bytes
            .saturating_sub(skipped);
        if cut != 0 {
            self.cut_frames = self.cut_frames.saturating_add(1);
            self.cut_bytes = self.cut_bytes.saturating_add(cut);
            self.last_cut = Some(reason.clone());
        }
        for parsed in parsed {
            self.absorb_parsed(parsed)?;
        }
        self.sequences.drop_all(&reason, &mut self.mapper);
        self.schedule_reconnect(reason);
        Ok(())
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

    /// Solve one station's complete sequence, an epoch for each system as
    /// the MSM conversion groups it, and queue the frames.
    fn solve_sequence(&mut self, sequence: MsmSequence) -> Result<()> {
        let station_id = sequence.station_id;
        let mapper = &mut self.mapper;
        let epochs = sidereon::spp_inputs_from_rtcm_msm(
            &sequence.messages,
            &self.nav,
            &self.options,
            |system, raw| mapper.solve_time(*sequence.epochs.get(&(system, raw))?),
        )
        .context("convert RTCM MSM stream")?;

        for epoch in epochs {
            let mut solved = sidereon::solve_spp_batch_serial(
                &self.nav,
                std::slice::from_ref(&epoch.inputs),
                true,
                SolvePolicy::default(),
            )
            .into_iter();
            let solution = solved.next().context("missing solve result")?;

            self.total_frames = self.total_frames.saturating_add(1);
            self.gga_fix = GgaFix::from_solution(&solution);

            let satellites = satellite_snapshots(&self.nav, &epoch.inputs, solution.as_ref().ok());
            self.queue_frame(MonitorFrame::Live(LiveFrame {
                number: self.total_frames,
                station_id,
                epoch: epoch.epoch,
                observations: epoch.inputs.observations,
                solution,
                satellites,
            }));
        }

        Ok(())
    }

    fn queue_frame(&mut self, frame: MonitorFrame) {
        if self.queue.len() >= MAX_QUEUED_LIVE_FRAMES {
            self.queue.pop_front();
            self.dropped_frames = self.dropped_frames.saturating_add(1);
        }
        self.queue.push_back(frame);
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
    const DAY_NS: u128 = SECONDS_PER_DAY_I64 as u128 * 1_000_000_000;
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
    Live(LiveFrame),
}

impl MonitorFrame {
    /// The epoch number the display shows for this frame.
    #[cfg(test)]
    fn number(&self) -> usize {
        match self {
            Self::Replay(frame) => frame.replay_index + 1,
            Self::Live(frame) => frame.number,
        }
    }
}

#[derive(Debug)]
struct ReplayFrame {
    replay_index: usize,
    raw_epoch: Option<usize>,
    epoch: ObsEpochTime,
    observation_count: usize,
    solution: sidereon::Result<ReceiverSolution>,
    satellites: Vec<SatelliteSnapshot>,
}

/// One system's epoch of a station's complete MSM sequence, solved.
#[derive(Debug)]
struct LiveFrame {
    /// Place among the session's live frames, from 1, counted across reads
    /// and connections.
    number: usize,
    /// Reference station (DF003) of the sequence.
    station_id: u16,
    epoch: ObsEpochTime,
    observations: Vec<Observation>,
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
    /// The replay's epoch count, shown after the current epoch; a live
    /// stream has none.
    total_epochs: Option<usize>,
    /// Number of the epoch on display: the replay position from 1, or the
    /// live frame's number.
    current_epoch: Option<usize>,
    current_raw_epoch: Option<usize>,
    /// Reference station (DF003) of the live frame on display.
    station_id: Option<u16>,
    observation_count: usize,
    epoch_time: String,
    status: String,
    connection_status: String,
    /// RTCM stream counters and the latest refusal, empty while the stream
    /// reads cleanly; rendered below the connection status.
    stream_health: Vec<String>,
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
        total_epochs: Option<usize>,
        speed: f64,
        paused: bool,
    ) -> Self {
        Self {
            obs_label: obs_label.to_string(),
            nav_label: nav_label.to_string(),
            total_epochs,
            current_epoch: None,
            current_raw_epoch: None,
            station_id: None,
            observation_count: 0,
            epoch_time: "n/a".to_string(),
            status: "ready".to_string(),
            connection_status: "ready".to_string(),
            stream_health: Vec::new(),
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
                self.current_epoch = Some(frame.replay_index + 1);
                self.current_raw_epoch = frame.raw_epoch;
                self.observation_count = frame.observation_count;
                self.epoch_time = format_epoch(frame.epoch);
                self.apply_epoch(&frame.solution, &frame.satellites);
            }
            MonitorFrame::Live(frame) => {
                self.current_epoch = Some(frame.number);
                self.station_id = Some(frame.station_id);
                self.observation_count = frame.observations.len();
                self.epoch_time = format_epoch_with_second(
                    frame.epoch,
                    format_args!("{:06.3}", frame.epoch.second),
                );
                self.apply_epoch(&frame.solution, &frame.satellites);
            }
        }
    }

    fn apply_epoch(
        &mut self,
        solution: &sidereon::Result<ReceiverSolution>,
        satellites: &[SatelliteSnapshot],
    ) {
        self.satellites = satellites.to_vec();
        match solution {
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
        .constraints([
            Constraint::Length(9 + state.stream_health.len() as u16),
            Constraint::Min(12),
        ])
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
    // A replay shows its position out of its known total; a live stream has
    // no total and shows the number of the live epoch on display, counted
    // across reads from the start of the session.
    let current = state.current_epoch.unwrap_or(0);
    let epoch = match state.total_epochs {
        Some(total) => format!("{current}/{total}"),
        None => current.to_string(),
    };
    let (source_label, source_value) = match state.total_epochs {
        Some(_) => (
            "raw ",
            state.current_raw_epoch.map(|epoch| epoch.to_string()),
        ),
        None => (
            "station ",
            state.station_id.map(|station| station.to_string()),
        ),
    };
    let source_value = source_value.unwrap_or_else(|| "n/a".to_string());
    let mut lines = vec![
        Line::from(vec![
            Span::styled("time ", label_style()),
            Span::raw(state.epoch_time.clone()),
            Span::raw("   "),
            Span::styled("epoch ", label_style()),
            Span::raw(epoch),
            Span::raw("   "),
            Span::styled(source_label, label_style()),
            Span::raw(source_value),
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
        ]),
    ];
    lines.extend(state.stream_health.iter().map(|text| {
        Line::from(Span::styled(
            text.as_str(),
            Style::default().fg(Color::Yellow),
        ))
    }));
    lines.extend([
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
    ]);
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
    use serde_json::Value;
    use sidereon::rtcm;
    use sidereon::GnssSystem;
    use sidereon_core::astro::angles::rad_to_deg_ref;
    use sidereon_core::ntrip::{format_gga, NtripState};
    use std::cell::{Cell, RefCell};
    use std::io::{Error, ErrorKind, Read, Write};
    use std::ops::Range;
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

    fn replay_fixture() -> (std::path::PathBuf, std::path::PathBuf) {
        (
            read_fixture(&["obs", "ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx"]),
            read_fixture(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]),
        )
    }

    #[test]
    fn state_updates_from_fixture_replay_without_terminal() {
        let (obs, nav) = replay_fixture();
        let mut driver = ReplayDriver::from_files(&obs, &nav, 10.0, true).expect("driver");
        let mut state = TuiState::new(
            &obs.display().to_string(),
            &nav.display().to_string(),
            Some(driver.len()),
            driver.speed(),
            driver.is_paused(),
        );
        let frame = driver
            .step_forward()
            .expect("step result")
            .expect("first frame");
        state.apply_frame(&frame);

        assert_eq!(state.current_epoch, Some(1));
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
            Some(driver.len()),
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
        let mut state = TuiState::new("site.obs", "brdc.rnx", Some(2), 10.0, true);
        state.current_epoch = Some(1);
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

        let text = render_text(&state);

        assert!(text.contains("Solution"));
        assert!(text.contains("Satellites"));
        assert!(text.contains("Convergence"));
        assert!(text.contains("CEP"));
        assert!(text.contains("55.494 deg"));
        assert!(text.contains("0.987 m"));
        assert!(text.contains("G05"));
        assert!(text.contains("yes"));
        assert!(text.contains("streaming"));
        assert!(text.contains("epoch 1/2   raw 0"), "{text}");
    }

    // A scripted live source, read through the production connector path.

    /// What one read of a scripted connection returns.
    enum Step {
        Data(Vec<u8>),
        /// No data before the read timeout.
        Idle,
        /// The peer closed the connection.
        End,
        Fail(ErrorKind, &'static str),
    }

    struct ScriptedStream {
        steps: VecDeque<Step>,
        written: Rc<RefCell<Vec<u8>>>,
    }

    impl Read for ScriptedStream {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            match self.steps.pop_front() {
                None | Some(Step::Idle) => Err(io::Error::new(ErrorKind::WouldBlock, "no data")),
                Some(Step::End) => Ok(0),
                Some(Step::Fail(kind, message)) => Err(io::Error::new(kind, message)),
                Some(Step::Data(mut bytes)) => {
                    let size = bytes.len().min(buf.len());
                    buf[..size].copy_from_slice(&bytes[..size]);
                    if size < bytes.len() {
                        self.steps.push_front(Step::Data(bytes.split_off(size)));
                    }
                    Ok(size)
                }
            }
        }
    }

    impl Write for ScriptedStream {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.written.borrow_mut().extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl LiveConnection for ScriptedStream {}

    struct ScriptedConnector {
        connections: VecDeque<Vec<Step>>,
        written: Rc<RefCell<Vec<u8>>>,
    }

    impl LiveConnector for ScriptedConnector {
        fn connect(
            &mut self,
            _host: &str,
            _port: u16,
            _tls: Option<Arc<ClientConfig>>,
        ) -> Result<Box<dyn LiveConnection>> {
            let steps = self
                .connections
                .pop_front()
                .context("no scripted connection left")?;
            Ok(Box::new(ScriptedStream {
                steps: steps.into(),
                written: Rc::clone(&self.written),
            }))
        }
    }

    /// Hands out the scripted connections in order and refuses once they run
    /// out.
    fn scripted_io(connections: Vec<Vec<Step>>, written: Rc<RefCell<Vec<u8>>>) -> LiveIo {
        LiveIo {
            clock: Box::new(SystemLiveClock {
                origin: Instant::now(),
            }),
            connector: Box::new(ScriptedConnector {
                connections: connections.into(),
                written,
            }),
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Source {
        Tcp,
        Ntrip,
    }

    const LIVE_NAV: &[&str] = &["nav", "KMS300DNK_R_20221591000_01H_MN.rnx"];
    const DAY_MS: i64 = 86_400_000;

    fn live_driver_with(
        source: Source,
        paused: bool,
        connections: Vec<Vec<Step>>,
        written: Rc<RefCell<Vec<u8>>>,
    ) -> LiveDriver {
        let config = match source {
            Source::Tcp => LiveSourceConfig::Tcp(TcpConfigInput {
                host: "offline".to_string(),
                port: 0,
            }),
            Source::Ntrip => LiveSourceConfig::Ntrip(NtripConfigInput {
                host: "offline".to_string(),
                port: 2101,
                transport: Transport::Plain,
                mount: "MOUNT".to_string(),
                user: String::new(),
                pass: String::new(),
                gga_fixed: None,
            }),
        };
        LiveDriver::new(
            &read_fixture(LIVE_NAV),
            1.0,
            paused,
            config,
            scripted_io(connections, written),
        )
        .expect("driver")
    }

    fn live_driver(source: Source, paused: bool, connections: Vec<Vec<Step>>) -> LiveDriver {
        live_driver_with(source, paused, connections, Rc::default())
    }

    fn live_monitor(paused: bool, steps: Vec<Step>) -> Monitor {
        let driver = live_driver(Source::Tcp, paused, vec![steps]);
        Monitor::new(TuiDriver::Live(Box::new(driver)), "live", "nav")
    }

    // Recorded MSM sequences and what RTKLIB reads from them.

    /// SejongNav, DF003 1001: two epochs of a GPS MSM5 with the multiple
    /// message bit set and a BeiDou MSM5 with it clear.
    const SEJONGNAV: &str = "rtk2go_sejongnav_msm5_sequences.rtcm3";
    /// Ormalingen, DF003 0: two epochs of GPS, GLONASS and BeiDou MSM5 with
    /// the bit set and a NavIC MSM5, which has no cells, with it clear.
    const ORMALINGEN: &str = "rtk2go_ormalingen_msm5_sequences.rtcm3";

    struct SequenceFixture {
        bytes: Vec<u8>,
        frames: Vec<Range<usize>>,
        /// RTKLIB's records with the observations cleared for each frame.
        frame_rows: Vec<Value>,
        /// RTKLIB's records fed continuously: observations only where an
        /// epoch completes.
        sequence_rows: Vec<Value>,
    }

    impl SequenceFixture {
        fn frame(&self, index: usize) -> &[u8] {
            &self.bytes[self.frames[index].clone()]
        }

        fn frames(&self, indexes: &[usize]) -> Vec<u8> {
            indexes
                .iter()
                .flat_map(|index| self.frame(*index).iter().copied())
                .collect()
        }
    }

    fn jsonl(path: &std::path::Path) -> Vec<Value> {
        std::fs::read_to_string(path)
            .unwrap_or_else(|error| panic!("{}: {error}", path.display()))
            .lines()
            .map(|line| serde_json::from_str(line).expect("json line"))
            .collect()
    }

    fn sequence_fixture(name: &str) -> SequenceFixture {
        let path = read_fixture(&["rtcm", "families", name]);
        let bytes = std::fs::read(&path).expect("stream");
        let mut frames = Vec::new();
        let mut at = 0;
        while at < bytes.len() {
            assert_eq!(bytes[at], 0xD3, "{name}: frame at {at}");
            let body = (usize::from(bytes[at + 1] & 0x03) << 8) | usize::from(bytes[at + 2]);
            frames.push(at..at + body + 6);
            at += body + 6;
        }
        let frame_rows = jsonl(&path.with_file_name(format!("{name}.rtklib.jsonl")));
        let sequence_rows = jsonl(&path.with_file_name(format!("{name}.sequences.rtklib.jsonl")));
        assert_eq!(frame_rows.len(), frames.len(), "{name}");
        assert_eq!(sequence_rows.len(), frames.len(), "{name}");
        for ((frame, row), sequence_row) in frames.iter().zip(&frame_rows).zip(&sequence_rows) {
            assert_eq!(row["offset"].as_u64(), Some(frame.start as u64), "{name}");
            assert_eq!(
                sequence_row["offset"].as_u64(),
                Some(frame.start as u64),
                "{name}"
            );
        }
        SequenceFixture {
            bytes,
            frames,
            frame_rows,
            sequence_rows,
        }
    }

    fn bits(value: &Value) -> u64 {
        u64::from_str_radix(value.as_str().expect("hex bits"), 16).expect("hex bits")
    }

    fn row_tow_ms(row: &Value) -> i64 {
        (f64::from_bits(bits(&row["tow"])) * 1000.0).round() as i64
    }

    fn row_station(row: &Value) -> u16 {
        u16::try_from(row["staid"].as_u64().expect("staid")).expect("staid")
    }

    fn live_options() -> RinexSppOptions {
        RinexSppOptions::new(SignalPolicy::default_for(3.05).expect("policy"))
            .with_initial_guess([0.0; 4])
    }

    /// The signal of an RTKLIB satellite record the live assembly selects:
    /// the first preferred code it carries, with its pseudorange bits. `None`
    /// for a system the policy has no codes for.
    fn preferred_cell(options: &RinexSppOptions, record: &Value) -> Option<(String, String, u64)> {
        let sat = record["sat"].as_str().expect("sat").to_string();
        let id: sidereon::GnssSatelliteId = sat.parse().expect("satellite");
        let codes = options.signal_policy.codes.get(&id.system)?;
        let cells = record["sig"].as_array().expect("sig");
        let cell = codes
            .iter()
            .find_map(|code| {
                let suffix = code.strip_prefix('C').unwrap_or(code);
                cells
                    .iter()
                    .find(|cell| cell["code"].as_str() == Some(suffix))
            })
            .unwrap_or_else(|| panic!("{sat} carries no preferred signal"));
        Some((
            sat,
            cell["code"].as_str().expect("code").to_string(),
            bits(&cell["P"]),
        ))
    }

    /// The cells whose pseudorange the production assembly of their frame
    /// alone gives with RTKLIB's bits for that frame, by station, GPS time of
    /// week and satellite. Sequences are compared on these cells only, so a
    /// range difference, covered by the core MSM tests, is not taken for a
    /// grouping difference.
    fn matching_cells(fixture: &SequenceFixture) -> BTreeSet<(u16, i64, String)> {
        let nav = sidereon::load_rinex_nav(read_fixture(LIVE_NAV)).expect("nav");
        let options = live_options();
        let mut matching = BTreeSet::new();
        for (index, row) in fixture.frame_rows.iter().enumerate() {
            let mut assembler = SsrStreamAssembler::new();
            let decoded = assembler.push(fixture.frame(index));
            let Some(Ok(Message::Msm(message))) = decoded.into_iter().next() else {
                panic!("frame {index} is not MSM");
            };
            let epochs = sidereon::spp_inputs_from_rtcm_msm(
                std::slice::from_ref(&message),
                &nav,
                &options,
                |_, _| {
                    Some((
                        0.0,
                        ObsEpochTime {
                            year: 2000,
                            month: 1,
                            day: 1,
                            hour: 12,
                            minute: 0,
                            second: 0.0,
                        },
                    ))
                },
            )
            .expect("assemble frame");
            let rtklib: BTreeMap<String, u64> = row["obs"]
                .as_array()
                .expect("obs")
                .iter()
                .filter_map(|record| preferred_cell(&options, record))
                .map(|(sat, _, p)| (sat, p))
                .collect();
            for observation in epochs.iter().flat_map(|epoch| &epoch.inputs.observations) {
                let sat = observation.satellite_id.to_string();
                if rtklib.get(&sat) == Some(&observation.pseudorange_m.to_bits()) {
                    matching.insert((row_station(row), row_tow_ms(row), sat));
                }
            }
        }
        matching
    }

    /// One epoch RTKLIB completes, fed the stream continuously.
    #[derive(Debug)]
    struct RtklibEpoch {
        station: u16,
        tow_ms: i64,
        /// End of the frame that completes it.
        end: usize,
        /// Satellite, selected signal code and pseudorange bits.
        cells: Vec<(String, String, u64)>,
    }

    /// The systems the live assembly places in time: those the signal policy
    /// names that the live navigation file has broadcast orbit records of.
    fn live_systems() -> BTreeSet<GnssSystem> {
        let nav = sidereon::load_rinex_nav(read_fixture(LIVE_NAV)).expect("nav");
        let options = live_options();
        nav.records()
            .iter()
            .map(|record| record.satellite_id.system)
            .chain(nav.glonass_records().iter().map(|_| GnssSystem::Glonass))
            .filter(|system| options.signal_policy.codes.contains_key(system))
            .collect()
    }

    fn rtklib_epochs(fixture: &SequenceFixture) -> Vec<RtklibEpoch> {
        let options = live_options();
        let systems = live_systems();
        fixture
            .sequence_rows
            .iter()
            .enumerate()
            .filter(|(_, row)| row["ret"].as_i64() == Some(1))
            .map(|(index, row)| RtklibEpoch {
                station: row_station(row),
                tow_ms: row_tow_ms(row),
                end: fixture.frames[index].end,
                cells: row["obs"]
                    .as_array()
                    .expect("obs")
                    .iter()
                    .filter_map(|record| preferred_cell(&options, record))
                    .filter(|(sat, _, p)| {
                        let id: sidereon::GnssSatelliteId = sat.parse().expect("satellite");
                        systems.contains(&id.system) && f64::from_bits(*p) != 0.0
                    })
                    .collect(),
            })
            .collect()
    }

    /// What the display receives for one live frame.
    #[derive(Clone, Debug, PartialEq)]
    struct FrameDigest {
        number: usize,
        station: u16,
        epoch: ObsEpochTime,
        system: GnssSystem,
        observations: Vec<(String, u64)>,
    }

    /// A frame without its place in the session: station, epoch label, system
    /// and pseudorange bits by satellite.
    type FrameContent = (u16, ObsEpochTime, GnssSystem, Vec<(String, u64)>);

    impl FrameDigest {
        fn content(&self) -> FrameContent {
            (
                self.station,
                self.epoch,
                self.system,
                self.observations.clone(),
            )
        }
    }

    fn contents(frames: &[FrameDigest]) -> Vec<FrameContent> {
        frames.iter().map(FrameDigest::content).collect()
    }

    fn digest(frame: &MonitorFrame) -> FrameDigest {
        let MonitorFrame::Live(frame) = frame else {
            panic!("expected a live frame");
        };
        let system = frame.observations[0].satellite_id.system;
        assert!(
            frame
                .observations
                .iter()
                .all(|observation| observation.satellite_id.system == system),
            "one system per frame"
        );
        FrameDigest {
            number: frame.number,
            station: frame.station_id,
            epoch: frame.epoch,
            system,
            observations: frame
                .observations
                .iter()
                .map(|observation| {
                    (
                        observation.satellite_id.to_string(),
                        observation.pseudorange_m.to_bits(),
                    )
                })
                .collect(),
        }
    }

    /// The time of day of a civil label, in milliseconds.
    fn time_of_day_ms(epoch: ObsEpochTime) -> i64 {
        (i64::from(epoch.hour) * 3600 + i64::from(epoch.minute) * 60) * 1000
            + (epoch.second * 1000.0).round() as i64
    }

    /// Feed `reads` through a live driver as one connection, one read per
    /// service call, and return the frames the display takes after each.
    fn run_reads(source: Source, reads: &[Vec<u8>]) -> Vec<Vec<FrameDigest>> {
        let steps = reads.iter().cloned().map(Step::Data).collect();
        let mut driver = live_driver(source, false, vec![steps]);
        reads
            .iter()
            .map(|_| {
                driver.service().expect("service");
                driver.take_display_frames().iter().map(digest).collect()
            })
            .collect()
    }

    /// An NTRIP 2 response carrying `payload` in chunks that ignore frame
    /// boundaries, with the wire offset just past each payload byte.
    fn ntrip_wire(payload: &[u8]) -> (Vec<u8>, Vec<usize>) {
        let mut wire =
            b"HTTP/1.1 200 OK\r\nContent-Type: gnss/data\r\nTransfer-Encoding: chunked\r\n\r\n"
                .to_vec();
        let mut ends = Vec::with_capacity(payload.len());
        for chunk in payload.chunks(97) {
            wire.extend_from_slice(format!("{:x}\r\n", chunk.len()).as_bytes());
            for byte in chunk {
                wire.push(*byte);
                ends.push(wire.len());
            }
            wire.extend_from_slice(b"\r\n");
        }
        (wire, ends)
    }

    fn split_at(bytes: &[u8], cuts: impl IntoIterator<Item = usize>) -> Vec<Vec<u8>> {
        let mut reads = Vec::new();
        let mut from = 0;
        for cut in cuts {
            if cut > from && cut < bytes.len() {
                reads.push(bytes[from..cut].to_vec());
                from = cut;
            }
        }
        reads.push(bytes[from..].to_vec());
        reads
    }

    /// The wire bytes of a source carrying `payload`, and the wire offset just
    /// past each payload byte.
    fn wire(source: Source, payload: &[u8]) -> (Vec<u8>, Vec<usize>) {
        match source {
            Source::Tcp => (payload.to_vec(), (1..=payload.len()).collect()),
            Source::Ntrip => ntrip_wire(payload),
        }
    }

    /// The read partitions of a source carrying `payload`: one read; reads
    /// split between messages; reads split inside every frame; reads of
    /// seven bytes; and single bytes.
    fn partitions(
        source: Source,
        payload: &[u8],
        frames: &[Range<usize>],
    ) -> Vec<(&'static str, Vec<Vec<u8>>)> {
        let (wire, ends) = wire(source, payload);
        let between = frames.iter().map(|frame| ends[frame.end - 1]);
        let inside = frames
            .iter()
            .map(|frame| ends[frame.start + (frame.end - frame.start) / 2]);
        vec![
            ("one read", vec![wire.clone()]),
            ("between messages", split_at(&wire, between)),
            ("inside frames", split_at(&wire, inside)),
            ("seven bytes", wire.chunks(7).map(<[u8]>::to_vec).collect()),
            ("bytewise", wire.chunks(1).map(<[u8]>::to_vec).collect()),
        ]
    }

    /// Two parts of an epoch, the first with the multiple message bit set and
    /// the last with it clear, then the next epoch, give the same frames in the
    /// same order whatever the reads, over TCP and NTRIP: no frame before the
    /// read that completes its sequence, and each sequence's satellites and
    /// pseudorange bits those RTKLIB completes when fed the stream continuously.
    /// Each frame holds one system, at RTKLIB's GPS time of day. The comparison
    /// covers the selected signal of each satellite of the systems the live
    /// assembly places in time, including GLONASS, on the cells whose ranges
    /// match RTKLIB frame by frame.
    #[test]
    fn live_sequences_match_rtklib_for_every_read_partition() {
        for name in [SEJONGNAV, ORMALINGEN] {
            let fixture = sequence_fixture(name);
            let rtklib = rtklib_epochs(&fixture);
            let matching = matching_cells(&fixture);
            assert!(!matching.is_empty(), "{name}");
            let mut reference: Option<Vec<FrameDigest>> = None;
            for source in [Source::Tcp, Source::Ntrip] {
                let (_, ends) = wire(source, &fixture.bytes);
                let epoch_ends: Vec<usize> =
                    rtklib.iter().map(|epoch| ends[epoch.end - 1]).collect();

                // Single bytes complete at most one sequence per read: the
                // frames of each sequence come at the read with its last byte.
                let bytewise = partitions(source, &fixture.bytes, &fixture.frames)
                    .pop()
                    .expect("bytewise");
                assert_eq!(bytewise.0, "bytewise");
                let per_read = run_reads(source, &bytewise.1);
                let releases: Vec<Vec<FrameDigest>> = per_read
                    .iter()
                    .enumerate()
                    .filter(|(read, frames)| {
                        assert_eq!(
                            !frames.is_empty(),
                            epoch_ends.contains(&(read + 1)),
                            "{name} {source:?}: frames after byte {}",
                            read + 1
                        );
                        !frames.is_empty()
                    })
                    .map(|(_, frames)| frames.clone())
                    .collect();
                assert_eq!(releases.len(), rtklib.len(), "{name} {source:?}");

                for (release, epoch) in releases.iter().zip(&rtklib) {
                    let mut systems = BTreeSet::new();
                    let mut cells = BTreeMap::new();
                    for frame in release {
                        assert_eq!(frame.station, epoch.station, "{name}");
                        assert!(systems.insert(frame.system), "{name}: one frame per system");
                        assert!(live_systems().contains(&frame.system), "{name}");
                        assert_eq!(
                            time_of_day_ms(frame.epoch),
                            epoch.tow_ms.rem_euclid(DAY_MS),
                            "{name}"
                        );
                        for (sat, p) in &frame.observations {
                            if matching.contains(&(epoch.station, epoch.tow_ms, sat.clone())) {
                                cells.insert(sat.clone(), *p);
                            }
                        }
                    }
                    let expected: BTreeMap<String, u64> = epoch
                        .cells
                        .iter()
                        .filter(|(sat, _, _)| {
                            matching.contains(&(epoch.station, epoch.tow_ms, sat.clone()))
                        })
                        .map(|(sat, _, p)| (sat.clone(), *p))
                        .collect();
                    assert!(!expected.is_empty(), "{name}");
                    assert_eq!(cells, expected, "{name} {source:?} at {}", epoch.tow_ms);
                    for (sat, code, _) in &epoch.cells {
                        let system = sat
                            .parse::<sidereon::GnssSatelliteId>()
                            .expect("sat")
                            .system;
                        let first = live_options().signal_policy.codes[&system][0].clone();
                        assert!(first.ends_with(code.as_str()), "{name} {sat}: {code}");
                    }
                }
                let frames: Vec<FrameDigest> = releases.concat();
                let frames_after: Vec<usize> = releases.iter().map(Vec::len).collect();

                for (label, reads) in partitions(source, &fixture.bytes, &fixture.frames) {
                    let per_read = run_reads(source, &reads);
                    let mut delivered = 0;
                    let mut produced = 0;
                    for (read, frames) in reads.iter().zip(&per_read) {
                        delivered += read.len();
                        produced += frames.len();
                        let complete = epoch_ends.iter().filter(|end| **end <= delivered).count();
                        assert_eq!(
                            produced,
                            frames_after[..complete].iter().sum::<usize>(),
                            "{name} {source:?} {label}: frames after {delivered} bytes"
                        );
                    }
                    assert_eq!(per_read.concat(), frames, "{name} {source:?} {label}");
                }
                match &reference {
                    Some(reference) => assert_eq!(&frames, reference, "{name} {source:?}"),
                    None => reference = Some(frames),
                }
            }
        }
    }

    fn whole_stream_frames(fixture: &SequenceFixture) -> Vec<FrameDigest> {
        run_reads(Source::Tcp, std::slice::from_ref(&fixture.bytes)).concat()
    }

    /// Two stations at the same epochs, interleaved message by message, keep
    /// their own sequences: each station's frames are those of its stream
    /// alone, in order, released as each station's last message arrives. Both
    /// track G10, with different ranges. With one station a second ahead of
    /// the other, each keeps its own time: the station behind is not placed a
    /// week later.
    #[test]
    fn live_stations_keep_separate_sequences_and_time() {
        let sejong = sequence_fixture(SEJONGNAV);
        let ormalingen = sequence_fixture(ORMALINGEN);
        let sejong_alone = whole_stream_frames(&sejong);
        let ormalingen_alone = whole_stream_frames(&ormalingen);
        let g10 = |frames: &[FrameDigest]| {
            frames[0]
                .observations
                .iter()
                .find(|(sat, _)| sat == "G10")
                .map(|(_, p)| *p)
                .expect("G10")
        };
        assert_ne!(g10(&sejong_alone), g10(&ormalingen_alone));

        // Each station's frames in turn: SejongNav's last message of an epoch
        // comes between Ormalingen's messages of the same epoch.
        let turns: [(&[usize], &[usize]); 4] = [
            (&[0], &[0, 1]),
            (&[1], &[2, 3]),
            (&[2], &[4, 5, 6]),
            (&[3], &[7]),
        ];
        let mut interleaved = Vec::new();
        for (sejong_frames, ormalingen_frames) in turns {
            interleaved.extend(sejong.frames(sejong_frames));
            interleaved.extend(ormalingen.frames(ormalingen_frames));
        }
        let mut lagging = sejong.bytes.clone();
        lagging.extend_from_slice(&ormalingen.bytes);

        // Each station's epoch gives GPS and BeiDou frames. Ormalingen
        // also gives a GLONASS frame.
        let (sejong_e1, sejong_e2) = sejong_alone.split_at(2);
        let (ormalingen_e1, ormalingen_e2) = ormalingen_alone.split_at(3);
        for (label, stream, order) in [
            (
                "interleaved",
                interleaved,
                [sejong_e1, ormalingen_e1, sejong_e2, ormalingen_e2],
            ),
            (
                "one station behind",
                lagging,
                [sejong_e1, sejong_e2, ormalingen_e1, ormalingen_e2],
            ),
        ] {
            let expected = contents(&order.concat());
            for reads in [
                vec![stream.clone()],
                stream.chunks(1).map(<[u8]>::to_vec).collect(),
            ] {
                let frames = run_reads(Source::Tcp, &reads).concat();
                assert_eq!(contents(&frames), expected, "{label}");
                assert_eq!(
                    frames.iter().map(|frame| frame.number).collect::<Vec<_>>(),
                    (1..=expected.len()).collect::<Vec<_>>(),
                    "{label}"
                );
            }
        }
    }

    #[test]
    fn live_discarded_sequence_keeps_the_next_epoch_in_the_same_week() {
        let ormalingen = sequence_fixture(ORMALINGEN);
        let gps = ormalingen.frame(0);
        let frame = |tow_ms: u32, open: bool| {
            let mut body = gps[3..gps.len() - 3].to_vec();
            // DF004 and DF393 start after the 12-bit message and station IDs.
            let epoch_and_flags = (tow_ms << 2) | (u32::from(open) << 1) | u32::from(body[6] & 1);
            body[3..7].copy_from_slice(&epoch_and_flags.to_be_bytes());
            rtcm::encode_frame(&body).expect("GPS MSM frame")
        };
        let mut driver = live_driver(
            Source::Tcp,
            false,
            vec![vec![
                Step::Data(frame(402_399_000, true)),
                Step::Data(frame(402_401_000, false)),
            ]],
        );
        driver.mapper = RtcmEpochMapper::from_receiver_time(2437, 100_000.0);

        driver.service().expect("open sequence");
        assert!(driver.take_display_frames().is_empty());
        driver.service().expect("next epoch");
        let frames = driver.take_display_frames();
        let [MonitorFrame::Live(frame)] = frames.as_slice() else {
            panic!("expected one complete GPS epoch");
        };
        assert_eq!(driver.sequences.dropped_sequences, 1);
        // The first field is 302399 s ahead of the initial time, within
        // RTKLIB's half-week window. The second is 2 s after the first.
        assert_eq!(
            frame.epoch,
            ObsEpochTime {
                year: 2026,
                month: 9,
                day: 24,
                hour: 15,
                minute: 46,
                second: 41.0,
            }
        );
    }

    /// A sequence left open is dropped and reported when its station moves to
    /// another epoch, when the stream ends and when the connection fails; none
    /// of its messages join the next sequence. The bytes of a frame cut off by
    /// the end of a connection are reported beside the connection status, also
    /// when no sequence is open, and are not read with the next connection.
    #[test]
    fn live_incomplete_sequences_are_dropped_and_reported() {
        let sejong = sequence_fixture(SEJONGNAV);
        let ormalingen = sequence_fixture(ORMALINGEN);
        let sejong_alone = whole_stream_frames(&sejong);
        let ormalingen_alone = whole_stream_frames(&ormalingen);
        let drain = |driver: &mut LiveDriver, reads: usize| {
            let mut frames = Vec::new();
            for _ in 0..reads {
                driver.service().expect("service");
                frames.extend(driver.take_display_frames().iter().map(digest));
            }
            frames
        };

        // The next epoch begins before the last message of the first.
        let mut driver = live_driver(
            Source::Tcp,
            false,
            vec![vec![
                Step::Data(sejong.frame(0).to_vec()),
                Step::Data(sejong.frames(&[2, 3])),
            ]],
        );
        let frames = drain(&mut driver, 2);
        assert_eq!(contents(&frames), contents(&sejong_alone[2..]));
        assert_eq!(frames[0].number, 1);
        assert_eq!(
            driver.stream_health_lines(),
            ["partial sequences dropped 1 (1 messages; last: station 1001: epoch changed)"]
        );

        // The stream ends inside the last message of the epoch; the next
        // connection repeats that message.
        let last = sejong.frame(1);
        let mut driver = live_driver(
            Source::Tcp,
            false,
            vec![
                vec![
                    Step::Data(sejong.frame(0).to_vec()),
                    Step::Data(last[..last.len() / 2].to_vec()),
                    Step::End,
                ],
                vec![Step::Data(sejong.frames(&[1, 2, 3]))],
            ],
        );
        let before = drain(&mut driver, 3);
        assert!(before.is_empty());
        assert_eq!(driver.status_text(), "reconnecting: stream ended");
        let truncated = format!(
            "partial rtcm frames dropped 1 ({} bytes; last: stream ended)",
            last.len() / 2
        );
        assert_eq!(
            driver.stream_health_lines(),
            [
                truncated.as_str(),
                "partial sequences dropped 1 (1 messages; last: station 1001: stream ended)",
            ]
        );
        driver.pending_reconnect_at = None;
        let frames = drain(&mut driver, 1);
        // Only the BeiDou frame of the first epoch: its GPS part was dropped.
        assert_eq!(contents(&frames), contents(&sejong_alone[1..]));
        assert_eq!(frames[0].number, 1);
        assert_eq!(driver.rtcm_errors, 0);
        assert_eq!(driver.assembler.diagnostics().crc_failures, 0);

        // The connection fails after two messages of the epoch.
        let mut driver = live_driver(
            Source::Tcp,
            false,
            vec![
                vec![
                    Step::Data(ormalingen.frames(&[0, 1])),
                    Step::Fail(ErrorKind::ConnectionReset, "connection reset by peer"),
                ],
                vec![
                    Step::Data(ormalingen.frames(&[2, 3, 4, 5, 6, 7])),
                    Step::Data(last[..last.len() / 2].to_vec()),
                    Step::End,
                ],
            ],
        );
        assert!(drain(&mut driver, 2).is_empty());
        assert_eq!(
            driver.status_text(),
            "reconnecting: connection reset by peer"
        );
        driver.pending_reconnect_at = None;
        let frames = drain(&mut driver, 1);
        // The BeiDou frame of the first epoch, then the second epoch.
        assert_eq!(contents(&frames), contents(&ormalingen_alone[2..]));
        let navic = GnssSystem::Navic;
        let unplaced =
            format!("unplaced epochs 2 | last: no {navic} navigation record for {navic} epochs");
        let incomplete =
            "partial sequences dropped 1 (2 messages; last: station 0: connection reset by peer)";
        assert_eq!(
            driver.stream_health_lines(),
            [unplaced.as_str(), incomplete]
        );
        assert!(drain(&mut driver, 2).is_empty());
        let diagnostics = [unplaced.as_str(), truncated.as_str(), incomplete];
        assert_eq!(driver.stream_health_lines(), diagnostics);

        let mut monitor = Monitor::new(TuiDriver::Live(Box::new(driver)), "live", "nav");
        monitor.refresh_status();
        let backend = TestBackend::new(160, 40);
        let mut terminal = Terminal::new(backend).expect("terminal");
        terminal
            .draw(|frame| render(frame, &monitor.state))
            .expect("draw");
        let text = buffer_text(terminal.backend());
        for diagnostic in diagnostics {
            assert!(text.contains(diagnostic), "{diagnostic}: {text}");
        }

        // The stream ends inside the first message of the epoch, so no
        // sequence is open; the monitor shows the bytes of that frame dropped
        // beside the connection status, and the next connection repeats it.
        let first = sejong.frames[0].clone();
        let kept = first.len() / 2;
        let health = format!("partial rtcm frames dropped 1 ({kept} bytes; last: stream ended)");
        for source in [Source::Tcp, Source::Ntrip] {
            let (bytes, ends) = wire(source, &sejong.bytes);
            let cut = ends[first.start + kept - 1];
            let driver = live_driver(
                source,
                false,
                vec![
                    vec![Step::Data(bytes[..cut].to_vec()), Step::End],
                    vec![Step::Data(bytes.clone())],
                ],
            );
            let mut monitor = Monitor::new(TuiDriver::Live(Box::new(driver)), "live", "nav");
            monitor.start().expect("start");
            monitor.tick(TICK_RATE).expect("tick");
            monitor.tick(TICK_RATE).expect("tick");
            assert!(monitor.shown.is_empty(), "{source:?}");
            assert_eq!(monitor.state.stream_health, [health.as_str()], "{source:?}");
            let backend = TestBackend::new(200, 40);
            let mut terminal = Terminal::new(backend).expect("terminal");
            terminal
                .draw(|frame| render(frame, &monitor.state))
                .expect("draw");
            let text = buffer_text(terminal.backend());
            assert!(
                text.contains("conn reconnecting: stream ended"),
                "{source:?}: {text}"
            );
            assert!(text.contains(&health), "{source:?}: {text}");
            let TuiDriver::Live(driver) = &mut monitor.driver else {
                unreachable!("live monitor");
            };
            driver.pending_reconnect_at = None;
            let frames = drain(driver, 1);
            assert_eq!(contents(&frames), contents(&sejong_alone), "{source:?}");
            assert_eq!(frames[0].number, 1, "{source:?}");
            assert_eq!(driver.rtcm_errors, 0, "{source:?}");
            assert_eq!(driver.assembler.diagnostics().crc_failures, 0, "{source:?}");
            assert_eq!(
                driver.stream_health_lines(),
                [health.as_str()],
                "{source:?}"
            );
        }
    }

    fn fixture_message(fixture: &SequenceFixture, index: usize) -> MsmMessage {
        match SsrStreamAssembler::new().push(fixture.frame(index)).pop() {
            Some(Ok(Message::Msm(message))) => message,
            other => panic!("frame {index}: {other:?}"),
        }
    }

    /// A station's open sequence holds at most [`MAX_SEQUENCE_MESSAGES`]
    /// messages and at most [`MAX_SEQUENCE_STATIONS`] stations hold one; past
    /// either, the open sequence (the oldest station's) is dropped and counted.
    #[test]
    fn sequence_assembler_bounds_open_sequences() {
        let nav = sidereon::load_rinex_nav(read_fixture(LIVE_NAV)).expect("nav");
        let mut mapper = RtcmEpochMapper::new(&nav);
        let sejong = sequence_fixture(SEJONGNAV);
        let first = fixture_message(&sejong, 0);
        let last = fixture_message(&sejong, 1);

        let mut assembler = MsmSequenceAssembler::new();
        for _ in 0..MAX_SEQUENCE_MESSAGES {
            assert!(assembler.push(first.clone(), &mut mapper).is_none());
        }
        assert_eq!(assembler.dropped_sequences, 0);
        assert!(assembler.push(first.clone(), &mut mapper).is_none());
        assert_eq!(assembler.dropped_sequences, 1);
        assert_eq!(assembler.dropped_messages, MAX_SEQUENCE_MESSAGES);
        let sequence = assembler.push(last.clone(), &mut mapper).expect("complete");
        assert_eq!(sequence.station_id, 1001);
        assert_eq!(sequence.messages, vec![first.clone(), last.clone()]);
        assert_eq!(
            assembler.last_drop.as_deref(),
            Some("station 1001: too many messages")
        );

        let mut assembler = MsmSequenceAssembler::new();
        for station in 0..=MAX_SEQUENCE_STATIONS {
            let mut message = first.clone();
            message.header.reference_station_id = u16::try_from(station).expect("station");
            assert!(assembler.push(message, &mut mapper).is_none());
        }
        assert_eq!(assembler.pending.len(), MAX_SEQUENCE_STATIONS);
        assert!(!assembler.pending.contains_key(&0));
        assert_eq!(
            assembler.last_drop.as_deref(),
            Some("station 0: too many stations")
        );
        let mut closing = last;
        closing.header.reference_station_id = 1;
        let sequence = assembler.push(closing, &mut mapper).expect("complete");
        assert_eq!(sequence.station_id, 1);
        assert_eq!(sequence.messages.len(), 2);
    }

    /// The GPS, GLONASS and BeiDou messages of one Ormalingen epoch, whose
    /// cells RTKLIB places in one epoch, name the same physical epoch. A
    /// message a day later at the same time of day belongs to another epoch.
    #[test]
    fn physical_epoch_joins_systems_of_one_epoch() {
        let mapper = RtcmEpochMapper::from_receiver_time(2437, 361_600.0);
        let ormalingen = sequence_fixture(ORMALINGEN);
        let epoch = |index: usize| {
            let message = fixture_message(&ormalingen, index);
            (message.system, message.header.epoch_time)
        };
        let systems: Vec<GnssSystem> = (0..3)
            .map(|index| fixture_message(&ormalingen, index).system)
            .collect();
        assert_eq!(
            systems,
            [GnssSystem::Gps, GnssSystem::Glonass, GnssSystem::BeiDou]
        );
        for index in 1..4 {
            assert!(mapper.same_epoch(0, epoch(0), epoch(index)));
        }
        for index in 4..8 {
            assert!(!mapper.same_epoch(0, epoch(0), epoch(index)));
            assert!(mapper.same_epoch(0, epoch(4), epoch(index)));
        }
        let following_day = (GnssSystem::Gps, epoch(0).1 + DAY_MS as u32);
        assert!(!mapper.same_epoch(0, epoch(0), following_day));
        // A GLONASS epoch just after Moscow midnight is the GPS day before.
        let glonass = (GnssSystem::Glonass, (3 << 27) | 1000);
        let gps = (
            GnssSystem::Gps,
            (3 * DAY_MS - 10_800_000 + 1000 + 18_000) as u32,
        );
        assert!(mapper.same_epoch(0, gps, glonass));
    }

    /// Each station's epochs are followed from its own previous epoch: a
    /// station a second behind another is labelled as it is alone.
    #[test]
    fn epoch_mapper_keeps_time_per_station() {
        let nav = sidereon::load_rinex_nav(read_fixture(LIVE_NAV)).expect("nav");
        let alone = RtcmEpochMapper::new(&nav).map_station_epoch(0, GnssSystem::Gps, 361_617_000);
        let mut mapper = RtcmEpochMapper::new(&nav);
        let ahead = mapper.map_station_epoch(1001, GnssSystem::Gps, 361_618_000);
        let behind = mapper.map_station_epoch(0, GnssSystem::Gps, 361_617_000);
        assert_eq!(behind, alone);
        let (ahead, behind) = (ahead.expect("ahead").0, behind.expect("behind").0);
        assert_eq!(ahead - behind, 1.0);

        for field in [561_618_000, 156_818_000, 361_618_000] {
            mapper
                .map_station_epoch(1001, GnssSystem::Gps, field)
                .expect("placed");
        }
        // Station 1001 has advanced a week. Station 0 stays on its own week
        // even though both stations now send nearly the same time of week.
        assert_eq!(
            mapper.map_station_epoch(0, GnssSystem::Gps, 361_617_000),
            alone
        );
        let next_week = mapper
            .map_station_epoch(1001, GnssSystem::Gps, 361_618_000)
            .expect("placed");
        assert_eq!(next_week.0 - ahead, 604_800.0);
    }

    fn render_text(state: &TuiState) -> String {
        let backend = TestBackend::new(120, 30);
        let mut terminal = Terminal::new(backend).expect("terminal");
        terminal.draw(|frame| render(frame, state)).expect("draw");
        buffer_text(terminal.backend())
    }

    fn screen(monitor: &Monitor) -> String {
        render_text(&monitor.state)
    }

    /// The live epoch on screen, with its station and no total.
    fn assert_live_epoch(monitor: &Monitor, number: usize, station: u16) {
        let text = screen(monitor);
        assert!(
            text.contains(&format!("epoch {number}   station {station}")),
            "{text}"
        );
        assert!(!text.contains(&format!("epoch {number}/")), "{text}");
    }

    /// Each read completes one Ormalingen epoch with GPS, GLONASS and
    /// BeiDou frames.
    fn startup_reads() -> (Vec<u8>, Vec<u8>) {
        let ormalingen = sequence_fixture(ORMALINGEN);
        (
            ormalingen.frames(&[0, 1, 2, 3]),
            ormalingen.frames(&[4, 5, 6, 7]),
        )
    }

    /// A first read completing three frames shows all three in order, with
    /// or without an empty read before it, and the next read's frames follow
    /// them, each exactly once.
    #[test]
    fn live_startup_shows_the_whole_first_batch() {
        for idle_first in [false, true] {
            let (first, second) = startup_reads();
            let mut steps = Vec::new();
            if idle_first {
                steps.push(Step::Idle);
            }
            steps.extend([Step::Data(first), Step::Data(second)]);
            let mut monitor = live_monitor(false, steps);
            monitor.start().expect("start");
            if idle_first {
                assert!(monitor.shown.is_empty());
                assert_live_epoch_none(&monitor);
                monitor.tick(TICK_RATE).expect("tick");
            }
            assert_eq!(monitor.shown, [1, 2, 3], "idle first: {idle_first}");
            assert_live_epoch(&monitor, 3, 0);
            monitor.tick(TICK_RATE).expect("tick");
            monitor.tick(TICK_RATE).expect("tick");
            assert_eq!(
                monitor.shown,
                [1, 2, 3, 4, 5, 6],
                "idle first: {idle_first}"
            );
            assert_live_epoch(&monitor, 6, 0);
        }
    }

    fn assert_live_epoch_none(monitor: &Monitor) {
        let text = screen(monitor);
        assert!(text.contains("epoch 0   station n/a"), "{text}");
    }

    /// Started paused, the monitor shows the first frame alone once it
    /// arrives, with or without an empty read before it, keeps reading while
    /// paused, answers keys while waiting, and shows one more frame per step.
    /// Resumed, it shows the rest in order, each once.
    #[test]
    fn paused_live_startup_shows_first_frame_and_steps() {
        for idle_first in [false, true] {
            let (first, second) = startup_reads();
            let mut steps = Vec::new();
            if idle_first {
                steps.extend([Step::Idle, Step::Idle]);
            }
            steps.extend([Step::Data(first), Step::Data(second)]);
            let mut monitor = live_monitor(true, steps);
            monitor.start().expect("start");
            if idle_first {
                assert!(monitor.shown.is_empty());
                monitor.tick(TICK_RATE).expect("tick");
                assert!(monitor.shown.is_empty());
                assert_eq!(
                    monitor.handle_key(KeyCode::Right).expect("key"),
                    KeyOutcome::Handled
                );
                assert!(monitor.shown.is_empty());
                assert_eq!(
                    monitor.handle_key(KeyCode::Char('q')).expect("key"),
                    KeyOutcome::Quit
                );
                monitor.tick(TICK_RATE).expect("tick");
            }
            assert_eq!(monitor.shown, [1], "idle first: {idle_first}");
            assert_live_epoch(&monitor, 1, 0);
            assert!(screen(&monitor).contains("paused yes"));

            // The second epoch is read while paused and waits.
            monitor.tick(TICK_RATE).expect("tick");
            monitor.tick(TICK_RATE).expect("tick");
            assert_eq!(monitor.shown, [1]);
            assert_eq!(queued(&monitor), 5);

            monitor.handle_key(KeyCode::Right).expect("key");
            assert_live_epoch(&monitor, 2, 0);
            monitor.handle_key(KeyCode::Down).expect("key");
            assert_live_epoch(&monitor, 3, 0);
            monitor.handle_key(KeyCode::Left).expect("key");
            assert_eq!(monitor.shown, [1, 2, 3]);
            assert_live_epoch(&monitor, 3, 0);

            assert_eq!(
                monitor.handle_key(KeyCode::Char(' ')).expect("key"),
                KeyOutcome::PauseToggled
            );
            monitor.tick(TICK_RATE).expect("tick");
            monitor.tick(TICK_RATE).expect("tick");
            assert_eq!(
                monitor.shown,
                [1, 2, 3, 4, 5, 6],
                "idle first: {idle_first}"
            );
            assert_live_epoch(&monitor, 6, 0);
            assert!(screen(&monitor).contains("paused no"));
        }
    }

    /// Live frames solved and waiting for the display.
    fn queued(monitor: &Monitor) -> usize {
        match &monitor.driver {
            TuiDriver::Live(driver) => driver.queue.len(),
            TuiDriver::Replay(_) => panic!("expected a live driver"),
        }
    }

    /// Live epochs are numbered 1, 2, 3 across reads, with no total, and an
    /// epoch whose solve fails is numbered and shown like the rest.
    #[test]
    fn live_progress_counts_epochs_across_reads() {
        let sejong = sequence_fixture(SEJONGNAV);
        let mut monitor = live_monitor(
            true,
            vec![
                Step::Data(sejong.frames(&[0, 1])),
                Step::Data(sejong.frames(&[2, 3])),
            ],
        );
        monitor.start().expect("start");
        assert_live_epoch(&monitor, 1, 1001);
        monitor.handle_key(KeyCode::Right).expect("key");
        // The BeiDou frame has one satellite, too few to solve.
        assert_live_epoch(&monitor, 2, 1001);
        assert!(
            monitor.state.status.starts_with("error: "),
            "{}",
            monitor.state.status
        );
        assert!(screen(&monitor).contains("status error: "));
        monitor.tick(TICK_RATE).expect("tick");
        monitor.handle_key(KeyCode::Right).expect("key");
        assert_live_epoch(&monitor, 3, 1001);
        assert_eq!(monitor.shown, [1, 2, 3]);
    }

    /// Replay keeps its known total and steps back.
    #[test]
    fn replay_progress_keeps_total_and_steps_back() {
        let (obs, nav) = replay_fixture();
        let driver = ReplayDriver::from_files(&obs, &nav, 10.0, true).expect("driver");
        let mut monitor = Monitor::new(TuiDriver::Replay(Box::new(driver)), "obs", "nav");
        monitor.start().expect("start");
        assert!(screen(&monitor).contains("epoch 1/2   raw "));
        monitor.handle_key(KeyCode::Right).expect("key");
        assert!(screen(&monitor).contains("epoch 2/2   raw "));
        monitor.handle_key(KeyCode::Right).expect("key");
        assert!(screen(&monitor).contains("epoch 2/2   raw "));
        monitor.handle_key(KeyCode::Left).expect("key");
        assert!(screen(&monitor).contains("epoch 1/2   raw "));
        assert_eq!(monitor.shown, [1, 2, 1]);
    }

    fn offline_driver(nav: &Path, reads: Vec<Step>) -> LiveDriver {
        LiveDriver::new(
            nav,
            1.0,
            false,
            LiveSourceConfig::Tcp(TcpConfigInput {
                host: "offline".to_string(),
                port: 0,
            }),
            scripted_io(vec![reads], Rc::default()),
        )
        .expect("driver")
    }

    /// The GPS week and time of week RTKLIB places one MSM message at.
    struct RtklibTime {
        offset: usize,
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
                    offset: usize::try_from(record["offset"].as_u64().expect("offset"))
                        .expect("byte offset"),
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
                let MonitorFrame::Live(frame) = frame else {
                    panic!("expected a live frame");
                };
                let system = frame.observations[0].satellite_id.system;
                let epoch = direct
                    .iter()
                    .find(|epoch| {
                        epoch.epoch == frame.epoch
                            && epoch.inputs.observations[0].satellite_id.system == system
                    })
                    .expect("direct epoch");
                assert_eq!(frame.epoch, epoch.epoch);
                assert_eq!(frame.observations.len(), epoch.inputs.observations.len());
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
        let closing = messages
            .iter()
            .position(|message| !message.header.multiple_message)
            .expect("last message of the first epoch");
        let cut = times[closing].offset + 1;
        let mut driver = offline_driver(
            &read_fixture(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]),
            vec![
                Step::Data(bytes[..cut].to_vec()),
                Step::Data(bytes[cut..].to_vec()),
            ],
        );
        driver.service().expect("partial sequence");
        assert!(driver.take_display_frames().is_empty());
        driver.service().expect("complete sequences");
        let frames = driver.take_display_frames();
        let systems = assert_frames_are_direct_solves(&driver, &frames, &messages, &times);
        use GnssSystem::{BeiDou, Galileo, Gps};
        assert_eq!(systems, [Gps, Galileo, BeiDou, Gps, Galileo, BeiDou]);

        let MonitorFrame::Live(first) = &frames[0] else {
            panic!("expected a live frame");
        };
        let reference = ObsEpochTime {
            year: 2020,
            month: 6,
            day: 25,
            hour: 0,
            minute: 0,
            second: 0.0,
        };
        assert_eq!(first.epoch, reference);
        let MonitorFrame::Live(last) = &frames[5] else {
            panic!("expected a live frame");
        };
        assert_eq!(last.epoch.second.to_bits(), 30.0_f64.to_bits());

        let mut mapper = RtcmEpochMapper::new(&driver.nav);
        let (t_rx_j2000_s, epoch) = mapper
            .map_epoch(GnssSystem::Gps, 345_600_000)
            .expect("placed");
        assert_eq!(t_rx_j2000_s.to_bits(), 646_315_200.0_f64.to_bits());
        assert_eq!(epoch, reference);

        assert_eq!(
            driver.stream_health_lines(),
            ["unplaced epochs 2 | last: no GLONASS navigation record for GLONASS epochs"]
        );
    }

    #[test]
    fn live_epoch_labels_keep_the_stream_milliseconds() {
        let (_, messages, _) = esbc_stream();
        let nav = read_fixture(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]);
        let mut driver = offline_driver(&nav, Vec::new());
        let mut state = TuiState::new("live", "ESBC", None, 1.0, false);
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
                message.header.multiple_message = false;
                driver
                    .absorb_parsed(Ok(Message::Msm(message)))
                    .expect("absorb");
                let frames = driver.take_display_frames();
                let [frame] = frames.as_slice() else {
                    panic!("expected one live frame for {system:?} at {offset_ms} ms");
                };
                state.apply_frame(frame);
                assert_eq!(state.epoch_time, format!("2020-06-25T00:00:{second}"));
                if offset_ms == 100 {
                    // The binary64 epoch second retains the fraction from MSM placement.
                    let MonitorFrame::Live(frame) = frame else {
                        panic!("expected live frame");
                    };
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
        let mut driver = offline_driver(
            &read_fixture(&["nav", "ESBC00DNK_R_20201770000_01D_RN.rnx"]),
            vec![Step::Data(bytes)],
        );
        driver.service().expect("service");
        let frames = driver.take_display_frames();
        let systems = assert_frames_are_direct_solves(&driver, &frames, &messages, &times);
        assert_eq!(systems, [GnssSystem::Glonass, GnssSystem::Glonass]);
        for frame in &frames {
            let MonitorFrame::Live(frame) = frame else {
                panic!("expected a live frame");
            };
            assert_eq!(frame.observations.len(), 9);
            let used = &frame.solution.as_ref().expect("fix").used_sats;
            assert!(used.len() >= 4);
            assert!(used.iter().all(|sat| sat.system == GnssSystem::Glonass));
        }
        let MonitorFrame::Live(first) = &frames[0] else {
            panic!("expected a live frame");
        };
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
            driver.stream_health_lines(),
            ["unplaced epochs 6 | last: no BeiDou navigation record for BeiDou epochs"]
        );
    }

    #[test]
    fn live_incomplete_sequence_reports_unplaced_epoch_on_disconnect() {
        let (bytes, messages, times) = esbc_stream();
        assert_eq!(messages[0].system, GnssSystem::Gps);
        assert!(messages[0].header.multiple_message);
        let first_gps = bytes[..times[1].offset].to_vec();
        let nav = read_fixture(&["nav", "ESBC00DNK_R_20201770000_01D_RN.rnx"]);
        let mut driver = offline_driver(&nav, vec![Step::Data(first_gps), Step::End]);

        driver.service().expect("open GPS frame");
        assert!(driver.take_display_frames().is_empty());
        driver.service().expect("disconnect");
        assert!(driver.take_display_frames().is_empty());

        let expected = [
            "unplaced epochs 1 | last: no GPS navigation record for GPS epochs",
            "partial sequences dropped 1 (1 messages; last: station 0: stream ended)",
        ];
        assert_eq!(driver.mapper.unplaced(), 1);
        assert_eq!(
            driver.mapper.last_unplaced(),
            Some(EpochError::NoNavigationEpoch(GnssSystem::Gps))
        );
        assert_eq!(driver.stream_health_lines(), expected);

        let mut monitor = Monitor::new(TuiDriver::Live(Box::new(driver)), "live", "nav");
        monitor.refresh_status();
        let backend = TestBackend::new(160, 40);
        let mut terminal = Terminal::new(backend).expect("terminal");
        terminal
            .draw(|frame| render(frame, &monitor.state))
            .expect("draw");
        let text = buffer_text(terminal.backend());
        for diagnostic in expected {
            assert!(text.contains(diagnostic), "{diagnostic}: {text}");
        }
    }

    #[test]
    fn live_glonass_unknown_day_settles_after_gps_in_same_sequence() {
        let (bytes, messages, times) = esbc_stream();
        assert_eq!(messages[0].system, GnssSystem::Gps);
        assert_eq!(messages[1].system, GnssSystem::Glonass);
        let gps_frame = &bytes[..times[1].offset];
        let glonass_frame = &bytes[times[1].offset..times[2].offset];
        let unknown_day_field = (7 << 27) | (messages[1].header.epoch_time & ((1 << 27) - 1));
        let rewrite = |frame: &[u8], epoch_field: u32, open: bool| {
            let mut body = frame[3..frame.len() - 3].to_vec();
            let epoch_and_flags =
                (epoch_field << 2) | (u32::from(open) << 1) | u32::from(body[6] & 1);
            body[3..7].copy_from_slice(&epoch_and_flags.to_be_bytes());
            rtcm::encode_frame(&body).expect("MSM frame")
        };

        let mut nav_text =
            std::fs::read_to_string(read_fixture(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]))
                .expect("MN nav");
        let rn_text =
            std::fs::read_to_string(read_fixture(&["nav", "ESBC00DNK_R_20201770000_01D_RN.rnx"]))
                .expect("RN nav");
        let (_, rn_body) = rn_text.split_once("END OF HEADER\n").expect("RN header");
        nav_text.push_str(rn_body);
        let mixed_nav = sidereon::parse_rinex_nav(&nav_text).expect("mixed nav");
        let mut check = RtcmEpochMapper::new(&mixed_nav);
        assert_eq!(
            check.place_station_epoch(0, GnssSystem::Glonass, unknown_day_field),
            Err(EpochError::GlonassDayUnsettled {
                field: unknown_day_field
            })
        );

        let nav_path = read_fixture(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]);
        let run = |steps: Vec<Step>| {
            let reads = steps.len();
            let mut driver = offline_driver(&nav_path, steps);
            driver.nav = sidereon::parse_rinex_nav(&nav_text).expect("mixed nav");
            driver.mapper = RtcmEpochMapper::new(&driver.nav);
            let mut frames = Vec::new();
            for _ in 0..reads {
                driver.service().expect("service");
                frames.extend(driver.take_display_frames());
            }
            (driver, frames)
        };

        let glo_open = rewrite(glonass_frame, unknown_day_field, true);
        let gps_open = rewrite(gps_frame, messages[0].header.epoch_time, true);
        let gps_close = rewrite(gps_frame, messages[0].header.epoch_time, false);
        let glo_close = rewrite(glonass_frame, unknown_day_field, false);

        let (control_driver, control_frames) = run(vec![
            Step::Data(gps_open.clone()),
            Step::Data(glo_close.clone()),
        ]);
        let (reclosed_driver, reclosed_frames) = run(vec![
            Step::Data(glo_open.clone()),
            Step::Data(gps_open),
            Step::Data(glo_close),
        ]);
        let (gps_closed_driver, gps_closed_frames) =
            run(vec![Step::Data(glo_open), Step::Data(gps_close)]);

        let summary = |frames: &[MonitorFrame]| -> BTreeMap<GnssSystem, (ObsEpochTime, [u64; 4])> {
            frames
                .iter()
                .map(|frame| {
                    let MonitorFrame::Live(frame) = frame else {
                        panic!("expected live frame");
                    };
                    let system = frame.observations[0].satellite_id.system;
                    let solution = frame.solution.as_ref().expect("fix");
                    let bits = [
                        solution.position.x_m.to_bits(),
                        solution.position.y_m.to_bits(),
                        solution.position.z_m.to_bits(),
                        solution.rx_clock_s.to_bits(),
                    ];
                    (system, (frame.epoch, bits))
                })
                .collect()
        };

        assert!(control_driver.stream_health_lines().is_empty());
        assert_eq!(control_frames.len(), 2);
        let expected = summary(&control_frames);
        for (label, driver, frames) in [
            ("reclosed by GLONASS", reclosed_driver, reclosed_frames),
            ("closed by GPS", gps_closed_driver, gps_closed_frames),
        ] {
            assert!(driver.stream_health_lines().is_empty(), "{label}");
            assert_eq!(frames.len(), 2, "{label}");
            assert_eq!(summary(&frames), expected, "{label}");
            assert_eq!(
                summary(&frames)[&GnssSystem::Glonass].0,
                ObsEpochTime {
                    year: 2020,
                    month: 6,
                    day: 25,
                    hour: 0,
                    minute: 0,
                    second: 0.0,
                },
                "{label}"
            );
        }
    }

    #[test]
    fn live_driver_reads_recorded_rtcm_into_frames() {
        let bytes = std::fs::read(read_fixture(&["rtcm", "gmsd7_20121014.rtcm3"])).expect("rtcm");
        let reads: Vec<Vec<u8>> = bytes[..64 * 1024]
            .chunks(1024)
            .map(<[u8]>::to_vec)
            .collect();
        let frames = run_reads(Source::Tcp, &reads).concat();
        assert!(!frames.is_empty(), "expected live frames from fixture");
        assert_eq!(
            frames.iter().map(|frame| frame.number).collect::<Vec<_>>(),
            (1..=frames.len()).collect::<Vec<_>>()
        );
    }

    /// A CRC-valid frame whose body the reader refuses is counted and shown
    /// beside the connection status, not dropped; so is a frame whose CRC
    /// fails, and a departure the lenient live reader reads. The connection
    /// status itself is unchanged, so its styling is too.
    #[test]
    fn live_driver_counts_and_shows_refused_rtcm_frames() {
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
        let mut driver = live_driver(Source::Tcp, false, vec![vec![Step::Data(bytes)]]);
        assert!(driver.stream_health_lines().is_empty());
        driver.service().expect("service");
        assert!(driver.take_display_frames().is_empty());
        assert_eq!(driver.rtcm_errors, 2);
        assert_eq!(driver.status_text(), "tcp connected");
        let health = driver.stream_health_lines();
        let [diagnostic] = health.as_slice() else {
            panic!("expected one diagnostic: {health:?}");
        };
        assert!(diagnostic.contains("rtcm errors 2"), "{diagnostic}");
        assert!(diagnostic.contains("crc failures 1"), "{diagnostic}");
        assert!(diagnostic.contains("departures 1"), "{diagnostic}");
        assert!(diagnostic.contains("truncated"), "{diagnostic}");

        let mut state = TuiState::new("site.obs", "brdc.rnx", Some(2), 10.0, true);
        state.connection_status = "streaming".to_string();
        state.stream_health = health;
        let backend = TestBackend::new(200, 40);
        let mut terminal = Terminal::new(backend).expect("terminal");
        terminal.draw(|frame| render(frame, &state)).expect("draw");
        let text = buffer_text(terminal.backend());
        assert!(text.contains("streaming"), "{text}");
        assert!(text.contains("rtcm errors 2"), "{text}");
    }

    #[test]
    fn live_reconnect_status_is_entered_after_stream_failure() {
        let mut driver = live_driver(
            Source::Tcp,
            false,
            vec![vec![Step::Fail(ErrorKind::ConnectionReset, "network down")]],
        );
        driver.service().expect("service");
        assert!(driver.take_display_frames().is_empty());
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
            driver.service().expect("service");
            frames.extend(driver.take_display_frames());
        }
        assert_eq!(driver.status_text(), "streaming");
        // No live epoch solves against this NAV, so the acceptance GGA carries
        // the fixed coordinates with placeholder metadata.
        assert!(frames
            .iter()
            .all(|frame| matches!(frame, MonitorFrame::Live(frame) if frame.solution.is_err())));
        let stream = driver.stream.as_ref().expect("connected");
        assert_eq!(stream.is_tls(), transport == Transport::Tls);
        peer_certificates.push(stream.peer_certificates());
        release_first.send(()).expect("release first connection");

        while !driver.status_text().starts_with("reconnecting") {
            assert!(Instant::now() < deadline, "status {}", driver.status_text());
            driver.service().expect("service");
        }
        assert_eq!(driver.status_text(), "reconnecting: stream ended");
        assert_eq!(driver.reconnect_attempts, 1);
        assert!(driver.pending_reconnect_at.is_some());
        assert!(driver.stream.is_none());

        while driver.status_text() != "streaming" {
            assert!(Instant::now() < deadline, "status {}", driver.status_text());
            driver.service().expect("service");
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
        let closing = messages
            .iter()
            .position(|message| !message.header.multiple_message)
            .expect("last message of the first epoch");
        let response = caster_response(&bytes[..times[closing + 1].offset]);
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
            driver.service().expect("service");
            let frames = driver.take_display_frames();
            if !frames.is_empty() {
                break frames;
            }
        };

        let systems = assert_frames_are_direct_solves(
            &driver,
            &frames,
            &messages[..=closing],
            &times[..=closing],
        );
        assert_eq!(
            systems,
            [GnssSystem::Gps, GnssSystem::Galileo, GnssSystem::BeiDou]
        );
        let Some(MonitorFrame::Live(frame)) = frames.last() else {
            panic!("expected live frame");
        };
        let expected_position = solved_gga_position(&frame.solution);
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
        let closing = messages
            .iter()
            .position(|message| !message.header.multiple_message)
            .expect("last message of the first epoch");
        let payload = bytes[..times[closing + 1].offset].to_vec();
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
            driver.service().expect("service");
            let frames = driver.take_display_frames();
            if !frames.is_empty() {
                break frames;
            }
        };
        release.send(()).expect("release caster");

        let systems = assert_frames_are_direct_solves(
            &driver,
            &frames,
            &messages[..=closing],
            &times[..=closing],
        );
        assert_eq!(
            systems,
            [GnssSystem::Gps, GnssSystem::Galileo, GnssSystem::BeiDou]
        );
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
        let closing = messages
            .iter()
            .position(|message| !message.header.multiple_message)
            .expect("last message of the first epoch");
        let first_response = caster_response(&bytes[..times[closing + 1].offset]);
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
            driver.service().expect("service");
            let frames = driver.take_display_frames();
            if !frames.is_empty() {
                break frames;
            }
        };
        let systems = assert_frames_are_direct_solves(
            &driver,
            &frames,
            &messages[..=closing],
            &times[..=closing],
        );
        assert_eq!(
            systems,
            [GnssSystem::Gps, GnssSystem::Galileo, GnssSystem::BeiDou]
        );
        assert_eq!(driver.total_frames, 3);
        let Some(MonitorFrame::Live(frame)) = frames.last() else {
            panic!("expected live frame");
        };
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
            driver.service().expect("service");
        }
        assert_eq!(driver.status_text(), "reconnecting: stream ended");
        assert!(driver.stream.is_none());

        while driver.status_text() != "streaming" {
            assert!(Instant::now() < deadline, "status {}", driver.status_text());
            driver.service().expect("service");
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(driver.total_frames, 3);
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
        let error = driver.service().expect_err("handshake is refused");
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
        let MonitorFrame::Replay(frame) = replay.frame_at(0).expect("frame") else {
            panic!("expected replay frame");
        };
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

    /// Formats `position` at UTC `utc_time` (`HHMMSS.CC`) as the NMEA 0183
    /// `$GPGGA` sentence expected on the wire.
    fn expected_gga_sentence(position: &GgaPosition, utc_time: &str) -> String {
        fn nmea_coord(deg: f64, deg_width: usize, pos: char, neg: char) -> (String, char) {
            assert!(deg.is_finite());
            let hemisphere = if deg.is_sign_negative() { neg } else { pos };
            let abs = deg.abs();
            let mut whole_deg = abs.floor() as u32;
            let scale = 10_000_000_u64;
            let mut minutes_scaled =
                ((abs - f64::from(whole_deg)) * 60.0 * scale as f64 + 0.5).floor() as u64;
            if minutes_scaled >= 60 * scale {
                whole_deg += 1;
                minutes_scaled -= 60 * scale;
            }
            let whole_min = minutes_scaled / scale;
            let frac_min = minutes_scaled % scale;
            (
                format!("{whole_deg:0deg_width$}{whole_min:02}.{frac_min:07}"),
                hemisphere,
            )
        }

        let (lat, ns) = nmea_coord(position.lat_deg, 2, 'N', 'S');
        let (lon, ew) = nmea_coord(position.lon_deg, 3, 'E', 'W');
        let body = format!(
            "GPGGA,{utc_time},{lat},{ns},{lon},{ew},{},{:02},{:.2},{:.1},M,,,,",
            position.fix_quality, position.num_satellites, position.hdop, position.height_m
        );
        let checksum = body.bytes().fold(0_u8, |acc, byte| acc ^ byte);
        format!("${body}*{checksum:02X}\r\n")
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

        driver.service().expect("service");
        assert!(driver.take_display_frames().is_empty());
        assert_eq!(caster.connections(), 1);
        let writes = caster.writes(0);
        assert_eq!(writes.len(), 1);
        assert!(writes[0].starts_with(b"GET /example HTTP/1.1\r\n"));
        clock.advance(Duration::from_secs(30));
        driver.service().expect("service");
        assert!(driver.take_display_frames().is_empty());
        assert_eq!(driver.status_text(), "ntrip connecting");
        assert_eq!(caster.writes(0).len(), 1);

        caster.accept();
        driver.service().expect("service");
        assert!(driver.take_display_frames().is_empty());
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

        driver.service().expect("service");
        let frames = driver.take_display_frames();
        let Some(MonitorFrame::Live(last)) = frames.last() else {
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

        driver.service().expect("connect");
        assert!(driver.take_display_frames().is_empty());
        assert_eq!(caster.writes(0).len(), 1);
        caster.accept();
        driver.service().expect("acceptance");
        assert!(driver.take_display_frames().is_empty());
        assert_eq!(driver.status_text(), "streaming");
        assert_eq!(caster.writes(0).len(), 1);

        clock.advance(Duration::from_millis(500));
        caster.send_payload(&bytes);
        driver.service().expect("stream payload");
        let frames = driver.take_display_frames();
        let systems = assert_frames_are_direct_solves(&driver, &frames, &messages, &times);
        use GnssSystem::{BeiDou, Galileo, Gps};
        assert_eq!(systems, [Gps, Galileo, BeiDou, Gps, Galileo, BeiDou]);
        assert_eq!(driver.mapper.unplaced(), 2);

        let Some(MonitorFrame::Live(last)) = frames.last() else {
            panic!("expected live frame");
        };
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
        driver.service().expect("end of stream");
        assert!(driver.take_display_frames().is_empty());
        clock.advance(Duration::from_secs(1));
        driver.service().expect("reconnect");
        assert!(driver.take_display_frames().is_empty());
        assert_eq!(caster.writes(1).len(), 1);
        caster.accept();
        driver.service().expect("acceptance");
        assert!(driver.take_display_frames().is_empty());
        let writes = caster.writes(1);
        assert_eq!(writes.len(), 2);
        assert_eq!(
            writes[1],
            format_gga(&expected, 45_298.25).expect("sentence")
        );
    }

    /// Per-station MSM assembly feeds NTRIP GGA: split reads and an
    /// interleaved incomplete sequence from another reference station emit no
    /// GGA until a station completes its sequence; the completed station's
    /// solved epoch is sent immediately, survives a disconnect that drops the
    /// other station's incomplete sequence for immediate send on reconnect
    /// acceptance, and is superseded by the next completed per-station epoch
    /// once the GGA interval elapses.
    #[test]
    fn ntrip_gga_uses_per_station_assembled_epoch_across_split_and_interleaved_reads() {
        let (bytes, messages, times) = esbc_stream();
        let sejong = sequence_fixture(SEJONGNAV);
        let closing1 = messages
            .iter()
            .position(|message| !message.header.multiple_message)
            .expect("last message of first epoch");
        let epoch1_end = times[closing1 + 1].offset;
        let epoch1_opening = &bytes[..times[closing1].offset];
        let epoch1_closing = &bytes[times[closing1].offset..epoch1_end];
        let closing2 = messages.len() - 1;
        assert!(!messages[closing2].header.multiple_message);
        let epoch2_opening = &bytes[epoch1_end..times[closing2].offset];
        let epoch2_closing = &bytes[times[closing2].offset..];

        // Station 1001's first frame has the multiple message bit set.
        let other_station_partial = sejong.frame(0);
        let nav = read_fixture(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]);
        let caster = FakeCaster::with(|script| script.hold_acceptance = true);
        let clock = ManualClock::new(Duration::ZERO, utc_on(0, 12, 34, 56, 750));
        let mut driver = ntrip_driver_with_nav(&nav, None, &caster, &clock);

        driver.service().expect("connect");
        caster.accept();
        driver.service().expect("acceptance");
        assert_eq!(driver.status_text(), "streaming");
        assert_eq!(caster.writes(0).len(), 1);

        // Deliver station 0's opening messages split mid-frame and interleaved
        // with an incomplete sequence from station 1001: no epoch completes
        // and no GGA is sent.
        let split1 = epoch1_opening.len() / 2;
        clock.advance(Duration::from_millis(250));
        caster.send_payload(&epoch1_opening[..split1]);
        driver.service().expect("station 0 first half");
        assert!(driver.take_display_frames().is_empty());
        assert_eq!(caster.writes(0).len(), 1);

        caster.send_payload(&epoch1_opening[split1..]);
        caster.send_payload(other_station_partial);
        driver
            .service()
            .expect("station 0 opening and station 1001 partial");
        assert!(driver.take_display_frames().is_empty());
        assert_eq!(caster.writes(0).len(), 1);
        assert_eq!(driver.sequences.pending.len(), 2);

        // Complete station 0's first epoch while station 1001 stays open:
        // station 0 solves cleanly and its solved epoch goes out as GGA.
        clock.advance(Duration::from_millis(250));
        caster.send_payload(epoch1_closing);
        driver.service().expect("station 0 epoch 1 closing");
        let frames1 = driver.take_display_frames();
        let systems1 = assert_frames_are_direct_solves(
            &driver,
            &frames1,
            &messages[..=closing1],
            &times[..=closing1],
        );
        use GnssSystem::{BeiDou, Galileo, Gps};
        assert_eq!(systems1, [Gps, Galileo, BeiDou]);
        assert!(frames1
            .iter()
            .all(|frame| matches!(frame, MonitorFrame::Live(f) if f.station_id == 0)));
        assert_eq!(driver.sequences.pending.len(), 1);
        let Some(MonitorFrame::Live(last1)) = frames1.last() else {
            panic!("expected live frame");
        };
        let expected1 = solved_gga_position(&last1.solution);
        let writes0 = caster.writes(0);
        assert_eq!(writes0.len(), 2);
        assert_eq!(
            writes0[1],
            format_gga(&expected1, 45_297.25).expect("epoch 1 sentence")
        );

        // Disconnect drops station 1001's open sequence without discarding
        // station 0's solved fix; the reconnect sends it on acceptance.
        caster.end_stream();
        driver.service().expect("end of stream");
        assert_eq!(driver.sequences.dropped_sequences, 1);
        assert!(driver.sequences.pending.is_empty());
        clock.advance(Duration::from_secs(1));
        driver.service().expect("reconnect");
        assert_eq!(caster.writes(1).len(), 1);
        caster.accept();
        driver.service().expect("reconnect acceptance");
        let writes1 = caster.writes(1);
        assert_eq!(writes1.len(), 2);
        assert_eq!(
            writes1[1],
            format_gga(&expected1, 45_298.25).expect("reconnect sentence")
        );

        // Deliver station 0's second epoch split across reads and interleaved
        // with station 1001 before the 10 s interval elapses; the next due
        // sentence carries station 0's second solved epoch.
        clock.advance(Duration::from_secs(5));
        caster.send_payload(other_station_partial);
        caster.send_payload(epoch2_opening);
        driver.service().expect("epoch 2 opening");
        assert!(driver.take_display_frames().is_empty());
        assert_eq!(caster.writes(1).len(), 2);

        caster.send_payload(epoch2_closing);
        driver.service().expect("epoch 2 closing");
        let frames2 = driver.take_display_frames();
        let systems2 = assert_frames_are_direct_solves(
            &driver,
            &frames2,
            &messages[closing1 + 1..],
            &times[closing1 + 1..],
        );
        assert_eq!(systems2, [Gps, Galileo, BeiDou]);
        let Some(MonitorFrame::Live(last2)) = frames2.last() else {
            panic!("expected live frame");
        };
        let expected2 = solved_gga_position(&last2.solution);
        assert_ne!(
            expected1.lat_deg.to_bits(),
            expected2.lat_deg.to_bits(),
            "second epoch should differ from first"
        );
        assert_eq!(caster.writes(1).len(), 2);

        clock.advance(Duration::from_secs(5));
        driver.service().expect("idle read triggers 10 s GGA");
        let writes1 = caster.writes(1);
        assert_eq!(writes1.len(), 3);
        assert_eq!(
            writes1[2],
            format_gga(&expected2, 45_308.25).expect("epoch 2 sentence")
        );
    }

    /// With a fixed position, acceptance sends the fixed coordinates with
    /// placeholders; once a split, interleaved station sequence completes and
    /// solves, the next due sentence combines the fixed latitude and longitude
    /// with that per-station solved epoch's height, satellites and HDOP.
    #[test]
    fn fixed_gga_combines_with_per_station_assembled_epoch_metadata() {
        let (bytes, messages, times) = esbc_stream();
        let sejong = sequence_fixture(SEJONGNAV);
        let closing1 = messages
            .iter()
            .position(|message| !message.header.multiple_message)
            .expect("last message of first epoch");
        let epoch1_end = times[closing1 + 1].offset;
        let epoch1_opening = &bytes[..times[closing1].offset];
        let epoch1_closing = &bytes[times[closing1].offset..epoch1_end];

        let nav = read_fixture(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]);
        let caster = FakeCaster::with(|script| script.hold_acceptance = true);
        let clock = ManualClock::new(Duration::ZERO, utc_on(0, 12, 34, 56, 750));
        let mut driver = ntrip_driver_with_nav(&nav, Some(FIXED), &caster, &clock);

        driver.service().expect("connect");
        caster.accept();
        driver.service().expect("acceptance");
        assert_eq!(caster.writes(0).len(), 2);
        assert_eq!(
            caster.writes(0)[1],
            format_gga(&fixed_placeholder_position(), 45_296.75).expect("fixed sentence")
        );

        caster.send_payload(epoch1_opening);
        caster.send_payload(sejong.frame(0));
        driver.service().expect("partial sequences");
        assert!(driver.take_display_frames().is_empty());
        assert_eq!(driver.gga_fix, None);

        caster.send_payload(epoch1_closing);
        driver.service().expect("station 0 closing");
        let frames = driver.take_display_frames();
        let Some(MonitorFrame::Live(last)) = frames.last() else {
            panic!("expected live frame");
        };
        let solved = solved_gga_position(&last.solution);
        let combined = GgaPosition {
            lat_deg: FIXED.lat_deg,
            lon_deg: FIXED.lon_deg,
            ..solved
        };

        clock.advance(Duration::from_secs(10));
        driver.service().expect("10 s GGA");
        let writes = caster.writes(0);
        assert_eq!(writes.len(), 3);
        assert_eq!(
            writes[2],
            format_gga(&combined, 45_306.75).expect("combined sentence")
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

        driver.service().expect("service");
        let writes = caster.writes(0);
        assert_eq!(writes.len(), 2);
        assert_sentence(
            &writes[1],
            &position,
            86_390.25,
            "$GPGGA,235950.25,3725.3200000,N,12205.0280000,W,1,10,1.00,0.0,M,,,,*1E\r\n",
        );

        clock.advance(Duration::from_nanos(9_999_999_999));
        driver.service().expect("service");
        assert_eq!(caster.writes(0).len(), 2);

        // Exactly ten seconds, across UTC midnight.
        clock.advance(Duration::from_nanos(1));
        driver.service().expect("service");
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
        driver.service().expect("service");
        assert_eq!(caster.writes(0).len(), 3);
        clock.advance(Duration::from_secs(7));
        driver.service().expect("service");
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
        driver.service().expect("service");
        assert_eq!(caster.writes(0).len(), 4);
        clock.advance(Duration::from_secs(7));
        driver.service().expect("service");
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
        driver.service().expect("service");
        assert!(driver.status_text().starts_with("reconnecting"));
        clock.advance(Duration::from_millis(999));
        driver.service().expect("service");
        assert_eq!(caster.connections(), 1);
        clock.advance(Duration::from_millis(1));
        driver.service().expect("service");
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
        driver.service().expect("service");
        assert_eq!(driver.status_text(), "streaming");
        for _ in 0..3 {
            clock.advance(Duration::from_secs(10));
            driver.service().expect("service");
        }
        assert_eq!(caster.writes(0).len(), 1);

        let (solved, failed) = esbc_solves();
        driver.gga_fix = GgaFix::from_solution(&failed);
        driver.service().expect("service");
        assert_eq!(caster.writes(0).len(), 1);

        driver.gga_fix = GgaFix::from_solution(&solved);
        clock.advance(Duration::from_millis(500));
        driver.service().expect("service");
        let writes = caster.writes(0);
        assert_eq!(writes.len(), 2);
        let expected = solved_gga_position(&solved);
        assert_sentence(
            &writes[1],
            &expected,
            45_327.25,
            &expected_gga_sentence(&expected, "123527.25"),
        );

        driver.gga_fix = GgaFix::from_solution(&failed);
        clock.advance(Duration::from_secs(10));
        driver.service().expect("service");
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

        driver.service().expect("service");
        caster.accept();
        driver.service().expect("service");
        assert_eq!(driver.status_text(), "streaming");
        assert_eq!(caster.writes(0).len(), 1);

        driver.gga_fix = GgaFix::from_solution(&solved);
        clock.advance(Duration::from_millis(500));
        driver.service().expect("service");
        let writes = caster.writes(0);
        assert_eq!(writes.len(), 2);
        assert_sentence(
            &writes[1],
            &expected,
            45_297.25,
            &expected_gga_sentence(&expected, "123457.25"),
        );

        // The caster ends the stream two seconds later; the reconnect waits
        // one second and the new caster holds its answer five seconds more.
        caster.end_stream();
        clock.advance(Duration::from_secs(2));
        driver.service().expect("service");
        assert!(driver.status_text().starts_with("reconnecting"));
        clock.advance(Duration::from_secs(1));
        driver.service().expect("service");
        assert_eq!(caster.connections(), 2);
        clock.advance(Duration::from_secs(5));
        driver.service().expect("service");
        assert_eq!(driver.status_text(), "ntrip connecting");
        let writes = caster.writes(1);
        assert_eq!(writes.len(), 1);
        assert!(writes[0].starts_with(b"GET /example HTTP/1.1\r\n"));

        caster.accept();
        driver.service().expect("service");
        assert_eq!(driver.status_text(), "streaming");
        assert_eq!(driver.total_frames, 0);
        assert_eq!(caster.writes(0).len(), 2);
        let writes = caster.writes(1);
        assert_eq!(writes.len(), 2);
        assert_sentence(
            &writes[1],
            &expected,
            45_305.25,
            &expected_gga_sentence(&expected, "123505.25"),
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
        let error = driver.service().expect_err("write failure");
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
            driver.service().expect("service");
            clock.advance(Duration::from_secs(10));
        }
        assert_eq!(driver.status_text(), "tcp connected");
        assert_eq!(caster.connections(), 1);
        assert!(caster.writes(0).is_empty());
    }

    /// The NTRIP request goes out on each connection, and a reconnection
    /// parses its response afresh.
    #[test]
    fn ntrip_reconnection_sends_a_new_request() {
        let sejong = sequence_fixture(SEJONGNAV);
        let (wire, _) = ntrip_wire(&sejong.bytes);
        let written = Rc::new(RefCell::new(Vec::new()));
        let mut driver = live_driver_with(
            Source::Ntrip,
            false,
            vec![
                vec![Step::Data(wire[..wire.len() / 2].to_vec()), Step::End],
                vec![Step::Data(wire.clone())],
            ],
            Rc::clone(&written),
        );
        driver.service().expect("service");
        assert_eq!(driver.status_text(), "streaming");
        driver.service().expect("service");
        assert_eq!(driver.status_text(), "reconnecting: stream ended");
        let first: Vec<FrameDigest> = driver.take_display_frames().iter().map(digest).collect();
        driver.pending_reconnect_at = None;
        driver.service().expect("service");
        assert_eq!(driver.status_text(), "streaming");
        let second: Vec<FrameDigest> = driver.take_display_frames().iter().map(digest).collect();
        let alone = whole_stream_frames(&sejong);
        assert_eq!(contents(&second), contents(&alone));
        assert_eq!(contents(&first), contents(&alone[..first.len()]));
        let requests = String::from_utf8_lossy(&written.borrow())
            .matches("GET /MOUNT HTTP/1.1")
            .count();
        assert_eq!(requests, 2);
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
