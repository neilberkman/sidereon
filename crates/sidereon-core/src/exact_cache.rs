//! Exact-product cache identity binding and atomic publication.
//!
//! The pure functions in this module define one commit record for every
//! Sidereon interface, including WebAssembly hosts. On native targets,
//! [`ExactProductCache`] adds bounded cross-process locking, immutable entry
//! staging, durable writes, and an atomic reader-visible commit.
//!
//! Network transport and product parsing remain outside this module. Callers
//! must validate product semantics before publication and repeat that semantic
//! validation on bytes returned from a cache hit.

use crate::data::{DataCatalogError, DistributionSource, ProductIdentity};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fmt::Write as _;
use std::time::Duration;

/// Commit-record version shared by all Sidereon interfaces.
pub const EXACT_CACHE_SCHEMA_VERSION: u8 = 3;

/// Directory below one exact identity/source cache directory.
pub const EXACT_CACHE_CONTROL_DIRECTORY: &str = ".sidereon-cache-v3";

/// Name of the single reader-visible commit record.
pub const EXACT_CACHE_MARKER_FILENAME: &str = "current.json";

/// Error produced by the shared exact-product cache protocol.
#[derive(Debug, thiserror::Error)]
pub enum ExactCacheError {
    /// The product identity is internally inconsistent.
    #[error("invalid exact product identity: {0}")]
    Identity(#[from] DataCatalogError),
    /// An immutable transaction identifier is not 32 lower-case hexadecimal characters.
    #[error("invalid exact-cache entry identifier")]
    InvalidEntryId,
    /// A commit record is malformed or does not bind the supplied entry.
    #[error("invalid or mismatched exact-cache commit: {0}")]
    InvalidCommit(&'static str),
    /// A native filesystem operation failed.
    #[cfg(not(target_arch = "wasm32"))]
    #[error("exact-cache {operation} failed: {source}")]
    Io {
        /// Operation that failed.
        operation: &'static str,
        /// Underlying filesystem error.
        #[source]
        source: std::io::Error,
    },
    /// The per-entry cross-process lock was not acquired in time.
    #[cfg(not(target_arch = "wasm32"))]
    #[error("timed out waiting for the exact-cache lock")]
    LockTimeout,
    /// A live single-flight owner did not commit within the configured wait.
    #[error("timed out waiting for the exact-cache in-flight owner")]
    SingleFlightTimeout,
    /// The single-flight owner token is no longer current or its heartbeat failed.
    #[error("exact-cache single-flight ownership was lost")]
    SingleFlightOwnershipLost,
    /// Single-flight duration options are zero or internally inconsistent.
    #[error("invalid exact-cache single-flight options")]
    InvalidSingleFlightOptions,
    /// Cross-process durable cache publication is unsupported on this platform.
    #[cfg(not(target_arch = "wasm32"))]
    #[error("durable exact-cache publication is unsupported on this platform")]
    UnsupportedPlatform,
}

/// Digests and lengths bound by one exact-cache commit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExactCacheDigests {
    /// SHA-256 of canonical full [`ProductIdentity`] bytes.
    pub identity_sha256: String,
    /// Explicit distribution source.
    pub distribution_source: String,
    /// SHA-256 of decompressed, validated product bytes.
    pub product_sha256: String,
    /// Product byte length.
    pub product_byte_length: u64,
    /// SHA-256 of distributor archive bytes.
    pub archive_sha256: String,
    /// Archive byte length.
    pub archive_byte_length: u64,
    /// SHA-256 of the exact provenance bytes.
    pub provenance_sha256: String,
    /// Provenance byte length.
    pub provenance_byte_length: u64,
}

/// Parsed, verified commit record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedExactCacheCommit {
    /// Immutable transaction identifier referenced by the marker.
    pub entry_id: String,
    /// Verified identity, source, and byte bindings.
    pub digests: ExactCacheDigests,
}

/// Time to wait by default for another owner's download.
pub(crate) const DEFAULT_WAIT_TIMEOUT: Duration = Duration::from_secs(30 * 60);

/// Bounded timing policy for exact-cache single-flight coordination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct ExactCacheSingleFlightOptions {
    /// Interval between committed-entry and heartbeat observations.
    pub poll_interval: Duration,
    /// Interval between automatic owner heartbeat writes.
    pub heartbeat_interval: Duration,
    /// Required continuous no-progress interval before owner retirement.
    pub liveness_timeout: Duration,
    /// Maximum total time spent waiting for another owner.
    pub wait_timeout: Duration,
}

impl Default for ExactCacheSingleFlightOptions {
    fn default() -> Self {
        Self {
            poll_interval: Duration::from_millis(50),
            heartbeat_interval: Duration::from_secs(5),
            liveness_timeout: Duration::from_secs(30),
            wait_timeout: DEFAULT_WAIT_TIMEOUT,
        }
    }
}

impl ExactCacheSingleFlightOptions {
    fn validate(self) -> Result<Self, ExactCacheError> {
        if self.wait_timeout.is_zero() {
            return Err(ExactCacheError::InvalidSingleFlightOptions);
        }
        self.validate_intervals()
    }

    /// Every rule but the one for the total wait: a flight takes zero as one poll.
    fn validate_intervals(self) -> Result<Self, ExactCacheError> {
        if self.poll_interval.is_zero()
            || self.heartbeat_interval.is_zero()
            || self.liveness_timeout.is_zero()
            || self.heartbeat_interval >= self.liveness_timeout
        {
            return Err(ExactCacheError::InvalidSingleFlightOptions);
        }
        Ok(self)
    }
}

/// Target-neutral next action for an exact-cache single-flight waiter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExactCacheSingleFlightDecision {
    /// Observe the committed entry and owner revision again after this delay.
    Wait(Duration),
    /// Recheck the exact owner revision atomically and take over if unchanged.
    Takeover,
    /// Stop without downloading because the bounded total wait expired.
    Timeout,
}

/// Target-neutral liveness state shared by filesystem and browser substrates.
#[derive(Debug, Clone)]
pub struct ExactCacheSingleFlightWait {
    started: Duration,
    unchanged_since: Duration,
    observation_sha256: Option<[u8; 32]>,
}

impl ExactCacheSingleFlightWait {
    /// Begin observing an owner at one monotonic timestamp.
    #[must_use]
    pub fn new(now: Duration) -> Self {
        Self {
            started: now,
            unchanged_since: now,
            observation_sha256: None,
        }
    }

    /// Observe an opaque owner/heartbeat revision and select the next action.
    ///
    /// `now` and the returned delay use a caller-local monotonic clock. The
    /// revision must change whenever the owner token or heartbeat changes.
    pub fn observe(
        &mut self,
        now: Duration,
        revision: &[u8],
        options: ExactCacheSingleFlightOptions,
    ) -> Result<ExactCacheSingleFlightDecision, ExactCacheError> {
        let options = options.validate()?;
        Ok(self.observe_validated(now, revision, options))
    }

    fn observe_validated(
        &mut self,
        now: Duration,
        revision: &[u8],
        options: ExactCacheSingleFlightOptions,
    ) -> ExactCacheSingleFlightDecision {
        let revision_sha256: [u8; 32] = Sha256::digest(revision).into();
        if self.observation_sha256 != Some(revision_sha256) {
            self.observation_sha256 = Some(revision_sha256);
            self.unchanged_since = now;
        }

        let no_progress = now.saturating_sub(self.unchanged_since);
        if no_progress >= options.liveness_timeout {
            return ExactCacheSingleFlightDecision::Takeover;
        }
        let elapsed = now.saturating_sub(self.started);
        if elapsed >= options.wait_timeout {
            return ExactCacheSingleFlightDecision::Timeout;
        }
        ExactCacheSingleFlightDecision::Wait(
            options
                .poll_interval
                .min(options.wait_timeout - elapsed)
                .min(options.liveness_timeout - no_progress),
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct CommitRecord {
    schema_version: u8,
    entry: String,
    identity_sha256: String,
    distribution_source: String,
    product_sha256: String,
    product_byte_length: u64,
    archive_sha256: String,
    archive_byte_length: u64,
    provenance_sha256: String,
    provenance_byte_length: u64,
}

/// Return the SHA-256 binding for every field of an exact product identity.
pub fn identity_sha256(identity: &ProductIdentity) -> Result<String, ExactCacheError> {
    Ok(sha256_hex(&identity.canonical_bytes()?))
}

/// Build a canonical commit record for an immutable cache transaction.
///
/// `entry_id` must be a freshly allocated, immutable transaction directory.
/// Native callers normally use [`ExactProductCache::publish`], which allocates
/// it. WebAssembly hosts can generate 16 random bytes, encode them as lower-case
/// hexadecimal, store the three byte objects under that identifier, and then
/// atomically replace their commit marker with the returned bytes.
pub fn build_commit_record(
    identity: &ProductIdentity,
    source: DistributionSource,
    entry_id: &str,
    product: &[u8],
    archive: &[u8],
    provenance: &[u8],
) -> Result<Vec<u8>, ExactCacheError> {
    validate_entry_id(entry_id)?;
    let record = CommitRecord {
        schema_version: EXACT_CACHE_SCHEMA_VERSION,
        entry: entry_id.to_owned(),
        identity_sha256: identity_sha256(identity)?,
        distribution_source: source.code().to_owned(),
        product_sha256: sha256_hex(product),
        product_byte_length: byte_length(product)?,
        archive_sha256: sha256_hex(archive),
        archive_byte_length: byte_length(archive)?,
        provenance_sha256: sha256_hex(provenance),
        provenance_byte_length: byte_length(provenance)?,
    };
    serde_json::to_vec(&record).map_err(|_| ExactCacheError::InvalidCommit("serialization"))
}

/// Verify that one marker and immutable byte triple belong to the requested
/// full identity and explicit distribution source.
///
/// The returned provenance bytes are authenticated by the marker but remain
/// application data. The acquisition interface must parse them and confirm
/// requested/resolved identities and product semantics before accepting a hit.
pub fn verify_commit_record(
    identity: &ProductIdentity,
    source: DistributionSource,
    marker: &[u8],
    product: &[u8],
    archive: &[u8],
    provenance: &[u8],
) -> Result<VerifiedExactCacheCommit, ExactCacheError> {
    let record: CommitRecord = serde_json::from_slice(marker)
        .map_err(|_| ExactCacheError::InvalidCommit("malformed JSON"))?;
    if record.schema_version != EXACT_CACHE_SCHEMA_VERSION {
        return Err(ExactCacheError::InvalidCommit("schema version"));
    }
    validate_entry_id(&record.entry)?;
    let expected_identity = identity_sha256(identity)?;
    let expected = ExactCacheDigests {
        identity_sha256: expected_identity,
        distribution_source: source.code().to_owned(),
        product_sha256: sha256_hex(product),
        product_byte_length: byte_length(product)?,
        archive_sha256: sha256_hex(archive),
        archive_byte_length: byte_length(archive)?,
        provenance_sha256: sha256_hex(provenance),
        provenance_byte_length: byte_length(provenance)?,
    };
    let actual = ExactCacheDigests {
        identity_sha256: record.identity_sha256,
        distribution_source: record.distribution_source,
        product_sha256: record.product_sha256,
        product_byte_length: record.product_byte_length,
        archive_sha256: record.archive_sha256,
        archive_byte_length: record.archive_byte_length,
        provenance_sha256: record.provenance_sha256,
        provenance_byte_length: record.provenance_byte_length,
    };
    if actual != expected {
        return Err(ExactCacheError::InvalidCommit("identity, source, or bytes"));
    }
    Ok(VerifiedExactCacheCommit {
        entry_id: record.entry,
        digests: actual,
    })
}

fn validate_entry_id(entry_id: &str) -> Result<(), ExactCacheError> {
    if entry_id.len() == 32
        && entry_id
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        Ok(())
    } else {
        Err(ExactCacheError::InvalidEntryId)
    }
}

fn byte_length(bytes: &[u8]) -> Result<u64, ExactCacheError> {
    u64::try_from(bytes.len()).map_err(|_| ExactCacheError::InvalidCommit("byte length overflow"))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut encoded = String::with_capacity(64);
    for byte in digest {
        write!(&mut encoded, "{byte:02x}").expect("writing to String cannot fail");
    }
    encoded
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use super::directory::{present, Base, Directory, Place};
    use super::*;
    use crate::astro::constants::time::SECONDS_PER_DAY_I64;
    use std::ffi::OsStr;
    use std::fs::{self, File};
    use std::io::{ErrorKind, Write};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock};
    use std::thread::{self, JoinHandle};
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    pub(super) const LOCK_FILENAME: &str = ".sidereon-cache.lock";
    pub(super) const ENTRIES_DIRECTORY: &str = "entries";
    pub(super) const INFLIGHT_FILENAME: &str = "in-flight.json";
    pub(super) const INFLIGHT_HEARTBEAT_DIRECTORY: &str = "in-flight-heartbeats";
    const INFLIGHT_PROTOCOL_VERSION: u8 = 1;
    /// How long the files of a retired entry stay for callers that hold only a path.
    pub(super) const DEFAULT_PATH_GRACE: Duration = Duration::from_secs(60 * 60);

    /// How long a dropped owner waits for the lock to release its marker.
    const RELEASE_LOCK_WAIT: Duration = Duration::from_millis(250);
    /// Bounds of an owner's wait for the publication lock. The lower one keeps
    /// acquired bytes when the caller chose a very short total wait and another
    /// process is in one of its short transitions.
    const PUBLISH_LOCK_WAIT_MIN: Duration = Duration::from_secs(5);
    const PUBLISH_LOCK_WAIT_MAX: Duration = Duration::from_secs(366 * SECONDS_PER_DAY_I64 as u64);

    /// Paths and exact bytes from one verified immutable cache entry.
    #[derive(Debug, Clone)]
    pub struct CommittedExactCacheEntry {
        /// Immutable transaction identifier.
        pub entry_id: String,
        /// Validated product path.
        pub product_path: PathBuf,
        /// Distributor archive path.
        pub archive_path: PathBuf,
        /// Provenance path.
        pub provenance_path: PathBuf,
        /// Exact product bytes authenticated by the commit record.
        pub product: Vec<u8>,
        /// Exact archive bytes authenticated by the commit record.
        pub archive: Vec<u8>,
        /// Exact provenance bytes authenticated by the commit record.
        pub provenance: Vec<u8>,
    }

    /// Result of opening an exact cache with single-flight coordination.
    #[derive(Debug)]
    pub enum ExactCacheOpen {
        /// A complete committed entry was already available or was published
        /// by the owner observed while waiting.
        Hit(CommittedExactCacheEntry),
        /// This process owns acquisition and is the only caller that should fetch.
        Owner(ExactCacheOwner),
    }

    /// Committed entries that a single-flight caller does not accept.
    ///
    /// The default accepts every verified entry and returns the error of an
    /// unreadable one, as [`ExactProductCache::open_single_flight`] does.
    #[derive(Debug, Clone, Default, PartialEq, Eq)]
    #[non_exhaustive]
    pub struct ExactCacheFlightRequest {
        /// Identifier of a committed entry the caller read and refused. That
        /// entry counts as a miss; an entry with another identifier is a hit.
        pub replace_entry: Option<String>,
        /// Count a commit whose entry cannot be read or verified as a miss
        /// instead of returning its error.
        pub replace_unreadable: bool,
    }

    /// Result of one [`ExactCacheFlight::poll`].
    #[derive(Debug)]
    #[non_exhaustive]
    pub enum ExactCacheFlightStep {
        /// A verified committed entry that the request does not refuse.
        Hit(CommittedExactCacheEntry),
        /// This caller owns acquisition and is the only one that should fetch.
        Owner(ExactCacheOwner),
        /// Another caller owns acquisition, or its transition holds the lock.
        /// Poll again after this delay.
        Wait(Duration),
    }

    /// Progress of one single-flight caller, independent of the clock and the
    /// way the caller waits.
    #[derive(Debug, Clone)]
    struct FlightState {
        options: ExactCacheSingleFlightOptions,
        request: ExactCacheFlightRequest,
        started: Duration,
        wait_state: ExactCacheSingleFlightWait,
    }

    /// Single-flight open that never sleeps; see
    /// [`ExactProductCache::begin_single_flight`].
    pub struct ExactCacheFlight {
        cache: ExactProductCache,
        state: FlightState,
        clock: Box<dyn MonotonicClock>,
    }

    impl std::fmt::Debug for ExactCacheFlight {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter
                .debug_struct("ExactCacheFlight")
                .field("stable_path", &self.cache.stable_path)
                .field("state", &self.state)
                .finish_non_exhaustive()
        }
    }

    impl ExactCacheFlight {
        /// Take one step: return a hit, become the owner, or say how long to
        /// wait before the next call.
        ///
        /// The call does not sleep and does not wait for a lock. It reads the
        /// committed entry and may write coordination files. When the total
        /// wait is over, it returns [`ExactCacheError::SingleFlightTimeout`].
        pub fn poll(&mut self) -> Result<ExactCacheFlightStep, ExactCacheError> {
            self.state.poll(&self.cache, self.clock.as_ref())
        }
    }

    impl FlightState {
        fn new(
            options: ExactCacheSingleFlightOptions,
            request: ExactCacheFlightRequest,
            clock: &dyn MonotonicClock,
        ) -> Self {
            let started = clock.now();
            Self {
                options,
                request,
                started,
                wait_state: ExactCacheSingleFlightWait::new(started),
            }
        }

        fn poll(
            &mut self,
            cache: &ExactProductCache,
            clock: &dyn MonotonicClock,
        ) -> Result<ExactCacheFlightStep, ExactCacheError> {
            if let Some(entry) = cache.read_requested(&self.request)? {
                return Ok(ExactCacheFlightStep::Hit(entry));
            }
            let now = clock.now();
            let Some(snapshot) = cache.read_inflight_snapshot()? else {
                if let Some(step) = cache.try_claim_transition(self.options, &self.request)? {
                    return Ok(step);
                }
                return self.wait_for_transition(now);
            };
            let decision =
                self.wait_state
                    .observe_validated(now, &snapshot.revision(), self.options);
            test_failpoint("after_inflight_wait_observation");
            match decision {
                ExactCacheSingleFlightDecision::Wait(duration) => {
                    Ok(ExactCacheFlightStep::Wait(duration))
                }
                ExactCacheSingleFlightDecision::Takeover => {
                    if let Some(step) =
                        cache.try_takeover_transition(&snapshot, self.options, &self.request)?
                    {
                        return Ok(step);
                    }
                    self.wait_for_transition(clock.now())
                }
                ExactCacheSingleFlightDecision::Timeout => {
                    Err(ExactCacheError::SingleFlightTimeout)
                }
            }
        }

        fn wait_for_transition(
            &self,
            now: Duration,
        ) -> Result<ExactCacheFlightStep, ExactCacheError> {
            let elapsed = now.saturating_sub(self.started);
            if elapsed >= self.options.wait_timeout {
                return Err(ExactCacheError::SingleFlightTimeout);
            }
            Ok(ExactCacheFlightStep::Wait(
                self.options
                    .poll_interval
                    .min(self.options.wait_timeout - elapsed),
            ))
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
    #[serde(deny_unknown_fields)]
    pub(super) struct InflightRecord {
        protocol_version: u8,
        pub(super) owner_token: String,
        process_id: u32,
        process_nonce: String,
        created_unix_ms: u64,
        identity_sha256: String,
        distribution_source: String,
    }

    impl InflightRecord {
        /// Parse a well-formed record; anything else counts as malformed.
        pub(super) fn parse(marker: &[u8]) -> Option<Self> {
            serde_json::from_slice::<Self>(marker)
                .ok()
                .filter(|record| {
                    record.protocol_version == INFLIGHT_PROTOCOL_VERSION
                        && validate_entry_id(&record.owner_token).is_ok()
                        && validate_entry_id(&record.process_nonce).is_ok()
                })
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct InflightSnapshot {
        marker: Vec<u8>,
        record: Option<InflightRecord>,
        heartbeat: Option<HeartbeatFingerprint>,
    }

    impl InflightSnapshot {
        fn revision(&self) -> [u8; 32] {
            let mut digest = Sha256::new();
            let marker_len = u64::try_from(self.marker.len()).unwrap_or(u64::MAX);
            digest.update(marker_len.to_be_bytes());
            digest.update(&self.marker);
            match &self.heartbeat {
                Some(heartbeat) => {
                    digest.update([1]);
                    digest.update(heartbeat.byte_length.to_be_bytes());
                    match heartbeat.modified {
                        Some(modified) => match modified.duration_since(UNIX_EPOCH) {
                            Ok(duration) => {
                                digest.update([1]);
                                digest.update(duration.as_secs().to_be_bytes());
                                digest.update(duration.subsec_nanos().to_be_bytes());
                            }
                            Err(error) => {
                                digest.update([2]);
                                digest.update(error.duration().as_secs().to_be_bytes());
                                digest.update(error.duration().subsec_nanos().to_be_bytes());
                            }
                        },
                        None => digest.update([0]),
                    }
                }
                None => digest.update([0]),
            }
            digest.finalize().into()
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct HeartbeatFingerprint {
        byte_length: u64,
        modified: Option<SystemTime>,
    }

    #[derive(Debug)]
    struct HeartbeatControl {
        stopped: Mutex<bool>,
        wake: Condvar,
    }

    impl HeartbeatControl {
        fn wait(&self, interval: Duration) -> bool {
            let stopped = self.stopped.lock().expect("heartbeat mutex poisoned");
            let (stopped, _) = self
                .wake
                .wait_timeout_while(stopped, interval, |stopped| !*stopped)
                .expect("heartbeat condition variable poisoned");
            *stopped
        }

        fn stop(&self) {
            *self.stopped.lock().expect("heartbeat mutex poisoned") = true;
            self.wake.notify_all();
        }
    }

    /// Exclusive right to fetch and publish one single-flight cache miss.
    pub struct ExactCacheOwner {
        cache: ExactProductCache,
        token: String,
        options: ExactCacheSingleFlightOptions,
        heartbeat_control: Arc<HeartbeatControl>,
        heartbeat_failed: Arc<AtomicBool>,
        heartbeat_thread: Option<JoinHandle<()>>,
        released: bool,
    }

    impl std::fmt::Debug for ExactCacheOwner {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter
                .debug_struct("ExactCacheOwner")
                .field("stable_path", &self.cache.stable_path)
                .field("token", &self.token)
                .field("options", &self.options)
                .field("heartbeat_failed", &self.heartbeat_failed)
                .field("released", &self.released)
                .finish_non_exhaustive()
        }
    }

    trait MonotonicClock: Send + Sync {
        fn now(&self) -> Duration;
        fn sleep(&self, duration: Duration);
    }

    struct SystemMonotonicClock {
        origin: Instant,
    }

    impl SystemMonotonicClock {
        fn new() -> Self {
            Self {
                origin: Instant::now(),
            }
        }
    }

    impl MonotonicClock for SystemMonotonicClock {
        fn now(&self) -> Duration {
            self.origin.elapsed()
        }

        fn sleep(&self, duration: Duration) {
            thread::sleep(duration);
        }
    }

    #[cfg(feature = "exact-cache-test-failpoints")]
    #[derive(Debug, Clone)]
    #[doc(hidden)]
    pub struct ExactCacheTestClock {
        state: Arc<(Mutex<TestClockState>, Condvar)>,
    }

    #[cfg(feature = "exact-cache-test-failpoints")]
    #[derive(Debug)]
    struct TestClockState {
        now: Duration,
        sleepers: usize,
    }

    #[cfg(feature = "exact-cache-test-failpoints")]
    impl ExactCacheTestClock {
        /// Create a stopped monotonic clock for deterministic integration tests.
        #[must_use]
        pub fn new() -> Self {
            Self {
                state: Arc::new((
                    Mutex::new(TestClockState {
                        now: Duration::ZERO,
                        sleepers: 0,
                    }),
                    Condvar::new(),
                )),
            }
        }

        /// Advance the clock and wake every cache waiter.
        pub fn advance(&self, duration: Duration) {
            let (state, wake) = &*self.state;
            let mut state = state.lock().expect("test clock mutex poisoned");
            state.now = state.now.saturating_add(duration);
            wake.notify_all();
        }

        /// Block until at least `count` cache sleeps have begun.
        pub fn wait_for_sleepers(&self, count: usize) {
            let deadline = Instant::now() + Duration::from_secs(10);
            let (state, wake) = &*self.state;
            let mut state = state.lock().expect("test clock mutex poisoned");
            while state.sleepers < count {
                let remaining = deadline
                    .checked_duration_since(Instant::now())
                    .expect("timed out waiting for test-clock sleeper");
                let (next, timeout) = wake
                    .wait_timeout(state, remaining)
                    .expect("test clock condition variable poisoned");
                state = next;
                assert!(
                    !timeout.timed_out() || state.sleepers >= count,
                    "timed out waiting for test-clock sleeper"
                );
            }
        }
    }

    #[cfg(feature = "exact-cache-test-failpoints")]
    impl Default for ExactCacheTestClock {
        fn default() -> Self {
            Self::new()
        }
    }

    #[cfg(feature = "exact-cache-test-failpoints")]
    impl MonotonicClock for ExactCacheTestClock {
        fn now(&self) -> Duration {
            self.state.0.lock().expect("test clock mutex poisoned").now
        }

        fn sleep(&self, duration: Duration) {
            let (state, wake) = &*self.state;
            let mut state = state.lock().expect("test clock mutex poisoned");
            let deadline = state.now.saturating_add(duration);
            state.sleepers += 1;
            wake.notify_all();
            while state.now < deadline {
                state = wake
                    .wait(state)
                    .expect("test clock condition variable poisoned");
            }
        }
    }

    /// One exact identity/source cache rooted at the caller's stable product path.
    #[derive(Debug, Clone)]
    pub struct ExactProductCache {
        stable_path: PathBuf,
        identity: ProductIdentity,
        source: DistributionSource,
    }

    /// Held cross-process lock for one [`ExactProductCache`].
    pub struct ExactCacheGuard {
        lock_file: File,
        stable_path: PathBuf,
        /// The directory of the lock file. Work under the lock starts here, so
        /// it stays there if the path leads elsewhere later.
        base: Base,
    }

    impl Drop for ExactCacheGuard {
        fn drop(&mut self) {
            let _ = self.lock_file.unlock();
        }
    }

    impl ExactCacheOwner {
        fn new(
            cache: ExactProductCache,
            token: String,
            options: ExactCacheSingleFlightOptions,
        ) -> Self {
            let heartbeat_control = Arc::new(HeartbeatControl {
                stopped: Mutex::new(false),
                wake: Condvar::new(),
            });
            let heartbeat_failed = Arc::new(AtomicBool::new(false));
            let thread_cache = cache.clone();
            let thread_token = token.clone();
            let thread_control = Arc::clone(&heartbeat_control);
            let thread_failed = Arc::clone(&heartbeat_failed);
            let heartbeat_thread = thread::Builder::new()
                .name("exact-cache-heartbeat".to_owned())
                .spawn(move || {
                    while !thread_control.wait(options.heartbeat_interval) {
                        if thread_cache
                            .refresh_inflight_heartbeat(&thread_token)
                            .is_err()
                        {
                            thread_failed.store(true, Ordering::Release);
                            break;
                        }
                    }
                })
                .ok();
            if heartbeat_thread.is_none() {
                heartbeat_failed.store(true, Ordering::Release);
            }
            Self {
                cache,
                token,
                options,
                heartbeat_control,
                heartbeat_failed,
                heartbeat_thread,
                released: false,
            }
        }

        /// Refresh this owner's liveness heartbeat immediately.
        pub fn heartbeat(&self) -> Result<(), ExactCacheError> {
            if self.heartbeat_failed.load(Ordering::Acquire) {
                return Err(ExactCacheError::SingleFlightOwnershipLost);
            }
            let result = self.cache.refresh_inflight_heartbeat(&self.token);
            if result.is_err() {
                self.heartbeat_failed.store(true, Ordering::Release);
            }
            result
        }

        /// Publish validated bytes and release single-flight ownership.
        ///
        /// The heartbeat goes on while the call waits for the publication lock,
        /// which a caller of [`ExactProductCache::lock`] can hold for a whole
        /// download. The wait is bounded by the total wait of the options, but
        /// is at least 5 s.
        pub fn publish(
            mut self,
            product: &[u8],
            archive: &[u8],
            provenance: &[u8],
        ) -> Result<CommittedExactCacheEntry, ExactCacheError> {
            let timeout = self
                .options
                .wait_timeout
                .clamp(PUBLISH_LOCK_WAIT_MIN, PUBLISH_LOCK_WAIT_MAX);
            let heartbeat_failed = Arc::clone(&self.heartbeat_failed);
            let guard = self
                .cache
                .lock_while(timeout, || !heartbeat_failed.load(Ordering::Acquire))?
                .ok_or(ExactCacheError::SingleFlightOwnershipLost)?;
            self.stop_heartbeat();
            if self.heartbeat_failed.load(Ordering::Acquire) {
                return Err(ExactCacheError::SingleFlightOwnershipLost);
            }
            let control = guard
                .control()?
                .ok_or(ExactCacheError::SingleFlightOwnershipLost)?;
            if !self
                .cache
                .inflight_token_is_current(&control, &self.token)?
            {
                return Err(ExactCacheError::SingleFlightOwnershipLost);
            }
            let entry = self.cache.publish(&guard, product, archive, provenance)?;
            self.cache.release_inflight(&guard, &self.token)?;
            self.released = true;
            Ok(entry)
        }

        fn stop_heartbeat(&mut self) {
            self.heartbeat_control.stop();
            if let Some(heartbeat_thread) = self.heartbeat_thread.take() {
                if heartbeat_thread.join().is_err() {
                    self.heartbeat_failed.store(true, Ordering::Release);
                }
            }
        }
    }

    impl Drop for ExactCacheOwner {
        fn drop(&mut self) {
            self.stop_heartbeat();
            if self.released {
                return;
            }
            if let Ok(guard) = self.cache.lock(RELEASE_LOCK_WAIT) {
                let _ = self.cache.release_inflight(&guard, &self.token);
            }
        }
    }

    impl ExactProductCache {
        /// Create a cache handle after validating the complete identity.
        pub fn new(
            stable_path: impl Into<PathBuf>,
            identity: ProductIdentity,
            source: DistributionSource,
        ) -> Result<Self, ExactCacheError> {
            identity.validate()?;
            let stable_path = stable_path.into();
            if stable_path.file_name().is_none() || stable_path.parent().is_none() {
                return Err(ExactCacheError::InvalidCommit("stable product path"));
            }
            Ok(Self {
                stable_path,
                identity,
                source,
            })
        }

        /// Stable caller-facing path used to locate this cache entry.
        #[must_use]
        pub fn stable_path(&self) -> &Path {
            &self.stable_path
        }

        /// Open this cache with bounded single-flight miss coalescing.
        ///
        /// A hit contains bytes verified by the unchanged schema-v3 commit
        /// protocol. Only the returned owner should perform acquisition.
        pub fn open_single_flight(
            &self,
            options: ExactCacheSingleFlightOptions,
        ) -> Result<ExactCacheOpen, ExactCacheError> {
            let clock = SystemMonotonicClock::new();
            self.open_single_flight_with_clock(options, &clock)
        }

        /// Open using an injectable monotonic clock for deterministic tests.
        #[cfg(feature = "exact-cache-test-failpoints")]
        #[doc(hidden)]
        pub fn open_single_flight_with_test_clock(
            &self,
            options: ExactCacheSingleFlightOptions,
            clock: &ExactCacheTestClock,
        ) -> Result<ExactCacheOpen, ExactCacheError> {
            self.open_single_flight_with_clock(options, clock)
        }

        /// Begin a single-flight open that the caller drives by polling.
        ///
        /// [`ExactCacheFlight::poll`] never sleeps, so a caller can wait on its
        /// own scheduler. The protocol and the results are those of
        /// [`Self::open_single_flight`], with two additions. `request` can name
        /// a committed entry that the caller refused, or ask for an unreadable
        /// one to be replaced. A zero `wait_timeout` is allowed and means that
        /// the first poll does not return [`ExactCacheFlightStep::Wait`].
        ///
        /// The total wait counts from this call. A caller that begins again
        /// after refusing a hit passes what is left of its own total wait.
        pub fn begin_single_flight(
            &self,
            options: ExactCacheSingleFlightOptions,
            request: ExactCacheFlightRequest,
        ) -> Result<ExactCacheFlight, ExactCacheError> {
            self.begin_single_flight_with_clock(
                options,
                request,
                Box::new(SystemMonotonicClock::new()),
            )
        }

        /// Begin with an injectable monotonic clock for deterministic tests.
        #[cfg(feature = "exact-cache-test-failpoints")]
        #[doc(hidden)]
        pub fn begin_single_flight_with_test_clock(
            &self,
            options: ExactCacheSingleFlightOptions,
            request: ExactCacheFlightRequest,
            clock: &ExactCacheTestClock,
        ) -> Result<ExactCacheFlight, ExactCacheError> {
            self.begin_single_flight_with_clock(options, request, Box::new(clock.clone()))
        }

        fn begin_single_flight_with_clock(
            &self,
            options: ExactCacheSingleFlightOptions,
            request: ExactCacheFlightRequest,
            clock: Box<dyn MonotonicClock>,
        ) -> Result<ExactCacheFlight, ExactCacheError> {
            let options = options.validate_intervals()?;
            if let Some(entry_id) = &request.replace_entry {
                validate_entry_id(entry_id)?;
            }
            ensure_supported_platform()?;
            let state = FlightState::new(options, request, clock.as_ref());
            Ok(ExactCacheFlight {
                cache: self.clone(),
                state,
                clock,
            })
        }

        /// Acquire the per-entry cross-process lock with bounded waiting.
        ///
        /// [`DEFAULT_EXACT_CACHE_LOCK_TIMEOUT`](crate::acquisition::DEFAULT_EXACT_CACHE_LOCK_TIMEOUT)
        /// is the timeout for a caller that has none of its own. `Duration::MAX`
        /// waits until the lock is free.
        pub fn lock(&self, timeout: Duration) -> Result<ExactCacheGuard, ExactCacheError> {
            self.lock_while(timeout, || true)?
                .ok_or(ExactCacheError::LockTimeout)
        }

        /// Wait for the lock as long as `keep_waiting` holds; `None` when it
        /// ended the wait.
        fn lock_while(
            &self,
            timeout: Duration,
            keep_waiting: impl Fn() -> bool,
        ) -> Result<Option<ExactCacheGuard>, ExactCacheError> {
            ensure_supported_platform()?;
            let parent = self.parent()?;
            durable_create_dir_all(parent)?;
            let base = Base::open(parent).map_err(|source| io("open lock", source))?;
            let lock_file = base
                .directory()
                .lock_file(LOCK_FILENAME, true)
                .map_err(|source| io("open lock", source))?;
            lock_file
                .sync_all()
                .map_err(|source| io("sync lock", source))?;
            base.directory()
                .sync()
                .map_err(|source| io("sync directory", source))?;
            // `None` for a time so long that the clock does not reach its end.
            let deadline = Instant::now().checked_add(timeout);
            loop {
                match lock_file.try_lock() {
                    Ok(()) => {
                        return Ok(Some(ExactCacheGuard {
                            lock_file,
                            stable_path: self.stable_path.clone(),
                            base,
                        }));
                    }
                    Err(error) => {
                        let source: std::io::Error = error.into();
                        if source.kind() == ErrorKind::WouldBlock {
                            let left = deadline.map_or(Duration::MAX, |deadline| {
                                deadline.saturating_duration_since(Instant::now())
                            });
                            if left.is_zero() {
                                return Err(ExactCacheError::LockTimeout);
                            }
                            if !keep_waiting() {
                                return Ok(None);
                            }
                            thread::sleep(left.min(Duration::from_millis(10)));
                            test_failpoint("before_lock_retry");
                        } else {
                            return Err(io("lock", source));
                        }
                    }
                }
            }
        }

        /// Read and digest-verify the currently committed immutable entry.
        ///
        /// Returns `Ok(None)` only when no commit marker exists. A malformed,
        /// incomplete, or mismatched entry is an error, never a cache miss.
        pub fn read(&self) -> Result<Option<CommittedExactCacheEntry>, ExactCacheError> {
            let marker_path = self.marker_path();
            for _ in 0..16 {
                let marker = match fs::read(&marker_path) {
                    Ok(bytes) => bytes,
                    Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
                    Err(source) => return Err(io("read marker", source)),
                };
                test_read_barrier();
                match self.read_committed_entry(&marker) {
                    Ok(entry) => return Ok(Some(entry)),
                    Err(error) => match fs::read(&marker_path) {
                        Ok(current) if current != marker => continue,
                        Err(current_error) if current_error.kind() == ErrorKind::NotFound => {
                            continue;
                        }
                        _ => return Err(error),
                    },
                }
            }
            Err(ExactCacheError::InvalidCommit(
                "commit changed repeatedly during read",
            ))
        }

        /// Read the committed entry, with the ones the request refuses as a miss.
        fn read_requested(
            &self,
            request: &ExactCacheFlightRequest,
        ) -> Result<Option<CommittedExactCacheEntry>, ExactCacheError> {
            match self.read() {
                Ok(Some(entry)) if request.replace_entry.as_ref() == Some(&entry.entry_id) => {
                    Ok(None)
                }
                Err(_) if request.replace_unreadable => Ok(None),
                other => other,
            }
        }

        fn read_committed_entry(
            &self,
            marker: &[u8],
        ) -> Result<CommittedExactCacheEntry, ExactCacheError> {
            let record: CommitRecord = serde_json::from_slice(marker)
                .map_err(|_| ExactCacheError::InvalidCommit("malformed JSON"))?;
            validate_entry_id(&record.entry)?;
            let paths = self.entry_paths(&record.entry)?;
            let product = fs::read(&paths.product).map_err(|source| io("read product", source))?;
            let archive = fs::read(&paths.archive).map_err(|source| io("read archive", source))?;
            let provenance =
                fs::read(&paths.provenance).map_err(|source| io("read provenance", source))?;
            let verified = verify_commit_record(
                &self.identity,
                self.source,
                marker,
                &product,
                &archive,
                &provenance,
            )?;
            Ok(CommittedExactCacheEntry {
                entry_id: verified.entry_id,
                product_path: paths.product,
                archive_path: paths.archive,
                provenance_path: paths.provenance,
                product,
                archive,
                provenance,
            })
        }

        /// Publish a complete validated candidate under the held entry lock.
        pub fn publish(
            &self,
            guard: &ExactCacheGuard,
            product: &[u8],
            archive: &[u8],
            provenance: &[u8],
        ) -> Result<CommittedExactCacheEntry, ExactCacheError> {
            self.require_guard(guard)?;
            ensure_supported_platform()?;
            // If the directory was deleted or replaced under the lock, the
            // entry goes where the path leads now.
            let created;
            let base = if guard.base.is_current() {
                &guard.base
            } else {
                let parent = self.parent()?;
                durable_create_dir_all(parent)?;
                created = Base::open(parent).map_err(|source| io("create directory", source))?;
                &created
            };
            let sync = |source| io("sync directory", source);
            let control = open_control_directory(base)?;
            let entries = open_or_create(&control, ENTRIES_DIRECTORY, "create entry")?;
            let entry_id = Self::allocate_entry_id(&entries)?;
            let paths = self.entry_paths(&entry_id)?;
            let entry = entries
                .linked_child(&entry_id)
                .map_err(|source| io("create immutable file", source))?;
            entries.sync().map_err(sync)?;
            let marker_temp = format!(".{EXACT_CACHE_MARKER_FILENAME}.{entry_id}.tmp");
            let write = |directory: &Directory, path: &Path, bytes: &[u8]| {
                write_exclusive(directory, path.file_name().unwrap_or_default(), bytes)
            };
            let marker = build_commit_record(
                &self.identity,
                self.source,
                &entry_id,
                product,
                archive,
                provenance,
            )?;
            let result: Result<(), ExactCacheError> = (|| {
                write(&entry, &paths.product, product)?;
                test_failpoint("after_payload");
                write(&entry, &paths.archive, archive)?;
                test_failpoint("after_archive");
                write(&entry, &paths.provenance, provenance)?;
                test_failpoint("after_metadata");
                entry.sync().map_err(sync)?;
                entries.sync().map_err(sync)?;
                test_failpoint("after_entry_sync");
                write(&control, Path::new(&marker_temp), &marker)?;
                test_failpoint("after_marker_write");
                control
                    .rename(&marker_temp, EXACT_CACHE_MARKER_FILENAME)
                    .map_err(|source| io("rename marker", source))?;
                test_failpoint("after_marker_rename");
                control.sync().map_err(sync)?;
                test_failpoint("after_commit_sync");
                Ok(())
            })();
            if result.is_err() {
                let _ = control.remove_file(&marker_temp);
                if current_entry_id(&control).as_deref() != Some(entry_id.as_str()) {
                    // Its own files only, in the directories they are in.
                    for path in [&paths.product, &paths.archive, &paths.provenance] {
                        let _ = entry.remove_file(path.file_name().unwrap_or_default());
                    }
                    let _ = entries.remove_directory(&entry_id);
                }
            }
            result?;
            Ok(CommittedExactCacheEntry {
                entry_id,
                product_path: paths.product,
                archive_path: paths.archive,
                provenance_path: paths.provenance,
                product: product.to_vec(),
                archive: archive.to_vec(),
                provenance: provenance.to_vec(),
            })
        }

        /// Remove unreferenced transactions while holding the entry lock.
        ///
        /// An entry that [`prune_exact_cache`](super::prune_exact_cache) retired
        /// stays for the path grace of that prune, because a caller may still
        /// use its path. Nothing is removed through a symbolic link below the
        /// directory of the stable path.
        pub fn cleanup_abandoned(&self, guard: &ExactCacheGuard) -> Result<(), ExactCacheError> {
            self.require_guard(guard)?;
            // What cannot be read or removed is left for the next cleanup.
            let _ = remove_abandoned(&guard.base);
            Ok(())
        }

        fn open_single_flight_with_clock(
            &self,
            options: ExactCacheSingleFlightOptions,
            clock: &dyn MonotonicClock,
        ) -> Result<ExactCacheOpen, ExactCacheError> {
            let options = options.validate()?;
            ensure_supported_platform()?;
            let mut state = FlightState::new(options, ExactCacheFlightRequest::default(), clock);
            loop {
                match state.poll(self, clock)? {
                    ExactCacheFlightStep::Hit(entry) => return Ok(ExactCacheOpen::Hit(entry)),
                    ExactCacheFlightStep::Owner(owner) => return Ok(ExactCacheOpen::Owner(owner)),
                    ExactCacheFlightStep::Wait(duration) => clock.sleep(duration),
                }
            }
        }

        fn try_claim_transition(
            &self,
            options: ExactCacheSingleFlightOptions,
            request: &ExactCacheFlightRequest,
        ) -> Result<Option<ExactCacheFlightStep>, ExactCacheError> {
            let Some(guard) = self.try_transition_guard()? else {
                return Ok(None);
            };
            if let Some(entry) = self.read_requested(request)? {
                return Ok(Some(ExactCacheFlightStep::Hit(entry)));
            }
            let control = guard.control()?;
            if self.inflight_snapshot_in(control.as_ref())?.is_some() {
                return Ok(None);
            }
            let Some(token) = self.claim_inflight(&guard)? else {
                return Ok(None);
            };
            Ok(Some(ExactCacheFlightStep::Owner(ExactCacheOwner::new(
                self.clone(),
                token,
                options,
            ))))
        }

        fn try_takeover_transition(
            &self,
            observed: &InflightSnapshot,
            options: ExactCacheSingleFlightOptions,
            request: &ExactCacheFlightRequest,
        ) -> Result<Option<ExactCacheFlightStep>, ExactCacheError> {
            let Some(guard) = self.try_transition_guard()? else {
                return Ok(None);
            };
            if let Some(entry) = self.read_requested(request)? {
                return Ok(Some(ExactCacheFlightStep::Hit(entry)));
            }
            let control = guard.control()?;
            if self.inflight_snapshot_in(control.as_ref())?.as_ref() != Some(observed) {
                return Ok(None);
            }
            if !self.retire_inflight(&guard, observed)? {
                return Ok(None);
            }
            let Some(token) = self.claim_inflight(&guard)? else {
                return Ok(None);
            };
            Ok(Some(ExactCacheFlightStep::Owner(ExactCacheOwner::new(
                self.clone(),
                token,
                options,
            ))))
        }

        fn try_transition_guard(&self) -> Result<Option<ExactCacheGuard>, ExactCacheError> {
            match self.lock(Duration::ZERO) {
                Ok(guard) => Ok(Some(guard)),
                Err(ExactCacheError::LockTimeout) => Ok(None),
                Err(error) => Err(error),
            }
        }

        fn claim_inflight(
            &self,
            guard: &ExactCacheGuard,
        ) -> Result<Option<String>, ExactCacheError> {
            self.require_guard(guard)?;
            let control = open_control_directory(&guard.base)?;
            let heartbeats = open_or_create(
                &control,
                INFLIGHT_HEARTBEAT_DIRECTORY,
                "create immutable file",
            )?;
            if matches!(control.find(INFLIGHT_FILENAME), Ok(Some(_))) {
                return Ok(None);
            }

            let token = random_identifier("random in-flight owner token")?;
            let heartbeat = heartbeat_name(&token);
            write_exclusive(&heartbeats, heartbeat.as_ref(), b"\0")?;
            let sync = |source| io("sync directory", source);
            heartbeats.sync().map_err(sync)?;
            test_failpoint("after_inflight_heartbeat");

            let record = InflightRecord {
                protocol_version: INFLIGHT_PROTOCOL_VERSION,
                owner_token: token.clone(),
                process_id: std::process::id(),
                process_nonce: process_nonce()?,
                created_unix_ms: unix_milliseconds(),
                identity_sha256: identity_sha256(&self.identity)?,
                distribution_source: self.source.code().to_owned(),
            };
            let marker = serde_json::to_vec(&record)
                .map_err(|_| ExactCacheError::InvalidCommit("in-flight serialization"))?;
            if !write_exclusive_if_absent(&control, INFLIGHT_FILENAME, &marker)? {
                let _ = heartbeats.remove_file(&heartbeat);
                return Ok(None);
            }
            test_failpoint("after_inflight_marker");
            control.sync().map_err(sync)?;
            test_failpoint("after_inflight_sync");
            Ok(Some(token))
        }

        /// The control directory at the stable path now, without the lock.
        fn open_control(&self) -> Result<Option<Directory>, ExactCacheError> {
            let control =
                present(Directory::open(self.parent()?)).and_then(|parent| match parent {
                    Some(parent) => parent.linked_child_if_present(EXACT_CACHE_CONTROL_DIRECTORY),
                    None => Ok(None),
                });
            control.map_err(|source| io("read in-flight marker", source))
        }

        fn read_inflight_snapshot(&self) -> Result<Option<InflightSnapshot>, ExactCacheError> {
            self.inflight_snapshot_in(self.open_control()?.as_ref())
        }

        fn inflight_snapshot_in(
            &self,
            control: Option<&Directory>,
        ) -> Result<Option<InflightSnapshot>, ExactCacheError> {
            let Some(control) = control else {
                return Ok(None);
            };
            let marker = match control.read_linked(INFLIGHT_FILENAME) {
                Ok(marker) => marker,
                Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
                Err(source) => return Err(io("read in-flight marker", source)),
            };
            let record = InflightRecord::parse(&marker);
            if let Some(record) = &record {
                if record.identity_sha256 != identity_sha256(&self.identity)?
                    || record.distribution_source != self.source.code()
                {
                    return Err(ExactCacheError::InvalidCommit(
                        "in-flight identity or source",
                    ));
                }
            }
            let heartbeat = match &record {
                Some(record) => {
                    let heartbeat = control
                        .linked_child_if_present(INFLIGHT_HEARTBEAT_DIRECTORY)
                        .and_then(|directory| match directory {
                            Some(directory) => {
                                directory.find_linked(heartbeat_name(&record.owner_token))
                            }
                            None => Ok(None),
                        })
                        .map_err(|source| io("read in-flight heartbeat", source))?;
                    heartbeat.map(|found| HeartbeatFingerprint {
                        byte_length: found.bytes,
                        modified: Some(found.modified),
                    })
                }
                None => None,
            };
            Ok(Some(InflightSnapshot {
                marker,
                record,
                heartbeat,
            }))
        }

        fn refresh_inflight_heartbeat(&self, token: &str) -> Result<(), ExactCacheError> {
            let control = self
                .open_control()?
                .ok_or(ExactCacheError::SingleFlightOwnershipLost)?;
            if !self.inflight_token_is_current(&control, token)? {
                return Err(ExactCacheError::SingleFlightOwnershipLost);
            }
            let mut heartbeat = control
                .linked_child(INFLIGHT_HEARTBEAT_DIRECTORY)
                .and_then(|directory| directory.append_linked(&heartbeat_name(token)))
                .map_err(|source| io("open in-flight heartbeat", source))?;
            heartbeat
                .write_all(b"\0")
                .map_err(|source| io("write in-flight heartbeat", source))?;
            heartbeat
                .sync_all()
                .map_err(|source| io("sync in-flight heartbeat", source))?;
            test_failpoint("after_inflight_heartbeat_refresh");
            Ok(())
        }

        fn inflight_token_is_current(
            &self,
            control: &Directory,
            token: &str,
        ) -> Result<bool, ExactCacheError> {
            Ok(self
                .inflight_snapshot_in(Some(control))?
                .and_then(|snapshot| snapshot.record)
                .is_some_and(|record| record.owner_token == token))
        }

        fn release_inflight(
            &self,
            guard: &ExactCacheGuard,
            token: &str,
        ) -> Result<(), ExactCacheError> {
            self.require_guard(guard)?;
            let control = guard.control()?;
            let Some(snapshot) = self.inflight_snapshot_in(control.as_ref())? else {
                return Ok(());
            };
            if snapshot
                .record
                .as_ref()
                .map(|record| record.owner_token.as_str())
                != Some(token)
            {
                return Ok(());
            }
            let _ = self.retire_inflight(guard, &snapshot)?;
            Ok(())
        }

        fn retire_inflight(
            &self,
            guard: &ExactCacheGuard,
            expected: &InflightSnapshot,
        ) -> Result<bool, ExactCacheError> {
            self.require_guard(guard)?;
            let Some(control) = guard.control()? else {
                return Ok(false);
            };
            if self.inflight_snapshot_in(Some(&control))?.as_ref() != Some(expected) {
                return Ok(false);
            }
            let sync = |directory: &Directory| {
                directory
                    .sync()
                    .map_err(|source| io("sync directory", source))
            };
            let nonce = random_identifier("random retired marker id")?;
            let token = expected
                .record
                .as_ref()
                .map_or("malformed", |record| record.owner_token.as_str());
            let retired = format!(".in-flight.{token}.{nonce}.retired");
            match control.rename(INFLIGHT_FILENAME, &retired) {
                Ok(()) => {}
                Err(error) if error.kind() == ErrorKind::NotFound => return Ok(false),
                Err(source) => return Err(io("retire in-flight marker", source)),
            }
            test_failpoint("after_inflight_retire");

            let retired_marker = control
                .read_linked(&retired)
                .map_err(|source| io("read retired in-flight marker", source))?;
            if retired_marker != expected.marker {
                let _ = write_exclusive_if_absent(&control, INFLIGHT_FILENAME, &retired_marker)?;
                let _ = control.remove_file(&retired);
                sync(&control)?;
                return Ok(false);
            }

            sync(&control)?;
            test_failpoint("after_inflight_retire_sync");
            control
                .remove_file(&retired)
                .map_err(|source| io("remove retired in-flight marker", source))?;
            if let Some(record) = &expected.record {
                let name = heartbeat_name(&record.owner_token);
                let removed = match control.linked_child_if_present(INFLIGHT_HEARTBEAT_DIRECTORY) {
                    Ok(Some(heartbeats)) => present(heartbeats.remove_file(name)).map(|_| ()),
                    Ok(None) => Ok(()),
                    Err(error) => Err(error),
                };
                removed.map_err(|source| io("remove in-flight heartbeat", source))?;
            }
            test_failpoint("after_inflight_reap");
            sync(&control)?;
            if let Ok(heartbeats) = control.linked_child(INFLIGHT_HEARTBEAT_DIRECTORY) {
                sync(&heartbeats)?;
            }
            test_failpoint("after_inflight_reap_sync");
            Ok(true)
        }

        fn require_guard(&self, guard: &ExactCacheGuard) -> Result<(), ExactCacheError> {
            if guard.stable_path == self.stable_path {
                Ok(())
            } else {
                Err(ExactCacheError::InvalidCommit("cache lock scope"))
            }
        }

        fn control_directory(&self) -> PathBuf {
            self.stable_path
                .parent()
                .expect("validated cache path has parent")
                .join(EXACT_CACHE_CONTROL_DIRECTORY)
        }

        fn marker_path(&self) -> PathBuf {
            self.control_directory().join(EXACT_CACHE_MARKER_FILENAME)
        }

        fn parent(&self) -> Result<&Path, ExactCacheError> {
            self.stable_path
                .parent()
                .ok_or(ExactCacheError::InvalidCommit("stable product parent"))
        }

        fn entry_paths(&self, entry_id: &str) -> Result<EntryPaths, ExactCacheError> {
            validate_entry_id(entry_id)?;
            let filename = self
                .stable_path
                .file_name()
                .ok_or(ExactCacheError::InvalidCommit("stable product filename"))?;
            let entry = self
                .control_directory()
                .join(ENTRIES_DIRECTORY)
                .join(entry_id);
            let product = entry.join(filename);
            let archive = entry.join(format!("{}.archive", filename.to_string_lossy()));
            let provenance = entry.join(format!("{}.provenance.json", filename.to_string_lossy()));
            Ok(EntryPaths {
                product,
                archive,
                provenance,
            })
        }

        fn allocate_entry_id(entries: &Directory) -> Result<String, ExactCacheError> {
            for _ in 0..128 {
                let entry_id = random_identifier("random entry id")?;
                match entries.create_directory(&entry_id) {
                    Ok(()) => return Ok(entry_id),
                    Err(error) if error.kind() == ErrorKind::AlreadyExists => continue,
                    Err(source) => return Err(io("create entry", source)),
                }
            }
            Err(ExactCacheError::InvalidCommit("entry identifier collision"))
        }
    }

    impl ExactCacheGuard {
        /// The control directory beside the held lock file, also through a link.
        fn control(&self) -> Result<Option<Directory>, ExactCacheError> {
            self.base
                .directory()
                .linked_child_if_present(EXACT_CACHE_CONTROL_DIRECTORY)
                .map_err(|source| io("read in-flight marker", source))
        }
    }

    fn heartbeat_name(token: &str) -> String {
        format!("{token}.heartbeat")
    }

    fn current_entry_id(control: &Directory) -> Option<String> {
        let marker = control.read_linked(EXACT_CACHE_MARKER_FILENAME).ok()?;
        let record: CommitRecord = serde_json::from_slice(&marker).ok()?;
        validate_entry_id(&record.entry).ok()?;
        Some(record.entry)
    }

    /// See [`ExactProductCache::cleanup_abandoned`]. One entry that cannot be
    /// removed does not keep the others.
    fn remove_abandoned(base: &Base) -> std::io::Result<()> {
        let Some(control) = Place::base(base)?.child_if_present(EXACT_CACHE_CONTROL_DIRECTORY)?
        else {
            return Ok(());
        };
        let directory = control.open()?;
        let current = match directory.find(EXACT_CACHE_MARKER_FILENAME)? {
            Some(_) => match current_entry_id(&directory) {
                Some(current) => Some(current),
                None => return Ok(()),
            },
            None => None,
        };
        let entries = control.child_if_present(ENTRIES_DIRECTORY)?;
        if let Some(entries) = &entries {
            let now = SystemTime::now();
            let records = retired::records(&directory)?;
            for name in entries.open()?.names()? {
                if current.as_deref() == name.to_str() {
                    continue;
                }
                let in_grace = records.iter().any(|record| {
                    name.to_str() == Some(record.entry_id.as_str())
                        && record
                            .at
                            .is_none_or(|retired| file_age(now, retired) < record.grace)
                });
                if !in_grace {
                    let _ = entries.remove_tree(&name);
                }
            }
        }
        let prefix = format!(".{EXACT_CACHE_MARKER_FILENAME}.");
        for name in directory.names()? {
            let unfinished = name
                .to_str()
                .is_some_and(|name| name.starts_with(&prefix) && name.ends_with(".tmp"));
            if unfinished {
                let _ = control.remove_file(&name);
            }
        }
        retired::tidy(&control, current.as_deref(), |id| match &entries {
            Some(entries) => Ok(entries.open()?.find(id)?.is_some()),
            None => Ok(false),
        })
    }

    struct EntryPaths {
        product: PathBuf,
        archive: PathBuf,
        provenance: PathBuf,
    }

    fn io(operation: &'static str, source: std::io::Error) -> ExactCacheError {
        ExactCacheError::Io { operation, source }
    }

    /// Age of a file time; one in the future has age zero.
    pub(super) fn file_age(now: SystemTime, time: SystemTime) -> Duration {
        now.duration_since(time).unwrap_or_default()
    }

    pub(super) fn ensure_supported_platform() -> Result<(), ExactCacheError> {
        if cfg!(any(target_os = "linux", target_os = "macos")) {
            Ok(())
        } else {
            Err(ExactCacheError::UnsupportedPlatform)
        }
    }

    fn durable_create_dir_all(path: &Path) -> Result<(), ExactCacheError> {
        if path.is_dir() {
            return Ok(());
        }
        let mut missing = Vec::new();
        let mut cursor = path;
        while !cursor.exists() {
            missing.push(cursor.to_path_buf());
            cursor = cursor
                .parent()
                .ok_or(ExactCacheError::InvalidCommit("cache directory parent"))?;
        }
        for directory in missing.iter().rev() {
            match fs::create_dir(directory) {
                Ok(()) => {}
                Err(error) if error.kind() == ErrorKind::AlreadyExists && directory.is_dir() => {}
                Err(source) => return Err(io("create directory", source)),
            }
            let parent = directory
                .parent()
                .ok_or(ExactCacheError::InvalidCommit("cache directory parent"))?;
            sync_directory(parent)?;
        }
        Ok(())
    }

    fn open_control_directory(base: &Base) -> Result<Directory, ExactCacheError> {
        open_or_create(
            base.directory(),
            EXACT_CACHE_CONTROL_DIRECTORY,
            "create directory",
        )
    }

    /// Open a directory, also through a link, or create it durably. `next` is
    /// the operation that fails if something has the name but is no directory
    /// that can be used.
    fn open_or_create(
        parent: &Directory,
        name: &str,
        next: &'static str,
    ) -> Result<Directory, ExactCacheError> {
        match parent.linked_child_if_present(name) {
            Ok(Some(directory)) => return Ok(directory),
            Ok(None) => {}
            Err(source) => {
                if matches!(parent.find_linked(name), Ok(Some(_))) {
                    return Err(io(next, source));
                }
            }
        }
        if let Err(source) = parent.create_directory(name) {
            // Another process may have made it. Behind a link without a target
            // there is still nothing.
            if source.kind() != ErrorKind::AlreadyExists
                || !matches!(parent.find_linked(name), Ok(Some(_)))
            {
                return Err(io("create directory", source));
            }
        }
        parent
            .sync()
            .map_err(|source| io("sync directory", source))?;
        parent.linked_child(name).map_err(|source| io(next, source))
    }

    fn write_exclusive(
        directory: &Directory,
        name: &OsStr,
        bytes: &[u8],
    ) -> Result<(), ExactCacheError> {
        let mut file = directory
            .create_new(name)
            .map_err(|source| io("create immutable file", source))?;
        file.write_all(bytes)
            .map_err(|source| io("write immutable file", source))?;
        file.sync_all()
            .map_err(|source| io("sync immutable file", source))
    }

    fn write_exclusive_if_absent(
        directory: &Directory,
        name: &str,
        bytes: &[u8],
    ) -> Result<bool, ExactCacheError> {
        let mut file = match directory.create_new(name) {
            Ok(file) => file,
            Err(error) if error.kind() == ErrorKind::AlreadyExists => return Ok(false),
            Err(source) => return Err(io("create in-flight marker", source)),
        };
        let result = file
            .write_all(bytes)
            .map_err(|source| io("write in-flight marker", source))
            .and_then(|()| {
                file.sync_all()
                    .map_err(|source| io("sync in-flight marker", source))
            });
        if result.is_err() {
            let _ = directory.remove_file(name);
        }
        result.map(|()| true)
    }

    fn random_identifier(operation: &'static str) -> Result<String, ExactCacheError> {
        let mut random = [0_u8; 16];
        getrandom::getrandom(&mut random)
            .map_err(|error| io(operation, std::io::Error::other(error.to_string())))?;
        let mut identifier = String::with_capacity(32);
        for byte in random {
            write!(&mut identifier, "{byte:02x}").expect("writing to String cannot fail");
        }
        Ok(identifier)
    }

    fn process_nonce() -> Result<String, ExactCacheError> {
        static PROCESS_NONCE: OnceLock<String> = OnceLock::new();
        if let Some(nonce) = PROCESS_NONCE.get() {
            return Ok(nonce.clone());
        }
        let nonce = random_identifier("random in-flight process nonce")?;
        let _ = PROCESS_NONCE.set(nonce);
        Ok(PROCESS_NONCE
            .get()
            .expect("process nonce initialized")
            .clone())
    }

    fn unix_milliseconds() -> u64 {
        let milliseconds = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();
        u64::try_from(milliseconds).unwrap_or(u64::MAX)
    }

    fn sync_directory(path: &Path) -> Result<(), ExactCacheError> {
        File::open(path)
            .and_then(|directory| directory.sync_all())
            .map_err(|source| io("sync directory", source))
    }

    #[cfg(feature = "exact-cache-test-failpoints")]
    pub(super) fn test_failpoint(name: &str) {
        if std::env::var_os("SIDEREON_TEST_EXACT_CACHE_PAUSE_FAILPOINT").as_deref()
            == Some(std::ffi::OsStr::new(name))
        {
            let barrier = PathBuf::from(
                std::env::var_os("SIDEREON_TEST_EXACT_CACHE_FAILPOINT_BARRIER")
                    .expect("exact-cache pause failpoint barrier"),
            );
            fs::write(barrier.with_extension("ready"), b"ready")
                .expect("write exact-cache failpoint barrier");
            let release = barrier.with_extension("release");
            let deadline = Instant::now() + Duration::from_secs(30);
            while !release.exists() {
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for exact-cache failpoint release"
                );
                thread::sleep(Duration::from_millis(5));
            }
        }
        if std::env::var_os("SIDEREON_TEST_EXACT_CACHE_FAILPOINT").as_deref()
            == Some(std::ffi::OsStr::new(name))
        {
            std::process::exit(86);
        }
    }

    #[cfg(not(feature = "exact-cache-test-failpoints"))]
    pub(super) fn test_failpoint(_name: &str) {}

    #[cfg(feature = "exact-cache-test-failpoints")]
    fn test_read_barrier() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            let Some(barrier) = std::env::var_os("SIDEREON_TEST_EXACT_CACHE_READ_BARRIER") else {
                return;
            };
            let barrier = PathBuf::from(barrier);
            fs::write(barrier.with_extension("ready"), b"ready")
                .expect("write exact-cache read barrier");
            let release = barrier.with_extension("release");
            let deadline = Instant::now() + Duration::from_secs(10);
            while !release.exists() {
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for exact-cache read barrier"
                );
                thread::sleep(Duration::from_millis(5));
            }
        });
    }

    #[cfg(not(feature = "exact-cache-test-failpoints"))]
    fn test_read_barrier() {}

    #[cfg(test)]
    mod native_tests {
        use super::*;

        #[test]
        fn inflight_snapshot_revision_uses_fixed_u64_marker_length() {
            let snapshot = InflightSnapshot {
                marker: b"owner-1".to_vec(),
                record: None,
                heartbeat: None,
            };
            let mut expected = Sha256::new();
            expected.update(7_u64.to_be_bytes());
            expected.update(b"owner-1");
            expected.update([0]);
            let expected: [u8; 32] = expected.finalize().into();
            assert_eq!(snapshot.revision(), expected);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod directory;
#[cfg(not(target_arch = "wasm32"))]
mod prune;
#[cfg(not(target_arch = "wasm32"))]
mod retired;

#[cfg(not(target_arch = "wasm32"))]
pub use native::{
    CommittedExactCacheEntry, ExactCacheFlight, ExactCacheFlightRequest, ExactCacheFlightStep,
    ExactCacheGuard, ExactCacheOpen, ExactCacheOwner, ExactProductCache,
};

#[cfg(not(target_arch = "wasm32"))]
pub use prune::{
    prune_exact_cache, ExactCachePruneAction, ExactCachePruneError, ExactCachePruneItem,
    ExactCachePruneOptions, ExactCachePruneReason, ExactCachePruneReport, ExactCachePruneUntouched,
};

#[cfg(all(not(target_arch = "wasm32"), feature = "exact-cache-test-failpoints"))]
#[doc(hidden)]
pub use native::ExactCacheTestClock;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{product, AnalysisCenter, ProductDate, ProductType};

    fn identity() -> ProductIdentity {
        product(
            AnalysisCenter::CodUlt,
            ProductType::Sp3,
            ProductDate::new(2026, 7, 16).expect("date"),
            Some("05M"),
            Some("0000"),
        )
        .expect("product")
        .identity()
        .expect("identity")
    }

    #[test]
    fn commit_binds_every_byte_group_identity_and_source() {
        let identity = identity();
        let marker = build_commit_record(
            &identity,
            DistributionSource::Direct,
            "0123456789abcdef0123456789abcdef",
            b"product",
            b"archive",
            b"provenance",
        )
        .expect("commit");
        let verified = verify_commit_record(
            &identity,
            DistributionSource::Direct,
            &marker,
            b"product",
            b"archive",
            b"provenance",
        )
        .expect("verify");
        assert_eq!(verified.entry_id, "0123456789abcdef0123456789abcdef");

        for (product, archive, provenance) in [
            (&b"changed"[..], &b"archive"[..], &b"provenance"[..]),
            (&b"product"[..], &b"changed"[..], &b"provenance"[..]),
            (&b"product"[..], &b"archive"[..], &b"changed"[..]),
        ] {
            assert!(verify_commit_record(
                &identity,
                DistributionSource::Direct,
                &marker,
                product,
                archive,
                provenance,
            )
            .is_err());
        }
        assert!(verify_commit_record(
            &identity,
            DistributionSource::NasaCddis,
            &marker,
            b"product",
            b"archive",
            b"provenance",
        )
        .is_err());
    }

    #[test]
    fn malformed_entry_ids_are_rejected() {
        for entry in [
            "",
            "ABCDEF0123456789ABCDEF0123456789",
            "0123456789abcdef0123456789abcdeg",
            "0123456789abcdef",
        ] {
            assert!(build_commit_record(
                &identity(),
                DistributionSource::Direct,
                entry,
                b"product",
                b"archive",
                b"provenance",
            )
            .is_err());
        }
    }

    #[test]
    fn single_flight_wait_state_resets_on_progress_and_prefers_stale_takeover() {
        let options = ExactCacheSingleFlightOptions {
            poll_interval: Duration::from_secs(2),
            heartbeat_interval: Duration::from_secs(1),
            liveness_timeout: Duration::from_secs(5),
            wait_timeout: Duration::from_secs(20),
        };
        let mut wait = ExactCacheSingleFlightWait::new(Duration::ZERO);
        assert_eq!(
            wait.observe(Duration::ZERO, b"owner-a:1", options)
                .expect("first observation"),
            ExactCacheSingleFlightDecision::Wait(Duration::from_secs(2))
        );
        assert_eq!(
            wait.observe(Duration::from_secs(4), b"owner-a:1", options)
                .expect("unchanged observation"),
            ExactCacheSingleFlightDecision::Wait(Duration::from_secs(1))
        );
        assert_eq!(
            wait.observe(Duration::from_secs(4), b"owner-a:2", options)
                .expect("heartbeat progress"),
            ExactCacheSingleFlightDecision::Wait(Duration::from_secs(2))
        );
        assert_eq!(
            wait.observe(Duration::from_secs(9), b"owner-a:2", options)
                .expect("stale observation"),
            ExactCacheSingleFlightDecision::Takeover
        );

        let options = ExactCacheSingleFlightOptions {
            wait_timeout: Duration::from_secs(5),
            ..options
        };
        let mut equal_deadlines = ExactCacheSingleFlightWait::new(Duration::ZERO);
        equal_deadlines
            .observe(Duration::ZERO, b"owner", options)
            .expect("initial observation");
        assert_eq!(
            equal_deadlines
                .observe(Duration::from_secs(5), b"owner", options)
                .expect("equal deadlines"),
            ExactCacheSingleFlightDecision::Takeover
        );
    }

    #[test]
    fn single_flight_wait_state_times_out_while_owner_is_live() {
        let options = ExactCacheSingleFlightOptions {
            poll_interval: Duration::from_secs(1),
            heartbeat_interval: Duration::from_secs(2),
            liveness_timeout: Duration::from_secs(10),
            wait_timeout: Duration::from_secs(3),
        };
        let mut wait = ExactCacheSingleFlightWait::new(Duration::ZERO);
        wait.observe(Duration::ZERO, b"owner:1", options)
            .expect("initial observation");
        assert_eq!(
            wait.observe(Duration::from_secs(3), b"owner:2", options)
                .expect("live owner at wait bound"),
            ExactCacheSingleFlightDecision::Timeout
        );
    }
}
