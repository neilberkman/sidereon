//! Explicit removal of committed exact-cache entries by age and total size.
//!
//! Only `products/v1/<source>/<family>/<key>/.sidereon-cache-v3` is ever
//! changed. Symbolic links are not followed, and files outside the layout stay
//! and are listed in the report.

use super::directory::{present, Base, Directory, Found, Kind, Place, LINK};
use super::native::{
    ensure_supported_platform, file_age, test_failpoint, InflightRecord, DEFAULT_PATH_GRACE,
    ENTRIES_DIRECTORY, INFLIGHT_FILENAME, INFLIGHT_HEARTBEAT_DIRECTORY, LOCK_FILENAME,
};
use super::{
    retired, validate_entry_id, CommitRecord, EXACT_CACHE_CONTROL_DIRECTORY,
    EXACT_CACHE_MARKER_FILENAME, EXACT_CACHE_SCHEMA_VERSION,
};
use crate::astro::constants::time::SECONDS_PER_DAY_I64;
use crate::data::{DistributionSource, ProductType, PRODUCT_CACHE_LAYOUT_ROOT};
use std::ffi::{OsStr, OsString};
use std::fs::File;
use std::io::{Error, ErrorKind, Read, Result as IoResult};
use std::path::Path;
use std::time::{Duration, SystemTime};

/// An in-flight owner without progress for this long no longer blocks a prune.
const INFLIGHT_PROTECTION: Duration = Duration::from_secs(SECONDS_PER_DAY_I64 as u64);

/// Limits and mode of [`prune_exact_cache`].
///
/// The default has no limit, and a prune without a limit is an error.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ExactCachePruneOptions {
    /// Retire entries committed at least this long ago.
    pub max_age: Option<Duration>,
    /// Retire entries, the oldest commit first, until the committed entries
    /// together have at most this many bytes.
    pub max_total_bytes: Option<u64>,
    /// How long the files of a retired entry stay on disk for callers that
    /// hold only their path. The default is one hour. With zero they are
    /// deleted at once. A cleanup during a later fetch keeps this time. A later
    /// prune goes by its own value.
    pub path_grace: Duration,
    /// Make the same selection and tests and change nothing.
    pub dry_run: bool,
}

impl Default for ExactCachePruneOptions {
    fn default() -> Self {
        Self {
            max_age: None,
            max_total_bytes: None,
            path_grace: DEFAULT_PATH_GRACE,
            dry_run: false,
        }
    }
}

/// What a prune did with one selected entry, or would do in a dry run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ExactCachePruneAction {
    /// No longer committed: new opens miss. The files stay for the path grace.
    Retired,
    /// The files are deleted.
    Removed,
    /// Another process holds the entry lock.
    SkippedLocked,
    /// A single-flight owner is fetching this product.
    SkippedInFlight,
    /// Another entry was committed after the selection.
    SkippedChanged,
    /// A filesystem operation failed; see [`ExactCachePruneItem::detail`].
    /// The commit of an entry with this action is unchanged.
    Failed,
}

/// Why a prune selected an entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ExactCachePruneReason {
    /// Older than [`ExactCachePruneOptions::max_age`].
    Age,
    /// Needed to get to [`ExactCachePruneOptions::max_total_bytes`].
    TotalSize,
    /// Not committed: replaced by a later commit, or left by a process that
    /// died during publication.
    Abandoned,
}

impl ExactCachePruneReason {
    const fn code(self) -> &'static str {
        match self {
            Self::Age => "age",
            Self::TotalSize => "total_size",
            Self::Abandoned => "abandoned",
        }
    }

    fn from_code(code: &str) -> Self {
        [Self::Age, Self::TotalSize]
            .into_iter()
            .find(|reason| reason.code() == code)
            .unwrap_or(Self::Abandoned)
    }
}

/// One selected entry.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ExactCachePruneItem {
    /// Entry directory relative to the cache root, with `/` separators.
    pub relative_path: String,
    /// Code of the distribution source.
    pub source: String,
    /// Bytes of the entry's files.
    pub bytes: u64,
    /// Time of the commit; `None` for an entry that is not committed.
    pub committed_at: Option<SystemTime>,
    /// Why the entry was selected. An entry retired by an earlier prune keeps
    /// the reason of that prune.
    pub reason: ExactCachePruneReason,
    /// What was done with it.
    pub action: ExactCachePruneAction,
    /// Text of the error of a failed operation. With
    /// [`ExactCachePruneAction::Retired`] the entry is not committed any more,
    /// but a later step failed; the next prune does it.
    pub detail: Option<String>,
}

/// A path below `products/v1` that a prune does not touch because it is not
/// part of the cache layout or cannot be read as such.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
#[non_exhaustive]
pub struct ExactCachePruneUntouched {
    /// Path relative to the cache root, with `/` separators.
    pub relative_path: String,
    /// Why it is left alone.
    pub detail: String,
}

/// Result of [`prune_exact_cache`]. In a dry run every number is what the same
/// prune would give.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ExactCachePruneReport {
    /// Whether nothing was changed.
    pub dry_run: bool,
    /// Committed entries found.
    pub entries_seen: u64,
    /// Bytes of the committed entries before the prune.
    pub bytes_before: u64,
    /// Bytes of the committed entries after the prune.
    pub bytes_after: u64,
    /// Bytes of the entries this prune retired, removed ones included.
    pub bytes_retired: u64,
    /// Bytes this prune deleted from disk.
    pub bytes_removed: u64,
    /// Bytes above [`ExactCachePruneOptions::max_total_bytes`] that remain
    /// because entries were skipped or failed.
    pub bytes_over_limit: u64,
    /// Bytes on disk after the prune in entries that are not committed. A later
    /// prune deletes them when their path grace is over.
    pub bytes_uncommitted: u64,
    /// The selected entries, in the order they were handled.
    pub items: Vec<ExactCachePruneItem>,
    /// Paths outside the layout, sorted.
    pub untouched: Vec<ExactCachePruneUntouched>,
}

/// Failure that ends a prune. A failure at one entry does not; it is an item
/// with [`ExactCachePruneAction::Failed`].
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ExactCachePruneError {
    /// Neither an age nor a size limit is given.
    #[error("exact-cache prune needs a maximum age or a maximum total size")]
    NoLimit,
    /// The exact cache has no cross-process lock on this platform.
    #[error("exact-cache prune is unsupported on this platform")]
    UnsupportedPlatform,
    /// The layout root cannot be read.
    #[error("exact-cache prune {operation} failed: {source}")]
    Io {
        /// Operation that failed.
        operation: &'static str,
        /// Underlying filesystem error.
        #[source]
        source: std::io::Error,
    },
}

/// Remove committed exact-cache entries by age and total size.
///
/// The prune covers `<cache_root>/products/v1/<source>/<family>/<key>/`, the
/// layout of the fetch functions. A cache at a path of another form is not
/// found. A missing root is an empty cache.
///
/// First every entry committed at least `max_age` ago is selected, then the
/// oldest commits until the total fits `max_total_bytes`. The age is that of
/// the commit record's file, so it is the order of commits and not of last use.
/// A commit time in the future counts as age zero.
///
/// An entry is removed in two steps. It is retired first: the commit record is
/// deleted and new opens miss, but the files stay, because a caller may hold
/// the path of an earlier hit. The first prune after `path_grace` deletes them,
/// so disk space is normally freed by the second call. The same call deletes
/// uncommitted entries that are older than `path_grace`.
///
/// An entry is skipped while another process holds its lock, and while a
/// single-flight owner that gave a sign of life in the last 24 hours is
/// fetching the same product. The prune never waits for a lock.
///
/// The cache root may be a symbolic link and is resolved once. No link below
/// it is followed: every removal goes through directories opened level by level
/// from the root, so a link that is put in the place of a directory during the
/// prune ends the work there.
///
/// No file is created to retire or remove an entry; only a missing lock file has
/// to be. A completely full file system can refuse the rename that retires an
/// entry. Then the item is [`ExactCachePruneAction::Failed`], and a prune with a
/// zero `path_grace`, which needs no rename, frees the space.
pub fn prune_exact_cache(
    cache_root: &Path,
    options: &ExactCachePruneOptions,
) -> Result<ExactCachePruneReport, ExactCachePruneError> {
    if options.max_age.is_none() && options.max_total_bytes.is_none() {
        return Err(ExactCachePruneError::NoLimit);
    }
    ensure_supported_platform().map_err(|_| ExactCachePruneError::UnsupportedPlatform)?;
    let mut prune = Prune {
        options,
        now: SystemTime::now(),
        report: ExactCachePruneReport {
            dry_run: options.dry_run,
            ..ExactCachePruneReport::default()
        },
    };
    let unreadable = |source| ExactCachePruneError::Io {
        operation: "read layout root",
        source,
    };
    let Some(root) = present(Base::open(cache_root)).map_err(unreadable)? else {
        return Ok(prune.report);
    };
    let mut keys = prune.scan(&root).map_err(unreadable)?;
    keys.sort_by(|a, b| a.path.cmp(&b.path));
    test_failpoint("after_prune_scan");
    prune.remove_uncommitted(&keys);
    prune.retire_selected(keys);
    prune.report.untouched.sort();
    prune.report.untouched.dedup();
    Ok(prune.report)
}

/// One `<source>/<family>/<key>` directory with a control directory.
struct KeyDirectory<'a> {
    place: Place<'a>,
    /// Relative to the cache root.
    path: String,
    source: DistributionSource,
    family: ProductType,
    committed: Option<Committed>,
}

#[derive(Clone)]
struct Committed {
    entry_id: String,
    at: SystemTime,
    bytes: u64,
}

/// Content of `current.json`.
enum Marker {
    Absent,
    Entry {
        entry_id: String,
        at: SystemTime,
    },
    /// Present, but not a commit record of this layout. Nothing in the control
    /// directory can be judged then.
    Foreign(String),
}

/// An entry directory that `current.json` does not name.
struct Uncommitted {
    entry_id: String,
    bytes: u64,
    expired: bool,
    reason: ExactCachePruneReason,
    /// Its files cannot be listed.
    error: Option<String>,
}

/// The files of one entry directory.
#[derive(Default)]
struct EntryFiles {
    /// Product, archive and provenance, in this order, as far as present.
    known: Vec<(OsString, u64)>,
    unknown: Vec<OsString>,
}

impl EntryFiles {
    fn bytes(&self) -> u64 {
        self.known.iter().map(|(_, bytes)| bytes).sum()
    }
}

/// The control directory of one key and its directory of entries.
struct Contents<'a> {
    control: Place<'a>,
    entries: Option<Place<'a>>,
}

/// Result of taking an entry lock without waiting.
enum Lock<'a> {
    Held(Contents<'a>, Option<HeldLock>),
    Skip(ExactCachePruneAction),
}

struct HeldLock(File);

impl Drop for HeldLock {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

struct Prune<'a> {
    options: &'a ExactCachePruneOptions,
    now: SystemTime,
    report: ExactCachePruneReport,
}

impl<'a> Contents<'a> {
    /// `None` without a control directory. A link in the place of one of the
    /// two directories is an error.
    fn of(key: &Place<'a>) -> IoResult<Option<Self>> {
        let Some(control) = key.child_if_present(EXACT_CACHE_CONTROL_DIRECTORY)? else {
            return Ok(None);
        };
        let entries = control.child_if_present(ENTRIES_DIRECTORY)?;
        Ok(Some(Self { control, entries }))
    }

    /// Metadata of what has the name of an entry.
    fn find_entry(&self, entry_id: &str) -> IoResult<Option<Found>> {
        match &self.entries {
            Some(entries) => entries.open()?.find(entry_id),
            None => Ok(None),
        }
    }

    /// Bytes of an entry; none if its directory is gone.
    fn entry_bytes(&self, entry_id: &str, family: ProductType) -> IoResult<u64> {
        let Some(entries) = &self.entries else {
            return Ok(0);
        };
        match entries.open()?.child_if_present(entry_id)? {
            Some(entry) => Ok(entry_files(&entry, family)?.bytes()),
            None => Ok(0),
        }
    }

    fn is_in_flight(&self, now: SystemTime) -> IoResult<bool> {
        let control = self.control.open()?;
        let Some(marker) = control.find(INFLIGHT_FILENAME)? else {
            return Ok(false);
        };
        let heartbeat = match InflightRecord::parse(&control.read(INFLIGHT_FILENAME)?) {
            Some(record) => match control.child_if_present(INFLIGHT_HEARTBEAT_DIRECTORY)? {
                Some(heartbeats) => heartbeats.find(format!("{}.heartbeat", record.owner_token))?,
                None => None,
            },
            None => None,
        };
        let progress = heartbeat.unwrap_or(marker).modified;
        Ok(file_age(now, progress) < INFLIGHT_PROTECTION)
    }

    fn marker(&self, source: DistributionSource) -> IoResult<Marker> {
        let control = self.control.open()?;
        match control.find(EXACT_CACHE_MARKER_FILENAME)? {
            None => return Ok(Marker::Absent),
            Some(found) if found.kind != Kind::File => {
                return Ok(Marker::Foreign(not_followed(&found).to_owned()))
            }
            Some(_) => {}
        }
        // Content and time come from one open file, so a commit in between
        // cannot combine the old entry with the new time.
        let Some(mut file) = present(control.open_file(EXACT_CACHE_MARKER_FILENAME))? else {
            return Ok(Marker::Absent);
        };
        let mut content = Vec::new();
        file.read_to_end(&mut content)?;
        let at = file.metadata()?.modified()?;
        let Ok(record) = serde_json::from_slice::<CommitRecord>(&content) else {
            return Ok(Marker::Foreign("not a commit record".to_owned()));
        };
        if record.schema_version != EXACT_CACHE_SCHEMA_VERSION
            || validate_entry_id(&record.entry).is_err()
            || record.distribution_source != source.code()
        {
            return Ok(Marker::Foreign(
                "not a commit record of this schema and source".to_owned(),
            ));
        }
        Ok(Marker::Entry {
            entry_id: record.entry,
            at,
        })
    }

    /// Entry directories that are not committed. `None` if the commit record
    /// cannot be judged.
    fn uncommitted(
        &self,
        key: &KeyDirectory<'_>,
        now: SystemTime,
        grace: Duration,
    ) -> IoResult<Option<Vec<Uncommitted>>> {
        let (current, committed_at) = match self.marker(key.source)? {
            Marker::Foreign(_) => return Ok(None),
            Marker::Absent => (None, None),
            Marker::Entry { entry_id, at } => (Some(entry_id), Some(at)),
        };
        let Some(entries) = &self.entries else {
            return Ok(Some(Vec::new()));
        };
        let records = retired::records(&self.control.open()?)?;
        // The latest retirement in this directory ended a commit, too.
        let last_retired = records.iter().map(|record| record.at.unwrap_or(now)).max();
        let entries = entries.open()?;
        let mut found = Vec::new();
        for name in entries.names()? {
            let Some(entry_id) = name.to_str().filter(|id| validate_entry_id(id).is_ok()) else {
                continue;
            };
            let Some(directory) = entries
                .find(entry_id)?
                .filter(|found| found.kind == Kind::Directory)
            else {
                continue;
            };
            if current.as_deref() == Some(entry_id) {
                continue;
            }
            let (files, error) = match entries
                .child(entry_id)
                .and_then(|entry| entry_files(&entry, key.family))
            {
                Ok(files) => (files, None),
                Err(error) => (EntryFiles::default(), Some(error.to_string())),
            };
            if files.known.is_empty() && !files.unknown.is_empty() {
                continue;
            }
            // Since when the entry is not current: its retirement, or for one
            // without a record the last event that can have replaced it.
            let record = records.iter().find(|record| record.entry_id == entry_id);
            let since = match record {
                Some(record) => record.at.unwrap_or(now),
                None => [Some(directory.modified), last_retired, committed_at]
                    .into_iter()
                    .flatten()
                    .max()
                    .unwrap_or(now),
            };
            found.push(Uncommitted {
                bytes: files.bytes(),
                expired: file_age(now, since) >= grace,
                entry_id: entry_id.to_owned(),
                reason: record.map_or(ExactCachePruneReason::Abandoned, |record| {
                    ExactCachePruneReason::from_code(&record.reason)
                }),
                error,
            });
        }
        Ok(Some(found))
    }

    /// Whether there is something for [`Self::tidy`].
    fn has_leftovers(&self) -> IoResult<bool> {
        Ok(self.control.open()?.names()?.iter().any(|name| {
            name.to_str().is_some_and(|name| {
                retired::is_record_name(name) || retired::unfinished_commit(name).is_some()
            })
        }))
    }

    /// Finish what a process that died left in the control directory.
    fn tidy(&self, source: DistributionSource) -> IoResult<()> {
        let current = match self.marker(source)? {
            Marker::Entry { entry_id, .. } => Some(entry_id),
            Marker::Absent => None,
            Marker::Foreign(_) => return Ok(()),
        };
        retired::tidy(&self.control, current.as_deref(), |id| {
            Ok(self.find_entry(id)?.is_some())
        })
    }

    /// Delete the known files of an entry that is not committed. The provenance
    /// goes last, since it tells the product's name after an interruption.
    /// The bytes that were freed are counted in every case.
    fn remove_entry(&self, entry_id: &str, family: ProductType, freed: &mut u64) -> IoResult<()> {
        if let Some(entries) = &self.entries {
            if let Some(entry) = entries.child_if_present(entry_id)? {
                let files = entry_files(&entry.open()?, family)?;
                for (name, bytes) in &files.known {
                    entry.remove_file(name)?;
                    *freed += bytes;
                    test_failpoint("after_prune_file_removal");
                }
                if files.unknown.is_empty() {
                    entries.remove_directory(entry_id)?;
                }
            }
            test_failpoint("after_prune_entry_removal");
            entries.open()?.sync()?;
        }
        retired::remove_record(&self.control, entry_id)?;
        test_failpoint("after_prune_record_removal");
        self.control.open()?.sync()
    }
}

impl<'a> KeyDirectory<'a> {
    /// Take the entry lock and check for a single-flight owner.
    fn lock(&self, now: SystemTime, dry_run: bool) -> IoResult<Lock<'a>> {
        let place = self.place.again()?;
        let directory = place.open()?;
        // Without a lock file nobody holds the lock, and a dry run does not
        // create one.
        let file = if dry_run {
            present(directory.open_file(LOCK_FILENAME))?
        } else {
            Some(directory.lock_file(LOCK_FILENAME, false)?)
        };
        if let Some(file) = &file {
            if let Err(error) = file.try_lock() {
                let error = Error::from(error);
                return if error.kind() == ErrorKind::WouldBlock {
                    Ok(Lock::Skip(ExactCachePruneAction::SkippedLocked))
                } else {
                    Err(error)
                };
            }
        }
        let held = file.map(HeldLock);
        let contents = Contents::of(&place)?
            .ok_or_else(|| Error::new(ErrorKind::NotFound, "the control directory is gone"))?;
        if contents.is_in_flight(now)? {
            return Ok(Lock::Skip(ExactCachePruneAction::SkippedInFlight));
        }
        Ok(Lock::Held(contents, held))
    }

    fn item(
        &self,
        entry_id: &str,
        bytes: u64,
        reason: ExactCachePruneReason,
        action: ExactCachePruneAction,
    ) -> ExactCachePruneItem {
        ExactCachePruneItem {
            relative_path: format!(
                "{}/{EXACT_CACHE_CONTROL_DIRECTORY}/{ENTRIES_DIRECTORY}/{entry_id}",
                self.path
            ),
            source: self.source.code().to_owned(),
            bytes,
            committed_at: None,
            reason,
            action,
            detail: None,
        }
    }
}

impl Prune<'_> {
    fn leave(&mut self, relative_path: String, detail: impl Into<String>) {
        self.report.untouched.push(ExactCachePruneUntouched {
            relative_path,
            detail: detail.into(),
        });
    }

    fn unreadable(&mut self, relative_path: String, error: &Error) {
        self.leave(relative_path, format!("cannot be read: {error}"));
    }

    /// Children of a layout directory; an unreadable one is left and reported.
    fn list(&mut self, place: &Place<'_>) -> Vec<OsString> {
        match place.open().and_then(|directory| directory.names()) {
            Ok(names) => names,
            Err(error) => {
                self.unreadable(place.relative_path(), &error);
                Vec::new()
            }
        }
    }

    /// A child that is a directory and not a link; anything else is reported.
    fn enter<'a>(&mut self, parent: &Place<'a>, name: impl AsRef<OsStr>) -> Option<Place<'a>> {
        let name = name.as_ref();
        let child = match parent.open().and_then(|directory| directory.find(name)) {
            Ok(None) => return None,
            Ok(Some(found)) if found.kind != Kind::Directory => {
                self.leave(parent.relative(name), not_followed(&found));
                return None;
            }
            Ok(Some(_)) => parent.child_if_present(name),
            Err(error) => Err(error),
        };
        child.unwrap_or_else(|error| {
            self.unreadable(parent.relative(name), &error);
            None
        })
    }

    fn scan<'a>(&mut self, root: &'a Base) -> IoResult<Vec<KeyDirectory<'a>>> {
        let mut layout = Place::base(root)?;
        for part in PRODUCT_CACHE_LAYOUT_ROOT.split('/') {
            // An error here ends the prune instead of looking like no cache.
            layout.open()?.find(part)?;
            match self.enter(&layout, part) {
                Some(next) => layout = next,
                None => return Ok(Vec::new()),
            }
        }
        let mut keys = Vec::new();
        for source_name in layout.open()?.names()? {
            let Some(source) = source_name.to_str().and_then(source_from_code) else {
                self.leave(layout.relative(&source_name), UNKNOWN);
                continue;
            };
            let Some(families) = self.enter(&layout, &source_name) else {
                continue;
            };
            for family_name in self.list(&families) {
                let Some(family) = family_name.to_str().and_then(ProductType::from_code) else {
                    self.leave(families.relative(&family_name), UNKNOWN);
                    continue;
                };
                let Some(names) = self.enter(&families, &family_name) else {
                    continue;
                };
                for name in self.list(&names) {
                    if !name.to_str().is_some_and(is_identity_key) {
                        self.leave(names.relative(&name), UNKNOWN);
                    } else if let Some(place) = self.enter(&names, &name) {
                        keys.extend(self.scan_key(KeyDirectory {
                            path: place.relative_path(),
                            place,
                            source,
                            family,
                            committed: None,
                        }));
                    }
                }
            }
        }
        Ok(keys)
    }

    fn scan_key<'a>(&mut self, mut key: KeyDirectory<'a>) -> Option<KeyDirectory<'a>> {
        for name in self.list(&key.place) {
            if !matches!(
                name.to_str(),
                Some(LOCK_FILENAME | EXACT_CACHE_CONTROL_DIRECTORY)
            ) {
                self.leave(key.place.relative(&name), UNKNOWN);
            }
        }
        let control = self.enter(&key.place, EXACT_CACHE_CONTROL_DIRECTORY)?;
        for name in self.list(&control) {
            if !name.to_str().is_some_and(is_control_name) {
                self.leave(control.relative(&name), UNKNOWN);
            }
        }
        let entries = self.enter(&control, ENTRIES_DIRECTORY);
        if let Some(entries) = &entries {
            for name in self.list(entries) {
                self.scan_entry(entries, &name, key.family);
            }
        } else if !matches!(
            control
                .open()
                .and_then(|found| found.find(ENTRIES_DIRECTORY)),
            Ok(None)
        ) {
            return None;
        }
        let contents = Contents { control, entries };
        match contents.marker(key.source) {
            Ok(Marker::Absent) => {}
            Ok(Marker::Entry { entry_id, at }) => {
                // A link in the place of a committed entry is in the report
                // already. Such an entry is not a candidate.
                match contents.find_entry(&entry_id) {
                    Ok(Some(found)) if found.kind != Kind::Directory => return Some(key),
                    _ => {}
                }
                // An unreadable entry is in the report already, too.
                let bytes = contents.entry_bytes(&entry_id, key.family).unwrap_or(0);
                self.report.entries_seen += 1;
                self.report.bytes_before += bytes;
                key.committed = Some(Committed {
                    entry_id,
                    at,
                    bytes,
                });
            }
            Ok(Marker::Foreign(detail)) => {
                self.leave(
                    contents.control.relative(EXACT_CACHE_MARKER_FILENAME),
                    detail,
                );
                return None;
            }
            Err(error) => {
                self.unreadable(
                    contents.control.relative(EXACT_CACHE_MARKER_FILENAME),
                    &error,
                );
                return None;
            }
        }
        Some(key)
    }

    /// Report what is not known in one child of the entries.
    fn scan_entry(&mut self, entries: &Place<'_>, name: &OsStr, family: ProductType) {
        if !name
            .to_str()
            .is_some_and(|id| validate_entry_id(id).is_ok())
        {
            self.leave(entries.relative(name), UNKNOWN);
            return;
        }
        let Some(entry) = self.enter(entries, name) else {
            return;
        };
        match entry.open().and_then(|entry| entry_files(&entry, family)) {
            Ok(files) => {
                for unknown in files.unknown {
                    self.leave(entry.relative(&unknown), UNKNOWN);
                }
            }
            Err(error) => self.unreadable(entry.relative_path(), &error),
        }
    }

    /// Delete uncommitted entries whose path grace is over.
    fn remove_uncommitted(&mut self, keys: &[KeyDirectory<'_>]) {
        for key in keys {
            let seen = Contents::of(&key.place).and_then(|contents| {
                let Some(contents) = contents else {
                    return Ok(None);
                };
                let leftovers = contents.has_leftovers()?;
                Ok(contents
                    .uncommitted(key, self.now, self.options.path_grace)?
                    .filter(|seen| leftovers || !seen.is_empty()))
            });
            let seen = match seen {
                Ok(Some(seen)) => seen,
                Ok(None) => continue,
                Err(error) => {
                    self.unreadable(key.path.clone(), &error);
                    continue;
                }
            };
            let (action, detail) = match key.lock(self.now, self.options.dry_run) {
                Ok(Lock::Held(contents, _held)) => {
                    // Judged again, since the entries can have changed before
                    // the lock was taken.
                    match contents.uncommitted(key, self.now, self.options.path_grace) {
                        Ok(entries) => {
                            self.remove_expired(key, &contents, entries.unwrap_or_default());
                            continue;
                        }
                        Err(error) => (ExactCachePruneAction::Failed, Some(error.to_string())),
                    }
                }
                Ok(Lock::Skip(action)) => (action, None),
                Err(error) => (ExactCachePruneAction::Failed, Some(error.to_string())),
            };
            for entry in seen {
                self.report.bytes_uncommitted += entry.bytes;
                if entry.expired {
                    let mut item = key.item(&entry.entry_id, entry.bytes, entry.reason, action);
                    item.detail.clone_from(&detail);
                    self.report.items.push(item);
                }
            }
        }
    }

    /// Delete the expired ones of the uncommitted entries under the held lock.
    fn remove_expired(
        &mut self,
        key: &KeyDirectory<'_>,
        contents: &Contents<'_>,
        entries: Vec<Uncommitted>,
    ) {
        for entry in entries {
            if !entry.expired {
                self.report.bytes_uncommitted += entry.bytes;
                continue;
            }
            let mut freed = 0;
            let result = match entry.error {
                Some(error) => Err(error),
                None if self.options.dry_run => {
                    freed = entry.bytes;
                    Ok(())
                }
                None => contents
                    .remove_entry(&entry.entry_id, key.family, &mut freed)
                    .map_err(|error| error.to_string()),
            };
            let mut item = key.item(
                &entry.entry_id,
                entry.bytes,
                entry.reason,
                ExactCachePruneAction::Removed,
            );
            if let Err(error) = result {
                item.action = ExactCachePruneAction::Failed;
                item.detail = Some(error);
            }
            self.report.bytes_removed += freed;
            self.report.bytes_uncommitted += entry.bytes.saturating_sub(freed);
            self.report.items.push(item);
        }
        if !self.options.dry_run {
            // Without effect on committed entries; the next prune tries again.
            let _ = contents.tidy(key.source);
        }
    }

    /// Retire committed entries by age, then by total size.
    fn retire_selected(&mut self, keys: Vec<KeyDirectory<'_>>) {
        let mut committed: Vec<(KeyDirectory<'_>, Committed)> = keys
            .into_iter()
            .filter_map(|key| key.committed.clone().map(|committed| (key, committed)))
            .collect();
        // Oldest first; the path makes the order of equal times defined.
        committed.sort_by(|(a, a_commit), (b, b_commit)| {
            (a_commit.at, &a.path).cmp(&(b_commit.at, &b.path))
        });
        let mut total = self.report.bytes_before;
        let mut rest = Vec::new();
        for (key, entry) in committed {
            let expired = self
                .options
                .max_age
                .is_some_and(|max_age| file_age(self.now, entry.at) >= max_age);
            if expired {
                self.retire_one(&key, &entry, ExactCachePruneReason::Age, &mut total);
            } else {
                rest.push((key, entry));
            }
        }
        if let Some(limit) = self.options.max_total_bytes {
            for (key, entry) in rest {
                if total <= limit {
                    break;
                }
                self.retire_one(&key, &entry, ExactCachePruneReason::TotalSize, &mut total);
            }
            self.report.bytes_over_limit = total.saturating_sub(limit);
        }
        self.report.bytes_after = total;
    }

    fn retire_one(
        &mut self,
        key: &KeyDirectory<'_>,
        entry: &Committed,
        reason: ExactCachePruneReason,
        total: &mut u64,
    ) {
        let mut item = key.item(
            &entry.entry_id,
            entry.bytes,
            reason,
            ExactCachePruneAction::Failed,
        );
        item.committed_at = Some(entry.at);
        if let Err(error) = self.retire_locked(key, entry, &mut item, total) {
            item.detail = Some(error.to_string());
        }
        self.report.items.push(item);
    }

    fn retire_locked(
        &mut self,
        key: &KeyDirectory<'_>,
        entry: &Committed,
        item: &mut ExactCachePruneItem,
        total: &mut u64,
    ) -> IoResult<()> {
        let (contents, _held) = match key.lock(self.now, self.options.dry_run)? {
            Lock::Held(contents, held) => (contents, held),
            Lock::Skip(action) => {
                item.action = action;
                return Ok(());
            }
        };
        let current = match contents.marker(key.source)? {
            Marker::Entry { entry_id, .. } => Some(entry_id),
            Marker::Absent | Marker::Foreign(_) => None,
        };
        if current.as_deref() != Some(entry.entry_id.as_str()) {
            item.action = ExactCachePruneAction::SkippedChanged;
            let bytes = match &current {
                Some(entry_id) => contents.entry_bytes(entry_id, key.family)?,
                None => 0,
            };
            *total = total.saturating_sub(entry.bytes).saturating_add(bytes);
            return Ok(());
        }
        if let Some(found) = contents.find_entry(&entry.entry_id)? {
            if found.kind != Kind::Directory {
                return Err(Error::other(not_followed(&found)));
            }
        }
        let grace = self.options.path_grace;
        let mut record = None;
        if !self.options.dry_run {
            if grace.is_zero() {
                // No record: nobody has to know when it was retired.
                contents.control.remove_file(EXACT_CACHE_MARKER_FILENAME)?;
            } else {
                record = Some(retired::retire(
                    &contents.control,
                    &entry.entry_id,
                    grace,
                    item.reason.code(),
                )?);
            }
            test_failpoint("after_prune_retire");
        }
        item.action = ExactCachePruneAction::Retired;
        *total = total.saturating_sub(entry.bytes);
        self.report.bytes_retired += entry.bytes;
        // From here on an error is a detail of an entry that is retired.
        let mut freed = 0;
        let result = if !grace.is_zero() {
            match &mut record {
                Some(record) => retired::set_time(&contents.control, record).and_then(|()| {
                    test_failpoint("after_prune_record");
                    contents.control.open()?.sync()
                }),
                None => Ok(()),
            }
        } else if self.options.dry_run {
            freed = entry.bytes;
            Ok(())
        } else {
            contents
                .control
                .open()
                .and_then(|control| control.sync())
                .and_then(|()| contents.remove_entry(&entry.entry_id, key.family, &mut freed))
        };
        self.report.bytes_removed += freed;
        self.report.bytes_uncommitted += entry.bytes.saturating_sub(freed);
        if grace.is_zero() && result.is_ok() {
            item.action = ExactCachePruneAction::Removed;
        }
        result
    }
}

const UNKNOWN: &str = "not part of the cache layout";

fn not_followed(found: &Found) -> &'static str {
    if found.kind == Kind::Link {
        LINK
    } else {
        UNKNOWN
    }
}

fn source_from_code(code: &str) -> Option<DistributionSource> {
    [
        DistributionSource::Direct,
        DistributionSource::NasaCddis,
        DistributionSource::LocalFile,
        DistributionSource::InMemory,
    ]
    .into_iter()
    .find(|source| source.code() == code)
}

/// `<publisher>-<solution>-<20 hexadecimal digits>`, the form of
/// [`ProductIdentity::key`](crate::data::ProductIdentity::key).
fn is_identity_key(name: &str) -> bool {
    let mut parts = name.split('-');
    let (Some(publisher), Some(solution), Some(digest), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return false;
    };
    let word = |part: &str| {
        !part.is_empty()
            && part
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
    };
    word(publisher)
        && word(solution)
        && digest.len() == 20
        && digest
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn is_control_name(name: &str) -> bool {
    matches!(
        name,
        EXACT_CACHE_MARKER_FILENAME
            | ENTRIES_DIRECTORY
            | INFLIGHT_FILENAME
            | INFLIGHT_HEARTBEAT_DIRECTORY
    ) || (name.starts_with(".in-flight.") && name.ends_with(".retired"))
        || retired::unfinished_commit(name).is_some()
        || retired::is_record_name(name)
}

/// Separate the product, archive and provenance files of one entry from
/// anything else in its directory.
///
/// The product's name is that before `.provenance.json` or `.archive`. A
/// publication that died after its first file leaves the product alone, which
/// is known by the extension of its family. If the name is not clear, every
/// file is unknown.
fn entry_files(directory: &Directory, family: ProductType) -> IoResult<EntryFiles> {
    let mut files = EntryFiles::default();
    let mut regular = Vec::new();
    for name in directory.names()? {
        let Some(found) = directory.find(&name)? else {
            continue;
        };
        match name.to_str() {
            Some(text) if found.kind == Kind::File && !text.starts_with('.') => {
                regular.push((text.to_owned(), found.bytes));
            }
            _ => files.unknown.push(name),
        }
    }
    let mut stems: Vec<&str> = regular
        .iter()
        .filter_map(|(name, _)| {
            name.strip_suffix(PROVENANCE_SUFFIX)
                .or_else(|| name.strip_suffix(ARCHIVE_SUFFIX))
        })
        .filter(|stem| !stem.is_empty())
        .collect();
    stems.sort_unstable();
    stems.dedup();
    let product = match stems[..] {
        [stem] => Some(stem.to_owned()),
        [] => match &regular[..] {
            [(name, _)] if has_family_extension(name, family) => Some(name.clone()),
            _ => None,
        },
        _ => None,
    };
    if let Some(product) = product {
        for suffix in ["", ARCHIVE_SUFFIX, PROVENANCE_SUFFIX] {
            let name = format!("{product}{suffix}");
            if let Some(index) = regular.iter().position(|(found, _)| *found == name) {
                let (name, bytes) = regular.remove(index);
                files.known.push((name.into(), bytes));
            }
        }
    }
    files
        .unknown
        .extend(regular.into_iter().map(|(name, _)| name.into()));
    Ok(files)
}

const ARCHIVE_SUFFIX: &str = ".archive";
const PROVENANCE_SUFFIX: &str = ".provenance.json";

/// Whether a name ends like an official filename of the family: `.SP3`,
/// `.EPH`, `.CLK`, `.INX`, `.RNX`, or the short RINEX and IONEX form with a
/// two-digit year and a letter.
fn has_family_extension(name: &str, family: ProductType) -> bool {
    let Some((stem, extension)) = name.rsplit_once('.') else {
        return false;
    };
    let extension = extension.to_ascii_lowercase();
    let short = |letters: &str| {
        let bytes = extension.as_bytes();
        bytes.len() == 3
            && bytes[..2].iter().all(u8::is_ascii_digit)
            && letters.as_bytes().contains(&bytes[2])
    };
    !stem.is_empty()
        && match family {
            ProductType::Sp3 => matches!(extension.as_str(), "sp3" | "eph"),
            ProductType::Clk => extension == "clk",
            ProductType::Ionex => extension == "inx" || short("i"),
            ProductType::Nav => extension == "rnx" || short("nglqpfhci"),
        }
}
