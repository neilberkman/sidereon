//! Helpers of the exact-cache process tests.
#![allow(dead_code)]

use sidereon_core::data::{
    product, AnalysisCenter, DistributionSource, ProductDate, ProductIdentity, ProductType,
};
use sidereon_core::exact_cache::{
    ExactCacheFlight, ExactCacheFlightRequest, ExactCacheFlightStep, ExactCacheOwner,
    ExactCacheSingleFlightOptions, ExactCacheTestClock, ExactProductCache,
};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

pub const OLD: [&[u8]; 3] = [b"old validated product", b"old archive", b"{\"n\":\"old\"}"];
pub const NEW: [&[u8]; 3] = [b"new product", b"new archive", b"{\"n\":\"new\"}"];

/// Limit of every wait on another process. It ends a broken test and never
/// decides a result.
const HARNESS_LIMIT: Duration = Duration::from_secs(60);

pub fn identity(day: u8) -> ProductIdentity {
    product(
        AnalysisCenter::CodUlt,
        ProductType::Sp3,
        ProductDate::new(2026, 7, day).expect("date"),
        Some("05M"),
        Some("0000"),
    )
    .expect("product")
    .identity()
    .expect("identity")
}

/// Directory of one identity below the cache root, relative.
pub fn key_directory(day: u8) -> String {
    format!(
        "products/v1/direct/sp3/{}",
        identity(day).key().expect("key")
    )
}

pub fn cache(root: &Path, day: u8) -> ExactProductCache {
    let identity = identity(day);
    let stable = root
        .join(key_directory(day))
        .join(&identity.official_filename);
    ExactProductCache::new(stable, identity, DistributionSource::Direct).expect("cache")
}

pub fn control(root: &Path, day: u8) -> PathBuf {
    root.join(key_directory(day)).join(".sidereon-cache-v3")
}

/// Commit three byte objects under the plain lock and return the entry id.
pub fn commit(root: &Path, day: u8, bytes: [&[u8]; 3]) -> String {
    let cache = cache(root, day);
    let guard = cache.lock(HARNESS_LIMIT).expect("lock");
    cache
        .publish(&guard, bytes[0], bytes[1], bytes[2])
        .expect("publish")
        .entry_id
}

pub struct TempDirectory(pub PathBuf);

impl TempDirectory {
    pub fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let directory = std::env::temp_dir().join(format!(
            "sidereon-exact-cache-{label}-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&directory).expect("create temporary directory");
        Self(directory)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirectory {
    fn drop(&mut self) {
        if !thread::panicking() {
            fs::remove_dir_all(&self.0).expect("remove temporary directory");
        }
    }
}

pub fn wait_until(what: &str, mut condition: impl FnMut() -> bool) {
    let deadline = Instant::now() + HARNESS_LIMIT;
    while !condition() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        thread::sleep(Duration::from_millis(2));
    }
}

pub fn wait_for(path: &Path) {
    wait_until(&path.display().to_string(), || path.exists());
}

pub fn count_download(root: &Path) {
    let mut counter = OpenOptions::new()
        .create(true)
        .append(true)
        .open(root.join("downloads"))
        .expect("download counter");
    counter.write_all(b"download\n").expect("count download");
}

pub fn downloads(root: &Path) -> usize {
    fs::read_to_string(root.join("downloads")).map_or(0, |text| text.lines().count())
}

/// A helper process of the calling test binary, killed when dropped.
pub struct Helper(pub Child);

impl Helper {
    /// Run `mode` of the test `exact_cache_process` in a new process.
    pub fn spawn(mode: &str, root: &Path, environment: &[(&str, &str)]) -> Self {
        let mut command = Command::new(std::env::current_exe().expect("test executable"));
        command
            .args(["--exact", "exact_cache_process", "--nocapture"])
            .env("SIDEREON_EXACT_CACHE_MODE", mode)
            .env("SIDEREON_EXACT_CACHE_ROOT", root)
            .stdout(Stdio::null())
            // The message of a failed helper belongs to the test's output.
            .stderr(Stdio::inherit());
        for (name, value) in environment {
            command.env(name, value);
        }
        Self(command.spawn().expect("spawn helper process"))
    }

    /// Run `mode` until the failpoint ends the process.
    pub fn die_at(mode: &str, root: &Path, failpoint: &str) {
        let mut helper = Self::spawn(
            mode,
            root,
            &[("SIDEREON_TEST_EXACT_CACHE_FAILPOINT", failpoint)],
        );
        assert_eq!(
            helper.0.wait().expect("helper status").code(),
            Some(86),
            "{failpoint} was not reached"
        );
    }

    /// Run `mode` until it pauses at the failpoint.
    pub fn pause_at(mode: &str, root: &Path, failpoint: &str) -> Self {
        let barrier = root.join(failpoint);
        let helper = Self::spawn(
            mode,
            root,
            &[
                ("SIDEREON_TEST_EXACT_CACHE_PAUSE_FAILPOINT", failpoint),
                (
                    "SIDEREON_TEST_EXACT_CACHE_FAILPOINT_BARRIER",
                    barrier.to_str().expect("UTF-8 path"),
                ),
            ],
        );
        wait_for(&barrier.with_extension("ready"));
        helper
    }

    pub fn kill(mut self) {
        self.0.kill().expect("kill helper process");
        assert!(!self.0.wait().expect("helper status").success());
    }

    pub fn finish(mut self) {
        assert!(self.0.wait().expect("helper status").success());
    }
}

impl Drop for Helper {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// The mode and root of a helper process; `None` in the test run itself.
pub fn helper_mode() -> Option<(String, PathBuf)> {
    let mode = std::env::var("SIDEREON_EXACT_CACHE_MODE").ok()?;
    let root = std::env::var_os("SIDEREON_EXACT_CACHE_ROOT").expect("cache root");
    Some((mode, PathBuf::from(root)))
}

/// Tell the test that this process is `ready`, then wait for `release`.
pub fn hold(root: &Path) {
    fs::write(root.join("ready"), b"").expect("ready");
    wait_for(&root.join("release"));
}

pub fn release(root: &Path) {
    fs::write(root.join("release"), b"").expect("release");
}

pub fn options() -> ExactCacheSingleFlightOptions {
    let mut options = ExactCacheSingleFlightOptions::default();
    options.poll_interval = Duration::from_millis(5);
    options
}

pub fn begin(cache: &ExactProductCache, clock: &ExactCacheTestClock) -> ExactCacheFlight {
    cache
        .begin_single_flight_with_test_clock(options(), ExactCacheFlightRequest::default(), clock)
        .expect("begin")
}

pub fn owner(step: ExactCacheFlightStep) -> ExactCacheOwner {
    match step {
        ExactCacheFlightStep::Owner(owner) => owner,
        other => panic!("not the owner: {other:?}"),
    }
}

/// Poll with real sleeps until there is a hit or this caller is the owner.
pub fn drive(cache: &ExactProductCache) -> ExactCacheFlightStep {
    let mut flight = cache
        .begin_single_flight(options(), ExactCacheFlightRequest::default())
        .expect("begin");
    loop {
        match flight.poll().expect("poll") {
            ExactCacheFlightStep::Wait(delay) => thread::sleep(delay),
            step => return step,
        }
    }
}

pub fn set_age(path: &Path, age: Duration) {
    File::open(path)
        .expect("open")
        .set_modified(SystemTime::now() - age)
        .expect("set time");
}

pub fn commit_aged(root: &Path, day: u8, age: Duration) -> PathBuf {
    let id = commit(root, day, OLD);
    set_age(&control(root, day).join("current.json"), age);
    let entry = control(root, day).join("entries").join(id);
    set_age(&entry, age);
    entry
}

pub fn committed(root: &Path, day: u8) -> bool {
    cache(root, day).read().expect("read").is_some()
}

/// Every path below `root` with its kind, content and modification time.
pub fn snapshot(root: &Path) -> BTreeMap<PathBuf, (String, SystemTime)> {
    let mut found = BTreeMap::new();
    let mut open = vec![root.to_path_buf()];
    while let Some(directory) = open.pop() {
        for child in fs::read_dir(&directory).expect("directory") {
            let path = child.expect("child").path();
            let metadata = fs::symlink_metadata(&path).expect("metadata");
            let content = if metadata.is_dir() {
                open.push(path.clone());
                "directory".to_owned()
            } else if metadata.is_symlink() {
                format!("link {:?}", fs::read_link(&path).expect("link"))
            } else {
                format!("file {:?}", fs::read(&path).expect("file"))
            };
            found.insert(path, (content, metadata.modified().expect("time")));
        }
    }
    found
}

/// Every directory of the layout that can be replaced by a link.
pub fn levels(entry: &Path, root: &Path) -> Vec<PathBuf> {
    entry
        .ancestors()
        .take_while(|path| *path != root)
        .map(Path::to_path_buf)
        .collect()
}

/// Move a directory out of the cache and put a link in its place.
pub fn move_out(directory: &Path, target: &Path) {
    fs::rename(directory, target).expect("move");
    symlink(target, directory).expect("link");
}
