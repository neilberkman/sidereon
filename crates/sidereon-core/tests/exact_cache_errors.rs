#![cfg(any(target_os = "linux", target_os = "macos"))]
//! Operation and kind of the errors for folders that a call cannot use. A
//! caller can match both, so they stay as they were in 4.7.0.

mod exact_cache_support;

use exact_cache_support::*;
use sidereon_core::exact_cache::{ExactCacheError, ExactCacheOpen};
use std::fs;
use std::io::ErrorKind::{self, AlreadyExists, IsADirectory, NotADirectory, PermissionDenied};
use std::os::unix::fs::{symlink, PermissionsExt};
use std::path::Path;
use std::time::Duration;
use Call::{Claim, Publish};

#[derive(Debug, Clone, Copy)]
enum Call {
    /// `open_single_flight` without a commit.
    Claim,
    /// `publish` under the plain lock.
    Publish,
}

#[derive(Debug, Clone, Copy)]
enum State {
    /// Permissions of a directory below the key directory.
    Mode(&'static str, u32),
    File(&'static str),
    Directory(&'static str),
    DanglingLink(&'static str),
}

const CONTROL: &str = ".sidereon-cache-v3";
const ENTRIES: &str = ".sidereon-cache-v3/entries";
const HEARTBEATS: &str = ".sidereon-cache-v3/in-flight-heartbeats";
const IN_FLIGHT: &str = ".sidereon-cache-v3/in-flight.json";

/// State of the folder, call, and operation and kind of its error.
const CASES: [(State, Call, &str, ErrorKind); 19] = [
    (
        State::Mode(CONTROL, 0o555),
        Claim,
        "create in-flight marker",
        PermissionDenied,
    ),
    (
        State::Mode(CONTROL, 0o555),
        Publish,
        "create immutable file",
        PermissionDenied,
    ),
    (
        State::Mode(HEARTBEATS, 0o555),
        Claim,
        "create immutable file",
        PermissionDenied,
    ),
    (State::File(ENTRIES), Publish, "create entry", NotADirectory),
    (
        State::File(HEARTBEATS),
        Claim,
        "create immutable file",
        NotADirectory,
    ),
    (
        State::Directory(IN_FLIGHT),
        Claim,
        "read in-flight marker",
        IsADirectory,
    ),
    (
        State::DanglingLink(CONTROL),
        Claim,
        "create directory",
        AlreadyExists,
    ),
    (
        State::DanglingLink(CONTROL),
        Publish,
        "create directory",
        AlreadyExists,
    ),
    (
        State::DanglingLink(ENTRIES),
        Publish,
        "create directory",
        AlreadyExists,
    ),
    (
        State::DanglingLink(HEARTBEATS),
        Claim,
        "create directory",
        AlreadyExists,
    ),
    (
        State::Mode(CONTROL, 0o311),
        Claim,
        "sync directory",
        PermissionDenied,
    ),
    (
        State::Mode(CONTROL, 0o311),
        Publish,
        "sync directory",
        PermissionDenied,
    ),
    // States beside these, where the same steps are taken.
    (
        State::Mode(ENTRIES, 0o555),
        Publish,
        "create entry",
        PermissionDenied,
    ),
    (
        State::Mode(ENTRIES, 0o311),
        Publish,
        "sync directory",
        PermissionDenied,
    ),
    (
        State::Mode(HEARTBEATS, 0o311),
        Claim,
        "sync directory",
        PermissionDenied,
    ),
    (
        State::Mode(ENTRIES, 0),
        Publish,
        "create entry",
        PermissionDenied,
    ),
    (
        State::Mode(HEARTBEATS, 0),
        Claim,
        "create immutable file",
        PermissionDenied,
    ),
    (
        State::Mode("", 0o311),
        Publish,
        "sync directory",
        PermissionDenied,
    ),
    (State::Mode("", 0), Publish, "open lock", PermissionDenied),
];

fn set_mode(path: &Path, mode: u32) {
    fs::set_permissions(path, fs::Permissions::from_mode(mode)).expect("permissions");
}

/// Remove whatever has the name.
fn clear(path: &Path) {
    if path.is_dir() {
        fs::remove_dir_all(path).expect("remove directory");
    }
}

#[test]
fn errors_name_the_same_operation_and_kind_as_before() {
    let probe = TempDirectory::new("errors-probe");
    set_mode(probe.path(), 0o311);
    // The superuser is not stopped by permissions.
    let superuser = fs::read_dir(probe.path()).is_ok();
    set_mode(probe.path(), 0o755);

    for (state, call, operation, kind) in CASES {
        if superuser && matches!(state, State::Mode(..)) {
            continue;
        }
        let case = format!("{state:?} {call:?}");
        let root = TempDirectory::new("errors");
        let cache = cache(root.path(), 1);
        let key = root.path().join(key_directory(1));
        commit(root.path(), 1, OLD);
        fs::create_dir(key.join(HEARTBEATS)).expect("directory");
        fs::remove_file(key.join(CONTROL).join("current.json")).expect("remove");
        let mut restore = None;
        match state {
            State::Mode(name, mode) => {
                let path = key.join(name);
                set_mode(&path, mode);
                restore = Some(path);
            }
            State::File(name) => {
                clear(&key.join(name));
                fs::write(key.join(name), b"").expect("file");
            }
            State::Directory(name) => fs::create_dir(key.join(name)).expect("directory"),
            State::DanglingLink(name) => {
                clear(&key.join(name));
                symlink(root.path().join("nothing"), key.join(name)).expect("link");
            }
        }
        let error = match call {
            Claim => match cache.open_single_flight(options()) {
                Err(error) => error,
                Ok(ExactCacheOpen::Hit(_)) => panic!("{case}: hit"),
                Ok(ExactCacheOpen::Owner(_)) => panic!("{case}: owner"),
            },
            Publish => cache
                .lock(Duration::from_secs(60))
                .and_then(|guard| cache.publish(&guard, NEW[0], NEW[1], NEW[2]))
                .expect_err(&case),
        };
        if let Some(path) = restore {
            set_mode(&path, 0o755);
        }
        match error {
            ExactCacheError::Io {
                operation: found,
                source,
            } => {
                assert_eq!((found, source.kind()), (operation, kind), "{case}");
                assert!(source.raw_os_error().is_some(), "{case}");
            }
            other => panic!("{case}: {other:?}"),
        }
        // Only the last synchronization failed; the commit is complete.
        let complete = matches!((state, call), (State::Mode(CONTROL, 0o311), Publish));
        if !matches!(state, State::DanglingLink(CONTROL)) {
            assert_eq!(committed(root.path(), 1), complete, "{case}");
        }
    }
}
