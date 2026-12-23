#![cfg(any(target_os = "linux", target_os = "macos"))]
//! Prune of the exact cache by age and size, with real processes.

mod exact_cache_support;

use exact_cache_support::*;
use sidereon_core::exact_cache::{
    prune_exact_cache, ExactCacheError, ExactCacheFlightStep, ExactCachePruneAction,
    ExactCachePruneError, ExactCachePruneOptions, ExactCachePruneReason, ExactCachePruneReport,
};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use ExactCachePruneAction::{Removed, Retired, SkippedChanged, SkippedInFlight, SkippedLocked};
use ExactCachePruneReason::{Abandoned, Age, TotalSize};

const HOUR: Duration = Duration::from_secs(3600);
const DAY_AGE: Duration = Duration::from_secs(24 * 3600);
const OLD_BYTES: u64 = 21 + 11 + 11;

#[test]
fn exact_cache_process() {
    let Some((mode, root)) = helper_mode() else {
        return;
    };
    match mode.as_str() {
        "lock" => {
            let guard = cache(&root, 1).lock(Duration::ZERO).expect("lock");
            hold(&root);
            drop(guard);
        }
        "owner" => {
            let owner = owner(drive(&cache(&root, 1)));
            hold(&root);
            owner.publish(NEW[0], NEW[1], NEW[2]).expect("publish");
        }
        "publish" => {
            commit(&root, 1, NEW);
        }
        "prune_all" => {
            prune(&root, |options| options.max_total_bytes = Some(0));
        }
        "prune_all_now" => {
            prune(&root, |options| {
                options.max_total_bytes = Some(0);
                options.path_grace = Duration::ZERO;
            });
        }
        "prune_changed" => {
            let report = prune(&root, |options| options.max_total_bytes = Some(1));
            assert_eq!(handled(&root, &report), [(1, TotalSize, SkippedChanged)]);
            let bytes = NEW.iter().map(|part| part.len() as u64).sum::<u64>();
            assert_eq!(report.bytes_after, bytes);
            assert_eq!(report.bytes_over_limit, bytes - 1);
        }
        // On a disk where no file can be created.
        "prune_full_disk" => {
            for day in 1..=2 {
                assert!(committed(&root, day));
            }
            let report = prune(&root, |options| options.max_total_bytes = Some(0));
            let (expected, freed) = match std::env::var("SIDEREON_TEST_EXACT_CACHE_NO_SPACE")
                .expect("mode")
                .as_str()
            {
                // The rename has no place either: the entries stay, and the
                // report says why.
                "names" => {
                    for item in &report.items {
                        assert_eq!(
                            item.detail.as_deref(),
                            Some(std::io::Error::from(std::io::ErrorKind::StorageFull))
                                .map(|error| error.to_string())
                                .as_deref()
                        );
                    }
                    assert_eq!(report.bytes_over_limit, 2 * OLD_BYTES);
                    (ExactCachePruneAction::Failed, 2 * OLD_BYTES)
                }
                _ => (Retired, 2 * OLD_BYTES),
            };
            assert_eq!(
                handled(&root, &report),
                [(1, TotalSize, expected), (2, TotalSize, expected)]
            );
            let report = prune(&root, |options| {
                options.max_total_bytes = Some(0);
                options.path_grace = Duration::ZERO;
            });
            assert_eq!(report.items.len(), 2);
            assert!(report.items.iter().all(|item| item.action == Removed));
            assert_eq!(report.bytes_removed, freed);
        }
        "read" => {
            let entry = cache(&root, 1).read().expect("complete entry or miss");
            assert!(entry.is_none());
        }
        // One of several processes that use the same two entries.
        "traffic" => {
            for turn in 0..40_u8 {
                let day = 1 + turn % 2;
                let cache = cache(&root, day);
                match drive(&cache) {
                    ExactCacheFlightStep::Hit(entry) => assert_eq!(entry.product, OLD[0]),
                    ExactCacheFlightStep::Owner(owner) => {
                        owner.publish(OLD[0], OLD[1], OLD[2]).expect("publish");
                    }
                    step => panic!("unexpected {step:?}"),
                }
                let report = prune(&root, |options| {
                    options.max_total_bytes = Some(OLD_BYTES);
                    options.path_grace = Duration::ZERO;
                });
                for item in &report.items {
                    assert_eq!(item.detail, None, "{item:?}");
                }
                if let Some(entry) = cache.read().expect("complete entry or miss") {
                    assert_eq!(entry.product, OLD[0]);
                }
            }
        }
        other => panic!("unknown mode {other}"),
    }
}

fn prune(root: &Path, set: impl FnOnce(&mut ExactCachePruneOptions)) -> ExactCachePruneReport {
    let mut options = ExactCachePruneOptions::default();
    set(&mut options);
    prune_exact_cache(root, &options).expect("prune")
}

/// Handled entries as (day, reason, action), in the order of the report.
fn handled(
    root: &Path,
    report: &ExactCachePruneReport,
) -> Vec<(u8, ExactCachePruneReason, ExactCachePruneAction)> {
    let days: BTreeMap<String, u8> = (1..=28).map(|day| (key_directory(day), day)).collect();
    report
        .items
        .iter()
        .map(|item| {
            assert!(!item.relative_path.starts_with('/'));
            assert!(root.exists());
            let key = item
                .relative_path
                .split_once("/.sidereon-cache-v3/entries/")
                .expect("entry path")
                .0;
            (days[key], item.reason, item.action)
        })
        .collect()
}

/// The retirement record of an entry directory.
fn record_of(entry: &Path) -> PathBuf {
    let id = entry.file_name().expect("id").to_str().expect("UTF-8");
    let control = entry.ancestors().nth(2).expect("control directory");
    let mut found = fs::read_dir(control)
        .expect("control directory")
        .map(|child| child.expect("child").path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with(".prun") && name.contains(id))
        });
    let record = found.next().expect("record");
    assert!(found.next().is_none());
    record
}

fn untouched(report: &ExactCachePruneReport) -> Vec<&str> {
    report
        .untouched
        .iter()
        .map(|path| path.relative_path.as_str())
        .collect()
}

#[test]
fn nothing_is_pruned_without_a_limit() {
    let root = TempDirectory::new("prune-no-limit");
    commit_aged(root.path(), 1, 1000 * DAY_AGE);
    let before = snapshot(root.path());
    assert!(matches!(
        prune_exact_cache(root.path(), &ExactCachePruneOptions::default()),
        Err(ExactCachePruneError::NoLimit)
    ));
    assert_eq!(snapshot(root.path()), before);
}

#[test]
fn missing_cache_is_empty() {
    let root = TempDirectory::new("prune-missing");
    for path in [root.path().to_path_buf(), root.path().join("absent")] {
        let report = prune(&path, |options| options.max_age = Some(Duration::ZERO));
        assert_eq!(report, ExactCachePruneReport::default());
    }
    assert!(snapshot(root.path()).is_empty());
}

#[test]
fn age_retires_first_and_a_later_prune_frees_the_space() {
    let root = TempDirectory::new("prune-age");
    let old = commit_aged(root.path(), 1, 31 * DAY_AGE);
    let fresh = commit_aged(root.path(), 2, 29 * DAY_AGE);
    let limit = |options: &mut ExactCachePruneOptions| options.max_age = Some(30 * DAY_AGE);
    let held = old.join(&identity(1).official_filename);

    let report = prune(root.path(), limit);
    assert_eq!(handled(root.path(), &report), [(1, Age, Retired)]);
    assert_eq!(report.entries_seen, 2);
    assert_eq!(report.bytes_before, 2 * OLD_BYTES);
    assert_eq!(report.bytes_after, OLD_BYTES);
    assert_eq!(report.bytes_retired, OLD_BYTES);
    assert_eq!(report.bytes_removed, 0);
    assert_eq!(report.bytes_uncommitted, OLD_BYTES);
    assert_eq!(report.items[0].source, "direct");
    assert_eq!(report.items[0].bytes, OLD_BYTES);
    assert!(report.items[0].committed_at.is_some());
    assert!(report.untouched.is_empty());
    assert!(!committed(root.path(), 1));
    assert!(committed(root.path(), 2));
    // The path of an earlier hit is good for the grace.
    assert_eq!(fs::read(&held).expect("held path"), OLD[0]);

    let report = prune(root.path(), limit);
    assert!(report.items.is_empty());
    assert_eq!(report.bytes_uncommitted, OLD_BYTES);
    assert_eq!(fs::read(&held).expect("held path"), OLD[0]);

    let record = record_of(&old);
    set_age(&record, HOUR);
    let report = prune(root.path(), limit);
    assert_eq!(handled(root.path(), &report), [(1, Age, Removed)]);
    assert_eq!(report.bytes_removed, OLD_BYTES);
    assert_eq!(report.bytes_retired, 0);
    assert_eq!(report.bytes_uncommitted, 0);
    assert!(!old.exists());
    assert!(!record.exists());
    assert!(fresh.exists());
    // The lock file stays, so all processes go on locking the same file.
    assert!(root
        .path()
        .join(key_directory(1))
        .join(".sidereon-cache.lock")
        .exists());
}

#[test]
fn size_retires_the_oldest_commits_until_the_total_fits() {
    let root = TempDirectory::new("prune-size");
    for (day, age) in [(1, 2), (2, 4), (3, 3), (4, 1)] {
        commit_aged(root.path(), day, age * DAY_AGE);
    }
    let report = prune(root.path(), |options| {
        options.max_total_bytes = Some(4 * OLD_BYTES);
    });
    assert!(report.items.is_empty());

    let report = prune(root.path(), |options| {
        options.max_total_bytes = Some(3 * OLD_BYTES - 1);
    });
    assert_eq!(
        handled(root.path(), &report),
        [(2, TotalSize, Retired), (3, TotalSize, Retired)]
    );
    assert_eq!(report.bytes_after, 2 * OLD_BYTES);
    assert_eq!(report.bytes_over_limit, 0);

    // Age is applied before size.
    let report = prune(root.path(), |options| {
        options.max_age = Some(2 * DAY_AGE);
        options.max_total_bytes = Some(0);
        options.path_grace = Duration::ZERO;
    });
    let mut items = handled(root.path(), &report);
    items[..2].sort_by_key(|(day, _, _)| *day);
    assert_eq!(
        items,
        [
            (2, TotalSize, Removed),
            (3, TotalSize, Removed),
            (1, Age, Removed),
            (4, TotalSize, Removed)
        ]
    );
}

#[test]
fn commit_time_in_the_future_counts_as_new() {
    let root = TempDirectory::new("prune-future");
    commit(root.path(), 1, OLD);
    File::open(control(root.path(), 1).join("current.json"))
        .expect("open")
        .set_modified(SystemTime::now() + 1000 * DAY_AGE)
        .expect("set time");
    let report = prune(root.path(), |options| {
        options.max_age = Some(Duration::from_secs(1));
    });
    assert!(report.items.is_empty());
    assert!(committed(root.path(), 1));
}

#[test]
fn locked_entry_is_skipped_and_younger_ones_make_the_room() {
    let root = TempDirectory::new("prune-locked");
    commit_aged(root.path(), 1, 3 * DAY_AGE);
    commit_aged(root.path(), 2, 2 * DAY_AGE);
    commit_aged(root.path(), 3, DAY_AGE);
    let holder = Helper::spawn("lock", root.path(), &[]);
    wait_for(&root.path().join("ready"));
    for dry_run in [true, false] {
        let report = prune(root.path(), |options| {
            options.max_total_bytes = Some(2 * OLD_BYTES);
            options.dry_run = dry_run;
        });
        assert_eq!(
            handled(root.path(), &report),
            [(1, TotalSize, SkippedLocked), (2, TotalSize, Retired)]
        );
    }
    let report = prune(root.path(), |options| options.max_total_bytes = Some(0));
    assert_eq!(report.bytes_over_limit, OLD_BYTES);
    assert_eq!(report.bytes_after, OLD_BYTES);
    assert!(committed(root.path(), 1));
    release(root.path());
    holder.finish();
}

#[test]
fn entry_with_a_fetch_in_progress_is_skipped() {
    let root = TempDirectory::new("prune-in-flight");
    // The replacement of a refused entry: committed and in flight at once,
    // next to an old entry that is not committed.
    let fetch = Helper::spawn("owner", root.path(), &[]);
    wait_for(&root.path().join("ready"));
    commit_aged(root.path(), 1, 9 * DAY_AGE);
    let abandoned = control(root.path(), 1).join("entries").join("a".repeat(32));
    fs::create_dir(&abandoned).expect("entry");
    set_age(&abandoned, 20 * DAY_AGE);
    let all = |options: &mut ExactCachePruneOptions| {
        options.max_age = Some(Duration::ZERO);
        options.path_grace = Duration::ZERO;
    };
    let expected = [(1, Abandoned, SkippedInFlight), (1, Age, SkippedInFlight)];
    assert_eq!(handled(root.path(), &prune(root.path(), all)), expected);

    // Without a heartbeat for less than a day it is still protected.
    fetch.kill();
    let marker = control(root.path(), 1).join("in-flight.json");
    let heartbeat = fs::read_dir(control(root.path(), 1).join("in-flight-heartbeats"))
        .expect("heartbeats")
        .next()
        .expect("heartbeat")
        .expect("heartbeat")
        .path();
    set_age(&marker, 9 * DAY_AGE);
    set_age(&heartbeat, 23 * HOUR);
    assert_eq!(handled(root.path(), &prune(root.path(), all)), expected);
    // Without a heartbeat file or with a damaged record the marker counts.
    fs::remove_file(&heartbeat).expect("remove");
    set_age(&marker, 23 * HOUR);
    assert_eq!(handled(root.path(), &prune(root.path(), all)), expected);
    fs::write(&marker, b"{").expect("damage");
    set_age(&marker, 23 * HOUR);
    assert_eq!(handled(root.path(), &prune(root.path(), all)), expected);

    set_age(&marker, 25 * HOUR);
    let report = prune(root.path(), all);
    assert_eq!(
        handled(root.path(), &report),
        [(1, Abandoned, Removed), (1, Age, Removed)]
    );
    assert!(marker.exists(), "takeover belongs to the waiters");
}

#[test]
fn entry_committed_after_the_selection_stays() {
    let root = TempDirectory::new("prune-changed");
    commit_aged(root.path(), 1, 9 * DAY_AGE);
    let paused = Helper::pause_at("prune_changed", root.path(), "after_prune_scan");
    let replacement = commit(root.path(), 1, NEW);
    fs::write(root.path().join("after_prune_scan.release"), b"").expect("release");
    paused.finish();
    let entry = cache(root.path(), 1).read().expect("read").expect("entry");
    assert_eq!(entry.entry_id, replacement);
}

#[test]
fn death_at_each_step_leaves_an_entry_or_a_miss_and_the_next_prune_finishes() {
    for (mode, failpoint, stays_committed, has_files) in [
        ("prune_all_now", "after_prune_scan", true, true),
        ("prune_all_now", "after_prune_retire", false, true),
        ("prune_all_now", "after_prune_file_removal", false, false),
        ("prune_all_now", "after_prune_entry_removal", false, false),
        ("prune_all_now", "after_prune_record_removal", false, false),
        ("prune_all", "after_prune_scan", true, true),
        ("prune_all", "after_prune_retire", false, true),
        ("prune_all", "after_prune_record", false, true),
    ] {
        let case = format!("{mode} {failpoint}");
        let root = TempDirectory::new("prune-death");
        let entry = commit_aged(root.path(), 1, DAY_AGE);
        let product = entry.join(&identity(1).official_filename);
        Helper::die_at(mode, root.path(), failpoint);
        assert_eq!(committed(root.path(), 1), stays_committed, "{case}");
        assert_eq!(product.exists(), has_files, "{case}");

        // A path from before a prune with a grace is good for that grace,
        // although the prune died and the entry is old.
        if mode == "prune_all" {
            for _ in 0..2 {
                let report = prune(root.path(), |options| options.max_age = Some(9 * DAY_AGE));
                assert!(report.items.is_empty(), "{case}: {report:?}");
                assert!(product.exists(), "{case}");
                assert_eq!(committed(root.path(), 1), stays_committed, "{case}");
            }
        }

        prune(root.path(), |options| {
            options.max_age = Some(Duration::ZERO);
            options.path_grace = Duration::ZERO;
        });
        assert_only_layout_left(root.path(), &case);
        assert!(!committed(root.path(), 1));
        commit(root.path(), 1, NEW);
        assert!(committed(root.path(), 1));
    }
}

fn assert_only_layout_left(root: &Path, case: &str) {
    let mut left: Vec<_> = snapshot(&root.join(key_directory(1)))
        .into_keys()
        .map(|path| path.file_name().expect("name").to_owned())
        .collect();
    left.sort();
    assert_eq!(
        left,
        [".sidereon-cache-v3", ".sidereon-cache.lock", "entries"],
        "{case}"
    );
}

#[test]
fn unfinished_commit_of_a_removed_publication_is_deleted() {
    // The prune dies after the directory of the dead publication is gone.
    let root = TempDirectory::new("prune-unfinished");
    Helper::die_at("publish", root.path(), "after_marker_write");
    Helper::die_at("prune_all_now", root.path(), "after_prune_entry_removal");
    let control = control(root.path(), 1);
    assert_eq!(
        fs::read_dir(control.join("entries"))
            .expect("entries")
            .count(),
        0
    );
    assert_eq!(fs::read_dir(&control).expect("control").count(), 2);
    let report = prune(root.path(), |options| options.max_age = Some(DAY_AGE));
    assert_eq!(report, ExactCachePruneReport::default());
    assert_only_layout_left(root.path(), "unfinished commit");
}

#[test]
fn dead_publications_are_removed_after_the_grace() {
    for failpoint in [
        "after_payload",
        "after_archive",
        "after_metadata",
        "after_entry_sync",
        "after_marker_write",
    ] {
        let root = TempDirectory::new("prune-dead-publication");
        Helper::die_at("publish", root.path(), failpoint);
        let entries = control(root.path(), 1).join("entries");
        let entry = fs::read_dir(&entries)
            .expect("entries")
            .next()
            .expect("entry")
            .expect("entry")
            .path();
        let limit = |options: &mut ExactCachePruneOptions| options.max_age = Some(DAY_AGE);
        let report = prune(root.path(), limit);
        assert!(report.items.is_empty(), "{failpoint}");
        assert!(report.bytes_uncommitted > 0, "{failpoint}");
        assert!(entry.exists());

        set_age(&entry, HOUR);
        let report = prune(root.path(), limit);
        assert_eq!(
            handled(root.path(), &report),
            [(1, Abandoned, Removed)],
            "{failpoint}"
        );
        assert!(report.untouched.is_empty(), "{failpoint}");
        assert!(!entry.exists());
        assert_eq!(
            fs::read_dir(control(root.path(), 1))
                .expect("control")
                .count(),
            1,
            "{failpoint}"
        );
    }
}

#[test]
fn replaced_entry_is_protected_from_the_time_of_its_replacement() {
    let root = TempDirectory::new("prune-replaced");
    let replaced = commit_aged(root.path(), 1, 9 * DAY_AGE);
    // Without the cleanup of the fetch the replaced entry is still there.
    commit(root.path(), 1, NEW);
    let limit = |options: &mut ExactCachePruneOptions| options.max_age = Some(DAY_AGE);
    assert!(prune(root.path(), limit).items.is_empty());
    assert!(replaced.exists());

    // Also when the replacement was retired.
    prune(root.path(), |options| options.max_total_bytes = Some(0));
    assert!(prune(root.path(), limit).items.is_empty());
    assert!(replaced.exists());
}

#[test]
fn replaced_entry_keeps_its_grace_after_a_prune_that_died() {
    for failpoint in [
        "after_prune_scan",
        "after_prune_retire",
        "after_prune_record",
    ] {
        let root = TempDirectory::new("prune-replaced-death");
        let first = commit_aged(root.path(), 1, 9 * DAY_AGE);
        Helper::die_at("prune_all", root.path(), failpoint);
        // Two hours later; a reader that still has a hit takes the path now.
        // A time that is already set is not older than the retirement.
        let served = committed(root.path(), 1);
        assert_eq!(served, failpoint == "after_prune_scan");
        commit(root.path(), 1, NEW);
        for _ in 0..2 {
            prune(root.path(), |options| options.max_total_bytes = Some(0));
            assert!(
                first.join(&identity(1).official_filename).exists(),
                "{failpoint}"
            );
        }
        assert!(!committed(root.path(), 1));
    }
}

#[test]
fn cleanup_keeps_the_grace_of_the_prune() {
    let root = TempDirectory::new("prune-long-grace");
    let entry = commit_aged(root.path(), 1, 9 * DAY_AGE);
    prune(root.path(), |options| {
        options.max_total_bytes = Some(0);
        options.path_grace = DAY_AGE;
    });
    let cache = cache(root.path(), 1);
    let clean = || {
        let guard = cache.lock(Duration::from_secs(60)).expect("lock");
        cache.cleanup_abandoned(&guard).expect("cleanup");
    };
    set_age(&record_of(&entry), 23 * HOUR);
    clean();
    assert!(entry.join(&identity(1).official_filename).exists());
    set_age(&record_of(&entry), 24 * HOUR);
    clean();
    assert!(!entry.exists());

    // A retirement without its time counts as just made; the cleanup sets it.
    let entry = commit_aged(root.path(), 1, 9 * DAY_AGE);
    Helper::die_at("prune_all", root.path(), "after_prune_retire");
    clean();
    assert!(entry.exists());
    set_age(&record_of(&entry), HOUR);
    clean();
    assert!(!entry.exists());
}

#[test]
fn full_disk_does_not_keep_a_prune_from_freeing_space() {
    for mode in ["files", "names"] {
        let root = TempDirectory::new("prune-full-disk");
        commit_aged(root.path(), 1, 2 * DAY_AGE);
        commit_aged(root.path(), 2, DAY_AGE);
        Helper::spawn(
            "prune_full_disk",
            root.path(),
            &[("SIDEREON_TEST_EXACT_CACHE_NO_SPACE", mode)],
        )
        .finish();
        assert_only_layout_left(root.path(), mode);
    }
}

#[test]
fn link_put_in_place_during_a_prune_moves_no_removal_outside() {
    for mode in ["prune_all_now", "prune_all"] {
        for failpoint in ["after_prune_scan", "after_prune_file_removal"] {
            if mode == "prune_all" && failpoint == "after_prune_file_removal" {
                continue;
            }
            for committed_entry in [true, false] {
                for level in 0..8 {
                    let case = format!("{mode} {failpoint} {committed_entry} {level}");
                    let root = TempDirectory::new("prune-swap");
                    let outside = TempDirectory::new("prune-swap-target");
                    let entry = commit_aged(root.path(), 1, 9 * DAY_AGE);
                    if !committed_entry {
                        fs::remove_file(control(root.path(), 1).join("current.json"))
                            .expect("remove");
                    }
                    let levels = levels(&entry, root.path());
                    assert_eq!(levels.len(), 8);
                    let paused = Helper::pause_at(mode, root.path(), failpoint);
                    move_out(&levels[level], &outside.path().join("target"));
                    let before = snapshot(outside.path());
                    fs::write(root.path().join(failpoint).with_extension("release"), b"")
                        .expect("release");
                    paused.finish();
                    assert_eq!(snapshot(outside.path()), before, "{case}");
                }
            }
        }
    }
}

#[test]
fn another_directory_put_in_place_during_a_prune_is_not_emptied() {
    let root = TempDirectory::new("prune-swap-directory");
    let entry = commit_aged(root.path(), 1, 9 * DAY_AGE);
    let paused = Helper::pause_at("prune_all_now", root.path(), "after_prune_file_removal");
    fs::rename(&entry, root.path().join("moved")).expect("move");
    fs::create_dir(&entry).expect("directory");
    let archive = format!("{}.archive", identity(1).official_filename);
    fs::write(entry.join(&archive), b"other").expect("file");
    fs::write(root.path().join("after_prune_file_removal.release"), b"").expect("release");
    paused.finish();
    assert!(entry.join(&archive).exists());
    assert!(root.path().join("moved").join(&archive).exists());
}

#[test]
fn committed_entry_that_is_a_link_is_left_alone() {
    for grace in [Duration::ZERO, HOUR] {
        let root = TempDirectory::new("prune-linked-entry");
        let outside = TempDirectory::new("prune-linked-entry-target");
        let entry = commit_aged(root.path(), 1, 9 * DAY_AGE);
        commit_aged(root.path(), 2, 8 * DAY_AGE);
        move_out(&entry, &outside.path().join("target"));
        let before = snapshot(outside.path());
        let relative = entry.strip_prefix(root.path()).expect("below root");
        let mut reports = Vec::new();
        for dry_run in [true, false] {
            let mut report = prune(root.path(), |options| {
                options.max_age = Some(Duration::ZERO);
                options.path_grace = grace;
                options.dry_run = dry_run;
            });
            report.dry_run = false;
            assert_eq!(untouched(&report), [relative.to_str().expect("UTF-8")]);
            assert_eq!(
                report.untouched[0].detail,
                "symbolic links are not followed"
            );
            reports.push(report);
        }
        assert_eq!(reports[0], reports[1]);
        assert_eq!(reports[0].items.len(), 1);
        assert_eq!(reports[0].entries_seen, 1);
        assert_eq!(snapshot(outside.path()), before);
        assert!(entry.is_symlink());
        assert!(committed(root.path(), 1));
    }
}

#[test]
fn cache_root_may_be_a_link() {
    let root = TempDirectory::new("prune-root-link");
    let real = root.path().join("real");
    let link = root.path().join("link");
    fs::create_dir(&real).expect("directory");
    symlink(&real, &link).expect("link");
    commit(&link, 1, OLD);
    let report = prune(&link, |options| {
        options.max_total_bytes = Some(0);
        options.path_grace = Duration::ZERO;
    });
    assert_eq!(handled(&link, &report), [(1, TotalSize, Removed)]);
    assert!(report.untouched.is_empty());
    assert_only_layout_left(&real, "link");
}

#[test]
fn reader_gets_a_clean_miss_when_its_entry_is_removed() {
    let root = TempDirectory::new("prune-reader");
    commit(root.path(), 1, OLD);
    let barrier = root.path().join("reader");
    let reader = Helper::spawn(
        "read",
        root.path(),
        &[(
            "SIDEREON_TEST_EXACT_CACHE_READ_BARRIER",
            barrier.to_str().expect("UTF-8 path"),
        )],
    );
    // The reader has the commit record and none of the files.
    wait_for(&barrier.with_extension("ready"));
    let report = prune(root.path(), |options| {
        options.max_total_bytes = Some(0);
        options.path_grace = Duration::ZERO;
    });
    assert_eq!(handled(root.path(), &report), [(1, TotalSize, Removed)]);
    fs::write(barrier.with_extension("release"), b"").expect("release");
    reader.finish();
}

#[test]
fn cleanup_of_a_new_fetch_keeps_a_recently_retired_entry() {
    let root = TempDirectory::new("prune-cleanup");
    let retired = commit_aged(root.path(), 1, DAY_AGE);
    prune(root.path(), |options| options.max_total_bytes = Some(0));
    let record = record_of(&retired);

    commit(root.path(), 1, NEW);
    let cache = cache(root.path(), 1);
    let clean = || {
        let guard = cache.lock(Duration::from_secs(60)).expect("lock");
        cache.cleanup_abandoned(&guard).expect("cleanup");
    };
    clean();
    assert!(retired.exists());
    set_age(&record, HOUR);
    clean();
    assert!(!retired.exists());
    assert!(!record.exists());
    assert!(committed(root.path(), 1));
}

#[test]
fn dry_run_reports_the_real_prune_and_changes_nothing() {
    let build = |label: &str| {
        let root = TempDirectory::new(label);
        for (day, age) in [(1, 9), (2, 8), (3, 7), (4, 2), (5, 1)] {
            commit_aged(root.path(), day, age * DAY_AGE);
        }
        // An expired and a young entry that are not committed.
        for (name, age) in [("a", 5 * HOUR), ("b", Duration::ZERO)] {
            let entry = control(root.path(), 6)
                .join("entries")
                .join(name.repeat(32));
            fs::create_dir_all(&entry).expect("entry");
            fs::write(entry.join("X.SP3"), b"part").expect("part");
            set_age(&entry, age);
        }
        // A copied cache has no lock files.
        fs::remove_file(
            root.path()
                .join(key_directory(2))
                .join(".sidereon-cache.lock"),
        )
        .expect("remove");
        fs::write(root.path().join("products/v1/notes.txt"), b"mine").expect("note");
        root
    };
    for grace in [Duration::ZERO, HOUR] {
        let root = build("prune-dry");
        let run = |dry_run| {
            let mut report = prune(root.path(), |options| {
                options.max_age = Some(8 * DAY_AGE);
                options.max_total_bytes = Some(OLD_BYTES);
                options.path_grace = grace;
                options.dry_run = dry_run;
            });
            assert_eq!(report.dry_run, dry_run);
            report.dry_run = false;
            report
        };
        let before = snapshot(root.path());
        let dry = run(true);
        assert_eq!(snapshot(root.path()), before);
        let real = run(false);
        assert_eq!(dry, real);
        let days: Vec<u8> = handled(root.path(), &real)
            .iter()
            .map(|(day, _, _)| *day)
            .collect();
        if grace.is_zero() {
            assert_eq!(days, [6, 6, 1, 2, 3, 4]);
        } else {
            assert_eq!(days, [6, 1, 2, 3, 4]);
        }
        assert_eq!(untouched(&real), ["products/v1/notes.txt"]);
    }
}

#[test]
fn symbolic_links_are_not_followed_at_any_level() {
    let all = |options: &mut ExactCachePruneOptions| {
        options.max_age = Some(Duration::ZERO);
        options.path_grace = Duration::ZERO;
    };
    let key = key_directory(1);
    let levels = [
        "products".to_owned(),
        "products/v1".to_owned(),
        "products/v1/direct".to_owned(),
        "products/v1/direct/sp3".to_owned(),
        key.clone(),
        format!("{key}/.sidereon-cache-v3"),
        format!("{key}/.sidereon-cache-v3/entries"),
        format!("{key}/.sidereon-cache-v3/current.json"),
    ];
    for level in levels {
        let root = TempDirectory::new("prune-link");
        let outside = TempDirectory::new("prune-link-target");
        commit(root.path(), 1, OLD);
        let target = outside.path().join("target");
        fs::rename(root.path().join(&level), &target).expect("move");
        symlink(&target, root.path().join(&level)).expect("link");
        let before = snapshot(outside.path());
        let report = prune(root.path(), all);
        assert!(report.items.is_empty(), "{level}");
        assert_eq!(untouched(&report), [level.as_str()]);
        assert_eq!(snapshot(outside.path()), before, "{level}");
        assert!(committed(root.path(), 1), "{level}");
    }

    // A linked entry directory and a linked file inside an entry. The lock is
    // no regular file: the entry cannot be judged.
    let root = TempDirectory::new("prune-link-entry");
    let outside = TempDirectory::new("prune-link-entry-target");
    fs::write(outside.path().join("file"), b"kept").expect("file");
    commit(root.path(), 1, OLD);
    let entries = control(root.path(), 1).join("entries");
    symlink(outside.path(), entries.join("c".repeat(32))).expect("link");
    let partial = entries.join("d".repeat(32));
    fs::create_dir(&partial).expect("entry");
    symlink(outside.path().join("file"), partial.join("X.SP3")).expect("link");
    let before = snapshot(outside.path());
    let report = prune(root.path(), all);
    assert_eq!(handled(root.path(), &report), [(1, Age, Removed)]);
    assert_eq!(report.untouched.len(), 2);
    assert_eq!(snapshot(outside.path()), before);
    assert!(partial.join("X.SP3").is_symlink());

    commit(root.path(), 2, OLD);
    let lock = root
        .path()
        .join(key_directory(2))
        .join(".sidereon-cache.lock");
    fs::remove_file(&lock).expect("remove");
    symlink(outside.path().join("file"), &lock).expect("link");
    let report = prune(root.path(), all);
    assert_eq!(
        handled(root.path(), &report),
        [(2, Age, ExactCachePruneAction::Failed)]
    );
    assert!(report.items[0].detail.is_some());
    assert_eq!(snapshot(outside.path()), before);
    assert!(committed(root.path(), 2));
}

#[test]
fn unknown_files_stay_and_are_reported() {
    let root = TempDirectory::new("prune-unknown");
    let entry = commit_aged(root.path(), 1, DAY_AGE);
    let key = root.path().join(key_directory(1));
    let control = control(root.path(), 1);
    let product = identity(1).official_filename;
    let mut unknown = vec![
        root.path().join("products/v1/readme"),
        root.path().join("products/v1/direct/other"),
        root.path().join("products/v1/direct/sp3/other"),
        // Files of the layout before the commit record.
        key.join(&product),
        key.join(format!("{product}.archive")),
        control.join("notes"),
        control.join("entries").join("notes"),
        entry.join("notes.txt"),
        entry.join(".hidden"),
    ];
    // Outside the layout root: neither touched nor listed.
    let outside = [
        root.path().join("flat.SP3"),
        root.path().join("products/other"),
    ];
    for path in unknown.iter().chain(&outside) {
        fs::write(path, b"unknown").expect("unknown file");
    }
    // An entry whose files name two products, and one with a single file that
    // is no product of this family.
    for (id, names) in [
        ("e", &["A.SP3.archive", "B.SP3.archive"][..]),
        ("f", &["x.txt"]),
    ] {
        let directory = control.join("entries").join(id.repeat(32));
        fs::create_dir(&directory).expect("entry");
        for name in names {
            unknown.push(directory.join(name));
            fs::write(directory.join(name), b"unknown").expect("unknown file");
        }
    }
    unknown.sort();
    let expected: Vec<_> = unknown
        .iter()
        .map(|path| path.strip_prefix(root.path()).expect("below root"))
        .collect();
    let all = |options: &mut ExactCachePruneOptions| {
        options.max_age = Some(Duration::ZERO);
        options.path_grace = Duration::ZERO;
    };
    // The second run finds only what stays.
    for items in [1, 0] {
        let report = prune(root.path(), all);
        assert_eq!(report.items.len(), items);
        let mut found: Vec<_> = untouched(&report).into_iter().map(Path::new).collect();
        found.sort();
        assert_eq!(found, expected);
        for path in unknown.iter().chain(&outside) {
            assert_eq!(fs::read(path).expect("kept"), b"unknown");
        }
        assert!(!entry.join(&product).exists());
    }
}

#[test]
fn directory_with_a_foreign_commit_record_is_left_alone() {
    let all = |options: &mut ExactCachePruneOptions| {
        options.max_age = Some(Duration::ZERO);
        options.path_grace = Duration::ZERO;
    };
    let root = TempDirectory::new("prune-foreign");
    commit(root.path(), 1, OLD);
    commit(root.path(), 1, NEW);
    let marker = control(root.path(), 1).join("current.json");
    let good = fs::read_to_string(&marker).expect("marker");
    for bad in [
        "{".to_owned(),
        good.replace("\"schema_version\":3", "\"schema_version\":4"),
        good.replace("\"direct\"", "\"nasa_cddis\""),
        good.replace("{\"schema_version\"", "{\"later\":1,\"schema_version\""),
    ] {
        assert_ne!(bad, good);
        fs::write(&marker, bad).expect("marker");
        let before = snapshot(root.path());
        let report = prune(root.path(), all);
        assert!(report.items.is_empty());
        assert_eq!(report.untouched.len(), 1);
        assert_eq!(snapshot(root.path()), before);
    }
    fs::write(&marker, good).expect("marker");
    assert_eq!(prune(root.path(), all).items.len(), 2);
}

#[test]
fn prune_does_not_wait_for_a_lock_in_its_own_process() {
    let root = TempDirectory::new("prune-own-lock");
    commit(root.path(), 1, OLD);
    let cache = cache(root.path(), 1);
    let guard = cache.lock(Duration::from_secs(60)).expect("lock");
    let report = prune(root.path(), |options| options.max_total_bytes = Some(0));
    assert_eq!(
        handled(root.path(), &report),
        [(1, TotalSize, SkippedLocked)]
    );
    drop(guard);
    // And it releases every lock it took.
    prune(root.path(), |options| options.max_total_bytes = Some(0));
    assert!(!matches!(
        cache.lock(Duration::ZERO),
        Err(ExactCacheError::LockTimeout)
    ));
}

#[test]
fn fetches_reads_and_prunes_of_several_processes_do_not_fail() {
    let root = TempDirectory::new("prune-traffic");
    let helpers: Vec<_> = (0..4)
        .map(|_| Helper::spawn("traffic", root.path(), &[]))
        .collect();
    helpers.into_iter().for_each(Helper::finish);
    let report = prune(root.path(), |options| options.max_total_bytes = Some(0));
    assert_eq!(report.bytes_uncommitted, report.bytes_retired);
    assert_eq!(report.bytes_after, 0);
    assert!(report.untouched.is_empty());
}
