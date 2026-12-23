#![cfg(any(target_os = "linux", target_os = "macos"))]
//! Removal and publication when a directory of the cache is a symbolic link,
//! or becomes one while a process works in it.

mod exact_cache_support;

use exact_cache_support::*;
use sidereon_core::exact_cache::{
    prune_exact_cache, ExactCacheFlightStep, ExactCachePruneOptions, ExactCacheTestClock,
};
use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::time::Duration;

const DAY_AGE: Duration = Duration::from_secs(24 * 3600);

#[test]
fn exact_cache_process() {
    let Some((mode, root)) = helper_mode() else {
        return;
    };
    match mode.as_str() {
        "cleanup" => {
            let cache = cache(&root, 1);
            let guard = cache.lock(Duration::ZERO).expect("lock");
            cache.cleanup_abandoned(&guard).expect("cleanup");
        }
        "publish" => {
            owner(drive(&cache(&root, 1)))
                .publish(NEW[0], NEW[1], NEW[2])
                .expect("publish");
        }
        "publish-plain" => {
            commit(&root, 1, NEW);
        }
        other => panic!("unknown mode {other}"),
    }
}

#[test]
fn cleanup_removes_nothing_through_a_link() {
    let clean = |root: &Path| {
        let cache = cache(root, 1);
        let guard = cache.lock(Duration::from_secs(60)).expect("lock");
        cache.cleanup_abandoned(&guard).expect("cleanup");
    };
    // The control directory and its entries lead outside from the start.
    for level in [1, 2] {
        let root = TempDirectory::new("cleanup-link");
        let outside = TempDirectory::new("cleanup-link-target");
        let entry = commit_aged(root.path(), 1, DAY_AGE);
        commit(root.path(), 1, NEW);
        move_out(
            &levels(&entry, root.path())[level],
            &outside.path().join("target"),
        );
        let before = snapshot(outside.path());
        clean(root.path());
        assert_eq!(snapshot(outside.path()), before, "{level}");
    }
    // A linked entry that is not committed: the link goes, its target stays.
    let root = TempDirectory::new("cleanup-linked-entry");
    let outside = TempDirectory::new("cleanup-linked-entry-target");
    let entry = commit_aged(root.path(), 1, DAY_AGE);
    commit(root.path(), 1, NEW);
    move_out(&entry, &outside.path().join("target"));
    let before = snapshot(outside.path());
    clean(root.path());
    assert_eq!(snapshot(outside.path()), before);
    assert!(!entry.is_symlink());

    // A link takes the place of a level while the entry is being removed.
    for level in 0..8 {
        let root = TempDirectory::new("cleanup-swap");
        let outside = TempDirectory::new("cleanup-swap-target");
        let entry = commit_aged(root.path(), 1, DAY_AGE);
        commit(root.path(), 1, NEW);
        let paused = Helper::pause_at("cleanup", root.path(), "after_tree_file_removal");
        assert_eq!(fs::read_dir(&entry).expect("entry").count(), 2);
        move_out(
            &levels(&entry, root.path())[level],
            &outside.path().join("target"),
        );
        let before = snapshot(outside.path());
        fs::write(root.path().join("after_tree_file_removal.release"), b"").expect("release");
        paused.finish();
        assert_eq!(snapshot(outside.path()), before, "{level}");
    }
}

/// Files of others in a target; no operation may change them.
fn put_foreign_files(target: &Path) -> Vec<PathBuf> {
    let directory = target.join("other");
    fs::create_dir(&directory).expect("directory");
    let files = vec![target.join("notes.txt"), directory.join("data")];
    for file in &files {
        fs::write(file, b"other").expect("file");
    }
    files
}

fn children(directory: &Path) -> usize {
    fs::read_dir(directory).expect("directory").count()
}

#[test]
fn publication_and_single_flight_work_through_linked_directories() {
    for linked in [
        &[""][..],
        &["entries"],
        &["in-flight-heartbeats"],
        &["entries", "in-flight-heartbeats", ""],
    ] {
        let root = TempDirectory::new("linked");
        let outside = TempDirectory::new("linked-target");
        let cache = cache(root.path(), 1);
        let control = control(root.path(), 1);
        let marker = control.join("in-flight.json");
        let heartbeats = control.join("in-flight-heartbeats");
        for directory in ["entries", "in-flight-heartbeats"] {
            fs::create_dir_all(control.join(directory)).expect("directory");
        }
        let mut foreign = Vec::new();
        for (index, name) in linked.iter().enumerate() {
            let target = outside.path().join(format!("target{index}"));
            let directory = control.join(name);
            let directory = directory.components().as_path();
            move_out(directory, &target);
            foreign.extend(put_foreign_files(&target));
        }
        let foreign_heartbeats = children(&heartbeats);

        // Publication under the plain lock.
        let first = commit(root.path(), 1, OLD);
        let entry = cache.read().expect("read").expect("entry");
        assert_eq!(
            (entry.product.as_slice(), &entry.entry_id),
            (OLD[0], &first)
        );
        assert!(matches!(drive(&cache), ExactCacheFlightStep::Hit(_)));

        // Claim and publication of an owner.
        fs::remove_file(control.join("current.json")).expect("remove");
        let owned = owner(drive(&cache));
        assert!(marker.exists());
        assert_eq!(children(&heartbeats), foreign_heartbeats + 1);
        owned.publish(NEW[0], NEW[1], NEW[2]).expect("publish");
        assert!(!marker.exists());
        assert_eq!(children(&heartbeats), foreign_heartbeats);
        let entry = cache.read().expect("read").expect("entry");
        assert_eq!(entry.product, NEW[0]);

        // Release of an owner that gives up.
        fs::remove_file(control.join("current.json")).expect("remove");
        drop(owner(drive(&cache)));
        assert!(!marker.exists());
        assert_eq!(children(&heartbeats), foreign_heartbeats);

        // Takeover from an owner that died.
        Helper::die_at("publish", root.path(), "after_inflight_sync");
        let dead = fs::read(&marker).expect("marker of the dead owner");
        let clock = ExactCacheTestClock::new();
        let mut flight = begin(&cache, &clock);
        assert!(matches!(
            flight.poll().expect("poll"),
            ExactCacheFlightStep::Wait(_)
        ));
        clock.advance(options().liveness_timeout);
        let successor = owner(flight.poll().expect("poll"));
        assert_ne!(fs::read(&marker).expect("marker"), dead);
        successor.publish(NEW[0], NEW[1], NEW[2]).expect("publish");
        assert!(!marker.exists());
        assert_eq!(children(&heartbeats), foreign_heartbeats);

        // The removal of old entries goes on refusing the links.
        let before = snapshot(outside.path());
        if linked != ["in-flight-heartbeats"] {
            let entries = children(&control.join("entries"));
            let guard = cache.lock(Duration::from_secs(60)).expect("lock");
            cache.cleanup_abandoned(&guard).expect("cleanup");
            assert_eq!(children(&control.join("entries")), entries);
        }
        let mut options = ExactCachePruneOptions::default();
        options.max_total_bytes = Some(0);
        options.path_grace = Duration::ZERO;
        prune_exact_cache(root.path(), &options).expect("prune");
        assert_eq!(snapshot(outside.path()), before, "{linked:?}");
        for file in foreign {
            assert_eq!(fs::read(file).expect("file of others"), b"other");
        }
        for name in linked {
            assert!(control.join(name).components().as_path().is_symlink());
        }
    }
}

#[test]
fn publication_stays_in_the_directory_that_the_link_led_to() {
    for name in ["", "entries"] {
        let root = TempDirectory::new("linked-swap");
        let outside = TempDirectory::new("linked-swap-target");
        let control = control(root.path(), 1);
        commit(root.path(), 1, OLD);
        let link = control.join(name).components().as_path().to_path_buf();
        let first = outside.path().join("first");
        let second = outside.path().join("second");
        move_out(&link, &first);
        fs::create_dir(&second).expect("directory");
        put_foreign_files(&second);
        let before = snapshot(&second);
        let paused = Helper::pause_at("publish-plain", root.path(), "after_payload");
        fs::remove_file(&link).expect("remove link");
        symlink(&second, &link).expect("link");
        fs::write(root.path().join("after_payload.release"), b"").expect("release");
        paused.finish();
        assert_eq!(snapshot(&second), before, "{name}");
        fs::remove_file(&link).expect("remove link");
        symlink(&first, &link).expect("link");
        let entry = cache(root.path(), 1).read().expect("read").expect("entry");
        assert_eq!(entry.product, NEW[0], "{name}");
    }
}

#[test]
fn failed_publication_through_a_link_removes_its_own_files_only() {
    let root = TempDirectory::new("linked-failure");
    let outside = TempDirectory::new("linked-failure-target");
    let control = control(root.path(), 1);
    // No commit record can be renamed to the name of a directory.
    fs::create_dir_all(control.join("current.json")).expect("directory");
    fs::create_dir(control.join("entries")).expect("directory");
    let target = outside.path().join("target");
    move_out(&control, &target);
    put_foreign_files(&target);
    put_foreign_files(&target.join("entries"));
    let names = |found: BTreeMap<PathBuf, _>| found.into_keys().collect::<Vec<_>>();
    let before = names(snapshot(outside.path()));
    let cache = cache(root.path(), 1);
    let guard = cache.lock(Duration::from_secs(60)).expect("lock");
    assert!(cache.publish(&guard, NEW[0], NEW[1], NEW[2]).is_err());
    assert_eq!(names(snapshot(outside.path())), before);
}

#[test]
fn publication_after_the_cache_was_deleted_makes_it_again() {
    let root = TempDirectory::new("publish-deleted");
    let cache = cache(root.path(), 1);
    let guard = cache.lock(Duration::from_secs(60)).expect("lock");
    fs::remove_dir_all(root.path().join("products")).expect("delete");
    cache
        .publish(&guard, NEW[0], NEW[1], NEW[2])
        .expect("publish");
    assert!(committed(root.path(), 1));
}
