#![cfg(any(target_os = "linux", target_os = "macos"))]
//! Single-flight by polling, with real processes and a test clock.

mod exact_cache_support;

use exact_cache_support::*;
use sidereon_core::exact_cache::{
    CommittedExactCacheEntry, ExactCacheError, ExactCacheFlight, ExactCacheFlightRequest,
    ExactCacheFlightStep, ExactCacheSingleFlightOptions, ExactCacheTestClock, ExactProductCache,
};
use std::fs;
use std::path::Path;
use std::thread;
use std::time::Duration;

const DAY: u8 = 16;

#[test]
fn exact_cache_process() {
    let Some((mode, root)) = helper_mode() else {
        return;
    };
    let cache = cache(&root, DAY);
    match mode.as_str() {
        // One caller of a fetch: download only as the owner.
        "fetch" => {
            wait_for(&root.join("start"));
            let product = match drive(&cache) {
                ExactCacheFlightStep::Hit(entry) => entry.product,
                ExactCacheFlightStep::Owner(owner) => {
                    count_download(&root);
                    owner
                        .publish(NEW[0], NEW[1], NEW[2])
                        .expect("publish")
                        .product
                }
                step => panic!("unexpected {step:?}"),
            };
            assert_eq!(product, NEW[0]);
        }
        // An owner in the middle of its download, without a heartbeat for the
        // time of the test. It publishes after the release.
        "silent_owner" => {
            let mut options = options();
            options.heartbeat_interval = Duration::from_secs(3600);
            options.liveness_timeout = Duration::from_secs(7200);
            let owner = owner(
                cache
                    .begin_single_flight(options, ExactCacheFlightRequest::default())
                    .expect("begin")
                    .poll()
                    .expect("poll"),
            );
            hold(&root);
            assert!(matches!(
                owner.publish(OLD[0], OLD[1], OLD[2]),
                Err(ExactCacheError::SingleFlightOwnershipLost)
            ));
            let entry = cache.read().expect("read").expect("entry of the successor");
            assert_eq!(entry.product, NEW[0]);
        }
        "publish" => {
            owner(drive(&cache))
                .publish(NEW[0], NEW[1], NEW[2])
                .expect("publish");
        }
        // A caller of the plain lock that keeps it for a whole download.
        "lock" => {
            let guard = cache.lock(Duration::ZERO).expect("lock");
            hold(&root);
            drop(guard);
        }
        "abandon" => {
            let owner = owner(drive(&cache));
            hold(&root);
            drop(owner);
        }
        other => panic!("unknown mode {other}"),
    }
}

/// Interfaces keep a flight between polls and can move it to another thread.
const _: () = {
    const fn movable<T: Send + Sync>() {}
    movable::<ExactCacheFlight>();
};

fn in_flight(root: &Path) -> bool {
    control(root, DAY).join("in-flight.json").exists()
}

fn hit(step: ExactCacheFlightStep) -> CommittedExactCacheEntry {
    match step {
        ExactCacheFlightStep::Hit(entry) => entry,
        other => panic!("not a hit: {other:?}"),
    }
}

fn request(
    cache: &ExactProductCache,
    clock: &ExactCacheTestClock,
    replace_entry: Option<&str>,
    replace_unreadable: bool,
) -> Result<ExactCacheFlightStep, ExactCacheError> {
    let mut request = ExactCacheFlightRequest::default();
    request.replace_entry = replace_entry.map(str::to_owned);
    request.replace_unreadable = replace_unreadable;
    cache
        .begin_single_flight_with_test_clock(options(), request, clock)?
        .poll()
}

#[test]
fn concurrent_processes_make_one_download() {
    let root = TempDirectory::new("flight-one-download");
    let callers: Vec<_> = (0..4)
        .map(|_| Helper::spawn("fetch", root.path(), &[]))
        .collect();
    fs::write(root.path().join("start"), b"").expect("start");
    callers.into_iter().for_each(Helper::finish);
    assert_eq!(downloads(root.path()), 1);
    assert!(!in_flight(root.path()));
}

#[test]
fn killed_owner_is_replaced_after_the_liveness_timeout() {
    let root = TempDirectory::new("flight-killed-owner");
    let owner_process = Helper::spawn("silent_owner", root.path(), &[]);
    wait_for(&root.path().join("ready"));
    owner_process.kill();

    let clock = ExactCacheTestClock::new();
    let mut flight = begin(&cache(root.path(), DAY), &clock);
    assert!(matches!(flight.poll(), Ok(ExactCacheFlightStep::Wait(_))));
    clock.advance(Duration::from_secs(30) - Duration::from_nanos(1));
    match flight.poll().expect("poll") {
        ExactCacheFlightStep::Wait(delay) => assert_eq!(delay, Duration::from_nanos(1)),
        step => panic!("replaced too early: {step:?}"),
    }
    clock.advance(Duration::from_nanos(1));
    owner(flight.poll().expect("poll"))
        .publish(NEW[0], NEW[1], NEW[2])
        .expect("publish");
    assert!(!in_flight(root.path()));
}

#[test]
fn replaced_owner_cannot_publish_and_finds_the_commit_of_its_successor() {
    let root = TempDirectory::new("flight-fenced");
    let slow = Helper::spawn("silent_owner", root.path(), &[]);
    wait_for(&root.path().join("ready"));

    let clock = ExactCacheTestClock::new();
    let mut flight = begin(&cache(root.path(), DAY), &clock);
    assert!(matches!(flight.poll(), Ok(ExactCacheFlightStep::Wait(_))));
    clock.advance(Duration::from_secs(30));
    owner(flight.poll().expect("poll"))
        .publish(NEW[0], NEW[1], NEW[2])
        .expect("publish");
    release(root.path());
    slow.finish();
}

#[test]
fn owner_killed_after_the_commit_leaves_a_hit() {
    for failpoint in [
        "after_marker_rename",
        "after_commit_sync",
        "after_inflight_retire",
    ] {
        let root = TempDirectory::new("flight-commit-kill");
        Helper::die_at("publish", root.path(), failpoint);
        let cache = cache(root.path(), DAY);
        let clock = ExactCacheTestClock::new();
        let entry = hit(begin(&cache, &clock).poll().expect("poll"));
        assert_eq!(entry.product, NEW[0]);
    }
}

#[test]
fn heartbeat_goes_on_while_the_owner_waits_for_the_publication_lock() {
    let root = TempDirectory::new("flight-publish-lock");
    let cache = cache(root.path(), DAY);
    let mut owner_options = ExactCacheSingleFlightOptions::default();
    owner_options.heartbeat_interval = Duration::from_millis(2);
    let owner = owner(
        cache
            .begin_single_flight(owner_options, ExactCacheFlightRequest::default())
            .expect("begin")
            .poll()
            .expect("poll"),
    );
    let holder = Helper::spawn("lock", root.path(), &[]);
    wait_for(&root.path().join("ready"));

    let heartbeats = control(root.path(), DAY).join("in-flight-heartbeats");
    let beats = || {
        fs::read_dir(&heartbeats)
            .expect("heartbeats")
            .map(|file| file.expect("file").metadata().expect("metadata").len())
            .sum::<u64>()
    };
    let publisher = thread::spawn(move || owner.publish(NEW[0], NEW[1], NEW[2]));
    let clock = ExactCacheTestClock::new();
    let mut waiter = begin(&cache, &clock);
    // 40 times 29 s on the waiter's clock: the lock is held far longer than
    // the liveness timeout, and each step sees progress.
    for _ in 0..40 {
        let before = beats();
        wait_until("a heartbeat", || beats() > before);
        assert!(matches!(waiter.poll(), Ok(ExactCacheFlightStep::Wait(_))));
        clock.advance(Duration::from_secs(29));
    }
    assert!(!publisher.is_finished());
    release(root.path());
    holder.finish();
    publisher.join().expect("publisher").expect("publish");
    assert_eq!(hit(waiter.poll().expect("poll")).product, NEW[0]);
}

#[test]
fn owner_that_loses_its_marker_stops_waiting_for_the_lock() {
    let root = TempDirectory::new("flight-lost-in-wait");
    let cache = cache(root.path(), DAY);
    let mut options = ExactCacheSingleFlightOptions::default();
    options.heartbeat_interval = Duration::from_millis(2);
    options.wait_timeout = Duration::from_secs(60);
    let owner = owner(
        cache
            .begin_single_flight(options, ExactCacheFlightRequest::default())
            .expect("begin")
            .poll()
            .expect("poll"),
    );
    let _guard = cache.lock(Duration::from_secs(60)).expect("lock");
    fs::remove_file(control(root.path(), DAY).join("in-flight.json")).expect("remove marker");
    assert!(matches!(
        owner.publish(NEW[0], NEW[1], NEW[2]),
        Err(ExactCacheError::SingleFlightOwnershipLost)
    ));
}

#[test]
fn dropped_owner_waits_for_a_short_transition_to_release_its_marker() {
    let root = TempDirectory::new("flight-release");
    let cache = cache(root.path(), DAY);
    let barrier = root.path().join("retry");
    let helper = Helper::spawn(
        "abandon",
        root.path(),
        &[
            (
                "SIDEREON_TEST_EXACT_CACHE_PAUSE_FAILPOINT",
                "before_lock_retry",
            ),
            (
                "SIDEREON_TEST_EXACT_CACHE_FAILPOINT_BARRIER",
                barrier.to_str().expect("UTF-8 path"),
            ),
        ],
    );
    wait_for(&root.path().join("ready"));
    let guard = cache.lock(Duration::ZERO).expect("lock");
    release(root.path());
    // The helper has found the lock taken and is about to try again.
    wait_for(&barrier.with_extension("ready"));
    assert!(in_flight(root.path()));
    drop(guard);
    fs::write(barrier.with_extension("release"), b"").expect("release");
    helper.finish();
    assert!(!in_flight(root.path()));
}

#[test]
fn next_caller_owns_at_once_after_an_owner_gives_up() {
    let root = TempDirectory::new("flight-give-up");
    let cache = cache(root.path(), DAY);
    let clock = ExactCacheTestClock::new();
    let first = owner(begin(&cache, &clock).poll().expect("poll"));
    let mut second = begin(&cache, &clock);
    assert!(matches!(second.poll(), Ok(ExactCacheFlightStep::Wait(_))));
    drop(first);
    drop(owner(second.poll().expect("poll")));
    assert!(!in_flight(root.path()));
}

#[test]
fn many_waiters_do_not_block_the_thread_of_the_owner() {
    let root = TempDirectory::new("flight-one-thread");
    let cache = cache(root.path(), DAY);
    let clock = ExactCacheTestClock::new();
    let mut waiters: Vec<_> = (0..20).map(|_| begin(&cache, &clock)).collect();
    let owner = owner(waiters[0].poll().expect("poll"));
    for waiter in &mut waiters {
        assert!(matches!(waiter.poll(), Ok(ExactCacheFlightStep::Wait(_))));
    }
    owner.publish(NEW[0], NEW[1], NEW[2]).expect("publish");
    for waiter in &mut waiters {
        assert_eq!(hit(waiter.poll().expect("poll")).product, NEW[0]);
    }
}

#[test]
fn unreadable_entry_is_an_error_or_is_replaced_on_request() {
    // The product changed, its file is gone, and the commit record is cut off.
    for damage in 0..3 {
        let root = TempDirectory::new("flight-unreadable");
        let cache = cache(root.path(), DAY);
        let clock = ExactCacheTestClock::new();
        commit(root.path(), DAY, OLD);
        let product = cache.read().expect("read").expect("entry").product_path;
        match damage {
            0 => fs::write(&product, b"changed").expect("damage"),
            1 => fs::remove_file(&product).expect("damage"),
            _ => fs::write(control(root.path(), DAY).join("current.json"), b"{").expect("damage"),
        }
        assert!(request(&cache, &clock, None, false).is_err());
        assert!(!in_flight(root.path()));

        let owner = owner(request(&cache, &clock, None, true).expect("poll"));
        // A second caller of the same kind waits for the replacement.
        assert!(matches!(
            request(&cache, &clock, None, true),
            Ok(ExactCacheFlightStep::Wait(_))
        ));
        owner.publish(NEW[0], NEW[1], NEW[2]).expect("publish");
        let entry = hit(request(&cache, &clock, None, true).expect("poll"));
        assert_eq!(entry.product, NEW[0]);
    }
}

#[test]
fn refused_entry_counts_as_a_miss_and_another_one_as_a_hit() {
    let root = TempDirectory::new("flight-refused");
    let cache = cache(root.path(), DAY);
    let clock = ExactCacheTestClock::new();
    let refused = commit(root.path(), DAY, OLD);
    let other = "0".repeat(32);
    let entry = hit(request(&cache, &clock, Some(&other), false).expect("poll"));
    assert_eq!(entry.entry_id, refused);

    let owner = owner(request(&cache, &clock, Some(&refused), false).expect("poll"));
    assert!(matches!(
        request(&cache, &clock, Some(&refused), false),
        Ok(ExactCacheFlightStep::Wait(_))
    ));
    // A caller that accepts the present entry is not held up by the owner.
    assert_eq!(
        hit(request(&cache, &clock, None, false).expect("poll")).entry_id,
        refused
    );
    let replacement = owner.publish(NEW[0], NEW[1], NEW[2]).expect("publish");
    let entry = hit(request(&cache, &clock, Some(&refused), false).expect("poll"));
    assert_eq!(entry.entry_id, replacement.entry_id);

    assert!(matches!(
        request(&cache, &clock, Some("current"), false),
        Err(ExactCacheError::InvalidEntryId)
    ));
}

#[test]
fn zero_total_wait_is_one_poll() {
    let root = TempDirectory::new("flight-zero-wait");
    let cache = cache(root.path(), DAY);
    let mut zero = options();
    zero.wait_timeout = Duration::ZERO;
    let poll = || {
        cache
            .begin_single_flight(zero, ExactCacheFlightRequest::default())
            .expect("begin")
            .poll()
    };
    let guard = cache.lock(Duration::from_secs(60)).expect("lock");
    assert!(matches!(poll(), Err(ExactCacheError::SingleFlightTimeout)));
    drop(guard);
    let owner = owner(poll().expect("poll"));
    assert!(matches!(poll(), Err(ExactCacheError::SingleFlightTimeout)));
    owner.publish(NEW[0], NEW[1], NEW[2]).expect("publish");
    assert_eq!(hit(poll().expect("poll")).product, NEW[0]);

    // The blocking open keeps its rule.
    assert!(matches!(
        cache.open_single_flight(zero),
        Err(ExactCacheError::InvalidSingleFlightOptions)
    ));
    let mut invalid = options();
    invalid.heartbeat_interval = invalid.liveness_timeout;
    assert!(matches!(
        cache.begin_single_flight(invalid, ExactCacheFlightRequest::default()),
        Err(ExactCacheError::InvalidSingleFlightOptions)
    ));
}

#[test]
fn total_wait_ends_while_the_owner_is_alive() {
    let root = TempDirectory::new("flight-total-wait");
    let cache = cache(root.path(), DAY);
    let clock = ExactCacheTestClock::new();
    let owner = owner(begin(&cache, &clock).poll().expect("poll"));
    let mut waiter = begin(&cache, &clock);
    let mut waited = Duration::ZERO;
    let step = Duration::from_secs(20);
    while waited < Duration::from_secs(30 * 60) {
        assert!(matches!(waiter.poll(), Ok(ExactCacheFlightStep::Wait(_))));
        owner.heartbeat().expect("heartbeat");
        clock.advance(step);
        waited += step;
    }
    assert!(matches!(
        waiter.poll(),
        Err(ExactCacheError::SingleFlightTimeout)
    ));
    owner.heartbeat().expect("still the owner");
}
