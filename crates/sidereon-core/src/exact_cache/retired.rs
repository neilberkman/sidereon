//! Records of retired entries: `.pruned.<entry id>.<grace>-<reason>`.
//!
//! A record is the commit record under another name. One rename ends the commit
//! and makes the record, so there is no moment with both or with none, and no
//! file has to be created on a full disk. The modification time of the record
//! is the time of the retirement. Until that is set the name begins with
//! `.pruning.`, and the retirement counts as just made.

use super::directory::{Directory, Place};
use super::{validate_entry_id, EXACT_CACHE_MARKER_FILENAME};
use std::io::Result;
use std::time::{Duration, SystemTime};

const RETIRED: &str = ".pruned.";
const UNTIMED: &str = ".pruning.";

pub(super) struct Record {
    name: String,
    pub(super) entry_id: String,
    /// The path grace of the prune that retired the entry.
    pub(super) grace: Duration,
    pub(super) reason: String,
    /// `None` while the time is not set.
    pub(super) at: Option<SystemTime>,
}

/// Entry identifier, grace, reason, and whether the time is set.
fn parse(name: &str) -> Option<(&str, u64, &str, bool)> {
    let (rest, timed) = match name.strip_prefix(RETIRED) {
        Some(rest) => (rest, true),
        None => (name.strip_prefix(UNTIMED)?, false),
    };
    let (entry_id, rest) = rest.split_once('.')?;
    let (grace, reason) = rest.split_once('-')?;
    validate_entry_id(entry_id).ok()?;
    Some((entry_id, grace.parse().ok()?, reason, timed))
}

pub(super) fn is_record_name(name: &str) -> bool {
    parse(name).is_some()
}

/// The identifier in `.current.json.<entry id>.tmp`, the commit record of a
/// publication before its rename.
pub(super) fn unfinished_commit(name: &str) -> Option<&str> {
    name.strip_prefix('.')?
        .strip_prefix(EXACT_CACHE_MARKER_FILENAME)?
        .strip_prefix('.')?
        .strip_suffix(".tmp")
        .filter(|id| validate_entry_id(id).is_ok())
}

pub(super) fn records(control: &Directory) -> Result<Vec<Record>> {
    let mut found = Vec::new();
    for name in control.names()? {
        let Some(name) = name.to_str() else {
            continue;
        };
        let Some((entry_id, grace, reason, timed)) = parse(name) else {
            continue;
        };
        let Some(file) = control.find(name)? else {
            continue;
        };
        found.push(Record {
            name: name.to_owned(),
            entry_id: entry_id.to_owned(),
            grace: Duration::from_secs(grace),
            reason: reason.to_owned(),
            at: timed.then_some(file.modified),
        });
    }
    Ok(found)
}

/// End the commit of an entry under the held lock. The caller has checked that
/// `current.json` names it.
pub(super) fn retire(
    control: &Place<'_>,
    entry_id: &str,
    grace: Duration,
    reason: &str,
) -> Result<Record> {
    let seconds = grace
        .as_secs()
        .saturating_add(u64::from(grace.subsec_nanos() > 0));
    let name = format!("{UNTIMED}{entry_id}.{seconds}-{reason}");
    control.open()?.rename(EXACT_CACHE_MARKER_FILENAME, &name)?;
    Ok(Record {
        name,
        entry_id: entry_id.to_owned(),
        grace: Duration::from_secs(seconds),
        reason: reason.to_owned(),
        at: None,
    })
}

/// Set the time of a retirement whose process died before it did, or that was
/// just made.
pub(super) fn set_time(control: &Place<'_>, record: &mut Record) -> Result<()> {
    if record.at.is_some() {
        return Ok(());
    }
    let directory = control.open()?;
    let now = SystemTime::now();
    let timed = record.name.replacen(UNTIMED, RETIRED, 1);
    let file = directory.open_file(&record.name)?;
    let set = file.set_modified(now).and_then(|()| file.sync_all());
    if set.is_ok() {
        directory.rename(&record.name, &timed)?;
    } else {
        // Only the owner of a file can set its time; a new file has it.
        directory.create(&timed, b"")?;
        directory.remove_file(&record.name)?;
    }
    record.name = timed;
    record.at = Some(now);
    Ok(())
}

/// Under the held lock: set the times that are missing, and delete what says
/// nothing any more, that is a record or an unfinished commit whose entry is
/// gone or is the committed one.
pub(super) fn tidy(
    control: &Place<'_>,
    current: Option<&str>,
    is_entry: impl Fn(&str) -> Result<bool>,
) -> Result<()> {
    let directory = control.open()?;
    let idle = |id: &str| Ok::<_, std::io::Error>(current == Some(id) || !is_entry(id)?);
    for mut record in records(&directory)? {
        if idle(&record.entry_id)? {
            control.remove_file(&record.name)?;
        } else {
            set_time(control, &mut record)?;
        }
    }
    for name in directory.names()? {
        if let Some(id) = name.to_str().and_then(unfinished_commit) {
            if idle(id)? {
                control.remove_file(&name)?;
            }
        }
    }
    Ok(())
}

pub(super) fn remove_record(control: &Place<'_>, entry_id: &str) -> Result<()> {
    for record in records(&control.open()?)? {
        if record.entry_id == entry_id {
            control.remove_file(&record.name)?;
        }
    }
    control.remove_file(format!(".{EXACT_CACHE_MARKER_FILENAME}.{entry_id}.tmp"))
}
