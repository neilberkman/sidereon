# Exact-product cache atomicity audit

## Verdict for 0.29.2

Sidereon 0.29.2 did not provide a cross-process or crash-consistent exact-cache
commit. The Rust core derived distributor-independent identity and
source-specific paths but performed no cache IO. Python and Elixir separately
wrote product, archive, and provenance files, and their coordination did not
cover independent OS processes.

The 0.29.2 acquisition readers rechecked requested and resolved provenance,
distribution source, byte lengths and SHA-256 digests, and parsed product
semantics. Those checks rejected ordinary corruption and most mixed triples.
They did not make the three files one atomic acquisition record, prevent two
processes from interleaving publication, preserve the previous entry across
every process-death boundary, or prevent a duplicate cross-process download.
The required guarantee was therefore absent.

The audit also found that the Rust `ProductIdentity` omitted the catalog
analysis-center selector and parsed format version even though the acquisition
interfaces retained them. Those fields can distinguish exact products, so the
shared identity now includes both.

## 0.30.0 correction

One Rust implementation now defines the native protocol used by the Rust,
Python, C, and Elixir interfaces. The WASM/JavaScript interface uses the same
identity and commit-record builder/verifier, with browser-native coordination
and storage:

1. The complete `ProductIdentity` includes family, analysis center, publisher,
   solution class, campaign, filename version, coverage date, issue, span,
   cadence, official filename, format, parsed format version, and prediction
   horizon. Its canonical bytes and the explicit distribution source select
   and bind a cache entry. No field is inferred from filename or modification
   time.
2. Native writers hold a bounded advisory `flock` on the entry directory across
   cache check, acquisition, validation, commit, and cleanup. The kernel
   releases the lock when a process exits; recovery never guesses an owner PID
   or deletes a live writer's files.
3. A native writer creates a cryptographically random immutable entry
   directory, writes product, archive, and provenance bytes with exclusive file
   creation, synchronizes each file, and synchronizes the entry directories.
4. Schema-v3 commit bytes bind the SHA-256 digest and length of all three byte
   objects, the SHA-256 digest of the complete canonical identity, the explicit
   distribution source, and the immutable entry identifier.
5. A synchronized temporary marker is renamed over `current.json` in the same
   directory, then the directory is synchronized. That marker is the only
   reader-visible transition. A process death leaves the previous complete
   entry, the new complete entry, or no acceptable entry; it cannot authorize a
   mixed entry.
6. Readers follow only the marker and rehash all three objects. An unlocked
   native reader retries if the marker changes while a later lock owner removes
   the previous immutable directory, so refresh yields an old or new complete
   entry rather than a spurious partial read.
7. Cleanup runs only under the writer lock and removes only immutable entry
   directories not named by the current marker. One that a [prune](#prune)
   retired stays for the grace of that prune. Valid legacy Python and Elixir
   triples are fully revalidated before transaction migration and do not
   require another download.
8. Browser JavaScript uses a Web Lock for same-origin tab/worker coordination.
   One strict-durability IndexedDB read-write transaction stores the immutable
   entry and replaces its marker atomically. Reads invoke the shared WASM
   verifier before returning any bytes.

Transport and format parsing remain outside the low-level cache module. A
caller must validate product semantics before publication and must parse the
authenticated product and provenance bytes on a hit. Python and Elixir exact
acquisition perform those checks themselves.

## Prune

Nothing removes a committed entry by itself. `prune_exact_cache(cache_root,
options)` does it on request, by age (`max_age`), by total size
(`max_total_bytes`), or both. Without a limit it returns `NoLimit` and changes
nothing.

**What it covers.** Exactly
`products/v1/<source>/<family>/<key>/.sidereon-cache-v3` below the cache root,
with a known source, a known family and a key of the form that
`ProductIdentity::key` gives. The cache root may be a symbolic link and is
resolved once. No link below it is followed; see
[Links](#links-below-the-cache). A committed entry whose directory is a link is
listed and left alone. Everything else
below `products/v1` stays and is listed in `untouched`, including files of the
layout before the commit record and unknown files inside an entry directory. A
directory whose `current.json` is not a schema-v3 commit record of its source is
left alone as a whole. Files outside `products/v1` are neither touched nor
listed. A cache that a caller keeps at a path of another form is not found.

**Selection.** The age is the time since the modification time of
`current.json`, which is written once and renamed into place. A time in the
future is age zero. A cache that was copied without its times looks new. First
all entries of at least `max_age` are selected, then the oldest commits until
the committed total fits `max_total_bytes`. This is the order of commits and
not of last use, which is not recorded. An entry that has to be skipped stays in
the total, and younger ones make the room. `bytes_over_limit` is what remains
above the limit.

**Two steps for one entry.** A caller can hold the path of an earlier hit. The
prune therefore only retires an entry at first:

1. It takes the entry lock without waiting. If the lock is taken, the entry is
   `SkippedLocked`.
2. If `in-flight.json` exists and its heartbeat file, or the marker without
   one, changed in the last 24 hours, the entry is `SkippedInFlight`. An older
   marker does not block the prune and stays for the waiters to take over.
3. If `current.json` names another entry than at the selection, the entry is
   `SkippedChanged`.
4. It renames `current.json` to a retirement record,
   `.pruned.<entry id>.<grace in seconds>-<reason>`, and sets the record's
   modification time to the present. The entry is `Retired`: new opens miss.
   Until the time is set, the name begins with `.pruning.` and the entry counts
   as just retired. With a zero `path_grace` there is no record; `current.json`
   is deleted.
5. The files are deleted by the first prune after `path_grace`, one hour by
   default, normally the second call. Then the entry is `Removed`. With a zero
   `path_grace` the same call does both.

Step 5 also deletes entries that were never retired and are not committed: those
replaced by a later commit and those of a process that died during publication.
For them the grace counts from the last event that can have ended their use: the
present commit, the latest retirement in the directory, or the publication.
`cleanup_abandoned` keeps a retired entry for the grace in its record, whatever
its length. If it is not permitted to list the control directory, it cannot see
the records and deletes nothing. A later prune goes by its own `path_grace`, so
a call with zero frees all retired entries.

**Full disk.** A prune creates no file to retire or remove an entry. Some file
systems, APFS among them, have no room even for the rename of step 4 when they
are completely full. Then the entry is `Failed` with that error, its commit is
unchanged, and the prune goes on with the next entry. A prune with a zero
`path_grace` does not rename and frees the space there too. The exceptions are a
lock file that is missing, as in a copied cache, and a commit record of another
user, whose time cannot be set: then a new file is created.

**What a reader sees.** A read through the library returns the complete entry or
a clean miss at every moment, also with a zero `path_grace`. A bare path stays
valid for `path_grace` after the entry was retired. The grace uses the wall
clock and the times of the file system.

**Process death.** After each step there is either the committed entry or a
miss, since one rename ends the commit and makes the record. If the process dies
before the record has its time, the next prune or cleanup sets it, so the grace
begins later and is never cut. A partly deleted entry is finished by the next
prune, which also deletes a record or the temporary file of a commit whose entry
is gone.

The lock file and the key directory stay. If the lock file were deleted, two
processes could hold locks on different files.

`dry_run` uses the same selection and takes the same locks for its tests. It
creates, writes and deletes nothing, and its report has the values of the real
prune, except where that would fail because of missing space or permission.

### Links below the cache

All changes are made relative to opened directories (`openat`, `unlinkat`,
`renameat`).

**Removal of entries.** Prune and `cleanup_abandoned` follow no link. For prune
this holds for every level below the cache root. For `cleanup_abandoned` it
holds from the control directory down, because the stable path is the caller's
and may lead through links. Right before each removal of an entry's
file, all levels are opened again and compared with the directories that were
judged. A link or another directory that was put in the place of a level ends
the removal, and the prune reports the entry as `Failed`, or as `Retired` with
a detail if its commit had ended.

One case stays open: if another process moves the directory itself out of the
cache between the opening and the removal that follows it at once, the one file
of this step is deleted at the new place. No system call removes a file only if
its directory is still at a given path.

Up to 4.7.0,
`cleanup_abandoned` deleted the content of a folder outside the cache if the
control directory or `entries` was a link to it.

**Publication and single-flight.** They work through a link in the place of the
control directory or of a directory in it. The link is resolved once, when the
operation opens the directory, so a link that changes meanwhile does not divide
a publication between two places. They write and delete only the files of their
own entry and the coordination files. A read follows links as well. Entries in a
linked directory are never cleaned up; the owner of the link has to do that.

### Other versions in the same folder

4.7.0 ignores the retirement records and takes a retired entry for a miss. Its
`cleanup_abandoned` does not know the grace: if a 4.7.0 process fetches the same
product again, it deletes the retired files at once, so a held path can end
before the grace is over. The same happens there to every replaced entry. The
records it leaves behind are deleted by the next prune.

## Interface parity

- Rust exposes the pure schema-v3 builder/verifier and the native
  `ExactProductCache` through both `sidereon-core` and `sidereon`.
- Python exposes `sidereon.exact_cache` and uses that same native implementation
  in exact acquisition.
- C exposes lock, locked and unlocked read, publish, cleanup, authenticated-byte
  and path accessors, and handle release functions in `sidereon.h`.
- WASM exposes the pure builder/verifier and `BrowserExactProductCache` from the
  `@neilberkman/sidereon/exact-cache` package export.
- Elixir exposes `Sidereon.GNSS.ExactCache` and uses that same native
  implementation in exact acquisition.

Host languages retain their normal ownership and async conventions, but the
identity fields, accepted sources, commit bindings, corruption behavior,
bounded coordination, immutable publication, and cleanup rules are shared.

## Test coverage

Core tests use child processes, explicit barriers, and named publication
failpoints compiled only by the non-default `exact-cache-test-failpoints`
feature, which the crate's own tests enable. They cover two processes racing the same identity, one-download
warm-cache reuse, a live owner that cannot be displaced or cleaned, an unlocked
reader racing refresh cleanup, death after every payload/archive/provenance,
entry-sync, marker-write, marker-rename, and final-sync boundary, byte
corruption, source substitution, and same-path identity substitution.

Python and Elixir acquisition tests cover distributor races, legacy migration,
parsed-product validation, provenance mismatch, lock timeout, and duplicate
request reuse through the shared native implementation. C tests exercise lock
ownership, timeout, publication, locked and unlocked verified reads, and byte
copying. WASM tests exercise full identity fields, commit substitution
rejection, Web Lock serialization, one-acquisition reuse, IndexedDB atomic
publication, and stored-byte corruption rejection.

## Compatibility and residual risk

- Existing exact-acquisition calls remain compatible. Python adds optional
  `cache_lock_timeout_s`; Elixir adds optional `:cache_lock_timeout_ms`.
- `result.path` still names the official product, now inside its immutable
  entry directory. Consumers should not depend on the undocumented former
  parent directory.
- The native guarantee covers local Linux and macOS filesystems that implement
  advisory `flock`, atomic same-directory rename, file synchronization, and
  directory synchronization. Network filesystems or mounts that weaken those
  primitives are outside the guarantee.
- Browser coordination covers contexts participating in the same origin's Web
  Locks and IndexedDB databases. It is not an OS filesystem lock and does not
  coordinate unrelated origins or native processes.
- The cache directory is caller-controlled trusted storage. Digest verification
  detects changed bound bytes but is not a signature and does not defend
  against an attacker able to replace both data and commit records.
