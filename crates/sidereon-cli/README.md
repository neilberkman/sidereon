# sidereon-cli

`sidereon` is a small command-line wrapper over the `sidereon` facade crate. It parses real GNSS products through the library, assembles RINEX observation epochs for SPP through the core convenience API, and prints compact human output or stable JSON where supported.

This branch adds MCP server support with `serve-mcp`.

## Build

From the workspace root:

```sh
cargo build -p sidereon-cli
```

The binary is:

```sh
target/debug/sidereon
```

For a local install into Cargo's bin directory:

```sh
cargo install --path crates/sidereon-cli --locked
```

## Serve MCP over stdio

Run the typed MCP server with a profile filter:

```sh
sidereon serve-mcp --profile gnss
sidereon serve-mcp --profile astro
sidereon serve-mcp --profile all
```

Profiles filter Layer 1 tools and graph nodes:

- `gnss`: the `solve_rinex`, `qc_log`, `error_metrics`, `inspect_file` and
  `clean_track` tools plus the GNSS and track graph nodes.
- `astro`: the `predict_passes` tool plus the TLE, ground-station and
  pass-option graph nodes.
- `all`: full graph and all tools.

A profile lists, describes and invokes only its own tools, and shows only the
graph edges whose two endpoints it includes. `capability/describe`,
`capability/invoke` and `tools/call` answer for a tool or edge outside the
profile exactly as for an unknown name. Graph edges describe library calls and
are not invokable through the server.

`clean_track` takes `points` (at least one, with strictly increasing `t_s`),
`initial_velocity_variance_m2_s2` (variance in m²/s² of each component of the
zero initial velocity, default 4; `initial_velocity_m2_s` is an alias, and
supplying both is an error) and `acceleration_variance_m2_s3` (default 1e-4).

### Claude Desktop

```json
{
  "mcpServers": {
    "sidereon-serve": {
      "command": "sidereon",
      "args": ["serve-mcp", "--profile", "all"],
      "env": {}
    }
  }
}
```

### Claude Code

```json
{
  "mcpServers": {
    "sidereon-serve": {
      "command": "sidereon",
      "args": ["serve-mcp", "--profile", "gnss"],
      "env": {}
    }
  }
}
```

Configured resources include:

- `sidereon://docs/concepts/frames-time-scales`
- `sidereon://docs/concepts/cep-r95`
- `sidereon://docs/concepts/product-expectations`
- `sidereon://docs/capability-map`

## Commands

Solve RINEX observation epochs with broadcast navigation:

```sh
sidereon solve --obs data/site.obs --nav data/brdc.rnx
sidereon solve --obs data/site.obs --nav data/brdc.rnx --json
```

Use SP3 precise orbits while retaining broadcast context:

```sh
sidereon solve --obs data/site.obs --nav data/brdc.rnx --sp3 data/orbits.sp3
```

Replay a logged OBS/NAV session in a terminal monitor:

```sh
sidereon tui --obs data/site.obs --nav data/brdc.rnx
sidereon tui --obs data/site.obs --nav data/brdc.rnx --speed 20 --paused
```

The TUI replays assembled SPP epochs through the same solve path as `solve`.
It shows the current fix, per-satellite azimuth/elevation and used flag,
recent horizontal scatter, and CEP/R95 bounds.

Watch a live RTCM stream with the same solve pipeline:

```sh
sidereon tui --ntrip https://caster.example.com/ --mount /example --nav data/brdc.rnx
sidereon tui --ntrip https://caster.example.com/ --mount /example --ntrip-nav data/live-nav.rnx --user myname
SIDEREON_NTRIP_PASSWORD=secret sidereon tui --ntrip https://caster.example.com/ --mount /example --nav data/brdc.rnx
sidereon tui --tcp 192.168.0.1:5000 --nav data/brdc.rnx
```

Live mode places each MSM epoch on GPS time as RTKLIB does, from the latest
epoch placed for that reference station. A station's first epoch goes in the
week nearest the middle reference epoch of its system's navigation records
(GLONASS records for GLONASS, read in Moscow time). Use a navigation file from
the same days as the stream. Epochs of a system the file has no record of are
counted beside the connection status, with the reason. So is a first GLONASS
epoch with no day of week when the GLONASS records do not place it on a single
day.

Live mode solves each reference station's MSM epoch once its last message,
the one with the multiple message bit clear, has arrived, with one solve per
system, however the network splits the stream. Live epochs are numbered from 1
with no total, beside the reference station. With `--paused` the first live
epoch is shown when it arrives, the stream keeps being read, and each right or
down arrow shows the next epoch received; space resumes. Sequences dropped
incomplete, and the bytes of a frame cut off when a connection ends, are
counted beside the connection status.

`--ntrip` takes a caster URL or a bare host, and the scheme selects the
transport on the first connection and on every reconnect:

- `https://host[:port]/` connects with TLS 1.2 or 1.3, on port 443 unless a
  port is given, so `https://host:2101/` is TLS on port 2101. The caster's
  certificate must chain to a root in the Mozilla root set built into
  `sidereon` and be valid for the URL host. The NTRIP request is sent only after
  that handshake succeeds. An untrusted certificate, a name mismatch or any
  other handshake failure is a connection failure, reported like a refused TCP
  connection: no request is sent and there is no plaintext retry.
- `http://host[:port]/` and a bare `host[:port]` connect with plain TCP, on
  port 2101, the NTRIP caster port, unless a port is given.

The scheme is case-insensitive, and the trailing `/` is optional. A caster URL
ends at its host and port. Give the mountpoint with `--mount`, with or without
a leading `/`, and credentials with the options or variables below. Other
schemes, a missing host, an invalid port and a URL with a path, query or user
information are refused before any connection is attempted. `--tcp` reads a
raw RTCM stream over plain TCP from a bare `host[:port]`, port 2101 by default,
and does not take URLs.

For both options, an IPv6 address goes in brackets, as in
`https://[2001:db8::1]/` or `--tcp [2001:db8::5]:5000`. It may carry a zone
naming the local interface by name or index, as in `[fe80::1%eth0]:5000` or
`[fe80::1%2]:5000`. The zone is used only for the connection and is not sent to
the caster or checked against its certificate. An unbracketed IPv6 address is
refused, because its last group cannot be told apart from a port. A port is
written in decimal digits, without a sign.

`--ntrip` requires a non-empty `--mount` (a bare `/` is empty); after any
single leading `/`, the mountpoint must not contain ASCII control bytes,
whitespace, `/` or `?`. Replay and `--tcp` mode ignore `--mount`.

Live mode uses `--user`/`--pass` and prefers `SIDEREON_NTRIP_USER` and
`SIDEREON_NTRIP_PASSWORD` when credentials are omitted. When both username and
password are non-empty, the username must not contain `:` and neither may
contain CR or LF. Passwords are never logged and never shown in status text.

In NTRIP mode the caster is sent a GGA position sentence. With `--gga-lat` and
`--gga-lon`, given together in degrees (latitude in [-90, 90], longitude east in
[-180, 180]), the first sentence carries that fixed position as soon as the
caster accepts the stream, before the first fix, so a caster that withholds data
until it has a position starts streaming:

```sh
sidereon tui --ntrip https://caster.example.com/ --mount /example --nav data/brdc.rnx --gga-lat 37.4220 --gga-lon -122.0838
```

Without a fixed position the first sentence follows the first solved epoch.
After a reconnect the latest epoch, if it solved, is sent as soon as the caster
accepts the new stream. Sentences repeat every 10 seconds of monotonic time on
a connection, starting again at each reconnect, and carry the system clock's
UTC time of day. A solved epoch supplies the height, the number of satellites
it used (at most 99) and its horizontal DOP, and also the latitude and
longitude when no fixed position is given. Fields without a measurement carry
placeholders: a fixed position before the first solved epoch, or after an epoch
that failed to solve, is sent with height 0 m, 10 satellites and HDOP 1.0, and
a solve without DOP is sent with HDOP 1.0. The fix quality is 1 in every
sentence. Without a fixed position nothing is sent while the latest epoch has
failed to solve. A raw `--tcp` source is never sent GGA.

Run RINEX observation lint and observation QC:

```sh
sidereon qc --obs data/site.obs
sidereon qc --obs data/site.obs --json
```

Compute covariance-derived position metrics:

```sh
sidereon metrics --enu-cov "4,0,0,0,9,0,0,0,16"
sidereon metrics --json-file covariance.json --probability 0.99
sidereon metrics --enu-cov "4,0,0,0,9,0,0,0,16" --json
```

Inspect a GNSS file. The format is recognized from its own identifying text
(the RINEX, CRINEX or ANTEX header label, the SP3 `#` version line, or a TLE
line 1 / line 2 pair) and read with that format's parser. A file that parser
cannot read at all, such as a RINEX NAV file with no `END OF HEADER` or an
ANTEX file whose `ANTEX VERSION / SYST` version cannot be read, fails with
that parser's error. A record the parser can leave out without losing the
rest is skipped and counted instead:

- RINEX NAV reports `records` (Keplerian), `glonass_records` and
  `sbas_records`, `skipped_records` for blocks that could not be read and are
  left out, and `departures` for departures from the format the reader read
  through, such as a header record whose value cannot be read, with the records
  kept. Its `span` gives each record family in its own time scale: Keplerian
  `toe` as `week:tow` for each scale (`GPST`, which GPS, QZSS and NavIC records
  use, and `GST` weeks count from 1980-01-06, `BDT` weeks from 2006-01-01),
  GLONASS `toe` in UTC and SBAS `t0` in GPST as seconds since J2000.
- ANTEX reports `skipped_records` for corrupt PCV values, unrecognized grid
  rows, stray lines and unclosed blocks, and keeps the antennas.
- A TLE file keeps every readable element set and lists each rejected record
  and checksum mismatch with its line number.

The MCP `inspect_file` tool reports the same NAV and ANTEX counts, and the NAV
coverage as `coverage` entries with `family`, `scale`, `origin`, `records`,
`first` and `last`.

```sh
sidereon inspect data/site.obs
sidereon inspect data/site.crx
sidereon inspect data/brdc.rnx
sidereon inspect data/orbits.sp3
sidereon inspect data/antennas.atx
sidereon inspect data/stations.tle
```

`--window FROM THROUGH` is accepted only for SP3 files. It reports continuity
over the window with both endpoints included. The endpoints are product-scale
seconds since J2000 (negative before J2000): the SP3 epoch labels counted in
the product's own time system. On any other recognized format it is a usage
error:

```sh
sidereon inspect data/orbits.sp3 --window 646358400 646401600
```

## Exit codes

- `0`: success, including `--help` and `--version`.
- `1`: a read, parse, connection or solve failure with valid arguments, such as
  an unreadable input file, a refused TCP connection or failed TLS handshake in
  live `tui` mode, or a failed epoch solve. For `metrics`, this includes a
  covariance that is not finite or not positive semidefinite, whether it comes
  from nine `--enu-cov` numbers or from `--json-file`, and a `--json-file` that
  does not hold a covariance.
- `2`: a command usage error: an unknown, missing, malformed or conflicting
  argument. This includes `tui` with both `--ntrip` and `--tcp` or both
  `--nav` and `--ntrip-nav`, live mode without `--nav` or `--ntrip-nav`,
  `--ntrip` without `--mount` or with an empty or malformed one (including a
  bare `/` or, after a single leading `/`, ASCII control bytes, whitespace,
  `/` or `?`), active NTRIP credentials whose username contains `:` or whose
  username or password contains CR or LF, replay without `--obs` or `--nav`, an
  invalid `--ntrip` or `--tcp` address (such as an unsupported scheme, a missing
  host, a URL with a path, query, fragment or user information, a URL given to
  `--tcp`, an unbracketed IPv6 address or invalid zone, or a port that is zero,
  signed or not decimal digits), a lone, non-finite or out-of-range `--gga-lat`
  or `--gga-lon`, a `--speed` that is not finite and positive, an unknown
  `serve-mcp --profile`, a `metrics --enu-cov` that is not nine
  comma-separated numbers, a `metrics --probability` that is not at least 0 and
  less than 1, an `inspect --window` that does not give exactly one FROM THROUGH
  pair, such as a repeated `--window`, an `inspect --window` whose endpoints are
  not finite or whose start follows its end, and `--window` on a recognized file
  that is not SP3.

The diagnostic for a usage error names the offending or missing flag and never
repeats user information from a refused `--ntrip` URL or NTRIP credentials.
Usage errors are reported before any input file, socket, terminal or MCP stdio
session is opened, except `--window` on a file that is not SP3, which is
reported once the format is recognized. Diagnostics are written to standard
error.
