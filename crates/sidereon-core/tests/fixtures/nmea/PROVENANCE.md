# NMEA fixture provenance

Verbatim sentences extracted from the `gpsd` release 3.25 (`8501f01b257b226b9ad34190628e23838babadff`) regression corpus (`test/daemon/*.log`), with decoded values verified against the corresponding `*.log.chk` reference outputs.

## `gpsd_325_excerpt.nmea`

- **Upstream source:** `https://gitlab.com/gpsd/gpsd` tag `release-3.25` (commit `8501f01b257b226b9ad34190628e23838babadff`), fetched 2026-12-19.
- **Included lines:**
  - `test/daemon/beidou-bd.log` (lines 18, 43, 56, 58): `$GNGNS` (4-character mode `ANNA` and `NNNN`), `$PSRFEPE`, `$PSRF151`
  - `test/daemon/furuno_gl_ga.log` (line 10): `$GNGNS` (3-character mode `NDD` with NMEA 4.10 navigation status `V`)
  - `test/daemon/hemi.log` (lines 3, 742): `$GPHDT` (empty and valid heading)
  - `test/daemon/saab-r4.log` (lines 15, 16): `$HEHDT`, `$HEROT`
  - `test/daemon/pypilot.log` (lines 8, 20): `$APROT` (positive and negative rate of turn)
  - `test/daemon/skytraq-PX1172RH_DS.log` (lines 25, 26, and `$PSTI` records): `$GNTHS`, `$GNHDT`, `$PSTI,035`, `$PSTI,036`
  - `test/daemon/gr8013-w.log` (line 21): `$GNGST`
  - `test/daemon/bn-9015.log` (line 55) and `test/daemon/GPSmap-76S.log` (line 16): `$GPVTG`
- **Committed file:** 18 lines, 845 bytes, SHA-256 `3669ac22aa46ce965cadc308869046992e2e8c3516ac61baf6f685a74b91d427`.
- **Used by:** `tests/nmea.rs`.
