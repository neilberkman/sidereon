# Clock fixture provenance: made-up files

`fixtures-generators/clock_made_up/made_up_clocks.py` writes the three files below.
Their stations, coordinates and clocks are made up; the layouts are those published
files have. None is a product of an analysis center. The files of `lossless/` are
described in `lossless/clock_fixture_provenance.json`.

## `made_up_v200_300s.clk`

- **Content:** RINEX clock 2.00 for 2014-01-01, GPS time: 30 receivers and 70 satellites
  at 00:00, 00:05 and 00:10 with two values per record. R10 is missing at 00:00. The
  C12 records at 00:05 and 00:10 have a letter in column 83, past the 80 columns of the
  record.
- **Committed file:** 346 lines, 31016 bytes, SHA-256
  `25d854c1e6925cd26e9c1ea20f56e379bb9a72fc34761591a96883c2449a5e46`.
- **Used by:** `tests/rinex_clock_layouts.rs`, `tests/rinex_clock.rs`.

## `made_up_v200_30s.clk`

- **Content:** RINEX clock 2.00 for 2017-08-13, GPS time: 74 satellites at 00:00:00,
  00:00:30 and 00:01:00 and 30 receivers at 00:00:00, two values per record at 00:00:00
  and one at the others.
- **Committed file:** 299 lines, 26739 bytes, SHA-256
  `5ea04feeb3273cb0dd6d33dad772d93d53a72c30b33aeb8395357172334f2df2`.
- **Used by:** `tests/rinex_clock_layouts.rs`, `tests/rinex_clock.rs`.

## `made_up_v300_five_systems.clk`

- **Content:** RINEX clock 3.00 for 2026-09-17 00:00 without a time system record: 140
  receivers with lowercase names, 121 satellites of five systems, wide-lane values in
  comments.
- **Committed file:** 515 lines, 34817 bytes, SHA-256
  `c50c98a8b01f1df82fca450ea9dec3cafe0e71f22258aa1b1fb641f1951f5387`.
- **Used by:** `tests/rinex_clock_lossless.rs`, `tests/rinex_clock.rs`.
