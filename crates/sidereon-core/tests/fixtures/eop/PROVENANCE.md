# Earth Orientation and Leap-Second Fixture Provenance

All files in this directory are verbatim copies or short line-filtered excerpts
of published IERS, USNO, IANA, and NIST Earth-orientation and leap-second data
products. No numeric value or field width was edited.

## Terms of use

- **USNO / IERS Rapid Service and Prediction Center** (`finals2000A.all`,
  `finals2000A.daily`, `finals.all`, `tai-utc.dat`): U.S. Naval Observatory
  publications are works of the U.S. Federal Government (17 U.S.C. 105) in the
  public domain, distributed openly through USNO (`maia.usno.navy.mil`) and the
  IERS Datacenter (`datacenter.iers.org`) with source attribution and no
  warranty.
- **IERS Earth Orientation Center, Observatoire de Paris** (`eopc04.1962-now`,
  `224_EOP_C04_14.62-NOW.IAU2000A224.txt`, `223_EOP_C04_14.62-NOW.IAU1980223.txt`,
  `Leap_Second.dat`): openly published scientific EOP and UTC reference series
  under IERS open scientific data access with attribution to IERS and Paris
  Observatory.
- **IERS / IANA `leap-seconds.list`**: explicitly states in its header:
  `COPYRIGHT STATUS OF THIS FILE: This file is in the public domain.`
- **NIST `leap-seconds.list`**: authored at NIST Time and Frequency Division, a
  work of the U.S. Federal Government in the public domain.

## Committed files

### `finals2000A_all_excerpt.txt`

- **Source URL:** `https://datacenter.iers.org/data/9/finals2000A.all`
- **Fetched:** 2026-12-20
- **Upstream file:** 20,130 lines, 3,784,440 bytes, SHA-256
  `d5d82c50f00c07768116e124da0863c663d2eaaad82661a6950be1f19396d92c`
- **Excerpt selection (24 lines):** MJD 57751–57756 (6 consecutive days
  spanning the 2016-12-31 / 2017-01-01 leap second, with Bulletin A and
  Bulletin B populated), MJD 61345–61346 (Bulletin B end seam), MJD 61389–61394
  (final `I` with LOD -> final `I` with blank LOD -> predicted `P` seam),
  MJD 61469–61470 (predicted rows with blank LOD, blank nutation, blank
  Bulletin B), MJD 61588–61593 (spanning the end of the crate's built-in UT1
  table at MJD 61589), and MJD 61812–61813 (trailing rows with all EOP columns
  blank).
- **Committed SHA-256:**
  `4bc92a91267998d7485f173f361e0302bd4a1970d66f773c5a16989a5b040efe` (4,512 bytes)

### `finals2000A_daily_excerpt.txt`

- **Source URL:** `https://maia.usno.navy.mil/ser7/finals2000A.daily`
- **Fetched:** 2026-12-20
- **Upstream file:** 181 lines, 34,028 bytes, SHA-256
  `8ed586083e3eca50fd4a714558fd09af64c8224f88dba71d32f275b584b9bf49`
- **Excerpt selection (9 lines):** MJD 61345–61346 (Bulletin B end seam),
  MJD 61391–61395 (`I` with LOD -> `I` with blank LOD -> `P` seam), and
  MJD 61469–61470 (blank LOD and blank nutation).
- **Committed SHA-256:**
  `fa7d799d532d5bf9f8fa3b7d8f30c0e2574539480084436c4b1e1957fd369d11` (1,692 bytes)

### `finals_iau1980_excerpt.txt`

- **Source URL:** `https://datacenter.iers.org/data/7/finals.all`
- **Fetched:** 2026-12-20
- **Upstream file:** 20,130 lines, 3,784,440 bytes, SHA-256
  `c29c847b70c6c30021af03755127d8a2d1361e32b00bb0011f862c61ac9cba21`
- **Excerpt selection (16 lines):** MJD 57751–57756 (2017 leap second with IAU
  1980 `dPsi`/`dEps`), MJD 61389–61394 (`I` -> `P` seam with blank LOD),
  MJD 61469–61470 (blank nutation), and MJD 61812–61813 (all EOP columns blank).
- **Committed SHA-256:**
  `a9363d523de72657f241756ba05cd0a8197032362f01076a0fa32629a3ee5e52` (3,008 bytes)

### `eopc04_20_excerpt.txt`

- **Source URL:** `https://hpiers.obspm.fr/iers/eop/eopc04/eopc04.1962-now`
- **Fetched:** 2026-12-20
- **Upstream file:** 23,705 lines, 5,190,810 bytes, SHA-256
  `a7c18fc086e1a2078d08f14d69c0561abe1b22368a0b5021bd23a0972b8209be`
- **Excerpt selection (27 lines):** 6 `#`-prefixed header lines verbatim, plus
  MJD 37665–37669 (1962-01-01..1962-01-05 start of the EOP 20 C04 series),
  MJD 41315–41318 (1971-12-30..1972-01-02 rubber-second to integer leap-second
  transition), MJD 57751–57756 (2017 leap second), and MJD 61358–61363
  (November 2026).
- **Committed SHA-256:**
  `226591980803b42e442b26b5bb0e7ee2bbe57382b7f23ef5dcbbedd9cfa2483e` (5,328 bytes)

### `eopc04_14_iau2000_excerpt.txt`

- **Source URL:** `https://datacenter.iers.org/data/latestVersion/224_EOP_C04_14.62-NOW.IAU2000A224.txt`
- **Fetched:** 2026-12-20
- **Upstream file:** 23,395 lines, 3,648,336 bytes, SHA-256
  `9e26da8bc2c8490828f0c1e6ef9587b5d40716e8bac590cf3ab4149f855e5531`
- **Excerpt selection (24 lines):** 14-line C04 header verbatim, plus
  MJD 57751–57756 (2017 leap second) and MJD 61042–61045 (final 4 days of the
  EOP 14 C04 series in January 2026).
- **Committed SHA-256:**
  `1988d97bf795e90820833ad77f5a7bf5790928fc8cd10b30abd4bf657ee4fb89` (2,460 bytes)

### `eopc04_14_iau1980_excerpt.txt`

- **Source URL:** `https://datacenter.iers.org/data/latestVersion/223_EOP_C04_14.62-NOW.IAU1980223.txt`
- **Fetched:** 2026-12-20
- **Upstream file:** 23,395 lines, 3,648,337 bytes, SHA-256
  `40347f18a10eb72b15e4f84e647b5f1b7da4709534d935e2e1289697bdfa79df`
- **Excerpt selection (18 lines):** 14-line C04 header verbatim, plus
  MJD 57752–57755 (2017 leap second with IAU 1980 `dPsi`/`dEps`).
- **Committed SHA-256:**
  `bae184994721cd1742dee6e51ecc7fa0008810ae8b2a1b504aa13b3c6fc3a62a` (1,525 bytes)

### `iers_leap-seconds.list`

- **Source URL:** `https://hpiers.obspm.fr/iers/bul/bulc/ntp/leap-seconds.list`
  (byte-identical to `https://data.iana.org/time-zones/data/leap-seconds.list`)
- **Fetched:** 2026-12-20
- **Selection:** complete verbatim file (120 lines, expires 2027-06-28, valid
  SHA-1 `#h` checksum).
- **Committed SHA-256:**
  `db5a895f16853b03bfc865e8d68f9fc8710ef1740e3400c701cd46a5bbbc3433` (5,065 bytes)

### `nist_leap-seconds_expired.list`

- **Source URL:** `https://raw.githubusercontent.com/astropy/astropy/main/astropy/utils/iers/tests/data/leap-seconds.list`
  (original NIST Time and Frequency Division Bulletin C58 release, expires
  2020-06-28)
- **Fetched:** 2026-12-20
- **Upstream file:** 255 lines, 10,662 bytes, SHA-256
  `3e141e07a83be047de5010e227cce5db82891403a4c2ea840fee07b5dea9506c`
- **Excerpt selection (52 lines):** NIST contact block, `#$` update line,
  expiration header `# File expires on:  28 June 2020`, `#@` expiration line,
  all 28 tab-separated data rows, and the verbatim `#h` SHA-1 checksum line
  (plain `#` comments are excluded from the NIST SHA-1 computation, so the
  upstream digest remains intact).
- **Committed SHA-256:**
  `000d435144816a68c80be73009302cc2798f05639b42ccaed807c5ad06d8a692` (1,377 bytes)

### `Leap_Second.dat`

- **Source URL:** `https://hpiers.obspm.fr/iers/bul/bulc/Leap_Second.dat`
- **Fetched:** 2026-12-20
- **Selection:** complete verbatim file (41 lines, expires 2027-06-28).
- **Committed SHA-256:**
  `6cb6f5d4b819f2e568e25db4b0b26d89dedf031fdffb18bc94d40f4e94e268d7` (1,352 bytes)

### `tai-utc.dat`

- **Source URL:** `https://maia.usno.navy.mil/ser7/tai-utc.dat`
- **Fetched:** 2026-12-20
- **Selection:** complete verbatim file (41 lines, 1961–2017 including
  pre-1972 linear-drift rows and post-1972 integer leap steps).
- **Committed SHA-256:**
  `3524e1ae34d67e858873a89e59983bbc5bd100221da898e796c1b36036a310c3` (3,321 bytes)

## Pinned reference fixture

### `astropy_eop_oracle.json`

- **Generator:** `fixtures-generators/generate_eop_file_oracles.py` using
  Astropy 8.0.3 (`IERS_A`, `IERS_B`, `LeapSeconds`, `IERS._interpolate`) and
  ERFA 2.0.1 on the committed fixture files above.
- **Committed SHA-256:**
  `df8bcc0a8278bf3e9eb8b1dbfa382fa2b994407a0e82a075c7c9bdddddb04a8c` (115,636 bytes)

## `skyfield_finals2000a_excerpt.json`

TT and UT1 from Skyfield 1.54 on the rows of `finals2000A_all_excerpt.txt`, at seven UTC epochs, the leap second at
the end of 2016 included. Written by `fixtures-generators/generate_eop_skyfield_delta_t.py` with NumPy 2.5.5 on
FlexiBLAS `netlib` and the portable libm 0.2.16 preloaded.

Skyfield counts leap seconds from the first row of the file, which it takes for 1973-01-02. The excerpt starts in 2016,
so the generator puts the earlier rows of the embedded table (`src/astro/data/iers.rs`) in front of it while the leap
seconds are counted, and leaves them out of the UT1 table.
