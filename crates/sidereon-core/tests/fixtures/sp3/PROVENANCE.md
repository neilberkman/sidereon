# SP3 fixture provenance

Where the precise-orbit files in this directory came from and how the
committed copies were derived. Epoch counts, sizes and SHA-256 digests
are of the committed files.

## `GRG0MGXFIN_20201760000_01D_15M_ORB.SP3`

- **Product:** IGS MGEX final precise orbit and clock product from the CNES/CLS
  analysis center (`GRG`), 2020 day-of-year 176 (2020-06-24), GPS week 2111,
  SP3-c, GPS time, 15-minute grid. A public IGS MGEX product, committed
  verbatim after decompression, from the `nav-solutions/data` repository:
  `https://raw.githubusercontent.com/nav-solutions/data/main/SP3/C/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3.gz`.
- **Content:** 96 epochs, 00:00 through 23:45 GPST; 75 satellites across GPS,
  GLONASS and Galileo (no BeiDou); position and clock records only.
- **Committed file:** 443618 bytes, SHA-256
  `e123cedd659bf83eadaf40aa3845d58457e1f2596ffbd196de433a79898cffab`.
- **Used by:** the SP3 parser and interpolation tests, the reduced-orbit tests,
  the observables, velocity, geometry and DGNSS tests, and the SPP trace
  fixtures (`../spp_trace_*.json`), whose receiver epochs fall on this day.

## `GBM0MGXRAP_20201770000_01D_05M_ORB_120epoch.sp3`

- **Upstream product:** `GBM0MGXRAP_20201770000_01D_05M_ORB.SP3.gz`, the GFZ
  MGEX rapid precise orbit and clock product for 2020 day-of-year 177
  (2020-06-25), GPS week 2111, 5-minute grid, GPS time.
- **Trim:** decompressed; kept the header verbatim and the first 24 epochs
  (00:00 through 01:55 GPST), set the epoch count on the first line to 24, and
  appended `EOF`.
- **Content:** 123 satellites across GPS, GLONASS, Galileo, BeiDou and QZSS.
- **Committed file:** 243328 bytes, SHA-256
  `769e61ab9153cac0c9103df1b1721cda8a8e04457188b862a5f63c431ca3cba2`.

## `GBM_BDS_C21_C08_trim.sp3`

- **Upstream product:** the same GFZ rapid product,
  `GBM0MGXRAP_20201770000_01D_05M_ORB.SP3`.
- **Trim:** kept the header verbatim (it still lists all 123 satellites) and
  only the position records of BeiDou C21 (MEO) and C08 (IGSO) across all 288
  epochs. No value was altered.
- **Committed file:** 72293 bytes, SHA-256
  `f77d83a0da91e7112c2890ba7aae29326b8c621cfee58ac18e4243d86e40238b`.

## `COD0MGXFIN_20201770000_01D_05M_ORB.SP3`

- **Product:** `COD0MGXFIN_20201770000_01D_05M_ORB.SP3.gz`, the CODE MGEX final
  precise orbit and clock product for 2020 day-of-year 177, GPS week 2111,
  committed decompressed and otherwise verbatim.
- **Content:** 289 epochs at 5-minute spacing, 2020-06-25 00:00 through
  2020-06-26 00:00 GPST; 90 satellites across GPS, GLONASS, Galileo, BeiDou and
  QZSS.
- **Committed file:** 1597406 bytes, SHA-256
  `54b70fa009a840ecf8cec25fbd4d749c9aaef7c95bdf463484e115f74d802215`.

## `IGS0OPSFIN_20261200945_02H30M_15M_ORB.SP3`

- **Upstream product:** IGS final GPS orbits for 2026 day-of-year 120, GPS week
  2416,
  `https://igs.bkg.bund.de/root_ftp/IGS/products/2416/IGS0OPSFIN_20261200000_01D_15M_ORB.SP3.gz`.
- **Trim:** decompressed; kept the header verbatim (its epoch count still reads
  96) and the 11 epochs from 09:45 through 12:15 GPST, then appended `EOF`.
- **Content:** 31 GPS satellites.
- **Committed file:** 29319 bytes, SHA-256
  `8d3896583b8d2662d3012485c5c92f52a72124ccf199eb24760464411f968d6b`.

## `GAP_G01_20201760000_15M.sp3`

- **Derived from:** `GRG0MGXFIN_20201760000_01D_15M_ORB.SP3` above.
- **Change:** G01's position records at the 11 epochs 07:30 through 10:00 GPST
  are removed; every other line, the header included, is identical to the
  source. G01 keeps records at the other 85 of the 96 epochs.
- **Committed file:** 442947 bytes, SHA-256
  `f45ce1a1dc5006112412c354bca7402ea7ec92a23114b74272798c30065b2584`.
- **Used by:** the SP3 interpolation tests that check no window spans the
  gap, among others.

## `COD0OPSFIN_20261200945_02H30M_15M_ORB_trim.SP3`, `GFZ0OPSFIN_20261200945_02H30M_15M_ORB_trim.SP3`

- **Upstream products:** the IGS final orbit products of CODE (AIUB, SP3-d)
  and GFZ (SP3-c) for 2026 day-of-year 120 (2026-04-30), GPS week
  2416, frame IGc20, GPS time, 5-minute grid:
  `COD0OPSFIN_20261200000_01D_05M_ORB.SP3.gz` and
  `GFZ0OPSFIN_20261200000_01D_05M_ORB.SP3.gz` from the IGS product directory
  for week 2416 (for example `ftp://igs.gnsswhu.cn/pub/gps/products/2416/`).
- **Trim:** each keeps its header verbatim (the first line still gives 289
  epochs) and only the 11 epochs 09:45 through 12:15 GPST that fall on a
  15-minute grid, for the eight GPS satellites G02, G03, G04, G05, G09, G17,
  G25 and G31. No value was altered.
- **Committed files:**
  - COD: 7227 bytes, SHA-256
    `f3ad3f637134651d086815345f3e5f531a9dbacb6f739b7dddf664e0ab3a1795`
  - GFZ: 9805 bytes, SHA-256
    `9e50edc53ac42791923fd71c39b49a97bf516084f1d2b1dcb260685d2a8f11cc`
- **Used by:** the multi-center SP3 combination test in `src/sp3/combine.rs`,
  against `IGS0OPSFIN_20261200945_02H30M_15M_ORB.SP3`.

## `made_up_center_20261200945_02H30M_15M.sp3`

- **Derived from:** `IGS0OPSFIN_20261200945_02H30M_15M_ORB.SP3` above.
- **Change:** `fixtures-generators/sp3_third_center/made_up_center.py` keeps the
  eight satellites of the CODE and GFZ files, moves each position by a made-up
  displacement of 15 mm and adds a made-up 17 ns to each clock. The file is not a
  product of an analysis center.
- **Committed file:** 8104 bytes, SHA-256
  `bb70e8960b63ea461c7d5b3eaa5f737f60d94bc3aa1dd56d8154ef1778b72e8e`.
- **Used by:** the merge tests in `src/sp3/combine.rs`, as the third source.

## `IGS0OPSFIN_20261330000_03H_15M_ORB.SP3`

- **Upstream product:** IGS final GPS orbits for 2026 day-of-year 133
  (2026-05-13), GPS week 2418, SP3-c, frame IGc20, 15-minute grid,
  `https://igs.bkg.bund.de/root_ftp/IGS/products/2418/IGS0OPSFIN_20261330000_01D_15M_ORB.SP3.gz`.
- **Trim:** the header and the first 13 epochs, 00:00 through 03:00 GPST (the
  first line gives 13), then `EOF`.
- **Content:** 32 GPS satellites.
- **Committed file:** 35458 bytes, SHA-256
  `94f130b471882c99e7b38fcd32e7fe175a2dd47c8608ad6e779c44518a42abab`.
- **Used by:** the ZIM2 decimeter PPP arc test (`tests/ppp_decimeter_arc.rs`),
  among others.

## `IGS0OPSULT_20261311800_02D_15M_ORB_2245_0415.SP3`

- **Upstream product:** IGS ultra-rapid GPS orbits issued 2026-05-11 18:00
  (2026 day-of-year 131), GPS week 2418, SP3-c, frame IGc20, 15-minute grid,
  `https://igs.bkg.bund.de/root_ftp/IGS/products/2418/IGS0OPSULT_20261311800_02D_15M_ORB.SP3.gz`.
  The fitted half ends at 2026-05-12 18:00; the predicted half follows.
- **Trim:** the header unchanged (it still gives the full product's start
  epoch and 192 epochs), then the 23 epochs from 2026-05-12 22:45 through
  2026-05-13 04:15 GPST verbatim, then `EOF`.
- **Content:** 32 GPS satellites; every record carries the orbit and clock
  prediction flags.
- **Committed file:** 61698 bytes, SHA-256
  `ae3420789b7b830c2fe571c98989c6ac212f1f60d259f1b9d5e7bc43ae6f6606`.
- **Used by:** the orbit scoring tests (`tests/orbit_scoring.rs`), which score
  its predictions 6 to 9 hours past the 18:00 cut-off against
  `IGS0OPSFIN_20261330000_03H_15M_ORB.SP3`, and the Orekit frame oracle
  (`fixtures-generators/orekit_lof_oracle`).

## `IGS0OPSULT_20261791200_02D_15M_ORB_G01_G03_2130_0530.SP3`

- **Upstream product:** IGS ultra-rapid GPS orbits and clocks starting
  2026-06-28 12:00 (2026 day-of-year 179), GPS week 2425, SP3-c, frame IGc20,
  15-minute grid,
  `https://igs.bkg.bund.de/root_ftp/IGS/products/2425/IGS0OPSULT_20261791200_02D_15M_ORB.SP3.gz`
  (decompressed 505154 bytes, SHA-256
  `3a7348d8fdb269ba109df3293f47fe2bdf6b03acc585638be540eb1fc03b274e`).
  The fitted half ends at 2026-06-29 12:00; the predicted half follows.
- **Trim:** the header unchanged (it still gives the full product's start
  epoch, 192 epochs and 32 satellites), then the 33 epochs from 2026-06-28
  21:30 through 2026-06-29 05:30 GPST with the G01 and G03 records verbatim,
  then `EOF`:

  ```sh
  awk 'BEGIN{h=1}
    /^\*  /{h=0; k=($0>="*  2026  6 28 21 30  0.00000000" &&
                     $0<="*  2026  6 29  5 30  0.00000000"); if(k)print; next}
    h{print; next} /^EOF/{print; next} k && /^PG0[13] /{print}' <decompressed>
  ```

- **Content:** G01 and G03 position and clock records, all inside the fitted
  half, so none carries a prediction flag.
- **Committed file:** 7748 bytes, SHA-256
  `ba48f62490f529fc78ae58afe90e77dc6c0eac97db8b3f17398bc091f49ab10e`.
- **Used by:** the broadcast parameter fit tests (`tests/broadcast_fit.rs`),
  which fit LNAV and CNAV sets to it and compare them with the G01 and G03
  records of `../nav/BRD400DLR_S_20261800000_01H_MN_trim.rnx`.

## `IGS0OPSULT_20261320000_02D_15M_ORB_2145_0415.SP3`

- **Upstream product:** IGS ultra-rapid GPS orbits issued 2026-05-12 00:00
  (2026 day-of-year 132), GPS week 2418, SP3-c, frame IGc20, 15-minute grid,
  `https://igs.bkg.bund.de/root_ftp/IGS/products/2418/IGS0OPSULT_20261320000_02D_15M_ORB.SP3.gz`.
- **Trim:** the header unchanged (it still gives the full product's start
  epoch and 192 epochs), then the 27 epochs from 2026-05-12 21:45 through
  2026-05-13 04:15 GPST verbatim, then `EOF`.
- **Content:** 32 GPS satellites; the records through 2026-05-12 23:45 are
  fitted, those from 2026-05-13 00:00 carry the orbit and clock prediction
  flags.
- **Committed file:** 72194 bytes, SHA-256
  `ba7cb498fbb109d724ddf059033210abd37ceef1771e66f0e4f6b2b2e480c115`.
- **Used by:** the orbit scoring tests (`tests/orbit_scoring.rs`), which take
  the prediction origin from its flags and score its predictions up to 3
  hours out against `IGS0OPSFIN_20261330000_03H_15M_ORB.SP3`, and the Orekit
  frame oracle (`fixtures-generators/orekit_lof_oracle`).

## `GRG0OPSULT_20261880600_02D_05M_ORB_C19_C23_E02_E05_1500_1730.SP3`

- **Upstream product:** `GRG0OPSULT_20261880600_02D_05M_ORB.SP3.gz`, the
  CNES/CLS ultra-rapid GPS, BeiDou and Galileo orbits issued 2026-07-07 06:00
  (2026 day-of-year 188), SP3-c, frame IGS20, 5-minute grid. The trim is
  described in the file's own `/*` comment lines.
- **Trim:** BeiDou C19 through C23 and Galileo E02 through E05, 31 epochs from
  2026-07-08 15:00 through 17:30 GPST; the header lists only those nine
  satellites and gives 31 epochs.
- **Committed file:** 18831 bytes, SHA-256
  `c2ed729dd53502c514d3a0d537525b7fa1ae4920a0c12f35f5ce4525a2f17c09`.

## `GRG0OPSULT_20261880600_02D_05M_ORB_E03_E10_1300_1430.SP3`

- **Upstream product:** the same ultra-rapid product, from the CDDIS product
  directory for GPS week 2426, as the file's `/*` comment lines state.
- **Trim:** Galileo E03 through E10, 19 epochs from 2026-07-08 13:00 through
  14:30 GPST; the header lists only those eight satellites and gives 19
  epochs.
- **Committed file:** 10683 bytes, SHA-256
  `0b2e752b8d69800cd1ef9b774d4d5879e2df049d776a14d8d228338d11b15245`.
- **Used by:** the real RTCM Galileo broadcast test
  (`tests/rtcm_galileo_real.rs`); the C19-C23/E02-E05 trim above is used by
  the real RTCM multi-GNSS broadcast tests (`tests/rtcm_multignss_real.rs`).

## `qzu24263_06_J02_J04_J08_1500_1900.sp3`

- **Upstream product:** `qzu24263_06.sp3`, the QZSS ultra-rapid orbit (QZU)
  from the public QZSS (Cabinet Office) archive, GPS week 2426 day 3, issue
  06, SP3-c, 15-minute grid, as the file's `/*` comment lines state.
- **Trim:** QZSS J02, J03, J04 and J08, 17 epochs from 2026-07-08 15:00
  through 19:00 GPST; the header lists only those four satellites and gives
  17 epochs.
- **Committed file:** 6836 bytes, SHA-256
  `cdb11b70669891ccb0e8cd7e3ad9a41d49a7409051dfc8e574e7a516fefe7a83`.
- **Used by:** the real RTCM multi-GNSS broadcast tests
  (`tests/rtcm_multignss_real.rs`).

## `trimmed_go_static.sp3`

- **Derived from:** `GRG0MGXFIN_20201760000_01D_15M_ORB.SP3` above.
- **Content:** a hand-assembled SP3-c file (agency and data-used fields
  `TEST`) with the source's position and clock records for G08, G10, G16,
  G18, G20, G21, G26 and G27 at the thirteen epochs 10:30 through 13:30 GPST
  on 2020-06-24. The values are the source's, each record its first 60
  columns; one record (G26 at 12:15) has its clock field one column left of
  the source's. The file ends at the last record, without `EOF`. It first held
  the five epochs 11:45 through 12:45; the eight around them were added from
  the source because the position interpolator takes eleven nodes (RTKLIB
  pephpos's `NMAX + 1`), and a query near 12:00 selects 10:30 through 13:00.
  Its 22-line SP3 header follows RTKLIB `readsp3h`; shorter headers make that
  reader consume body rows while seeking the fixed header end and omit leading
  epochs.
- **Committed file:** 7668 bytes, SHA-256
  `fd0aa5e7047b67b41a567e1d8f9307b3d28af448dd5cf288098fc1300358c6ea`.
- **Used by:** `tests/go_fixture_parity.rs` and the static-positioning tests.

## `degenerate_coincident_5sat.sp3`

Hand-written, not a redistributed product: five GPS satellites placed at one
ECEF point at eleven 15-minute epochs, 00:00 through 02:30 GPST on 2020-06-24,
for the rank-deficient geometry path. Eleven is the node count the position
interpolator takes (RTKLIB pephpos's `NMAX + 1`), so every epoch is served.

## `COM17733.EPH`

- **Product:** AIUB's short-name CODE MGEX final orbit and clock product for
  2014-01-01 (GPS week 1773 day 3), the first file of that series,
  `https://www.aiub.unibe.ch/download/CODE_MGEX/CODE/2014/COM17733.EPH.Z`
  (180457 bytes, MD5 `da78d9c99ea809e758681970af0a5a01` as AIUB's
  `full_listing.csv` states it, SHA-256
  `df81f0a137ff32664f07cfc6fb92f0895a35b7ce4a07d3b2b67a06b77f03467f`),
  fetched 2026-09-24 and committed decompressed and otherwise verbatim.
- **Content:** SP3-c, agency `AIUB`, 97 epochs at 15-minute spacing,
  2014-01-01 00:00 through 2014-01-02 00:00 GPST; 70 satellites; position
  and clock records only.
- **Committed file:** 418640 bytes, SHA-256
  `0f89bb5f77fc0b89edcd0cf6bd678aa2398b3ed5094d6be4d960795747c31f11`.
- **Used by:** `tests/code_legacy_products.rs`, exact validation against the
  catalog identity of the first 15-minute short-name day.

## `COM19610.EPH`

- **Product:** AIUB's short-name CODE MGEX final orbit and clock product for
  2017-08-06 (GPS week 1961 day 0), the first 5-minute file of that series,
  `https://www.aiub.unibe.ch/download/CODE_MGEX/CODE/2017/COM19610.EPH.Z`
  (620423 bytes, MD5 `6695cd7626ac771f8a3e4e084c0c8181` as AIUB's
  `full_listing.csv` states it, SHA-256
  `6d54f725c402ff1fa77142021b53b10d535c5f54af902e2cc643a455f68c5644`),
  fetched 2026-09-24 and committed decompressed and otherwise verbatim.
- **Content:** SP3-c, agency `AIUB`, 289 epochs at 5-minute spacing,
  2017-08-06 00:00 through 2017-08-07 00:00 GPST; 82 satellites; position
  and clock records only.
- **Committed file:** 1456172 bytes, SHA-256
  `3a176513a13d695f16e213bb34ff78979bd295784311f464859e74ae039f0ba2`.
- **Used by:** `tests/code_legacy_products.rs`, exact validation against the
  catalog identity of the first 5-minute short-name day.

## `COD16792_1030_1330.EPH`

- **Upstream product:** the CODE final orbit product for 2012-03-13 (GPS week
  1679 day 2), SP3-c, frame IGS08, GPS time, 15-minute grid, 56 satellites:
  `https://www.aiub.unibe.ch/download/CODE/2012/COD16792.EPH.Z` (132685
  bytes, SHA-256
  `5329014633a3aea4184fa41bf53be90cfbfa78273be8222e6ddcbc66ac051162`;
  decompressed 332354 bytes, SHA-256
  `5b0cf4d9ac73739eb588d3cf6e86faffe730e47ed82185e5dbb1ee7584237873`),
  fetched 2026-12-18.
- **Trim:** kept the header verbatim (the first line still gives 96 epochs
  and the satellite list all 56 satellites), the 13 epochs 10:30 through
  13:30 GPST, and in them only the position records of the twelve GPS
  satellites G01, G03, G04, G06, G08, G09, G10, G25, G26, G27, G30 and G32,
  then `EOF`. No value was altered.
- **Committed file:** 11278 bytes, SHA-256
  `d90bafc9e3e7670366e4ec02b7b921856a031b52fdce77357dba14228204048a`.
- **Used by:** `tests/eclipse_season_published.rs`, the beta angles of twelve
  GPS satellites on 2012-03-13 against the values Dilssner et al. (2012)
  publish, and the eclipse seasons of their orbital planes.

## `COD0OPSFIN_20250151030_03H_15M_ORB_G04.SP3`, `COD0OPSFIN_20250621030_03H_15M_ORB_G04_G18.SP3`

- **Upstream products:** the CODE final orbit products for 2025 day-of-year
  015 (2025-01-15, GPS week 2349) and 062 (2025-03-03, GPS week 2356), SP3-d,
  GPS time, 5-minute grid, 82 satellites:
  `https://www.aiub.unibe.ch/download/CODE/2025/COD0OPSFIN_20250150000_01D_05M_ORB.SP3.gz`
  (640940 bytes, SHA-256
  `a4ae6a1cc0b5ba7cdab816979f572fdf7a8cdd4cfd3577b7b1863621dfe7e921`;
  decompressed 1456333 bytes, SHA-256
  `591deb2f9096c088b0428fe0138d5bc07ecec9f7a97ffb50afe721fa3fc9f1cb`) and
  `https://www.aiub.unibe.ch/download/CODE/2025/COD0OPSFIN_20250620000_01D_05M_ORB.SP3.gz`
  (641981 bytes, SHA-256
  `777b331221d44f84b5c046882e9564448313915b761d7e051b9dfa28b263c2fd`;
  decompressed 1456333 bytes, SHA-256
  `ac1e1f15a78678de0d2f8573c35e8e56758482ddd46f46a262c253ae9cc7c180`),
  fetched 2026-12-18.
- **Trim:** each keeps its header verbatim (the first line still gives 289
  epochs and the satellite list all 82 satellites) and only the 13 epochs
  10:30 through 13:30 GPST that fall on a 15-minute grid, with the position
  records of G04 (day 015) and of G04 and G18 (day 062), then `EOF`. No value
  was altered.
- **Committed files:**
  - day 015: 2716 bytes, SHA-256
    `38a45d5ef9c52fbc909abdbbef07c3843153e7057667984af6bca0dff1e7e1c0`
  - day 062: 3509 bytes, SHA-256
    `c921b15e42f466557abb25c71c5ce663086e96ac142e8bd9bce0e654a5848482`
- **Used by:** `tests/eclipse_season_published.rs`, the eclipse season of SVN
  G074 (PRN G04) in January 2025 and the near-zero beta of SVN G075 (PRN G18)
  on 3 March 2025 that Montenbruck et al. (2026) report.

## `go_static_accuracy_a.sp3` through `go_static_accuracy_d.sp3`

- **Derivation:** written by
  `fixtures-generators/rtklib_sp3_oracle/generate.sh` from
  `trimmed_go_static.sp3`. Each copy sets the first `%f` line's position and
  clock bases and gives every P record x, y, z and clock accuracy exponents
  derived from the record's position in the file. The rule and the bases are
  in the generator's README. The `a` copy also replaces G16's clock at the
  seventh epoch with `999999.999999` and G18's clock at the eighth with
  `0.000000`.
- **Content:** SP3-c, 13 epochs at 15-minute spacing, 2020-06-24 10:30
  through 13:30 GPST; the eight GPS satellites of `trimmed_go_static.sp3`.
- **`go_static_accuracy_a.sp3`:** 9020 bytes, SHA-256
  `e8db67dd5aa81dfc64cdb6406699c9304a41d8ba724becc9f32d08b0ee547613`.
- **`go_static_accuracy_b.sp3`:** 9020 bytes, SHA-256
  `178e639f5ae5234810076b5827c40de45e40b004d77d7e6f4e9915913cff7813`.
- **`go_static_accuracy_c.sp3`:** 9020 bytes, SHA-256
  `c34141880d891e70fb9a006932fa9adcf4fa14518025f97bd4800066247ccc7d`.
- **`go_static_accuracy_d.sp3`:** 9020 bytes, SHA-256
  `7447b2320fe5ee4b70e29889c71f7c28b5842e6009492e7974811c2cb52ae637`.
- **Used by:** `tests/rtklib_sp3_node_oracle.rs`, the RTKLIB `pephpos` and
  `peph2pos` variance comparisons.

## `GAP_G01_0055_20201760000_05M.sp3`

- **Derivation:** written by
  `fixtures-generators/rtklib_sp3_oracle/generate.sh` from
  `GRG0MGXFIN_20201760000_01D_15M_ORB.SP3`. It keeps the G01 and G02 records
  of the first 13 epochs and relabels those epochs on a 300 s grid from
  2020-06-24 00:00 through 01:00 GPST. G01's record at 00:55 has zero
  coordinates and the `999999.999999` missing clock, so G01 is absent there
  alone. The header lists the two satellites, the epoch count and the 300 s
  interval, sets the first `%f` line's bases to 1.25 and 1.025, and every
  other P record carries x, y, z and clock accuracy exponents derived from its
  epoch index and satellite number. The rule is in the generator's README.
- **Content:** SP3-c, 13 epochs at 300 s; G02 at every epoch and G01 at 12.
- **Committed file:** 3606 bytes, SHA-256
  `083281c8037dce4671c645c42854fb8598d9e11e0c0a497ca222626ae73e28d8`.
- **Used by:** `tests/rtklib_sp3_node_oracle.rs`, the satellite-arc selection
  beside a one-record outage against RTKLIB `pephpos` and `peph2pos`.

## `IGS0OPSFIN_20240040000_01D_15M_ORB_G03_G04_G05.SP3`, `IGS0OPSFIN_20240050000_01D_15M_ORB_G03_G04_G05.SP3`, `IGS0OPSFIN_20240060000_01D_15M_ORB_G03_G04_G05.SP3`

- **Upstream products:** IGS final GPS orbits for 2024 day-of-year 004, 005
  and 006 (2024-01-04 to 2024-01-06), GPS week 2295, SP3-c, frame IGS20, GPS
  time, 15-minute grid, from
  `https://igs.bkg.bund.de/root_ftp/IGS/products/2295/`:
  - `IGS0OPSFIN_20240040000_01D_15M_ORB.SP3.gz`, SHA-256
    `798447aec712e7173e536bee83f02b8643ca7bdf797d59143615623e663d6624`
  - `IGS0OPSFIN_20240050000_01D_15M_ORB.SP3.gz`, SHA-256
    `7735dcd71e890e054ac821a14c8fb7839af8b58f6cc044f314eb1e355369e279`
  - `IGS0OPSFIN_20240060000_01D_15M_ORB.SP3.gz`, SHA-256
    `1250b07853302aca0285ea3041f09a748a60e79859c891d4bbe532e89065353f`
- **Trim:** decompressed; every line kept except the position records of
  satellites other than G03, G04 and G05. The header is verbatim and still
  lists 31 satellites; all 96 epochs remain. No value was altered.

  ```sh
  awk '/^P/ { if ($0 ~ /^PG0[345]/) print; next } { print }'
  ```

- **Content:** G03 (SVN69) was repositioned on 2024-01-05. NANU 2023075
  (`https://www.navcen.uscg.gov/sites/default/files/gps/nanu/2023/2023075.nnu`)
  forecast the delta-V outage for 07:45 to 19:45 UTC, and NANU 2024001
  (`https://www.navcen.uscg.gov/sites/default/files/gps/nanu/2024/2024001.nnu`)
  states the satellite was unusable from 07:48 to 12:31 UTC. The day-005
  product holds G03's orbit from 00:00 through 09:00 GPST and the missing
  value from 09:15 on, with no clock all day and no maneuver flag; days 004
  and 006 hold it at every epoch. G04 and G05 are complete on all three days.
- **Committed files:**
  - day 004: 27746 bytes, SHA-256
    `7c5d32dda87a1bbf71cbd25c663bb0c5f9f688a1d85026d084b0cb7ccf649b21`
  - day 005: 26566 bytes, SHA-256
    `392a2a8f7b6efd5161447de7806ebc9c187ccac7ff1f27d8c54487fc9c3dc46f`
  - day 006: 27746 bytes, SHA-256
    `d5066d7ba4b13c6a491605e608cf7b1edab1cd6f306f451eb0dfc9983bd19dd0`
- **Used by:** the satellite event tests in `src/satellite_events/tests.rs`.

## `GFZ0OPSRAP_20263540000_01D_05M_ORB_E14_E18.SP3`

- **Upstream product:** `GFZ0OPSRAP_20263540000_01D_05M_ORB.SP3.gz`, the GFZ rapid
  orbit product for 2026 day-of-year 354 (2026-12-20), GPS week 2450, 5-minute
  grid, GPS time.
- **Source:** the public archive of GFZ,
  `https://isdc-data.gfz.de/gnss/products/rapid/w2450/`, retrieved 2026-12-24
  without an account.
- **Terms:** CC BY 4.0, `https://creativecommons.org/licenses/by/4.0/`.
  Cite: Maennel, B.; Brandt, A.; Nischan, T.; Brack, A.; Sakic, P.;
  Bradke, M. (2020): GFZ rapid product series for the IGS. GFZ Data Services.
  `https://doi.org/10.5880/GFZ.1.1.2020.003`
- **Upstream file:** SHA-256 of the `.gz`
  `a481cdd7e3ac09442b02b67bad42c2f502aa49477ea29f10b078b8a2abca72ab`, decompressed
  `fffcefcb549de6040062343a893533a31ce5dc7d21787485ee0493fb47d05a78`
- **Trim:** decompressed; every line kept except the position records of
  satellites other than E14 and E18. The header is verbatim and still lists 83
  satellites; all 289 epochs remain. No value was altered.

  ```sh
  awk '/^P/ { if ($0 ~ /^PE1[48]/) print; next } { print }'
  ```

- **Content:** GSAT0202 (E14) and GSAT0201 (E18) with eccentricities of 0.1703
  and 0.1702, after both passed 0.17.
- **Committed file:** 72050 bytes, SHA-256
  `dd98bb16bc57ba37dfff1a4b8c593830e2387dbd513ce96eed5e257be0bf9ac4`
- **Used by:** `tests/sp3_continuity.rs`.
