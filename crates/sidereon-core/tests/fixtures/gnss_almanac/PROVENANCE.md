# GNSS almanac fixture provenance

Real published SEM (`.al3`) and YUMA (`.alm`) almanac files and the compiled RTKLIB `alm2pos` bit-exact reference fixture.

## `navcen_2026_w402.al3`

- **Upstream source:** US Coast Guard Navigation Center (NAVCEN) current GPS SEM almanac, `https://www.navcen.uscg.gov/sites/default/files/gps/almanac/current_sem.al3`, fetched 2026-12-19.
- **Contents:** 32 GPS satellites, GPS week 2450 (mod-1024 week `402`), time of applicability `147456` s.
- **Committed file:** 7091 bytes, SHA-256 `d2bad0b6fa5e3fa569dd53a1b2566acbc0b9efebd1645932c12d77ca32ba1149`.

## `navcen_2026_w402.alm`

- **Upstream source:** US Coast Guard Navigation Center (NAVCEN) current GPS YUMA almanac, `https://www.navcen.uscg.gov/sites/default/files/gps/almanac/current_yuma.alm`, fetched 2026-12-19.
- **Contents:** 32 GPS satellites, GPS week 2450 (mod-1024 week `402`), time of applicability `147456.0000` s (matching epoch of `navcen_2026_w402.al3`).
- **Committed file:** 19008 bytes, SHA-256 `e8c2bf94b04e2026a35b123ca55537f634d3da24531a38be779b32cb35f10963`.

## `qzss_q2024155.alm`

- **Upstream source:** Cabinet Office, Government of Japan, QZSS archive API `https://sys.qzss.go.jp/dod/api/get/almanac?id=q2024155.alm`, published 2024-06-03 (DOY 155, 2024), fetched 2026-12-19.
- **Contents:** 4 QZSS satellites (PRNs 194, 195, 196, 199), GPS week 2317 (mod-1024 week `269`), time of applicability `348160.0000` s, 5-bit QZSS health word `001`.
- **Committed file:** 2291 bytes, SHA-256 `c0afe3452fca65d3cae1e5630763047512f3e405ec3a9bdf1765bd549caa2168`.

## `qzss_qg2024155.alm`

- **Upstream source:** Cabinet Office, Government of Japan, QZSS archive API `https://sys.qzss.go.jp/dod/api/get/almanac?id=qg2024155.alm`, published 2024-06-03 (DOY 155, 2024), fetched 2026-12-19.
- **Contents:** Combined GPS (PRNs 02–32) and QZSS (PRNs 194, 195, 196, 199) YUMA almanac, GPS week 2317 (mod-1024 week `269`).
- **Committed file:** 20023 bytes, SHA-256 `9c1f7d416ba45d6c52e482b5e6752733dd4646ed5844dfbb015a810a550f8da0`.

## `rtklib_alm2pos_oracle.json`

- **Generator:** `fixtures-generators/generate_rtklib_almanac.sh` against RTKLIB demo5 commit `75a2e56275485b21a67bd35bc94bbeb8936e1a74` with `-std=gnu99 -O2 -ffp-contract=off -fno-fast-math` and portable `libm 0.2.16`.
- **Committed file:** 15286 bytes, SHA-256 `8a08a452e939e5b857ecdb1434e5076c71e7c7f3545f0496b0d95812cff7be1f`.
