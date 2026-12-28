# IGS ERP version 2 fixture provenance

Published IGS ERP version 2 files across Analysis Centers and conventions (`UT1-UTC`, `UT1-TAI`, `LOD`), one made-up file with `UT1R-UTC` and `LODR`, plus compiled reference fixtures for RTKLIB `readerp`/`geterp` and IERS Conventions (2010) Chapter 8 `RG_ZONT2.F`/`FUNDARG.F`.

## `IGS0OPSFIN_20240350000_07D_01D_ERP.ERP`

- **Upstream source:** BKG IGS product archive `https://igs.bkg.bund.de/root_ftp/IGS/products/2300/IGS0OPSFIN_20240350000_07D_01D_ERP.ERP.gz` (decompressed verbatim), published 2024-03-15, fetched 2026-12-19.
- **Contents:** IGS final ERP v2 for GPS week 2300 (MJD 60344.50–60350.50), `UT1-UTC`, `LOD`, rates, sigmas, `dpsi`/`deps`.
- **Committed file:** 1173 bytes, SHA-256 `96e5dad5bfc7dba29a55b57f2672571320179afe70e42a442044309faa90098e`.

## `GFZ0OPSFIN_20240350000_07D_01D_ERP.ERP`

- **Upstream source:** GFZ ISDC archive `https://isdc-data.gfz.de/gnss/products/final/w2300/GFZ0OPSFIN_20240350000_07D_01D_ERP.ERP.gz` (decompressed verbatim), published 2024-02-14, fetched 2026-12-19.
- **Contents:** GFZ final ERP v2 for GPS week 2300 (MJD 60344.50–60350.50), `UT1 -TAI`, `LOD`, rates, sigmas.
- **Committed file:** 1081 bytes, SHA-256 `eb95ccb3af6f33808a117ef996925cc3c2e14dc17996beaab6adc7265cfd503a`.

## `COD0OPSFIN_20240350000_01D_01D_ERP.ERP`

- **Upstream source:** AIUB CODE archive `https://www.aiub.unibe.ch/download/CODE/2024/COD0OPSFIN_20240350000_01D_01D_ERP.ERP.gz` (decompressed verbatim), published 2024-02-09, fetched 2026-12-19.
- **Contents:** CODE 3-day final ERP v2 for DOY 035, 2024 (MJD 60343.00–60346.00 at 0.5-day cadence), `UT1UTC`, `LOD`, correlations (`C-XY`, `C-XT`, `C-YT`), `DPSI`/`DEPS` and sigmas.
- **Committed file:** 1631 bytes, SHA-256 `0e0faa3d4882e4ef5725333bb7d2c071f16e804f160f4b1406c91b31ac64e978`.

## `ESA0OPSFIN_20240350000_07D_01D_ERP.ERP`

- **Upstream source:** ESA Navigation Support Office `https://navigation-office.esa.int/products/gnss-products/2300/ESA0OPSFIN_20240350000_07D_01D_ERP.ERP.gz` (decompressed verbatim), published 2024-02-16, fetched 2026-12-19.
- **Contents:** ESA final ERP v2 for GPS week 2300 (MJD 60344.50–60350.50), `UT1UTC`, `LOD`, rates, sigmas.
- **Committed file:** 1112 bytes, SHA-256 `248ac1e1d9ee52679b012db2e8fc83a7d846cd9f66c837b9be7277fb64cf361d`.

## `made_up_ut1r_10007.erp`

- **Generator:** `fixtures-generators/erp_made_up_ut1r/made_up_ut1r.py`, from `igs10007.erp` and the zonal tides of `iers_rg_zont2_oracle.json` for its days.
- **Contents:** ERP v2 (MJD 51244.50–51250.50) with `UT1R-UTC` and `LODR` columns: `UT1-UTC` and `LOD` of the IGS file less the zonal tides with periods under 35 days, moved from 12:00 TT to the epochs at 12:00 UTC. The counts, sigmas and correlations are made up. The file is not a product of an analysis center.
- **Committed file:** 1061 bytes, SHA-256 `eb08c11b5ad5187f9e87d71a0739aa0cde38fed3587cfdb427214b33eb3f54a6`.

## `igs10007.erp`

- **Upstream source:** SOPAC IGS archive `http://garner.ucsd.edu/pub/products/1000/igs10007.erp.Z` (decompressed verbatim), GPS week 1000 (1999-03-07 to 1999-03-13), fetched 2026-12-19.
- **Contents:** IGS final ERP v2 (MJD 51244.50–51250.50) with full `UT1-UTC` and `LOD` columns for the same week as `made_up_ut1r_10007.erp`.
- **Committed file:** 1190 bytes, SHA-256 `e23aa8cca20a1d96393372ca3f19dddcf669f1528a1ce865c0fc9aee9fe9c1cc`.

## `rtklib_erp_oracle.json`

- **Generator:** `fixtures-generators/generate_rtklib_erp.sh` against RTKLIB demo5 commit `75a2e56275485b21a67bd35bc94bbeb8936e1a74` with `-std=gnu99 -O2 -ffp-contract=off -fno-fast-math` and portable `libm 0.2.16`.
- **Committed file:** 14995 bytes, SHA-256 `7ceeaf4dee9d3f23411604934a473f040dd4da89f3bca07c57f552a3b5e41556`.

## `iers_rg_zont2_oracle.json`

- **Generator:** `fixtures-generators/generate_iers_zonal_tides.sh` against pinned IERS Conventions (2010) Chapter 8 `RG_ZONT2.F` (revision 2011-12-20, SHA-256 `5aab78a0bb47f3ccb363a707b9aa6db8433aacd73038d5e15b631c592bcb9b0f`) and `FUNDARG.F` (revision 2010-02-25, SHA-256 `18263cbb1289e222e6ee6e59d52beb343eb77a63ed3212e4f05a4c85d475ae78`), compiled with `gfortran -O0 -ffp-contract=off -std=legacy -w` and `cc -O2 -ffp-contract=off` and linked to portable `libm 0.2.16`.
- **Committed file:** 4692 bytes, SHA-256 `9330ae29f4f2eaa429e45119147217878c8e5908e9ac8ac4a71f3221148e5c2a`.
