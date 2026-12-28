# Files read by the cases

| File | Content |
|---|---|
| `esbc_20200625.rnx` | Observations of the station ESBC00DNK (Esbjerg, Denmark), 2020-06-25, epochs 00:00:00 and 00:00:30 GPS time, with the header of the station's file |
| `esbc_20200625.nav` | Broadcast records of the satellites in that file from the navigation files of the station, near midnight |
| `esbc_20200625_beidou.nav` | The BeiDou records of `esbc_20200625.nav` with a made-up set of BeiDou ionosphere coefficients in the header |
| `cod_20260430.sp3`, `gfz_20260430.sp3`, `igs_20260430.sp3` | Eight GPS satellites from the final orbits of CODE and GFZ and from the final combination of the IGS, 2026-04-30 09:45 to 12:15 GPS time |
| `cod_20260430_gap.sp3` | `cod_20260430.sp3` without the record of G05 at 11:00 |
| `p1c1_202606.dcb` | Made-up P1-C1 code biases in the layout of the monthly files of CODE, for June 2026 |
| `osb_gps_time.bia` | Made-up observable-specific biases of G01 to G03 in a product whose time system is GPS time |
| `osb_beidou_time.bia` | One made-up bias record in a product whose time system is BeiDou time |
| `conjunction.cdm` | The second example message of CCSDS 508.0-B-1 (conjunction data message) |

## Sources and terms

The made-up files belong to Sidereon and have its license. The others are excerpts:

| File | Producer and product | Terms |
|---|---|---|
| `esbc_20200625.rnx`, `esbc_20200625.nav`, `esbc_20200625_beidou.nav` | The Danish Agency for Climate Data, GNSS data of ESBC00DNK, Esbjerg, Denmark, EPOS ERIC, doi:10.60888/EPOS-GNSS-ESBC00DNK | CC BY 4.0 |
| `gfz_20260430.sp3` | GFZ, `GFZ0OPSFIN_20261200000_01D_05M_ORB.SP3`, GFZ final product series for the IGS, doi:10.5880/GFZ.1.1.2020.002 | CC BY 4.0 |
| `cod_20260430.sp3`, `cod_20260430_gap.sp3` | CODE (Astronomical Institute, University of Bern), `COD0OPSFIN_20261200000_01D_05M_ORB.SP3`, CODE final product series for the IGS, doi:10.48350/197025 | Terms of use of the IGS: open use with attribution |
| `igs_20260430.sp3` | International GNSS Service, `IGS0OPSFIN_20261200000_01D_15M_ORB.SP3`, final orbit combination | Terms of use of the IGS: open use with attribution |
| `conjunction.cdm` | Consultative Committee for Space Data Systems, CCSDS 508.0-B-1, June 2013 | Reasonable reuse with attribution |

The full credits are in the section "Data files of the shared cases" of `THIRD-PARTY-NOTICES.md` of the crate. A package that contains copies of
these files or of the cases carries that section too.

## Values stated in the cases

| Cases | Values | Source and terms |
|---|---|---|
| `passes/*.json` and `sgp4/*.json` with the epoch of day 184 of 2018 | The elements of the ISS, satellite 25544 | `skyfield/tests/test_earth_satellites.py` of Skyfield, copyright 2013-2018 Brandon Rhodes, MIT license |
| `tle/*.json` and `omm/*.json` | Elements of a satellite 90001 | Made up |
