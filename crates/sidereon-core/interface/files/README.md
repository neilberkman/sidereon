# Files read by the cases

| File | Content |
|---|---|
| `esbc_20200625.rnx` | Observations of the IGS station ESBC00DNK, 2020-06-25, epochs 00:00:00 and 00:00:30 GPS time, with the header of the station's file |
| `esbc_20200625.nav` | Broadcast records of the satellites in that file from the navigation files of the station, near midnight |
| `esbc_20200625_beidou.nav` | The BeiDou records of `esbc_20200625.nav` with a made-up set of BeiDou ionosphere coefficients in the header |
| `cod_20260430.sp3`, `gfz_20260430.sp3`, `jpl_20260430.sp3` | Eight GPS satellites from the final orbits of CODE, GFZ and JPL, 2026-04-30 09:45 to 12:15 GPS time |
| `cod_20260430_gap.sp3` | `cod_20260430.sp3` without the record of G05 at 10:50 |
| `cod_p1c1_202606.dcb` | Monthly P1-C1 code biases of CODE for June 2026 |
| `osb_gps_time.bia` | Records of G01 to G03 from the monthly observable-specific biases of CODE for June 2026, in GPS time |
| `osb_beidou_time.bia` | One made-up bias record in a product whose time system is BeiDou time |
| `conjunction.cdm` | The second example message of CCSDS 508.0-B-1 (conjunction data message) |
