# Code bias files

| File | Source |
|---|---|
| `made_up_osb_202606.bia` | Made-up absolute code biases of GPS, GLONASS and Galileo satellites in Bias-SINEX 1.00. One line holds a byte that is not UTF-8 |
| `made_up_osb_202606.bia.gz` | The file above, compressed with `gzip -n -9` |
| `made_up_p1c1_202606.dcb` | Made-up P1-C1 code biases of satellites and receivers in the layout of the monthly files of CODE |
| `GPS_20261330000_01D_OSB.BIA` | GPS code biases of 2026-05-13, computed from observations of the IGS station BRUX |

`fixtures-generators/code_bias/made_up.py` writes the made-up files. Every number in
them is a formula of the satellite, the signal and the station.

`fixtures-generators/code_bias/from_observations.py` writes
`GPS_20261330000_01D_OSB.BIA`:

- **Input:** `BRUX00BEL_R_20261330000_01D_30S_MO.crx.gz` of the International GNSS
  Service (IGS), from
  `https://igs.bkg.bund.de/root_ftp/IGS/obs/2026/133/BRUX00BEL_R_20261330000_01D_30S_MO.crx.gz`,
  SHA-256 `d0ca9b04e89ce15e8b55decf46aee5799ee4313ddf5b97528a19d0bf1ad6ea58`.
  The data of the IGS are open under its terms of use, with attribution.
- **C1C:** the mean of C1C - C1W over the day, less the mean over the satellites.
- **C1W and C2W:** made-up values whose ionosphere-free combination is zero, as for the
  observables the IGS satellite clocks refer to.
- **Used by:** the PPP tests of station ZIM2 on the same day.

SHA-256:

```text
670f392f4966d2921fb84924a1d77f2ad1831c86bccbb71253e2f98fe77ecf3d  made_up_osb_202606.bia
138e5ca2c62fa9e173b3f8b9aaa9799e5147e57e0c56fe5e909f370d53232b35  made_up_p1c1_202606.dcb
a5e5fafcb8fc4daf9ed01d3e7d669eea2c79632a0e31c155fb5a0ae189c4ff9f  GPS_20261330000_01D_OSB.BIA
```
