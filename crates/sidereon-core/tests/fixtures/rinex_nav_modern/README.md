# BeiDou civilian and NavIC L1 navigation records

`beidou.rnx` contains D1 and CNV1/2/3 from C19 (MEO) and C38 (IGSO),
and D2 from C59 (GEO), at 2026-01-04 00:00:00 BDT. The header
describes the excerpt. Optional right padding was removed.

- [DLR BRD4, 2026 day 004](https://igs.bkg.bund.de/root_ftp/IGS/BRDC/2026/004/BRD400DLR_S_20260040000_01D_MN.rnx.gz)
- SHA-256 of the compressed source: `f5e9c7a609e5006900294d7acc795376f0497f8774de79ec205b76f2a0552798`
- DLR BRD4 days 2025-355 and 2026-004 contained no NavIC L1 ephemerides or
  BeiDou GEO civilian ephemerides for C59. The format limits CNV3 to MEO/IGSO.

`navic.rnx` is synthetic. It follows [RINEX 4.02 Table A31](https://files.igs.org/pub/data/format/rinex_4.02.pdf#page=112)
with representative elements from Table A32, nonzero axis and mean-motion
rates, and the three populated delay fields for RSF 1.

`orekit.tsv` contains ECEF position, velocity and the two clock terms at
−600, 0 and +600 seconds from the RINEX ephemeris epoch. That epoch is at
the start of a week in both systems. Orekit's NavIC L1 parser assigns RINEX
IODEC to the ephemeris time. The reference uses the RINEX clock epoch
as Toec. Orekit computes NavIC mean motion with A0, whereas Appendix A
uses the time-varying axis. Its relativistic term uses the ECEF position
and velocity. `icd.tsv` contains the Appendix A and B and BeiDou
equation 7-3 values with the respective semi-major axes.

`precise.tsv` contains the C19/C38 position and clock at 00:00, 00:05 and
00:10 GPST from the [CODE MGEX final SP3](https://www.aiub.unibe.ch/download/CODE_MGEX/CODE/2026/COD0MGXFIN_20260040000_01D_05M_ORB.SP3.gz).
The compressed source SHA-256 is
`2790298f8f81467c938473bc8af4a35531c13e375f72674b5c09a95d07019a33`.
The SP3 positions are center-of-mass coordinates. The satellite clocks
use the precise product's datum. The broadcast model refers to the
antenna phase center and B3I.

`station.tsv` contains observed C1P and C5P pseudoranges and the RINEX
header position for Nicosia station NICO00CYP at 00:00 GPST on 2026-01-04.
The [EPN observation source](https://epncb.oma.be/pub/RINEX/2026/004/NICO00CYP_R_20260040000_01D_30S_MO.crx.gz)
is CC BY 4.0. SHA-256 for bytes 0–65535 of the compressed source is
`a950784a409cf67e12a9503b671369dbb05cece7ff93e479c1cb2f6a9fde23c8`.
`station.rnx` contains the corresponding CNV1 records from DLR BRD4.
