# BeiDou civilian and NavIC L1 navigation records

`beidou.rnx` contains D1 and CNV1/2/3 from C19 (MEO) and C38 (IGSO),
and D2 from C59 (GEO), at 2026-01-04 00:00:00 BDT. The two-line header
describes the excerpt. Optional right padding was removed.

- [DLR BRD4, 2026 day 004](https://igs.bkg.bund.de/root_ftp/IGS/BRDC/2026/004/BRD400DLR_S_20260040000_01D_MN.rnx.gz)
- SHA-256 of the compressed source: `f5e9c7a609e5006900294d7acc795376f0497f8774de79ec205b76f2a0552798`
- DLR BRD4 days 2025-355 and 2026-004 contained no NavIC L1 ephemerides or
  BeiDou GEO civilian ephemerides for C59. The format limits CNV3 to MEO/IGSO.

`navic.rnx` is synthetic. It follows [RINEX 4.02 Table A31](https://files.igs.org/pub/data/format/rinex_4.02.pdf#page=112)
with representative elements from Table A32, nonzero axis and mean-motion
rates, and the three populated delay fields for RSF 1.
