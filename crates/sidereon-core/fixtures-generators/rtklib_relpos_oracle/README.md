# RTKLIB relative-positioning epochs

From the crate directory, set `RTKLIB_SRC` to the `src` directory of RTKLIB
demo5 at `75a2e56275485b21a67bd35bc94bbeb8936e1a74` and run
`bash fixtures-generators/rtklib_relpos_oracle/generate.sh`.
The build uses `-ffp-contract=off -fno-fast-math`, portable libm 0.2.16
and RTKLIB's scalar matrix routines.

All profiles use forward processing and the pinned `prcopt_default` with the
overrides in `epochs.c`. The base coordinates are antenna reference points in
ECEF metres. Kinematic mode estimates position each epoch with dynamics off.

| Profile | Observations | Products | Ambiguities |
| --- | --- | --- | --- |
| wtzz_static | Static GPS L1, 10° | ESBC broadcast | Fix and hold |
| wtzz_kinematic | Kinematic GPS L1, 10° | ESBC broadcast | Fix and hold |
| wtzz_precise | Static GPS L1, 10° | CODE SP3 orbit and embedded clocks | Fix and hold |
| wtzz_grec | Static GPS, GLONASS, Galileo and BeiDou L1, 10° | ESBC broadcast, absent GLONASS delay set to zero | Fix and hold, GLONASS mode off |
| wtzz_grec_sentinel | Same as wtzz_grec | Original ESBC broadcast including the missing-delay sentinel | Same as wtzz_grec |
| pasa_l1 | Static GPS L1, 15° | IGS final SP3 and 30 s clocks, BRDC navigation, IGS20 antennas, solid Earth tides | Fix and hold |
| pasa_l1l2 | Static GPS L1/L2, 15° | Same as pasa_l1 | Continuous |

The script also runs wtzz_static with GLONASS mode fix-and-hold
(`wtzz_static_glonass_hold`) and stops unless that run's output, apart from
its profile name, is byte for byte the output of wtzz_static. It keeps no
file for that run.

The script also runs `wtzz_static_base_gap`, the wtzz_static options on the
first three epochs. The first call receives the first rover and base pair.
The second receives the second rover epoch without its base observations.
The third receives the third rover epoch with the first epoch's base
observations, so `relpos` stops at the 30 s age limit after clearing the
satellite flags. Later epochs are read but not passed to `rtkpos`.

Each record in `tests/fixtures/rtk/relpos` corresponds to one pair of RINEX
epochs, including calls that return zero. Time is GPST. `result` is the
return value of `rtkpos`. The binary64 words are hexadecimal and the
solution ratio is a binary32 word. ECEF position `rr` and base position
`rb` are in metres. The reported ECEF baseline is their difference.

For a float state of length `nx`, `indices` lists every slot with any bits
set in its state, covariance row or covariance column. Scatter `x` and both
axes of the column-major `P` at those zero-based indices. All omitted words
are positive zero. Both triangles are present because their low bits can
differ. `xa` and column-major `Pa` are dense, including their carried
values at float epochs. `status`, `ns`, `nfix`, and the per-satellite
frequency mask `vsat` are the fields after the call. Bit zero of a mask
denotes L1. A failed call has no solution and can retain satellite flags and
a ratio from the preceding solution.

Each record also holds what `relpos` receives. `obs` lists the observations
passed to `rtkpos`, rover first, with the RTKLIB satellite and receiver numbers,
the sampling time as whole seconds since 1970 and the binary64 fraction, and per
carrier the code, LLI, `sat2freq` frequency, phase in cycles and pseudorange in
metres. `spp` is the rover `pntpos` call: its return value, the `sol_t` status,
satellite count, binary32 ratio, time and position it leaves, and `ssat.azel`
for each rover observation. `satposs` is the call `relpos` makes, with the
position, clock, ephemeris variance and health of each observation; it is null
where `rtkpos` stopped before `relpos`.

`antenna_offset` gives the receiver antenna phase-centre offsets RTKLIB
applies, rover then base, per carrier slot as east, north and up metres, and
`antenna_delta` the antenna deltas in the same order and frame.

The ordered `lambda` array contains each ambiguity-search call within the
epoch. Each entry gives the float double differences in cycles, the lower
triangle of their covariance in row order, and the return code. Successful
searches also supply the selected integer ambiguities and both residual scores.
