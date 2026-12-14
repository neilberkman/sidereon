# RTKLIB SPP selection and RAIM FDE oracles

## Doppler velocity

With `RTKLIB_SRC` set to the demo5 source directory described below, run
`./generate_estvel.sh` to write `estvel.json`. The build uses the same
constellations, frequencies, floating-point flags and portable libm as
`generate.sh`. The file records the revision, compiler version, flags and
input digests. Each of the 120 ESBC epochs uses GPS L1 C/A, the header
position, a 10 degree mask, broadcast states, no ionosphere correction,
Saastamoinen troposphere and the default 1 Hz Doppler error.

`pntpos` records the returned receiver coordinates and velocity. The fourth
component of the converged `estvel` vector is read at the copy into `sol.rr`
and divided by `CLIGHT` for seconds per second. `sol.dtr` contains clock
offsets. The satellite inputs include the final `rescode` angles from
before the last position update, the `satposs` state and clock drift,
and the Doppler stored by the RINEX reader.

`spp` records a separate call to the same `estvel` with the receiver
coordinates from `solve`. The position solvers take different steps.
RTKLIB computes `geodist` and `satazel` at these supplied coordinates
and retains the original satellite selection. This isolates the public
velocity estimate from differences between position solutions. All
floating-point fields are binary64 hexadecimal bits.

`synthetic` uses the six linear satellite states and parsed Doppler
readings of the RINEX example in `trial_gaps`. The input contains the
unrotated satellite positions and velocities at transmission and the
receiver coordinates from the code solve. RTKLIB evaluates the local
angles and runs `estvel` with zero satellite clock drifts.

`mixed` keeps the same readings and changes the first two signal codes
to `CODE_NONE` and `CODE_L2C`. RTKLIB drops the first signal and uses
the L2 wavelength for the second. The five remaining rows test the
frequency dependence of both the range rate and its standard deviation.

## Position selection

`generate.sh` writes `crates/sidereon-core/tests/fixtures/rtk/rtklib_spp_selection_oracle.json` by running the pinned RTKLIB `pntpos` implementation over the checked-in ESBC and WTZR observation fixtures. Each run records four initial receiver positions for each observation epoch, including RTKLIB's solution, covariance, used satellites, and satellite-state inputs. At each returned solution, the helper reevaluates unmodified RTKLIB `rescode` to record aligned residuals, design rows, and effective variances at that exact receiver state; it does not reuse the pre-update `ssat.resp` values.

Each used GPS satellite state retains the human-readable `transmit_epoch` produced by `time2epoch` and `%.17g`. It also records `transmit_j2000_whole_s`, the exact integer part of the post-`timeadd` RTKLIB `gtime_t` relative to J2000, and `transmit_fraction_bits`, the exact binary64 bits of `gtime_t.sec` as 16 hexadecimal digits. The latter pair reconstructs the C query instant without combining the whole second and fraction into `ep[5]` or converting that rounded decimal label back into an epoch. The C helper requires binary64 `double` for this encoding.

Each successful positioning result also records `lsq_weighted_design_columns` and `lsq_covariance`. These are copied around the unchanged RTKLIB `lsq` call used by `estpos`: columns are the weighted design matrix passed to `lsq`, and the covariance is its returned binary64 matrix, both at the final accepted position iteration. The wrapper delegates once to RTKLIB and only copies values; it verifies that the six position covariance entries round to the returned `sol.qr` floats. `lsq_receiver_state` and `lsq_step` record the state immediately before and the increment returned by that same call. `lsq_geodetic_rad_m` is RTKLIB `ecef2pos` applied to that pre-update ECEF state. The wrapper passively initializes tracked state from the starting position and zero clocks, then mirrors each successful `estpos` update in parameter order. Runtime bitwise checks require the replayed final position and receiver clock to match `sol.rr` and `sol.dtr[0]`, and the exported final state-plus-step to match the replay. This uses the unmodified included `pntpos.c`; it does not directly capture its local state. `estvel` uses four parameters and does not replace the captured positioning matrix (`estpos` uses `NX=9` in this build).

Successful cases also include `geodetic_rad_m`, the latitude, longitude, and height returned by RTKLIB `ecef2pos` for the actual `sol.rr` ECEF result. This is a C reference candidate for the center-evaluator checks; it is not a position oracle generated from the Rust result.

`clock_s` records `sol.dtr[0]` directly in seconds. `clock_m` gives the clock
range for the endpoint certificate. `pre_update_dop` records GDOP, PDOP, HDOP
and VDOP from RTKLIB `dops` over the final `estpos` angles used by `valsol`.

## Consumer checks

The Rust consumer reconstructs the exact C transmit instants and checks C and native satellite states against independent GPS LNAV interval evaluations. It independently encloses model rows at both endpoints and the final C least-squares prestate. Both binary64 covariance matrices must lie inside their respective independent inverse enclosures; the six recorded binary32 entries must be the exact rounding of the captured C covariance entries. This does not assert that every value in an interval enclosure rounds to the same binary32 value.

Endpoint comparison uses a fixed one-metre receiver/clock ball and a bound on the complete state-dependent weighted iteration, including changing design rows and weights. Input-derived model and arithmetic enclosures determine the comparison bound; the observed endpoint separation is checked against that bound but does not determine it. The consumer refuses cases outside the supported GPS, atmosphere and fixed-selection certificate domains.

## Regenerate

Set `RTKLIB_SRC` to the `src` directory in a clean checkout of RTKLIB demo5 commit `75a2e56275485b21a67bd35bc94bbeb8936e1a74`, then run:

```sh
RTKLIB_SRC=/path/to/RTKLIB/src ./generate.sh
```

The supplied RTKLIB source is an exported tree rather than a Git checkout. The
script records the pinned revision (and checks an optional `RTKLIB_COMMIT`
override), checks that `RTKLIB_SRC` contains the expected source files, and
hashes the NAV fixture and both OBS fixtures into the JSON provenance block.
Compilation and all runs write to temporary paths; only a successful complete
run atomically replaces the checked-in JSON files.

## Inputs and coverage

- NAV: `tests/fixtures/nav/ESBC00DNK_R_20201770000_01D_MN.rnx`
- OBS: `tests/fixtures/obs/ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx`
- OBS: `tests/fixtures/obs/WTZR00DEU_R_20201770000_01D_30S_MO_120epoch.rnx`
- Runs: ESBC with ionosphere/troposphere, troposphere only, and ionosphere only; WTZR with ionosphere/troposphere and ionosphere only.
- Initial states: geocentre, the RINEX approximate position, and that position rotated 12 degrees east or west.

The selection runs use GPS L1 C/A, broadcast ephemerides, a 10-degree elevation mask, and no RAIM exclusion. The helper compiles the pinned, unmodified `pntpos.c` into its own translation unit to call its static `rescode` at each returned solution; `pntpos.c` is therefore omitted from the separate object list. JSON records its commit identifier and hashes the NAV/OBS inputs; the generator source and compiler are not included in those input hashes.

## RAIM FDE oracle

`generate.sh` also writes `crates/sidereon-core/tests/fixtures/rtk/rtklib_spp_fde_oracle.json` from `rtklib_spp_oracle fde`. It takes every twelfth epoch of the ESBC fixture with the ionosphere and troposphere corrected and solves it with the unmodified `pntpos` from the approximate position. For each satellite that solve used it then builds faulted copies of the epoch using the fixture's original bias sets: +5000 m, +300 m, +30 m and +299792.458 m (a 1 ms blunder) for one satellite, and +5000 m, +300 m and +30 m for adjacent pairs. The separate `quality_fde` mode adds +100 m without changing this established output. Each faulted epoch goes to RTKLIB's own `raim_fde` with the `satposs` states `pntpos` computes.

The script also writes `rtklib_quality_fde_100m.json`. It runs only the first sampled ESBC epoch and retains all single- and paired-100 m cases. The final least-squares capture includes the standardized residual vector's reverse-order sum of squares, matching RTKLIB `dot`, before the last state update. This is deliberately distinct from residuals reevaluated at the returned state.

`rtklib_multiconstellation_fde_100m.json` repeats that real-epoch run with GPS, Galileo and BeiDou enabled. Its compact form keeps the first fault case's satellite, angle, ephemeris-variance and total-variance fields plus one exact-RMS-tie candidate list. Candidate positions, clocks and least-squares arrays, unused satellite-state fields, and the other fault cases are omitted because no test reads them.

demo5's `pntpos` reaches `raim_fde` only when `estpos` fails, because `valsol`'s chi-square rejection is commented out, so the oracle calls `raim_fde` directly. Each case records the full `estpos` status from the approximate position and, on convergence, the `valsol` chi-square bits from the last pre-update whitened residuals. When the fit fails, the helper runs `pntpos` with RAIM FDE on and requires the same result as `raim_fde`, bit for bit (`pntpos_stat`).

`raim_fde` does not report which satellite it removed or its final least-squares state. The helper replays its loop, calling the unmodified `estpos` in the same order with the same shared solution state, and requires the replay to equal `raim_fde`'s result bit for bit (position, clock and used satellites). It records every candidate's status, used-satellite count, residual RMS, final position and clock, and final least-squares step, and the chosen solution in the same form as a selection case, including the captured least-squares state and the satellite rows at the solution. No RTKLIB message is recorded: `raim_fde` copies its candidate message buffer, which a successful `estpos` leaves unwritten.

`fde_spp_matches_rtklib_raim_fde_on_faulted_epochs` checks the full-fit status and detection statistic for every case. It compares the carried candidate positions and pre-update RMS bit for bit, and checks `fde_spp`'s accepted position and satellite set against the full fit or the result of `raim_fde` as required by the detection threshold and exclusion budget.

## Count and failure boundary cases

The `edges` command writes the first ESBC epoch cases consumed from
`rtklib_spp_edge_cases.json`: four and five GPS observations, six and seven
GPS/Galileo/BeiDou observations, a four-satellite geometry rejected by
`valsol`'s GDOP ceiling, a NaN pseudorange, and a symmetric exclusion
construction. The JSON records the complete compiler feature set and SHA-256
hashes of the generator and both RINEX inputs. The symmetric construction gives
G28 and G30 distinct tokens but clones the G28 observation and broadcast
ephemerides for G30, so any remaining difference between their candidate RMS
values comes from `raim_fde` retaining its candidate solution as the next
candidate's initial state.

One edge case takes four GPS and two Galileo observations of the same epoch
and adds 100 m to G13. The whole epoch has one degree of freedom over the two
clocks, so every leave-one-out candidate fits five satellites exactly and
`raim_fde` keeps it (`nvsat >= 5`); its exclusion is the candidate whose rounding
residuals have the smallest RMS.

The first ESBC epoch's 12 GPS observations with 18,000,000 m added to G05
lose too many rows during `estpos`. With exclusion enabled, `pntpos` and
`raim_fde` both recover the position with G05 excluded and eight satellites used.

The same GPS epoch with 1,000 m added to G30, troposphere correction only and
an initial position of `[3582135, 532569, 5232779]` m supplies the protected
position bits for the G30 exclusion.

The second ESBC epoch's GPS observations at 00:00:30.1 GPST supply the full-fit
position and clock bits. With 1,000 m added to G09 the oracle records the
protected position and clock bits from `raim_fde`. Both clocks are in seconds.

In the non-legacy outputs (`quality_fde`, `multi_fde`, `edges`) each solved
candidate also records its position bits, its RMS bits and `valsol`'s
`dot(v, v, nv)` over its last whitened residuals. `generate_quality_bits.sh`
keeps the multi-constellation single-fault case's candidates in
`rtklib_spp_quality_bits.json`.

## GLONASS run

`generate_quality_bits.sh glonass` runs `rtklib_spp_oracle glonass`: `pntpos` on
the first epoch of the trimmed ESBC observations with GPS and GLONASS L1 C/A, the
ESBC multi-GNSS and GLONASS navigation, the Klobuchar ionosphere, no troposphere
and a 10-degree mask, from the geocentre. Every GLONASS record states `dtaun` as
not known (`.999999999999E+09`); the oracle sets those to zero after reading, the
value demo5 gives a record without the field, and records how many it cleared. It
writes the final `estpos` state bits so the GLONASS clock, the receiver clock plus
the GLONASS offset, can be formed exactly.

## SBAS ionospheric grid and satellite corrections

`generate_sbas_corrections.sh` writes
`crates/sidereon-core/tests/fixtures/rtk/rtklib_sbas_corrections.json`, read by
`tests/sbas_rtklib_corrections.rs`:

```sh
RTKLIB_SRC=/path/to/RTKLIB/src ./generate_sbas_corrections.sh
```

`sbas_corrections.c` includes RTKLIB `sbas.c` in its own translation unit, so it
can call the static `sbslongcorr` and `sbsfastcorr` beside `sbssatcorr`, and links
`rtkcmn.c` and `trace.c`. Every elementary function comes from the portable libm,
`tan` included (`-DORACLE_MATH_TAN`), and the build uses `-ffp-contract=off`.

Each scenario frames its message bodies with their CRC-24Q and passes them through
the unmodified `sbsdecodemsg` and `sbsupdatecorr`:

- `gw10_capture`: the five captured bodies of `tests/sbas_real_vectors.rs` (types
  2, 9, 18, 25 and 26), with a constructed PRN mask of issue 3 and an IGP mask for
  band 0 that put the captured corrections in use, delays for the captured band 7
  mask, fast corrections for the other mask blocks and a long-term correction for
  the satellites the captured type 2 monitors.
- `ems_example`: the three records of the gLAB EMS format example, across the GPS
  week boundary, with a constructed PRN mask and long-term corrections. The second
  record's IODP differs from the mask's, and RTKLIB refuses it.
- `constructed_grid`: every correction type (1, 2 to 5, 6, 7, 18, 24, 25 in both
  velocity codes, 26), with UDREI 14 and 15, refreshed fast corrections of one
  IODF, times of day half a day from the message, and IGP masks of bands 0, 4, 5
  and 8 between 55 S and 55 N with missing points and of the polar bands 9 and 10.
  Delays include GIVEI 15 and the "do not use" value 511.
- `band_overlap_and_integrity`: IGP masks of bands 0 and 1 beyond 55 degrees and
  of bands 9 and 10 between 180 W and 90 W, which carry the same points on the 65,
  75 and 85 degree rows. Band 0's delays are sent first and band 1's last, so the
  band that sent a point last is not always the band `searchigp` reads it from.
  Fast corrections withdraw satellites with UDREI 14 and 15; one type 6 message
  restores some of them, withdraws others and leaves a block of another IODF
  unchanged, and a second restores a satellite of each kind.
- `band_iodi_and_mask_change`: IGP masks of band 0 from 55 S to 85 N under IODI
  1, band 1 between 55 S and 55 N under IODI 2 and band 9 between 180 W and 90 W
  under IODI 3, with every band's delays. Band 0 then takes a mask under IODI 2
  that drops its point at index 40 and adds one after index 120, so the points
  between change index and the others keep theirs. Delays under band 0's old IODI
  follow, which RTKLIB refuses, then its new delays for every third block, then
  a block again for bands 1 and 9. It has no satellite corrections.
- `band_mask_shrunk_and_restored`: IGP masks of band 0 with all its points and
  of band 9 between 180 W and 90 W, with every point's delay. Band 0 then takes a
  mask without its first point, which gives every other entry's index to another
  point, and without its 145 W column, whose entries lie past the mask's points;
  its first mask returns under a third IODI before any of its delays are sent
  again, so every band 0 entry is at the point it was sent for again. Delays
  under band 0's earlier IODIs, which RTKLIB refuses, and a band 9 block come
  between. It has no satellite corrections.
- `band_mask_changed_and_reverted`: IGP masks of band 1 with missing points and of
  band 9 between 180 W and 90 W, with every point's delay. Band 1 then takes a
  mask without its point at index 30 and with a point the first mask left out
  after index 120, and two blocks of delays under it: block 0, whose points keep
  their index, and block 2, whose points the first mask places one index later.
  The first mask returns before any other band 1 delays, so block 2's entries
  are at indices it gives to other points and every other entry is at the point
  it was sent for again. It has no satellite corrections.
- `prn_mask_change`: a PRN mask of issue 1 listing G01 to G10, with type 7
  indicators, fast corrections (G06's at UDREI 14) and long-term corrections in
  both velocity codes, then a mask of issue 2 that leaves out G04, so G01 to G03
  keep their slots and G05 to G10 move to the slot before theirs. A type 6
  message under the new mask and the first IODF follows, then fast corrections,
  type 7 indicators and long-term corrections of issue 2. Its satellites are
  evaluated in five stages: after the first mask's corrections, after the second
  mask, after the type 6 message, after the fast corrections of issue 2, and
  after every message.

`sbsioncorr` is evaluated at every receiver of a scenario for azimuths 0 to 330
degrees in 30-degree steps and elevations of 5, 20, 45 and 90 degrees, cycling
through the scenario's times; the receivers include grid edges, both sides of the
antimeridian, the 55, 75 and 85 degree latitude boundaries and both polar
regions. `sbssatcorr`, `sbslongcorr` and `sbsfastcorr` are evaluated for each
listed satellite at each listed time, on one base state per satellite, at and
past the 30 s fast and 1800 s long-term limits.

A second RTKLIB state, the reference, is fed a "do not use" delay as GIVEI 15, a
type 25 message that `decode_longcorrh`'s `&&` would cut short as one it decodes
completely with the same corrections, and each grid point again at its longitude
shifted by 360 degrees (in bands no message fills). The reference records, for
each entry a type 26 message writes, the point the band's mask placed at the
entry's index. After a type 18 mask, it sets aside each of the band's entries
whose index the mask gives to a point other than the one it was written for,
where `decode_sbstype18` would give that point the entry's delay, GIVE and epoch,
and puts back each entry set aside whose point the mask places at its index
again. Entries past the mask's points stay as RTKLIB leaves them, unread until a
mask reaches their index. After a type 1 mask, the reference gives each of the
mask's slots the fast and long-term corrections, type 7 indicator included, that
the earlier masks' slots last held for the slot's satellite, and none where no
earlier mask listed it, where `decode_sbstype1` would leave a satellite the mask
moves the corrections its new slot held for another satellite. A case records the
reference result only where it differs from the state fed the messages as
broadcast.

A scenario with `stages` is also evaluated after leading runs of its messages:
each stage records how many messages were applied and the corrections both states
then hold, and each satellite case names its stage.

## Reference-station code placement

`reference_station_states.c` and `reference_station_residual.c` are the RTKLIB
demo5 builds `../generate_reference_station_placement.sh` loads to write
`crates/sidereon-core/tests/fixtures/rtk/rtklib_reference_station_placement.json`.
The arc is two GPS C1C epochs on the ESBC broadcast navigation file: a base
whose codes carry a 1 µs receiver clock and a rover whose codes carry their own
clock and a sub-metre error for each satellite and epoch, each code written with
three decimals as RINEX writes it. For every base code, every raw rover code and
every corrected rover code, the unmodified `satposs` gives the state, and the
fixture records the clock epoch `timeadd(t_rx, -P / CLIGHT)`, the `ephclk` clock
read there and the transmission epoch, as whole J2000 seconds and the bits of
the fraction. A `satpos` call at that transmission epoch must return the
`satposs` state bit for bit. Each base correction is `rescode`'s residual at the
surveyed base with a zero clock, no ionosphere, troposphere or elevation mask
and empty navigation data, so no group delay is applied.

The SciPy fits are `generate_spp_trf_solution.static_fit` over the corrected
rover codes with each row at half its `rescode` weight: placed from the raw
codes (`stacked`), from the corrected codes (`corrected_code_placement`), and
from the raw codes with the base missing one satellite in the second epoch
(`missing_correction`). SciPy 1.18.0 runs them on FlexiBLAS 3.5.0 and netlib
3.12.1, which the generator builds with `-ffp-contract=off -fno-fast-math` and
checks for fused multiply-add instructions, as `generate_spp_trf_solution.sh`
does. Each fit also records the baseline from the base and its RTKLIB `norm`.
The tests in `tests/static_reference_station.rs` read it.

## Precise runs

`generate_quality_bits.sh precise` runs `rtklib_spp_oracle precise`: `pntpos` with
`EPHOPT_PREC` on the committed COD0MGXFIN SP3 product and the ESBC broadcast
navigation for the first four ESBC epochs. It runs again on a copy of the product
whose G07 clock at 00:05:00 the script rewrites as `999999.999999`, once with the
epoch's first GPS row as read, once with that row's pseudorange set to zero in
place and once with the row left out; on a copy whose G09 position at 00:20:00 is
zero, a node of every epoch's eleven-node window; and on the unedited product with
G13's broadcast records removed after reading. On the G07 copy it also runs
`rtklib_spp_oracle precise_fde`, with the first row as read or with a zero
pseudorange, and 300 m added to G07's or G13's pseudorange: `fde_case` places the
satellites once with `satposs` (`EPHOPT_PREC`), hands those states to RTKLIB's own
`raim_fde`, and replays its loop to recover the exclusion, the protected solution
and every candidate. Last, the unedited product and the G07 copy run again with the
first `%c` line's time system set to `UTC`, `GAL`, `QZS` or `IRN`. RTKLIB's
`readsp3b` converts UTC epochs through `utc2gpst` and reads the other three
as GPST. The edited products' SHA-256 hashes are recorded.

The first PG07 record's X accuracy exponent (columns 62–63) is also set to
99 and −1 in separate copies. `precise_accuracy` records the used satellites
and their last pre-update variances from RTKLIB `rescode`. It also records
the G09 product with only its 00:50:00 X coordinate missing, and the G07
product with orbit base 3, X exponent 99, the 00:05:00 clock missing, and the
first GPS row omitted. In the latter case `satposs` applies the fallback
variance to the first remaining row before `rescode` rejects G07.
