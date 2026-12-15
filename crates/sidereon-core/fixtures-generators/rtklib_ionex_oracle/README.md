# RTKLIB IONEX oracle

The reference is RTKLIB demo5 revision
`75a2e56275485b21a67bd35bc94bbeb8936e1a74`. `readtec` reads the committed
IONEX products and `iontec` evaluates the slant delay with option 0
(earth-fixed, single layer), the model `ionex_slant_delay` follows:

- `COD0OPSFIN_20240010000_01D_01H_GIM_trim.INX`, `EMR0OPSFIN_20240010000_01D_01H_GIM_trim.INX`,
  `IGS0OPSFIN_20240010000_01D_02H_GIM_trim.INX`, `uqrg0010.24i_trim.INX` and
  `uqrg0010.24i_nan_trim.INX`, latitude bands of the 2024 day 001 products;
  the EMR trim has a non-available node at 10 N 145 E in its second map and
  the second uqrg trim has one map;
- `CODG2920_maps1-3.14I` and `CODG3070_maps1-2.02I`, global CODE maps from
  2014 and 2002, for polar and antimeridian pierce points;
- `COD0OPSFIN_20240010000_01D_01H_GIM_trim_height_maps.INX`, the COD0 trim
  with a height map for each TEC map that gives every node 50.0 km.
  `height_map_product.py` writes it from the COD0 trim:

  ```sh
  python3 -I crates/sidereon-core/fixtures-generators/rtklib_ionex_oracle/height_map_product.py
  ```

Each product is evaluated over a grid of receivers, look directions and
epochs: map epochs, instants between maps with and without a fraction of a
second, the last map's epoch, and instants just outside the maps. The
receivers include grid nodes, the antimeridian from either side, the last
latitude row, the cells around the EMR node and receivers poleward of 70
degrees whose low lines of sight cross the pole. Most sit on the base sphere;
others, on COD0 and the two CODE maps, sit from 350 m below it to 20 km above
it, at RTKLIB's lowest height `MIN_HGT` of -1000 m, and below that, where
`iontec` returns a zero delay with the variance `VAR_NOTEC` before it reads a
map. For those cases, under `ungated`, the oracle also records
`iontec_ungated`: a copy of `iontec`, recording calls included, with the
height clause of that test removed and nothing else changed, appended to
`ionex.c` by `generate.sh`. It blends `iondelay` on the bracketing maps as
`iontec` does at every other height.

`readionexb` reads no `HEIGHT MAP`, so `iondelay` maps every product at
`HGT1`. IONEX 1 computes a node's height above the base radius as `HGT1` plus
the value its height map gives. For the product with height maps, each case
also records, under `height_map`, the shell `HGT1 + 50.0` km in `shell_km`
and `ionppp` and `iontec` on the maps `readtec` reads, with each map's
`hgts[0]` raised by 50.0 km.

RTKLIB reads each UT map epoch with `epoch2time` and compares it with the query
as GPST. Each case is evaluated at the UTC label of its instant, the GPST
query shifted by GPST minus UTC, so each map applies at the instant its UT
epoch states. The case records the UTC and GPST J2000 seconds and the
nanoseconds of the instant.

`ionex.c` is compiled into the oracle's translation unit with four recording
calls added, which record the cell and fractions `interptec` forms, whether it
takes its bilinear branch, the per-map delays `iontec` forms and its temporal
weight. On a map's epoch with no later map, where `iontec` gives no delay, the
case also records the static `iondelay` on that map. Each case records the
`ionppp` pierce point and slant factor, and `iontec`'s variance. All values
are hexadecimal binary64 bit patterns.

Each delay is the L1 delay `iontec` or `iondelay` gives, under `delay`, and
under `rescode` the delays RTKLIB itself gives it on L1, L2 and L5.
`generate.sh` compiles `pntpos.c` as a unit of its own with a recording call
on either side of the operation by which `rescode` carries the L1 delay to the
signal's carrier, `dion*=SQR(FREQL1/freq)`, and appends `rescode_carrier.c`,
which calls the static `rescode` on one GPS observation of each code in
`rescode_codes` (`1C`, `2W` and `5Q`) with no ionosphere or troposphere model.
The call before the operation gives `dion` the L1 delay; neither call changes
the operation. Each entry of `rescode` holds the L1 delay and the carrier
`rescode` held immediately before the operation, which the generator checks
against `frequencies_hz`, and the delay it held after it. Each L1 delay is
given to `rescode` for every carrier, including the delays on the last map's
epoch from `iondelay`. `ephemeris.c`, `preceph.c` and `sbas.c` are linked for
the functions `pntpos.c` names.

A second table, `pierce_points`, records `ionppp` alone on the products' base
radius and shell: receivers at either pole looking straight up, just off the
zenith, from 1000 km above the shell, and east and west at low elevations,
where the arcsine argument that names the longitude is 1 to within rounding
and RTKLIB's longitude is NaN when it rounds past 1; and a receiver at 45
degrees from -1000 m to above the shell, where the zenith angle at the shell
has an arcsine argument of 1 or more and RTKLIB's slant factor is infinite or
NaN. `iontec` is not called for these, since `interptec` converts a NaN cell
coordinate to an int.

The sources are compiled with `-std=gnu99 -O2 -ffp-contract=off
-fno-fast-math` and the portable libm shim, `libm` 0.2.16, with
`-DORACLE_MATH_TAN` so that `ionppp`'s `tan` is the shim's too.

Set `RTKLIB_SRC` to the `src` directory of a clean checkout at the revision
above. The optional first argument sets the output file; the default is
`crates/sidereon-core/tests/fixtures/ionex/rtklib_iontec_oracle.json`.

```sh
RTKLIB_SRC=/path/to/RTKLIB/src \
  bash crates/sidereon-core/fixtures-generators/rtklib_ionex_oracle/generate.sh
```

The fixture is read by `ionex_slant_delay_matches_rtklib_iontec`,
`rtklib_iontec_oracle_records_rescode_on_every_carrier` and
`ionex_pierce_point_matches_rtklib_ionppp_at_the_poles_and_off_the_base_sphere`.

## TEC and RMS nodes

With `RTKLIB_SRC` set as above, the following command writes the five 2024
trim listings to `crates/sidereon-core/tests/fixtures/ionex/rtklib/*.nodes`.
An optional directory after `--nodes` selects a different destination.

```sh
bash crates/sidereon-core/fixtures-generators/rtklib_ionex_oracle/generate.sh --nodes
```

`nodes.c` uses the same demo5 revision, compiler flags and portable libm
as the slant delays, with the original `ionex.c`. For each map from `readtec`,
it uses `dataindex` to list height, latitude and longitude indices followed by
the hexadecimal TEC (`data`, binary64) and RMS (`rms`, binary32) values.
`ionex_real_products_match_rtklib_at_every_node` checks both at their stored
precision, including the zero left by a missing TEC field and the NaN in the
single-map uqrg product.
