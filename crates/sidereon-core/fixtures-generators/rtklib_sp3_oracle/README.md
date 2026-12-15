# RTKLIB SP3 oracle

The reference is RTKLIB demo5 revision
`75a2e56275485b21a67bd35bc94bbeb8936e1a74`. The geometry data record
`pephpos` satellite positions and product clocks, `satazel` angles for two receivers, GPS
visibility at 10 degrees, and `dops` values at 5 degrees. The DOP input
angles are in satellite order.

The interpolation samples cover the product interior, both extrapolation
edges, an isolated satellite arc, fractional UTC records and missing fields.

The transmit-state data record eight GPS pseudoranges at the same reception
epoch. The transmit epoch is the reception epoch minus pseudorange light time
and the SP3 product clock. The clock is evaluated at reception minus light
time, before the `peph2pos` eccentricity correction. Each transmit epoch
includes its integer J2000 seconds and the bits of its fractional second.
The `pephpos` position and product clock and the `peph2pos` position,
velocity, clock offset and clock rate are hexadecimal binary64 values.

The relativity case evaluates G08 at its transmit epoch in a copy of the
static product whose G08 clocks are 0.000001 microseconds. There the
`peph2pos` clock offset is almost entirely the eccentricity term, so its last
bits depend on the order in which `dot3` sums the position and velocity
products.

Each transmit state also records the `var` that `peph2pos` returns there.

The variance data record `pephpos` orbit and clock variances (`vare`,
`varc`) and the `peph2pos` variance (`var`) at product nodes, at points
nearer the earlier and the later node, at interval midpoints and fractional
offsets, at both product edges, and at extrapolation offsets up to and beyond
900 s. Each row gives its node index, its offset bits and its epoch as
integer J2000 seconds and fractional-second bits, and prints each variance
only with the status of the call that assigns it. The products are the 15
minute geometry product (G01, G08, G15, G32), the static product, the 5
minute product (G03, G05) and four copies of the static product with record
accuracy codes:

| Copy | `%f` position base | `%f` clock base | Clock records |
|---|---|---|---|
| `go_static_accuracy_a.sp3` | 1.25 | 1.025 | G16 missing at the seventh epoch, G18 zero at the eighth |
| `go_static_accuracy_b.sp3` | 3.0 | 1.1 | as the static product |
| `go_static_accuracy_c.sp3` | 0.5 | 0.01 | as the static product |
| `go_static_accuracy_d.sp3` | 0.0 | 0.0 | as the static product |

`generate.sh` writes these copies into `tests/fixtures/sp3/`. Record `r`
(counting P records from 1) has axis exponents `1 + 7r mod 23`,
`1 + (11r + 3) mod 29` and `1 + (13r + 5) mod 31` and clock exponent
`1 + (37r + 11) mod 211`. The x exponent is 0 where `r mod 10 = 3`, the y
exponent is -1 where `r mod 12 = 5`, the z and clock exponents are 99 and
999 where `r mod 15 = 7`, the clock exponent is blank where `r mod 9 = 4`
and all four are blank where `r mod 19 = 0`. The outage rows evaluate G01 of
`GAP_G01_20201760000_15M.sp3` on the 30 epochs before its outage, the arc
the product serves beside it.

`direct_sample_positions` records `pephpos` over 17 metre-valued G01
positions in `nav_t.peph`. It includes an irregular interval, fractional
query seconds, and the inclusive 900-second extrapolation limits. A second
series supplies the metre coordinates decoded from the kilometre values
that Versions 1 and 2 store.

`direct_sample_variances` records the `pephpos` position, `vare` and `varc`
and the `peph2pos` `var` over the same 17 nodes in `nav_t.peph`, at 35 query
epochs: nodes, points nearer either node, midpoints, the 2700-second
interval, both ends, and extrapolation up to and beyond 900 seconds. Five
series set the clocks, deviations and positions:

| Series | Clocks | Accuracies |
|---|---|---|
| `clocks` | every node | none |
| `clock_gaps_with_accuracy` | none at nodes 3 and 12, zero at nodes 9 and 16 | orbit unknown at node 5 and on the y axis of node 11, zero on the z axis of node 7; clock unknown at nodes 4 and 14, zero at node 6 |
| `clock_gaps` | as above | none |
| `no_clocks` | none | none |
| `zero_position` | every node | none |

In `zero_position` node 2 has a zero position, so `pephpos` refuses every
query whose eleven-node stencil holds it, inside the 900-second limit too.

Each node lists its clock, its per-axis orbit and clock variances in m²
(`null` where unknown) and the four `float` deviations `peph_t` holds. A
known variance `v` enters `nav_t.peph` as `(float)sqrt(v)` metres on an
orbit axis and `(float)(sqrt(v) / CLIGHT)` seconds for the clock, and an
unknown one as zero, as a blank accuracy code enters `readsp3b`. A node
without a clock has a zero clock.

`short_arc` evaluates `GAP_G01_0055_20201760000_05M.sp3`, which
`generate.sh` writes into `tests/fixtures/sp3/`: the G01 and G02 records of
the geometry product's first 13 epochs on a 300 s grid from 00:00 to 01:00,
with G01 absent at 00:55 alone. Its line there has zero coordinates and the
missing clock, so `readsp3b` still reads two records per epoch. The first
`%f` line's bases are 1.25 and 1.025, and the P record at epoch index `i` of
satellite number `s` has axis exponents `2 + (5i + 3s) mod 17`,
`3 + (7i + 5s) mod 19` and `4 + (3i + 7s) mod 13` and clock exponent
`20 + (11i + 13s) mod 97`. Each row records the `pephpos` position, product
clock, `vare` and `varc` and the `peph2pos` `var` at 0, 150, 299.5, 300 and
300.5 s after 00:50, and names what `nav_t.peph` holds:

| `nav` | `nav_t.peph` | Satellite |
|---|---|---|
| `full_product` | all 13 epochs; the control, where every G01 stencil from 00:50 on reaches the outage and `pephpos` refuses | G01, G02 |
| `complete_arc_fallback` | the 11 epochs 00:00 to 00:50 alone, the complete arc the selection takes when the arc after the gap is short | G01 |

At 00:55 the product clock brackets G01's own records, which hold the
01:00 clock before that record, while the complete arc alone holds the
00:50 clock. `clock_brackets` records the `pephpos` product clock there with
the records the product clock reads: `later_record_alone` starts
`nav_t.peph` at the 01:00 record, and `clock_only_record` holds the
geometry product's G01 record at 00:55, the clock a clock-only record there
supplies, at 00:55 and half a second before. Both take the geometry
product's epochs on the same 300 s grid.

The dataset also contains a separate `pntpos` estimate with GPS L1C and
precise ephemerides, from an explicit initial position and a −90 degree
elevation cutoff. It records the ionosphere and troposphere options, input
identities and SHA-256 digests, and solution status.

Set `RTKLIB_SRC` to the `src` directory of a checkout at the revision above.
Run from the repository root.

```sh
RTKLIB_IONO_MODE=off RTKLIB_TROPO_MODE=off \
  bash crates/sidereon-core/fixtures-generators/rtklib_sp3_oracle/generate.sh
```

Set `RTKLIB_IONO_MODE` to `off` or `brdc` and `RTKLIB_TROPO_MODE` to `off`
or `saas`. The committed baseline uses `off` for both. The optional first
argument sets the output file. The default is
`crates/sidereon-core/tests/fixtures/sp3/rtklib_sp3_node_oracle.json`.
