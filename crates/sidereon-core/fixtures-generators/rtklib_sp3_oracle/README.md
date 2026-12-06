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
