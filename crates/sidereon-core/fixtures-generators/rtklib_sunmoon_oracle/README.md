# RTKLIB analytic Sun and Moon oracle

The reference is RTKLIB demo5 revision
`75a2e56275485b21a67bd35bc94bbeb8936e1a74`. The oracle includes `rtkcmn.c`
in its translation unit and calls the static `sunpos_eci` and `moonpos_eci`,
with `SUNPOS_SOFA` and `MOONPOS_SOFA` undefined, so both take RTKLIB's
low-precision series and its `ast_args`. These are the series
`sun_moon_eci` evaluates.

RTKLIB forms the century argument `t` from a UTC epoch and UT1-UTC. The
oracle passes UT1-UTC = 0 and the epoch J2000.0 plus `t` Julian centuries,
and refuses a sample unless RTKLIB's own `t` equals the requested value bit
for bit. The 104 samples include every 1/64 century from 1950 (`t = -0.5`)
to 2100 (`t = 1`). The arguments `-2^-10`, `-2^-11`, `-2^-12` and `±2^-16`
cover the days near J2000.0. Before J2000.0 the lunar Delaunay arguments
become negative in turn (`F` about 7 days before, `l` about 10, `D` about 24
and `l'` about 363), where `ast_args` keeps the sign `fmod` returns.
The Sun at `91/128` and `99/128` and the Moon at `38/64` and `46/64`
distinguish portable libm from fdlibm.

The fixture also records RTKLIB's `AS2R`, `D2R/3600` with
`D2R = 3.1415926535897932/180`. All values are hexadecimal binary64 bit
patterns.

`rtkcmn.c` is compiled with `-std=gnu99 -O2 -ffp-contract=off
-fno-fast-math` and `-include astrodynamics/reference_math.h`, which maps
`sin`, `cos`, `fmod` and the shim's other functions to the portable libm shim
(the `libm` crate 0.2.16). The shim is linked statically and also preloaded.
Section garbage collection removes the `rtkcmn.c` functions that call other
RTKLIB units, so only `trace.c` is linked beside it.

Set `RTKLIB_SRC` to the `src` directory of a clean checkout at the revision
above:

```sh
RTKLIB_SRC=/path/to/RTKLIB/src \
  bash crates/sidereon-core/fixtures-generators/rtklib_sunmoon_oracle/generate.sh
```

The fixture, `tests/fixtures/bodies/sun_moon_eci_rtklib.json`, is read by
`sun_moon_eci_matches_rtklib_analytic_series_bit_for_bit`.
