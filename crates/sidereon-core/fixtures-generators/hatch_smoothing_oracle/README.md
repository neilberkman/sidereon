# Hatch smoothing reference

`generate.sh` writes `tests/fixtures/hatch_smoothing_oracle.json`, which
`tests/hatch_smoothing_oracle.rs` reads.

## References

- Orekit 13.1.10 with Hipparchus 4.0.3, the archives checked against
  `../rtklib_measurement_oracle/jars.sha256`: `SingleFrequencyHatchFilter`
  and `SingleFrequencySmoother` compute every smoothed value.
- RTKLIB demo5 `75a2e56275485b21a67bd35bc94bbeb8936e1a74`: PPP `corr_meas`
  forms the ionosphere-free code and phase of each dual-frequency sample
  without antenna, phase wind-up or code-bias corrections. It is built with
  `-std=gnu99 -O2 -ffp-contract=off -fno-fast-math`, the portable libm 0.2.16
  shim in `../portable-math` and RTKLIB's scalar matrix routines, as in
  `../rtklib_spp_oracle/generate.sh`.

Orekit's `DualFrequencyHatchFilter` smooths with the divergence-free phase,
not the ionosphere-free phase, so it is not a reference for
`smooth_iono_free_code`. The ionosphere-free reference runs the
single-frequency filter with a one-metre wavelength on RTKLIB's
ionosphere-free code and phase.

## Counters

Orekit's filter sets its counter `k` to 1 when the first sample constructs
it and smooths the next sample with `k = 1`, so on an uninterrupted arc the
update at sample `i` uses `k = i`. `smooth_code` documents window `i + 1`
there. Once the window fills, `k > N ? N : k + 1` alternates between `N` and
`N + 1`.

The filter restarts when the phase sets LLI bit 0, when its reset flag is
set, or when its update departs from the code by more than its threshold:
it returns the code, sets `k` to 1, and the next update again uses `k = 1`.
The threshold is 100 m in every run here. After a sample without phase, the
smoother calls `resetFilterNext`; its flag is never cleared, so every later
update restarts. With `N = 0` the counter drops to zero after the first
update and the next update divides by it.

The fixture's series are:

- `smoother`: Orekit's `SingleFrequencySmoother` with its own counter on GPS
  `C1C`/`L1C` data sets, one data set per call. `N = 100` covers the main
  arc; `N = 1` and `N = 2` cover its first eight samples.
- `smoother-repeated-first`: the same with the first data set given twice,
  which keeps `k` on the documented window until the window fills.
- `native`: the filter with its own counter, for the short arcs.
- `aligned`: the filter with `k` set to the documented window before every
  `filterData` call. A slip is passed as LLI 1, and a sample without output
  discards the filter so the next usable sample constructs a new one. These
  are the running reference, except where the filter restarts on its
  threshold.

Each record is `[sample, k before, k after, phase m, smoothed code m, reset,
reset next]`; an aligned sample without output is `null`. Floating-point
values are binary64 bits as 16 hexadecimal digits.

## Arcs

`arcs.py` makes the inputs on 2^-10 cycle and metre grids with an integer
generator, so every input is exact. Its `plans` give the documented window
policy the aligned series follow: `start`, `update`, `slip` or `absent`, and
`threshold` for an update with LLI 0 at which the filter must restart on its
threshold; the aligned window starts again from 1 after it. Any other
restart of the filter in an aligned series stops the generator.

- `main`: 121 GPS L1 C/A and L2 P(Y) samples 30 s apart. Samples 0-103 are
  consecutive and usable. Sample 104 sets L1 LLI bit 0 at the cap, 108
  follows a 630 s gap, 111 has no L2, 114 has no L1 phase and 118 sets L2 LLI
  bit 0. Band-1 smoothing restarts at 104, 108 and 118, continues through 111
  and re-enters at 115. Ionosphere-free smoothing also has no output at 111
  and re-enters at 112.
- `short_l1`: codes 10, 12 and 15 m with phases 100, 101 and 103 cycles at a
  frequency of `c`, a one-metre wavelength.
- `constant_phase_l1`: codes 5, 5 and 2 m under a constant L1 phase.
- `constant_phase_if`: codes 5, 5 and 2 m on both bands under constant
  phases.
- `phase_step_l1`: band 1 only with a one-metre wavelength, a constant 10 m
  code and an unflagged phase step from 100 to 300 m at sample 3, where the
  filter restarts on its threshold. Band-1 smoothing has no threshold and
  keeps its window there.
- `phase_step_dual`: constant 20 m codes on both bands and an unflagged step
  of 1540 L1 and 1200 L2 cycles at sample 3, the same distance in metres on
  each band. With its own counter and LLI 0 the filter restarts there on its
  threshold. The Melbourne-Wubbena step restarts both smoothers at the same
  sample, so the plans mark a slip.
- `code_step_dual`: constant phases on both bands and an unflagged code step
  at sample 3 from 100 to 160 m on L1 and from 100 to 23 m on L2. The
  narrow-lane code, and so the Melbourne-Wubbena combination, keeps its
  value, so the detector sees no slip. The ionosphere-free code steps by
  about 272 m and the filter restarts there on its threshold; ionosphere-free
  smoothing has no threshold and keeps its window. The 60 m L1 step stays
  within the threshold.

## Regenerate

With a clean checkout of the RTKLIB commit above and the Orekit and
Hipparchus archives:

```sh
RTKLIB_SRC=/path/to/RTKLIB/src OREKIT_CP='/path/to/jars/*' ./generate.sh
```

The script needs cargo for `../portable-math`, a C compiler, a JDK and
Python 3.
