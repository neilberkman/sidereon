# ZIM2 forward PPP

`RTKLIB_SRC=<demo5-src> ./generate.sh` writes `tests/fixtures/ppp/zim2_pppos.json.gz`.
The reference is RTKLIB demo5 revision `75a2e56275485b21a67bd35bc94bbeb8936e1a74`.
The build uses the scalar matrix routines, the portable libm 0.2.16 shim,
`-ffp-contract=off` and `-fno-fast-math`. The fixture records the compiler
options and SHA-256 digest of each input.

The two `postpos` runs use modes 7 (kinematic) and 8 (static), starting from
`prcopt_default`. Both use GPS C1C/L1C and C2W/L2W, precise ephemerides,
the ionosphere-free combination, estimated zenith delay, a 7-degree
elevation mask and no receiver dynamics. Solid Earth tide, satellite and
receiver antenna corrections and phase wind-up are enabled. The receiver
antenna type and displacement come from the observation header.
`readbiaf` uses the satellite code OSBs from the CODE product and skips the
carrier phase biases. The broadcast navigation excerpt supplies the clock
required by `satposs` to place transmission time. `trim_nav.sh` lists its
IGS archive URL and verifies the original product's digest.

Each epoch is indexed by observation GPS week and time of week in seconds.
`prior_x` and `prior_P` are the state and covariance after the time update,
at entry to the first measurement update. Each trial records the actual
transposed design matrix `H`, innovations `v`, measurement covariance `R`
and return code of `filter`. The epoch's `x`, `P`, solution status, ratio,
satellite count and used-satellite entries come from the return of `pppos`.
For each used satellite, `fix`, `resc` and `resp` are its ambiguity flag and
its ionosphere-free phase and code residuals in metres. A fixed solution
would also carry `xa` and `Pa`. This revision's `ppp_ar` always returns
zero, so both runs carry null fixed states.

Matrices are column-major. The full state dimension is `nx` and the
measurement count is the length of `v`. Hexadecimal strings preserve
binary64 bits, except for the binary32 solution ratio. An integer in a
packed array stands for that many consecutive positive zeros. Negative
zero has its own hexadecimal representation.
