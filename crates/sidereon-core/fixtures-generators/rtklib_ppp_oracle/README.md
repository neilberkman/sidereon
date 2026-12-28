# ZIM2 forward PPP

`RTKLIB_SRC=<demo5-src> ./generate.sh` writes `tests/fixtures/ppp/zim2_pppos.json.gz`.
The reference is RTKLIB demo5 revision `75a2e56275485b21a67bd35bc94bbeb8936e1a74`.
The build uses the scalar matrix routines, the portable libm 0.2.16 shim
with its `tan` (`ORACLE_MATH_TAN`, for `yaw_nominal` and `trop_model_prec`),
`-ffp-contract=off` and `-fno-fast-math`. The fixture records the compiler
options and SHA-256 digest of each input.

The two `postpos` runs use modes 7 (kinematic) and 8 (static), starting from
`prcopt_default`. Both use GPS C1C/L1C and C2W/L2W, precise ephemerides,
the ionosphere-free combination, estimated zenith delay, a 7-degree
elevation mask and no receiver dynamics. Solid Earth tide, satellite and
receiver antenna corrections and phase wind-up are enabled. The receiver
antenna type and displacement come from the observation header.
`readbiaf` uses the satellite code OSBs of
`tests/fixtures/bias/GPS_20261330000_01D_OSB.BIA`, which
`fixtures-generators/code_bias/from_observations.py` writes. The broadcast navigation excerpt supplies the clock
required by `satposs` to place transmission time. `trim_nav.sh` lists its
IGS archive URL and verifies the original product's digest.

Each epoch is indexed by observation GPS week and time of week in seconds.
`sol_time` (`time_t` seconds and fraction), `tt`, `rr` and `dtr` are the
solution time, epoch interval, position and GPS receiver clock (s) that
`pppos` receives from `rtkpos` after `pntpos`. Each `obs` entry holds the
satellite's `pntpos` validity flag `vs` and azimuth and elevation `azel`,
and the first two frequencies' carrier phase `L` (cycles), pseudorange `P`
(m), loss-of-lock flags, RTKLIB code numbers and binary32 SNR. `satposs`
holds the `rs`, `dts`, `var` and `svh` arrays `pppos` passes to `ppp_res`,
and `tide` the UTC time and `tidedisp` displacement `dr`. Each run's `cbias`
maps a GPS satellite to its `nav->cbias` row after `readbiaf`, two
frequencies by three code indices.
`prior_x` and `prior_P` are the state and covariance after the time update,
at entry to the first measurement update. Each trial records the actual
transposed design matrix `H`, innovations `v`, measurement covariance `R`
and return code of `filter`. Its `model` list holds, in call order, each
satellite's `antmodel_s` nadir angle and corrections `dants`, `antmodel`
azimuth and elevation and corrections `dantr`, and the UTC time and Sun
position that `sat_yaw` receives from `sunmoonpos`, for every `ppp_res`
call since the previous `filter`; `phw` is each observed satellite's
wind-up phase (cycles) when `filter` is called. `post` holds the same
terms for the calls after the last `filter` and the wind-up phases on
return from `pppos`. The epoch's `x`, `P`, solution status, ratio,
satellite count and used-satellite entries come from the return of `pppos`.
For each used satellite, `fix`, `resc` and `resp` are its ambiguity flag and
its ionosphere-free phase and code residuals in metres. A fixed solution
would also carry `xa` and `Pa`. This revision's `ppp_ar` always returns
zero, so both runs carry null fixed states.

`filter_cases` holds direct `filter` calls on two-state inputs, outside
`postpos`. Each records its prior `x` and `P`, `H`, `v` and `R`, and the
return code and resulting `x` and `P`. Two cases place non-finite entries
only in rows and columns of a state that does not participate (zero value,
or a diagonal variance that is not positive). The third has no
measurements, so `filter` forms only the product of the identity and the
active covariance block. In the five `no_active_state` cases no state
participates. Two carry a NaN or infinite innovation, which `filter` does
not read. Three carry a measurement covariance of `[inf]`, `diag(inf, 1)`
or `[NaN]`, which `filter` still inverts.

Matrices are column-major. The full state dimension is `nx` and the
measurement count is the length of `v`. Hexadecimal strings preserve
binary64 bits, except for the binary32 solution ratio. An integer in a
packed array stands for that many consecutive positive zeros. Negative
zero has its own hexadecimal representation.
