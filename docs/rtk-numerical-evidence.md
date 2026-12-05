# RTK numerical evidence bounds

This note records the analytic error budget used by the phase-wind-up
transmit-time replay in the core tests. It bounds numerical sensitivity; it is
not a tolerance selected from observed residuals.

## Wind-up transmit-time replay

The test compares the exact and microsecond-rounded transmit predictions at their
respective epochs. For each, it constructs the line-of-sight normal and the
satellite and receiver dipoles projected into the wind-up plane. No velocity
finite difference or fitted residual enters this bound.

For any nonzero vectors `x` and `y`, let `c = min(||x||, ||y||)`. Normalization
satisfies
`||x/||x|| - y/||y|||| <= 2||x-y||/c`; converting the unit-vector chord to an
angle gives the conservative bound `2*asin(min(1, ||x-y||/c))`. The minimum
endpoint dipole norm in `c` explicitly accounts for projection conditioning. The
phase-change bound adds the satellite-dipole and receiver-dipole angular bounds,
and twice the LOS-normal angular bound to account for the moving tangent-plane
frame. The test reproduces the production normalized-dot, `acos`, and signed
cross-product calculation for endpoint phases, then checks both branch margins.

The phase calculation's `acos` input is a normalized dot product formed from
three multiplications and two additions in `dot3`; each norm uses the same five
operations followed by `sqrt`, and production divides the dot by each norm in
sequence. The test asserts finite endpoint vectors, nonzero component products
and squared components are normal, and the resulting norms are normal. Dot
reductions may cancel to zero or a subnormal value; their absolute error bound
uses the sum of absolute products, not relative error in the reduced result.
For these inputs, Cauchy-Schwarz gives
`sum(abs(x_i*y_i))/(||x||||y||) <= 1`. The dot's absolute error normalized by
the exact norm product is therefore at most `gamma_5`. Each computed norm has
relative error at most the larger of
`sqrt(1+gamma_5)*(1+u)-1` and `1-sqrt(1-gamma_5)*(1-u)`, assuming IEEE-754
correctly-rounded square root. Including both sequential division roundings,
let `q=(1-e_norm)^2*(1-u)^2`; a conservative absolute cosine error is
`gamma_5/q + 1/q - 1`. Clamping to `[-1,1]` cannot increase this error.

For exact `a,b` in `[-1,1]`, the global inequality
`|acos(a)-acos(b)| <= 2*asin(sqrt(|a-b|/2))` follows from
`|cos(x)-cos(y)| >= 1-cos(|x-y|)`. It remains valid at both singular
derivative endpoints and requires no fitted phase margin. The test adds this
Hölder bound for each dipole endpoint. The shared angle-upper-bound helper
rounds each `asin` argument one representable value toward `+∞`, assumes
`libm::asin` is within four ULP on `[0, π/2]`, adds `4*EPSILON` radians, then
rounds both the adjusted result and its doubled angle toward `+∞` with
`nextafter`. This covers the `asin` inside the Hölder bound separately from
`4*EPSILON*PI` for each `libm::acos` evaluation. The `acos` term assumes the
pinned binary64 `libm` implementation is within four ULP on these fixture
inputs. Neither math-function accuracy assumption is guaranteed by IEEE-754
or Rust's API. The two endpoint budgets are included both in the wind-up
movement allowance and in the principal-branch guard. The signed phase uses
`dot(los,cross(satellite,receiver))` to select its sign. Its rounding error is
bounded from the three two-product cross reductions (`gamma_3`) and the final
three-product, two-addition dot reduction (`gamma_5`). When the computed
orientation is no larger than this absolute error bound, either sign may be
possible; the test then adds twice that endpoint's computed absolute phase
plus its `acos` error bound. This handles sign ambiguity near zero without
assuming a minimum phase or fitting a tolerance. The orientation bound assumes
finite inputs with no overflow. Each cross reduction includes three least-
subnormal absolute-error allowances, and the final dot includes five, so
cancellation to subnormal or zero orientation is covered as well. Conversion
to metres adds `gamma_3` times the sum of endpoint phase magnitudes times the
absolute metres-per-cycle coefficient divided by `2π`; this bounds the two
endpoint phase-to-cycle divisions, their multiplications by the common
coefficient, and the measured-difference subtraction. The coefficient is
computed once and held common to both endpoints. The
geodetic-versus-geocentric receiver-frame comparison uses the same endpoint
and conversion budgets and separately guards both frame phases against ±π.
These operation-derived terms replace arbitrary epsilon padding.
