# trust-region-least-squares

Dense trust-region reflective (TRF) least squares for unbounded problems.
The default `NetlibNumerics` backend implements the netlib BLAS and LAPACK
operations and portable elementary functions. The solver supports two-point
and analytic Jacobians, parameter scaling, and linear, soft-L1, Huber,
Cauchy, and arctangent losses.

## Usage

`trf_solve` accepts residual and Jacobian callbacks, a starting point, and
options. `solve_model` accepts a model whose Jacobian defaults to two-point
differences. `solve_data_problem` accepts linear, polynomial, and exponential
data models. `trf_no_bounds` and the `_with` entry points accept an explicit
`HostNumerics` backend.

Malformed input produces a typed `TrfError`. This includes empty or non-finite
starting parameters, non-finite initial residuals, incompatible callback
dimensions, invalid parameter scales, and a non-positive or non-finite
`f_scale` for robust losses.

## Numerical scope

The default solver uses LAPACK 3.12.1's thin SVD for dense Jacobians, including
problems with fewer residuals than parameters. The bidiagonal SVD uses QR for
blocks of up to 25 singular values and divide and conquer for larger blocks.
The reference cases compare all floating-point outputs bit for bit, including
signed zeros.

A step inside the trust region is the Gauss-Newton step. A step on its boundary
comes from MINPACK's `lmpar` method (`TrustRegionSubproblem::MinpackLmpar`),
which also takes the shortest full step where the Jacobian lacks rank. SciPy
computes these steps otherwise; `TrustRegionSubproblem::SciPy` reproduces its
`least_squares` bit for bit.

With `XScale::Jac`, column norms follow NumPy's reduction order, which depends
on the Jacobian's memory order. `trf_solve` and `trf_no_bounds` treat the
Jacobian as row-major, and `solve_model` uses `ResidualModel::jacobian_layout`,
which defaults to SciPy's column-major two-point Jacobian.

## Reference fixtures

The tests, their fixtures and the generators are in the
[git repository](https://github.com/neilberkman/sidereon) and not in the published crate. The generators in `fixtures-generators` write the fixtures in `tests/fixtures`.
Those that call SciPy 1.18.0 and NumPy 2.5.5 run through
`fixtures-generators/run_netlib_reference.sh`, which selects netlib BLAS and
LAPACK 3.12.1 and preloads the portable libm. Each such fixture records the
package versions, library digests, and intercepted libm calls. Values outside
SciPy's binary64 range come from mpmath. `hostlapack_svd.json`, for the
opt-in `hostlapack` backend, holds SciPy 1.18.0 and NumPy 2.5.0 results with
the OpenBLAS LAPACK bundled in their x86-64 wheels.

## License

MIT
