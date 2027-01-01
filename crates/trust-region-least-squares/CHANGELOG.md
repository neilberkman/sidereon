# Changelog

All notable changes to `trust-region-least-squares` are documented here.

## [Unreleased]

## [0.16.1] - 2026-12-31

### Changed

- The published crate is 0.2 MB, where 0.16.0 was 1.5 MB. It leaves out tests, benchmarks, generators and this changelog, which are in the git repository. The library is the same.

## [0.16.0] - 2026-12-30

### Added

- `HostNumerics::singular_values` and `HostNumerics::singular_values_and_vt` give the parts of `HostNumerics::svd` that a caller reads, with the same bits and the same errors. `NetlibNumerics` leaves out the work for the other vectors; for every other backend the default methods call `svd`.

### Changed

- `NetlibNumerics::svd` and `fortran_matvec` keep the work arrays of small matrices on the stack instead of the heap. The results are the same to the last bit.

## [0.15.0] - 2026-12-24

### Added

- `with_*` setters for the fields of `BvlsOptions`, `NnlsOptions` and `QpOptions`. A setter of an `Option` field takes the `Option`.
- `Loss::label` and `Loss::from_label` with SciPy's names `linear`, `soft_l1`, `huber`, `cauchy` and `arctan`.
- `solve_drop_one_with_options`, `solve_drop_one_serial_with_options` and `solve_perturbed_with_options` take `TrfSolveOptions`.

### Changed

- The default `TrustRegionSubproblem` is `MinpackLmpar` instead of `SciPy`, so every solve that states no subproblem uses it: `trf_solve`, `trf_no_bounds`, `trf_no_bounds_with_layout`, `trf_solve_2point`, `solve_model`, `solve_model_with`, `solve_data_problem`, the leave-one-out and multi-start solves, and `TrfSolveOptions::default`. SciPy's method skips the feasible shortest step where the Jacobian lacks rank and can return a step that raises the cost. In 300 solves of each of six full-rank problems from varied starts both reach the same minimum, with parameters within 5.1e-5 of each other and up to 1.6 % more or fewer evaluations. Where the Jacobian lacks rank the parameters differ along the directions the residuals do not depend on. `TrustRegionSubproblem::SciPy` keeps the bits of SciPy's `least_squares`, and `solve_lsq_trust_region` stays SciPy's function.

### Fixed

- A cost beyond the range of binary64 ends every solve with `TrfError::Backend`, whose `out_of_range` names the number, unless the solve with scaled residuals ends. `trf_no_bounds_with_layout`, `solve_model_with` and the leave-one-out and multi-start solves returned a result with an infinite cost, and a leave-one-out cost change could be NaN.

## [0.14.0] - 2026-12-22

### Added

- `lsq_linear_bvls` fits a dense linear model with lower, upper, and fixed parameter bounds. Parameters, residuals and cost are those of the exact minimizer for the given `f64` data, each rounded once. Dependent columns give the minimizer of least norm.
- `nnls` fits dense linear models with non-negative coefficients using Lawson–Hanson, with parameters and a residual norm of the same accuracy.
- BVLS and NNLS accept prior parameters or active bounds for repeated linear fits and expose their factorization counts. A start changes the work and not the result, except where an iteration limit or the limit of work ends a solve.
- `solve_dense_qp` minimizes strictly convex dense quadratic objectives with linear constraints and bounds and reports their active constraints and multipliers. Solution, objective and multipliers are those of the exact minimizer for the given `f64` data, each rounded once, and multipliers that are not unique have the least norm. Infeasible, unbounded and nonconvex problems are decided exactly. If the constraints have no common point, often by rounding as with `x = 0.1`, `y = 0.2` and `x + y = 0.3`, all equalities and inequalities are relaxed by `QpOptions::tolerance`, and the result has the status `QpStatus::Relaxed`.
- `trf::TrustRegionSubproblem` (`SciPy`, `MinpackLmpar`), `trf::TrfSolveOptions`,
  `trf::solve_lsq_trust_region_lmpar`, `trf::trf_solve_with_options`,
  `trf::trf_no_bounds_with_options`, `model::solve_model_with_options`, and
  `model::solve_model_with_host_and_options` add an opt-in Moré (1977) / MINPACK
  `lmpar` safeguarded trust-region subproblem solver (reachable from `TrfOptions`
  via `with_subproblem`). It tests the feasible minimum-norm pseudoinverse step
  on rank-deficient and underdetermined Jacobians, evaluates stopping criteria
  before updating the damping parameter, keeps the damping parameter finite and
  non-negative, and guarantees a step no worse than the zero step. Defaults
  keep SciPy's exact bits unchanged.
- `numdiff::DiffStep` (`Default`, `Scalar`, `PerParameter`),
  `numdiff::FiniteDiffScaling` (`Unscaled`, `FromXScale`),
  `numdiff::compute_absolute_step_2point_with_diff_step`,
  `numdiff::compute_absolute_step_2point_with_x_scale`,
  `numdiff::approx_derivative_2point_with_diff_step`,
  `numdiff::approx_derivative_2point_with_x_scale`,
  `trf::jacobian_2point_with_step`, `trf::jacobian_2point_with_x_scale`,
  `trf::trf_solve_2point`, and `trf::trf_no_bounds_2point` add SciPy-compatible
  relative finite-difference steps (`diff_step`) and an opt-in mode taking the
  step floor from `x_scale` (reachable from `TrfOptions` via `with_diff_step`
  and `with_diff_step_scaling`). Default finite-difference steps are unchanged.
- Solves with `TrfSolveOptions` return finite numbers only. Where squares of
  residuals overflow on the way, they take a larger unit, and a final cost out
  of range is an error. Solves with `TrfOptions` report it as infinity, as before.
- `trf::TrfError::out_of_range` and `trf::OutOfRange` tell which number ended a
  solve beyond the range of `f64`: the cost at the initial parameters or at a
  step, the gradient, the sum of the squares of the parameters or of a step (as
  they are or divided by `x_scale`), or another number inside a step. The error's
  text says so too, in place of texts such as "non-finite Netlib operand", and
  `source()` of such an error is `None`. Residuals or parameters above about
  `1e154` have squares beyond that range, and a solve that starts there can be
  refused although its minimum is in range. Higher powers inside a step can leave
  the range earlier, for instance for a residual of `1e70` with a start at
  `1e-100`. Scale such a problem. The steps and results of all other solves are
  unchanged.

### Fixed

- The built-in loss functions, `trf::NalgebraThinSvd`, `trf::compute_jac_scale`, and the solver's dot products give the same bits on every target. They no longer use the platform's math library or processor-dependent matrix kernels, so results can change in the last bits.

## [0.13.1] - 2026-12-18

### Fixed

- Robust-loss second derivatives evaluate their integer powers by repeated
  multiplication on every target. On Windows GNU they called the C library's
  `pow`, which could change the last bits of fits with a robust loss.

## [0.13.0] - 2026-12-17

### Added

- `NetlibNumerics::without_contraction` selects separate multiplication and
  addition in netlib BLAS and LAPACK.

### Fixed

- An initially converged fit with Jacobian scaling returns its result when the
  initial trust radius would require a non-finite operand.

## [0.12.0] - 2026-12-14

### Added

- `NetlibNumerics` and `trf::trf_solve` expose the default netlib backend
  and dense unbounded solver. `NetlibNumerics` rejects non-finite operands
  before evaluation.
- `LossFunction::cost_only_with` evaluates the cost with the supplied
  backend's Cauchy and arctangent loss operations.
- `trf::JacobianLayout`, `trf::trf_no_bounds_with_layout`,
  `trf::compute_jac_scale_with_layout`, and
  `model::ResidualModel::jacobian_layout` select the NumPy memory order whose
  column norms `XScale::Jac` reduces.

### Changed

- `solve_model`, `solve_data_problem`, and the serial and parallel batch
  defaults use netlib for the SVD, dot products, matrix-vector products, and
  robust losses. Parameters, costs, residuals, Jacobians, gradients,
  optimality, evaluation counts, statuses, and batch cost deltas can change.
- `trf::compute_grad` uses the netlib Jacobian transpose product.
- The default dense solve accepts underdetermined problems. Thin SVD follows
  `DGESDD`: the QR or LQ path from `int(11 min(m, n) / 6)` rows or columns,
  lower bidiagonal reduction for wide matrices, blocked reflectors, blocked
  factorizations above 128 singular values, and the divide-and-conquer
  bidiagonal SVD above 25 singular values. Zero singular values are positive.
- With `XScale::Jac`, column norms follow NumPy's reduction. `trf_no_bounds`,
  `trf_solve`, and `compute_jac_scale` sum a single column pairwise and
  several columns row by row, as for a row-major array. `solve_model`,
  `solve_data_problem`, and the batch solves sum each column pairwise, as for
  SciPy's column-major two-point Jacobian.
- Gradient reductions that overflow can return a finite result after
  cancellation.
- Robust costs and reweighting preserve finite results when SciPy's squared
  ratio, squared scale, or derivative denominator overflows. Underflow keeps
  SciPy's arithmetic. The checked loss methods report invalid scales and
  residuals.
- `BuiltinResidual::Exponential` uses portable exponential evaluation in
  the residual and analytic Jacobian.
- Solves whose final parameters, residuals, Jacobian, or gradient are not
  finite return an error. A final cost above the binary64 range is reported
  as infinity, and a trial step whose cost exceeds that range is rejected, as
  in SciPy. With the linear loss, a cost whose unscaled dot product overflows
  is formed from the halved residuals, so the residual `[2^512]` has cost
  `2^1023`.
- The leave-one-out solves return an error when the base cost and a
  re-solve's cost both exceed the binary64 range, because their difference is
  undefined.

## [0.11.0] - 2026-08-30

### Added

- Defaulted `HostNumerics::log1p` and `HostNumerics::atan` hooks for callers
  that need portable robust-loss results. `LossFunction::evaluate_with` and
  `rho_for_loss_with` consult these hooks for the Cauchy and Arctan losses;
  `Ok(None)` preserves the crate's existing host-`f64` behavior.

## [0.10.0] - 2026-08-22

### Added

- A host-runtime numerics backend seam for bit-exact reproduction of a pinned
  SciPy/NumPy runtime. `HostNumerics::power` routes elementwise
  `values ** exponent`, and `HostNumerics::power_scalar` routes scalar power;
  both default to `Ok(None)` to retain the pure-Rust calculation. Supplied
  vector results are length-checked and failures remain typed.
- `LossFunction::evaluate_with` and `rho_for_loss_with`, routing the robust-loss
  derivative powers (`z ** -0.5` and `z ** -1.5`) through the host backend.
  Huber dispatches the compressed `z[z > 1]` subset and soft-L1 dispatches the
  full `1 + z` vector. Losses and cost-only paths without a NumPy `power` call
  do not dispatch.
- Scalar-power routing for both trust-region alpha seeds written by SciPy as
  `(alpha_lower * alpha_upper) ** 0.5`. Direct square roots, including the
  exactly representable finite-difference step, remain direct operations.
- `LapackSvd::install`, `LapackSvd::installed`, and
  `LapackSvd::with_numpy_blas_path` for a write-once process record of the
  pinned runtime. Conflicting configuration returns
  `LapackError::ConflictingHostInstall`.
- Host NumPy vector-power dispatch reproducing the stride-0 scalar-exponent
  table (`-1.0` division, `0.0` literal one, `0.5` square root, `1.0` identity,
  and `2.0` multiplication) before using the runtime's `__svml_pow8` or scalar
  `npy_pow`/platform-`pow` fall-through kernel. Vector and scalar power
  deliberately disagree for `(-0.0) ** 0.5`, because NumPy's vector square-root
  row preserves negative zero while its scalar `pow` returns positive zero. A
  configured backend that cannot bind the selected runtime still fails closed.

### Changed

- **Breaking:** renamed the `ThinSvd` trait to `HostNumerics`, `SvdError` to
  `BackendError`, `TrfError::Svd` to `TrfError::Backend`, and
  `LossError::Host` to `LossError::Backend`. No compatibility aliases are
  provided.
- **Breaking:** removed the dedicated `power3` hook. The
  `phi_and_derivative` `denom ** 3` expression now calls the unified
  `HostNumerics::power(values, 3.0)` hook. A configured but unresolvable host
  therefore returns a typed error instead of quietly using Rust arithmetic;
  `Ok(None)` still explicitly declines to the Rust fallback.

## [0.9.2] - 2026-07-20

- Included the repository MIT license and SciPy's full BSD 3-Clause terms in
  the crates.io source package. Numerical behavior and public APIs are
  unchanged.

## [0.9.1]

### Added

- A generic, data-driven solver surface so callers can use the engine without
  hand-wiring closures or an SVD backend: a default in-crate `NalgebraThinSvd`
  plus `trf_solve`; a `ResidualModel` trait with `solve_model`; built-in residual
  kinds (`BuiltinResidual::{Linear, Polynomial, Exponential}`) driven through
  `DataProblem` and `solve_data_problem`, with residual and Jacobian evaluated
  entirely in Rust (no per-iteration host-language callback).
- Batch leave-one-out / perturbed re-solve entries for the RAIM/FDE pattern:
  `solve_drop_one`, `solve_perturbed`, `solve_data_problem_drop_one` (rayon), and
  bit-identical serial twins (`solve_drop_one_serial`,
  `solve_data_problem_drop_one_serial`, ...) for single-threaded and wasm
  consumers.

### Changed

- Retargeted the bit-exact parity fixtures to the latest SciPy (1.18.0 / NumPy
  2.5.0). The replays reproduce SciPy bit-for-bit only on a non-AVX-512 x86_64
  host and are skipped by default; opt in with `SIDEREON_BITEXACT=1` (see
  `scripts/bitexact_gate.sh`).

- Removed the `nalgebra`, `rayon`, and `host-lapack` cargo features. There is now
  one build with every capability compiled in: the `nalgebra` thin-SVD backend,
  the `rayon`-fanned leave-one-out / multi-start batch paths, and the bit-exact
  host-LAPACK backend are all always available. The host-LAPACK backend is
  selected at runtime by pointing `TRUST_REGION_LEAST_SQUARES_LAPACK_PATH` at the
  host LAPACK/BLAS library (no feature flag, no recompile). The only remaining
  feature is `trace`, which gates zero-cost-when-off diagnostic output through the
  hot solver loop.
