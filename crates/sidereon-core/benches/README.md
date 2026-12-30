# Hotpath benchmark

`cargo bench -p sidereon-core --bench quality_cost` reports mean microseconds
per `chi2_inv` and `chi2_isf` call at degrees of freedom 1, 4, 8, 12, 30, 50,
100, 1000 and 100000. After an untimed warmup, each mean covers 200 repetitions of the same thirteen
probabilities, from 1e-300 through 1-1e-9. There is no wall-clock assertion.
`cargo test --release -p sidereon-core --lib distribution_cost_components -- --ignored --nocapture`
also reports normalization/residual costs and the full noncentral reference-grid
cost, separately from normal tests.

`cargo bench -p sidereon-core --bench epoch_frames` prints milliseconds per
call for `visible_from_satellites`, `look_angle_batch_serial` and
`ground_track_batch_serial` at 1, 10 and 143 satellites over 1 and 51 epochs,
one minute apart. It has no wall-clock assertion.

`cargo bench -p sidereon-core --bench workflow_paths` exercises the five
end-to-end workflow hot paths on self-contained synthetic inputs: SP3 + IONEX
observable prediction with media corrections, close approaches with
collision probability, SRTM HGT/DTED/terrain-store and product loading, SGP4
catalog batch propagation, and 1-vs-N TCA screening. It has no wall-clock
assertion.

`cargo bench -p sidereon-core --bench source_localization` measures
`locate_source_with` for arrays of 5, 8 and 16 sensors in two and three
dimensions, with arrival times and with time differences, each without and with
the influence of each sensor. Further cases, all in three dimensions with
arrival times, have positions in map coordinates (8 and 16 sensors) and the
Cauchy loss (8 sensors). One iteration solves 64 events. The heap allocations
per event are printed before each case. The group `source_localization_parts`
measures the closed-form start, `source_dop` and `source_crlb` alone, and
`source_localization_batch` the serial and the parallel batch of 1,024 events. It
has no wall-clock assertion.

`hotpath.rs` measures the observable batch paths, the ARAIM snapshot solver
(`Conservative`, `MaastAutomatic`, and `AddFirstPass` on the 10-satellite
dual-constellation LPV-200 geometry, and `Conservative` with one more satellite
on a clock of its own), the dynamic linear
algebra sizes used by precise positioning (normal products and Cholesky
decompositions at orders 50, 200, and 500, plus `J^T J` for a 2000 by 200
Jacobian), the standalone physical and statistical models
(`SsrVtecMessage::evaluate`, `shapiro_wilk`, `tropo_mapping` with
`MappingModel::Vmf1`, `nequick_g_stec_tecu`, and `solid_earth_tide`), the
two-body anomaly and element conversions (`hotpath_twobody`, with the harder
cases of circular states and of orbits near a parabola), initial orbit
determination (`gibbs`, `hgibbs`, and `gauss_angles`), Lambert transfers
(`battin` without and with a full revolution), and Clohessy-Wiltshire relative
motion (`cw_stm` and `cw_propagate`).

The group `hotpath_model_cases` holds cases of the models whose cost differs from
that of the rows above: `nequick_g_delay_m`, vertical rays and rays from an orbit,
VMF1 in the zenith and samples with equal gaps, whose results lie next to a double
and take more digits, and samples of 3 and 5,000 values. The CI limits do not
apply to it.

With `RUSTFLAGS="--cfg exact_math"` it also measures the double-double product,
`sin_cos`, `atan2`, `exp`, `ln` and normal tail of the crate-private module
`src/astro/math/exact`, which it then compiles by path, and the fast arithmetic
of NeQuick-G:

```text
RUSTFLAGS="--cfg exact_math" cargo bench -p sidereon-core --bench hotpath -- hotpath_exact
```

These rows are off by default because the job below also builds this file
against the merge base, which may lack them.

The CI performance job checks the merge-base implementation and the branch
implementation back to back on the same `ubuntu-latest` runner. It runs the
same benchmark source against both trees, then fails if the branch mean of an
enforced case exceeds the merge-base mean by more than 1.25x:

```text
cargo bench -p sidereon-core --bench hotpath -- --noplot --sample-size 10 --measurement-time 1
python3 crates/sidereon-core/benches/check_hotpath.py BASE/criterion BRANCH/criterion
```

The gate covers the 12 application cases, the four `hotpath_araim` cases, the
seven portable linear-algebra cases, the 10 standalone model cases, the 23 two-body conversion cases, the
five `hotpath_iod` cases, and the two `hotpath_relative` cases. Every one of
them is held to the limit.
`BASE/criterion` and `BRANCH/criterion` are the two output trees produced in
that job. Both trees are uploaded as the `hotpath-criterion` artifact so a
failure can be inspected without rerunning the benchmark. There is no committed
absolute performance baseline to refresh; local comparisons should use the same
merge-base procedure and this checker.
