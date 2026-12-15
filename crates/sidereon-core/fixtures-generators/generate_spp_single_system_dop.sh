#!/usr/bin/env bash
# spp_single_system_dop.json from NumPy 2.5.5 on FlexiBLAS 3.5.0, with the
# Reference LAPACK 3.12.1 backend that build_netlib_reference.sh builds and the
# portable-math preload. The ignored test one_system_dop_geometry_input writes
# the final rows of the GPS-only L0 solution for the generator to read. That
# solve's trust-region stage follows the SciPy 1.18.0 fits in
# spp_trf_solution.json, made on FlexiBLAS 3.5.0 and netlib 3.12.1 built with
# -ffp-contract=off -fno-fast-math by generate_spp_trf_solution.sh, and the
# fixture's provenance records that build.
#
# usage: PYTHON=<NumPy 2.5.5, SciPy 1.18.0, mpmath 1.4.1, Skyfield 1.54> \
#     fixtures-generators/generate_spp_single_system_dop.sh
#
# LAPACK_ARCHIVE is passed on to build_netlib_reference.sh.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

bash "$here/build_netlib_reference.sh" "$work/netlib"
cargo build --release --offline --locked --features preload \
    --manifest-path "$here/portable-math/Cargo.toml" --target-dir "$work/math"
SPP_DOP_GEOMETRY="$work/geometry.json" cargo test --offline --locked \
    --manifest-path "$here/../Cargo.toml" --lib \
    -- --ignored --exact spp::tests::one_system_dop_geometry_input
PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 FLEXIBLAS=netlib \
    NETLIB_REFERENCE="$work/netlib/libnetlib_reference.so" \
    LD_PRELOAD="$work/math/release/libgeometry_oracle_math.so" \
    PORTABLE_MATH_COUNTS_FILE="$work/counts" \
    "${PYTHON:-python3}" "$here/generate_spp_single_system_dop.py" --geometry "$work/geometry.json"
