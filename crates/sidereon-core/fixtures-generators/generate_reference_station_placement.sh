#!/usr/bin/env bash
# Regenerate tests/fixtures/rtk/rtklib_reference_station_placement.json: RTKLIB demo5
# `satposs` placement of the raw base and rover codes of a two-epoch reference-station
# arc, the `rescode` base corrections, and the stacked SciPy fit of the corrected rover
# codes (see generate_reference_station_placement.py). Read by
# tests/static_reference_station.rs.
#
# usage: RTKLIB_DEMO5_SRC=... PYTHON=... ./generate_reference_station_placement.sh
#
# RTKLIB_DEMO5_SRC is RTKLIB demo5 `src` at 75a2e562, built with
# -ffp-contract=off -fno-fast-math, the portable libm 0.2.16 shim and RTKLIB's scalar
# matrix routines, as rtklib_spp_oracle/generate.sh builds it. PYTHON runs NumPy 2.5.5,
# SciPy 1.18.0, mpmath 1.4.1 and Skyfield 1.54 on FlexiBLAS with the netlib Reference
# BLAS/LAPACK 3.12.1 backend.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
demo5="$(cd "${RTKLIB_DEMO5_SRC:?set RTKLIB_DEMO5_SRC to RTKLIB demo5 src at 75a2e562}" && pwd -P)"
revision=75a2e56275485b21a67bd35bc94bbeb8936e1a74
[[ "$demo5" == "$(git -C "$demo5/.." rev-parse --show-toplevel)/src" ]]
[[ "$(git -C "$demo5/.." rev-parse HEAD)" == "$revision" ]]
[[ -z "$(git -C "$demo5/.." status --porcelain --untracked-files=all -- src)" ]]
build="$(mktemp -d)"
trap 'rm -rf "$build"' EXIT
cargo build --release --locked --features preload \
    --manifest-path "$here/portable-math/Cargo.toml" --target-dir "$build/math"
options=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -fPIC
         -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3)
flags=("${options[@]}" -w "-I$demo5" -include "$here/portable-math/math.h")
# The measurement terms, as generate_spp_trf_solution.sh builds them. Both libraries
# define RTKLIB's functions; -Bsymbolic keeps each library's calls inside it.
cc "${flags[@]}" -shared -Wl,-Bsymbolic -o "$build/measurement.so" \
    "$here/rtklib_spp_oracle/spp_measurement.c" \
    "$here/rtklib_spp_oracle/spp_precise_states.c" \
    "$demo5"/{rtkcmn,trace,rinex,sbas,ephemeris,ionex,sofa}.c \
    -L"$build/math/release" -Wl,-rpath,"$build/math/release" -lgeometry_oracle_math -lm
cc "${flags[@]}" -shared -Wl,-Bsymbolic -o "$build/states.so" \
    "$here/rtklib_spp_oracle/reference_station_states.c" \
    "$here/rtklib_spp_oracle/reference_station_residual.c" \
    "$demo5"/{rtkcmn,trace,rinex,sbas,preceph,ionex,sofa}.c \
    -L"$build/math/release" -Wl,-rpath,"$build/math/release" -lgeometry_oracle_math -lm
cd "$here"
PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 FLEXIBLAS=netlib \
    LD_PRELOAD="$build/math/release/libgeometry_oracle_math.so" \
    PORTABLE_MATH_COUNTS_FILE="$build/counts" \
    SPP_MEASUREMENT="$build/measurement.so" \
    REFERENCE_STATION_STATES="$build/states.so" \
    REFERENCE_STATION_CFLAGS="${options[*]} -w -I\$RTKLIB_DEMO5_SRC -include portable-math/math.h -shared -Wl,-Bsymbolic" \
    REFERENCE_STATION_CC="$(cc --version | sed -n '1p')" \
    RTKLIB_REVISION="$revision" \
    "${PYTHON:-python3}" "$here/generate_reference_station_placement.py" "$@"
