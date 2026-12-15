#!/usr/bin/env bash
# Regenerate tests/fixtures/rtk/rtklib_dgnss_rover.json: code-differential rover
# solves of fixed base and rover observations by RTKLIB demo5 `estpos`
# (driver.c), with the doubled covariance blocks and the baseline formed from
# RTKLIB's returned state and inverse normal matrix by Skyfield and NumPy
# (assemble.py), and the single-point solver's default solve of the same rover
# from SciPy's trust-region solve and RTKLIB's `rescode` rows and `estpos` steps
# (default_solve.py, rover_rows.c).
#
# usage: RTKLIB_SRC=... PYTHON=... ./generate.sh
#
# RTKLIB_SRC is the `src` directory of RTKLIB demo5 at
# 75a2e56275485b21a67bd35bc94bbeb8936e1a74, compiled with the scalar matrix
# routines (no LAPACK), contraction disabled and the portable libm shim, as
# rtklib_spp_oracle/generate.sh compiles it. PYTHON runs NumPy 2.5.5, SciPy
# 1.18.0, mpmath 1.4.1 and Skyfield 1.54 under the portable libm preload, on
# FlexiBLAS 3.5.0 and netlib Reference BLAS/LAPACK 3.12.1 built here with
# contraction disabled, as generate_source_localization.sh builds them.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
generators="$(cd "$here/.." && pwd -P)"
fixtures="$(cd "$here/../../tests/fixtures" && pwd -P)"
src="$(cd "${RTKLIB_SRC:?set RTKLIB_SRC to the RTKLIB demo5 src directory}" && pwd -P)"
pin=75a2e56275485b21a67bd35bc94bbeb8936e1a74
[[ "$src" == "$(git -C "$src/.." rev-parse --show-toplevel)/src" ]]
[[ "$(git -C "$src/.." rev-parse HEAD)" == "$pin" ]]
[[ -z "$(git -C "$src/.." status --porcelain --untracked-files=all -- src)" ]]

build="$(mktemp -d)"
trap 'rm -rf "$build"' EXIT

archive="$build/flexiblas-3.5.0.tar.gz"
curl --fail --location --silent --show-error \
    https://codeload.github.com/mpimd-csc/flexiblas/tar.gz/refs/tags/v3.5.0 -o "$archive"
printf '%s  %s\n' 175bd4ad7b44348c5dc0531c7a0169ad451cbc9a3d018dd17f01d4a0d0244680 "$archive" \
    | sha256sum --check --status
tar -xf "$archive" -C "$build"
fp_flags='-ffp-contract=off -fno-fast-math'
cmake -S "$build/flexiblas-3.5.0" -B "$build/netlib" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$build/install" \
    -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_C_FLAGS="$fp_flags" -DCMAKE_Fortran_FLAGS="$fp_flags" \
    -DLAPACK_API_VERSION=3.12.1 -DLAPACKE=OFF -DBLAS_AUTO_DETECT=OFF \
    -DTESTS=OFF -DEXAMPLES=OFF -DLTO=OFF > "$build/configure.log" 2>&1 \
    || { tail -n 60 "$build/configure.log" >&2; exit 1; }
cmake --build "$build/netlib" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}" \
    > "$build/netlib.log" 2>&1 || { tail -n 60 "$build/netlib.log" >&2; exit 1; }
cmake --install "$build/netlib" > "$build/install.log" 2>&1 \
    || { tail -n 60 "$build/install.log" >&2; exit 1; }

math="$generators/portable-math"
cargo +1.98.1 build --release --locked --features preload \
    --manifest-path "$math/Cargo.toml" --target-dir "$build/math" >&2
options=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -w
         -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3
         -D_DARWIN_C_SOURCE)
flags=("${options[@]}" "-I$build" "-I$src" -include "$math/math.h")

# `rescode` reads the code through the driver's `corrected_prange`.
sed 's/if ((P=prange(obs+i,nav,opt,&vmeas))==0.0) continue;/if ((P=corrected_prange(obs+i,nav,opt,\&vmeas))==0.0) continue;/' \
    "$src/pntpos.c" > "$build/pntpos.c"
[[ "$(grep -c 'corrected_prange' "$build/pntpos.c")" == 1 ]]
[[ "$(grep -c 'prange(' "$build/pntpos.c")" == "$(grep -c 'prange(' "$src/pntpos.c")" ]]

for unit in rtkcmn trace rinex rtkpos postpos solution lambda geoid sbas preceph \
    ephemeris options ppp ppp_ar rtcm rtcm2 rtcm3 rtcm3e ionex tides sofa; do
    cc "${flags[@]}" -c "$src/$unit.c" -o "$build/$unit.o"
done
cc "${flags[@]}" -o "$build/driver" "$here/driver.c" "$build"/*.o \
    "$build/math/release/libgeometry_oracle_math.a" -lm

# The same sources, position-independent, for the default solve's rows and
# steps. rover_rows.c includes ephemeris.c and the routed pntpos.c.
library_sources=()
for unit in rtkcmn trace rinex rtkpos postpos solution lambda geoid sbas preceph \
    options ppp ppp_ar rtcm rtcm2 rtcm3 rtcm3e ionex tides sofa; do
    library_sources+=("$src/$unit.c")
done
cc "${flags[@]}" -fPIC -shared -Wl,-Bsymbolic -Wl,-z,defs -o "$build/rover_rows.so" \
    "$here/rover_rows.c" "${library_sources[@]}" \
    -L"$build/math/release" -Wl,-rpath,"$build/math/release" -lgeometry_oracle_math -lm

nav="$fixtures/nav/ESBC00DNK_R_20201770000_01D_MN.rnx"
"$build/driver" "$nav" > "$build/rtklib.json"

PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 FLEXIBLAS=netlib \
    LD_LIBRARY_PATH="$build/install/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    SOURCE_NETLIB_LIBDIR="$build/install/lib" SOURCE_NETLIB_FP_FLAGS="$fp_flags" \
    LD_PRELOAD="$build/math/release/libgeometry_oracle_math.so" \
    PORTABLE_MATH_COUNTS_FILE="$build/counts" \
    DGNSS_ROVER_ROWS="$build/rover_rows.so" \
    RTKLIB_REVISION="$pin" \
    RTKLIB_FLAGS="${options[*]} -include portable-math/math.h; scalar matrix routines" \
    RTKLIB_CC="$(cc --version | sed -n '1p')" \
    "${PYTHON:-python3}" "$here/assemble.py" "$build/rtklib.json" "$nav" \
    "$fixtures/rtk/rtklib_dgnss_rover.json"
