#!/usr/bin/env bash
# Regenerate tests/fixtures/spp_trf_solution.json and the model fields of
# tests/fixtures/spp_trace_L*.json. Pass --solution-only to omit the trace files.
#
# usage: RTKLIB_SRC=... RTKLIB_DEMO5_SRC=... XSF_SRC=... PYTHON=... ./generate_spp_trf_solution.sh
#
# RTKLIB_SRC is the RTKLIB `src` directory at 968da9a5 (EX 2.5.1), which places
# the broadcast satellites. RTKLIB_DEMO5_SRC is RTKLIB demo5 `src` at 75a2e562,
# whose pntpos.c, preceph.c and rtkcmn.c give the measurement terms (geodist, satazel,
# ionocorr, tropcorr, tropmapf, varerr) and the SP3 states (pephpos). PYTHON runs
# NumPy 2.5.5, SciPy 1.18.0, mpmath 1.4.1 and Skyfield 1.54 on FlexiBLAS 3.5.0
# and netlib 3.12.1, built here with contraction disabled.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
src="$(cd "${RTKLIB_SRC:?}" && pwd -P)"
revision=968da9a5791bed08767758409664a317cd90a302
[[ "$src" == "$(git -C "$src/.." rev-parse --show-toplevel)/src" ]]
[[ "$(git -C "$src/.." rev-parse HEAD)" == "$revision" ]]
[[ -z "$(git -C "$src/.." status --porcelain --untracked-files=all -- src)" ]]
demo5="$(cd "${RTKLIB_DEMO5_SRC:?set RTKLIB_DEMO5_SRC to RTKLIB demo5 src at 75a2e562}" && pwd -P)"
demo5_revision=75a2e56275485b21a67bd35bc94bbeb8936e1a74
[[ "$demo5" == "$(git -C "$demo5/.." rev-parse --show-toplevel)/src" ]]
[[ "$(git -C "$demo5/.." rev-parse HEAD)" == "$demo5_revision" ]]
[[ -z "$(git -C "$demo5/.." status --porcelain --untracked-files=all -- src)" ]]
xsf="${XSF_SRC:?set XSF_SRC to the SciPy 1.18.0 xsf source directory}"
xsf_headers=9025f7eca16fc95190185ff49918457c1810766add24218bdae8989b55719ea7
xsf_actual="$(cd "$xsf" && find include/xsf -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum)"
[[ "${xsf_actual%% *}" == "$xsf_headers" ]]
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

cargo build --release --locked --features preload \
    --manifest-path "$here/portable-math/Cargo.toml" --target-dir "$build/math"
options=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -fPIC
         -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3)
flags=("${options[@]}" "-I$src" -include "$here/portable-math/math.h")
cc "${flags[@]}" -shared -o "$build/states.so" \
    "$here/rtklib_spp_oracle/spp_broadcast_states.c" \
    "$src"/{rtkcmn,trace,rinex,sbas,preceph,ionex,sofa}.c \
    -L"$build/math/release" -Wl,-rpath,"$build/math/release" -lgeometry_oracle_math -lm
# Both libraries define RTKLIB's functions; -Bsymbolic keeps each library's
# calls inside it.
measurement_flags=("${options[@]}" -w "-I$demo5" -include "$here/portable-math/math.h")
cc "${measurement_flags[@]}" -shared -Wl,-Bsymbolic -o "$build/measurement.so" \
    "$here/rtklib_spp_oracle/spp_measurement.c" \
    "$here/rtklib_spp_oracle/spp_precise_states.c" \
    "$demo5"/{rtkcmn,trace,rinex,sbas,ephemeris,ionex,sofa}.c \
    -L"$build/math/release" -Wl,-rpath,"$build/math/release" -lgeometry_oracle_math -lm
PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 FLEXIBLAS=netlib \
    LD_LIBRARY_PATH="$build/install/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    SPP_NETLIB_LIBDIR="$build/install/lib" SPP_NETLIB_FP_FLAGS="$fp_flags" \
    LD_PRELOAD="$build/math/release/libgeometry_oracle_math.so" \
    PORTABLE_MATH_COUNTS_FILE="$build/counts" SPP_BROADCAST_STATES="$build/states.so" \
    SPP_BROADCAST_CFLAGS="${options[*]} -I\$RTKLIB_SRC -include portable-math/math.h" \
    SPP_MEASUREMENT="$build/measurement.so" \
    SPP_MEASUREMENT_CFLAGS="${options[*]} -w -I\$RTKLIB_DEMO5_SRC -include portable-math/math.h -shared -Wl,-Bsymbolic" \
    RTKLIB_MEASUREMENT_REVISION="$demo5_revision" \
    XSF_INCLUDE="$xsf/include" \
    RTKLIB_REVISION="$revision" "${PYTHON:-python3}" "$here/generate_spp_trf_solution.py" "$@"
