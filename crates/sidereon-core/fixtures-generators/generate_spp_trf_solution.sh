#!/usr/bin/env bash
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
src="$(cd "${RTKLIB_SRC:?}" && pwd -P)"
revision=968da9a5791bed08767758409664a317cd90a302
[[ "$src" == "$(git -C "$src/.." rev-parse --show-toplevel)/src" ]]
[[ "$(git -C "$src/.." rev-parse HEAD)" == "$revision" ]]
[[ -z "$(git -C "$src/.." status --porcelain --untracked-files=all -- src)" ]]
xsf="${XSF_SRC:?set XSF_SRC to the SciPy 1.18.0 xsf source directory}"
xsf_headers=9025f7eca16fc95190185ff49918457c1810766add24218bdae8989b55719ea7
xsf_actual="$(cd "$xsf" && find include/xsf -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum)"
[[ "${xsf_actual%% *}" == "$xsf_headers" ]]
build="$(mktemp -d)"
trap 'rm -rf "$build"' EXIT
cargo build --release --locked --features preload \
    --manifest-path "$here/portable-math/Cargo.toml" --target-dir "$build/math"
options=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -fPIC
         -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3)
flags=("${options[@]}" "-I$src" -include "$here/portable-math/math.h")
cc "${flags[@]}" -shared -o "$build/states.so" \
    "$here/rtklib_spp_oracle/spp_broadcast_states.c" \
    "$src"/{rtkcmn,trace,rinex,sbas,preceph,ionex,sofa}.c \
    -L"$build/math/release" -Wl,-rpath,"$build/math/release" -lgeometry_oracle_math -lm
PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 FLEXIBLAS=netlib \
    LD_PRELOAD="$build/math/release/libgeometry_oracle_math.so" \
    PORTABLE_MATH_COUNTS_FILE="$build/counts" SPP_BROADCAST_STATES="$build/states.so" \
    SPP_BROADCAST_CFLAGS="${options[*]} -I\$RTKLIB_SRC -include portable-math/math.h" \
    XSF_INCLUDE="$xsf/include" \
    RTKLIB_REVISION="$revision" "${PYTHON:-python3}" "$here/generate_spp_trf_solution.py"
