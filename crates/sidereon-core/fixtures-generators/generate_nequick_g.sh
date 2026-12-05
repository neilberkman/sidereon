#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

here=$(cd "$(dirname "$0")" && pwd)
source_dir=$(cd "${1:?}" && pwd)
revision=02701f280fcfd1c7909a1d1bbc348bc55c625832
[[ $(git -C "$source_dir" rev-parse HEAD) == "$revision" ]]
[[ -z $(git -C "$source_dir" status --porcelain --untracked-files=all -- src/lib) ]]
lib="$source_dir/src/lib"
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT

math=(--release --locked --manifest-path "$here/portable-math/Cargo.toml" --target-dir "$build/math")
cargo build "${math[@]}"
# NDEBUG as in the reference's release build: its longitude wrap asserts on
# valid negative grid indices.
flags=(-std=c11 -O2 -ffp-contract=off -fno-fast-math -DNDEBUG -DFTR_MODIP_CCIR_AS_CONSTANTS
       -I"$lib/private" -I"$lib/public" -include "$here/portable-math/math.h"
       -include "$here/nequick_g_math.h")
cc "${flags[@]}" "$here/nequick_g_jrc.c" "$lib"/*.c "$lib"/CCIR/*.c \
    "$build/math/release/libgeometry_oracle_math.a" -lm -o "$build/nequick_g"

printf '# European Commission JRC NeQuick-G 0.1 (2019-12-10)\n'
printf '# https://github.com/odrisci/NeQuickJRC/tree/%s\n' "$revision"
printf '# %s\n' "$(cc --version | head -n 1)"
printf '# %s\n' "${flags[*]:0:6}"
printf '# libm 0.2.16: asin acos atan atan2 cos exp fmod log pow sin sqrt\n'
printf '# FLT_EVAL_METHOD=0; FE_TONEAREST\n'
printf '# tec_descending: JRC slant TEC from a receiver down to a lower satellite, negative\n'
printf '# tec_chord: JRC electron density, Cartesian composite Simpson (32768 panels; refinement within 1e-8 relative)\n'
"$build/nequick_g" < "$here/nequick_g_cases.tsv" > "$build/tec.tsv"
cat "$build/tec.tsv"

if [[ $# -ge 2 ]]; then
    cargo build "${math[@]}" --features preload
    export PORTABLE_MATH_COUNTS_FILE="$build/intercepted"
    case "$(uname -s)" in
        Darwin)
            preload=(DYLD_INSERT_LIBRARIES="$build/math/release/libgeometry_oracle_math.dylib")
            ;;
        *)
            preload=(LD_PRELOAD="$build/math/release/libgeometry_oracle_math.so")
            ;;
    esac
    env "${preload[@]}" "${PYTHON:-python3}" "$here/nequick_g_delay.py" < "$build/tec.tsv" > "$2"
    if [[ $# == 3 ]]; then
        env "${preload[@]}" "${PYTHON:-python3}" "$here/nequick_g_flux.py" > "$3"
    fi
fi
