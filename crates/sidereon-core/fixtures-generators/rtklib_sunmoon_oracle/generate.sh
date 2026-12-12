#!/usr/bin/env bash
# Regenerate tests/fixtures/bodies/sun_moon_eci_rtklib.json: the analytic
# branches of RTKLIB `sunpos_eci` and `moonpos_eci` at century arguments from
# 1950 to 2100. See rtklib_sunmoon_oracle.c and README.md.
#
# usage: RTKLIB_SRC=/path/to/RTKLIB/src ./generate.sh
#
# RTKLIB_SRC is the `src` directory of a clean RTKLIB demo5 checkout at commit
# 75a2e56275485b21a67bd35bc94bbeb8936e1a74. rtkcmn.c is compiled with
# -ffp-contract=off and the portable libm shim, which is also preloaded.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../tests/fixtures/bodies/sun_moon_eci_rtklib.json"
SRC="$(cd "${RTKLIB_SRC:?set RTKLIB_SRC to the RTKLIB demo5 src directory}" && pwd -P)"
PIN=75a2e56275485b21a67bd35bc94bbeb8936e1a74
[[ "$SRC" == "$(git -C "$SRC/.." rev-parse --show-toplevel)/src" ]]
[[ "$(git -C "$SRC/.." rev-parse HEAD)" == "$PIN" ]]
[[ -z "$(git -C "$SRC/.." status --porcelain --untracked-files=all -- src)" ]]
BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT

case "$(uname -s)" in
    Darwin) GC=-Wl,-dead_strip; PRELOAD=DYLD_INSERT_LIBRARIES; SUFFIX=dylib ;;
    *) GC=-Wl,--gc-sections; PRELOAD=LD_PRELOAD; SUFFIX=so ;;
esac

# Section garbage collection drops the rtkcmn.c functions that call into
# other RTKLIB units; only trace.c is linked beside it.
MATH="$HERE/../portable-math"
FLAGS=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -ffunction-sections -fdata-sections)
LINK=("$GC" -lm -pthread)
cargo +1.98.1 build --release --offline --locked --features preload \
    --manifest-path "$MATH/Cargo.toml" --target-dir "$BUILD/math" >&2
cc "${FLAGS[@]}" -I"$SRC" -include "$HERE/../astrodynamics/reference_math.h" \
    "$HERE/rtklib_sunmoon_oracle.c" "$SRC/trace.c" \
    "$BUILD/math/release/libgeometry_oracle_math.a" "${LINK[@]}" -o "$BUILD/oracle"

{
    printf '{"provenance": {\n'
    printf '  "generator": "fixtures-generators/rtklib_sunmoon_oracle/generate.sh",\n'
    printf '  "rtklib": "rtklibexplorer/RTKLIB demo5 %s",\n' "$PIN"
    printf '  "source_functions": ["sunpos_eci", "moonpos_eci", "ast_args"],\n'
    printf '  "compiler": "%s",\n' "$(cc --version | sed -n '1p')"
    printf '  "compiler_flags": "%s -include astrodynamics/reference_math.h",\n' "${FLAGS[*]}"
    printf '  "linker_flags": "%s",\n' "${LINK[*]}"
    printf '  "portable_libm": "0.2.16, static shim and %s",\n' "$PRELOAD"
    printf '  "rustc": "%s"\n' "$(rustc +1.98.1 --version)"
    printf ' },\n'
    env "$PRELOAD=$BUILD/math/release/libgeometry_oracle_math.$SUFFIX" "$BUILD/oracle"
    printf '}\n'
} > "$BUILD/out.json"
mv "$BUILD/out.json" "$OUT"
printf 'wrote %s\n' "$OUT" >&2
