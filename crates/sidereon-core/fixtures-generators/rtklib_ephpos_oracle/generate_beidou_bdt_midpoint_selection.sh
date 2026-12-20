#!/usr/bin/env bash
# Regenerate tests/fixtures/rtk/rtklib_ephpos_beidou_bdt_midpoint_selection.json.
# See beidou_bdt_midpoint_selection.c. The fixture is read by the Rust test
# `beidou_exact_selection_matches_rtklib_across_bdt_offset`.
#
# Usage:
#   RTKLIB_SRC=/path/to/RTKLIB/src bash generate_beidou_bdt_midpoint_selection.sh
#
# RTKLIB_SRC is the `src` directory of a clean RTKLIB demo5 checkout at commit
# 75a2e56275485b21a67bd35bc94bbeb8936e1a74, compiled with -ffp-contract=off and
# the portable libm shim.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIN="75a2e56275485b21a67bd35bc94bbeb8936e1a74"
SRC="$(cd "${RTKLIB_SRC:?set RTKLIB_SRC to the RTKLIB demo5 src directory}" && pwd -P)"
[[ "$SRC" == "$(git -C "$SRC/.." rev-parse --show-toplevel)/src" ]]
[[ "$(git -C "$SRC/.." rev-parse HEAD)" == "$PIN" ]]
[[ -z "$(git -C "$SRC/.." status --porcelain --untracked-files=all -- src)" ]]

OUT="$HERE/../../tests/fixtures/rtk/rtklib_ephpos_beidou_bdt_midpoint_selection.json"
BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT

MATH="$HERE/../portable-math"
FLAGS=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -DENAGLO -DENAQZS -DENAGAL
       -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3 -D_DARWIN_C_SOURCE
       -ffunction-sections -fdata-sections -Wl,--gc-sections)

cargo build --release --offline --locked --manifest-path "$MATH/Cargo.toml" \
    --target-dir "$BUILD/math"
cc "${FLAGS[@]}" -w -I"$SRC" -include "$MATH/math.h" -o "$BUILD/oracle" \
    "$HERE/beidou_bdt_midpoint_selection.c" "$SRC/rtkcmn.c" "$SRC/trace.c" "$SRC/sbas.c" \
    "$BUILD/math/release/libgeometry_oracle_math.a" -lm

{
    printf '{"provenance":{"reference":"RTKLIB demo5","commit":"%s",\n' "$PIN"
    printf '"generator":"fixtures-generators/rtklib_ephpos_oracle/generate_beidou_bdt_midpoint_selection.sh",\n'
    printf '"generator_sha256":"%s",\n' \
        "$(sha256sum "$HERE/beidou_bdt_midpoint_selection.c" | awk '{print $1}')"
    printf '"compiler_flags":"%s -include portable-math/math.h","portable_libm_version":"0.2.16"},\n' \
        "${FLAGS[*]}"
    "$BUILD/oracle"
    printf '}\n'
} > "$BUILD/fixture.json"
python3 -c 'import json, sys; json.load(open(sys.argv[1]))' "$BUILD/fixture.json"
install -m 644 "$BUILD/fixture.json" "$OUT"
echo "wrote $OUT"
