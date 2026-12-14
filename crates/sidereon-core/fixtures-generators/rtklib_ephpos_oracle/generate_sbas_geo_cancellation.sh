#!/usr/bin/env bash
# Regenerate tests/fixtures/rtk/rtklib_ephpos_sbas_geo_cancellation.json.
# Usage: bash generate_sbas_geo_cancellation.sh <demo5 source archive>
# Source: https://codeload.github.com/rtklibexplorer/RTKLIB/tar.gz/75a2e56275485b21a67bd35bc94bbeb8936e1a74
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIN="75a2e56275485b21a67bd35bc94bbeb8936e1a74"
ARCHIVE="${1:?supply the RTKLIB demo5 source archive}"
ARCHIVE_SHA256="7a09ec8620ae303e7aba6dc5da4d7cc72bc12a55350046294160f507f1097479"
OUT="$HERE/../../tests/fixtures/rtk/rtklib_ephpos_sbas_geo_cancellation.json"
BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT

printf '%s  %s\n' "$ARCHIVE_SHA256" "$ARCHIVE" | sha256sum --check --status
tar -xzf "$ARCHIVE" -C "$BUILD" "RTKLIB-$PIN/src"
SRC="$BUILD/RTKLIB-$PIN/src"
MATH="$HERE/../portable-math"
FLAGS=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -DENAGLO -DENAQZS -DENAGAL
       -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3 -D_DARWIN_C_SOURCE
       -ffunction-sections -fdata-sections -Wl,--gc-sections)

cargo build --release --offline --locked --manifest-path "$MATH/Cargo.toml" \
    --target-dir "$BUILD/math"
cc "${FLAGS[@]}" -I"$SRC" -include "$MATH/math.h" -o "$BUILD/oracle" \
    "$HERE/sbas_geo_cancellation.c" "$SRC/rtkcmn.c" "$SRC/trace.c" "$SRC/sbas.c" \
    "$BUILD/math/release/libgeometry_oracle_math.a" -lm

{
    printf '{"provenance":{"reference":"RTKLIB demo5","commit":"%s","archive_sha256":"%s",\n' \
        "$PIN" "$ARCHIVE_SHA256"
    printf '"generator":"fixtures-generators/rtklib_ephpos_oracle/generate_sbas_geo_cancellation.sh",\n'
    printf '"compiler_flags":"%s -include portable-math/math.h","portable_libm_version":"0.2.16"},\n' \
        "${FLAGS[*]}"
    "$BUILD/oracle"
    printf '}\n'
} > "$BUILD/fixture.json"
install -m 644 "$BUILD/fixture.json" "$OUT"
