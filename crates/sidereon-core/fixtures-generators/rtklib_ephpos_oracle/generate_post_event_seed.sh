#!/usr/bin/env bash
# Regenerate tests/fixtures/rtk/rtklib_ephpos_post_event_seed.json. See
# post_event_seed.c. The fixture is read by the Rust test
# `post_event_seed_matches_rtklib_ephpos`.
# Usage: bash generate_post_event_seed.sh <demo5 source archive>
# Source: https://codeload.github.com/rtklibexplorer/RTKLIB/tar.gz/75a2e56275485b21a67bd35bc94bbeb8936e1a74
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIN="75a2e56275485b21a67bd35bc94bbeb8936e1a74"
ARCHIVE="${1:?supply the RTKLIB demo5 source archive}"
ARCHIVE_SHA256="7a09ec8620ae303e7aba6dc5da4d7cc72bc12a55350046294160f507f1097479"
FIX="$HERE/../../tests/fixtures"
NAV_NAME="nav/BRDC00IGS_R_20240050000_01D_MN_G03_G04_G05.rnx"
OUT="$FIX/rtk/rtklib_ephpos_post_event_seed.json"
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
cc "${FLAGS[@]}" -w -I"$SRC" -include "$MATH/math.h" -o "$BUILD/oracle" \
    "$HERE/post_event_seed.c" "$SRC/rinex.c" "$SRC/rtkcmn.c" "$SRC/trace.c" "$SRC/sbas.c" \
    "$BUILD/math/release/libgeometry_oracle_math.a" -lm

{
    printf '{"provenance":{"reference":"RTKLIB demo5","commit":"%s","archive_sha256":"%s",\n' \
        "$PIN" "$ARCHIVE_SHA256"
    printf '"generator":"fixtures-generators/rtklib_ephpos_oracle/generate_post_event_seed.sh",\n'
    printf '"generator_sha256":"%s",\n' \
        "$(sha256sum "$HERE/post_event_seed.c" | awk '{print $1}')"
    printf '"compiler_flags":"%s -include portable-math/math.h","portable_libm_version":"0.2.16"},\n' \
        "${FLAGS[*]}"
    printf '"nav":"%s","nav_sha256":"%s",\n' "$NAV_NAME" \
        "$(sha256sum "$FIX/$NAV_NAME" | awk '{print $1}')"
    "$BUILD/oracle" "$FIX/$NAV_NAME"
    printf '}\n'
} > "$BUILD/fixture.json"
python3 -c 'import json, sys; json.load(open(sys.argv[1]))' "$BUILD/fixture.json"
install -m 644 "$BUILD/fixture.json" "$OUT"
echo "wrote $OUT"
