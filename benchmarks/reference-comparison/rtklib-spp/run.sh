#!/usr/bin/env bash
# rtklib-spp: RTKLIB demo5 `pntpos` against Sidereon's single-point solve, per
# epoch, on the repository's ESBC and WTZR RINEX fixtures with broadcast
# ephemerides.
#
# Reproduces the row on Linux (aarch64 or x86-64) from a clean checkout: fetches
# RTKLIB demo5 at the pinned commit, builds it twice (see ../common/rtklib.sh),
# builds the Sidereon harness in release mode, times every implementation pinned
# to one core, checks agreement and writes results.json.
#
# Needs git, gcc, rustup with toolchain 1.98.1, python3 and taskset. Optional
# environment: BENCH_CACHE (build and work directory), BENCH_RESULTS (output
# path), BENCH_CORE (core to pin to, default 9 or last CPU), BENCH_LOAD_LIMIT
# (default 4), SIDEREON_COMMIT (recorded when the tree is not a git checkout).
#
# Modes (optional single flag):
#   --all (default)    check agreement, measure timings and write results.json
#   --agreement-only   check agreement and write results.json with empty timings
#   --measure          measure timings and update results.json in place without
#                      dropping any existing key
set -euo pipefail

MODE=all
if [[ $# -gt 1 ]]; then
    echo "usage: $0 [--all | --agreement-only | --measure]" >&2
    exit 2
elif [[ $# -eq 1 ]]; then
    case "$1" in
        --all) MODE=all ;;
        --agreement-only) MODE=agreement ;;
        --measure) MODE=measure ;;
        -h|--help)
            echo "usage: $0 [--all | --agreement-only | --measure]" >&2
            exit 0
            ;;
        *)
            echo "unknown option: $1 (expected --all, --agreement-only or --measure)" >&2
            exit 2
            ;;
    esac
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
CACHE="${BENCH_CACHE:-$HOME/.cache/sidereon-reference-comparison}"
RESULTS="${BENCH_RESULTS:-$HERE/results.json}"
COMMIT="${SIDEREON_COMMIT:-$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)}"
mkdir -p "$CACHE"
# shellcheck source=../common/rtklib.sh
source "$ROOT/benchmarks/reference-comparison/common/rtklib.sh"

rtklib_build_all "$HERE/rtklib_spp.c" rtklib_spp
rtklib_build_json > "$CACHE/rtklib-spp-build.json"

# The harness takes the repository's dependency versions.
cp "$ROOT/Cargo.lock" "$HERE/sidereon/Cargo.lock"
cargo +1.98.1 build --quiet --release --manifest-path "$HERE/sidereon/Cargo.toml" \
    --target-dir "$CACHE/target"

python3 "$HERE/run.py" \
    --mode "$MODE" \
    --rtklib-reference "$CACHE/bin/rtklib_spp-reference" \
    --rtklib-stock "$CACHE/bin/rtklib_spp-stock" \
    --sidereon "$CACHE/target/release/reference-comparison-rtklib-spp" \
    --build "$CACHE/rtklib-spp-build.json" \
    --work "$CACHE/rtklib-spp" \
    --root "$ROOT" \
    --sidereon-commit "$COMMIT" \
    --output "$RESULTS"
