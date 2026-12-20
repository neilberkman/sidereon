#!/usr/bin/env bash
# rtklib-ephemeris: RTKLIB demo5 `satposs` (broadcast) and `peph2pos` (SP3)
# against Sidereon's broadcast and SP3 placement, for every satellite at every
# 30 s epoch of 2020-06-25: broadcast records from the WTZR00DEU navigation file
# of the day, precise orbits from the repository's CODE MGEX SP3 fixture.
#
# Reproduces the row on Linux (aarch64 or x86-64) from a clean checkout:
# downloads and checks the navigation file (see ../common/data.sh), fetches
# RTKLIB demo5 at the pinned commit and builds it twice (see
# ../common/rtklib.sh), builds the Sidereon harness in release mode, times every
# implementation pinned to one core, compares every placed state and writes
# results.json.
#
# Needs git, gcc, curl, rustup with toolchain 1.98.1, python3 and taskset.
# Optional environment: BENCH_CACHE, BENCH_RESULTS, BENCH_CORE (default 9 or
# last CPU), BENCH_LOAD_LIMIT (default 4), SIDEREON_COMMIT.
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
# shellcheck source=../common/data.sh
source "$ROOT/benchmarks/reference-comparison/common/data.sh"

wtzr_nav_file
wtzr_inputs_json > "$CACHE/wtzr-inputs.json"
rtklib_build_all "$HERE/rtklib_ephemeris.c" rtklib_ephemeris
rtklib_build_json > "$CACHE/rtklib-ephemeris-build.json"

# The harness takes the repository's dependency versions.
cp "$ROOT/Cargo.lock" "$HERE/sidereon/Cargo.lock"
cargo +1.98.1 build --quiet --release --manifest-path "$HERE/sidereon/Cargo.toml" \
    --target-dir "$CACHE/target"

python3 "$HERE/run.py" \
    --mode "$MODE" \
    --rtklib-reference "$CACHE/bin/rtklib_ephemeris-reference" \
    --rtklib-stock "$CACHE/bin/rtklib_ephemeris-stock" \
    --sidereon "$CACHE/target/release/reference-comparison-rtklib-ephemeris" \
    --build "$CACHE/rtklib-ephemeris-build.json" \
    --inputs "$CACHE/wtzr-inputs.json" \
    --nav "$WTZR_NAV" \
    --work "$CACHE/rtklib-ephemeris" \
    --root "$ROOT" \
    --sidereon-commit "$COMMIT" \
    --output "$RESULTS"
