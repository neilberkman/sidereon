#!/usr/bin/env bash
# station-passes: rise, culmination and set of 100 and 1,000 active LEO
# satellites over 20 IGS stations (10 degree minimum elevation, one day)
# comparing Skyfield 1.54 EarthSatellite.find_events against Sidereon's
# find_exact_passes_batch_serial (and find_exact_passes_batch_parallel reported
# apart) in Rust.
#
#   benchmarks/reference-comparison/station-passes/run.sh [--timings]
#
# Default: run tests, check agreement (passes, event times and look angles) and
# record rough reference time per pair, writing results.json with an empty
# "timings" object.
# --timings: also run pinned single-thread warm/cold timings and the separate
# all-cores parallel Rust timing, writing them into results.json.
set -euo pipefail

BENCH_TIMINGS=0
while [ "$#" -gt 0 ]; do
    case "$1" in
        --timings) BENCH_TIMINGS=1 ;;
        -h|--help)
            echo "usage: $0 [--timings]"
            exit 0
            ;;
        *)
            echo "unknown option: $1" >&2
            echo "usage: $0 [--timings]" >&2
            exit 2
            ;;
    esac
    shift
done
export BENCH_TIMINGS

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common/env.sh
source "$here/../common/env.sh"

ROW_WORK="$BENCH_WORK/station-passes"
rm -rf "$ROW_WORK/inputs" "$ROW_WORK/outputs"
mkdir -p "$ROW_WORK"
export ROW_WORK

# Timed Python environment: a fresh venv with the PyPI wheels.
stock_venv "$ROW_WORK/venv" "$here/requirements.txt"
export STOCK_PYTHON="$ROW_WORK/venv/bin/python"
# The row's own tests (selection, reference checks, status and cutoff rules, timed call).
"$STOCK_PYTHON" -m unittest discover --start-directory "$here" --pattern 'test_*.py'

# Bit-exact reference: the environment the Skyfield exact-pass fixture was recorded in.
portable_math_shim
PINNED_SGP4_SITE="$ROW_WORK/pinned-sgp4"
pinned_sgp4 /usr/bin/python3 "$PINNED_SGP4_SITE"
pinned_numpy_venv "$BENCH_WORK/pinned-numpy-venv" "$here/requirements-pinned.txt" \
    "$PINNED_SGP4_SITE"
PINNED_PYTHON="$BENCH_WORK/pinned-numpy-venv/bin/python"
export PINNED_PYTHON PINNED_SGP4_SITE
build_harness

# Same pinned CelesTrak active-catalog snapshot as catalog-screening (2025-01-09T03:21:39Z).
CATALOG_SNAPSHOT="$(pinned_catalog_snapshot \
    20250109032139 \
    fc6097365e08d649a53eb3ee6c9e188890c61e0a05ec6d871d0b3e33526efa5b)"
export CATALOG_SNAPSHOT

# A status other than ok (agreement_failed, reference_unverified) still records
# the results; the exit status is 1.
status=0
"$STOCK_PYTHON" "$here/row.py" || status=$?
cp "$ROW_WORK/results.json" "$here/results.json"
exit "$status"
