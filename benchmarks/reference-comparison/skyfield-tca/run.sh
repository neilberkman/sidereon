#!/usr/bin/env bash
# skyfield-tca: Skyfield 1.54's close-approach search against Sidereon's
# find_tca_candidates through Python and Rust, end to end on a Linux machine.
#
#   benchmarks/reference-comparison/skyfield-tca/run.sh
#
# Downloads a CelesTrak snapshot of the active catalog unless BENCH_CATALOG
# names one. Writes results.json next to this script (and to
# $BENCH_WORK/skyfield-tca).
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common/env.sh
source "$here/../common/env.sh"

ROW_WORK="$BENCH_WORK/skyfield-tca"
rm -rf "$ROW_WORK/inputs" "$ROW_WORK/outputs"
mkdir -p "$ROW_WORK"
export ROW_WORK

# Timed Python environment: a fresh venv with the PyPI wheels.
stock_venv "$ROW_WORK/venv" "$here/requirements.txt"
export STOCK_PYTHON="$ROW_WORK/venv/bin/python"
# The row's own tests (selection, reference checks, status rules and the timed call).
"$STOCK_PYTHON" -m unittest discover --start-directory "$here" --pattern 'test_*.py'

# Bit-exact reference: the environment the Skyfield TCA fixture was recorded in.
portable_math_shim
# The pinned venv is on the system Python, so its python-sgp4 extension is
# built against that interpreter's headers.
PINNED_SGP4_SITE="$ROW_WORK/pinned-sgp4"
pinned_sgp4 /usr/bin/python3 "$PINNED_SGP4_SITE"
pinned_numpy_venv "$BENCH_WORK/pinned-numpy-venv" "$here/requirements-pinned.txt" \
    "$PINNED_SGP4_SITE"
PINNED_PYTHON="$BENCH_WORK/pinned-numpy-venv/bin/python"
export PINNED_PYTHON PINNED_SGP4_SITE
build_harness

CATALOG_SNAPSHOT="$(catalog_snapshot)"
export CATALOG_SNAPSHOT

# A status other than ok (agreement_failed, reference_unverified) still records
# the timings; the exit status is 1.
status=0
"$STOCK_PYTHON" "$here/row.py" || status=$?
cp "$ROW_WORK/results.json" "$here/results.json"
exit "$status"
