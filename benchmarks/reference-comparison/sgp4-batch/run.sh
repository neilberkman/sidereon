#!/usr/bin/env bash
# sgp4-batch: python-sgp4 (C++ accelerated, SatrecArray for batches) against
# Sidereon's SGP4 through Python and Rust, end to end on a Linux machine.
#
#   benchmarks/reference-comparison/sgp4-batch/run.sh
#
# Downloads a CelesTrak snapshot of the active catalog unless BENCH_CATALOG
# names one. Writes results.json next to this script (and to
# $BENCH_WORK/sgp4-batch).
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common/env.sh
source "$here/../common/env.sh"

ROW_WORK="$BENCH_WORK/sgp4-batch"
rm -rf "$ROW_WORK/inputs" "$ROW_WORK/outputs"
mkdir -p "$ROW_WORK"
export ROW_WORK

# Timed Python environment: a fresh venv with the PyPI wheels.
stock_venv "$ROW_WORK/venv" "$here/requirements.txt"
export STOCK_PYTHON="$ROW_WORK/venv/bin/python"
# The row's own tests (selection and status rules).
"$STOCK_PYTHON" -m unittest discover --start-directory "$here" --pattern 'test_*.py'

# Bit-exact reference: python-sgp4 2.22 built as the fixture generators build it.
portable_math_shim
PINNED_SGP4_SITE="$ROW_WORK/pinned-sgp4"
pinned_sgp4 "$STOCK_PYTHON" "$PINNED_SGP4_SITE"
export PINNED_SGP4_SITE
build_harness

CATALOG_SNAPSHOT="$(catalog_snapshot)"
export CATALOG_SNAPSHOT

# A status other than ok (agreement_failed, reference_unverified) still records
# the timings; the exit status is 1.
status=0
"$STOCK_PYTHON" "$here/row.py" || status=$?
cp "$ROW_WORK/results.json" "$here/results.json"
exit "$status"
