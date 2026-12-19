#!/usr/bin/env bash
# scipy-trf: SciPy least_squares (method='trf') against trust-region-least-squares
# and Sidereon's Python least_squares, end to end on a Linux machine.
#
#   benchmarks/reference-comparison/scipy-trf/run.sh
#
# Writes results.json next to this script (and to $BENCH_WORK/scipy-trf).
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common/env.sh
source "$here/../common/env.sh"

ROW_WORK="$BENCH_WORK/scipy-trf"
mkdir -p "$ROW_WORK"
export ROW_WORK

# Timed Python environment: a fresh venv with the PyPI wheels.
stock_venv "$ROW_WORK/venv" "$here/requirements.txt"
export STOCK_PYTHON="$ROW_WORK/venv/bin/python"
# The row's own tests (status rules).
"$STOCK_PYTHON" -m unittest discover --start-directory "$here" --pattern 'test_*.py'

# Bit-exact reference: the system SciPy and NumPy on FlexiBLAS netlib.
/usr/bin/python3 -c 'import numpy, scipy' || {
    echo "the netlib reference needs python3-numpy, python3-scipy and flexiblas-netlib" >&2
    exit 1
}
portable_math_shim
build_harness

# A status other than ok (agreement_failed, reference_unverified) still records
# the timings; the exit status is 1.
status=0
"$STOCK_PYTHON" "$here/row.py" || status=$?
cp "$ROW_WORK/results.json" "$here/results.json"
exit "$status"
