#!/usr/bin/env bash
# Reproduce the composed-observables row end to end on a Linux host.
#
# Usage: run.sh [--timings]
#   Default: run tests, produce outputs, verify agreement and seams, and write
#            results.json with an empty "timings" object.
#   --timings: also measure warm and cold timings on CORE and write them into
#              results.json.
#
# Needs uv, rustup with Rust 1.98.1, taskset and network access for the first
# run. Settings come from the environment:
#   DATA_DIR    downloaded inputs           (default: $TMPDIR/composed-observables/data)
#   WORK_DIR    venvs, outputs and timings  (default: $TMPDIR/composed-observables/work)
#   CORE        core every timed process is pinned to (default: 3)
#   REPEAT      warm repetitions            (default: 15)
#   RUNS        cold processes              (default: 7)
#   MAX_LOAD    measure only below this one-minute load average (default: 4)
#   MAX_WAIT_S  seconds to wait for that load before giving up (default: 14400)
#   RESULTS     output file                 (default: results.json beside this script)
set -euo pipefail

MEASURE_TIMINGS=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --timings) MEASURE_TIMINGS=1 ;;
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

ROW="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$ROW/../../.." && pwd)"
BASE="${TMPDIR:-/tmp}/composed-observables"
DATA_DIR="${DATA_DIR:-$BASE/data}"
WORK_DIR="${WORK_DIR:-$BASE/work}"
CORE="${CORE:-3}"
REPEAT="${REPEAT:-15}"
RUNS="${RUNS:-7}"
MAX_LOAD="${MAX_LOAD:-4}"
MAX_WAIT_S="${MAX_WAIT_S:-14400}"
UV="${UV:-uv}"
RESULTS="${RESULTS:-$ROW/results.json}"
mkdir -p "$DATA_DIR" "$WORK_DIR"
# One thread everywhere, for the timings and so that BLAS summation order, and
# with it every output bit, is the same from run to run.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1

make_venv() {
  local dir="$WORK_DIR/venv-$1"
  shift
  local req_paths=()
  for requirements in "$@"; do
    req_paths+=("$ROW/$requirements")
  done
  local stamp
  stamp="$(cat "${req_paths[@]}" | sha256sum | awk '{print $1}')"
  if [ ! -x "$dir/bin/python" ] || [ "$(cat "$dir/.requirements-sha256" 2>/dev/null || true)" != "$stamp" ]; then
    rm -rf "$dir"
    "$UV" venv -q -p 3.12 "$dir"
    for requirements in "${req_paths[@]}"; do
      VIRTUAL_ENV="$dir" "$UV" pip install -q -r "$requirements"
    done
    printf '%s\n' "$stamp" > "$dir/.requirements-sha256"
  fi
}
make_venv sidereon requirements-sidereon.txt
make_venv multilib requirements-multilib.txt
make_venv compare requirements-multilib.txt requirements-sidereon.txt
SIDEREON_PY="$WORK_DIR/venv-sidereon/bin/python"
MULTILIB_PY="$WORK_DIR/venv-multilib/bin/python"
COMPARE_PY="$WORK_DIR/venv-compare/bin/python"

"$MULTILIB_PY" -I "$ROW/fetch_data.py" "$DATA_DIR"

echo "== tests"
"$SIDEREON_PY" -I -m unittest discover -s "$ROOT/examples/terrain-aware-observables" -p 'test_*.py'
"$MULTILIB_PY" -I -m unittest discover -s "$ROW" -p 'test_*.py'

(cd "$ROOT" && cargo +1.98.1 build --release --locked -p sidereon-core --example terrain_aware_observables)
RUST_BIN="${CARGO_TARGET_DIR:-$ROOT/target}/release/examples/terrain_aware_observables"

# Shared command-line arguments from config.json.
eval "$("$MULTILIB_PY" -I - "$ROW/config.json" "$DATA_DIR" <<'EOF'
import json, shlex, sys
config = json.load(open(sys.argv[1]))
data = sys.argv[2]
iso = lambda f: "{:04d}-{:02d}-{:02d}T{:02d}:{:02d}:{:02d}".format(*f)
files = {p["role"]: f"{data}/{p['file']}" for p in config["products"] if p["role"] != "dem"}
args = ["--sp3", files["sp3"], "--ionex", files["ionex"]]
for p in config["products"]:
    if p["role"] == "dem":
        args += ["--hgt", f"{data}/{p['file']}"]
args += ["--receiver=" + ",".join(repr(v) for v in config["station"]["ecef_m"]),
         "--start", iso(config["window"]["start"]), "--step", str(config["window"]["step_s"])]
print("COMMON=(" + " ".join(shlex.quote(a) for a in args) + ")")
print("END=" + iso(config["window"]["end"]))
print("FIRST=" + iso(config["window"]["start"]))
EOF
)"
SIDEREON_EXAMPLE="$ROOT/examples/terrain-aware-observables/terrain_aware_observables.py"
MULTILIB="$ROW/multilib_observables.py"

echo "== outputs"
"$RUST_BIN" "${COMMON[@]}" --end "$END" --dted-dir "$WORK_DIR/dted-rust" \
  --output "$WORK_DIR/rust.csv" --horizon-output "$WORK_DIR/rust_horizon.csv"
"$SIDEREON_PY" -I "$SIDEREON_EXAMPLE" "${COMMON[@]}" --end "$END" --dted-dir "$WORK_DIR/dted-python" \
  --output "$WORK_DIR/sidereon-python.csv" --horizon-output "$WORK_DIR/sidereon-python_horizon.csv"
"$MULTILIB_PY" -I "$MULTILIB" "${COMMON[@]}" --end "$END" --geoid-dir "$DATA_DIR" \
  --output "$WORK_DIR/multilib.csv" --horizon-output "$WORK_DIR/multilib_horizon.csv"
"$MULTILIB_PY" -I "$MULTILIB" "${COMMON[@]}" --end "$END" --geoid-dir "$DATA_DIR" \
  --output "$WORK_DIR/multilib-repeat.csv" --horizon-output "$WORK_DIR/multilib-repeat_horizon.csv"
"$RUST_BIN" "${COMMON[@]}" --end "$END" --dted-dir "$WORK_DIR/dted-rust" \
  --output "$WORK_DIR/rust-repeat.csv" --horizon-output "$WORK_DIR/rust-repeat_horizon.csv"
for variant in ionex_earth_fixed ionex_gpst_epochs dem_corner_registration sp3_velocity_field no_light_time; do
  "$MULTILIB_PY" -I "$MULTILIB" "${COMMON[@]}" --end "$END" --geoid-dir "$DATA_DIR" --variant "$variant" \
    --output "$WORK_DIR/multilib-$variant.csv" --horizon-output "$WORK_DIR/multilib-${variant}_horizon.csv"
done
"$MULTILIB_PY" -I "$MULTILIB" "${COMMON[@]}" --end "$END" \
  --output "$WORK_DIR/multilib-no_geoid_grid.csv" --horizon-output "$WORK_DIR/multilib-no_geoid_grid_horizon.csv"

rm -f "$WORK_DIR"/timing-*.json
if [ "$MEASURE_TIMINGS" = 1 ]; then
  echo "== timing on core $CORE"
  PIN="taskset -c $CORE"
  LIMITS=(--max-load "$MAX_LOAD" --max-wait "$MAX_WAIT_S")
  bench() { "$MULTILIB_PY" -I "$ROW/bench.py" "$@" "${LIMITS[@]}"; }
  # bench.py exits 3 when the load never fell below MAX_LOAD; it leaves a
  # refused record, and the remaining measurements are skipped.
  refused=0
  timed() {
    [ "$refused" = 0 ] || return 0
    local status=0
    "$@" || status=$?
    if [ "$status" = 3 ]; then refused=1; elif [ "$status" != 0 ]; then exit "$status"; fi
  }

  timed bench cold --runs 1 --out "$WORK_DIR/timing-sidereon-rust-warm-run.json" --command \
    "$PIN $RUST_BIN ${COMMON[*]} --end $END --dted-dir $WORK_DIR/dted-rust --output $WORK_DIR/rust-timed.csv \
     --repeat $REPEAT --timings $WORK_DIR/timing-sidereon-rust-warm.json"
  timed $PIN "$SIDEREON_PY" -I "$ROW/bench.py" warm --impl sidereon-python --data "$DATA_DIR" \
    --dted-dir "$WORK_DIR/dted-python" \
    --repeat "$REPEAT" "${LIMITS[@]}" --out "$WORK_DIR/timing-sidereon-python-warm.json"
  timed $PIN "$MULTILIB_PY" -I "$ROW/bench.py" warm --impl multilib --data "$DATA_DIR" \
    --repeat "$REPEAT" "${LIMITS[@]}" --out "$WORK_DIR/timing-multilib-warm.json"

  timed bench cold --runs "$RUNS" --out "$WORK_DIR/timing-sidereon-rust-cold.json" --command \
    "$PIN $RUST_BIN ${COMMON[*]} --end $FIRST --dted-dir $WORK_DIR/dted-rust --output $WORK_DIR/cold.csv"
  timed bench cold --runs "$RUNS" --out "$WORK_DIR/timing-sidereon-python-cold.json" --command \
    "$PIN $SIDEREON_PY -I $SIDEREON_EXAMPLE ${COMMON[*]} --end $FIRST --dted-dir $WORK_DIR/dted-python --output $WORK_DIR/cold.csv"
  timed bench cold --runs "$RUNS" --out "$WORK_DIR/timing-multilib-cold.json" --command \
    "$PIN $MULTILIB_PY -I $MULTILIB ${COMMON[*]} --end $FIRST --geoid-dir $DATA_DIR --output $WORK_DIR/cold.csv"
fi

echo "== compare"
SIDEREON_COMMIT="${SIDEREON_COMMIT:-$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || true)}" \
RUSTC_VERSION="$(rustc +1.98.1 --version)" CORE="$CORE" \
  "$COMPARE_PY" -I "$ROW/compare.py" --work "$WORK_DIR" --data "$DATA_DIR" --out "$RESULTS"
echo "wrote $RESULTS"
