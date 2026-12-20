#!/usr/bin/env bash
# orekit-propagation: one day of Dormand-Prince 8(5,3) numerical propagation
# of one satellite, Orekit 13.1.10 against Sidereon in Rust, with the force
# model of the committed Orekit propagation fixture's full_earth case.
# Writes results.json next to this script.
#
# usage: run.sh [--agreement-only | --measure]   (environment: see ../common/orekit-env.sh; BENCH_CORE picks the core)
set -euo pipefail

# Pinned environment.
OREKIT_VERSION=13.1.10
HIPPARCHUS_VERSION=4.0.3
OREKIT_DATA_COMMIT=2d6edc9118983d95c51303df05db16ada90b7ee2
TEMURIN_RELEASE=jdk-21.0.13.1+2
RUST_TOOLCHAIN=1.98.1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/orekit-env.sh" ${@+"$@"}
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
ORACLE="$REPO_ROOT/crates/sidereon-core/fixtures-generators/orekit_numerical_oracle"

# Orekit data as the fixture generator lays it out, checked against its sums.
mkdir -p "$WORK/data" "$WORK/ephemeris"
cp "$OREKIT_DATA"/{tai-utc.dat,itrf-versions.conf,Earth-Orientation-Parameters/IAU-2000/finals2000A.all} "$WORK/data/"
cp "$REPO_ROOT/crates/sidereon-core/tests/fixtures/bodies/de440/lnxp1990.440" "$WORK/ephemeris/"
(cd "$WORK" && grep -E ' (data|ephemeris)/' "$ORACLE/inputs.sha256" | sha256sum --quiet --strict -c) >&2

if [[ "$(python3 -I -c 'import mpmath; print(mpmath.__version__)' 2>/dev/null || true)" == "1.4.1" ]]; then
    MPMATH_PYTHON=(python3 -I)
else
    VENV="$BENCH_CACHE/orekit-propagation-venv"
    if [[ "$("$VENV/bin/python" -I -c 'import mpmath; print(mpmath.__version__)' 2>/dev/null || true)" != "1.4.1" ]]; then
        rm -rf "$VENV"
        python3 -m venv "$VENV"
        "$VENV/bin/pip" install --quiet --disable-pip-version-check -r "$HERE/requirements.txt"
    fi
    MPMATH_PYTHON=("$VENV/bin/python" -I)
fi
"${MPMATH_PYTHON[@]}" "$HERE/epochs.py" > "$WORK/inputs.txt"
mpmath="$("${MPMATH_PYTHON[@]}" -c 'import mpmath; print(mpmath.__version__)')"

javac -nowarn -d "$WORK/classes" -cp "$OREKIT_CP" "$COMMON/Harness.java" \
    "$REPO_ROOT/crates/sidereon-core/fixtures-generators/orekit_orbit_parameter_oracle/OrbitParameterOracle.java" \
    "$HERE/PropagationBench.java"
CLASSPATH_RUN="$WORK/classes:$OREKIT_CP"
java "${JVM_FLAGS[@]}" -cp "$CLASSPATH_RUN" org.orekit.frames.PropagationBench prepare "$WORK/inputs.txt"
SIDEREON_BIN="$(build_rust_harness "$HERE/rust/Cargo.toml" orekit-propagation-sidereon)"

python3 -I "$HERE/bench.py" --work "$WORK" --sidereon "$SIDEREON_BIN" --classpath "$CLASSPATH_RUN" \
    --orekit-data "$OREKIT_DATA" --data "$WORK/data" --ephemeris "$WORK/ephemeris" \
    --inputs "$WORK/inputs.txt" --mpmath "$mpmath" \
    --out "$HERE/results.json"
