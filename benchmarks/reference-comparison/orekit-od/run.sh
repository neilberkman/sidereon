#!/usr/bin/env bash
# orekit-od: state-only precise orbit fits of GPS SP3 arcs, Orekit 13.1.10
# BatchLSEstimator against Sidereon's default precise orbit fit in Rust, on
# the CODE MGEX final orbit of 2020-06-25 that the orbit-determination tests
# use. Writes results.json next to this script.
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
GENERATORS="$REPO_ROOT/crates/sidereon-core/fixtures-generators"
ORACLE="$GENERATORS/orekit_orbit_parameter_oracle"
SP3="$REPO_ROOT/crates/sidereon-core/tests/fixtures/sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3"
DE440="$OREKIT_DATA/DE-440-ephemerides/lnxp1990.440"

# The analytic Sun and Moon take sine and cosine from libm 0.2.16 through
# a native library built as the fixture generator builds it.
FLAGS=(-std=c99 -O2 -ffp-contract=off -fno-fast-math -fPIC -shared)
LINK=(-Wl,--no-undefined -lm -pthread -ldl)
cargo "+$RUST_TOOLCHAIN" build --release --locked --manifest-path "$GENERATORS/portable-math/Cargo.toml" \
    --target-dir "$WORK/math" >&2
cc "${FLAGS[@]}" -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" "$ORACLE/series_math.c" \
    "$WORK/math/release/libgeometry_oracle_math.a" "${LINK[@]}" -o "$WORK/libseries_math.so"
series_build="libm 0.2.16 sin and cos (portable-math), $(cc --version | sed -n '1p'), ${FLAGS[*]}, ${LINK[*]}"

javac -nowarn -d "$WORK/classes" -cp "$OREKIT_CP" "$COMMON/Harness.java" \
    "$ORACLE/OrbitParameterOracle.java" "$HERE/OrbitFitBench.java"
CLASSPATH_RUN="$WORK/classes:$OREKIT_CP"
java "${JVM_FLAGS[@]}" -cp "$CLASSPATH_RUN" org.orekit.frames.OrbitFitBench prepare \
    "$OREKIT_DATA" "$SP3" "$WORK/inputs.txt"
SIDEREON_BIN="$(build_rust_harness "$HERE/rust/Cargo.toml" orekit-od-sidereon)"

python3 -I "$HERE/bench.py" --work "$WORK" --sidereon "$SIDEREON_BIN" --classpath "$CLASSPATH_RUN" \
    --orekit-data "$OREKIT_DATA" --sp3 "$SP3" --inputs "$WORK/inputs.txt" --de440 "$DE440" \
    --series-math "$WORK/libseries_math.so" --series-math-build "$series_build" \
    --out "$HERE/results.json"
