#!/usr/bin/env bash
# orekit-frames: GCRF to ITRF (IERS 2010) transforms with velocity on 10,000
# epochs over 2020-06-25 UTC, Orekit 13.1.10 against Sidereon in Rust, with
# the same EOP. Writes results.json next to this script.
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

javac -nowarn -d "$WORK/classes" -cp "$OREKIT_CP" "$COMMON/Harness.java" "$HERE/FramesBench.java"
CLASSPATH_RUN="$WORK/classes:$OREKIT_CP"
SIDEREON_BIN="$(build_rust_harness "$HERE/rust/Cargo.toml" orekit-frames-sidereon)"

# The committed Orekit frame fixture: regenerate it with its generator and
# check Sidereon against it.
FIXTURE="$REPO_ROOT/crates/sidereon-core/tests/fixtures/earth_orientation/iers2010.txt"
bash "$REPO_ROOT/crates/sidereon-core/fixtures-generators/orekit_earth_orientation_oracle/generate.sh" \
    > "$WORK/iers2010.txt"
if cmp -s "$WORK/iers2010.txt" "$FIXTURE"; then regenerated=identical; else regenerated=different; fi
fixture_check="$("$SIDEREON_BIN" fixture "$FIXTURE")"

java "${JVM_FLAGS[@]}" -cp "$CLASSPATH_RUN" org.orekit.frames.FramesBench prepare \
    "$OREKIT_DATA" "$WORK/inputs.txt"

python3 -I "$HERE/bench.py" --work "$WORK" --sidereon "$SIDEREON_BIN" --classpath "$CLASSPATH_RUN" \
    --orekit-data "$OREKIT_DATA" --inputs "$WORK/inputs.txt" \
    --fixture-check "$fixture_check" --fixture-regenerated "$regenerated" \
    --out "$HERE/results.json"
