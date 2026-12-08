#!/usr/bin/env bash
set -euo pipefail

: "${OREKIT_CP:?}"
: "${OREKIT_DATA:?}"
: "${NRLMSISE_SOURCE:?}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
build="$(mktemp -d)"
trap 'rm -rf "$build"' EXIT
mkdir -p "$build/jars" "$build/data" "$build/ephemeris" "$build/nrlmsise"
classpath=()
IFS=: read -r -a entries <<< "$OREKIT_CP"
shopt -s nullglob
for entry in "${entries[@]}"; do
    if [[ "$entry" == */\* ]]; then
        classpath+=("${entry%/*}"/*.jar)
    else
        classpath+=("$entry")
    fi
done
for jar in "${classpath[@]}"; do
    name="${jar##*/}"
    if [[ -e "$build/jars/$name" ]] || ! grep -Fxq "$name" <(cut -d ' ' -f 3 "$here/classpath.sha256"); then
        printf 'Unexpected classpath entry: %s\n' "$jar" >&2
        exit 1
    fi
    cp "$jar" "$build/jars/"
done
(cd "$build/jars" && sha256sum --strict -c "$here/classpath.sha256") >&2

revision=a5f81be6c8802e9014f94457b41d3484673e0bfb
data_revision=2d6edc9118983d95c51303df05db16ada90b7ee2
[[ "$(git -C "$NRLMSISE_SOURCE" rev-parse HEAD)" == "$revision" ]]
[[ "$(git -C "$OREKIT_DATA" rev-parse HEAD)" == "$data_revision" ]]
cp "$OREKIT_DATA"/{tai-utc.dat,itrf-versions.conf,Earth-Orientation-Parameters/IAU-2000/finals2000A.all} "$build/data/"
cp "$here/../../tests/fixtures/bodies/de440/lnxp1990.440" "$build/ephemeris/"
cp "$here/../../src/astro/forces/egm96_to_36.txt" "$build/"
cp "$NRLMSISE_SOURCE"/nrlmsise-00{.c,_data.c,.h} "$build/nrlmsise/"
(cd "$build" && sha256sum --strict -c "$here/inputs.sha256") >&2

math="$here/../portable-math"
cargo build --release --offline --locked --features preload --manifest-path "$math/Cargo.toml" \
    --target-dir "$build/epochs-math" >&2
LD_PRELOAD="$build/epochs-math/release/libgeometry_oracle_math.so" \
    PORTABLE_MATH_COUNTS_FILE="$build/epochs-math.calls" python3 "$here/epochs.py" > "$build/epochs"
cargo build --release --offline --locked --manifest-path "$math/Cargo.toml" --target-dir "$build/math" >&2
cc -std=c99 -O2 -ffp-contract=off -fno-fast-math -DORACLE_MATH_LOG \
    -include "$math/math.h" -I"$build/nrlmsise" \
    "$build/nrlmsise/nrlmsise-00.c" "$build/nrlmsise/nrlmsise-00_data.c" "$here/density.c" \
    "$build/math/release/libgeometry_oracle_math.a" -lm -o "$build/density"
javac -d "$build" -cp "$build/jars/*" \
    "$here/../orekit_orbit_parameter_oracle/OrbitParameterOracle.java" \
    "$here/NumericalOracle.java"
java -cp "$build:$build/jars/*" org.orekit.frames.NumericalOracle "$build/data" \
    "$build/ephemeris" "$build/density" "$revision" "$data_revision" \
    "$build/egm96_to_36.txt" "$build/epochs" "$build/epochs-math.calls"
