#!/usr/bin/env bash
# Regenerate the Orekit 13.1.10 / Hipparchus 4.0.3 two-body reference fixture.
#
# Usage: ./generate.sh > ../../tests/fixtures/astrodynamics/twobody_orekit.json
#
# Requires JDK 21 and OREKIT_CP pointing to the pinned Orekit 13.1.10 and
# Hipparchus 4.0.3 jars. JSON goes to stdout; diagnostics go to stderr.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${OREKIT_CP:?set OREKIT_CP to the Orekit and Hipparchus jars}"

BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT

reference_jar() {
    local name="$1" digest="$2" found="" actual
    local IFS=':'
    for entry in $OREKIT_CP; do
        for jar in $entry; do
            if [[ "$(basename "$jar")" == "$name" ]]; then
                [[ -z "$found" ]] || { echo "duplicate $name on OREKIT_CP" >&2; return 1; }
                found="$jar"
            fi
        done
    done
    [[ -n "$found" ]] || { echo "no $name on OREKIT_CP" >&2; return 1; }
    actual="$(sha256sum "$found" | cut -d' ' -f1)"
    [[ "$actual" == "$digest" ]] || { echo "$name: expected SHA-256 $digest, found $actual" >&2; return 1; }
    printf '%s' "$found"
}

REFERENCE_CP=""
while read -r name digest; do
    checked="$(reference_jar "$name" "$digest")"
    REFERENCE_CP="${REFERENCE_CP:+$REFERENCE_CP:}$checked"
    case "$name" in
        orekit-*) OREKIT_JAR="$name sha256 $digest" ;;
        hipparchus-core-*) HIPPARCHUS_JAR="$name sha256 $digest" ;;
    esac
done <<'JARS'
orekit-13.1.10.jar fa1bce7ce87ee53764597b139cd7f4cef0e6be851fd0e81878b4432853832f53
hipparchus-core-4.0.3.jar 5af54dc3c21b8d85e1264157ee91d93fa67e68c825cfb38834dc2bbb9b0f6583
hipparchus-geometry-4.0.3.jar 19594d5106ec6a46951e859e2924bfcade02a834c06c56bd3d2130a74f0fbb7e
JARS

javac -cp "$REFERENCE_CP" -d "$BUILD" "$HERE/TwoBodyOracle.java"
java -cp "$BUILD:$REFERENCE_CP" \
    "-Doracle.orekitJar=$OREKIT_JAR" \
    "-Doracle.hipparchusJar=$HIPPARCHUS_JAR" \
    TwoBodyOracle
