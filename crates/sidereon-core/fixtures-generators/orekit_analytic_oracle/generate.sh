#!/usr/bin/env bash
# Regenerate the Eckstein-Hechler and Brouwer-Lyddane reference fixture.
#
# Usage: ./generate.sh > ../../tests/fixtures/analytic/orekit_analytic_propagators.json
#
# Requires Temurin 21.0.13.1+2, OREKIT_CP containing the Orekit 13.1.10 and
# Hipparchus 4.0.3 jars, and OREKIT_DATA pointing to an orekit-data checkout.
# JSON goes to standard output. Progress and diagnostics go to standard error.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${OREKIT_CP:?set OREKIT_CP to the Orekit and Hipparchus jars}"
: "${OREKIT_DATA:?set OREKIT_DATA to an orekit-data checkout}"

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
hipparchus-filtering-4.0.3.jar 279eece43411f372bd8340355cb89101def0bf9b1b6824231b76181d1ec63a81
hipparchus-fitting-4.0.3.jar 3712c3b4f43d9c12bf7b7aad187764f4b3c09cc962504899d8951eb310b1e4be
hipparchus-geometry-4.0.3.jar 19594d5106ec6a46951e859e2924bfcade02a834c06c56bd3d2130a74f0fbb7e
hipparchus-ode-4.0.3.jar 75f0f0b3fdcd99d13e9c394b7ae809cce5a9c22f1c14b1b90a5109ed951467fe
hipparchus-optim-4.0.3.jar 4bc0dbb5c6d5fefda5db9d92141c6cbb807174a1d491a85df46bcc57a67b8992
hipparchus-stat-4.0.3.jar 8b066e3060dc119efcce241fb0720a3b9e59c026d0f5fe9e70abfd5e22d3817b
JARS
DATA_COMMIT="$(git -C "$OREKIT_DATA" rev-parse HEAD 2>/dev/null || echo unknown)"

RUNTIME="$(java -version 2>&1)"
EXPECTED_RUNTIME='openjdk version "21.0.13.1" 2026-11-17 LTS
OpenJDK Runtime Environment Temurin-21.0.13.1+2 (build 21.0.13.1+2-LTS)
OpenJDK 64-Bit Server VM Temurin-21.0.13.1+2 (build 21.0.13.1+2-LTS, mixed mode, sharing)'
[[ "$RUNTIME" == "$EXPECTED_RUNTIME" ]] || { echo "expected Temurin 21.0.13.1+2, found $RUNTIME" >&2; exit 1; }
JAVA_VERSION="$(sed -n '1{s/"/\\"/g;p;}' <<< "$RUNTIME")"
javac -nowarn -d "$BUILD" -cp "$REFERENCE_CP" "$HERE/AnalyticPropagatorOracle.java" >&2

printf '{\n'
printf '  "_source": {\n'
printf '    "generator": "fixtures-generators/orekit_analytic_oracle/generate.sh",\n'
printf '    "oracle": "Orekit EcksteinHechlerPropagator, BrouwerLyddanePropagator, FixedPointConverter with EcksteinHechlerTheory and BrouwerLyddaneTheory (damping 1)",\n'
printf '    "orekit": "13.1.10",\n'
printf '    "orekit_jar": "%s",\n' "$OREKIT_JAR"
printf '    "hipparchus": "4.0.3",\n'
printf '    "hipparchus_jar": "%s",\n' "$HIPPARCHUS_JAR"
printf '    "orekit_data_commit": "%s",\n' "$DATA_COMMIT"
printf '    "java": "%s",\n' "$JAVA_VERSION"
printf '    "frame": "EME2000; both theories are frame-agnostic and take the pole as +Z",\n'
printf '    "units": "kilometres, kilometres per second, radians, seconds; mu in km^3/s^2; m2 in rad/s^2",\n'
printf '    "encoding": "IEEE 754 binary64 bits as hexadecimal strings",\n'
printf '    "states": "initial is the osculating Cartesian state each propagator starts from; samples are Orekit propagateOrbit at dt_s seconds from epoch; from_mean starts a propagator from the given mean elements (PropagationType.MEAN)",\n'
printf '    "eckstein_hechler_elements": "circular parameters a, ex = e cos(pa), ey = e sin(pa), i, raan, alpha_m = pa + mean anomaly",\n'
printf '    "brouwer_lyddane_elements": "Keplerian a, e, i, pa, raan, m (mean anomaly)"\n'
printf '  },\n'
java -cp "$BUILD:$REFERENCE_CP" AnalyticPropagatorOracle
printf '}\n'
