#!/usr/bin/env bash
# GNSS attitudes from Orekit's org.orekit.gnss.attitude providers on
# closed-form satellite and Sun trajectories. Writes fixture JSON to stdout.
#
# usage: OREKIT_CP='<dir>/*' OREKIT_DATA=<orekit-data checkout> ./generate.sh > fixture.json
#
# OREKIT_CP is the Orekit and Hipparchus jar classpath. A '<dir>/*' entry
# includes the jars in that directory. OREKIT_DATA is an orekit-data
# checkout, identified by its commit. Requires a JDK (javac and java).
set -euo pipefail

: "${OREKIT_CP:?set OREKIT_CP to the Orekit and Hipparchus jar classpath}"
: "${OREKIT_DATA:?set OREKIT_DATA to an orekit-data directory}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT

javac -nowarn -d "$BUILD" -cp "$OREKIT_CP" "$HERE/GnssAttitudeOracle.java" \
    "$HERE/../orekit_earth_orientation_oracle/EarthOrientationOracle.java" >&2

jar_version() {
    # The version in the file name of the jar named $1-<version>.jar on the
    # classpath; a classpath entry ending in '*' stands for its directory's jars.
    local jar
    # Unquoted on purpose: a 'dir/*' entry expands to the jars in dir.
    for jar in ${OREKIT_CP//:/ }; do
        case "$(basename "$jar")" in
            "$1"-[0-9]*.jar) basename "$jar" .jar | sed "s/^$1-//"; return ;;
        esac
    done
    echo unknown
}

OREKIT_VERSION="$(jar_version orekit)"
HIPPARCHUS_VERSION="$(jar_version hipparchus-core)"
DATA_COMMIT="$(git -C "$OREKIT_DATA" rev-parse HEAD 2>/dev/null || echo unknown)"

JAVA_VERSION="$(java -version 2>&1 | head -1)"
JAVA_VERSION=${JAVA_VERSION//\"/\\\"}

PROVENANCE="$(printf '{"generator": "fixtures-generators/orekit_gnss_attitude_oracle/generate.sh", "oracle": "Orekit %s org.orekit.gnss.attitude providers (fresh at each epoch; reused across ascending epochs followed by revisit indices in cases, and in listed row order including out-of-order and repeated epochs in sequences) and uncached IERS 2010 SP3 ITRF-to-GCRF positions", "sp3_input": "RTKLIB demo5 pephpos, rtklib_sp3_node_oracle.json attitude_sp3", "orekit": "%s", "hipparchus": "%s", "orekit_data_commit": "%s", "java": "%s"}' \
    "$OREKIT_VERSION" "$OREKIT_VERSION" "$HIPPARCHUS_VERSION" "$DATA_COMMIT" "$JAVA_VERSION")"

"${PYTHON:-python3}" - "$HERE/../../tests/fixtures/sp3/rtklib_sp3_node_oracle.json" > "$BUILD/sp3-samples" <<'PY'
import json
import sys
from pathlib import Path

for row in json.loads(Path(sys.argv[1]).read_text())["attitude_sp3"]:
    print(row["epoch_j2000_s_bits"], *row["position_ecef_m_bits"])
PY
java -cp "$BUILD:$OREKIT_CP" GnssAttitudeOracle "$OREKIT_DATA" "$PROVENANCE" "$BUILD/sp3-samples"
