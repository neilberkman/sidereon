#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
fixtures="$here/../../tests/fixtures/rinex_nav_modern"
: "${JAVA_HOME:?set JAVA_HOME to Temurin 21}"
: "${OREKIT_CP:?set OREKIT_CP to Orekit 13.1.10 and Hipparchus 4.0.3}"
: "${OREKIT_DATA:?set OREKIT_DATA to an orekit-data checkout}"
classes=$(mktemp -d)
trap 'rm -rf "$classes"' EXIT

"$JAVA_HOME/bin/javac" -d "$classes" -cp "$OREKIT_CP" "$here/ModernNavOracle.java"
printf '# Orekit 13.1.10, Hipparchus 4.0.3\n'
printf '# %s\n' "$("$JAVA_HOME/bin/java" -version 2>&1 | sed -n '2p')"
printf '# %s\n' "$(uname -sm)"
printf '# orekit-data %s\n' "$(git -C "$OREKIT_DATA" rev-parse HEAD)"
printf '# javac -d -cp, java -Xint -cp\n'
printf '# %s beidou.rnx\n' "$(sha256sum "$fixtures/beidou.rnx" | cut -d' ' -f1)"
printf '# %s navic.rnx\n' "$(sha256sum "$fixtures/navic.rnx" | cut -d' ' -f1)"
printf '# SV message offset_s X Y Z Vx Vy Vz polynomial relativistic\n'
"$JAVA_HOME/bin/java" -Xint -cp "$classes:$OREKIT_CP" ModernNavOracle \
    "$OREKIT_DATA" "$fixtures/beidou.rnx" "$fixtures/navic.rnx"
