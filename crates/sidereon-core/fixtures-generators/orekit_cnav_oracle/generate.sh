#!/usr/bin/env bash
# Usage: ./generate.sh > ../../tests/fixtures/orekit_cnav_oracle.json
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${JAVA_HOME:?set JAVA_HOME to Temurin 21}"
: "${OREKIT_CP:?set OREKIT_CP to the Orekit 13.1.10 and Hipparchus 4.0.3 jars}"
: "${OREKIT_DATA:?set OREKIT_DATA to an orekit-data checkout}"

BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT
NAV="tests/fixtures/nav/BRD400DLR_S_20261800000_01H_MN_trim.rnx"
JAVA_VERSION=$("$JAVA_HOME/bin/java" -version 2>&1 | sed -n '2p')
[[ "$JAVA_VERSION" == 'OpenJDK Runtime Environment Temurin-21.0.13.1+2 (build 21.0.13.1+2-LTS)' ]] || {
    printf 'Expected Temurin 21.0.13.1+2, found %s\n' "$JAVA_VERSION" >&2
    exit 1
}
DATA_REVISION=$(git -C "$OREKIT_DATA" rev-parse HEAD)
NAV_SHA=$(sha256sum "$HERE/../../$NAV" | cut -d' ' -f1)

"$JAVA_HOME/bin/javac" -d "$BUILD" -cp "$OREKIT_CP" "$HERE/CnavOracle.java"
printf '{\n'
printf '  "source": {\n'
printf '    "generator": "fixtures-generators/orekit_cnav_oracle/generate.sh",\n'
printf '    "rinex": "%s",\n' "$NAV"
printf '    "rinex_sha256": "%s",\n' "$NAV_SHA"
printf '    "orekit": "13.1.10",\n'
printf '    "hipparchus": "4.0.3",\n'
printf '    "orekit_data_commit": "%s",\n' "$DATA_REVISION"
printf '    "java": "%s",\n' "$JAVA_VERSION"
printf '    "platform": "%s",\n' "$(uname -sm)"
printf '    "compile_flags": "-d -cp",\n'
printf '    "runtime_flags": "-Xint -cp",\n'
printf '    "orbit": "GNSSPropagator.propagateInEcef with Toe from the RINEX 4.02 Toc epoch",\n'
printf '    "clock": "ClockCorrectionsProvider on the ECEF state; L1 C/A total uses TGD less ISC L1 C/A",\n'
printf '    "variants": "broadcast uses the parsed clock coefficients. nonzero_af2 uses G01 with af2 set to 2^-60 s/s^2."\n'
printf '  },\n'
printf '  "cases": [\n'
"$JAVA_HOME/bin/java" -Xint -cp "$BUILD:$OREKIT_CP" CnavOracle "$HERE/../../$NAV" "$OREKIT_DATA"
printf '  ]\n}\n'
