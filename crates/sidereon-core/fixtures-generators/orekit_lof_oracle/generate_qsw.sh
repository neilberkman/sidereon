#!/usr/bin/env bash
# LOFType.QSW rotations, StateCovariance frame changes to and from
# LOFType.QSW_INERTIAL, and LOFType.QSW relative-state transforms as JSON on
# standard output (tests/fixtures/relative_frames/orekit_qsw.json). Chief
# states are Keplerian or literal states in km and km/s, plus states scaled by
# powers of two where Orekit's binary64 intermediates overflow or underflow,
# and covariances within the 6x6 covariance tolerances relative to their own
# largest diagonal entry changed at states where the rotation shrinks it.
# Values are encoded as hexadecimal binary64 bits.
# OREKIT_CP supplies Orekit 13.1.10 and Hipparchus 4.0.3. No orekit-data is
# read: every state is in GCRF at J2000 TT.
set -euo pipefail

: "${OREKIT_CP:?set OREKIT_CP to the Orekit 13.1.10 and Hipparchus 4.0.3 classpath}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT

javac -d "$BUILD" -cp "$OREKIT_CP" "$HERE/LofOracle.java"
java -cp "$BUILD:$OREKIT_CP" org.orekit.frames.LofOracle --qsw > "$BUILD/out.json"

# The fixture is only meaningful for the pinned versions.
grep -q '"orekit": "13.1.10"' "$BUILD/out.json" || { echo "Orekit is not 13.1.10" >&2; exit 1; }
grep -q '"hipparchus": "4.0.3"' "$BUILD/out.json" || { echo "Hipparchus is not 4.0.3" >&2; exit 1; }
grep -Fq '"java_runtime": "21.0.13.1+2-LTS"' "$BUILD/out.json" || { echo "Unexpected Java runtime version" >&2; exit 1; }
grep -Fq '"java_vendor": "Eclipse Adoptium"' "$BUILD/out.json" || { echo "Unexpected Java runtime vendor" >&2; exit 1; }
cat "$BUILD/out.json"
