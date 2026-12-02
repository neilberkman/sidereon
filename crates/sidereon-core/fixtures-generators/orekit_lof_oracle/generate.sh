#!/usr/bin/env bash
# QSW and TNW projections as JSON on standard output (orekit_lof.json).
# Cases use synthetic Keplerian states and IGS ultra-rapid minus final SP3
# positions on 2026-05-13, 00:00 to 03:00 GPST. Positions and velocities are
# in m and m/s, respectively, encoded as hexadecimal binary64 bits.
# OREKIT_CP supplies Orekit 13.1.10 and Hipparchus 4.0.3; OREKIT_DATA supplies
# the IERS 2010 Earth orientation parameters.
set -euo pipefail

: "${OREKIT_CP:?set OREKIT_CP to the Orekit 13.1.10 and Hipparchus 4.0.3 classpath}"
: "${OREKIT_DATA:?set OREKIT_DATA to an orekit-data checkout}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SP3="$HERE/../../tests/fixtures/sp3"
BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT

DATA_COMMIT="$(git -C "$OREKIT_DATA" rev-parse HEAD)"

javac -d "$BUILD" -cp "$OREKIT_CP" "$HERE/LofOracle.java"
java -cp "$BUILD:$OREKIT_CP" org.orekit.frames.LofOracle "$OREKIT_DATA" "$DATA_COMMIT" \
    "$SP3/IGS0OPSFIN_20261330000_03H_15M_ORB.SP3" \
    "$SP3/IGS0OPSULT_20261311800_02D_15M_ORB_2245_0415.SP3" \
    "$SP3/IGS0OPSULT_20261320000_02D_15M_ORB_2145_0415.SP3" > "$BUILD/out.json"

# The fixture is only meaningful for the pinned versions.
grep -q '"orekit": "13.1.10"' "$BUILD/out.json" || { echo "Orekit is not 13.1.10" >&2; exit 1; }
grep -q '"hipparchus": "4.0.3"' "$BUILD/out.json" || { echo "Hipparchus is not 4.0.3" >&2; exit 1; }
cat "$BUILD/out.json"
