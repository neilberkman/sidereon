#!/usr/bin/env bash
# Orekit 13.1.10, Hipparchus 4.0.3, Temurin 21.0.13.1+2, orekit-data
# 2d6edc9118983d95c51303df05db16ada90b7ee2 (UTC history only).
# From sidereon-core, redirect stdout to tests/fixtures/space_weather/orekit_cssi.txt.
set -euo pipefail

: "${OREKIT_CP:?set OREKIT_CP to the Orekit and Hipparchus classpath}"
: "${OREKIT_DATA:?set OREKIT_DATA to an orekit-data checkout}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CSV="$HERE/../../tests/fixtures/space_weather/SW-All-20260702-trim.csv"
BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT

mkdir "$BUILD/data"
cp "$OREKIT_DATA/tai-utc.dat" "$BUILD/data/"
sha256sum --check --status <<SUMS
3524e1ae34d67e858873a89e59983bbc5bd100221da898e796c1b36036a310c3  $BUILD/data/tai-utc.dat
c9c339aaccc4be3bc20f94fcecfd26a68cc54152159a08e7809050408d7a1310  $CSV
SUMS

javac -cp "$OREKIT_CP" -d "$BUILD" "$HERE/SpaceWeatherOracle.java"
java -cp "$BUILD:$OREKIT_CP" SpaceWeatherOracle "$BUILD/data" "$CSV"
