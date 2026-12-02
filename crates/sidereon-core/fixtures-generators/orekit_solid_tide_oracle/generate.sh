#!/usr/bin/env bash
# IERS 2010 solid Earth tide fixtures. The Step 2 fixture contains the
# frequency-dependent corrections and fundamental arguments at 64 epochs.
# The field fixture contains degrees 2–4 for supplied Earth-fixed Sun and Moon
# positions in km, including a real epoch with DE440 body positions. UT1 is
# taken as TAI for Step 2. Binary64 values are hexadecimal bits.
# OREKIT_CP supplies the Orekit and Hipparchus jars; OREKIT_DATA supplies
# DE440 and Earth orientation for the real epoch.
# Pass --constituents to print the Step 2 constituent order instead.
set -euo pipefail

case "$#:${1:-}" in
    0:|1:--constituents) ;;
    *) echo 'usage: generate.sh [--constituents]' >&2; exit 2 ;;
esac

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FIX="$HERE/../../tests/fixtures/tides"
: "${OREKIT_CP:?set OREKIT_CP to the Orekit and Hipparchus jars}"
BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT
javac -d "$BUILD" -cp "$OREKIT_CP" "$HERE/TideStep2Oracle.java" "$HERE/SolidTidesFieldOracle.java"

if [[ "${1:-}" == "--constituents" ]]; then
    java -cp "$BUILD:$OREKIT_CP" TideStep2Oracle --constituents
    exit
fi

: "${OREKIT_DATA:?set OREKIT_DATA to an orekit-data checkout}"

jar_version() {
    local prefix="$1" jar
    for jar in ${OREKIT_CP//:/ }; do
        case "$(basename "$jar")" in
            "$prefix"-[0-9]*.jar)
                unzip -p "$jar" META-INF/MANIFEST.MF | awk '$1 == "Bundle-Version:" {print $2}' | tr -d '\r'
                return ;;
        esac
    done
    echo unknown
}
OREKIT_VERSION="$(jar_version orekit)"
HIPPARCHUS_VERSION="$(jar_version hipparchus-core)"
DATA_COMMIT="$(git -C "$OREKIT_DATA" rev-parse HEAD)"

{
    printf '{\n'
    printf '  "_source": {\n'
    printf '    "generator": "fixtures-generators/orekit_solid_tide_oracle/generate.sh",\n'
    printf '    "orekit": "%s", "hipparchus": "%s",\n' "$OREKIT_VERSION" "$HIPPARCHUS_VERSION"
    printf '    "oracle": "Orekit %s IERSConventions.IERS_2010.getTideFrequencyDependenceFunction, IERS Conventions (2010) Chapter 6 Tables 6.5a, 6.5b, 6.5c and Equations 6.8a, 6.8b",\n' "$OREKIT_VERSION"
    printf '    "arguments": "gamma = GMST + pi with TAI as the UT1 scale, and the Delaunay arguments l, l_prime, f, d, omega, in radians, as Orekit formed them",\n'
    printf '    "epochs": "TT Julian date jd_whole + tt_fraction; UT1 = TT - 32.184 s"\n'
    printf '  },\n'
    printf '  "epochs": [\n'
    java -cp "$BUILD:$OREKIT_CP" TideStep2Oracle
    printf '  ]\n'
    printf '}\n'
} > "$FIX/geopotential_tide_step2_orekit.json"

{
    printf '{\n'
    printf '  "_source": {\n'
    printf '    "generator": "fixtures-generators/orekit_solid_tide_oracle/generate.sh",\n'
    printf '    "orekit": "%s", "hipparchus": "%s",\n' "$OREKIT_VERSION" "$HIPPARCHUS_VERSION"
    printf '    "orekit_data_commit": "%s",\n' "$DATA_COMMIT"
    printf '    "oracle": "Orekit %s org.orekit.forces.gravity.SolidTidesField with IERSConventions.IERS_2010 Love numbers, frequency-dependence function and permanent tide, pole tide off; IERS Conventions (2010) Section 6.2.1 Steps 1 and 2 and Section 6.2.2",\n' "$OREKIT_VERSION"
    printf '    "inputs": "SolidTidesField runs in SI: mu = 3.986004415e14 m^3/s^2, ae = 6378136.3 m, GM Sun = 1.3271244004193938e20 m^3/s^2, GM Moon = 4.902800066e12 m^3/s^2; sun_km and moon_km are converted to metres by multiplying by 1000 before evaluation, while de440_real_epoch records and evaluates DE440 sun_m and moon_m directly in metres; gamma and the Delaunay arguments are those Orekit formed with TAI as the UT1 scale",\n'
    printf '    "real_epoch": "2003-05-06T13:43:32.125Z; real_epoch uses supplied analytic body positions, de440_real_epoch uses Orekit DE440 positions in IERS 2010 ITRF for Step 1 only",\n'
    printf '    "fields": "tide_free and zero_tide are the corrections for a tide-free and a zero-tide central field, degrees 2 to 4, orders 0 to n"\n'
    printf '  },\n'
    java -cp "$BUILD:$OREKIT_CP" org.orekit.forces.gravity.SolidTidesFieldOracle "$OREKIT_DATA"
    printf '  ]\n'
    printf '}\n'
} > "$FIX/geopotential_tide_orekit_field.json"
