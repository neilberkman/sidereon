#!/usr/bin/env bash
# Regenerate tests/fixtures/orbit_determination/orbit_parameter_fit_orekit.json:
# Orekit's BatchLSEstimator fitting GPS G03 of the CODE MGEX final orbit
# tests/fixtures/sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3 (2020-06-25, 289
# epochs at 5 minutes) with ParameterDrivers selected on the cannonball SRP
# coefficient, on empirical RTN accelerations, and on ECOM2
# (OrbitParameterOracle.java).
# Read by crates/sidereon-core/tests/orbit_parameter_fit_orekit.rs.
#
# usage: OREKIT_CP='<dir>/*' OREKIT_DATA=<orekit-data checkout> ./generate.sh > fixture.json
#
# OREKIT_CP is a Java classpath holding the Orekit and Hipparchus jars (the
# fixture was made with Orekit 13.1.10 and Hipparchus 4.0.3); a 'dir/*' entry
# stands for the jars in dir. OREKIT_DATA is an orekit-data directory, recorded
# by its git commit; its Earth orientation parameters rotate the SP3 positions
# to GCRF. Needs a JDK (javac, java).
#
# Only the analytic Sun and Moon use the portable libm shim (libm 0.2.16).
# This case also requires the headers under JAVA_HOME.
#
# With --state-only, writes orbit_state_fit_orekit.json for the six Cartesian
# coordinates. With --state-only --de440, writes orbit_state_fit_de440_orekit.json
# using Orekit's DE440 Sun and Moon. Both require a clean OREKIT_DATA checkout
# and PYTHON (default python3) with Skyfield 1.54 and NumPy 2.5.5 for TDB labels.
# With --de440 alone, writes the
# DE440 state and cannonball SRP fit case; with --strict-math, writes
# Java StrictMath sine/cosine reference bits; with --hipparchus-dp853, writes
# Hipparchus DormandPrince853Integrator dense-output and 1-ULP interpolation
# reference bits.
set -euo pipefail

: "${OREKIT_CP:?set OREKIT_CP to the Orekit and Hipparchus jar classpath}"
: "${OREKIT_DATA:?set OREKIT_DATA to an orekit-data directory}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SP3="$HERE/../../tests/fixtures/sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3"
SATELLITE=G03
SERIES_LIBRARY_FLAG=-Dportable.math.library

STATE_ONLY=false
ANALYTIC=false
DE440=false
case "$#:$*" in
    0:) ANALYTIC=true ;;
    1:--state-only) STATE_ONLY=true; ANALYTIC=true ;;
    2:"--state-only --de440"|2:"--de440 --state-only") STATE_ONLY=true; DE440=true ;;
    1:--de440) DE440=true ;;
    1:--strict-math|1:--hipparchus-dp853) ;;
    *)
        echo "Usage: generate.sh [--state-only [--de440] | --de440 | --strict-math | --hipparchus-dp853]" >&2
        exit 2
        ;;
esac

if $STATE_ONLY; then
    DATA_ROOT="$(git -C "$OREKIT_DATA" rev-parse --show-toplevel 2>/dev/null || true)"
    if [[ "$DATA_ROOT" != "$(cd "$OREKIT_DATA" && pwd -P)" || -z "$DATA_ROOT" ]]; then
        echo "OREKIT_DATA must be the root of a git checkout" >&2
        exit 1
    fi
    DATA_STATUS="$(git -C "$OREKIT_DATA" status --porcelain)"
    if [[ -n "$DATA_STATUS" ]]; then
        echo "OREKIT_DATA must have a clean working tree" >&2
        exit 1
    fi
    DATA_COMMIT="$(git -C "$OREKIT_DATA" rev-parse --verify HEAD)"
else
    DATA_COMMIT="$(git -C "$OREKIT_DATA" rev-parse HEAD 2>/dev/null || echo unknown)"
fi

BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT

javac -nowarn -d "$BUILD" -cp "$OREKIT_CP" "$HERE/OrbitParameterOracle.java" >&2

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
JAVA_VERSION="$(java -version 2>&1 | head -1 | sed 's/"/\\"/g')"

ORACLE_DESC="Orekit ${OREKIT_VERSION} BatchLSEstimator, Gauss-Newton, ParameterDrivers selected on SolarRadiationPressure, ParametricAcceleration, and ECOM2"
BUILD_INFO=''
if $STATE_ONLY; then
    BODIES='analytic Sun and Moon'
    EPHEMERIS_INFO=''
    JAVA_FLAGS="$SERIES_LIBRARY_FLAG=<library> -cp <classes>:<classpath>"
    if $DE440; then
        BODIES='Orekit DE440 Sun and Moon'
        EPHEMERIS_INFO=', "ephemeris": "lnxp1990.440"'
        JAVA_FLAGS='-cp <classes>:<classpath>'
    fi
    ORACLE_DESC="Orekit ${OREKIT_VERSION} BatchLSEstimator, Gauss-Newton, Cartesian state only, $BODIES"
    BUILD_INFO="$(printf ', "arguments": "%s", "javac_flags": "-nowarn -d <classes> -cp <classpath>", "java_flags": "%s"' "$*" "$JAVA_FLAGS")"
    BUILD_INFO+="$EPHEMERIS_INFO"
elif [[ "${1:-}" == "--hipparchus-dp853" ]]; then
    ORACLE_DESC="Hipparchus ${HIPPARCHUS_VERSION} DormandPrince853Integrator and DormandPrince853StateInterpolator"
fi
PROVENANCE="$(printf '{"generator": "crates/sidereon-core/fixtures-generators/orekit_orbit_parameter_oracle/generate.sh", "oracle": "%s", "orekit": "%s", "hipparchus": "%s", "orekit_data_commit": "%s", "java": "%s"%s}' \
    "$ORACLE_DESC" "$OREKIT_VERSION" "$HIPPARCHUS_VERSION" "$DATA_COMMIT" "$JAVA_VERSION" "$BUILD_INFO")"

if $STATE_ONLY || $ANALYTIC || $DE440; then
    [[ "$OREKIT_VERSION" == "13.1.10" && "$HIPPARCHUS_VERSION" == "4.0.3" ]]
fi

JAVA_OPTS=()
if $ANALYTIC; then
    : "${JAVA_HOME:?set JAVA_HOME to the JDK directory}"
    FLAGS=(-std=c99 -O2 -ffp-contract=off -fno-fast-math -fPIC -shared)
    LINK=(-lm -pthread -ldl)
    case "$(uname -s)" in
        Darwin) OS=darwin; SUFFIX=dylib ;;
        *) OS=linux; SUFFIX=so; LINK=(-Wl,--no-undefined "${LINK[@]}") ;;
    esac
    cargo +1.98.1 build --release --offline --locked \
        --manifest-path "$HERE/../portable-math/Cargo.toml" --target-dir "$BUILD/math" >&2
    cc "${FLAGS[@]}" -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/$OS" \
        "$HERE/series_math.c" "$BUILD/math/release/libgeometry_oracle_math.a" \
        "${LINK[@]}" -o "$BUILD/libseries_math.$SUFFIX"
    JAVA_OPTS=("$SERIES_LIBRARY_FLAG=$BUILD/libseries_math.$SUFFIX")
    SERIES_MATH="libm 0.2.16 sin and cos (portable-math), $(cc --version | sed -n '1p'), ${FLAGS[*]}, ${LINK[*]}, $(rustc +1.98.1 --version)"
    PROVENANCE="$(printf '%s, "analytic_series_math": "%s"}' "${PROVENANCE%\}}" "$SERIES_MATH")"
fi

oracle=(java ${JAVA_OPTS[@]+"${JAVA_OPTS[@]}"} -cp "$BUILD:$OREKIT_CP"
    org.orekit.frames.OrbitParameterOracle "$OREKIT_DATA" "$PROVENANCE" "$SP3" "$SATELLITE")
if $STATE_ONLY; then
    cargo +1.98.1 build --release --locked --offline --features preload \
        --manifest-path "$HERE/../portable-math/Cargo.toml" --target-dir "$BUILD/preload" >&2
    "${oracle[@]}" "$@" | LD_PRELOAD="$BUILD/preload/release/libgeometry_oracle_math.so" \
        PORTABLE_MATH_COUNTS_FILE="$BUILD/calls" FLEXIBLAS=netlib \
        PYTHONPATH="$HERE/..${PYTHONPATH:+:$PYTHONPATH}" "${PYTHON:-python3}" -B "$HERE/ledger_time.py"
else
    "${oracle[@]}" "$@"
fi
