#!/usr/bin/env bash
# Regenerate Orekit 13.1.10 IGS SSR 4076 decoding oracle fixtures:
#   - tests/fixtures/rtcm/igs_ssr_im201_spec.rtcm3.orekit.jsonl (VTEC subtype 201)
#   - tests/fixtures/rtcm/igs_ssr_sbas_pbias_126_spec.rtcm3.orekit.jsonl (populated SBAS phase bias subtype 126)
#   - tests/fixtures/rtcm/igs_ssr_sbas_pbias_126.orekit.jsonl (RTKLIB-encoded 4076 SBAS phase bias subtype 126)
#
# Requires Temurin 21.0.13.1+2 and OREKIT_CP containing the pinned Orekit 13.1.10
# and Hipparchus 4.0.3 jars.
#
# usage: OREKIT_CP="/path/to/orekit-13.1.10/*:/path/to/hipparchus-4.0.3/*" ./generate.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FIX="$HERE/../../tests/fixtures/rtcm"
: "${OREKIT_CP:?set OREKIT_CP to Orekit 13.1.10 and Hipparchus 4.0.3 jars}"

BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT

sha256_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}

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
    actual="$(sha256_file "$found")"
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

RUNTIME="$(java -version 2>&1)"
EXPECTED_RUNTIME='openjdk version "21.0.13.1" 2026-11-17 LTS
OpenJDK Runtime Environment Temurin-21.0.13.1+2 (build 21.0.13.1+2-LTS)
OpenJDK 64-Bit Server VM Temurin-21.0.13.1+2 (build 21.0.13.1+2-LTS, mixed mode, sharing)'
[[ "$RUNTIME" == "$EXPECTED_RUNTIME" ]] || { echo "expected Temurin 21.0.13.1+2, found $RUNTIME" >&2; exit 1; }
JAVA_VERSION="$(sed -n '1{s/"/\\"/g;p;}' <<< "$RUNTIME")"
ORACLE_SHA="$(sha256_file "$HERE/Oracle.java")"

javac -nowarn -cp "$REFERENCE_CP" -d "$BUILD" "$HERE/Oracle.java"

emit_fixture() {
    local mode="$1" input_rel="$2" out_file="$3"
    local input_path="$FIX/$input_rel"
    local input_sha
    input_sha="$(sha256_file "$input_path")"
    {
        printf '{"_source":{"generator":"fixtures-generators/orekit_igs_ssr_oracle/generate.sh","oracle":"Orekit IgsSsrMessagesParser","oracle_java_sha256":"%s","orekit":"13.1.10","orekit_jar":"%s","hipparchus":"4.0.3","hipparchus_jar":"%s","java":"%s","mode":"%s","input":"tests/fixtures/rtcm/%s","input_sha256":"%s","encoding":"IEEE 754 binary64 bits as hexadecimal strings"}}\n' \
            "$ORACLE_SHA" "$OREKIT_JAR" "$HIPPARCHUS_JAR" "$JAVA_VERSION" "$mode" "$input_rel" "$input_sha"
        java -cp "$BUILD:$REFERENCE_CP" Oracle "$mode" "$input_path"
    } > "$out_file"
}

emit_fixture im201 "igs_ssr_im201_spec.rtcm3" "$FIX/igs_ssr_im201_spec.rtcm3.orekit.jsonl"
emit_fixture sbas126 "igs_ssr_sbas_pbias_126_spec.rtcm3" "$FIX/igs_ssr_sbas_pbias_126_spec.rtcm3.orekit.jsonl"
emit_fixture sbas126 "families/rtklib_encoded_4076.rtcm3" "$FIX/igs_ssr_sbas_pbias_126.orekit.jsonl"
echo "wrote Orekit 13.1.10 IGS SSR oracle fixtures"
