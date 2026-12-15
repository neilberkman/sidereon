#!/usr/bin/env bash
# Regenerate tests/fixtures/rinex_receive_time_oracle.json: the GPS-time and
# product-time receive epochs of RINEX observation labels in GPS, UTC, BeiDou and
# TAI time around the 2016-12-31 and 1981-06-30 leap seconds. See
# receive_time_oracle.c, and coordinate_scales.py for the TT, TDB, TCG and TCB
# queries and the observation labels stated in those scales, which it derives
# in mpmath (PYTHON selects the interpreter).
#
# usage: RTKLIB_SRC=/path/to/RTKLIB/src ERFA_SRC=/path/to/erfa-2.0.1/src ./generate.sh
#
# RTKLIB_SRC is the `src` directory of a clean RTKLIB demo5 checkout at commit
# 75a2e56275485b21a67bd35bc94bbeb8936e1a74. ERFA_SRC is the `src` directory of
# ERFA 2.0.1. Both are compiled unmodified with -ffp-contract=off -fno-fast-math
# and the portable libm shim, ERFA as generate_erfa_utc.py compiles it. The
# fixture is read by the Rust tests in tests/rinex_spp_receive_time.rs.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FIX="$HERE/../../tests/fixtures"
OUT="$FIX/rinex_receive_time_oracle.json"
SRC="$(cd "${RTKLIB_SRC:?set RTKLIB_SRC to the RTKLIB demo5 src directory}" && pwd -P)"
ERFA="$(cd "${ERFA_SRC:?set ERFA_SRC to the ERFA 2.0.1 src directory}" && pwd -P)"
PIN="75a2e56275485b21a67bd35bc94bbeb8936e1a74"
[[ "$SRC" == "$(git -C "$SRC/.." rev-parse --show-toplevel)/src" ]]
[[ "$(git -C "$SRC/.." rev-parse HEAD)" == "$PIN" ]]
[[ -z "$(git -C "$SRC/.." status --porcelain --untracked-files=all -- src)" ]]
grep -qF 'AC_INIT([erfa],[2.0.1])' "$ERFA/../configure.ac"
BUILD="$(mktemp -d)"
OUT_TMP="$(mktemp "$FIX/.rinex_receive_time_oracle.json.XXXXXX")"
trap 'rm -rf "$BUILD"; rm -f "$OUT_TMP"' EXIT

MATH="$HERE/../portable-math"
FLAGS_TEXT="-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3 -include portable-math/math.h (RTKLIB); -O2 -ffp-contract=off -fno-fast-math -include erfa_math.h (ERFA)"
RTKLIB_FLAGS=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -w "-I$SRC"
              -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3
              -include "$MATH/math.h")
ERFA_FLAGS=(-O2 -ffp-contract=off -fno-fast-math -w "-I$ERFA" -include "$HERE/../erfa_math.h")
cargo build --release --offline --locked --manifest-path "$MATH/Cargo.toml" \
    --target-dir "$BUILD/math"
# The time functions are in rtkcmn.c, which also calls the trace functions.
for unit in rtkcmn trace; do
    cc "${RTKLIB_FLAGS[@]}" -c "$SRC/$unit.c" -o "$BUILD/rtklib_$unit.o"
done
for unit in cal2jd d2dtf d2tf dat dtf2d erfadatextra jd2cal taiutc utctai; do
    cc "${ERFA_FLAGS[@]}" -c "$ERFA/$unit.c" -o "$BUILD/erfa_$unit.o"
done
cc "${RTKLIB_FLAGS[@]}" -o "$BUILD/oracle" "$HERE/receive_time_oracle.c" "$BUILD"/*.o \
    "$BUILD/math/release/libgeometry_oracle_math.a" -lm

sha256_file() {
    if command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        sha256sum "$1" | awk '{print $1}'
    fi
}
"$BUILD/oracle" > "$BUILD/cases.json"
PYTHON="${PYTHON:-python3}"
MPMATH_VERSION="$("$PYTHON" -I -c 'import mpmath; print(mpmath.__version__)')"
"$PYTHON" -I "$HERE/coordinate_scales.py" "$BUILD/cases.json" > "$BUILD/cases_coordinate.json"
"$PYTHON" -I "$HERE/coordinate_scales.py" --labels > "$BUILD/coordinate_labels.json"
{
    printf '{"provenance":{"tools":["rtklibexplorer/RTKLIB demo5 %s","ERFA 2.0.1","mpmath %s"],' "$PIN" "$MPMATH_VERSION"
    printf '"calls":"RTKLIB epoch2time, timeadd, bdt2gpst, gpst2bdt, time2epoch, time2doy, time2gpst, timediff; ERFA eraDtf2d, eraUtctai, eraTaiutc, eraD2dtf",'
    printf '"coordinate_scales":"tt, tdb, tcg and tcb_j2000_s, and every value of coordinate_label_cases, derived in mpmath at 80 digits by coordinate_scales.py, which states the relations and the bounds",'
    printf '"generator":"fixtures-generators/rinex_receive_time_oracle/generate.sh",'
    printf '"generator_sha256":"%s",' "$(sha256_file "$HERE/receive_time_oracle.c")"
    printf '"coordinate_generator_sha256":"%s",' "$(sha256_file "$HERE/coordinate_scales.py")"
    printf '"compiler_flags":"%s","portable_libm_version":"0.2.16"},\n' "$FLAGS_TEXT"
    printf '"cases":'
    cat "$BUILD/cases_coordinate.json"
    printf ',"coordinate_label_cases":'
    cat "$BUILD/coordinate_labels.json"
    printf '}\n'
} > "$OUT_TMP"
python3 -c 'import json, sys; json.load(open(sys.argv[1]))' "$OUT_TMP"
chmod 644 "$OUT_TMP"
mv -f "$OUT_TMP" "$OUT"
echo "wrote $OUT"
