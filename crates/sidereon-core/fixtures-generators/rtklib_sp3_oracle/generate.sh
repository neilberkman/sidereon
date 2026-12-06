#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FIX="$HERE/../../tests/fixtures"
OUT="${1:-$FIX/sp3/rtklib_sp3_node_oracle.json}"
SRC="${RTKLIB_SRC:?set RTKLIB_SRC to the RTKLIB demo5 src directory}"
IONO_MODE="${RTKLIB_IONO_MODE:?set RTKLIB_IONO_MODE to off or brdc}"
TROPO_MODE="${RTKLIB_TROPO_MODE:?set RTKLIB_TROPO_MODE to off or saas}"
NAV_FILE="$FIX/nav/BRDM00DLR_S_20201760000_01D_MN.rnx"
NAV_SOURCE_URL="https://igs.bkg.bund.de/root_ftp/IGS/BRDC/2020/176/BRDM00DLR_S_20201760000_01D_MN.rnx.gz"
case "$IONO_MODE" in
    off|brdc) ;;
    *) printf 'unsupported RTKLIB ionosphere mode: %s\n' "$IONO_MODE" >&2; exit 2 ;;
esac
case "$TROPO_MODE" in
    off|saas) ;;
    *) printf 'unsupported RTKLIB troposphere mode: %s\n' "$TROPO_MODE" >&2; exit 2 ;;
esac
EXPECTED_REV=75a2e56275485b21a67bd35bc94bbeb8936e1a74
ACTUAL_REV="$(git -C "$SRC/.." rev-parse HEAD)"
if [[ "$ACTUAL_REV" != "$EXPECTED_REV" ]]; then
    printf 'RTKLIB revision mismatch: expected %s, found %s\n' "$EXPECTED_REV" "$ACTUAL_REV" >&2
    exit 1
fi
DIRTY_SOURCES="$(git -C "$SRC/.." status --porcelain --untracked-files=all -- src)"
if [[ -n "$DIRTY_SOURCES" ]]; then
    printf 'RTKLIB source tree is dirty; refusing to compile these sources:\n%s\n' "$DIRTY_SOURCES" >&2
    exit 1
fi

BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT
OUT_TMP="$BUILD/rtklib_sp3_node_oracle.json"

COMPILE_FLAGS=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -w "-I$SRC"
    -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3 -D_DARWIN_C_SOURCE
    -include "$HERE/../portable-math/math.h")
BUILD_FLAGS='-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -w -I$RTKLIB_SRC -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3 -D_DARWIN_C_SOURCE -include portable-math/math.h'
cargo build --release --offline --locked \
    --manifest-path "$HERE/../portable-math/Cargo.toml" --target-dir "$BUILD/math"
awk '
    /^extern void dops\(/ {
        print "extern void record_dops_normal(const double *);"
        print "extern void record_dops_covariance(const double *);"
        dops = 1
    }
    { print }
    dops && /matmul\("NT",4,4,n,H,H,Q\);/ {
        print "    record_dops_normal(Q);"
        normal++
    }
    dops && /if \(!matinv\(Q,4\)\)/ {
        print "        record_dops_covariance(Q);"
        covariance++
    }
    dops && /^}/ { dops = 0 }
    END { if (normal != 1 || covariance != 1) exit 1 }
' "$SRC/rtkcmn.c" > "$BUILD/rtkcmn.c"
cc "${COMPILE_FLAGS[@]}" -c "$BUILD/rtkcmn.c" -o "$BUILD/rtkcmn.o"
for unit in trace rinex rtkpos postpos solution lambda geoid sbas \
    pntpos ephemeris options ppp ppp_ar rtcm rtcm2 rtcm3 rtcm3e ionex tides sofa; do
    cc "${COMPILE_FLAGS[@]}" -c "$SRC/$unit.c" -o "$BUILD/$unit.o"
done
cc "${COMPILE_FLAGS[@]}" "-DORACLE_COMPILER_FLAGS=\"$BUILD_FLAGS\"" -o "$BUILD/rtklib_sp3_oracle" \
    "$HERE/rtklib_sp3_oracle.c" "$BUILD"/*.o "$BUILD/math/release/libgeometry_oracle_math.a" -lm

GEOMETRY_SP3="$FIX/sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3"
STATIC_SP3="$FIX/sp3/trimmed_go_static.sp3"
GEOMETRY_SHA="$(shasum -a 256 "$GEOMETRY_SP3" | cut -d ' ' -f 1)"
STATIC_SHA="$(shasum -a 256 "$STATIC_SP3" | cut -d ' ' -f 1)"
NAV_SHA="$(shasum -a 256 "$NAV_FILE" | cut -d ' ' -f 1)"
NAV_NAME="$(basename "$NAV_FILE")"
EXPECTED_NAV_SHA=778e99a30b9fc3f2ea2844219f459535a9060645ec6accf89d83410154db5c53
if [[ "$NAV_SHA" != "$EXPECTED_NAV_SHA" ]]; then
    printf 'broadcast navigation fixture SHA-256 mismatch: expected %s, found %s\n' \
        "$EXPECTED_NAV_SHA" "$NAV_SHA" >&2
    exit 1
fi
mkdir -p "$(dirname "$OUT")"
awk '
    /^\*/ { missing = ($0 ~ /^\*  2020  6 24 11 45 /) }
    missing && /^P/ {
        print substr($0,1,4) "      0.000000 999999.999999      0.000000 999999.999999" substr($0,61)
        next
    }
    /^PG08/ { $0 = substr($0,1,4) " 999999.999999" substr($0,19,28) "-999999.999999" substr($0,61) }
    /^PG10/ { $0 = substr($0,1,4) " 999999.999999 999999.999999 999999.999999" substr($0,47) }
    { print }
' "$GEOMETRY_SP3" > "$BUILD/sentinels.sp3"
awk '
    /^%c M  cc GPS/ { sub(/GPS/, "UTC") }
    /^\*/ { $0 = substr($0, 1, 20) " 0.12345678" }
    { print }
' "$GEOMETRY_SP3" > "$BUILD/fractional-utc.sp3"
awk '
    /^PG08/ { $0 = substr($0, 1, 46) "      0.000001" substr($0, 61) }
    { print }
' "$STATIC_SP3" > "$BUILD/small-clock.sp3"
if "$BUILD/rtklib_sp3_oracle" \
    "$ACTUAL_REV" "$GEOMETRY_SHA" "$STATIC_SHA" "$NAV_SHA" \
    "$NAV_NAME" "$NAV_SOURCE_URL" "$IONO_MODE" "$TROPO_MODE" \
    "$GEOMETRY_SP3" "$STATIC_SP3" "$NAV_FILE" "$BUILD/sentinels.sp3" \
    "$BUILD/fractional-utc.sp3" "$FIX/sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3" \
    "$BUILD/small-clock.sp3" > "$OUT_TMP"; then
    :
else
    RESULT=$?
    printf 'RTKLIB SP3 oracle executable failed with status %d; fixture was not installed\n' \
        "$RESULT" >&2
    exit "$RESULT"
fi
mv "$OUT_TMP" "$OUT"
printf 'wrote %s\n' "$OUT"
