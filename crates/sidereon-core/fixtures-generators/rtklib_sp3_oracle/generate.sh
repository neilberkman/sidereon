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
# Copies of the static product with record accuracy codes under four pairs of
# `%f` bases. Each P record gets axis exponents and a clock exponent from its
# position in the file, including zero, negative, blank and the 99/999 field
# maximum. The first copy also has a missing clock for G16 at the seventh
# epoch and a zero clock for G18 at the eighth.
make_accuracy_product() {
    awk -v position_base="$1" -v clock_base="$2" -v clock_gaps="$3" '
        function code(width, value) { return sprintf("%" width "s", value) }
        /^%f/ && !based {
            printf "%%f %10.7f %12.9f%s\n", position_base, clock_base, substr($0, 27)
            based = 1
            next
        }
        /^\*/ { epoch++ }
        /^P/ {
            record++
            x = 1 + (record * 7) % 23
            y = 1 + (record * 11 + 3) % 29
            z = 1 + (record * 13 + 5) % 31
            c = 1 + (record * 37 + 11) % 211
            if (record % 10 == 3) x = 0
            if (record % 12 == 5) y = -1
            if (record % 15 == 7) { z = 99; c = 999 }
            if (record % 9 == 4) c = ""
            if (record % 19 == 0) x = y = z = c = ""
            line = substr($0, 1, 60)
            if (clock_gaps && epoch == 7 && substr(line, 1, 4) == "PG16")
                line = substr(line, 1, 46) " 999999.999999"
            if (clock_gaps && epoch == 8 && substr(line, 1, 4) == "PG18")
                line = substr(line, 1, 46) "      0.000000"
            print line " " code(2, x) " " code(2, y) " " code(2, z) " " code(3, c)
            next
        }
        { print }
    ' "$STATIC_SP3"
}
ACCURACY_ARGUMENTS=()
for spec in "a 1.25 1.025 1" "b 3.0 1.1 0" "c 0.5 0.01 0" "d 0.0 0.0 0"; do
    read -r label position_base clock_base clock_gaps <<< "$spec"
    name="sp3/go_static_accuracy_$label.sp3"
    make_accuracy_product "$position_base" "$clock_base" "$clock_gaps" > "$FIX/$name"
    ACCURACY_ARGUMENTS+=("$name" "$FIX/$name" "$(shasum -a 256 "$FIX/$name" | cut -d ' ' -f 1)")
done
ATTITUDE_SP3="$FIX/sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3"
OUTAGE_SP3="$FIX/sp3/GAP_G01_20201760000_15M.sp3"
ATTITUDE_SHA="$(shasum -a 256 "$ATTITUDE_SP3" | cut -d ' ' -f 1)"
OUTAGE_SHA="$(shasum -a 256 "$OUTAGE_SP3" | cut -d ' ' -f 1)"
# G01 and G02 from the first 13 epochs of the geometry product, relabelled on
# a 300 s grid from 00:00 to 01:00. G01 is absent at 00:55 alone: its line
# there has zero coordinates and the missing clock, so every epoch keeps the
# two records `readsp3b` reads after it. Each position record gets axis and
# clock exponents from its epoch index and satellite number.
SHORT_ARC_NAME="sp3/GAP_G01_0055_20201760000_05M.sp3"
awk '
    function code(width, value) { return sprintf("%" width "s", value) }
    function record(line, s) {
        return substr(line, 1, 60) " " code(2, 2 + (5 * i + 3 * s) % 17) " " \
            code(2, 3 + (7 * i + 5 * s) % 19) " " code(2, 4 + (3 * i + 7 * s) % 13) " " \
            code(3, 20 + (11 * i + 13 * s) % 97)
    }
    BEGIN {
        slots = "  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0"
        print "#cP2020  6 24  0  0  0.00000000      13 TRACK IGb14 FIT GRGS"
        print "## 2111 259200.00000000   300.00000000 59024 0.0000000000000"
        print "+    2   G01G02" substr(slots, 7)
        for (line = 0; line < 4; line++) print "+        " slots
        for (line = 0; line < 5; line++) print "++       " slots
        print "%c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc"
        print "%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc"
        print "%f  1.2500000  1.025000000  0.00000000000  0.000000000000000"
        print "%f  0.0000000  0.000000000  0.00000000000  0.000000000000000"
        print "%i    0    0    0    0      0      0      0      0         0"
        print "%i    0    0    0    0      0      0      0      0         0"
        print "/* G01 AND G02 FROM GRG0MGXFIN_20201760000_01D_15M_ORB.SP3"
        print "/* FIRST 13 EPOCHS RELABELLED AT 300 S"
        print "/* G01 ABSENT AT 00:55"
        print "/* ACCURACY CODES FROM EPOCH INDEX AND SATELLITE NUMBER"
        i = -1
    }
    /^\*/ {
        if (++i == 13) exit
        printf "*  2020  6 24 %2d %2d  0.00000000\n", int(i / 12), (i % 12) * 5
        next
    }
    i >= 0 && /^PG01/ {
        if (i == 11) print "PG01      0.000000      0.000000      0.000000 999999.999999"
        else print record($0, 1)
    }
    i >= 0 && /^PG02/ { print record($0, 2) }
    END { print "EOF" }
' "$GEOMETRY_SP3" > "$FIX/$SHORT_ARC_NAME"
SHORT_ARC_SHA="$(shasum -a 256 "$FIX/$SHORT_ARC_NAME" | cut -d ' ' -f 1)"
if "$BUILD/rtklib_sp3_oracle" \
    "$ACTUAL_REV" "$GEOMETRY_SHA" "$STATIC_SHA" "$NAV_SHA" \
    "$NAV_NAME" "$NAV_SOURCE_URL" "$IONO_MODE" "$TROPO_MODE" \
    "$GEOMETRY_SP3" "$STATIC_SP3" "$NAV_FILE" "$BUILD/sentinels.sp3" \
    "$BUILD/fractional-utc.sp3" "$ATTITUDE_SP3" \
    "$BUILD/small-clock.sp3" "$OUTAGE_SP3" \
    "sp3/$(basename "$ATTITUDE_SP3")" "$ATTITUDE_SHA" "$OUTAGE_SHA" \
    "$FIX/$SHORT_ARC_NAME" "$SHORT_ARC_NAME" "$SHORT_ARC_SHA" \
    "${ACCURACY_ARGUMENTS[@]}" > "$OUT_TMP"; then
    :
else
    RESULT=$?
    printf 'RTKLIB SP3 oracle executable failed with status %d; fixture was not installed\n' \
        "$RESULT" >&2
    exit "$RESULT"
fi
mv "$OUT_TMP" "$OUT"
printf 'wrote %s\n' "$OUT"
