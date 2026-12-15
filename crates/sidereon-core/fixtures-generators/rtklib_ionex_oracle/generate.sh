#!/usr/bin/env bash
# Regenerate tests/fixtures/ionex/rtklib_iontec_oracle.json: RTKLIB `readtec`
# and `iontec` over the committed IONEX products, with each L1 delay carried to
# L1, L2 and L5 by `rescode` in pntpos.c. See rtklib_ionex_oracle.c,
# rescode_carrier.c and README.md. The product with height maps is written by
# height_map_product.py.
#
# usage: RTKLIB_SRC=/path/to/RTKLIB/src ./generate.sh [output]
#        RTKLIB_SRC=... ./generate.sh --nodes [output-directory]
#
# RTKLIB_SRC is the `src` directory of a clean RTKLIB demo5 checkout at commit
# 75a2e56275485b21a67bd35bc94bbeb8936e1a74. The sources are compiled with
# -ffp-contract=off and the portable libm shim, tan included.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FIX="$HERE/../../tests/fixtures"
SRC="$(cd "${RTKLIB_SRC:?set RTKLIB_SRC to the RTKLIB demo5 src directory}" && pwd -P)"
PIN=75a2e56275485b21a67bd35bc94bbeb8936e1a74
[[ "$SRC" == "$(git -C "$SRC/.." rev-parse --show-toplevel)/src" ]]
ACTUAL="$(git -C "$SRC/.." rev-parse HEAD)"
if [[ "$ACTUAL" != "$PIN" ]]; then
    printf 'RTKLIB revision mismatch: expected %s, found %s\n' "$PIN" "$ACTUAL" >&2
    exit 1
fi
DIRTY="$(git -C "$SRC/.." status --porcelain --untracked-files=all -- src)"
if [[ -n "$DIRTY" ]]; then
    printf 'RTKLIB source tree is dirty; refusing to compile these sources:\n%s\n' "$DIRTY" >&2
    exit 1
fi

BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT

MATH="$HERE/../portable-math"
FLAGS_TEXT="-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3 -DORACLE_MATH_TAN -include portable-math/math.h"
FLAGS=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -w "-I$SRC" "-I$BUILD"
       -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3
       -DORACLE_MATH_TAN -include "$MATH/math.h")
cargo build --release --offline --locked --manifest-path "$MATH/Cargo.toml" \
    --target-dir "$BUILD/math"
for unit in rtkcmn trace; do
    cc "${FLAGS[@]}" -c "$SRC/$unit.c" -o "$BUILD/$unit.o"
done

TRIMS=(
    COD0OPSFIN_20240010000_01D_01H_GIM_trim.INX
    EMR0OPSFIN_20240010000_01D_01H_GIM_trim.INX
    IGS0OPSFIN_20240010000_01D_02H_GIM_trim.INX
    uqrg0010.24i_trim.INX
    uqrg0010.24i_nan_trim.INX
)
if [[ "${1:-}" == --nodes ]]; then
    OUT="${2:-$FIX/ionex/rtklib}"
    cc "${FLAGS[@]}" -o "$BUILD/nodes" "$HERE/nodes.c" "$BUILD"/*.o \
        "$BUILD/math/release/libgeometry_oracle_math.a" -lm -lpthread
    for name in "${TRIMS[@]}"; do
        (cd "$FIX/ionex" && "$BUILD/nodes" "$name") > "$BUILD/${name%.INX}.nodes"
    done
    mkdir -p "$OUT"
    mv "$BUILD"/*.nodes "$OUT/"
    exit 0
fi

OUT="${1:-$FIX/ionex/rtklib_iontec_oracle.json}"

# ionex.c is compiled inside the oracle's translation unit, which reaches its
# static iondelay and the iontec_ungated copy below. Four calls record the cell
# and fractions interptec forms, whether it takes its bilinear branch, the
# per-map delays iontec forms and its temporal weight; each pattern must match
# one line.
awk '
    { print }
    $0 == "    j=(int)floor(b); b-=j;" {
        print "    record_interptec_cell(i,j,a,b);"; cell++
    }
    $0 == "    if (d[0]>0.0&&d[1]>0.0&&d[2]>0.0&&d[3]>0.0) {" {
        print "        record_interptec_bilinear();"; bilinear++
    }
    $0 == "    stat[1]=iondelay(time,nav->tec+i  ,pos,azel,opt,dels+1,vars+1);" {
        print "    record_iontec_maps(stat,dels);"; maps++
    }
    $0 == "        a=timediff(time,nav->tec[i-1].time)/tt;" {
        print "        record_iontec_weight(i-1,a);"; weight++
    }
    END { if (cell != 1 || bilinear != 1 || maps != 1 || weight != 1) exit 1 }
' "$SRC/ionex.c" > "$BUILD/ionex_hooks.c"

# Below MIN_HGT iontec returns a zero delay before it reads a map. A copy of
# iontec, recording calls included, is appended as the static iontec_ungated,
# with the height clause of that test removed and nothing else changed: it
# blends iondelay on the bracketing maps as iontec does at every other height.
awk '
    { print }
    $0 == "extern int iontec(gtime_t time, const nav_t *nav, const double *pos," {
        copy = 1; header++
    }
    copy {
        line = $0
        if (line == "extern int iontec(gtime_t time, const nav_t *nav, const double *pos,") {
            line = "static int iontec_ungated(gtime_t time, const nav_t *nav, const double *pos,"
        } else if (line == "    if (azel[1]<MIN_EL||pos[2]<MIN_HGT) {") {
            line = "    if (azel[1]<MIN_EL) {"; gate++
        }
        body = body line "\n"
        if ($0 == "}") { copy = 0; closed++ }
    }
    END {
        printf "%s", body
        if (header != 1 || gate != 1 || closed != 1) exit 1
    }
' "$BUILD/ionex_hooks.c" > "$BUILD/ionex_recorded.c"

# pntpos.c is compiled as a unit of its own, with a recording call on either
# side of the operation by which `rescode` carries the L1 delay to the
# signal's carrier, `dion*=SQR(FREQL1/freq)`, and with rescode_carrier.c
# appended to call the static `rescode`. The call before the operation gives
# `dion` the L1 delay the oracle supplies; neither call changes the operation.
# The pattern must match one line.
awk '
    $0 == "            dion*=SQR(FREQL1/freq);" {
        print "            rescode_carrier_before(&dion,freq);"
        print
        print "            rescode_carrier_after(dion);"
        scaled++
        next
    }
    { print }
    END { if (scaled != 1) exit 1 }
' "$SRC/pntpos.c" > "$BUILD/pntpos_hooks.c"
{
    printf 'extern void rescode_carrier_before(double *dion, double freq);\n'
    printf 'extern void rescode_carrier_after(double dion);\n'
    cat "$BUILD/pntpos_hooks.c" "$HERE/rescode_carrier.c"
} > "$BUILD/pntpos_recorded.c"
cc "${FLAGS[@]}" -c "$BUILD/pntpos_recorded.c" -o "$BUILD/pntpos.o"
for unit in ephemeris preceph sbas; do
    cc "${FLAGS[@]}" -c "$SRC/$unit.c" -o "$BUILD/$unit.o"
done

cc "${FLAGS[@]}" -o "$BUILD/oracle" "$HERE/rtklib_ionex_oracle.c" "$BUILD"/*.o \
    "$BUILD/math/release/libgeometry_oracle_math.a" -lm -lpthread

PRODUCTS=(
    "${TRIMS[@]}"
    CODG2920_maps1-3.14I
    CODG3070_maps1-2.02I
    COD0OPSFIN_20240010000_01D_01H_GIM_trim_height_maps.INX
)
ARGS=()
for name in "${PRODUCTS[@]}"; do
    path="$FIX/ionex/$name"
    ARGS+=("$name" "$path" "$(shasum -a 256 "$path" | cut -d ' ' -f 1)")
done

if "$BUILD/oracle" "$PIN" "$FLAGS_TEXT" "${ARGS[@]}" > "$BUILD/out.json"; then
    :
else
    RESULT=$?
    printf 'RTKLIB IONEX oracle failed with status %d; fixture was not installed\n' \
        "$RESULT" >&2
    exit "$RESULT"
fi
mkdir -p "$(dirname "$OUT")"
mv "$BUILD/out.json" "$OUT"
printf 'wrote %s\n' "$OUT"
