#!/usr/bin/env bash
# Reproduce the GLONASS SPP oracle reference `esbc_gps_glonass_spp_l1_demo5.pos`.
#
# Reference solver: RTKLIB-demo5 (rtklibexplorer / EX) rnx2rtkp, version
# "EX 2.5.1", revision 968da9a5791bed08767758409664a317cd90a302.
#
# IMPORTANT GLONASS-nav workaround (reference generation only):
# The committed nav file ESBC00DNK_R_20201770000_01D_RN.rnx is a real RINEX 3.05
# GLONASS product: a "3.05" header and FIVE physical lines per record (epoch +
# FOUR broadcast-orbit lines). The fourth orbit line is the one 3.05 added over
# 3.04 (status flags, the L1/L2 group-delay difference dtaun, URAI, health), and
# gfzrnx wrote its dtaun field as the "unavailable" sentinel .999999999999e+09.
#
# RTKLIB EX 2.5.1 reading the 3.05 GLONASS header parses dtaun from that fourth
# orbit line; the ~1e9 sentinel becomes a garbage L1/L2 group delay that
# corrupts the GLONASS pseudorange (prange() applies -dtaun*c) and fails the
# epoch. So the reference was generated against a COPY of the RN file with only
# its header version edited 3.05 -> 3.04. With a 3.04 header RTKLIB reads three
# GLONASS orbit lines and skips the fourth physical line, leaving dtaun = 0 --
# which is exactly what sidereon does (the basic single-frequency GLONASS user
# applies no L1/L2 group delay). sidereon parses the COMMITTED, unedited 3.05 RN
# file and never reads dtaun (it ignores the fourth orbit line entirely; see the
# test committed_rn_fixture_is_rinex_305_five_line_layout_parsed_correctly), so
# both sides consume the identical broadcast GLONASS ephemeris.
#
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FIX="$HERE/../.."
MATH="$FIX/../../fixtures-generators/portable-math"
SRC="$(cd "${RTKLIB_SRC:?set RTKLIB_SRC to the RTKLIB demo5 src directory}" && pwd -P)"
PIN=968da9a5791bed08767758409664a317cd90a302
APP=app/consapp/rnx2rtkp/rnx2rtkp.c
[[ "$SRC" == "$(git -C "$SRC/.." rev-parse --show-toplevel)/src" ]]
[[ "$(git -C "$SRC/.." rev-parse HEAD)" == "$PIN" ]]
[[ -z "$(git -C "$SRC/.." status --porcelain --untracked-files=all -- src "$APP")" ]]
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

cargo build --release --locked --manifest-path "$MATH/Cargo.toml" --target-dir "$WORK/math"
flags=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math "-I$SRC"
       -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3
       -D_DARWIN_C_SOURCE -include "$MATH/math.h")
cc "${flags[@]}" -o "$WORK/rnx2rtkp" "$SRC/../$APP" \
    "$SRC"/{rtkcmn,trace,rinex,rtkpos,postpos,solution,lambda,geoid,sbas,preceph,pntpos,ephemeris,options,ppp,ppp_ar,rtcm,rtcm2,rtcm3,rtcm3e,ionex,tides,sofa}.c \
    "$WORK/math/release/libgeometry_oracle_math.a" -lm

cd "$FIX"
OBS=obs/ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx
MN=nav/ESBC00DNK_R_20201770000_01D_MN.rnx
RN=nav/ESBC00DNK_R_20201770000_01D_RN.rnx

# Header-only 3.05 -> 3.04 edit on a throwaway copy (only the version field on
# the "RINEX VERSION / TYPE" line changes; the record body is untouched).
RN_304="$WORK/RN_304.rnx"
sed '1 s/^     3.05/     3.04/' "$RN" > "$RN_304"

"$WORK/rnx2rtkp" -k "$HERE/glo_spp.conf" -o "$WORK/reference.pos" \
  "$OBS" "$MN" "$RN_304"

{
    printf '%% RTKLIB revision: %s\n' "$PIN"
    printf '%% arithmetic: -ffp-contract=off -fno-fast-math; portable libm 0.2.16\n'
    sed "s|$RN_304|$RN (RINEX 3.04 header)|" "$WORK/reference.pos" | tr -d '\r'
} > "$WORK/result.pos"
mv "$WORK/result.pos" rtk/esbc_gps_glonass_spp_l1_demo5.pos
