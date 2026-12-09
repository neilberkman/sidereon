#!/usr/bin/env bash
# Regenerate tests/fixtures/rtk/rtklib_ephpos_glonass_sbas_oracle.json: RTKLIB `ephpos`
# GLONASS and SBAS broadcast positions, 1 ms forward-difference velocities and clocks
# at transmission epochs that carry a binary64 fraction of a second, over
# tests/fixtures/nav/BRDM00DLR_S_20201760000_01D_MN.rnx. See rtklib_ephpos_oracle.c.
#
# usage: RTKLIB_SRC=/path/to/RTKLIB/src ./generate.sh
#
# RTKLIB_SRC is the `src` directory of a clean RTKLIB demo5 checkout at commit
# 75a2e56275485b21a67bd35bc94bbeb8936e1a74, compiled with -ffp-contract=off and the
# portable libm shim. The fixture is read by the Rust tests
# `glonass_and_sbas_record_velocities_match_rtklib_ephpos_at_split_epochs` and
# `ssr_broadcast_states_match_rtklib_ephpos_at_split_transmit_epochs`.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FIX="$HERE/../../tests/fixtures"
OUT="$FIX/rtk/rtklib_ephpos_glonass_sbas_oracle.json"
NAV_NAME="nav/BRDM00DLR_S_20201760000_01D_MN.rnx"
SRC="$(cd "${RTKLIB_SRC:?set RTKLIB_SRC to the RTKLIB demo5 src directory}" && pwd -P)"
PIN="75a2e56275485b21a67bd35bc94bbeb8936e1a74"
[[ "$SRC" == "$(git -C "$SRC/.." rev-parse --show-toplevel)/src" ]]
[[ "$(git -C "$SRC/.." rev-parse HEAD)" == "$PIN" ]]
[[ -z "$(git -C "$SRC/.." status --porcelain --untracked-files=all -- src)" ]]
BUILD="$(mktemp -d)"
OUT_TMP="$(mktemp "$FIX/rtk/.rtklib_ephpos_glonass_sbas_oracle.json.XXXXXX")"
trap 'rm -rf "$BUILD"; rm -f "$OUT_TMP"' EXIT

MATH="$HERE/../portable-math"
FLAGS_TEXT="-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3 -D_DARWIN_C_SOURCE -include portable-math/math.h"
FLAGS=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -w "-I$SRC"
       -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3
       -D_DARWIN_C_SOURCE -include "$MATH/math.h")
cargo build --release --offline --locked --manifest-path "$MATH/Cargo.toml" \
    --target-dir "$BUILD/math"
# ephemeris.c is compiled inside the oracle's translation unit, which reaches its
# static ephpos, selgeph and selseph.
for unit in rtkcmn trace rinex rtkpos postpos solution lambda geoid sbas pntpos \
    preceph options ppp ppp_ar rtcm rtcm2 rtcm3 rtcm3e ionex tides sofa; do
    cc "${FLAGS[@]}" -c "$SRC/$unit.c" -o "$BUILD/$unit.o"
done
cc "${FLAGS[@]}" -o "$BUILD/oracle" "$HERE/rtklib_ephpos_oracle.c" "$BUILD"/*.o \
    "$BUILD/math/release/libgeometry_oracle_math.a" -lm

sha256_file() {
    if command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        sha256sum "$1" | awk '{print $1}'
    fi
}
{
    printf '{"provenance":{"tool":"rtklibexplorer/RTKLIB demo5","commit":"%s",' "$PIN"
    printf '"generator":"fixtures-generators/rtklib_ephpos_oracle/generate.sh",'
    printf '"generator_sha256":"%s",' "$(sha256_file "$HERE/rtklib_ephpos_oracle.c")"
    printf '"compiler_flags":"%s","portable_libm_version":"0.2.16"},\n' "$FLAGS_TEXT"
    printf '"nav":"%s","nav_sha256":"%s",\n' "$NAV_NAME" "$(sha256_file "$FIX/$NAV_NAME")"
    printf '"fields":["sat","teph_j2000_whole_s","time_j2000_whole_s","time_fraction_bits",'
    printf '"reference_j2000_whole_s","reference_fraction_bits","issue","svh","excluded",'
    printf '"x_m","y_m","z_m","vx_m_s","vy_m_s","vz_m_s","clock_s","issue_state"],\n'
    printf '"cases":'
    "$BUILD/oracle" "$FIX/$NAV_NAME"
    printf '}\n'
} > "$OUT_TMP"
python3 -c 'import json, sys; json.load(open(sys.argv[1]))' "$OUT_TMP"
chmod 644 "$OUT_TMP"
mv -f "$OUT_TMP" "$OUT"
echo "wrote $OUT"
