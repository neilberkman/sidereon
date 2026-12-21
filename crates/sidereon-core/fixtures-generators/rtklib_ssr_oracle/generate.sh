#!/usr/bin/env bash
# Regenerate the RTKLIB SSR fixtures in tests/fixtures/ssr/:
#   - rtklib_encoded_ssr_high_rate.rtcm3 and rtklib_encoded_ssr_has_grid.rtcm3, SSR
#     streams RTKLIB's encoder writes from the corrections of
#     SSRA03IGS0_2026188140760_3epoch.rtcm3;
#   - rtklib_encoded_ssr_igs_beidou.rtcm3, that stream with each BeiDou 1261 frame
#     replaced by the IGS SSR frame RTKLIB's encoder writes from the RTCM 10403.3
#     1261 fields decoded directly from SSRA03IGS0_2026188140760_3epoch.rtcm3;
#   - rtklib_satpos_ssr_oracle.json, RTKLIB `satposs` (`EPHOPT_SSRAPC`) states for those
#     streams and SSRA03IGS0_2026188140760_3epoch.rtcm3 over
#     BRDC00WRD_S_20261880000_01D_MN_SSR_20261881400.rnx (see trim_nav.py), and for the
#     SSRA02IGS0 1060 frame over BRDC00WRD_S_20261820000_G30_G31.rnx; and RTKLIB
#     `satpos` states of G30 at the SSRA02IGS0 epoch, and of E01 at 2020-06-25 12:01:00
#     GPST over nav/ESBC00DNK_R_20201770000_01D_MN.rnx, for fixed corrections (`points`).
# See rtklib_ssr_oracle.c for the modes. The fixture is read by the Rust test
# `ssr::satpos_ssr_oracle_tests::corrected_states_match_rtklib_satposs`.
#
# usage: RTKLIB_SRC=/path/to/RTKLIB/src ./generate.sh
#
# RTKLIB_SRC is the `src` directory of a clean RTKLIB demo5 checkout at commit
# 75a2e56275485b21a67bd35bc94bbeb8936e1a74, compiled with -ffp-contract=off and the
# portable libm shim.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FIX="$HERE/../../tests/fixtures"
OUT="$FIX/ssr/rtklib_satpos_ssr_oracle.json"
NAV_NAME="ssr/BRDC00WRD_S_20261880000_01D_MN_SSR_20261881400.rnx"
SSRA02_NAV_NAME="ssr/BRDC00WRD_S_20261820000_G30_G31.rnx"
SSRA02_NAME="ssr/SSRA02IGS0_2026181234930_1060.hex"
GALILEO_NAV_NAME="nav/ESBC00DNK_R_20201770000_01D_MN.rnx"
REAL_NAME="ssr/SSRA03IGS0_2026188140760_3epoch.rtcm3"
HIGH_RATE_NAME="ssr/rtklib_encoded_ssr_high_rate.rtcm3"
HAS_GRID_NAME="ssr/rtklib_encoded_ssr_has_grid.rtcm3"
BEIDOU_NAME="ssr/rtklib_encoded_ssr_igs_beidou.rtcm3"
SRC="$(cd "${RTKLIB_SRC:?set RTKLIB_SRC to the RTKLIB demo5 src directory}" && pwd -P)"
PIN="75a2e56275485b21a67bd35bc94bbeb8936e1a74"
[[ "$SRC" == "$(git -C "$SRC/.." rev-parse --show-toplevel)/src" ]]
[[ "$(git -C "$SRC/.." rev-parse HEAD)" == "$PIN" ]]
[[ -z "$(git -C "$SRC/.." status --porcelain --untracked-files=all -- src)" ]]
BUILD="$(mktemp -d)"
OUT_TMP="$(mktemp "$FIX/ssr/.rtklib_satpos_ssr_oracle.json.XXXXXX")"
trap 'rm -rf "$BUILD"; rm -f "$OUT_TMP"' EXIT

MATH="$HERE/../portable-math"
FLAGS_TEXT="-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3 -D_DARWIN_C_SOURCE -include portable-math/math.h"
FLAGS=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -w "-I$SRC"
       -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3
       -D_DARWIN_C_SOURCE -include "$MATH/math.h")
cargo build --release --offline --locked --manifest-path "$MATH/Cargo.toml" \
    --target-dir "$BUILD/math"
# ephemeris.c is compiled inside the oracle's translation unit, which reaches its
# static ephclk.
for unit in rtkcmn trace rinex rtkpos postpos solution lambda geoid sbas pntpos \
    preceph options ppp ppp_ar rtcm rtcm2 rtcm3 rtcm3e ionex tides sofa; do
    cc "${FLAGS[@]}" -c "$SRC/$unit.c" -o "$BUILD/$unit.o"
done
cc "${FLAGS[@]}" -o "$BUILD/oracle" "$HERE/rtklib_ssr_oracle.c" "$BUILD"/*.o \
    "$BUILD/math/release/libgeometry_oracle_math.a" -lm
ORACLE="$BUILD/oracle"

# The receiver times RTKLIB starts the streams from (GPS week, time of week): 2026-07-07
# for SSRA03IGS0 and the streams encoded from it, 2026-06-30 for SSRA02IGS0.
WEEK=2426
TOW=223638
SSRA02_WEEK=2425
SSRA02_TOW=344970
GALILEO_WEEK=2111
GALILEO_TOW=388860

"$ORACLE" encode-high-rate "$FIX/$REAL_NAME" $WEEK $TOW "$FIX/$NAV_NAME" \
    "$FIX/$HIGH_RATE_NAME"
"$ORACLE" encode-has-grid "$FIX/$REAL_NAME" $WEEK $TOW "$FIX/$HAS_GRID_NAME"
# Decode native BeiDou 1261 frames directly from the RTCM 10403.3 bit layout
# (6-bit sat ID, 18-bit IOD field carrying the 8-bit IOD, 22/20/20/21/19/19-bit
# orbit terms, 22/21/27-bit clock terms), in the table format rtklib_ssr_oracle.c reads.
python3 - "$FIX/$REAL_NAME" > "$BUILD/beidou.txt" <<'PY'
import struct, sys

data = open(sys.argv[1], "rb").read()

def read_bits(buf, bitpos, width, signed=False):
    val = 0
    for i in range(width):
        p = bitpos + i
        val = (val << 1) | ((buf[p >> 3] >> (7 - (p & 7))) & 1)
    if signed and (val & (1 << (width - 1))):
        val -= 1 << width
    return val

def hex64(x):
    return f"{struct.unpack('>Q', struct.pack('>d', x))[0]:016x}"

pos = 0
while pos + 6 <= len(data):
    if data[pos] != 0xD3:
        pos += 1
        continue
    length = ((data[pos + 1] & 0x03) << 8) | data[pos + 2]
    if pos + 3 + length + 3 > len(data):
        break
    body = data[pos + 3 : pos + 3 + length]
    msg = read_bits(body, 0, 12)
    if msg == 1261:
        b = 12
        epoch = read_bits(body, b, 20); b += 20
        udi = read_bits(body, b, 4); b += 4
        _mmi = read_bits(body, b, 1); b += 1
        datum = read_bits(body, b, 1); b += 1
        iod = read_bits(body, b, 4); b += 4
        _prov = read_bits(body, b, 16); b += 16
        _sol = read_bits(body, b, 4); b += 4
        nsat = read_bits(body, b, 6); b += 6
        print("frame", pos, epoch, iod, udi, datum, nsat)
        for _ in range(nsat):
            sat_id = read_bits(body, b, 6); b += 6
            sat_iod = read_bits(body, b, 18); b += 18
            dr = read_bits(body, b, 22, True) * 1.0e-4; b += 22
            da = read_bits(body, b, 20, True) * 4.0e-4; b += 20
            dc = read_bits(body, b, 20, True) * 4.0e-4; b += 20
            ddr = read_bits(body, b, 21, True) * 1.0e-6; b += 21
            dda = read_bits(body, b, 19, True) * 4.0e-6; b += 19
            ddc = read_bits(body, b, 19, True) * 4.0e-6; b += 19
            c0 = read_bits(body, b, 22, True) * 1.0e-4; b += 22
            c1 = read_bits(body, b, 21, True) * 1.0e-6; b += 21
            c2 = read_bits(body, b, 27, True) * 2.0e-8; b += 27
            terms = [hex64(v) for v in (dr, da, dc, ddr, dda, ddc, c0, c1, c2)]
            print(sat_id, sat_iod, " ".join(terms))
    pos += 3 + length + 3
PY
"$ORACLE" encode-beidou "$FIX/$REAL_NAME" $WEEK $TOW "$BUILD/beidou.txt" \
    "$FIX/$BEIDOU_NAME"

sha256_file() {
    if command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        sha256sum "$1" | awk '{print $1}'
    fi
}
# One run: stream, observation epochs after each SSR epoch (seconds), after the last
# one, navigation file, receiver week and time of week, then any states options.
run() {
    printf '{"stream":"%s","stream_sha256":"%s",' "$1" "$(sha256_file "$FIX/$1")"
    printf '"nav":"%s","nav_sha256":"%s",' "$4" "$(sha256_file "$FIX/$4")"
    printf '"receiver_week_tow":[%d,%d],"offsets":[%s],"last_offsets":[%s],' \
        "$5" "$6" "$2" "$3"
    printf '"options":"%s",' "${*:7}"
    printf '"cases":'
    "$ORACLE" states "$5" "$6" "$2" "$3" "$FIX/$1" "$FIX/$4" "${@:7}"
    printf '}'
}
{
    printf '{"provenance":{"tool":"rtklibexplorer/RTKLIB demo5","commit":"%s",' "$PIN"
    printf '"generator":"fixtures-generators/rtklib_ssr_oracle/generate.sh",'
    printf '"generator_sha256":"%s",' "$(sha256_file "$HERE/rtklib_ssr_oracle.c")"
    printf '"source_functions":["rtcm3.c:decode_rtcm3","rtcm3e.c:gen_rtcm3",'
    printf '"rinex.c:readrnx","ephemeris.c:satposs/satpos/satpos_ssr/ephclk"],'
    printf '"beidou_corrections":"%s","beidou_corrections_sha256":"%s",' \
        "$REAL_NAME" "$(sha256_file "$FIX/$REAL_NAME")"
    printf '"compiler_flags":"%s","portable_libm_version":"0.2.16"},\n' "$FLAGS_TEXT"
    printf '"fields":["sat","obs_j2000_whole_s","pseudorange_m","tx_j2000_whole_s",'
    printf '"tx_fraction_bits","stream_bytes_decoded","ssr","state"],\n'
    printf '"ssr_fields":["orbit_epoch_j2000_whole_s","clock_epoch_j2000_whole_s",'
    printf '"high_rate_epoch_j2000_whole_s","iode","orbit_iod_ssr","clock_iod_ssr",'
    printf '"high_rate_iod_ssr","svh"],\n'
    printf '"state_fields":["x_m","y_m","z_m","vx_m_s","vy_m_s","vz_m_s","clock_s"],\n'
    printf '"point_fields":["case","sat","j2000_whole_s","iode","corrections","svh","state"],\n'
    printf '"point_correction_fields":["deph_radial_m","deph_along_m","deph_cross_m",'
    printf '"dclk_m","hrclk_m"],\n'
    printf '"runs":[\n'
    run "$REAL_NAME" "3,8" "3,8,30,80,81,90,91,100" "$NAV_NAME" $WEEK $TOW
    printf ',\n'
    run "$HIGH_RATE_NAME" "2,4" "2,4,9,11,30" "$NAV_NAME" $WEEK $TOW
    printf ',\n'
    run "$HAS_GRID_NAME" "" "3,8,30,85" "$NAV_NAME" $WEEK $TOW
    printf ',\n'
    run "$SSRA02_NAME" "" "0,5,30,95" "$SSRA02_NAV_NAME" $SSRA02_WEEK $SSRA02_TOW
    printf ',\n'
    run "$BEIDOU_NAME" "3,8" "3,8,30,80,81,90,91,100" "$NAV_NAME" $WEEK $TOW \
        --only C --beidou-ssr-iod
    printf '\n],\n'
    printf '"points_nav":"%s","points_stream":"%s",' "$SSRA02_NAV_NAME" "$SSRA02_NAME"
    printf '"points_week_tow":[%d,%d],"points_galileo_nav":"%s",' $SSRA02_WEEK $SSRA02_TOW \
        "$GALILEO_NAV_NAME"
    printf '"points_galileo_week_tow":[%d,%d],"points":' $GALILEO_WEEK $GALILEO_TOW
    "$ORACLE" points $SSRA02_WEEK $SSRA02_TOW "$FIX/$SSRA02_NAV_NAME" "$FIX/$SSRA02_NAME" \
        $GALILEO_WEEK $GALILEO_TOW "$FIX/$GALILEO_NAV_NAME"
    printf '}\n'
} > "$OUT_TMP"
python3 -c 'import json, sys; json.load(open(sys.argv[1]))' "$OUT_TMP"
chmod 644 "$OUT_TMP"
mv -f "$OUT_TMP" "$OUT"
echo "wrote $OUT"
