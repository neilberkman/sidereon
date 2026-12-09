#!/usr/bin/env bash
# Regenerate tests/fixtures/rtk/rtklib_predict_oracle.json: RTKLIB demo5 satellite
# states, `geodist` norms and unit vectors, `satazel` angles and range rates at the
# transmission epochs of `observables::predict`, and the `satposs` state, full `geodist`
# range and `satazel` angles of a pseudorange placed at those epochs, over
# tests/fixtures/sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3 and
# tests/fixtures/nav/BRDM00DLR_S_20201760000_01D_MN.rnx. See rtklib_predict_oracle.c and
# tests/rtklib_predict_oracle.rs.
#
# usage: RTKLIB_SRC=/path/to/RTKLIB/src ./generate.sh
#
# Run from the repository root. RTKLIB_SRC is the `src` directory of a clean RTKLIB
# demo5 checkout at commit 75a2e56275485b21a67bd35bc94bbeb8936e1a74, compiled with
# -ffp-contract=off and the portable libm shim.
#
# Step 1 runs the Rust test `predict_matches_rtklib_geometry_at_its_transmission_epoch`
# with SIDEREON_PREDICT_ORACLE_CASES set, which writes each case `predict` computes with
# its transmission epoch, flight time, satellite state and Doppler. Step 2 runs the
# compiled RTKLIB program on those cases.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FIX="$HERE/../../tests/fixtures"
OUT="$FIX/rtk/rtklib_predict_oracle.json"
SP3_NAME="sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3"
NAV_NAME="nav/BRDM00DLR_S_20201760000_01D_MN.rnx"
SRC="$(cd "${RTKLIB_SRC:?set RTKLIB_SRC to the RTKLIB demo5 src directory}" && pwd -P)"
PIN="75a2e56275485b21a67bd35bc94bbeb8936e1a74"
[[ "$SRC" == "$(git -C "$SRC/.." rev-parse --show-toplevel)/src" ]]
[[ "$(git -C "$SRC/.." rev-parse HEAD)" == "$PIN" ]]
[[ -z "$(git -C "$SRC/.." status --porcelain --untracked-files=all -- src)" ]]
BUILD="$(mktemp -d)"
OUT_TMP="$(mktemp "$FIX/rtk/.rtklib_predict_oracle.json.XXXXXX")"
trap 'rm -rf "$BUILD"; rm -f "$OUT_TMP"' EXIT

MATH="$HERE/../portable-math"
FLAGS_TEXT="-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3 -D_DARWIN_C_SOURCE -include portable-math/math.h"
FLAGS=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -w "-I$SRC"
       -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3
       -D_DARWIN_C_SOURCE -include "$MATH/math.h")
cargo build --release --offline --locked --manifest-path "$MATH/Cargo.toml" \
    --target-dir "$BUILD/math"
# One added line in `geodist` records the norm before the first-order Sagnac term.
awk '
    /^extern double geodist\(/ {
        print "extern void record_geodist_norm(double);"
        geodist = 1
    }
    { print }
    geodist && /r=norm\(e,3\);/ {
        print "    record_geodist_norm(r);"
        recorded++
    }
    geodist && /^}/ { geodist = 0 }
    END { if (recorded != 1) exit 1 }
' "$SRC/rtkcmn.c" > "$BUILD/rtkcmn.c"
cc "${FLAGS[@]}" -c "$BUILD/rtkcmn.c" -o "$BUILD/rtkcmn.o"
# preceph.c is compiled inside the oracle's translation unit, which reaches its static
# pephpos.
for unit in trace rinex rtkpos postpos solution lambda geoid sbas pntpos ephemeris \
    options ppp ppp_ar rtcm rtcm2 rtcm3 rtcm3e ionex tides sofa; do
    cc "${FLAGS[@]}" -c "$SRC/$unit.c" -o "$BUILD/$unit.o"
done
cc "${FLAGS[@]}" -o "$BUILD/oracle" "$HERE/rtklib_predict_oracle.c" "$BUILD"/*.o \
    "$BUILD/math/release/libgeometry_oracle_math.a" -lm

SIDEREON_PREDICT_ORACLE_CASES="$BUILD/cases.txt" cargo test --offline --locked \
    -p sidereon-core --test rtklib_predict_oracle -- --exact \
    predict_matches_rtklib_geometry_at_its_transmission_epoch

sha256_file() {
    if command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        sha256sum "$1" | awk '{print $1}'
    fi
}
{
    printf '{"provenance":{"tool":"rtklibexplorer/RTKLIB demo5","commit":"%s",' "$PIN"
    printf '"generator":"fixtures-generators/rtklib_predict_oracle/generate.sh",'
    printf '"generator_sha256":"%s",' "$(sha256_file "$HERE/rtklib_predict_oracle.c")"
    printf '"source_functions":["preceph.c:peph2pos/pephpos","ephemeris.c:satpos",'
    printf '"rtkcmn.c:geodist/ecef2pos/satazel/dot3"],'
    printf '"compiler_flags":"%s","portable_libm_version":"0.2.16"},\n' "$FLAGS_TEXT"
    printf '"sp3":"%s","sp3_sha256":"%s",\n' "$SP3_NAME" "$(sha256_file "$FIX/$SP3_NAME")"
    printf '"nav":"%s","nav_sha256":"%s",\n' "$NAV_NAME" "$(sha256_file "$FIX/$NAV_NAME")"
    printf '"fields":["product","sat","t_rx_j2000_s","receiver_ecef_m","light_time",'
    printf '"sagnac","transmit_time_j2000_s","flight_time_s","rotated","sat_pos_ecef_m",'
    printf '"sat_velocity_m_s","doppler_hz","rtklib_position_ecef_m","rtklib_velocity_m_s",'
    printf '"rtklib_clock_s","rtklib_peph2pos_clock_s","rtklib_norm_m","rtklib_los_unit",'
    printf '"rtklib_azimuth_deg","rtklib_elevation_deg","rtklib_range_rate_m_s",'
    printf '"rtklib_satposs_position_ecef_m","rtklib_satposs_velocity_m_s",'
    printf '"rtklib_satposs_clock_s","rtklib_satposs_norm_m","rtklib_satposs_geodist_m",'
    printf '"rtklib_satposs_los_unit","rtklib_satposs_azimuth_deg",'
    printf '"rtklib_satposs_elevation_deg"],\n'
    printf '"cases":'
    "$BUILD/oracle" "$FIX/$SP3_NAME" "$FIX/$NAV_NAME" "$BUILD/cases.txt"
    printf '}\n'
} > "$OUT_TMP"
python3 -c 'import json, sys; json.load(open(sys.argv[1]))' "$OUT_TMP"
chmod 644 "$OUT_TMP"
mv -f "$OUT_TMP" "$OUT"
echo "wrote $OUT"
