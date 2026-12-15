#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
fix="$here/../../tests/fixtures"
src=$(cd "${RTKLIB_SRC:?expected demo5 src}" && pwd -P)
pin=75a2e56275485b21a67bd35bc94bbeb8936e1a74
[[ "$src" == "$(git -C "$src" rev-parse --show-toplevel)/src" ]]
[[ "$(git -C "$src" rev-parse HEAD)" == "$pin" ]]
[[ -z "$(git -C "$src/.." status --porcelain --untracked-files=all -- src)" ]]

build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
math="$here/../portable-math"
cargo build --release --locked --manifest-path "$math/Cargo.toml" --target-dir "$build/math"
flags=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -w "-I$src"
       -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3
       -D_DARWIN_C_SOURCE -include "$math/math.h")
# Capture the calls from postpos to rtkpos, from rtkpos to pntpos, from relpos
# to satposs and from resamb_LAMBDA to lambda.
cc "${flags[@]}" -Drtkpos=record_epoch -c "$src/postpos.c" -o "$build/postpos.o"
cc "${flags[@]}" -Dlambda=record_lambda -Dpntpos=record_pntpos -Dsatposs=record_satposs \
    -c "$src/rtkpos.c" -o "$build/rtkpos.o"
cc "${flags[@]}" "-DRTKLIB_REVISION=\"$pin\"" -o "$build/epochs" "$here/epochs.c" "$build/postpos.o" "$build/rtkpos.o" \
    "$src"/{rtkcmn,trace,rinex,solution,lambda,geoid,sbas,preceph,pntpos,ephemeris,options,ppp,ppp_ar,rtcm,rtcm2,rtcm3,rtcm3e,ionex,tides,sofa}.c \
    "$build/math/release/libgeometry_oracle_math.a" -lm

cd "$fix"
wetz=(obs/WTZZ00DEU_R_20201770000_01D_30S_MO_120epoch.rnx
      obs/WTZR00DEU_R_20201770000_01D_30S_MO_120epoch.rnx
      nav/ESBC00DNK_R_20201770000_01D_MN.rnx)
pasa=(obs/PASA00ESP_R_20261201000_02H_30S_MO.rnx
      obs/SCOA00FRA_R_20261201000_02H_30S_MO.rnx
      nav/BRDC00WRD_2026120_0800-1400_GPS.rnx
      sp3/IGS0OPSFIN_20261200945_02H30M_15M_ORB.SP3
      clk/IGS0OPSFIN_2026120_095930-120000_GPS.clk)

dump() {
    local profile=$1
    shift
    "$build/epochs" "$profile" "$build/$profile.pos" "$@" > "$build/$profile.json"
}
dump wtzz_static "${wetz[@]}"
# GLONASS fix-and-hold on GPS alone runs exactly as wtzz_static.
dump wtzz_static_glonass_hold "${wetz[@]}"
sed 's/^{"rtklib":"\([0-9a-f]*\)","profile":"wtzz_static_glonass_hold"/{"rtklib":"\1","profile":"wtzz_static"/' \
    "$build/wtzz_static_glonass_hold.json" | cmp - "$build/wtzz_static.json"
rm "$build/wtzz_static_glonass_hold.json"
dump wtzz_static_base_gap "${wetz[@]}"
dump wtzz_kinematic "${wetz[@]}"
rn=nav/ESBC00DNK_R_20201770000_01D_RN.rnx
dump wtzz_grec_sentinel "${wetz[@]}" "$rn"
# RINEX 3.05 GLONASS orbit line 4, field 2: unavailable L1/L2 delay.
sed -E 's/^(.{23})  \.999999999999e\+09/\1 0.000000000000e+00/' "$rn" > "$build/rn.rnx"
dump wtzz_grec "${wetz[@]}" "$build/rn.rnx"
dump wtzz_precise "${wetz[@]}" sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3
dump pasa_l1 "${pasa[@]}"
dump pasa_l1l2 "${pasa[@]}"

mkdir -p rtk/relpos
mv "$build"/*.json rtk/relpos/
