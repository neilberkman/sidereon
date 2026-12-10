#!/usr/bin/env bash
# RTKLIB demo5 forward PPP, GPS L1C/L2W, ZIM2, 2026-05-13.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
fix="$here/../../tests/fixtures"
src=$(cd "${RTKLIB_SRC:?set RTKLIB_SRC to the demo5 src directory}" && pwd -P)
pin=75a2e56275485b21a67bd35bc94bbeb8936e1a74
[[ "$src" == "$(git -C "$src" rev-parse --show-toplevel)/src" ]]
[[ "$(git -C "$src" rev-parse HEAD)" == "$pin" ]]
[[ -z "$(git -C "$src" status --porcelain --untracked-files=all -- .)" ]]
build=$(mktemp -d)
out="$fix/ppp/zim2_pppos.json.gz"
tmp=$(mktemp "$out.XXXXXX")
trap 'rm -rf "$build"; rm -f "$tmp"' EXIT

math="$here/../portable-math"
flags=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -w "-I$src"
       -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3
       -D_DARWIN_C_SOURCE -DORACLE_MATH_TAN -include "$math/math.h")
cargo build --release --locked --manifest-path "$math/Cargo.toml" --target-dir "$build/math"
for unit in rtkcmn trace rinex rtkpos postpos solution lambda geoid sbas preceph \
    ephemeris options pntpos ppp ppp_ar rtcm rtcm2 rtcm3 rtcm3e ionex tides sofa; do
    hooks=()
    case "$unit" in
        rtkpos) hooks=(-Dpppos=record_pppos);;
        ppp) hooks=(-Dfilter=record_filter -Dsatposs=record_satposs -Dtidedisp=record_tidedisp
                    -Dantmodel=record_antmodel -Dantmodel_s=record_antmodel_s
                    -Dsunmoonpos=record_sunmoonpos);;
    esac
    cc "${flags[@]}" "${hooks[@]}" -c "$src/$unit.c" -o "$build/$unit.o"
done
cc "${flags[@]}" -o "$build/epochs" "$here/epochs.c" "$build"/*.o \
    "$build/math/release/libgeometry_oracle_math.a" -lm

cd "$fix"
inputs=(obs/ZIM200CHE_R_20261330000_01H_30S_MO_120epoch.rnx
        nav/BRDC00IGS_R_20261330000_ZIM2_GPS.rnx
        sp3/IGS0OPSFIN_20261330000_03H_15M_ORB.SP3
        clk/IGS0OPSFIN_20261330000_90M_30S_CLK.CLK
        antex/igs20_zim2_gps_trim.atx
        bias/COD0OPSFIN_20261330000_01D_01D_OSB.BIA)
{
    printf '{"provenance":{"revision":"%s","libm":"0.2.16",' "$pin"
    printf '"generator":"fixtures-generators/rtklib_ppp_oracle/generate.sh",'
    printf '"compiler_flags":"-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -w -I$RTKLIB_SRC -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3 -D_DARWIN_C_SOURCE -DORACLE_MATH_TAN -include portable-math/math.h"},\n'
    printf '"inputs":{'
    sep=''
    for input in "${inputs[@]}"; do
        digest=$(sha256sum "$input")
        printf '%s"%s":"%s"' "$sep" "$input" "${digest%% *}"
        sep=,
    done
    printf '},\n"runs":[\n'
    "$build/epochs" 7 "${inputs[@]}" "$build/kinematic.pos"
    printf ',\n'
    "$build/epochs" 8 "${inputs[@]}" "$build/static.pos"
    printf '],\n"filter_cases":'
    "$build/epochs" filter
    printf '}\n'
} | gzip -n -9 > "$tmp"
chmod 644 "$tmp"
mv "$tmp" "$out"
