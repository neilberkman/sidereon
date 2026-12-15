#!/usr/bin/env bash
# Regenerate tests/fixtures/rinex_model_time.tsv: RTKLIB `utc2gpst`, `time2gpst`,
# `gpst2utc` and `ionocorr` at the RINEX receive labels of `cases.tsv`, and JRC
# NeQuick-G slant TEC on the resulting UTC month and UT hour for a fixed ray, with
# its Galileo equation 202 delay on E1.
#
# usage: RTKLIB_SRC=/path/to/RTKLIB/src NEQUICK_SRC=/path/to/NeQuickJRC ./generate.sh
#
# RTKLIB_SRC is the `src` directory of a clean RTKLIB demo5 checkout at commit
# 75a2e56275485b21a67bd35bc94bbeb8936e1a74, built as
# `rtklib_spp_oracle/generate.sh` builds it. NEQUICK_SRC is a clean NeQuickJRC
# checkout at 02701f280fcfd1c7909a1d1bbc348bc55c625832, built as
# `generate_nequick_g.sh` builds it. Both use -ffp-contract=off -fno-fast-math and
# the portable libm 0.2.16 in `portable-math`. The fixture is read by the
# `positioning` test `rinex_model_time_matches_rtklib_and_jrc`.
set -euo pipefail
export LC_ALL=C

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
generators="$(cd "$here/.." && pwd)"
out="$here/../../tests/fixtures/rinex_model_time.tsv"
rtklib="$(cd "${RTKLIB_SRC:?set RTKLIB_SRC to the RTKLIB demo5 src directory}" && pwd -P)"
nequick="$(cd "${NEQUICK_SRC:?set NEQUICK_SRC to the NeQuickJRC checkout}" && pwd -P)"
rtklib_pin=75a2e56275485b21a67bd35bc94bbeb8936e1a74
nequick_pin=02701f280fcfd1c7909a1d1bbc348bc55c625832
[[ "$(git -C "$rtklib/.." rev-parse HEAD)" == "$rtklib_pin" ]]
[[ -z "$(git -C "$rtklib/.." status --porcelain --untracked-files=all -- src)" ]]
[[ "$(git -C "$nequick" rev-parse HEAD)" == "$nequick_pin" ]]
[[ -z "$(git -C "$nequick" status --porcelain --untracked-files=all -- src/lib)" ]]
build="$(mktemp -d)"
trap 'rm -rf "$build"' EXIT

math="$generators/portable-math"
cargo build --release --locked --manifest-path "$math/Cargo.toml" --target-dir "$build/math"
libm="$build/math/release/libgeometry_oracle_math.a"

# RTKLIB, as rtklib_spp_oracle/generate.sh compiles it.
rtklib_flags=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -w "-I$rtklib"
    -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3
    -D_DARWIN_C_SOURCE -include "$math/math.h")
for unit in rtkcmn trace rinex rtkpos postpos solution lambda geoid sbas preceph \
    ephemeris options ppp ppp_ar rtcm rtcm2 rtcm3 rtcm3e ionex tides sofa pntpos; do
    cc "${rtklib_flags[@]}" -c "$rtklib/$unit.c" -o "$build/$unit.o"
done
cc "${rtklib_flags[@]}" -o "$build/rtklib_model_time" "$here/rtklib_model_time.c" \
    "$build"/*.o "$libm" -lm

# JRC NeQuick-G, as generate_nequick_g.sh compiles it.
lib="$nequick/src/lib"
nequick_flags=(-std=c11 -O2 -ffp-contract=off -fno-fast-math -DNDEBUG
    -DFTR_MODIP_CCIR_AS_CONSTANTS -I"$lib/private" -I"$lib/public"
    -include "$math/math.h" -include "$generators/nequick_g_math.h")
cc "${nequick_flags[@]}" "$generators/nequick_g_jrc.c" "$lib"/*.c "$lib"/CCIR/*.c \
    "$libm" -lm -o "$build/nequick_g"

"$build/rtklib_model_time" "$build/jrc_cases.tsv" < "$here/cases.tsv" > "$build/rtklib.tsv"
"$build/nequick_g" < "$build/jrc_cases.tsv" > "$build/tec.tsv"
"${PYTHON:-python3}" - "$generators" "$build/tec.tsv" > "$build/delay.tsv" <<'PY'
import struct, sys
sys.path.insert(0, sys.argv[1])
from nequick_g_delay import delay_bits
for line in open(sys.argv[2]):
    fields = line.split()
    tec = struct.unpack(">d", bytes.fromhex(fields[-1]))[0]
    print(f"delay {fields[1]} 1575420000 {delay_bits(tec, '1575420000')}")
PY
mpmath_version="$("${PYTHON:-python3}" -c 'import mpmath; print(mpmath.__version__)')"

tmp="$(mktemp "$out.XXXXXX")"
{
    printf '# fixtures-generators/rinex_model_time/generate.sh from cases.tsv\n'
    printf '# RTKLIB demo5 %s (rtklibexplorer/RTKLIB)\n' "$rtklib_pin"
    printf '#   rinex_model_time/rtklib_model_time.c: epoch2time, utc2gpst, time2gpst, gpst2utc, time2epoch, ionocorr (IONOOPT_BRDC)\n'
    printf '#   %s\n' "${rtklib_flags[*]:0:4} -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3"
    printf '# European Commission JRC NeQuick-G 0.1 (2019-12-10)\n'
    printf '# https://github.com/odrisci/NeQuickJRC/tree/%s\n' "$nequick_pin"
    printf '#   nequick_g_jrc.c: %s\n' "${nequick_flags[*]:0:6}"
    printf '# %s\n' "$(cc --version | head -n 1)"
    printf '# libm 0.2.16 (portable-math); FLT_EVAL_METHOD=0; FE_TONEAREST\n'
    printf '# Galileo issue 1.2, Eq. 202 on E1; mpmath %s, 256 bits\n' "$mpmath_version"
    printf '# Whole seconds are counted from J2000 in the label time system; other numbers after the inputs are binary64 bits.\n'
    printf '# utc: + gps_whole gps_fraction (utc2gpst)\n'
    printf '# gps: + gps_whole gps_fraction week tow utc_whole utc_fraction utc_month utc_hours ion_m var_m2\n'
    printf '# tec: JRC case + slant TEC; delay: case, frequency (Hz), nearest binary64 delay (m)\n'
    cat "$build/rtklib.tsv" "$build/tec.tsv" "$build/delay.tsv"
} > "$tmp"
mv -f "$tmp" "$out"
echo "wrote $out"
