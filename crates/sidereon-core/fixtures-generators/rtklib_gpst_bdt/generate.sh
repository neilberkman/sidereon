#!/usr/bin/env bash
# Regenerate sidereon-cli/tests/fixtures/rtklib_gpst_bdt.tsv: the BDT week and time
# of week RTKLIB gives for GPST broadcast reference times, and the GPST it maps them
# back to. The CLI and MCP inspection tests of simultaneous GPS and BeiDou records
# read it.
#
# usage: RTKLIB_SRC=/path/to/RTKLIB/src ./generate.sh
#
# RTKLIB_SRC is the `src` directory of a clean RTKLIB demo5 checkout at commit
# 75a2e56275485b21a67bd35bc94bbeb8936e1a74. It is compiled with -ffp-contract=off
# -fno-fast-math and the portable libm 0.2.16 in `portable-math`.
set -euo pipefail
export LC_ALL=C

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
generators="$(cd "$here/.." && pwd)"
out="$generators/../../sidereon-cli/tests/fixtures/rtklib_gpst_bdt.tsv"
src="$(cd "${RTKLIB_SRC:?set RTKLIB_SRC to the RTKLIB demo5 src directory}" && pwd -P)"
pin=75a2e56275485b21a67bd35bc94bbeb8936e1a74
[[ "$src" == "$(git -C "$src" rev-parse --show-toplevel)/src" ]]
[[ "$(git -C "$src" rev-parse HEAD)" == "$pin" ]]
[[ -z "$(git -C "$src/.." status --porcelain --untracked-files=all -- src)" ]]
build="$(mktemp -d)"
trap 'rm -rf "$build"' EXIT

flags=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -ffunction-sections -fdata-sections
    -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3)
case "$(uname -s)" in
    Darwin) link=-Wl,-dead_strip ;;
    *) link=-Wl,--gc-sections ;;
esac
math="$generators/portable-math"
cargo build --offline --release --locked --manifest-path "$math/Cargo.toml" --target-dir "$build/math"
cc "${flags[@]}" -w -I "$src" -include "$math/math.h" "$link" \
    "$here/rtklib_gpst_bdt.c" "$src/rtkcmn.c" "$src/trace.c" \
    "$build/math/release/libgeometry_oracle_math.a" -lm -o "$build/gpst_bdt"

# Broadcast reference times of 2022-06-08 10:00:00 and 12:00:00 GPST.
cases='gps 2213 295200
gps 2213 302400'

tmp="$(mktemp "$out.XXXXXX")"
{
    printf '# fixtures-generators/rtklib_gpst_bdt/generate.sh\n'
    printf '# RTKLIB demo5 %s (rtklibexplorer/RTKLIB)\n' "$pin"
    printf '#   rtklib_gpst_bdt.c: gpst2time, gpst2bdt, time2bdt, bdt2time, bdt2gpst, time2gpst, timediff\n'
    printf '#   %s %s -include portable-math/math.h\n' "${flags[*]}" "$link"
    printf '# %s\n' "$(cc --version | head -n 1)"
    printf '# libm 0.2.16 (portable-math)\n'
    printf '# gps WEEK TOW bdt BDT_WEEK BDT_TOW back GPS_WEEK GPS_TOW gpst_minus_bdt SECONDS\n'
    printf '#   BDT_TOW = time2bdt(gpst2bdt(gpst2time(WEEK, TOW)), &BDT_WEEK)\n'
    printf '#   GPS_TOW = time2gpst(bdt2gpst(bdt2time(BDT_WEEK, BDT_TOW)), &GPS_WEEK)\n'
    printf '#   SECONDS = timediff(gpst2time(WEEK, TOW), gpst2bdt(gpst2time(WEEK, TOW)))\n'
    printf '# Times of week and seconds are binary64 bits.\n'
    "$build/gpst_bdt" <<< "$cases"
} > "$tmp"
mv -f "$tmp" "$out"
echo "wrote $out"
