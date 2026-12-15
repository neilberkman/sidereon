#!/usr/bin/env bash
# Regenerate tests/fixtures/clk/rtklib_pephclk_oracle.json (RTKLIB `readrnxc` and
# `pephclk` over the committed RINEX clock fixtures, and `pephclk` on two clock
# records for the synthetic cases of synthetic_pephclk_cases.py) and
# tests/fixtures/antex/rtklib_antmodel_oracle.json (RTKLIB `readpcv`, `antmodel` and
# `antmodel_s` over the committed ANTEX fixtures). See rtklib_clock_pcv_oracle.c.
#
# usage: RTKLIB_SRC=/path/to/RTKLIB/src ./generate.sh
#
# RTKLIB_SRC is the `src` directory of a clean RTKLIB demo5 checkout at commit
# 75a2e56275485b21a67bd35bc94bbeb8936e1a74, compiled with -ffp-contract=off and the
# portable libm shim. The fixtures are read by the Rust tests
# `rinex_clock_matches_rtklib_pephclk_on_committed_products`,
# `rtklib_pephclk_oracle_holds_the_synthetic_clock_cases` and the clock interpolation
# tests beside it, and `antenna_pcv_matches_rtklib_antmodel_on_committed_antex_files`.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FIX="$HERE/../../tests/fixtures"
CLOCK_OUT="$FIX/clk/rtklib_pephclk_oracle.json"
PCV_OUT="$FIX/antex/rtklib_antmodel_oracle.json"
SRC="$(cd "${RTKLIB_SRC:?set RTKLIB_SRC to the RTKLIB demo5 src directory}" && pwd -P)"
PIN="75a2e56275485b21a67bd35bc94bbeb8936e1a74"
[[ "$SRC" == "$(git -C "$SRC/.." rev-parse --show-toplevel)/src" ]]
[[ "$(git -C "$SRC/.." rev-parse HEAD)" == "$PIN" ]]
[[ -z "$(git -C "$SRC/.." status --porcelain --untracked-files=all -- src)" ]]
BUILD="$(mktemp -d)"
CLOCK_TMP="$(mktemp "$FIX/clk/.rtklib_pephclk_oracle.json.XXXXXX")"
PCV_TMP="$(mktemp "$FIX/antex/.rtklib_antmodel_oracle.json.XXXXXX")"
trap 'rm -rf "$BUILD"; rm -f "$CLOCK_TMP" "$PCV_TMP"' EXIT

MATH="$HERE/../portable-math"
FLAGS_TEXT="-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3 -D_DARWIN_C_SOURCE -include portable-math/math.h"
FLAGS=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -w "-I$SRC"
       -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3
       -D_DARWIN_C_SOURCE -include "$MATH/math.h")
cargo build --release --offline --locked --manifest-path "$MATH/Cargo.toml" \
    --target-dir "$BUILD/math"
# preceph.c is compiled inside the oracle's translation unit, which reaches its
# static pephclk.
for unit in rtkcmn trace rinex rtkpos postpos solution lambda geoid sbas pntpos \
    ephemeris options ppp ppp_ar rtcm rtcm2 rtcm3 rtcm3e ionex tides sofa; do
    cc "${FLAGS[@]}" -c "$SRC/$unit.c" -o "$BUILD/$unit.o"
done
cc "${FLAGS[@]}" -o "$BUILD/oracle" "$HERE/rtklib_clock_pcv_oracle.c" "$BUILD"/*.o \
    "$BUILD/math/release/libgeometry_oracle_math.a" -lm

# A copy of the IGS final product with satellite clock records removed, so the
# satellites have outages inside the product and at its first and last epochs.
IGS="clk/IGS0OPSFIN_20261330000_90M_30S_CLK.CLK"
REMOVED=(
    "AS G05  2026 05 13 00 30  0.000000"
    "AS G07  2026 05 13 00 00  0.000000"
    "AS G09  2026 05 13 01 30  0.000000"
    "AS G11  2026 05 13 00 45  0.000000"
    "AS G11  2026 05 13 00 45 30.000000"
)
cp "$FIX/$IGS" "$BUILD/igs_outages.clk"
for prefix in "${REMOVED[@]}"; do
    grep -v -F -e "$prefix" "$BUILD/igs_outages.clk" > "$BUILD/igs_outages.next" || true
    [[ "$(wc -l < "$BUILD/igs_outages.next")" -eq "$(( $(wc -l < "$BUILD/igs_outages.clk") - 1 ))" ]]
    mv "$BUILD/igs_outages.next" "$BUILD/igs_outages.clk"
done

sha256_file() {
    if command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        sha256sum "$1" | awk '{print $1}'
    fi
}
CLOCK_FILES=(
    clk/COM17733_0000-0010.CLK
    clk/COM19620_0000-0100.CLK
    "$IGS"
    clk/lossless/COD0OPSRAP_20262600000_first_epoch_excerpt.clk
    clk/lossless/EMR0OPSRAP_20262600000_first_epoch_excerpt.clk
    clk/lossless/ESA0OPSRAP_20262600000_first_epoch_excerpt.clk
    clk/lossless/GBM0MGXRAP_20262600000_first_epoch_excerpt.clk
    clk/lossless/rinex_clock300_table_a17.clk
    clk/lossless/rinex_clock304_another_example.clk
    clk/lossless/rinex_clock304_table_a17.clk
)
PCV_FILES=(
    antex/igs20_wettzell_trim.atx
    antex/igs_01_relative_trim.atx
    antex/igs20_block_i_g03_trim.atx
    antex/igs20_pasa_scoa_gps.atx
    antex/igs20_zim2_gps_trim.atx
)
provenance() {
    printf '"provenance":{"tool":"rtklibexplorer/RTKLIB demo5","commit":"%s",' "$PIN"
    printf '"generator":"fixtures-generators/rtklib_clock_pcv_oracle/generate.sh",'
    printf '"generator_sha256":"%s",' "$(sha256_file "$HERE/rtklib_clock_pcv_oracle.c")"
    printf '"synthetic_cases_sha256":"%s",' "$(sha256_file "$HERE/synthetic_pephclk_cases.py")"
    printf '"compiler_flags":"%s","portable_libm_version":"0.2.16"},\n' "$FLAGS_TEXT"
}
python3 "$HERE/synthetic_pephclk_cases.py" "$BUILD/oracle" \
    "$FIX/clk/pephclk_overflow_mpmath.json" > "$BUILD/synthetic.json"
{
    printf '{'
    provenance
    printf '"products":[\n'
    first=1
    for file in "${CLOCK_FILES[@]}"; do
        [[ $first -eq 1 ]] || printf ',\n'
        first=0
        printf '{"file":"%s","sha256":"%s","removed_records":[],"oracle":' \
            "$file" "$(sha256_file "$FIX/$file")"
        "$BUILD/oracle" clock "$(basename "$file")" "$FIX/$file"
        printf '}'
    done
    printf ',\n{"file":"%s","sha256":"%s","removed_records":[' "$IGS" "$(sha256_file "$FIX/$IGS")"
    for index in "${!REMOVED[@]}"; do
        [[ $index -eq 0 ]] || printf ','
        printf '"%s"' "${REMOVED[$index]}"
    done
    printf '],"oracle":'
    "$BUILD/oracle" clock igs_outages "$BUILD/igs_outages.clk"
    printf '}\n],\n"synthetic":'
    cat "$BUILD/synthetic.json"
    printf '}\n'
} > "$CLOCK_TMP"
{
    printf '{'
    provenance
    printf '"files":[\n'
    first=1
    for file in "${PCV_FILES[@]}"; do
        [[ $first -eq 1 ]] || printf ',\n'
        first=0
        printf '{"file":"%s","sha256":"%s","oracle":' "$file" "$(sha256_file "$FIX/$file")"
        "$BUILD/oracle" pcv "$(basename "$file")" "$FIX/$file"
        printf '}'
    done
    printf '\n]}\n'
} > "$PCV_TMP"
python3 -c 'import json, sys; [json.load(open(p)) for p in sys.argv[1:]]' "$CLOCK_TMP" "$PCV_TMP"
chmod 644 "$CLOCK_TMP" "$PCV_TMP"
mv -f "$CLOCK_TMP" "$CLOCK_OUT"
mv -f "$PCV_TMP" "$PCV_OUT"
echo "wrote $CLOCK_OUT"
echo "wrote $PCV_OUT"
