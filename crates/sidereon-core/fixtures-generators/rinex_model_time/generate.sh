#!/usr/bin/env bash
# Generate `tests/fixtures/rinex_model_time.tsv`: RTKLIB `utc2gpst`, `time2gpst`,
# `gpst2utc` and `ionocorr` at the RINEX receive labels of `cases.tsv`, and
# 50-digit mpmath Galileo Issue 1.2 NeQuick-G slant TEC and E1 group delay at
# those UTC epochs.
#
# usage: RTKLIB_SRC=/path/to/RTKLIB/src GALILEO_PDF=/path/to/Galileo_Ionospheric_Model.pdf ./generate.sh [out.tsv]
#
# RTKLIB_SRC is an unmodified RTKLIB demo5 `src` directory at commit
# 75a2e56275485b21a67bd35bc94bbeb8936e1a74, built with -ffp-contract=off
# -fno-fast-math and portable libm. GALILEO_PDF is the European Commission
# Galileo OS Ionospheric Correction Algorithm Issue 1.2 PDF.
# `positioning` test `rinex_model_time_matches_rtklib_and_nequick_g` reads the
# fixture.
set -euo pipefail
export LC_ALL=C

here="$(cd "$(dirname "$0")" && pwd)"
generators="$(cd "$here/.." && pwd)"
repo="$(cd "$generators/../../.." && pwd)"
out="${1:-$repo/crates/sidereon-core/tests/fixtures/rinex_model_time.tsv}"

rtklib="$(cd "${RTKLIB_SRC:?set RTKLIB_SRC to the RTKLIB demo5 src directory}" && pwd -P)"
pdf="${GALILEO_PDF:?set GALILEO_PDF to Galileo_Ionospheric_Model.pdf (Issue 1.2)}"
python_bin="${PYTHON:-python3}"

rtklib_pin="75a2e56275485b21a67bd35bc94bbeb8936e1a74"
[[ "$rtklib" == "$(git -C "$rtklib/.." rev-parse --show-toplevel)/src" ]]
actual_rev="$(git -C "$rtklib/.." rev-parse HEAD)"
if [[ "$actual_rev" != "$rtklib_pin" ]]; then
    printf 'RTKLIB revision mismatch: expected %s, found %s\n' "$rtklib_pin" "$actual_rev" >&2
    exit 1
fi
dirty="$(git -C "$rtklib/.." status --porcelain --untracked-files=all -- src)"
if [[ -n "$dirty" ]]; then
    printf 'RTKLIB source tree is dirty; refusing to compile these sources:\n%s\n' "$dirty" >&2
    exit 1
fi

build="$(mktemp -d)"
trap 'rm -rf "$build"' EXIT

math="$generators/portable-math"
cargo build --offline --locked --release \
    --manifest-path "$math/Cargo.toml" --target-dir "$build/math" >&2
libm="$build/math/release/libgeometry_oracle_math.a"

rtklib_flags=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -w \
    -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3 \
    -D_DARWIN_C_SOURCE "-I$rtklib" -include "$math/math.h")
rtklib_flags_recorded="-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3 -include portable-math/math.h"

for unit in rtkcmn trace ephemeris preceph ionex sbas pntpos; do
    cc "${rtklib_flags[@]}" -c "$rtklib/$unit.c" -o "$build/$unit.o"
done
cc "${rtklib_flags[@]}" \
    "$here/rtklib_model_time.c" \
    "$build"/*.o \
    "$libm" -lm -o "$build/rtklib_model_time"

"$build/rtklib_model_time" "$build/nequick_cases.txt" < "$here/cases.tsv" > "$build/rtklib_rows.txt"

"$python_bin" "$generators/generate_nequick_g_galileo.py" \
    --pdf "$pdf" --mode eval-tec --cases "$build/nequick_cases.txt" \
    > "$build/nequick_rows.txt"

{
    printf '# fixtures-generators/rinex_model_time/generate.sh from cases.tsv\n'
    printf '# RTKLIB demo5 %s (rtklibexplorer/RTKLIB)\n' "$rtklib_pin"
    printf '#   rinex_model_time/rtklib_model_time.c: epoch2time, utc2gpst, time2gpst, gpst2utc, time2epoch, ionocorr (IONOOPT_BRDC)\n'
    printf '#   %s\n' "$rtklib_flags_recorded"
    printf '# Galileo OS Ionospheric Correction Algorithm, Issue 1.2 (September 2016)\n'
    printf '#   50-digit mpmath evaluation of Section 2 + Annex C + Annex F and Section 1.2 Eq. 1 on E1\n'
    printf '# Whole seconds are counted from J2000 in the label time system; RTKLIB floats are binary64 hex bits.\n'
    printf '# utc: + gps_whole gps_fraction (utc2gpst)\n'
    printf '# gps: + gps_whole gps_fraction week tow utc_whole utc_fraction utc_month utc_hours ion_m var_m2\n'
    printf '# tec: case + Galileo Issue 1.2 mpmath slant TEC (TECU); delay: case, frequency (Hz), exact E1 delay (m)\n'
    cat "$build/rtklib_rows.txt"
    cat "$build/nequick_rows.txt"
} > "$out"
