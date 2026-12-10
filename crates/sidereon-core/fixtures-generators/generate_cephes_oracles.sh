#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "${1:-}" in
    integrity) GENERATOR="$HERE/../tests/fixtures/gen_integrity_quality_oracles.py" ;;
    fusion) GENERATOR="$HERE/generate_fusion_gate_oracles.py" ;;
    ppp-raim) GENERATOR="$HERE/generate_ppp_raim_oracles.py" ;;
    # This one also needs FLEXIBLAS=netlib.
    normal-tails) GENERATOR="$HERE/generate_normal_tails.py" ;;
    # These two also need FLEXIBLAS=netlib, NETLIB_REFERENCE and, for
    # normality, SWILK_REFERENCE; see statistics_reference.py.
    dop-multi) GENERATOR="$HERE/generate_dop_multi.py" ;;
    normality) GENERATOR="$HERE/generate_normality.py" ;;
    *) printf 'expected integrity, fusion, ppp-raim, normal-tails, dop-multi or normality\n' >&2; exit 2 ;;
esac
shift
SRC="${XSF_SRC:?set XSF_SRC to the SciPy 1.18.0 xsf source directory}"
HEADERS_SHA=9025f7eca16fc95190185ff49918457c1810766add24218bdae8989b55719ea7
ACTUAL_SHA="$(cd "$SRC" && find include/xsf -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum)"
[[ "${ACTUAL_SHA%% *}" == "$HEADERS_SHA" ]]
BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT

cargo build --release --offline --locked --features preload \
    --manifest-path "$HERE/portable-math/Cargo.toml" --target-dir "$BUILD/math"
LD_PRELOAD="$BUILD/math/release/libgeometry_oracle_math.so" \
    PORTABLE_MATH_COUNTS_FILE="$BUILD/math-counts" \
    python3 "$GENERATOR" --xsf-include "$SRC/include" "$@"
