#!/usr/bin/env bash
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
build="$(mktemp -d)"
trap 'rm -rf "$build"' EXIT

case "$(uname -s)" in
    Darwin) preload=DYLD_INSERT_LIBRARIES; suffix=dylib ;;
    *) preload=LD_PRELOAD; suffix=so ;;
esac
cargo build --offline --release --locked --features preload \
    --manifest-path "$here/portable-math/Cargo.toml" \
    --target-dir "$build/math" 1>&2
env "$preload=$build/math/release/libgeometry_oracle_math.$suffix" \
    "PORTABLE_MATH_COUNTS_FILE=$build/counts" FLEXIBLAS=netlib \
    "${PYTHON:-python3}" "$here/generate_araim_oracles.py" "$@"
