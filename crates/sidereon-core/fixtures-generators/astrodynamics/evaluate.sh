#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
flags=(--locked --release --features preload)
export PORTABLE_MATH_BUILD_FLAGS="${flags[*]}"
cargo build "${flags[@]}" \
    --manifest-path "$here/../portable-math/Cargo.toml" --target-dir "$build/math"
export FLEXIBLAS=netlib
export PORTABLE_MATH_COUNTS_FILE="$build/counts"
export PYTHONPATH="$here/..${PYTHONPATH:+:$PYTHONPATH}"
export LD_PRELOAD="$build/math/release/libgeometry_oracle_math.so${LD_PRELOAD:+:$LD_PRELOAD}"
case "${1:?reference is required}" in
    delta_t|vallado) "${PYTHON:-python3}" "$here/$1.py" ;;
    *) exit 2 ;;
esac
