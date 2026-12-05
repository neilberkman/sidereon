#!/usr/bin/env bash
# Run fixture generators against FlexiBLAS netlib with the portable libm
# preloaded. Arguments are generator scripts, relative to the repository root.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
math="$root/crates/sidereon-core/fixtures-generators/portable-math"
build="$(mktemp -d)"
trap 'rm -rf "$build"' EXIT

cargo build --offline --release --features preload --manifest-path "$math/Cargo.toml" \
    --target-dir "$build"
for script in "$@"; do
    LD_PRELOAD="$build/release/libgeometry_oracle_math.so" \
        PORTABLE_MATH_COUNTS_FILE="$build/counts.txt" \
        FLEXIBLAS=netlib "${PYTHON:-python3}" "$root/$script"
done
