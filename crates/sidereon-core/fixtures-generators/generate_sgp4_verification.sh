#!/usr/bin/env bash
# Write tests/sgp4_verification.json from Vallado's SGP4 C++ as python-sgp4
# 2.22 ships it, built as generate_skyfield_events.sh builds it: binary64
# without contraction or fast-math, every transcendental from the portable
# libm shim (the libm crate 0.2.16), the shim linked and preloaded.
#
# Usage, from crates/sidereon-core:
#     fixtures-generators/generate_sgp4_verification.sh path/to/sgp4-2.22.tar.gz
#
# The archive is python-sgp4 2.22's source distribution from PyPI; its
# SHA-256 is checked below.
#
# `sin` and `cos` stay separate calls. The shim header defines `sin` and
# `cos` as macros for `portable_sin` and `portable_cos`, external functions
# the compiler does not treat as builtins, so it cannot fuse a `sin` and a
# `cos` of one argument into one `sincos` call. The build checks that: the
# extension must import both `portable_sin` and `portable_cos`, and no
# `sin`, `cos` or `sincos` symbol, or the script stops.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
archive=${1:?python-sgp4 2.22 source archive (sgp4-2.22.tar.gz) required}
sdist_sha256=17f0a2eaad2dca065b6de25c1ceaa940ff7cfa8cc67120cb4111a00f177b86f9
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
python_executable=${PYTHON:-python3}
shim_manifest="$here/portable-math/Cargo.toml"
cxx=${CXX:-c++}
flags=(-O2 -ffp-contract=off -fno-fast-math)

actual=$("$python_executable" -I -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$archive")
if [[ $actual != "$sdist_sha256" ]]; then
    echo "sgp4-2.22.tar.gz SHA-256 is $actual, expected $sdist_sha256" >&2
    exit 1
fi
tar -xzf "$archive" -C "$build"
source_dir="$build/sgp4-2.22"

cargo build --release --features preload --manifest-path "$shim_manifest" --target-dir "$build/math"
include=$("$python_executable" -c 'import sysconfig; print(sysconfig.get_path("include"))')
suffix=$("$python_executable" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
mkdir "$build/site"
cp -R "$source_dir/sgp4" "$build/site/"
if [[ $(uname -s) == Darwin ]]; then
    shim="$build/math/release/libgeometry_oracle_math.dylib"
    bundle=(-bundle -undefined dynamic_lookup)
    preload=(DYLD_INSERT_LIBRARIES="$shim")
else
    shim="$build/math/release/libgeometry_oracle_math.so"
    bundle=(-shared -fPIC)
    preload=(LD_PRELOAD="$shim")
fi
extension="$build/site/sgp4/vallado_cpp$suffix"
"$cxx" "${flags[@]}" "${bundle[@]}" \
    -I "$include" -include "$here/portable-math/math.h" \
    "$source_dir/extension/SGP4.cpp" "$source_dir/extension/wrapper.cpp" "$shim" \
    -o "$extension"

imports=$(nm -u "$extension" | awk '{print $NF}' | sed -e 's/^_//' -e 's/@.*//')
for name in portable_sin portable_cos; do
    if ! grep -qx "$name" <<<"$imports"; then
        echo "the extension does not import $name" >&2
        exit 1
    fi
done
for name in sin cos sincos __sincos_stret; do
    if grep -qx "$name" <<<"$imports"; then
        echo "the extension imports $name; sin and cos must be separate portable calls" >&2
        exit 1
    fi
done

env "${preload[@]}" PYTHONPATH="$build/site" PYTHONNOUSERSITE=1 \
    SGP4_SOURCE_DIR="$source_dir" SGP4_SDIST_SHA256="$sdist_sha256" \
    SGP4_EXTENSION="$extension" SGP4_CXX_VERSION="$("$cxx" --version | head -n 1)" \
    SGP4_CXX_FLAGS="${flags[*]} -include portable-math/math.h" \
    SGP4_EXTENSION_IMPORTS="$(grep -E '^(portable_|sin|cos|tan|atan|asin|acos|pow|exp|log|sqrt|fmod|floor|fabs)' <<<"$imports" | sort -u | tr '\n' ' ')" \
    "$python_executable" "$here/generate_sgp4_verification.py"
