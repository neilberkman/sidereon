#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
scipy_archive=${1:?SciPy 1.18.0 source archive required}
lapack_archive=${2:?Reference LAPACK 3.12.1 source archive required}
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
flags=(-O2 -ffp-contract=off -fno-fast-math)

sha256sum --check <<EOF
67b2ad2ad54c72ca6d04975a9b2df8c3638c34ddd5b28738e94fc2b57929d378  $scipy_archive
2ca6407a001a474d4d4d35f3a61550156050c48016d949f0da0529c0aa052422  $lapack_archive
EOF
tar -xf "$scipy_archive" -C "$build"
tar -xf "$lapack_archive" -C "$build"
scipy_source="$build/scipy-1.18.0"
lapack_source="$build/lapack-3.12.1"
scipy_package=$(python3 -c 'import scipy; print(scipy.__path__[0])')
scipy_version=$(python3 -c 'import scipy; print(scipy.__version__)')
grep -Fxq "Version: $scipy_version" "$scipy_source/PKG-INFO"
include=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')
suffix=$(python3 -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
mkdir "$build/site"
cp -as "$scipy_package" "$build/site/"
ppoly="$build/site/scipy/interpolate/_ppoly$suffix"
rm "$ppoly"
python3 -m cython -3 -I "$(dirname "$scipy_package")" \
    --module-name scipy.interpolate._ppoly -o "$build/_ppoly.c" \
    "$scipy_source/scipy/interpolate/_ppoly.pyx"
cc "${flags[@]}" -shared -fPIC -I"$include" "$build/_ppoly.c" -o "$ppoly"

cmake -S "$lapack_source" -B "$build/netlib" -DBUILD_SHARED_LIBS=ON \
    -DBUILD_TESTING=OFF -DBUILD_INDEX64_EXT_API=OFF -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_Fortran_COMPILER=gfortran -DCMAKE_Fortran_FLAGS="${flags[*]}" \
    -DCMAKE_Fortran_FLAGS_RELEASE=
cmake --build "$build/netlib" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
lapack="$build/netlib/lib/liblapack.so"
blas="$build/netlib/lib/libblas.so"

PYTHONPATH="$build/site${PYTHONPATH:+:$PYTHONPATH}" \
    LD_PRELOAD="$lapack:$blas" LD_DEBUG=bindings \
    python3 "$here/generate_sp3_clock_spline.py" "$build/fixture.json" "$ppoly" "${flags[*]}" \
    2>"$build/bindings.log" || { tail -n 30 "$build/bindings.log" >&2; exit 1; }
for symbol in dgtsv_ dgetrf_ dgetrs_ dgecon_; do
    grep -F '/scipy/linalg/_flapack.' "$build/bindings.log" |
        grep -F "to $lapack [0]: normal symbol " |
        grep -F "$symbol'" > /dev/null
done
cp "$build/fixture.json" "$here/../tests/fixtures/sp3/scipy_clock_spline_endpoints.json"
