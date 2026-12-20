#!/usr/bin/env bash
# Shared setup for the reference-comparison rows; each row's run.sh sources it.
#
# Requirements: Linux with taskset, curl, a C and C++ compiler, uv,
# rustup with the 1.98.1 toolchain. The pinned references (netlib SciPy and
# the scalar NumPy build) use Fedora's FlexiBLAS packages: python3-numpy,
# python3-scipy and flexiblas-netlib installed, `dnf download` for
# flexiblas-devel.
#
# Settings (environment):
#   BENCH_WORK    scratch directory for venvs, builds and downloads
#                 (default ~/.cache/sidereon-reference-comparison)
#   BENCH_CORE    core every measured process is pinned to (default: the
#                 highest-numbered core with the largest cpu_capacity)
#   BENCH_CATALOG an existing CelesTrak element-set snapshot to use instead of
#                 downloading one
#   SIDEREON_COMMIT  commit of the Sidereon sources being measured, recorded in
#                 results.json (default: `git rev-parse HEAD` when available)

set -euo pipefail

BENCH_COMMON="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$BENCH_COMMON/../../.." && pwd)"
BENCH_WORK="${BENCH_WORK:-$HOME/.cache/sidereon-reference-comparison}"
BENCH_PYTHON="${BENCH_PYTHON:-3.12.13}"
RUST_TOOLCHAIN="${RUST_TOOLCHAIN:-1.98.1}"
UV="${UV:-uv}"
SGP4_SDIST_SHA256=17f0a2eaad2dca065b6de25c1ceaa940ff7cfa8cc67120cb4111a00f177b86f9
mkdir -p "$BENCH_WORK"
export BENCH_COMMON REPO_ROOT BENCH_WORK
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$BENCH_WORK/target}"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
export FLEXIBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1

if [[ -z "${BENCH_CORE:-}" ]]; then
    best=-1
    for dir in /sys/devices/system/cpu/cpu[0-9]*; do
        capacity=$(cat "$dir/cpu_capacity" 2>/dev/null || echo 0)
        if (( capacity >= best )); then
            best=$capacity
            BENCH_CORE=${dir##*cpu}
        fi
    done
fi
export BENCH_CORE

if [[ -z "${SIDEREON_COMMIT:-}" ]]; then
    SIDEREON_COMMIT=$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)
fi
export SIDEREON_COMMIT

# A fresh venv with the row's pinned requirements, installed from PyPI.
stock_venv() {
    local dir=$1 requirements=$2
    rm -rf "$dir"
    "$UV" venv --quiet --python "$BENCH_PYTHON" "$dir"
    "$UV" pip install --quiet --no-cache --index-url https://pypi.org/simple \
        --python "$dir/bin/python" -r "$requirements"
}

# Release build of the Rust sides; sets HARNESS_BIN.
build_harness() {
    cargo "+$RUST_TOOLCHAIN" build --quiet --release --locked \
        --manifest-path "$BENCH_COMMON/rust/Cargo.toml" --bins
    HARNESS_BIN="$CARGO_TARGET_DIR/release"
    BENCH_RUSTC="$(rustc "+$RUST_TOOLCHAIN" -V)"
    export HARNESS_BIN BENCH_RUSTC
}

# The portable libm the fixture generators preload (the libm crate 0.2.16);
# sets PORTABLE_MATH_SHIM.
portable_math_shim() {
    cargo "+$RUST_TOOLCHAIN" build --quiet --release --locked --features preload \
        --manifest-path "$REPO_ROOT/crates/sidereon-core/fixtures-generators/portable-math/Cargo.toml" \
        --target-dir "$BENCH_WORK/portable-math"
    PORTABLE_MATH_SHIM="$BENCH_WORK/portable-math/release/libgeometry_oracle_math.so"
    export PORTABLE_MATH_SHIM
}

# Vallado's SGP4 C++ from the python-sgp4 2.22 source distribution, built as
# crates/sidereon-core/fixtures-generators/generate_sgp4_verification.sh
# builds it: -O2 -ffp-contract=off -fno-fast-math, every transcendental from
# the portable libm. Usage: pinned_sgp4 <python> <site-dir>. Requires
# portable_math_shim first.
pinned_sgp4() {
    local python=$1 site=$2
    local generators="$REPO_ROOT/crates/sidereon-core/fixtures-generators"
    local archive="$BENCH_WORK/downloads/sgp4-2.22.tar.gz"
    mkdir -p "$BENCH_WORK/downloads"
    if [[ ! -f $archive ]]; then
        curl -fsSL -o "$archive" \
            https://files.pythonhosted.org/packages/source/s/sgp4/sgp4-2.22.tar.gz
    fi
    local actual
    actual=$(sha256sum "$archive" | cut -d' ' -f1)
    if [[ $actual != "$SGP4_SDIST_SHA256" ]]; then
        echo "sgp4-2.22.tar.gz SHA-256 is $actual, expected $SGP4_SDIST_SHA256" >&2
        return 1
    fi
    local source
    source=$(mktemp -d)
    tar -xzf "$archive" -C "$source"
    rm -rf "$site"
    mkdir -p "$site"
    cp -R "$source/sgp4-2.22/sgp4" "$site/"
    local include suffix
    include=$("$python" -c 'import sysconfig; print(sysconfig.get_path("include"))')
    suffix=$("$python" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
    local extension="$site/sgp4/vallado_cpp$suffix"
    "${CXX:-c++}" -O2 -ffp-contract=off -fno-fast-math -shared -fPIC \
        -I "$include" -include "$generators/portable-math/math.h" \
        "$source/sgp4-2.22/extension/SGP4.cpp" "$source/sgp4-2.22/extension/wrapper.cpp" \
        "$PORTABLE_MATH_SHIM" -o "$extension"
    rm -rf "$source"
    local imports
    imports=$(nm -u "$extension" | awk '{print $NF}' | sed -e 's/@.*//')
    for name in portable_sin portable_cos; do
        grep -qx "$name" <<<"$imports" || { echo "$extension does not import $name" >&2; return 1; }
    done
    for name in sin cos sincos; do
        if grep -qx "$name" <<<"$imports"; then
            echo "$extension imports $name; sin and cos must be separate portable calls" >&2
            return 1
        fi
    done
    printf '%s\n' "-O2 -ffp-contract=off -fno-fast-math -include portable-math/math.h" \
        > "$site/sgp4-flags.txt"
    "${CXX:-c++}" --version | head -n 1 >> "$site/sgp4-flags.txt"
}

# pkg-config data for FlexiBLAS; on Fedora without flexiblas-devel installed,
# unpack the package into BENCH_WORK. Sets PKG_CONFIG_PATH.
flexiblas_pkgconfig() {
    if pkg-config --exists flexiblas; then
        return
    fi
    local root="$BENCH_WORK/flexiblas-devel"
    local package="flexiblas-devel"
    local evr
    if evr=$(rpm -q --qf '%{EVR}' flexiblas 2>/dev/null); then
        package="flexiblas-devel-$evr"
    fi
    rm -rf "$root"
    mkdir -p "$root"
    dnf download --quiet --destdir "$root" "$package"
    (cd "$root" && rpm2cpio ./flexiblas-devel-*.rpm | cpio -idm --quiet)
    # The package's .pc names /usr directly; point it at the unpacked headers
    # and at a link to the installed runtime library.
    sed -i -e "s|^prefix=.*|prefix=$root/usr|" -e "s|^libdir=/usr|libdir=$root/usr|" \
        -e "s|^includedir=/usr|includedir=$root/usr|" -e "s| -L/usr| -L$root/usr|" \
        -e "s| -I/usr| -I$root/usr|" "$root/usr/lib64/pkgconfig/flexiblas.pc"
    ln -sf /usr/lib64/libflexiblas.so.3 "$root/usr/lib64/libflexiblas.so"
    export PKG_CONFIG_PATH="$root/usr/lib64/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
}

# The NumPy the Skyfield fixtures were computed with: NumPy 2.5.5 from source
# on FlexiBLAS, scalar kernels (no CPU baseline or dispatch), C and C++ with
# -ffp-contract=off, in a venv on the system Python. An existing venv in <dir>
# is used only when it passes pinned_numpy_check; otherwise it is built again.
# Usage: pinned_numpy_venv <dir> <requirements without numpy> <pinned sgp4 site>
# (from pinned_sgp4 with /usr/bin/python3, on PYTHONPATH for the check, as for
# the reference itself).
pinned_numpy_venv() {
    local dir=$1 requirements=$2 sgp4_site=$3
    if [[ -x $dir/bin/python ]]; then
        if "$dir/bin/pip" install --quiet --no-cache-dir --no-deps -r "$requirements" \
            && pinned_numpy_check "$dir/bin/python" "$sgp4_site"; then
            return
        fi
        echo "$dir does not hold the pinned NumPy build; building it again" >&2
    fi
    build_pinned_numpy "$dir" "$requirements"
    pinned_numpy_check "$dir/bin/python" "$sgp4_site" || {
        echo "the NumPy built in $dir fails the fixture generator's check" >&2
        return 1
    }
}

build_pinned_numpy() {
    local dir=$1 requirements=$2
    flexiblas_pkgconfig
    rm -rf "$dir"
    /usr/bin/python3 -m venv "$dir"
    CFLAGS=-ffp-contract=off CXXFLAGS=-ffp-contract=off \
        "$dir/bin/pip" install --quiet --no-cache-dir --no-binary numpy numpy==2.5.5 \
        -Csetup-args=-Dcpu-baseline=none -Csetup-args=-Dcpu-dispatch=none \
        -Csetup-args=-Dblas=flexiblas -Csetup-args=-Dlapack=flexiblas
    "$dir/bin/pip" install --quiet --no-cache-dir --no-deps -r "$requirements"
}

# Whether <python> runs NumPy 2.5.5 built as the Skyfield fixture generator
# requires (generate_skyfield_events.numerical_kernels: FlexiBLAS with the
# Netlib backend loaded, scalar kernels, -ffp-contract=off). The generator
# module imports python-sgp4, taken from <sgp4 site>.
# Usage: pinned_numpy_check <python> <sgp4 site>.
pinned_numpy_check() {
    PYTHONPATH=$2 FLEXIBLAS=netlib "$1" -c '
import sys
sys.path.insert(0, sys.argv[1])
import numpy
from generate_skyfield_events import numerical_kernels
numerical_kernels()
sys.exit(numpy.__version__ != "2.5.5")
' "$REPO_ROOT/crates/sidereon-core/fixtures-generators" >/dev/null 2>&1
}

# A CelesTrak element-set snapshot of the active catalog. Prints its path and
# writes <path>.source with where it came from. When CelesTrak does not answer,
# the snapshot is the Internet Archive's newest capture of the same CelesTrak
# URL, fetched unmodified (`id_`).
catalog_snapshot() {
    if [[ -n ${BENCH_CATALOG:-} ]]; then
        echo "$BENCH_CATALOG"
        return
    fi
    local url='https://celestrak.org/NORAD/elements/gp.php?GROUP=active&FORMAT=tle'
    local stamp path capture archived
    stamp=$(date -u +%Y%m%dT%H%M%SZ)
    path="$BENCH_WORK/downloads/celestrak-active-$stamp.tle"
    mkdir -p "$BENCH_WORK/downloads"
    if curl -fsSL --compressed --retry 2 --connect-timeout 30 -o "$path" "$url" && [[ -s $path ]]; then
        printf 'url=%s\nretrieved_utc=%s\n' "$url" "$stamp" > "$path.source"
    else
        echo "CelesTrak did not answer; using the Internet Archive's newest capture" >&2
        capture=$(curl -fsS --connect-timeout 30 \
            "https://archive.org/wayback/available?url=celestrak.org/NORAD/elements/gp.php%3FGROUP%3Dactive%26FORMAT%3Dtle&timestamp=${stamp:0:8}" |
            python3 -c 'import json, sys; print(json.load(sys.stdin)["archived_snapshots"]["closest"]["timestamp"])') ||
            return 1
        archived="https://web.archive.org/web/${capture}id_/$url"
        curl -fsSL --compressed --retry 3 --connect-timeout 30 -o "$path" "$archived" || return 1
        [[ -s $path ]] || { echo "empty CelesTrak snapshot" >&2; return 1; }
        printf 'url=%s\nretrieved_utc=%s\narchive_capture_utc=%s\narchive_url=%s\n' \
            "$url" "$stamp" "$capture" "$archived" > "$path.source"
    fi
    echo "$path"
}

# A pinned CelesTrak active-catalog snapshot fetched by Internet Archive
# capture timestamp and checked against its expected SHA-256.
# Usage: pinned_catalog_snapshot <capture_utc> <sha256>
pinned_catalog_snapshot() {
    local capture=$1 expected_sha=$2
    local url='https://celestrak.org/NORAD/elements/gp.php?GROUP=active&FORMAT=tle'
    local archived="https://web.archive.org/web/${capture}id_/$url"
    local path actual stamp
    if [[ -n ${BENCH_CATALOG:-} ]]; then
        path="$BENCH_CATALOG"
    else
        path="$BENCH_WORK/downloads/celestrak-active-${capture}.tle"
        mkdir -p "$BENCH_WORK/downloads"
        if [[ ! -s $path ]]; then
            rm -f "$path.part"
            if ! curl -fsSL --compressed --retry 3 --connect-timeout 30 \
                -o "$path.part" "$archived"; then
                rm -f "$path.part"
                return 1
            fi
            if [[ ! -s "$path.part" ]]; then
                rm -f "$path.part"
                echo "empty CelesTrak snapshot" >&2
                return 1
            fi
            actual=$(sha256sum "$path.part" | cut -d' ' -f1)
            if [[ $actual != "$expected_sha" ]]; then
                rm -f "$path.part"
                echo "$path: SHA-256 is $actual, expected $expected_sha" >&2
                return 1
            fi
            mv -f "$path.part" "$path"
            stamp=$(date -u +%Y%m%dT%H%M%SZ)
            printf 'url=%s\nretrieved_utc=%s\narchive_capture_utc=%s\narchive_url=%s\nsha256=%s\n' \
                "$url" "$stamp" "$capture" "$archived" "$expected_sha" > "$path.source"
        fi
    fi
    actual=$(sha256sum "$path" | cut -d' ' -f1)
    if [[ $actual != "$expected_sha" ]]; then
        echo "$path: SHA-256 is $actual, expected $expected_sha" >&2
        return 1
    fi
    if [[ -z ${BENCH_CATALOG:-} && ! -f "$path.source" ]]; then
        printf 'url=%s\narchive_capture_utc=%s\narchive_url=%s\nsha256=%s\n' \
            "$url" "$capture" "$archived" "$expected_sha" > "$path.source"
    fi
    echo "$path"
}
