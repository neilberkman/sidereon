#!/usr/bin/env bash
# Reproduce the reference-composed workflow comparison end to end on a Linux host.
#
# Usage:
#   ./run.sh            # Run bit-exact verification, attribution, repeatability,
#                       # ordinary-install comparison, and 1-ULP sensitivity tests;
#                       # write results.json with empty timings {}.
#   ./run.sh --timings  # Also run the single-thread pinned-core timing harness
#                       # (ordinary references vs Sidereon Rust and sidereon==4.6.0
#                       # Python package) and populate timings in results.json.
#
# Optional environment overrides (none required on a fresh Linux host with
# network access, gcc/g++, cmake, rustup 1.98.1, Java 21, and uv):
#   WORK_DIR           scratch directory for builds, venvs, and outputs
#   DATA_DIR           downloaded and verified data inputs
#   RESULTS            output JSON path (default: results.json beside this script)
#   RTKLIB_REPO        local clean git checkout of RTKLIB demo5 at 75a2e562...
#   SGP4_TARBALL       local sgp4-2.22.tar.gz source archive
#   PINNED_NUMPY_VENV  existing pinned NumPy 2.5.5 FlexiBLAS/NETLIB venv (read-only)
#   PROJ_BUILD_DIR     existing generate_geodetic_proj.sh build directory (read-only)
#   GDAL_TARBALL       local gdal-3.10.3.tar.gz release archive
#   GDAL_BUILD_DIR     existing pinned GDAL 3.10.3 build directory (read-only)
#   GDAL_SRC_DIR       GDAL 3.10.3 source tree matching GDAL_BUILD_DIR
#   OREKIT_CP          classpath holding Orekit 13.1.10 and Hipparchus 4.0.3 jars
#   JAVA_HOME          JDK root (falls back to java/javac on PATH)
#   UV                 uv executable (default: uv)
#   CORE               CPU core for timing runs (default: highest-capacity core)
#   REPEAT             warm timing repetitions (default: 7)
#   RUNS               cold timing runs (default: 5)
#   MAX_LOAD           1-minute load average threshold for timings (default: 4)
#   MAX_WAIT_S         max seconds to wait for quiet load (default: 14400)
#   JOBS               max parallel C/C++ build jobs (default: 3)
set -euo pipefail

DO_TIMINGS=0
for arg in "$@"; do
  case "$arg" in
    --timings) DO_TIMINGS=1 ;;
    -h|--help)
      sed -n '2,31p' "$0"
      exit 0
      ;;
    *)
      echo "unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

ROW="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$ROW/../../.." && pwd)"
GEN="$ROOT/crates/sidereon-core/fixtures-generators"
BASE="${TMPDIR:-/tmp}/reference-composed"
WORK_DIR="${WORK_DIR:-$BASE/work}"
DATA_DIR="${DATA_DIR:-$BASE/data}"
RESULTS="${RESULTS:-$ROW/results.json}"
UV="${UV:-uv}"
JOBS="${JOBS:-3}"
REPEAT="${REPEAT:-7}"
RUNS="${RUNS:-5}"
MAX_LOAD="${MAX_LOAD:-4}"
MAX_WAIT_S="${MAX_WAIT_S:-14400}"

mkdir -p "$WORK_DIR" "$DATA_DIR" "$WORK_DIR/bin" "$WORK_DIR/classes"

# Single thread everywhere so BLAS summation order and timings stay deterministic.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
export FLEXIBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1

if [[ -z "${CORE:-}" ]]; then
  best=-1
  CORE=0
  for dir in /sys/devices/system/cpu/cpu[0-9]*; do
    [[ -d "$dir" ]] || continue
    cap=$(cat "$dir/cpu_capacity" 2>/dev/null || echo 0)
    if (( cap >= best )); then
      best=$cap
      CORE=${dir##*cpu}
    fi
  done
fi

JAVA_BIN="${JAVA_HOME:+$JAVA_HOME/bin/}java"
JAVAC_BIN="${JAVA_HOME:+$JAVA_HOME/bin/}javac"

RTKLIB_URL="https://github.com/rtklibexplorer/RTKLIB.git"
RTKLIB_COMMIT="75a2e56275485b21a67bd35bc94bbeb8936e1a74"
RTKLIB_DEFINES=(-DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3)
RTKLIB_PINNED_CFLAGS=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -frecord-gcc-switches -DORACLE_MATH_TAN -DRTKLIB_PINNED_BUILD)
RTKLIB_ORDINARY_CFLAGS=(-std=c99 -O2)
RTKLIB_UNITS=(rtkcmn trace rinex rtkpos postpos solution lambda geoid sbas preceph
              ephemeris options ppp ppp_ar rtcm rtcm2 rtcm3 rtcm3e ionex tides sofa)

SGP4_URL="https://files.pythonhosted.org/packages/source/s/sgp4/sgp4-2.22.tar.gz"
SGP4_SHA256="17f0a2eaad2dca065b6de25c1ceaa940ff7cfa8cc67120cb4111a00f177b86f9"
GDAL_URL="https://github.com/OSGeo/gdal/releases/download/v3.10.3/gdal-3.10.3.tar.gz"
GDAL_SHA256="e4bf7f104acbcb3e2d16c97fd1af2b92b28d0ba59d17d976e3ef08b794f4153b"
PROJ_URL="https://download.osgeo.org/proj/proj-9.3.0.tar.gz"
PROJ_SHA256="91a3695a004ea28db0448a34460bed4cc3b130e5c7d74339ec999efdab0e547d"
PYPROJ_URL="https://files.pythonhosted.org/packages/source/p/pyproj/pyproj-3.6.1.tar.gz"
PYPROJ_SHA256="44aa7c704c2b7d8fb3d483bbf75af6cb2350d30a63b144279a09b75fead501bf"
SQLITE_URL="https://www.sqlite.org/2026/sqlite-autoconf-3550000.tar.gz"
SQLITE_SHA256="1d9c4569215c99f8e8e1c4a8aa405a89105de45bb1ce010a6bfba9dfa74049e8"

check_sha256() {
  local file="$1" expected="$2" actual
  actual=$(sha256sum "$file" | cut -d' ' -f1)
  if [[ "$actual" != "$expected" ]]; then
    echo "$(basename "$file"): SHA-256 is $actual, expected $expected" >&2
    exit 1
  fi
}

echo "== 1. portable-math static archive and preload shim (libm 0.2.16)"
cargo +1.98.1 build --quiet --release --locked \
  --manifest-path "$GEN/portable-math/Cargo.toml" \
  --target-dir "$WORK_DIR/portable-math-static"
cargo +1.98.1 build --quiet --release --locked --features preload \
  --manifest-path "$GEN/portable-math/Cargo.toml" \
  --target-dir "$WORK_DIR/portable-math-preload"
PORTABLE_LIBM="$WORK_DIR/portable-math-static/release/libgeometry_oracle_math.a"
PORTABLE_SHIM="$WORK_DIR/portable-math-preload/release/libgeometry_oracle_math.so"
PORTABLE_MATH_H="$GEN/portable-math/math.h"

echo "== 2. ordinary Python venv and verified input datasets"
ORD_VENV="$WORK_DIR/venv-ordinary"
if [[ ! -x "$ORD_VENV/bin/python" ]]; then
  "$UV" venv --quiet -p 3.12 "$ORD_VENV"
  "$UV" pip install --quiet --python "$ORD_VENV/bin/python" -r "$ROW/requirements-ordinary.txt"
fi
ORD_PY="$ORD_VENV/bin/python"

"$ORD_PY" -I "$ROW/fetch_data.py" --config "$ROW/config.json" --data-dir "$DATA_DIR"

OBS_RNX="$DATA_DIR/WTZR00DEU_R_20201770000_01D_30S_MO.rnx"
NAV_RNX="$ROOT/crates/sidereon-core/tests/fixtures/nav/ESBC00DNK_R_20201770000_01D_MN.rnx"
DTED_DIR="$DATA_DIR/dted"
DTED_TILE="$DTED_DIR/n49_e012_1arc_v3.dt2"
IONEX_FILE="$DATA_DIR/CODG1770.20I"
TLE_FILE="$DATA_DIR/celestrak-stations-20200702.tle"
SPP_MODE="$("$ORD_PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["chain1"]["spp_mode"])' "$ROW/config.json")"
SPP_ELMIN_HEX="$("$ORD_PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["chain1"]["spp_elevation_mask_deg_bits"])' "$ROW/config.json")"

echo "== 3. RTKLIB demo5 (pinned and ordinary builds)"
RTK_DIR="$WORK_DIR/rtklib"
if [[ "$(git -C "$RTK_DIR" rev-parse HEAD 2>/dev/null || true)" != "$RTKLIB_COMMIT" ]]; then
  rm -rf "$RTK_DIR"
  if [[ -n "${RTKLIB_REPO:-}" && -d "$RTKLIB_REPO" ]]; then
    git clone --quiet --local "$RTKLIB_REPO" "$RTK_DIR"
    git -C "$RTK_DIR" checkout --quiet --detach "$RTKLIB_COMMIT"
  else
    git init --quiet "$RTK_DIR"
    git -C "$RTK_DIR" fetch --quiet --depth 1 "$RTKLIB_URL" "$RTKLIB_COMMIT"
    git -C "$RTK_DIR" checkout --quiet --detach FETCH_HEAD
  fi
fi
[[ "$(git -C "$RTK_DIR" rev-parse HEAD)" == "$RTKLIB_COMMIT" ]]
[[ -z "$(git -C "$RTK_DIR" status --porcelain --untracked-files=all -- src)" ]]
RTK_SRC="$RTK_DIR/src"

build_rtklib_variant() {
  local variant="$1"
  local obj_dir="$WORK_DIR/rtklib-obj-$variant"
  local archive="$WORK_DIR/librtklib-$variant.a"
  local stamp="$WORK_DIR/librtklib-$variant.flags"
  local -a cflags libs
  if [[ "$variant" == pinned ]]; then
    cflags=("${RTKLIB_PINNED_CFLAGS[@]}" "${RTKLIB_DEFINES[@]}" -include "$PORTABLE_MATH_H")
    libs=("$archive" "$PORTABLE_LIBM")
  else
    cflags=("${RTKLIB_ORDINARY_CFLAGS[@]}" "${RTKLIB_DEFINES[@]}")
    libs=("$archive")
  fi
  local want_stamp="${cflags[*]}"
  if [[ ! -f "$archive" || "$(cat "$stamp" 2>/dev/null || true)" != "$want_stamp" ]]; then
    rm -rf "$obj_dir" "$archive"
    mkdir -p "$obj_dir"
    for unit in "${RTKLIB_UNITS[@]}"; do
      cc "${cflags[@]}" -w -I"$RTK_SRC" -c "$RTK_SRC/$unit.c" -o "$obj_dir/$unit.o"
    done
    ar rcs "$archive" "$obj_dir"/*.o
    printf '%s\n' "$want_stamp" > "$stamp"
  fi
  # ref_step1_rtklib_spp includes unmodified pntpos.c directly to capture chi-square.
  cc "${cflags[@]}" -w -I"$RTK_SRC" \
    "$ROW/ref_step1_rtklib_spp.c" "${libs[@]}" -lm \
    -o "$WORK_DIR/bin/ref_step1_rtklib_spp-$variant"
  cc "${cflags[@]}" -w -I"$RTK_SRC" \
    "$ROW/ref_step5_rtklib_media.c" "$RTK_SRC/pntpos.c" "${libs[@]}" -lm \
    -o "$WORK_DIR/bin/ref_step5_rtklib_media-$variant"
}

build_rtklib_variant pinned
build_rtklib_variant ordinary

write_rtklib_build_json() {
  local variant first=1 cc_ver
  cc_ver="$(cc --version | sed -n '1p')"
  printf '{"commit":"%s","url":"%s","compiler":"%s","builds":{' \
    "$RTKLIB_COMMIT" "$RTKLIB_URL" "$cc_ver"
  for variant in pinned ordinary; do
    local -a mode full
    if [[ "$variant" == pinned ]]; then
      mode=("${RTKLIB_PINNED_CFLAGS[@]}")
      full=("${RTKLIB_PINNED_CFLAGS[@]}" "${RTKLIB_DEFINES[@]}" -include crates/sidereon-core/fixtures-generators/portable-math/math.h)
    else
      mode=("${RTKLIB_ORDINARY_CFLAGS[@]}")
      full=("${RTKLIB_ORDINARY_CFLAGS[@]}" "${RTKLIB_DEFINES[@]}")
    fi
    local contract=separate asm
    asm="$(printf 'double f(double a, double b, double c) { return a * b + c; }\n' |
      cc -x c "${mode[@]}" -S -o - -)"
    if grep -q -F -e fmadd -e fma <<<"$asm"; then
      contract=fused
    fi
    [[ "$first" == 1 ]] || printf ','
    first=0
    local libm_desc
    if [[ "$variant" == pinned ]]; then
      libm_desc="portable libm: Rust libm crate 0.2.16"
    else
      libm_desc="platform libm: $(ldd --version 2>&1 | sed -n '1p')"
    fi
    printf '"%s":{"cflags":"%s","multiply_add":"%s","libm":"%s"}' \
      "$variant" "${full[*]}" "$contract" "$libm_desc"
  done
  printf '}}\n'
}
write_rtklib_build_json > "$WORK_DIR/rtklib-build.json"

echo "== 4. pinned PROJ 9.3.0 / pyproj 3.6.1"
build_pinned_proj_isolated() {
  mkdir -p "$WORK_DIR/tarballs" "$1"
  local build
  build="$(cd "$1" && pwd)"
  local proj_tgz="${PROJ_TARBALL:-$WORK_DIR/tarballs/proj-9.3.0.tar.gz}"
  local pyproj_tgz="${PYPROJ_TARBALL:-$WORK_DIR/tarballs/pyproj-3.6.1.tar.gz}"
  local sqlite_tgz="${SQLITE_TARBALL:-$WORK_DIR/tarballs/sqlite-autoconf-3550000.tar.gz}"
  [[ -f "$proj_tgz" ]] || curl -fsSL -o "$proj_tgz" "$PROJ_URL"
  [[ -f "$pyproj_tgz" ]] || curl -fsSL -o "$pyproj_tgz" "$PYPROJ_URL"
  [[ -f "$sqlite_tgz" ]] || curl -fsSL -o "$sqlite_tgz" "$SQLITE_URL"
  check_sha256 "$proj_tgz" "$PROJ_SHA256"
  check_sha256 "$pyproj_tgz" "$PYPROJ_SHA256"
  check_sha256 "$sqlite_tgz" "$SQLITE_SHA256"

  local proj_flags=(-ffp-contract=off -fno-fast-math -frecord-gcc-switches)
  local proj_cflags="${proj_flags[*]} -ffile-prefix-map=$build=."
  local sqlite="$build/sqlite"
  local prefix="$build/stage/usr/local"
  local venv="$build/venv"
  local reqs="$GEN/requirements-geodetic-proj.txt"

  if [[ ! -e "$sqlite/libsqlite3.a" ]]; then
    rm -rf "$sqlite"
    mkdir -p "$sqlite"
    tar -xzf "$sqlite_tgz" -C "$sqlite" --strip-components=1
    (
      cd "$sqlite"
      cc -O2 $proj_cflags -fPIC -c sqlite3.c -o sqlite3.o
      ar rcsD libsqlite3.a sqlite3.o
      cc -O2 $proj_cflags shell.c sqlite3.o -o sqlite3 -lm
    )
  fi

  if [[ ! -e "$prefix/lib/libproj.so" ]]; then
    [[ -d "$build/proj-9.3.0" ]] || tar -xzf "$proj_tgz" -C "$build"
    cmake -S "$build/proj-9.3.0" -B "$build/proj-build" \
      -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/usr/local -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_SKIP_RPATH=ON \
      -DCMAKE_C_FLAGS="$proj_cflags" -DCMAKE_CXX_FLAGS="$proj_cflags" \
      -DBUILD_TESTING=OFF -DBUILD_APPS=OFF \
      -DENABLE_TIFF=OFF -DENABLE_CURL=OFF \
      -DSQLITE3_INCLUDE_DIR="$sqlite" -DSQLITE3_LIBRARY="$sqlite/libsqlite3.a" \
      -DEXE_SQLITE3="$sqlite/sqlite3" >/dev/null
    cmake --build "$build/proj-build" -j "$JOBS" >/dev/null
    DESTDIR="$build/stage" cmake --install "$build/proj-build" >/dev/null
  fi

  [[ -x "$venv/bin/python" ]] || /usr/bin/python3 -m venv "$venv"
  if ! "$venv/bin/python" -m pip show --quiet pyproj 2>/dev/null; then
    mkdir -p "$build/sdist"
    cp "$pyproj_tgz" "$build/sdist/"
    grep -v -e '^#' -e '^pyproj==' "$reqs" > "$build/build-requirements.txt"
    "$venv/bin/python" -m pip install --quiet --no-deps --only-binary :all: \
      -r "$build/build-requirements.txt"
    PROJ_DIR="$prefix" PROJ_VERSION=9.3.0 CFLAGS="${proj_flags[*]}" \
      "$venv/bin/python" -m pip install --quiet --no-deps --no-build-isolation \
      --no-cache-dir --no-index --find-links "$build/sdist" \
      "$(grep '^pyproj==' "$reqs")"
  fi
}

if [[ -n "${PROJ_BUILD_DIR:-}" && -x "$PROJ_BUILD_DIR/venv/bin/python" ]]; then
  PROJ_BUILD="$PROJ_BUILD_DIR"
elif [[ -n "${PROJ_BUILD_DIR:-}" && -x "$PROJ_BUILD_DIR/build-a/venv/bin/python" ]]; then
  PROJ_BUILD="$PROJ_BUILD_DIR/build-a"
else
  PROJ_BUILD="$WORK_DIR/proj-build"
  if [[ ! -x "$PROJ_BUILD/venv/bin/python" || ! -f "$PROJ_BUILD/stage/usr/local/lib/libproj.so" ]]; then
    build_pinned_proj_isolated "$PROJ_BUILD"
  fi
fi
PROJ_STAGE="$PROJ_BUILD/stage/usr/local"
PROJ_PY="$PROJ_BUILD/venv/bin/python"
[[ -f "$PROJ_STAGE/lib/libproj.so" ]]

echo "== 5. pinned GDAL 3.10.3 (DTED driver, -ffp-contract=off -fno-fast-math)"
if [[ -n "${GDAL_BUILD_DIR:-}" && -f "$GDAL_BUILD_DIR/libgdal.so" ]]; then
  GDAL_BUILD="$GDAL_BUILD_DIR"
  GDAL_SRC="${GDAL_SRC_DIR:-$WORK_DIR/gdal-3.10.3}"
else
  GDAL_BUILD="$WORK_DIR/gdal-3.10.3-build"
  GDAL_SRC="$WORK_DIR/gdal-3.10.3"
  if [[ ! -f "$GDAL_BUILD/libgdal.so" ]]; then
    mkdir -p "$WORK_DIR/tarballs"
    gdal_tgz="${GDAL_TARBALL:-$WORK_DIR/tarballs/gdal-3.10.3.tar.gz}"
    if [[ ! -f "$gdal_tgz" ]]; then
      curl -fsSL -o "$gdal_tgz" "$GDAL_URL"
    fi
    check_sha256 "$gdal_tgz" "$GDAL_SHA256"
    [[ -d "$GDAL_SRC" ]] || tar -xzf "$gdal_tgz" -C "$WORK_DIR"
    gdal_flags="-ffp-contract=off -fno-fast-math -frecord-gcc-switches"
    cmake -S "$GDAL_SRC" -B "$GDAL_BUILD" -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_FLAGS="$gdal_flags" -DCMAKE_CXX_FLAGS="$gdal_flags" \
      -DPROJ_INCLUDE_DIR="$PROJ_STAGE/include" -DPROJ_LIBRARY="$PROJ_STAGE/lib/libproj.so" \
      -DGDAL_USE_EXTERNAL_LIBS=OFF -DGDAL_BUILD_OPTIONAL_DRIVERS=OFF \
      -DOGR_BUILD_OPTIONAL_DRIVERS=OFF -DGDAL_ENABLE_DRIVER_DTED=ON \
      -DBUILD_PYTHON_BINDINGS=OFF -DBUILD_TESTING=OFF >/dev/null
    cmake --build "$GDAL_BUILD" --target GDAL --parallel "$JOBS" >/dev/null
  fi
fi
LIBGDAL_REAL="$(readlink -f "$GDAL_BUILD/libgdal.so")"
cc -std=c11 -O2 -ffp-contract=off -fno-fast-math -frecord-gcc-switches \
  -I"$GDAL_SRC/gcore" -I"$GDAL_BUILD/gcore" -I"$GDAL_SRC/port" -I"$GDAL_BUILD/port" -I"$GDAL_SRC/ogr" \
  "$ROW/ref_step3_gdal_dted.c" \
  -L"$GDAL_BUILD" -Wl,-rpath,"$GDAL_BUILD" -L"$PROJ_STAGE/lib" -Wl,-rpath,"$PROJ_STAGE/lib" \
  -lgdal -ldl -o "$WORK_DIR/bin/ref_step3_gdal_dted"

echo "== 6. pinned NumPy 2.5.5 (FlexiBLAS NETLIB) + Skyfield 1.54 + python-sgp4 2.22"
if [[ -n "${PINNED_NUMPY_VENV:-}" && -x "$PINNED_NUMPY_VENV/bin/python" ]]; then
  SKYFIELD_PY="$PINNED_NUMPY_VENV/bin/python"
else
  SKYFIELD_VENV="$WORK_DIR/pinned-numpy-venv"
  if [[ ! -x "$SKYFIELD_VENV/bin/python" ]]; then
    if ! pkg-config --exists flexiblas; then
      fb_root="$WORK_DIR/flexiblas-devel"
      mkdir -p "$fb_root"
      dnf download --quiet --destdir "$fb_root" flexiblas-devel
      (cd "$fb_root" && rpm2cpio ./flexiblas-devel-*.rpm | cpio -idm --quiet)
      sed -i -e "s|^prefix=.*|prefix=$fb_root/usr|" -e "s|^libdir=/usr|libdir=$fb_root/usr|" \
        -e "s|^includedir=/usr|includedir=$fb_root/usr|" -e "s| -L/usr| -L$fb_root/usr|" \
        -e "s| -I/usr| -I$fb_root/usr|" "$fb_root/usr/lib64/pkgconfig/flexiblas.pc"
      ln -sf /usr/lib64/libflexiblas.so.3 "$fb_root/usr/lib64/libflexiblas.so"
      export PKG_CONFIG_PATH="$fb_root/usr/lib64/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
    fi
    /usr/bin/python3 -m venv "$SKYFIELD_VENV"
    CFLAGS=-ffp-contract=off CXXFLAGS=-ffp-contract=off \
      "$SKYFIELD_VENV/bin/pip" install --quiet --no-cache-dir --no-binary numpy numpy==2.5.5 \
      -Csetup-args=-Dcpu-baseline=none -Csetup-args=-Dcpu-dispatch=none \
      -Csetup-args=-Dblas=flexiblas -Csetup-args=-Dlapack=flexiblas
    "$SKYFIELD_VENV/bin/pip" install --quiet --no-cache-dir --no-deps -r "$ROW/requirements-pinned-skyfield.txt"
  fi
  SKYFIELD_PY="$SKYFIELD_VENV/bin/python"
fi

PINNED_SGP4_SITE="$WORK_DIR/pinned-sgp4"
EXT_SUFFIX="$("$SKYFIELD_PY" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
if [[ ! -f "$PINNED_SGP4_SITE/sgp4/vallado_cpp$EXT_SUFFIX" ]]; then
  mkdir -p "$WORK_DIR/tarballs"
  sgp4_tgz="${SGP4_TARBALL:-$WORK_DIR/tarballs/sgp4-2.22.tar.gz}"
  if [[ ! -f "$sgp4_tgz" ]]; then
    curl -fsSL -o "$sgp4_tgz" "$SGP4_URL"
  fi
  check_sha256 "$sgp4_tgz" "$SGP4_SHA256"
  sgp4_tmp="$(mktemp -d)"
  tar -xzf "$sgp4_tgz" -C "$sgp4_tmp"
  rm -rf "$PINNED_SGP4_SITE"
  mkdir -p "$PINNED_SGP4_SITE"
  cp -R "$sgp4_tmp/sgp4-2.22/sgp4" "$PINNED_SGP4_SITE/"
  py_inc="$("$SKYFIELD_PY" -c 'import sysconfig; print(sysconfig.get_path("include"))')"
  "${CXX:-c++}" -O2 -ffp-contract=off -fno-fast-math -shared -fPIC \
    -I"$py_inc" -include "$PORTABLE_MATH_H" \
    "$sgp4_tmp/sgp4-2.22/extension/SGP4.cpp" "$sgp4_tmp/sgp4-2.22/extension/wrapper.cpp" \
    "$PORTABLE_SHIM" -o "$PINNED_SGP4_SITE/sgp4/vallado_cpp$EXT_SUFFIX"
  rm -rf "$sgp4_tmp"
fi

echo "== 7. Orekit 13.1.10 / Hipparchus 4.0.3 Java driver"
if [[ -z "${OREKIT_CP:-}" ]]; then
  OREKIT_JARS="$WORK_DIR/orekit-jars"
  mkdir -p "$OREKIT_JARS"
  mvn_base="https://repo1.maven.org/maven2"
  while read -r expected_sha coord; do
    [[ -n "$expected_sha" ]] || continue
    jar="$OREKIT_JARS/$(basename "$coord")"
    [[ -f "$jar" ]] || curl -fsSL -o "$jar" "$mvn_base/$coord"
    check_sha256 "$jar" "$expected_sha"
  done <<'EOF'
fa1bce7ce87ee53764597b139cd7f4cef0e6be851fd0e81878b4432853832f53 org/orekit/orekit/13.1.10/orekit-13.1.10.jar
5af54dc3c21b8d85e1264157ee91d93fa67e68c825cfb38834dc2bbb9b0f6583 org/hipparchus/hipparchus-core/4.0.3/hipparchus-core-4.0.3.jar
19594d5106ec6a46951e859e2924bfcade02a834c06c56bd3d2130a74f0fbb7e org/hipparchus/hipparchus-geometry/4.0.3/hipparchus-geometry-4.0.3.jar
75f0f0b3fdcd99d13e9c394b7ae809cce5a9c22f1c14b1b90a5109ed951467fe org/hipparchus/hipparchus-ode/4.0.3/hipparchus-ode-4.0.3.jar
4bc0dbb5c6d5fefda5db9d92141c6cbb807174a1d491a85df46bcc57a67b8992 org/hipparchus/hipparchus-optim/4.0.3/hipparchus-optim-4.0.3.jar
8b066e3060dc119efcce241fb0720a3b9e59c026d0f5fe9e70abfd5e22d3817b org/hipparchus/hipparchus-stat/4.0.3/hipparchus-stat-4.0.3.jar
279eece43411f372bd8340355cb89101def0bf9b1b6824231b76181d1ec63a81 org/hipparchus/hipparchus-filtering/4.0.3/hipparchus-filtering-4.0.3.jar
3712c3b4f43d9c12bf7b7aad187764f4b3c09cc962504899d8951eb310b1e4be org/hipparchus/hipparchus-fitting/4.0.3/hipparchus-fitting-4.0.3.jar
EOF
  OREKIT_CP="$OREKIT_JARS/*"
fi
"$JAVAC_BIN" -cp "$OREKIT_CP" -d "$WORK_DIR/classes" "$ROW/RefStep3OrekitPc.java"

echo "== 8. Sidereon Rust release binaries (--locked)"
HARNESS_TARGET="$WORK_DIR/rust-target"
cargo +1.98.1 build --quiet --release --locked \
  --manifest-path "$ROW/rust/Cargo.toml" \
  --target-dir "$HARNESS_TARGET" \
  --bins
RUST_BIN_DIR="$HARNESS_TARGET/release"

# Helper functions for running complete reference chains without leakage.
run_pinned_chain1() {
  local out_dir="$1"
  mkdir -p "$out_dir"
  "$ORD_PY" -I "$ROW/ref_step1_spp.py" \
    --obs "$OBS_RNX" --nav "$NAV_RNX" --config "$ROW/config.json" \
    --spp-bin "$WORK_DIR/bin/ref_step1_rtklib_spp-pinned" \
    --out "$out_dir/step1_spp.json" --mode pinned

  rm -f "$out_dir/counts_proj" "$out_dir/counts_gdal" "$out_dir/counts_sky"
  LD_PRELOAD="$PORTABLE_SHIM" \
    PORTABLE_MATH_COUNTS_FILE="$out_dir/counts_proj" \
    LD_LIBRARY_PATH="$PROJ_STAGE/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    PROJ_DATA="$PROJ_STAGE/share/proj" PROJ_NETWORK=OFF \
    "$PROJ_PY" -I "$ROW/ref_step2_proj.py" \
    --input "$out_dir/step1_spp.json" --out "$out_dir/step2_geodetic.json" --mode pinned

  LD_PRELOAD="$PORTABLE_SHIM" \
    PORTABLE_MATH_COUNTS_FILE="$out_dir/counts_gdal" \
    LD_LIBRARY_PATH="$GDAL_BUILD:$PROJ_STAGE/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    "$ORD_PY" -I "$ROW/ref_step3_terrain.py" \
    --input "$out_dir/step2_geodetic.json" --tile "$DTED_TILE" \
    --out "$out_dir/step3_terrain.json" --mode pinned \
    --gdal-bin "$WORK_DIR/bin/ref_step3_gdal_dted" --libgdal "$LIBGDAL_REAL"

  LD_PRELOAD="$PORTABLE_SHIM" \
    PORTABLE_MATH_LIBRARY="$PORTABLE_SHIM" \
    PORTABLE_MATH_COUNTS_FILE="$out_dir/counts_sky" \
    FLEXIBLAS=netlib PYTHONPATH="$PINNED_SGP4_SITE" \
    "$SKYFIELD_PY" "$ROW/ref_step4_skyfield_passes.py" \
    --step2 "$out_dir/step2_geodetic.json" --tle "$TLE_FILE" \
    --config "$ROW/config.json" --out "$out_dir/step4_passes.json" --mode pinned

  "$ORD_PY" -I "$ROW/ref_step5_media.py" \
    --step2 "$out_dir/step2_geodetic.json" --step4 "$out_dir/step4_passes.json" \
    --ionex "$IONEX_FILE" --config "$ROW/config.json" \
    --media-bin "$WORK_DIR/bin/ref_step5_rtklib_media-pinned" \
    --out "$out_dir/step5_media.json" --mode pinned
}

run_pinned_chain2() {
  local out_dir="$1"
  mkdir -p "$out_dir"
  rm -f "$out_dir/counts_c2"
  LD_PRELOAD="$PORTABLE_SHIM" \
    PORTABLE_MATH_LIBRARY="$PORTABLE_SHIM" \
    PORTABLE_MATH_COUNTS_FILE="$out_dir/counts_c2" \
    FLEXIBLAS=netlib PYTHONPATH="$PINNED_SGP4_SITE" \
    "$SKYFIELD_PY" "$ROW/ref_chain2_sgp4_tca.py" \
    --tle "$TLE_FILE" --config "$ROW/config.json" \
    --step1-out "$out_dir/chain2_step1_states.json" \
    --step2-out "$out_dir/chain2_step2_tca.json" \
    --mode pinned

  "$ORD_PY" -I "$ROW/ref_chain2_step3_orekit.py" \
    --step2 "$out_dir/chain2_step2_tca.json" --config "$ROW/config.json" \
    --out "$out_dir/chain2_step3_pc.json" --mode pinned \
    --java "$JAVA_BIN" --classes "$WORK_DIR/classes" --orekit-cp "$OREKIT_CP"
}

run_ordinary_chain1() {
  local out_dir="$1"
  mkdir -p "$out_dir"
  "$ORD_PY" -I "$ROW/ref_step1_spp.py" \
    --obs "$OBS_RNX" --nav "$NAV_RNX" --config "$ROW/config.json" \
    --spp-bin "$WORK_DIR/bin/ref_step1_rtklib_spp-ordinary" \
    --out "$out_dir/step1_spp.json" --mode ordinary

  "$ORD_PY" -I "$ROW/ref_step2_proj.py" \
    --input "$out_dir/step1_spp.json" --out "$out_dir/step2_geodetic.json" --mode ordinary

  "$ORD_PY" -I "$ROW/ref_step3_terrain.py" \
    --input "$out_dir/step2_geodetic.json" --tile "$DTED_TILE" \
    --out "$out_dir/step3_terrain.json" --mode ordinary

  "$ORD_PY" -I "$ROW/ref_step4_skyfield_passes.py" \
    --step2 "$out_dir/step2_geodetic.json" --tle "$TLE_FILE" \
    --config "$ROW/config.json" --out "$out_dir/step4_passes.json" --mode ordinary

  "$ORD_PY" -I "$ROW/ref_step5_media.py" \
    --step2 "$out_dir/step2_geodetic.json" --step4 "$out_dir/step4_passes.json" \
    --ionex "$IONEX_FILE" --config "$ROW/config.json" \
    --media-bin "$WORK_DIR/bin/ref_step5_rtklib_media-ordinary" \
    --out "$out_dir/step5_media.json" --mode ordinary
}

run_ordinary_chain2() {
  local out_dir="$1"
  mkdir -p "$out_dir"
  "$ORD_PY" -I "$ROW/ref_chain2_sgp4_tca.py" \
    --tle "$TLE_FILE" --config "$ROW/config.json" \
    --step1-out "$out_dir/chain2_step1_states.json" \
    --step2-out "$out_dir/chain2_step2_tca.json" \
    --mode ordinary

  "$ORD_PY" -I "$ROW/ref_chain2_step3_orekit.py" \
    --step2 "$out_dir/chain2_step2_tca.json" --config "$ROW/config.json" \
    --out "$out_dir/chain2_step3_pc.json" --mode ordinary \
    --java "$JAVA_BIN" --classes "$WORK_DIR/classes" --orekit-cp "$OREKIT_CP"
}

echo "== 9. pinned reference chains (run 1)"
run_pinned_chain1 "$WORK_DIR/pinned-ref-c1"
run_pinned_chain2 "$WORK_DIR/pinned-ref-c2"

echo "== 10. Sidereon Rust chains (run 1 + defaults/wrapper)"
"$RUST_BIN_DIR/sidereon_station_passes" \
  --config "$ROW/config.json" \
  --obs "$OBS_RNX" --nav "$NAV_RNX" --dted-dir "$DTED_DIR" \
  --tle "$TLE_FILE" --ionex "$IONEX_FILE" \
  --out "$WORK_DIR/sid-c1.json" \
  --defaults-out "$WORK_DIR/sid-c1-defaults.json"

"$RUST_BIN_DIR/sidereon_close_approach" \
  --config "$ROW/config.json" --tle "$TLE_FILE" \
  --out "$WORK_DIR/sid-c2.json" \
  --wrapper-out "$WORK_DIR/sid-c2-wrapper.json"

echo "== 11. fresh-process repeatability runs (run 2)"
run_pinned_chain1 "$WORK_DIR/pinned-ref-c1-repeat"
run_pinned_chain2 "$WORK_DIR/pinned-ref-c2-repeat"
"$RUST_BIN_DIR/sidereon_station_passes" \
  --config "$ROW/config.json" \
  --obs "$OBS_RNX" --nav "$NAV_RNX" --dted-dir "$DTED_DIR" \
  --tle "$TLE_FILE" --ionex "$IONEX_FILE" \
  --out "$WORK_DIR/sid-c1-repeat.json"
"$RUST_BIN_DIR/sidereon_close_approach" \
  --config "$ROW/config.json" --tle "$TLE_FILE" \
  --out "$WORK_DIR/sid-c2-repeat.json"

echo "== 12. ordinary-install reference chains"
run_ordinary_chain1 "$WORK_DIR/ordinary-ref-c1"
run_ordinary_chain2 "$WORK_DIR/ordinary-ref-c2"

echo "== 13. isolated step attribution runs"
ISO="$WORK_DIR/attribution"
mkdir -p "$ISO"
rm -f "$ISO/counts_sky_us"
LD_PRELOAD="$PORTABLE_SHIM" \
  PORTABLE_MATH_LIBRARY="$PORTABLE_SHIM" \
  PORTABLE_MATH_COUNTS_FILE="$ISO/counts_sky_us" \
  FLEXIBLAS=netlib PYTHONPATH="$PINNED_SGP4_SITE" \
  "$SKYFIELD_PY" "$ROW/ref_step4_skyfield_passes.py" \
  --step2 "$WORK_DIR/pinned-ref-c1/step2_geodetic.json" --tle "$TLE_FILE" \
  --config "$ROW/config.json" --out "$ISO/ref_step4_whole_us.json" \
  --mode pinned --whole-us-events

"$ORD_PY" -I "$ROW/ref_step5_media.py" \
  --step2 "$WORK_DIR/pinned-ref-c1/step2_geodetic.json" \
  --step4 "$ISO/ref_step4_whole_us.json" \
  --ionex "$IONEX_FILE" --config "$ROW/config.json" \
  --media-bin "$WORK_DIR/bin/ref_step5_rtklib_media-pinned" \
  --out "$ISO/ref_step5_whole_us_gtime.json" --mode pinned --use-gtime-us

"$RUST_BIN_DIR/sidereon_station_passes" \
  --config "$ROW/config.json" --ionex "$IONEX_FILE" \
  --isolated-step 5_exact_utc \
  --ref-station "$WORK_DIR/pinned-ref-c1/step2_geodetic.json" \
  --ref-input "$WORK_DIR/pinned-ref-c1/step4_passes.json" \
  --out "$ISO/sid_iso_step5_exact_utc.json"

"$RUST_BIN_DIR/sidereon_station_passes" \
  --config "$ROW/config.json" --ionex "$IONEX_FILE" \
  --isolated-step 5 \
  --ref-station "$WORK_DIR/pinned-ref-c1/step2_geodetic.json" \
  --ref-input "$ISO/ref_step4_whole_us.json" \
  --out "$ISO/sid_iso_step5_whole_us.json"

"$RUST_BIN_DIR/sidereon_station_passes" \
  --config "$ROW/config.json" --isolated-step 2 \
  --ref-input "$WORK_DIR/ordinary-ref-c1/step1_spp.json" \
  --out "$ISO/sid_iso_ord_step2.json"

"$RUST_BIN_DIR/sidereon_station_passes" \
  --config "$ROW/config.json" --dted-dir "$DTED_DIR" --isolated-step 3 \
  --ref-input "$WORK_DIR/ordinary-ref-c1/step2_geodetic.json" \
  --out "$ISO/sid_iso_ord_step3.json"

"$RUST_BIN_DIR/sidereon_station_passes" \
  --config "$ROW/config.json" --tle "$TLE_FILE" --isolated-step 4 \
  --ref-input "$WORK_DIR/ordinary-ref-c1/step2_geodetic.json" \
  --out "$ISO/sid_iso_ord_step4.json"

"$RUST_BIN_DIR/sidereon_station_passes" \
  --config "$ROW/config.json" --ionex "$IONEX_FILE" --isolated-step 5_exact_utc \
  --ref-station "$WORK_DIR/ordinary-ref-c1/step2_geodetic.json" \
  --ref-input "$WORK_DIR/ordinary-ref-c1/step4_passes.json" \
  --out "$ISO/sid_iso_ord_step5.json"

"$RUST_BIN_DIR/sidereon_close_approach" \
  --config "$ROW/config.json" --isolated-step 3 \
  --ref-input "$WORK_DIR/ordinary-ref-c2/chain2_step2_tca.json" \
  --out "$ISO/sid_iso_ord_c2_step3.json"

echo "== 14. unit tests, environment rejection tests, and 1-ULP sensitivity check"
WORK_DIR="$WORK_DIR" DATA_DIR="$DATA_DIR" RUST_BIN_DIR="$RUST_BIN_DIR" \
  ORDINARY_PY="$ORD_PY" OREKIT_CP="$OREKIT_CP" \
  PORTABLE_SHIM="$PORTABLE_SHIM" LIBGDAL_REAL="$LIBGDAL_REAL" \
  "$ORD_PY" -I -m unittest discover -s "$ROW" -p 'test_*.py' -v

rm -f "$WORK_DIR"/timing-*.json

if [[ "$DO_TIMINGS" == 1 ]]; then
  echo "== 15. timings on pinned core $CORE (max load $MAX_LOAD)"
  SID_VENV="$WORK_DIR/venv-sidereon"
  if [[ ! -x "$SID_VENV/bin/python" ]]; then
    "$UV" venv --quiet -p 3.12 "$SID_VENV"
    "$UV" pip install --quiet --python "$SID_VENV/bin/python" -r "$ROW/requirements-sidereon.txt"
  fi
  SID_PY="$SID_VENV/bin/python"
  PIN="taskset -c $CORE"
  LIMITS=(--max-load "$MAX_LOAD" --max-wait "$MAX_WAIT_S")
  refused=0
  timed() {
    [[ "$refused" == 0 ]] || return 0
    local status=0
    "$@" || status=$?
    if [[ "$status" == 3 ]]; then
      refused=1
    elif [[ "$status" != 0 ]]; then
      exit "$status"
    fi
  }

  # Chain 1 warm
  timed "$ORD_PY" -I "$ROW/bench.py" warm-rust "${LIMITS[@]}" \
    --rust-timings "$WORK_DIR/rust-c1-raw-timing.json" \
    --out "$WORK_DIR/timing-chain1-sidereon-rust-warm.json" \
    --command "$PIN $RUST_BIN_DIR/sidereon_station_passes --config $ROW/config.json --obs $OBS_RNX --nav $NAV_RNX --dted-dir $DTED_DIR --tle $TLE_FILE --ionex $IONEX_FILE --out $WORK_DIR/timed-c1.json --repeat $REPEAT --timings $WORK_DIR/rust-c1-raw-timing.json"

  timed $PIN "$SID_PY" -I "$ROW/bench.py" warm-sidereon-python "${LIMITS[@]}" \
    --chain chain1 --config "$ROW/config.json" \
    --obs "$OBS_RNX" --nav "$NAV_RNX" --dted-dir "$DTED_DIR" \
    --tle "$TLE_FILE" --ionex "$IONEX_FILE" --repeat "$REPEAT" \
    --out "$WORK_DIR/timing-chain1-sidereon-python-warm.json"

  timed $PIN "$ORD_PY" -I "$ROW/bench.py" warm-ref-chain1 "${LIMITS[@]}" \
    --config "$ROW/config.json" --obs "$OBS_RNX" --nav "$NAV_RNX" \
    --tile "$DTED_TILE" --tle "$TLE_FILE" --ionex "$IONEX_FILE" \
    --spp-bin "$WORK_DIR/bin/ref_step1_rtklib_spp-ordinary" \
    --media-bin "$WORK_DIR/bin/ref_step5_rtklib_media-ordinary" \
    --repeat "$REPEAT" --out "$WORK_DIR/timing-chain1-ordinary-ref-warm.json"

  # Chain 1 cold
  timed "$ORD_PY" -I "$ROW/bench.py" cold "${LIMITS[@]}" --runs "$RUNS" \
    --out "$WORK_DIR/timing-chain1-sidereon-rust-cold.json" \
    --command "$PIN $RUST_BIN_DIR/sidereon_station_passes --config $ROW/config.json --obs $OBS_RNX --nav $NAV_RNX --dted-dir $DTED_DIR --tle $TLE_FILE --ionex $IONEX_FILE --out $WORK_DIR/cold-c1.json"

  timed "$ORD_PY" -I "$ROW/bench.py" cold "${LIMITS[@]}" --runs "$RUNS" \
    --out "$WORK_DIR/timing-chain1-sidereon-python-cold.json" \
    --command "$PIN $SID_PY -I $ROW/sidereon_python_chains.py --chain chain1 --config $ROW/config.json --obs $OBS_RNX --nav $NAV_RNX --dted-dir $DTED_DIR --tle $TLE_FILE --ionex $IONEX_FILE --out $WORK_DIR/cold-py-c1.json"

  timed "$ORD_PY" -I "$ROW/bench.py" cold "${LIMITS[@]}" --runs "$RUNS" \
    --out "$WORK_DIR/timing-chain1-ordinary-ref-cold.json" \
    --command "$PIN $WORK_DIR/bin/ref_step1_rtklib_spp-ordinary $OBS_RNX $NAV_RNX $SPP_MODE $SPP_ELMIN_HEX $WORK_DIR/cold-ref-s1.json && $PIN $ORD_PY -I $ROW/ref_step2_proj.py --input $WORK_DIR/cold-ref-s1.json --out $WORK_DIR/cold-ref-s2.json --mode ordinary && $PIN $ORD_PY -I $ROW/ref_step3_terrain.py --input $WORK_DIR/cold-ref-s2.json --tile $DTED_TILE --out $WORK_DIR/cold-ref-s3.json --mode ordinary && $PIN $ORD_PY -I $ROW/ref_step4_skyfield_passes.py --step2 $WORK_DIR/cold-ref-s2.json --tle $TLE_FILE --config $ROW/config.json --out $WORK_DIR/cold-ref-s4.json --mode ordinary && $PIN $ORD_PY -I $ROW/ref_step5_media.py --step2 $WORK_DIR/cold-ref-s2.json --step4 $WORK_DIR/cold-ref-s4.json --ionex $IONEX_FILE --config $ROW/config.json --media-bin $WORK_DIR/bin/ref_step5_rtklib_media-ordinary --out $WORK_DIR/cold-ref-s5.json --mode ordinary"

  # Chain 2 warm
  timed "$ORD_PY" -I "$ROW/bench.py" warm-rust "${LIMITS[@]}" \
    --rust-timings "$WORK_DIR/rust-c2-raw-timing.json" \
    --out "$WORK_DIR/timing-chain2-sidereon-rust-warm.json" \
    --command "$PIN $RUST_BIN_DIR/sidereon_close_approach --config $ROW/config.json --tle $TLE_FILE --out $WORK_DIR/timed-c2.json --repeat $REPEAT --timings $WORK_DIR/rust-c2-raw-timing.json"

  timed $PIN "$SID_PY" -I "$ROW/bench.py" warm-sidereon-python "${LIMITS[@]}" \
    --chain chain2 --config "$ROW/config.json" --tle "$TLE_FILE" --repeat "$REPEAT" \
    --out "$WORK_DIR/timing-chain2-sidereon-python-warm.json"

  timed $PIN "$ORD_PY" -I "$ROW/bench.py" warm-ref-chain2 "${LIMITS[@]}" \
    --config "$ROW/config.json" --tle "$TLE_FILE" \
    --java "$JAVA_BIN" --classes "$WORK_DIR/classes" --orekit-cp "$OREKIT_CP" \
    --repeat "$REPEAT" --out "$WORK_DIR/timing-chain2-ordinary-ref-warm.json"

  # Chain 2 cold
  timed "$ORD_PY" -I "$ROW/bench.py" cold "${LIMITS[@]}" --runs "$RUNS" \
    --out "$WORK_DIR/timing-chain2-sidereon-rust-cold.json" \
    --command "$PIN $RUST_BIN_DIR/sidereon_close_approach --config $ROW/config.json --tle $TLE_FILE --out $WORK_DIR/cold-c2.json"

  timed "$ORD_PY" -I "$ROW/bench.py" cold "${LIMITS[@]}" --runs "$RUNS" \
    --out "$WORK_DIR/timing-chain2-sidereon-python-cold.json" \
    --command "$PIN $SID_PY -I $ROW/sidereon_python_chains.py --chain chain2 --config $ROW/config.json --tle $TLE_FILE --out $WORK_DIR/cold-py-c2.json"

  timed "$ORD_PY" -I "$ROW/bench.py" cold "${LIMITS[@]}" --runs "$RUNS" \
    --out "$WORK_DIR/timing-chain2-ordinary-ref-cold.json" \
    --command "$PIN $ORD_PY -I $ROW/ref_chain2_sgp4_tca.py --tle $TLE_FILE --config $ROW/config.json --step1-out $WORK_DIR/cold-c2-s1.json --step2-out $WORK_DIR/cold-c2-s2.json --mode ordinary && $PIN $ORD_PY -I $ROW/ref_chain2_step3_orekit.py --step2 $WORK_DIR/cold-c2-s2.json --config $ROW/config.json --out $WORK_DIR/cold-c2-s3.json --mode ordinary --java $JAVA_BIN --classes $WORK_DIR/classes --orekit-cp \"$OREKIT_CP\""
fi

echo "== 16. compare and write results.json"
SIDEREON_COMMIT="${SIDEREON_COMMIT:-$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || true)}" \
RUSTC_VERSION="$(rustc +1.98.1 --version)" \
CC_VERSION="$(cc --version | sed -n '1p')" \
JAVA_VERSION="$("$JAVA_BIN" -version 2>&1 | sed -n '1p')" \
  "$ORD_PY" -I "$ROW/compare.py" --work "$WORK_DIR" --config "$ROW/config.json" --out "$RESULTS"
echo "wrote $RESULTS"
