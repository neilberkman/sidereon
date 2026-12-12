#!/usr/bin/env bash
# BNC 2.13.7 from https://igs.bkg.bund.de/root_ftp/NTRIP/software/BNC/
# Usage: bash fixtures-generators/bnc_vtec_oracle/generate.sh bnc-2.13.7-sources.zip
# GCC 16.2.1, C++17, BNC's bundled newmat, portable libm 0.2.16.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
fix="$here/../../tests/fixtures/rtcm/families"
math="$here/../portable-math"
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
sha=da425b0788893694ae6f4f6d053d492738dbc04f78e195fa9925bf815c7d7c30
echo "$sha  $1" | sha256sum --check
unzip -q "$1" 'BNC_2.13.7/src/*' 'BNC_2.13.7/newmat/*' -d "$build"
cd "$build"
src="$build/BNC_2.13.7/src"
matrix="$src/../newmat"

# The codec uses QList for appending and indexing satellite offsets.
cat > QList <<'EOF'
#pragma once
#include <vector>
template<class T> struct QList : std::vector<T> {
    QList& operator<<(T x) { this->push_back(x); return *this; }
};
EOF
echo 'unsigned long CRC24(long, const unsigned char *);' > bncutils.h

# Isolate the original model, coordinate conversions and harmonic functions
# from the GUI. Record BNC's projection before it enters the slant sum.
sed -n '209,230p' "$src/satObs.h" > layers.inc
{
    sed -n '74,80p' "$src/pppModel.h"
    sed -n '78s/stec(/sampled(/p;79,89p' "$src/pppModel.h"
} > iono.inc
sed -n '383,416p;420,/^}/p;462,/^}/p;500,521p;1031,/^}/p' "$src/bncutils.cpp" > utils.inc
sed -n '528,541p' "$src/RTCM3/RTCM3coDecoder.cpp" |
    sed 's/_vTecMap\[_lastTime\]/model/' > decode.inc
sed -n '699,808p' "$src/pppModel.cpp" > model.inc
# Keep stec unchanged for bnc_stec. The second call exposes the inputs to
# the same sum and supports a station on the rotation axis.
sed -n '706,747p' "$src/pppModel.cpp" |
    sed -e 's/t_iono::stec(/t_iono::sampled(/' \
        -e 's/if (xyz2geoc(/if (station(/' \
        -e 's/stec += vtec \* \(sin(.*)\);/samples.push_back({_phiPP, _lambdaPP, _lonS, vtec, \1});\n    &/' >> model.inc
sed -n '597s/.* = /return /p' "$src/PPP/pppSatObs.cpp" > delay.inc

cargo +1.98.1 build --locked --release --manifest-path "$math/Cargo.toml" --target-dir math
flags=(-std=c++17 -O2 -ffp-contract=off -fno-fast-math -I. "-I$src" "-I$src/RTCM3" "-I$matrix")
for unit in "$src/RTCM3/clock_and_orbit"/clock_orbit{,_rtcm,_igs}.cpp "$src/bncconst.cpp" "$matrix"/*.cpp; do
    c++ "${flags[@]}" -w -include "$math/math.h" -c "$unit"
done
c++ "${flags[@]}" -include "$math/math.h" "$here/oracle.cpp" \
    ./*.o math/release/libgeometry_oracle_math.a -lm -o oracle
./oracle "$fix/bnc_encoded_ssr.rtcm3" > vtec.jsonl
cp vtec.jsonl "$fix/bnc_vtec.jsonl"
