#!/usr/bin/env bash
# Regenerate tests/fixtures/hatch_smoothing_oracle.json: Orekit 13.1.10
# single-frequency Hatch smoothing of synthetic GPS arcs, with the
# ionosphere-free code and phase of each dual-frequency sample from RTKLIB
# demo5 `corr_meas`. See README.md.
#
# usage: RTKLIB_SRC=/path/to/RTKLIB/src OREKIT_CP='/path/to/jars/*' ./generate.sh
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd -P)
src=$(cd "${RTKLIB_SRC:?expected demo5 src}" && pwd -P)
pin=75a2e56275485b21a67bd35bc94bbeb8936e1a74
[[ "$src" == "$(git -C "$src/.." rev-parse --show-toplevel)/src" ]]
[[ "$(git -C "$src/.." rev-parse HEAD)" == "$pin" ]]
[[ -z "$(git -C "$src/.." status --porcelain --untracked-files=all -- src)" ]]
classpath=$(python3 "$here/../rtklib_measurement_oracle/classpath.py" \
    "${OREKIT_CP:?expected Orekit 13.1.10 and Hipparchus 4.0.3}")

build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
math="$here/../portable-math"
flags=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -w "-I$src"
       -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3
       -D_DARWIN_C_SOURCE -include "$math/math.h")
cargo +1.98.1 build --release --locked --manifest-path "$math/Cargo.toml" --target-dir "$build/math" >&2
cp "$src/ppp.c" "$build/ppp.c"
cat "$here/ppp.inc" >> "$build/ppp.c"
cc "${flags[@]}" -o "$build/ionosphere_free" "$here/ionosphere_free.c" "$build/ppp.c" \
    "$src"/{rtkcmn,trace,rinex,rtkpos,pntpos,preceph,ephemeris,solution,lambda,geoid,sbas,options,ppp_ar,rtcm,rtcm2,rtcm3,rtcm3e,ionex,tides,sofa}.c \
    "$build/math/release/libgeometry_oracle_math.a" -lm
javac -cp "$classpath" -d "$build" "$here/Hatch.java"

python3 "$here/arcs.py" rtklib | "$build/ionosphere_free" > "$build/rtklib.out"
python3 "$here/arcs.py" orekit "$build/rtklib.out" | java -cp "$build:$classpath" Hatch > "$build/orekit.json"
{
    printf '{"generator":"fixtures-generators/hatch_smoothing_oracle/generate.sh",\n'
    printf '"orekit":"13.1.10","hipparchus":"4.0.3","java":"%s",\n' "$(java -version 2>&1 | sed -n '1p' | sed 's/"//g')"
    printf '"rtklib":"%s","portable_libm":"0.2.16","cc":"%s",\n' "$pin" "$(cc --version | sed -n '1p')"
    printf '"flags":"-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -w -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3 -D_DARWIN_C_SOURCE -include portable-math/math.h; scalar matrix routines"}\n'
} > "$build/provenance.json"
fixture="$here/../../tests/fixtures/hatch_smoothing_oracle.json"
python3 "$here/arcs.py" assemble "$build/rtklib.out" "$build/orekit.json" "$build/provenance.json" > "$build/fixture.json"
mv -f "$build/fixture.json" "$fixture"
echo "wrote $fixture" >&2
