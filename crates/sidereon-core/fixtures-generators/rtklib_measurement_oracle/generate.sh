#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd -P)
src=$(cd "${RTKLIB_SRC:?expected demo5 src}" && pwd -P)
pin=75a2e56275485b21a67bd35bc94bbeb8936e1a74
[[ "$src" == "$(git -C "$src/.." rev-parse --show-toplevel)/src" ]]
[[ "$(git -C "$src/.." rev-parse HEAD)" == "$pin" ]]
[[ -z "$(git -C "$src/.." status --porcelain --untracked-files=all -- src)" ]]
OREKIT_CP=$(python3 "$here/classpath.py" "${OREKIT_CP:?expected Orekit 13.1.10 and Hipparchus 4.0.3}")

build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
math="$here/../portable-math"
flags=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -w "-I$src"
       -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3
       -D_DARWIN_C_SOURCE -include "$math/math.h")
cargo +1.98.1 build --release --locked --manifest-path "$math/Cargo.toml" --target-dir "$build/math" >&2
for unit in ppp rtkpos pntpos preceph ephemeris; do
    cp "$src/$unit.c" "$build/$unit.c"
    cat "$here/$unit.inc" >> "$build/$unit.c"
done
sed -i '/^static double mwmeas(/i static double measurement_narrow;' "$build/ppp.c"
sed -i '/^    return (obs->L\[0\]-obs->L\[1\])\*CLIGHT/,+1{
    s/^    return \(.*\)-$/    double wide = \1;\n    measurement_narrow =/
    s/\/\(.*\);$/\/\1;\n    return wide - measurement_narrow;/
}' "$build/ppp.c"
sed -i '/^static int resdop(/i static double measurement_rate;' "$build/pntpos.c"
sed -i 's/v\[nv\]=(-obs\[i\].D\[0\]\*CLIGHT\/freq-/v[nv]=((measurement_rate=-obs[i].D[0]*CLIGHT\/freq)-/' "$build/pntpos.c"
sed '/(float)(-(rr\[i\]+rrf\[j\])\*freq\/CLIGHT)/s/(float)(\(.*\));/(float)measurement_msm(sat, code[k], rr[i], rrf[j], freq, \1);\n                    measurement_msm_store(rtcm->obs.data[index].D[idx[k]]);/' \
    "$src/rtcm3.c" > "$build/rtcm3.c"
sed -i '/^#include "rtklib.h"/a extern double measurement_msm(int, int, double, double, double, double);\nextern void measurement_msm_store(float);' "$build/rtcm3.c"
cc "${flags[@]}" -o "$build/measurements" "$here/driver.c" "$build"/*.c \
    "$src"/{rtkcmn,trace,rinex,solution,lambda,geoid,sbas,options,ppp_ar,rtcm,rtcm2,rtcm3e,ionex,tides,sofa}.c \
    "$build/math/release/libgeometry_oracle_math.a" -lm
javac -cp "$OREKIT_CP" -d "$build" "$here/Carrier.java"
"$build/measurements" inputs | java -cp "$build:$OREKIT_CP" Carrier "$build/phases" > "$build/carrier.json"
fix="$here/../../tests/fixtures"
{
    printf '{"generator":"fixtures-generators/rtklib_measurement_oracle/generate.sh",\n'
    printf '"rtklib":"%s","portable_libm":"0.2.16","orekit":"13.1.10","hipparchus":"4.0.3",\n' "$pin"
    printf '"cc":"%s","flags":"-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -w -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3 -D_DARWIN_C_SOURCE -include portable-math/math.h; scalar matrix routines",\n' "$(cc --version | sed -n '1p')"
    printf '"measurements":'
    "$build/measurements" "$fix" < "$build/phases"
    printf ',"carrier":'
    cat "$build/carrier.json"
    printf '}\n'
} > "$build/measurements.json"
python3 "$here/precision.py" "$fix" < "$build/measurements.json"
