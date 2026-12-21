#!/usr/bin/env bash
set -euo pipefail

: "${OREKIT_CP:?}"
: "${OREKIT_DATA:?}"
command -v gfortran >/dev/null || { printf '%s\n' 'gfortran is required' >&2; exit 127; }

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
build="$(mktemp -d)"
trap 'rm -rf "$build"' EXIT
mkdir -p "$build/jars" "$build/data" "$build/ephemeris" "$build/nrlmsise"
classpath=()
IFS=: read -r -a entries <<< "$OREKIT_CP"
shopt -s nullglob
for entry in "${entries[@]}"; do
    if [[ "$entry" == */\* ]]; then
        classpath+=("${entry%/*}"/*.jar)
    else
        classpath+=("$entry")
    fi
done
for jar in "${classpath[@]}"; do
    name="${jar##*/}"
    if [[ -e "$build/jars/$name" ]] || ! grep -Fxq "$name" <(cut -d ' ' -f 3 "$here/classpath.sha256"); then
        printf 'Unexpected classpath entry: %s\n' "$jar" >&2
        exit 1
    fi
    cp "$jar" "$build/jars/"
done
(cd "$build/jars" && sha256sum --strict -c "$here/classpath.sha256") >&2

nrlmsise00_url="https://spdf.gsfc.nasa.gov/pub/models/old_nonpublic/old_models_from_nssdc/atmospheric/msis/nrlmsise00/nrlmsise00_sub.for"
nrlmsise00_sha256="5fc43b10dbd88bdbfbb7c3cf49b9a10ce1016f6183fd3b7396205d43d4ae9f0e"
revision="MSISE-00 01-FEB-02 (nrlmsise00_sub.for sha256:${nrlmsise00_sha256})"
data_revision=2d6edc9118983d95c51303df05db16ada90b7ee2
[[ "$(git -C "$OREKIT_DATA" rev-parse HEAD)" == "$data_revision" ]]
cp "$OREKIT_DATA"/{tai-utc.dat,itrf-versions.conf,Earth-Orientation-Parameters/IAU-2000/finals2000A.all} "$build/data/"
cp "$here/../../tests/fixtures/bodies/de440/lnxp1990.440" "$build/ephemeris/"
cp "$here/../../src/astro/forces/egm96_to_36.txt" "$build/"
if [[ -n "${NRLMSISE00_FORTRAN:-}" ]]; then
    cp "$NRLMSISE00_FORTRAN" "$build/nrlmsise/nrlmsise00_sub.for"
else
    curl -fsSL "$nrlmsise00_url" -o "$build/nrlmsise/nrlmsise00_sub.for"
fi
(cd "$build" && sha256sum --strict -c "$here/inputs.sha256") >&2

math="$here/../portable-math"
cargo build --release --offline --locked --features preload --manifest-path "$math/Cargo.toml" \
    --target-dir "$build/epochs-math" >&2
LD_PRELOAD="$build/epochs-math/release/libgeometry_oracle_math.so" \
    PORTABLE_MATH_COUNTS_FILE="$build/epochs-math.calls" python3 "$here/epochs.py" > "$build/epochs"
cargo build --release --offline --locked --manifest-path "$math/Cargo.toml" --target-dir "$build/math" >&2

fflags=(-std=legacy -fdec -w -fdefault-real-8 -fdefault-double-8 -O0 -ffp-contract=off -fno-fast-math)
gfortran "${fflags[@]}" -c "$build/nrlmsise/nrlmsise00_sub.for" -o "$build/nrlmsise00_sub.o"
cc -std=c99 -O2 -ffp-contract=off -fno-fast-math -c "$here/density.c" -o "$build/density.o"
cat > "$build/math_shim.c" <<'EOF'
extern double portable_sin(double), portable_cos(double), portable_exp(double);
extern double portable_log(double), portable_pow(double, double), portable_fmod(double, double);
double __wrap_sin(double x) { return portable_sin(x); }
double __wrap_cos(double x) { return portable_cos(x); }
double __wrap_exp(double x) { return portable_exp(x); }
double __wrap_log(double x) { return portable_log(x); }
double __wrap_pow(double x, double y) { return portable_pow(x, y); }
double __wrap_fmod(double x, double y) { return portable_fmod(x, y); }
EOF
cc -std=c99 -O2 -ffp-contract=off -c "$build/math_shim.c" -o "$build/math_shim.o"
gfortran -o "$build/density" "$build/density.o" "$build/nrlmsise00_sub.o" "$build/math_shim.o" \
    "$build/math/release/libgeometry_oracle_math.a" \
    -Wl,--wrap=sin,--wrap=cos,--wrap=exp,--wrap=log,--wrap=pow,--wrap=fmod \
    -lm -ldl -lpthread

javac -d "$build" -cp "$build/jars/*" \
    "$here/../orekit_orbit_parameter_oracle/OrbitParameterOracle.java" \
    "$here/NumericalOracle.java"
java -cp "$build:$build/jars/*" org.orekit.frames.NumericalOracle "$build/data" \
    "$build/ephemeris" "$build/density" "$revision" "$data_revision" \
    "$build/egm96_to_36.txt" "$build/epochs" "$build/epochs-math.calls" \
    "gfortran ${fflags[*]}"
