#!/usr/bin/env bash
# IERS_SRC=<directory containing RG_ZONT2.F and FUNDARG.F> bash fixtures-generators/generate_iers_zonal_tides.sh
set -euo pipefail

command -v gfortran >/dev/null || { printf '%s\n' 'gfortran is required' >&2; exit 127; }

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
src="$(cd "${IERS_SRC:?IERS_SRC containing RG_ZONT2.F and FUNDARG.F is required}" && pwd -P)"
[[ -f "$src/RG_ZONT2.F" && -f "$src/FUNDARG.F" ]]

rg_zont2_sha256="5aab78a0bb47f3ccb363a707b9aa6db8433aacd73038d5e15b631c592bcb9b0f"
fundarg_sha256="18263cbb1289e222e6ee6e59d52beb343eb77a63ed3212e4f05a4c85d475ae78"

check_sha256() {
    local expected="$1"
    local file="$2"
    if command -v shasum >/dev/null; then
        printf '%s  %s\n' "$expected" "$file" | shasum -a 256 -c - >/dev/null
    else
        printf '%s  %s\n' "$expected" "$file" | sha256sum -c - >/dev/null
    fi
}

check_sha256 "$rg_zont2_sha256" "$src/RG_ZONT2.F"
check_sha256 "$fundarg_sha256" "$src/FUNDARG.F"

build="$(mktemp -d)"
trap 'rm -rf "$build"' EXIT

# Build the 41-term (periods < 35 days, UT1 - UT1R / LOD - LODR) variant from RG_ZONT2.F
# by renaming the subroutine and restricting the loop upper bound to 41.
sed \
    -e 's/SUBROUTINE RG_ZONT2 /SUBROUTINE RG_ZONT2_41 /' \
    -e 's/DO 10 I = 1, NZONT/DO 10 I = 1, 41/' \
    "$src/RG_ZONT2.F" > "$build/RG_ZONT2_41.F"

fflags=(-O0 -ffp-contract=off -std=legacy -w)
cflags=(-O2 -ffp-contract=off)
gfortran "${fflags[@]}" -c "$src/FUNDARG.F" -o "$build/FUNDARG.o"
gfortran "${fflags[@]}" -c "$src/RG_ZONT2.F" -o "$build/RG_ZONT2.o"
gfortran "${fflags[@]}" -c "$build/RG_ZONT2_41.F" -o "$build/RG_ZONT2_41.o"

math="$here/portable-math"
cargo build --offline --release --locked --manifest-path "$math/Cargo.toml" --target-dir "$build/math"

case "$(uname -s)" in
    Darwin)
        cat > "$build/math_shim.c" <<'EOF'
extern double portable_sin(double);
extern double portable_cos(double);
double sin(double x) { return portable_sin(x); }
double cos(double x) { return portable_cos(x); }
EOF
        cc "${cflags[@]}" -c "$build/math_shim.c" -o "$build/math_shim.o"
        cc "${cflags[@]}" -I "$here" -c "$here/iers_zonal_tides_oracle.c" -o "$build/oracle.o"
        cc -o "$build/zonal_oracle" \
            "$build/oracle.o" "$build/RG_ZONT2.o" "$build/RG_ZONT2_41.o" "$build/FUNDARG.o" \
            "$build/math_shim.o" "$build/math/release/libgeometry_oracle_math.a" -lm
        link_desc="local sin/cos shim to libm 0.2.16"
        ;;
    *)
        cat > "$build/math_shim.c" <<'EOF'
extern double portable_sin(double);
extern double portable_cos(double);
double __wrap_sin(double x) { return portable_sin(x); }
double __wrap_cos(double x) { return portable_cos(x); }
EOF
        cc "${cflags[@]}" -c "$build/math_shim.c" -o "$build/math_shim.o"
        cc "${cflags[@]}" -I "$here" -c "$here/iers_zonal_tides_oracle.c" -o "$build/oracle.o"
        cc -o "$build/zonal_oracle" \
            "$build/oracle.o" "$build/RG_ZONT2.o" "$build/RG_ZONT2_41.o" "$build/FUNDARG.o" \
            "$build/math_shim.o" "$build/math/release/libgeometry_oracle_math.a" \
            -Wl,--wrap=sin,--wrap=cos -lm -ldl -lpthread
        link_desc="-Wl,--wrap=sin,--wrap=cos to libm 0.2.16"
        ;;
esac

fixtures="$here/../tests/fixtures/igs_erp"
"$build/zonal_oracle" \
    "gfortran ${fflags[*]}" \
    "cc ${cflags[*]}" \
    "$link_desc" \
    "$rg_zont2_sha256" \
    "$fundarg_sha256" > "$build/out.json"
cp "$build/out.json" "$fixtures/iers_rg_zont2_oracle.json"
