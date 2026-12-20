# Build steps shared by the RTKLIB rows. A row's run.sh sources this file after
# setting ROOT (the repository root) and CACHE (a writable directory outside the
# source tree).
#
# Two builds of the same RTKLIB source are made:
#   reference  the arithmetic the repository's RTKLIB fixtures are generated with:
#              -std=gnu99 -O2 -ffp-contract=off -fno-fast-math and every elementary
#              function from the portable libm (the Rust libm crate 0.2.16, which
#              Sidereon itself uses), through fixtures-generators/portable-math.
#   stock      the language mode of the demo5 rnx2rtkp makefile (-std=c99) at -O2,
#              with the platform libm and the compiler's default contraction.
# Both use the demo5 makefile's system and frequency options, less tracing.

RTKLIB_URL="https://github.com/rtklibexplorer/RTKLIB.git"
RTKLIB_COMMIT="75a2e56275485b21a67bd35bc94bbeb8936e1a74"
RTKLIB_DEFINES=(-DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3)
RTKLIB_REFERENCE_CFLAGS=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math)
RTKLIB_STOCK_CFLAGS=(-std=c99 -O2)
RTKLIB_UNITS=(rtkcmn trace rinex rtkpos postpos solution lambda geoid sbas preceph pntpos
              ephemeris options ppp ppp_ar rtcm rtcm2 rtcm3 rtcm3e ionex tides sofa)
COMMON_DIR="$ROOT/benchmarks/reference-comparison/common"

# Fetch the pinned RTKLIB demo5 commit into $CACHE and set RTKLIB_SRC.
rtklib_fetch() {
    local dir="$CACHE/rtklib-$RTKLIB_COMMIT"
    if [[ "$(git -C "$dir" rev-parse HEAD 2>/dev/null)" != "$RTKLIB_COMMIT" ]]; then
        rm -rf "$dir"
        git init -q "$dir"
        git -C "$dir" fetch -q --depth 1 "$RTKLIB_URL" "$RTKLIB_COMMIT"
        git -C "$dir" checkout -q --detach FETCH_HEAD
    fi
    [[ "$(git -C "$dir" rev-parse HEAD)" == "$RTKLIB_COMMIT" ]]
    [[ -z "$(git -C "$dir" status --porcelain --untracked-files=all -- src)" ]]
    RTKLIB_SRC="$dir/src"
}

# Build the portable libm and set PORTABLE_LIBM and PORTABLE_MATH_H.
portable_libm_build() {
    local math="$ROOT/crates/sidereon-core/fixtures-generators/portable-math"
    cargo +1.98.1 build --quiet --release --locked --manifest-path "$math/Cargo.toml" \
        --target-dir "$CACHE/portable-math"
    PORTABLE_LIBM="$CACHE/portable-math/release/libgeometry_oracle_math.a"
    PORTABLE_MATH_H="$math/math.h"
}

# rtklib_cflags <variant>: the compiler flags of a build, one per line.
rtklib_cflags() {
    case "$1" in
        reference) printf '%s\n' "${RTKLIB_REFERENCE_CFLAGS[@]}" "${RTKLIB_DEFINES[@]}" \
                       -include "$PORTABLE_MATH_H" ;;
        stock) printf '%s\n' "${RTKLIB_STOCK_CFLAGS[@]}" "${RTKLIB_DEFINES[@]}" ;;
        *) echo "unknown RTKLIB build $1" >&2; return 1 ;;
    esac
}

# rtklib_library <variant>: archive every RTKLIB unit into $CACHE/rtklib-<variant>.a.
rtklib_library() {
    local variant="$1" out="$CACHE/rtklib-build-$1" unit
    local -a flags
    mapfile -t flags < <(rtklib_cflags "$variant")
    rm -rf "$out"
    mkdir -p "$out"
    for unit in "${RTKLIB_UNITS[@]}"; do
        cc "${flags[@]}" -w "-I$RTKLIB_SRC" -c "$RTKLIB_SRC/$unit.c" -o "$out/$unit.o"
    done
    rm -f "$CACHE/rtklib-$variant.a"
    ar rcs "$CACHE/rtklib-$variant.a" "$out"/*.o
}

# rtklib_harness <variant> <source.c> <output>: compile and link a harness.
rtklib_harness() {
    local variant="$1" source="$2" output="$3"
    local -a flags libs
    mapfile -t flags < <(rtklib_cflags "$variant")
    libs=("$CACHE/rtklib-$variant.a")
    [[ "$variant" == reference ]] && libs+=("$PORTABLE_LIBM")
    cc "${flags[@]}" -w "-I$RTKLIB_SRC" "-I$COMMON_DIR" -o "$output" "$source" "${libs[@]}" -lm
}

# rtklib_build_all <source.c> <name>: both harness builds in $CACHE/bin.
rtklib_build_all() {
    local source="$1" name="$2" variant
    rtklib_fetch
    portable_libm_build
    mkdir -p "$CACHE/bin"
    for variant in reference stock; do
        rtklib_library "$variant"
        rtklib_harness "$variant" "$source" "$CACHE/bin/$name-$variant"
    done
}

# Write the build description the results record: compiler, flags and the
# contraction mode each build's flags give.
rtklib_build_json() {
    local variant compiler_out compiler cflags asm contract ldd_out libm
    local -a args
    compiler_out="$(cc --version)"
    compiler="${compiler_out%%$'\n'*}"
    args=("$RTKLIB_COMMIT" "$RTKLIB_URL" "$compiler")
    for variant in reference stock; do
        local -a mode
        if [[ $variant == reference ]]; then
            mode=("${RTKLIB_REFERENCE_CFLAGS[@]}")
        else
            mode=("${RTKLIB_STOCK_CFLAGS[@]}")
        fi
        # Whether `a * b + c` compiles to a fused multiply-add under these flags.
        # Capture assembly before grepping so `grep -q` never triggers SIGPIPE
        # under `set -o pipefail`.
        asm="$(cc -x c "${mode[@]}" -S -o - - <<<'double f(double a, double b, double c) { return a * b + c; }')"
        contract=separate
        if grep -q -F -e fmadd -e fma <<<"$asm"; then
            contract=fused
        fi
        cflags="$(rtklib_cflags "$variant" | sed "s|$ROOT/||" | tr '\n' ' ' | sed 's/ $//')"
        if [[ $variant == reference ]]; then
            libm='portable libm: Rust libm crate 0.2.16'
        else
            ldd_out="$(ldd --version 2>&1 || true)"
            libm="platform libm: ${ldd_out%%$'\n'*}"
        fi
        args+=("$variant" "$cflags" "$contract" "$libm")
    done
    python3 -c '
import json, sys
commit, url, compiler = sys.argv[1:4]
builds = {}
for i in range(4, len(sys.argv), 4):
    variant, cflags, contract, libm = sys.argv[i:i+4]
    builds[variant] = {"cflags": cflags, "multiply_add": contract, "libm": libm}
print(json.dumps({"commit": commit, "url": url, "compiler": compiler, "builds": builds}))
' "${args[@]}"
}
