#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
math="$here/../portable-math"
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
cargo build --locked --release --manifest-path "$math/Cargo.toml" \
    --target-dir "$build/math"
library="$build/math/release/libgeometry_oracle_math.a"
flags=(-std=c99 -O2 -ffp-contract=off -fno-fast-math -include "$here/reference_math.h")
case "${1:?reference is required}" in
    nrlmsise00 | nrlmsise00-coefficients)
        src=${NRLMSISE00_SRC:?NRLMSISE-00 release 20041227 source is required}
        if [ "$(git -C "$src" rev-parse HEAD)" != "a5f81be6c8802e9014f94457b41d3484673e0bfb" ] \
            || [ -n "$(git -C "$src" status --porcelain --untracked-files=all)" ]; then
            echo "the pinned NRLMSISE-00 checkout must be unmodified" >&2
            exit 1
        fi
        # nrlmsise00_tables.c includes nrlmsise-00_data.c, the only copy of the
        # coefficient definitions in the program.
        cc "${flags[@]}" -I"$src" "$here/nrlmsise00.c" "$here/nrlmsise00_tables.c" \
            "$src/nrlmsise-00.c" "$library" -lm -o "$build/reference"
        if [ "$1" = nrlmsise00 ]; then
            "$build/reference"
        else
            "$build/reference" coefficients
        fi
        ;;
    angles)
        src=${ERFA_SRC:?ERFA 2.0.1 source is required}/src
        (cd "$src" && sha256sum -c --quiet <<'EOF'
9549553b95ca2fbbcdcabcc69d82fb3cdd376c28b03c2793200138ff55727088  erfa.h
0da6313033aacf9c64533a7e74be49ecda97b4aaa87e134f98287e4ff279886f  erfam.h
89579ba39fadb9d1d6844c829d1a040690a9c95b20b0fb252d129990a91f6ed3  s2c.c
34afbedf83507c050fc1f82b411f45f8d6799c6926a5f9ad941322823dbc65d6  seps.c
bae37313abd65abc131736b65549fc7ef20bbba1853fe669ea59fdaba16e73ba  sepp.c
95c98aa6be4529e1b1dd425c292c36cc7174e2818d028590da3bc0e187d060f0  pas.c
41f132914547ce4137edf024bc809fd7dfed3e0f5ff5b38f22313c884e8978e3  anp.c
7c156c25e55eccbe06506e15accc7d28c45175a20295cbfd95908c9ed3a705c8  pdp.c
b1e8e96ea633bcefa1d71b0e09fb6d9fe8ca8ad43e1546ee603396323bd68b12  pxp.c
4f6b56c7580a2da06c78d11e172f794ce930a329b6f6552bfcdfc20e5e4cb936  pm.c
1747cf2172061c71d50399db284dfc87019ddd5df45de90801b8ef3fd300acaf  hd2pa.c
EOF
        )
        units=(s2c seps sepp pas anp pdp pxp pm hd2pa)
        for i in "${!units[@]}"; do units[i]="$src/${units[i]}.c"; done
        cc "${flags[@]}" -I"$src" "$here/angles.c" "${units[@]}" \
            "$library" -lm -o "$build/reference"
        "$build/reference"
        ;;
    type21)
        src=${CSPICE_SRC:?CSPICE N0067 source is required}
        fixtures="$here/../../tests/fixtures/spk"
        mkdir "$build/spice"
        (
            cd "$build/spice"
            printf '%s\0' "$src"/src/cspice/*.c |
                xargs -0 -n 36 -P "${JOBS:-8}" cc "${flags[@]}" -std=gnu99 \
                    -Wno-implicit-int -Wno-incompatible-pointer-types \
                    -Wno-pointer-to-int-cast -I"$src/include" -DNON_UNIX_STDIO -c
            ar crs "$build/cspice.a" ./*.o
        )
        cc "${flags[@]}" -I"$src/include" "$fixtures/gen_spkgeo_cspice.c" \
            "$build/cspice.a" "$library" -lm -o "$build/reference"
        "$build/reference" type21 "$fixtures/horizons_eros_type21.bsp"
        ;;
    *) exit 2 ;;
esac
