# Environment for the Orekit rows. Source from a row's run.sh after setting
# its pins: OREKIT_VERSION, HIPPARCHUS_VERSION, OREKIT_DATA_COMMIT,
# TEMURIN_RELEASE and RUST_TOOLCHAIN.
#
# Uses JAVA_HOME, OREKIT_CP (a 'dir/*' classpath) and OREKIT_DATA when they
# are set and match the pins; otherwise downloads Temurin, the Orekit and
# Hipparchus jars (checked against the repository's recorded SHA-256 sums)
# and orekit-data into BENCH_CACHE. Records SIDEREON_COMMIT from the checkout
# or from an explicit 40-hex SIDEREON_COMMIT when run outside a git tree, and
# selects the measurement core.

: "${OREKIT_VERSION:?}" "${HIPPARCHUS_VERSION:?}" "${OREKIT_DATA_COMMIT:?}" "${TEMURIN_RELEASE:?}"
: "${RUST_TOOLCHAIN:?}"
export OREKIT_VERSION HIPPARCHUS_VERSION RUST_TOOLCHAIN

BENCH_AGREEMENT_ONLY="${BENCH_AGREEMENT_ONLY:-0}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --agreement-only) BENCH_AGREEMENT_ONLY=1 ;;
        --measure) BENCH_AGREEMENT_ONLY=0 ;;
        -h|--help)
            echo "usage: ${BASH_SOURCE[1]:-$0} [--agreement-only | --measure]" >&2
            exit 0
            ;;
        *)
            echo "unknown argument: $1" >&2
            echo "usage: ${BASH_SOURCE[1]:-$0} [--agreement-only | --measure]" >&2
            exit 2
            ;;
    esac
    shift
done
export BENCH_AGREEMENT_ONLY

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
COMMON="$REPO_ROOT/benchmarks/reference-comparison/common"
BENCH_CACHE="${BENCH_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/sidereon-reference-comparison}"
OREKIT_DATA_URL="${OREKIT_DATA_URL:-https://gitlab.orekit.org/orekit/orekit-data.git}"
JAR_SUMS="$REPO_ROOT/crates/sidereon-core/fixtures-generators/orekit_numerical_oracle/classpath.sha256"
mkdir -p "$BENCH_CACHE"

is_pinned_temurin() {
    local home="$1"
    [[ -n "$home" && -x "$home/bin/java" ]] || return 1
    local props
    props="$("$home/bin/java" -XshowSettings:properties -version 2>&1 | sed 's/^[[:space:]]*//')" || return 1
    grep -Fxq "java.runtime.version = ${TEMURIN_RELEASE#jdk-}-LTS" <<< "$props" \
        && grep -Fxq "java.vendor = Eclipse Adoptium" <<< "$props" \
        && grep -Fxq "java.vendor.version = Temurin-${TEMURIN_RELEASE#jdk-}" <<< "$props"
}

if ! is_pinned_temurin "${JAVA_HOME:-}"; then
    case "$(uname -m)" in
        aarch64) jdk_arch=aarch64 ;;
        x86_64) jdk_arch=x64 ;;
        *) echo "no Temurin build for $(uname -m)" >&2; exit 1 ;;
    esac
    JAVA_HOME="$BENCH_CACHE/$TEMURIN_RELEASE"
    if ! is_pinned_temurin "$JAVA_HOME"; then
        tmp_jdk="$(mktemp -d "$BENCH_CACHE/.${TEMURIN_RELEASE}.XXXXXX")"
        if ! (curl -fsSL "https://api.adoptium.net/v3/binary/version/${TEMURIN_RELEASE/+/%2B}/linux/$jdk_arch/jdk/hotspot/normal/eclipse" \
                | tar -xz -C "$tmp_jdk" --strip-components=1); then
            rm -rf "$tmp_jdk"
            exit 1
        fi
        rm -rf "$JAVA_HOME"
        mv "$tmp_jdk" "$JAVA_HOME"
    fi
fi
export JAVA_HOME
export PATH="$JAVA_HOME/bin:$PATH"
if ! is_pinned_temurin "$JAVA_HOME"; then
    echo "expected the Temurin $TEMURIN_RELEASE runtime" >&2
    exit 1
fi

is_pinned_orekit_cp() {
    local cp="$1"
    [[ -n "$cp" && "$cp" == *"/*" ]] || return 1
    local jar_dir="${cp%/\*}"
    [[ -d "$jar_dir" ]] || return 1
    [[ -f "$jar_dir/orekit-$OREKIT_VERSION.jar" && -f "$jar_dir/hipparchus-core-$HIPPARCHUS_VERSION.jar" ]] || return 1
    [[ "$(find "$jar_dir" -maxdepth 1 -name '*.jar' | wc -l)" -eq "$(wc -l < "$JAR_SUMS")" ]] || return 1
    (cd "$jar_dir" && sha256sum --quiet --strict -c "$JAR_SUMS") >/dev/null 2>&1
}

if ! is_pinned_orekit_cp "${OREKIT_CP:-}"; then
    jars="$BENCH_CACHE/orekit-$OREKIT_VERSION-jars"
    if ! is_pinned_orekit_cp "$jars/*"; then
        mkdir -p "$jars"
        for existing in "$jars"/*.jar; do
            [[ -e "$existing" ]] || break
            awk '{print $2}' "$JAR_SUMS" | grep -Fxq "$(basename "$existing")" || rm -f "$existing"
        done
        while read -r sum name; do
            if [[ ! -f "$jars/$name" ]] \
                    || ! (cd "$jars" && printf '%s  %s\n' "$sum" "$name" | sha256sum --quiet --strict -c - >/dev/null 2>&1); then
                case "$name" in
                    orekit-*) url="https://repo1.maven.org/maven2/org/orekit/orekit/$OREKIT_VERSION/$name" ;;
                    *) url="https://repo1.maven.org/maven2/org/hipparchus/${name%-"$HIPPARCHUS_VERSION".jar}/$HIPPARCHUS_VERSION/$name" ;;
                esac
                curl -fsSL -o "$jars/$name.tmp" "$url"
                mv -f "$jars/$name.tmp" "$jars/$name"
            fi
        done < "$JAR_SUMS"
    fi
    OREKIT_CP="$jars/*"
fi
export OREKIT_CP
if ! is_pinned_orekit_cp "$OREKIT_CP"; then
    echo "expected pinned Orekit $OREKIT_VERSION and Hipparchus $HIPPARCHUS_VERSION jars matching $JAR_SUMS" >&2
    exit 1
fi

is_pinned_orekit_data() {
    local dir="$1"
    [[ -n "$dir" && -d "$dir" && -e "$dir/.git" ]] || return 1
    local top
    top="$(git -C "$dir" rev-parse --show-toplevel 2>/dev/null)" || return 1
    [[ "$top" == "$(cd "$dir" && pwd -P)" ]] || return 1
    [[ "$(git -C "$dir" rev-parse --verify HEAD 2>/dev/null)" == "$OREKIT_DATA_COMMIT" ]] || return 1
    [[ -z "$(git -C "$dir" status --porcelain 2>/dev/null)" ]]
}

if ! is_pinned_orekit_data "${OREKIT_DATA:-}"; then
    OREKIT_DATA="$BENCH_CACHE/orekit-data"
    if ! is_pinned_orekit_data "$OREKIT_DATA"; then
        if [[ ! -d "$OREKIT_DATA/.git" ]] || ! git --git-dir="$OREKIT_DATA/.git" rev-parse --git-dir >/dev/null 2>&1; then
            rm -rf "$OREKIT_DATA"
            git init -q "$OREKIT_DATA"
        fi
        if ! git -C "$OREKIT_DATA" rev-parse --verify "${OREKIT_DATA_COMMIT}^{commit}" >/dev/null 2>&1; then
            git -C "$OREKIT_DATA" fetch -q --depth 1 "$OREKIT_DATA_URL" "$OREKIT_DATA_COMMIT"
        fi
        git -C "$OREKIT_DATA" checkout -q --force "$OREKIT_DATA_COMMIT"
        git -C "$OREKIT_DATA" clean -fdxq
    fi
fi
export OREKIT_DATA
if ! is_pinned_orekit_data "$OREKIT_DATA"; then
    echo "expected clean orekit-data at commit $OREKIT_DATA_COMMIT" >&2
    exit 1
fi

# One thread everywhere, one core for every measured process.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
export BENCH_CORE="${BENCH_CORE:-$(($(nproc --all) - 1))}"
JVM_FLAGS=(-XX:ActiveProcessorCount=1)
export BENCH_JVM_FLAGS="${JVM_FLAGS[*]}"
# The JVM's version and effective settings under the measurement flags.
BENCH_JAVA_SETTINGS="$({
    java -version 2>&1 | sed -n '1,3p'
    java "${JVM_FLAGS[@]}" -XX:+PrintCommandLineFlags -version 2>&1 | sed -n '1p'
} | python3 -I -c 'import json, sys; print(json.dumps(sys.stdin.read().splitlines()))')"
export BENCH_JAVA_SETTINGS

if [[ -z "${SIDEREON_COMMIT:-}" ]]; then
    if [[ -e "$REPO_ROOT/.git" ]] \
            && [[ "$(git -C "$REPO_ROOT" rev-parse --show-toplevel 2>/dev/null)" == "$(cd "$REPO_ROOT" && pwd -P)" ]] \
            && SIDEREON_COMMIT="$(git -C "$REPO_ROOT" rev-parse --verify HEAD 2>/dev/null)"; then
        :
    else
        echo "could not determine Sidereon commit from $REPO_ROOT; run from a git checkout or set SIDEREON_COMMIT" >&2
        exit 1
    fi
fi
if [[ ! "$SIDEREON_COMMIT" =~ ^[0-9a-f]{40}$ ]]; then
    echo "expected SIDEREON_COMMIT to be a 40-character lowercase hex commit hash, got: $SIDEREON_COMMIT" >&2
    exit 1
fi
export SIDEREON_COMMIT

# Build a row's Rust harness; prints the binary path.
build_rust_harness() {
    local manifest="$1" name="$2"
    cargo "+$RUST_TOOLCHAIN" build --release --locked --manifest-path "$manifest" >&2
    local target
    target="$(cargo "+$RUST_TOOLCHAIN" metadata --format-version 1 --no-deps --manifest-path "$manifest" \
        | python3 -I -c 'import json, sys; print(json.load(sys.stdin)["target_directory"])')"
    echo "$target/release/$name"
}
