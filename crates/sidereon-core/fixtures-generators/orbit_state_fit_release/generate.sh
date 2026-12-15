#!/usr/bin/env bash
# Regenerate a state-only orbit fit lock from a tagged sidereon release.
#
# usage: generate.sh <release.tar.gz> <fixture.json>
#
# <release.tar.gz> is `git archive --format=tar.gz -o <release.tar.gz> <tag>`
# for the tag named in the fixture's "_source" block. The script checks the
# archive's commit against "_source.commit", adds probe.rs to the release as
# an integration test, runs it with Rust 1.98.1 and the release's default test
# profile, and rewrites each case's "expected" block. Case inputs are kept.
#
# ORBIT_STATE_FIT_RELEASE_TARGET selects a reusable cargo target directory;
# by default the build uses a temporary one.
set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "usage: $0 <release.tar.gz> <fixture.json>" >&2
  exit 2
fi

archive=$(realpath "$1")
fixture=$(realpath "$2")
here=$(cd "$(dirname "$0")" && pwd)
toolchain=1.98.1
python=${PYTHON:-python3}

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

expected_commit=$("$python" -I -c \
  'import json, sys; print(json.load(open(sys.argv[1]))["_source"]["commit"])' \
  "$fixture")
# git reads only the archive header, so gzip may stop on a closed pipe.
commit=$({ gzip -dc "$archive" || true; } | git get-tar-commit-id)
if [ "$commit" != "$expected_commit" ]; then
  echo "archive commit ${commit:-<none>} differs from _source.commit $expected_commit" >&2
  exit 1
fi

mkdir "$work/release"
tar -xzf "$archive" -C "$work/release"
cp "$here/probe.rs" \
  "$work/release/crates/sidereon-core/tests/orbit_state_fit_release_probe.rs"
"$python" -I -c \
  'import json, sys; json.dump(json.load(open(sys.argv[1]))["cases"], open(sys.argv[2], "w"))' \
  "$fixture" "$work/cases.json"

export CARGO_TARGET_DIR=${ORBIT_STATE_FIT_RELEASE_TARGET:-$work/target}
(
  cd "$work/release"
  ORBIT_STATE_FIT_RELEASE_CASES="$work/cases.json" \
    cargo "+$toolchain" test --offline --locked -p sidereon-core \
    --test orbit_state_fit_release_probe -- --nocapture
) >"$work/probe.log"

"$python" -I "$here/write_fixture.py" "$fixture" "$work/probe.log" \
  "$(rustc "+$toolchain" -V)"
