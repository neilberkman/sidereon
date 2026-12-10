#!/usr/bin/env bash
# A sibling of the pinned src directory must fail before the build starts.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$(cd "${RTKLIB_SRC:?set RTKLIB_SRC to the RTKLIB demo5 src directory}" && pwd -P)"
ALT="$(mktemp -d "$SRC/../src-alt.XXXXXX")"
trap 'rmdir "$ALT"' EXIT

if output="$(RTKLIB_SRC="$ALT" bash "$HERE/generate.sh" msm 2>&1)" ||
    [[ "$output" != *"RTKLIB_SRC must be the checkout's src directory"* ]]; then
    echo "Expected the generator to reject a sibling source directory" >&2
    exit 1
fi
