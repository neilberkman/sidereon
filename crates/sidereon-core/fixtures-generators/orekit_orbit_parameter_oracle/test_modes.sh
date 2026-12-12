#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

reject_mode() {
    local output
    if output="$(bash "$HERE/generate.sh" "$@" 2>&1)" ||
        [[ "$output" != Usage:* ]]; then
        printf 'Expected the generator to reject these arguments: %s\n' "$*" >&2
        exit 1
    fi
}

reject_mode --state-only --de440 --de440
reject_mode --state-only --state-only
reject_mode '--state-only --de440'
reject_mode --strict-math --state-only
