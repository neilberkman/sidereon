#!/usr/bin/env bash
set -eu
: "${JAVA_HOME:?}" "${OREKIT_CP:?}"
exec "$JAVA_HOME/bin/java" -Xbatch -cp "$OREKIT_CP" "$(dirname "$0")/ConjunctionOracle.java"
