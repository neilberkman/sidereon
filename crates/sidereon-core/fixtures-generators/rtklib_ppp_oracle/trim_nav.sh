#!/usr/bin/env bash
# GPS navigation records for satposs on the 00:00-00:59:30 GPST ZIM2 arc.
# Input: https://igs.bkg.bund.de/root_ftp/IGS/BRDC/2026/133/BRDC00IGS_R_20261330000_01D_MN.rnx.gz
set -euo pipefail
cd "$(dirname "$0")"
src=${1:?pass the absolute path of BRDC00IGS_R_20261330000_01D_MN.rnx.gz}
fix=../../tests/fixtures
echo "c6ef82ee797991c0068476bd7b56845cf2988a11b0c48b5275244c98454e1abb  $src" | sha256sum -c - >&2
out="$fix/nav/BRDC00IGS_R_20261330000_ZIM2_GPS.rnx"
tmp=$(mktemp "$out.XXXXXX")
trap 'rm -f "$tmp"' EXIT
gzip -dc "$src" | LC_ALL=C awk '
    NR==FNR { if (/^G[0-9][0-9]/) sat[substr($0,1,3)]=1; next }
    !body {
        if (/RINEX VERSION \/ TYPE|PGM \/ RUN BY \/ DATE|^GPS[AB]|^GPUT|LEAP SECONDS|END OF HEADER/) print
        if (/END OF HEADER/) body=1
        next
    }
    /^[A-Z][0-9][0-9] / {
        toc=substr($0,5,19)
        keep=(substr($0,1,3) in sat) && toc >= "2026 05 12 21 59 59" && toc <= "2026 05 13 03 00 00"
    }
    keep
' "$fix/obs/ZIM200CHE_R_20261330000_01H_30S_MO_120epoch.rnx" - > "$tmp"
chmod 644 "$tmp"
mv "$tmp" "$out"
