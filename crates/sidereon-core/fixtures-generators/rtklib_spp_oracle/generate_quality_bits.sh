#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FIX="$HERE/../../tests/fixtures"
SRC="${RTKLIB_SRC:?set RTKLIB_SRC to RTKLIB demo5 src at revision 75a2e562}"
PIN=75a2e56275485b21a67bd35bc94bbeb8936e1a74
[[ "$(git -C "$SRC/.." rev-parse HEAD)" == "$PIN" ]]
[[ -z "$(git -C "$SRC/.." status --porcelain --untracked-files=all -- src)" ]]
BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT
FLAGS=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -w "-I$SRC"
       -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3
       -ffunction-sections -fdata-sections -include "$HERE/../portable-math/math.h")
BUILD_FLAGS='-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -w -I$RTKLIB_SRC -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3 -ffunction-sections -fdata-sections -include portable-math/math.h'
case "$(uname -s)" in
    Darwin) LINK_FLAGS=(-Wl,-dead_strip) ;;
    *) LINK_FLAGS=(-Wl,--gc-sections) ;;
esac
cargo build --release --offline --locked \
    --manifest-path "$HERE/../portable-math/Cargo.toml" --target-dir "$BUILD/math"
for unit in rtkcmn trace rinex sbas preceph ionex sofa; do
    cc "${FLAGS[@]}" -c "$SRC/$unit.c" -o "$BUILD/$unit.o"
done
cc "${FLAGS[@]}" "${LINK_FLAGS[@]}" "-DORACLE_COMPILER_FLAGS=\"$BUILD_FLAGS\"" -o "$BUILD/oracle" "$HERE/rtklib_spp_oracle.c" \
    "$BUILD"/*.o "$BUILD/math/release/libgeometry_oracle_math.a" -lm
OBS="$FIX/obs/ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx"
NAV="$FIX/nav/ESBC00DNK_R_20201770000_01D_MN.rnx"
"$BUILD/oracle" quality_fde gps "$OBS" "$NAV" 1 1 120 > "$BUILD/gps.json"
"$BUILD/oracle" multi_fde multi "$OBS" "$NAV" 1 1 120 > "$BUILD/multi.json"
"$BUILD/oracle" edges edges "$OBS" "$NAV" > "$BUILD/edges.json"
"$BUILD/oracle" selection_edges > "$BUILD/rtklib_epoch_selection_bits.json"
python3 - "$BUILD" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
result = {"provenance": json.loads((root / "rtklib_epoch_selection_bits.json").read_text())["provenance"]}
keys = ("mode", "faults", "observations", "excluded", "position_m_bits", "full_position_m_bits",
        "used", "full_used", "iterations", "chi_square_bits", "pre_update_variances_bits",
        "stat", "full_estpos_stat", "full_message", "epoch", "epoch_second_bits",
        "full_iterations", "full_chi_square_bits", "full_pre_update_variances_bits")
for group in ("gps", "multi", "edges"):
    doc = json.loads((root / (group + ".json")).read_text())
    cases = doc["cases"]
    if group != "edges":
        hundred_metres = [case for case in cases if case["faults"][0]["bias_m"] == 100.0]
        if group == "multi":
            failed_pair = next(case for case in cases if case["mode"] == "two_fault" and not case["stat"])
            cases = [hundred_metres[0], failed_pair]
        else:
            cases = hundred_metres
    result[group] = [
        {key: case[key] for key in keys if key in case}
        for case in cases
    ]
(root / "rtklib_spp_quality_bits.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")
PY
mv "$BUILD/rtklib_epoch_selection_bits.json" "$BUILD/rtklib_spp_quality_bits.json" "$FIX/rtk/"
