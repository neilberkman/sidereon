#!/usr/bin/env bash
# Regenerate tests/fixtures/rtk/rtklib_spp_quality_bits.json and
# rtklib_epoch_selection_bits.json.
#
# With the argument `precise`, regenerate tests/fixtures/rtk/rtklib_spp_precise_bits.json:
# RTKLIB `pntpos` with EPHOPT_PREC on the committed COD0MGXFIN SP3 product and ESBC
# broadcast navigation, GPS L1 C/A, ionosphere off and Saastamoinen troposphere, for
# the first four ESBC epochs from the observation header's approximate position. The
# same epochs are solved again on a copy of the product whose G07 clock at 00:05:00 is
# stated as not known (999999.999999), with the epoch's first GPS row kept, given a
# zero pseudorange, or left out; on a copy whose G09 position at 00:20:00 is zero,
# inside the eleven-node window of all four epochs; and on the unedited product with
# G13's broadcast records removed after reading. On the G07 copy, with the first row
# kept or given a zero pseudorange, 300 m is added to G07's or G13's pseudorange and
# the epoch handed to RTKLIB's own `raim_fde` on the states `satposs` places once.
# The unedited product and the G07 copy are solved with their epochs expressed in
# UTC, GAL, QZS or IRN. UTC labels are shifted by 18 s and `readsp3b` restores the
# original instants with `utc2gpst`. The second ESBC epoch is also solved at
# 00:00:30.1000000 with the receive instant expressed as binary64 J2000 seconds.
# The first PG07 orbit's X accuracy field is also tested with 99 and -1, and with
# an overflowing deviation and a missing clock. A G09 copy omits only X at 00:50:00.
#
# With the argument `glonass`, regenerate tests/fixtures/rtk/rtklib_spp_glonass_bits.json:
# RTKLIB `pntpos` on the first epoch of the trimmed ESBC observations, GPS and GLONASS
# L1 C/A, broadcast ephemerides and Klobuchar ionosphere, no troposphere, from the
# geocentre, with every GLONASS `dtaun` stated as not known set to zero after reading.
#
# usage: RTKLIB_SRC=/path/to/RTKLIB/src ./generate_quality_bits.sh [precise|glonass]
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
if [[ ${1-} == precise ]]; then
    SP3="$FIX/sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3"
    OUTPUT="$FIX/rtk/rtklib_spp_precise_bits.json"
    # edit_sp3 <copy> <epoch line> <record> <first column, from zero> <text>
    edit_sp3() {
        python3 - "$SP3" "$@" <<'PY'
from pathlib import Path
import sys

source, target, epoch, record, start, text = sys.argv[1:]
start = int(start)
lines = Path(source).read_bytes().decode("ascii").split("\n")
block, edited = False, 0
for index, line in enumerate(lines):
    if line.startswith("*"):
        block = line.startswith(epoch)
    elif block and line.startswith(record):
        lines[index] = line[:start] + text + line[start + len(text):]
        edited += 1
if edited != 1:
    raise SystemExit(f"expected one {record} record at {epoch}")
Path(target).write_bytes("\n".join(lines).encode("ascii"))
PY
    }
    edit_sp3 "$BUILD/clock_missing.sp3" "*  2020  6 25  0  5  0.00000000" PG07 46 \
        " 999999.999999"
    edit_sp3 "$BUILD/orbit_missing.sp3" "*  2020  6 25  0 20  0.00000000" PG09 4 \
        "      0.000000      0.000000      0.000000"
    edit_sp3 "$BUILD/partial_orbit.sp3" "*  2020  6 25  0 50  0.00000000" PG09 4 \
        " 999999.999999"
    # Express the same product epochs in the selected time system.
    time_system_product() {
        python3 - "$@" <<'PY'
from datetime import datetime, timedelta
from pathlib import Path
import sys

source, target, label = sys.argv[1:]
lines = Path(source).read_bytes().decode("ascii").split("\n")
index = next(i for i, line in enumerate(lines) if line.startswith("%c"))
if not lines[index].startswith("%c M  cc GPS "):
    raise SystemExit("expected the GPS time system on the first %c line")
lines[index] = lines[index][:9] + label + lines[index][12:]
if label == "UTC":
    for index, line in enumerate(lines):
        if line.startswith(("#dP", "*  ")):
            fields = map(int, line[3:22].split())
            utc = datetime(*fields) - timedelta(seconds=18)
            stamp = f"{utc.year} {utc.month:2} {utc.day:2} {utc.hour:2} {utc.minute:2} {utc.second:2}"
            lines[index] = line[:3] + stamp + line[22:]
Path(target).write_bytes("\n".join(lines).encode("ascii"))
PY
    }
    "$BUILD/oracle" precise "$OBS" "$NAV" "$SP3" > "$BUILD/precise.json"
    sed 's/^> 2020 06 25 00 00 30\.0000000 /> 2020 06 25 00 00 30.1000000 /' "$OBS" \
        > "$BUILD/fractional.rnx"
    "$BUILD/oracle" precise_binary_epoch "$BUILD/fractional.rnx" "$NAV" "$SP3" \
        > "$BUILD/fractional.json"
    for row in keep zero drop; do
        "$BUILD/oracle" precise "$OBS" "$NAV" "$BUILD/clock_missing.sp3" "$row" none \
            > "$BUILD/clock_missing_$row.json"
    done
    "$BUILD/oracle" precise "$OBS" "$NAV" "$BUILD/orbit_missing.sp3" keep none \
        > "$BUILD/orbit_missing.json"
    "$BUILD/oracle" precise "$OBS" "$NAV" "$SP3" keep G13 > "$BUILD/broadcast_missing.json"
    "$BUILD/oracle" precise_accuracy "$OBS" "$NAV" "$BUILD/partial_orbit.sp3" \
        > "$BUILD/partial_orbit.json"
    for exponent in 99 -1; do
        edit_sp3 "$BUILD/accuracy_$exponent.sp3" "*  2020  6 25  0  0  0.00000000" PG07 60 \
            " $exponent"
        "$BUILD/oracle" precise_accuracy "$OBS" "$NAV" "$BUILD/accuracy_$exponent.sp3" \
            > "$BUILD/accuracy_$exponent.json"
    done
    SP3="$BUILD/clock_missing.sp3" edit_sp3 "$BUILD/overflow_clock.sp3" \
        "*  2020  6 25  0  0  0.00000000" PG07 60 " 99"
    sed 's/^%f  1\.2500000 /%f  3.0000000 /' "$BUILD/overflow_clock.sp3" \
        > "$BUILD/accuracy_overflow.sp3"
    "$BUILD/oracle" precise_accuracy "$OBS" "$NAV" "$BUILD/accuracy_overflow.sp3" drop none \
        > "$BUILD/accuracy_overflow.json"
    for row in keep zero; do
        for sat in G07 G13; do
            "$BUILD/oracle" precise_fde "$OBS" "$NAV" "$BUILD/clock_missing.sp3" "$row" \
                "$sat" 300 > "$BUILD/clock_missing_fde_${row}_$sat.json"
        done
    done
    for label in UTC GAL QZS IRN; do
        time_system_product "$SP3" "$BUILD/$label.sp3" "$label"
        time_system_product "$BUILD/clock_missing.sp3" "$BUILD/${label}_clock_missing.sp3" "$label"
        "$BUILD/oracle" precise "$OBS" "$NAV" "$BUILD/$label.sp3" > "$BUILD/$label.json"
        "$BUILD/oracle" precise "$OBS" "$NAV" "$BUILD/${label}_clock_missing.sp3" keep none \
            > "$BUILD/${label}_clock_missing.json"
    done
    python3 - "$BUILD" "$OUTPUT" \
        "$BUILD_FLAGS ${LINK_FLAGS[*]}" "$OBS" "$NAV" "$SP3" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

build, target, flags, *inputs = sys.argv[1:]
build, target = Path(build), Path(target)
read = lambda name: json.loads((build / name).read_text())
document = read("precise.json")
document["binary_receive_epoch"] = {
    "edit": {"epoch": "2020-06-25T00:00:30.1000000", "axis": "binary64 GPST J2000 seconds"},
    "rinex_sha256": hashlib.sha256((build / "fractional.rnx").read_bytes()).hexdigest(),
    "case": read("fractional.json")["cases"][0],
}
document["product_clock_missing"] = {
    "edit": {
        "satellite": "G07",
        "epoch": "2020-06-25T00:05:00",
        "clock_us": "999999.999999",
        "columns": "47-60",
        "sp3_sha256": hashlib.sha256((build / "clock_missing.sp3").read_bytes()).hexdigest(),
    },
    "first_row": {
        row: read(f"clock_missing_{row}.json")["cases"] for row in ("keep", "zero", "drop")
    },
}
fde_keys = ("epoch", "mode", "faults", "observations", "full_estpos_stat", "stat",
            "full_position_m_bits", "full_chi_square_bits", "full_used", "excluded",
            "position_m_bits", "chi_square_bits", "used")
candidate_keys = ("sat", "status", "nvsat", "rms_m_bits", "position_m_bits", "chi_square_bits")
fde = lambda case: {
    **{key: case[key] for key in fde_keys if key in case},
    "candidates": [
        {key: candidate[key] for key in candidate_keys if key in candidate}
        for candidate in case["candidates"]
    ],
}
document["product_clock_missing"]["fde"] = {
    "bias_m": 300.0,
    "first_row": {
        row: {
            sat: [fde(case) for case in read(f"clock_missing_fde_{row}_{sat}.json")["cases"]]
            for sat in ("G07", "G13")
        }
        for row in ("keep", "zero")
    },
}
for label in ("UTC", "GAL", "QZS", "IRN"):
    document[f"{label.lower()}_product"] = {
        "edit": {
            "time_system": label,
            "line": 15,
            "columns": "10-12",
            **({"epoch_offset_s": -18} if label == "UTC" else {}),
            "sp3_sha256": hashlib.sha256((build / f"{label}.sp3").read_bytes()).hexdigest(),
            "clock_missing_sp3_sha256": hashlib.sha256(
                (build / f"{label}_clock_missing.sp3").read_bytes()
            ).hexdigest(),
        },
        "cases": read(f"{label}.json")["cases"],
        "clock_missing": read(f"{label}_clock_missing.json")["cases"],
    }
document["product_orbit_missing"] = {
    "edit": {
        "satellite": "G09",
        "epoch": "2020-06-25T00:20:00",
        "position_km": ["0.000000", "0.000000", "0.000000"],
        "columns": "5-46",
        "sp3_sha256": hashlib.sha256((build / "orbit_missing.sp3").read_bytes()).hexdigest(),
    },
    "cases": read("orbit_missing.json")["cases"],
}
document["broadcast_missing"] = {
    "satellite": "G13",
    "cases": read("broadcast_missing.json")["cases"],
}
document["product_accuracy"] = {
    "satellite": "G07",
    "epoch": "2020-06-25T00:00:00",
    "x_exponent_columns": "62-63",
    "exponents": {
        str(exponent): {
            "sp3_sha256": hashlib.sha256((build / f"accuracy_{exponent}.sp3").read_bytes()).hexdigest(),
            "cases": read(f"accuracy_{exponent}.json")["cases"],
        }
        for exponent in (99, -1)
    },
    "overflow_with_missing_clock": {
        "orbit_base": 3.0,
        "x_exponent": 99,
        "first_row": "drop",
        "sp3_sha256": hashlib.sha256((build / "accuracy_overflow.sp3").read_bytes()).hexdigest(),
        "cases": read("accuracy_overflow.json")["cases"],
    },
}
document["product_partial_orbit"] = {
    "satellite": "G09",
    "epoch": "2020-06-25T00:50:00",
    "x_km": "999999.999999",
    "sp3_sha256": hashlib.sha256((build / "partial_orbit.sp3").read_bytes()).hexdigest(),
    "cases": read("partial_orbit.json")["cases"],
}
document["provenance"] = {
    "generator": "fixtures-generators/rtklib_spp_oracle/generate_quality_bits.sh precise",
    "rtklib": "75a2e56275485b21a67bd35bc94bbeb8936e1a74",
    "compiler_flags": flags,
    "portable_libm_version": "0.2.16",
    "options": ["EPHOPT_PREC", "IONOOPT_OFF", "TROPOPT_SAAS"],
    "inputs": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in map(Path, inputs)},
}
target.write_text(json.dumps(document, indent=2) + "\n")
PY
    exit 0
fi
if [[ ${1-} == glonass ]]; then
    GLO_OBS="$FIX/obs/ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx"
    GLO_NAV="$FIX/nav/ESBC00DNK_R_20201770000_01D_RN.rnx"
    "$BUILD/oracle" glonass "$GLO_OBS" "$NAV" "$GLO_NAV" > "$BUILD/glonass.json"
    python3 - "$BUILD/glonass.json" "$FIX/rtk/rtklib_spp_glonass_bits.json" \
        "$BUILD_FLAGS ${LINK_FLAGS[*]}" "$GLO_OBS" "$NAV" "$GLO_NAV" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

source, target, flags, *inputs = sys.argv[1:]
document = json.loads(Path(source).read_text())
document["provenance"] = {
    "generator": "fixtures-generators/rtklib_spp_oracle/generate_quality_bits.sh glonass",
    "rtklib": "75a2e56275485b21a67bd35bc94bbeb8936e1a74",
    "compiler_flags": flags,
    "portable_libm_version": "0.2.16",
    "options": ["EPHOPT_BRDC", "IONOOPT_BRDC", "TROPOPT_OFF"],
    "inputs": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in map(Path, inputs)},
}
Path(target).write_text(json.dumps(document, indent=2) + "\n")
PY
    exit 0
fi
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
candidate_keys = ("sat", "status", "nvsat", "rms_m_bits", "position_m_bits", "chi_square_bits")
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
    if group == "multi":
        # The single-fault case keeps RTKLIB's leave-one-out candidates.
        result[group][0]["candidates"] = [
            {key: candidate[key] for key in candidate_keys if key in candidate}
            for candidate in cases[0]["candidates"]
        ]
(root / "rtklib_spp_quality_bits.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")
PY
mv "$BUILD/rtklib_epoch_selection_bits.json" "$BUILD/rtklib_spp_quality_bits.json" "$FIX/rtk/"
