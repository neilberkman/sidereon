#!/usr/bin/env python3
"""Write the GPS code biases of 2026-05-13 from the observations of one receiver.

    python3 from_observations.py BRUX00BEL_R_20261330000_01D_30S_MO.crx.gz <output.BIA>

The bias of C1C is the mean difference C1C - C1W of the day, less the mean over the
satellites, which holds the bias of the receiver. C1W and C2W are the reference
observables of the IGS clocks, so only their ionosphere-free combination has a
meaning, and it is zero. Each satellite is given a made-up C1W bias, with the C2W bias
that makes the combination zero, so that a reader has to combine all three.
"""

import gzip
import hashlib
import statistics
import sys
from collections import defaultdict

INPUT_SHA256 = "d0ca9b04e89ce15e8b55decf46aee5799ee4313ddf5b97528a19d0bf1ad6ea58"
C_M_NS = 0.299792458
F1_OVER_F2_SQUARED = (154.0 / 120.0) ** 2


def restored(previous, change):
    """A Compact RINEX text line from the line before it and its change."""
    text = list(previous.ljust(len(change)))
    for index, char in enumerate(change):
        if char != " ":
            text[index] = " " if char == "&" else char
    return "".join(text)


def epochs(path):
    """The observations of each epoch of a Compact RINEX 3 file, in meters or cycles."""
    with gzip.open(path, "rt", encoding="latin-1") as file:
        lines = iter(file.read().split("\n"))
    types = {}
    system = None
    for text in lines:
        label = text[60:].strip()
        if label == "SYS / # / OBS TYPES":
            if text[0] != " ":
                system = text[0]
                types[system] = []
            types[system] += text[7:60].split()
        elif label == "END OF HEADER":
            break
    head = ""
    arcs = {}
    for text in lines:
        if not text:
            continue
        head = text if text[0] == ">" else restored(head, text)
        count = int(head[32:35])
        next(lines)  # receiver clock
        if int(head[31]) > 1:
            for _ in range(count):
                next(lines)
            continue
        current = {}
        rows = {}
        for index in range(count):
            satellite = head[41 + 3 * index : 44 + 3 * index]
            names = types[satellite[0]]
            fields = next(lines).split(" ", len(names))
            values = {}
            for name, field in zip(names, fields):
                if not field:
                    continue
                key = (satellite, name)
                if field[1:2] == "&":
                    order, levels = int(field[0]), [int(field[2:])]
                else:
                    order, levels = arcs[key]
                    levels = list(levels)
                    if len(levels) <= order:
                        levels.append(0)
                    levels[-1] = int(field)
                    for level in range(len(levels) - 2, -1, -1):
                        levels[level] += levels[level + 1]
                current[key] = (order, levels)
                values[name] = levels[0] / 1000
            rows[satellite] = values
        arcs = current
        yield rows


def main():
    source, target = sys.argv[1:]
    with open(source, "rb") as file:
        digest = hashlib.sha256(file.read()).hexdigest()
    if digest != INPUT_SHA256:
        raise SystemExit(f"{source}: SHA-256 {digest}")
    differences = defaultdict(list)
    for rows in epochs(source):
        for satellite, values in rows.items():
            if satellite[0] == "G" and values.get("C1C") and values.get("C1W"):
                differences[satellite].append(values["C1C"] - values["C1W"])
    means = {satellite: statistics.fmean(rows) for satellite, rows in differences.items()}
    receiver = statistics.fmean(means.values())
    records = []
    for satellite in sorted(means):
        prn = int(satellite[1:])
        c1w = (prn - 16.5) * 0.4
        biases = {
            "C1C": c1w + (means[satellite] - receiver) / C_M_NS,
            "C1W": c1w,
            "C2W": c1w * F1_OVER_F2_SQUARED,
        }
        for signal, value in biases.items():
            records.append(
                f" OSB  G{900 + prn} {satellite}           {signal}       "
                f"2026:133:00000 2026:134:00000 ns   {value:21.4f} {0.05:11.4f}"
            )
    lines = [
        f"%=BIA 1.00 TST 2026:138:00000 TST 2026:133:00000 2026:134:00000 A {len(records):08d}",
        "+FILE/REFERENCE",
        " DESCRIPTION        Sidereon test data",
        " OUTPUT             GPS code biases of one day from one receiver",
        " INPUT              BRUX00BEL_R_20261330000_01D_30S_MO.crx.gz, IGS",
        "-FILE/REFERENCE",
        "+BIAS/DESCRIPTION",
        " OBSERVATION_SAMPLING                             30",
        " PARAMETER_SPACING                              86400",
        " DETERMINATION_METHOD                    MEAN_CODE_DIFFERENCE",
        " BIAS_MODE                               ABSOLUTE",
        " TIME_SYSTEM                             G",
        " SATELLITE_CLOCK_REFERENCE_OBSERVABLES   G  C1W  C2W",
        "-BIAS/DESCRIPTION",
        "+BIAS/SOLUTION",
        "*BIAS SVN_ PRN STATION__ OBS1 OBS2 BIAS_START____ BIAS_END______ UNIT "
        "__ESTIMATED_VALUE____ _STD_DEV___",
        *records,
        "-BIAS/SOLUTION",
        "%=ENDBIA",
    ]
    with open(target, "w", encoding="ascii", newline="\n") as file:
        file.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
