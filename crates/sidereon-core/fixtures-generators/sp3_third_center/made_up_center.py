#!/usr/bin/env python3
"""Write the made-up third center of the three-center SP3 merge tests.

The records are those of the IGS final combination for eight GPS satellites, each moved
by a made-up displacement of 15 mm and with a made-up clock offset of 17 ns plus up to
0.05 ns. The result is no product of any analysis center.

    python3 made_up_center.py ../../tests/fixtures/sp3
"""

import math
import sys
from pathlib import Path

SOURCE = "IGS0OPSFIN_20261200945_02H30M_15M_ORB.SP3"
OUTPUT = "made_up_center_20261200945_02H30M_15M.sp3"
EPOCHS = 11
SATELLITES = ["G02", "G03", "G04", "G05", "G09", "G17", "G25", "G31"]


def main():
    folder = Path(sys.argv[1])
    lines = (folder / SOURCE).read_text().splitlines()
    out = []
    epoch = -1
    plus = 0
    for line in lines:
        if line.startswith("#c"):
            line = line[:32] + f"{EPOCHS:7d}" + line[39:56] + " TST"
        elif line.startswith("++"):
            values = "  2" * len(SATELLITES) if plus < 10 else ""
            line = "++       " + (values + "  0" * 17)[:51]
            plus = 10
        elif line.startswith("+"):
            names = "".join(SATELLITES) if plus == 0 else ""
            count = f"+  {len(SATELLITES):3d}   " if plus == 0 else "+        "
            line = count + (names + "  0" * 17)[:51]
            plus += 1
        elif line.startswith("/*"):
            line = ""
            if not any(entry.startswith("/*") for entry in out):
                out += [
                    "/* MADE-UP CENTER: THE IGS FINAL COMBINATION WITH MADE-UP",
                    "/* DISPLACEMENTS AND CLOCK OFFSETS. NOT A PRODUCT OF ANY",
                    "/* ANALYSIS CENTER.",
                    "/*",
                ]
            continue
        elif line.startswith("*"):
            epoch += 1
        elif line.startswith("P"):
            if line[1:4] not in SATELLITES:
                continue
            number = int(line[2:4])
            azimuth = 2.1 * number + 0.7 * epoch
            height = math.sin(1.3 * number + 0.4 * epoch)
            level = math.sqrt(1.0 - height * height)
            step = [level * math.cos(azimuth), level * math.sin(azimuth), height]
            values = [float(line[4 + 14 * axis : 18 + 14 * axis]) for axis in range(3)]
            clock = float(line[46:60]) + 0.017 + 0.00005 * math.cos(0.9 * number + epoch)
            line = (
                line[:4]
                + "".join(f"{value + 1.5e-5 * part:14.6f}" for value, part in zip(values, step))
                + f"{clock:14.6f}"
                + line[60:73]
            )
        out.append(line.rstrip() if line[:1] in "PE" else line)
    (folder / OUTPUT).write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
