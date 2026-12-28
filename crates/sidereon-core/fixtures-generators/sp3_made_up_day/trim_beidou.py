#!/usr/bin/env python3
"""Write the first two hours of C08 and C14 of the made-up day as a fuzz corpus file.

The header still lists all satellites, and its unused satellite slots are filled with
` 00` instead of `  0`, as some centers write them.

    python3 trim_beidou.py ../../tests/fixtures/sp3 ../../../../fuzz/corpus
"""

import sys
from pathlib import Path

SOURCE = "made_up_day_20201770000_01D_05M.sp3"
OUTPUT = "valid-made-up-bds-trim.sp3"
EPOCHS = 24


def main():
    lines = (Path(sys.argv[1]) / SOURCE).read_text().splitlines()
    kept, epochs = [], 0
    for line in lines:
        if line.startswith("#dP"):
            line = line[:32] + f"{EPOCHS:7d}" + line[39:]
        elif line.startswith("+ "):
            line = line[:9] + line[9:].replace("  0", " 00")
        elif line.startswith("*"):
            epochs += 1
            if epochs > EPOCHS:
                break
        elif line.startswith("P") and line[1:4] not in ("C08", "C14"):
            continue
        kept.append(line)
    text = "\n".join(kept) + "\nEOF\n"
    for target in ("sp3_parse", "sp3_round_trip"):
        (Path(sys.argv[2]) / target / OUTPUT).write_text(text)


if __name__ == "__main__":
    main()
