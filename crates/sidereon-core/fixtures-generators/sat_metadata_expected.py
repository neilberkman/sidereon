#!/usr/bin/env python3
"""Count and tabulate an IGS satellite metadata SINEX file.

Prints the numbers `tests/sat_metadata.rs` expects of the pinned public file:
the rows of each block, the satellites of each constellation, the lines of
the blocks kept as written, the SVN on every GPS PRN at given epochs, the
GLONASS slots and channels at an epoch, and the number of changes of SVN
behind a PRN for each constellation.

It reads the file by the columns of the IGS Satellite Metadata File
Description 1.10 (doi:10.57677/metadata-sinex) and shares no code with the
crate. Epochs are compared as text: `YYYY:DDD:SSSSS` is fixed-width, so text
order is time order, and the all-zero epoch is an open end.

Usage:
    python3 sat_metadata_expected.py igs_satellite_metadata.snx [EPOCH ...]

Each EPOCH is `YYYY:DDD:SSSSS`; the default epochs are the ones the tests use.
"""

import collections
import sys

OPEN = "0000:000:00000"
DEFAULT_EPOCHS = [
    "1998:001:00000",
    "2019:100:00000",
    "2026:001:00000",
    "2026:154:00000",
    "2026:345:52596",
]


def read(path):
    with open(path, newline="", encoding="ascii") as handle:
        lines = [line.rstrip("\r\n") for line in handle]
    rows = collections.defaultdict(list)
    spans = []
    block = None
    for number, line in enumerate(lines, 1):
        if line.startswith("+"):
            block = line[1:].split()[0]
            start = number
        elif line.startswith("-"):
            spans.append((block, start, number - start - 1))
            block = None
        elif line[:1] == " " and block is not None and line.strip():
            rows[block].append(line)
    return rows, spans


def held(rows, epoch):
    return [row for row in rows if row[1] <= epoch and (row[2] == OPEN or epoch < row[2])]


def main():
    path = sys.argv[1]
    epochs = sys.argv[2:] or DEFAULT_EPOCHS
    rows, spans = read(path)

    print("rows per block")
    for block, _, _ in spans:
        if block.startswith("SATELLITE/"):
            print(f"  {block} {len(rows[block])}")
    print("lines of the other blocks (name, title line, lines)")
    for block, start, count in spans:
        if not block.startswith("SATELLITE/"):
            print(f"  {block} {start} {count}")

    systems = collections.Counter(row[1] for row in rows["SATELLITE/IDENTIFIER"])
    print("satellites per constellation")
    for letter in "GRECJI":
        print(f"  {letter} {systems[letter]}")

    # (SVN, Valid_From, Valid_To, value)
    prn = [(row[1:5], row[6:20], row[21:35], row[36:39]) for row in rows["SATELLITE/PRN"]]
    channel = [
        (row[1:5], row[6:20], row[21:35], int(row[36:39]))
        for row in rows["SATELLITE/FREQUENCY_CHANNEL"]
    ]

    for epoch in epochs:
        print(f"at {epoch}")
        gps = sorted((row[3], row[0]) for row in held(prn, epoch) if row[3][0] == "G")
        print(f"  GPS PRNs {len(gps)}")
        print("  GPS SVN numbers in PRN order", [int(svn[1:]) for _, svn in gps])
        glonass = sorted((row[3], row[0]) for row in held(prn, epoch) if row[3][0] == "R")
        channels = {row[0]: row[3] for row in held(channel, epoch)}
        print(f"  GLONASS slots {len(glonass)}")
        print("  GLONASS channel by slot", [(slot, channels.get(svn)) for slot, svn in glonass])

    history = collections.defaultdict(list)
    for svn, start, end, name in prn:
        history[name].append((start, end, svn))
    changes = collections.Counter()
    for name, assignments in history.items():
        assignments.sort()
        for before, after in zip(assignments, assignments[1:]):
            if before[2] != after[2]:
                changes[name[0]] += 1
    print("changes of SVN behind a PRN, whole file")
    for letter in "GRECJI":
        print(f"  {letter} {changes[letter]}")
    print(f"  total {sum(changes.values())}")


if __name__ == "__main__":
    main()
