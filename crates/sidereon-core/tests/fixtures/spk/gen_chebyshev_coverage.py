"""Generate chebyshev_coverage.bits: barycentric states of the type 2 and
type 3 test segments in `src/astro/spk.rs` at the coverage and record
boundaries and their neighbours.

The segments hold two 10 s records from 0 s, and their descriptor covers
-11 s through 25 s. Each epoch is J2000 TDB plus a day fraction whose seconds
are the last below a boundary, the boundary itself where a fraction reaches
it, and the first above. Next to 0 s these are the smallest subnormal
fractions.

jplephem 2.24, Skyfield's segment reader, evaluates record indices 0 through
n from the split date. Positions and type 2 rates are divided by `AU_KM`, and
type 3 velocities are multiplied by `DAY_S` first, as Skyfield 1.54 does.
jplephem refuses other indices. For those epochs inside the descriptor, the
CSPICE helper built from gen_chebyshev_coverage.c evaluates the summed
seconds or reports that CSPICE would read outside the segment.

Run: python gen_chebyshev_coverage.py path/to/gen_chebyshev_coverage
"""

import subprocess
import sys
from pathlib import Path
import struct

import jplephem
import numpy as np
import skyfield
from jplephem.spk import OutOfRangeError, Segment, S_PER_DAY, T0
from skyfield.constants import AU_KM, DAY_S

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "chebyshev_coverage.bits"

WORDS = {
    2: [5, 5, 1, 2, 3, -4, .5, -1, 7, 0, 0,
        15, 5, 10, -1, 0, 20, 2, 1, -3, 4, -2,
        0, 10, 11, 2],
    3: [5, 5, 1, 2, 3, -4, 5, .5, .1, .2, -.3, 0, 1, -1,
        15, 5, 10, 1, 20, -2, -5, 3, 1, 1, 2, -3, 4, .25,
        0, 10, 14, 2],
}
START_ET, STOP_ET = -11.0, 25.0
BOUNDARIES = [-11.0, -10.0, 0.0, 20.0, 25.0]


class Words:
    """DAF array access for one in-memory segment."""

    def __init__(self, words):
        self.words = np.array(words, dtype=np.float64)

    def read_array(self, start, end):
        return self.words[start - 1:end]

    map_array = read_array


def hexbits(value):
    return struct.pack(">d", float(value)).hex()


def around(boundary):
    """Day fractions just below, on (where one exists) and just above `boundary` s."""
    seconds = lambda fraction: fraction * S_PER_DAY
    fraction = boundary / S_PER_DAY
    while seconds(fraction) >= boundary:
        fraction = np.nextafter(fraction, -np.inf)
    while seconds(np.nextafter(fraction, np.inf)) < boundary:
        fraction = np.nextafter(fraction, np.inf)
    out = [fraction]
    fraction = np.nextafter(fraction, np.inf)
    if seconds(fraction) == boundary:
        out.append(fraction)
        while seconds(fraction) == boundary:
            fraction = np.nextafter(fraction, np.inf)
    out.append(fraction)
    return out


def fractions():
    smallest = np.nextafter(0.0, 1.0)
    out = []
    for boundary in BOUNDARIES:
        out.extend([-smallest, 0.0, smallest] if boundary == 0.0 else around(boundary))
    return [float(fraction) for fraction in out]


def jplephem_state(segment, fraction):
    if segment.data_type == 2:
        position, rates = segment.compute_and_differentiate(T0, fraction)
        return np.concatenate([position / AU_KM, rates / AU_KM])
    pv = segment.compute(T0, fraction)
    return np.concatenate([pv[:3] / AU_KM, pv[3:] * DAY_S / AU_KM])


def main():
    assert jplephem.__version__ == "2.24" and skyfield.__version__ == "1.54"
    helper = sys.argv[1]
    rows = []
    cspice_requests = []
    for data_type, words in WORDS.items():
        segment = Segment(
            Words(words), "TEST", (START_ET, STOP_ET, 301, 0, 1, data_type, 1, len(words))
        )
        for fraction in fractions():
            # The whole date is J2000, so the summed seconds are the fraction's.
            seconds = fraction * S_PER_DAY
            row = [str(data_type), hexbits(fraction)]
            if not START_ET <= seconds <= STOP_ET:
                rows.append(row + ["uncovered"])
                continue
            try:
                state = jplephem_state(segment, fraction)
            except OutOfRangeError:
                cspice_requests.append(f"{data_type} {hexbits(seconds)}")
                rows.append(row + ["cspice", len(cspice_requests) - 1])
                continue
            rows.append(row + ["jplephem"] + [hexbits(value) for value in state])

    cspice = subprocess.run(
        [helper], input="\n".join(cspice_requests) + "\n", capture_output=True,
        text=True, check=True,
    ).stdout.splitlines()
    assert len(cspice) == len(cspice_requests)
    lines = [
        f"# jplephem {jplephem.__version__} with Skyfield {skyfield.__version__} unit"
        " conversion; CSPICE N0067 SPKR02/SPKE02 and SPKR03/SPKE03 built with"
        " -O2 -ffp-contract=off -fno-fast-math",
        "# SPK type, day fraction after J2000 TDB, source, then XYZ in AU and XYZ"
        " velocity in AU/day. Binary64 fields are hexadecimal.",
    ]
    for row in rows:
        if row[2] == "cspice":
            fields = cspice[row[3]].split()
            assert fields[:2] == cspice_requests[row[3]].split()
            if fields[2:] == ["refused"]:
                row = row[:2] + ["refused"]
            else:
                row = row[:3] + fields[2:]
        lines.append(" ".join(row))
    OUTPUT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
