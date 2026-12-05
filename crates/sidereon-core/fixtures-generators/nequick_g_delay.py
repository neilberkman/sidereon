"""Galileo single-frequency group delay, issue 1.2, Eq. 202."""

import ctypes
import os
import struct
import sys
from fractions import Fraction
from pathlib import Path

import mpmath
from mpmath.libmp import to_rational


def intercepted_calls():
    ctypes.CDLL(None).portable_math_flush_counts()
    return dict(
        (name, int(count))
        for name, count in (
            line.split()
            for line in Path(os.environ["PORTABLE_MATH_COUNTS_FILE"]).read_text().splitlines()
        )
    )


def bits(value):
    return struct.pack(">d", float(value)).hex()


def delay_bits(tec, frequency):
    if tec == 0.0:
        return bits(tec)
    iv = mpmath.iv
    iv.prec = 256
    interval = iv.mpf(403 * 10**15) * tec / iv.mpf(float(frequency))**2
    # The enclosing endpoints must round to the same binary64 value.
    lower, upper = (bits(Fraction(*to_rational(endpoint))) for endpoint in interval._mpi_)
    if lower != upper:
        raise ValueError(f"ambiguous rounding for {tec=} and {frequency=}")
    return lower


def main():
    rows = []
    before = intercepted_calls()
    for line in sys.stdin:
        fields = line.split()
        if fields[0] != "tec":
            continue
        name = fields[1]
        tec = struct.unpack(">d", bytes.fromhex(fields[-1]))[0]
        extra_frequencies = {
            "high_1": ("1e160", "1e170", "1e300"),
            "short_low_flux": ("1e-150",),
            "colocated": ("5e-324",),
        }
        for frequency in ("1575420000", *extra_frequencies.get(name, ())):
            rows.append(f"{name} {frequency} {delay_bits(tec, frequency)}")
    after = intercepted_calls()
    counts = {name: after[name] - before.get(name, 0) for name in after}
    calls = ", ".join(f"{name}={count}" for name, count in sorted(counts.items()) if count)
    print(f"# Galileo issue 1.2, Eq. 202; mpmath {mpmath.__version__}, 256 bits")
    print(f"# Intercepted libm calls: {calls or 'none'}")
    print("# Case, frequency (Hz), nearest binary64 delay (m)")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
