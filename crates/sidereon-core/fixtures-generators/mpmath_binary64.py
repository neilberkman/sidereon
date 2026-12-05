"""Intervals enclosing normal binary64 arithmetic and elementary functions."""

import ctypes
import math
import os
from pathlib import Path

import mpmath as mp


mp.iv.dps = 60
EPS = mp.iv.mpf(2) ** -53
SIGNED_UNIT = mp.iv.mpf([-1, 1])
ROUNDING = 1 + SIGNED_UNIT * EPS
TRIG_ROUNDING = SIGNED_UNIT * 2 * EPS
TRANSCENDENTAL_ROUNDING = 1 + SIGNED_UNIT * 4 * EPS


class Rounded:
    def __init__(self, value):
        self.value = value.value if isinstance(value, Rounded) else mp.iv.mpf(value)

    def __add__(self, other):
        return Rounded((self.value + Rounded(other).value) * ROUNDING)

    def __sub__(self, other):
        return Rounded((self.value - Rounded(other).value) * ROUNDING)

    def __mul__(self, other):
        return Rounded((self.value * Rounded(other).value) * ROUNDING)

    def __truediv__(self, other):
        return Rounded((self.value / Rounded(other).value) * ROUNDING)

    def __abs__(self):
        return Rounded(abs(self.value))

    def sin(self):
        return Rounded(mp.iv.sin(self.value) + TRIG_ROUNDING)

    def cos(self):
        return Rounded(mp.iv.cos(self.value) + TRIG_ROUNDING)

    def exp(self):
        return Rounded(mp.iv.exp(self.value) * TRANSCENDENTAL_ROUNDING)

    def pow(self, exponent):
        return Rounded(self.value ** exponent * TRANSCENDENTAL_ROUNDING)

    def floor_at(self, lower):
        return self.clamp(lower, math.inf)

    def clamp(self, lower, upper):
        low = min(max(self.value.a, lower), upper)
        high = min(max(self.value.b, lower), upper)
        return Rounded(mp.iv.mpf([low, high]))

    def endpoints(self):
        return (
            math.nextafter(float(self.value.a), -math.inf),
            math.nextafter(float(self.value.b), math.inf),
        )


def intercepted_calls():
    flush = ctypes.CDLL(None).portable_math_flush_counts
    flush.restype = None
    flush()
    lines = Path(os.environ["PORTABLE_MATH_COUNTS_FILE"]).read_text().splitlines()
    return {name: int(count) for name, count in map(str.split, lines)}
