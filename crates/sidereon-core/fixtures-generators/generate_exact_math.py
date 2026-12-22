#!/usr/bin/env python3
"""Tables and reference values of the exact arithmetic module (mpmath).

Run from the repository root with mpmath 1.4.1:

    python3 crates/sidereon-core/fixtures-generators/generate_exact_math.py tables
    python3 crates/sidereon-core/fixtures-generators/generate_exact_math.py reference

`tables` writes `src/astro/math/exact/tables.rs`: the constants, the function
tables and the polynomials of the normal tail, and checks the approximation
bounds stated in that module.

`reference` writes `tests/fixtures/exact_math_mpmath.json`. The arguments come
from SplitMix64 streams that the Rust test repeats, so the file holds no
arguments: it holds one SHA-256 digest per block of 1,000 arguments over the
function values rounded to 300 bits. Equal digests mean that the test's own
reference equals mpmath in all 300 bits of all values of the block. Arguments
whose function value lies unusually close to a midpoint of two doubles are
listed in full, with the correctly rounded double.
"""

import argparse
import hashlib
import json
import math
import struct
from multiprocessing import Pool
from pathlib import Path
from statistics import NormalDist

import mpmath as mp

HERE = Path(__file__).resolve().parent
CRATE = HERE.parent
TABLES = CRATE / "src/astro/math/exact/tables.rs"
FIXTURE = CRATE / "tests/fixtures/exact_math_mpmath.json"
MPMATH_VERSION = "1.4.1"
MASK = (1 << 64) - 1
U = mp.mpf(2) ** -53


# --- Tables ---------------------------------------------------------------


def bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def hexed(x):
    value = f"{bits(x):016x}"
    return "0x" + "_".join(value[i:i + 4] for i in range(0, 16, 4))


def words(value, count):
    """`value` as `count` doubles, each the nearest to what is left."""
    out = []
    for _ in range(count):
        out.append(float(value))
        value -= mp.mpf(out[-1])
    return out


def leading(value, lsb):
    """The multiple of 2^lsb nearest to `value`."""
    return float(mp.nint(value * mp.mpf(2) ** -lsb) * mp.mpf(2) ** lsb)


def pair(value):
    high, low = words(value, 2)
    return f"dd({hexed(high)}, {hexed(low)})"


def limbs(value, exponent, count):
    """`value * 2^-exponent` in [1/2, 1) as little-endian 64-bit limbs."""
    scaled = int(mp.floor(value * mp.mpf(2) ** (64 * count - exponent)))
    assert scaled >> (64 * count - 1) == 1
    return [(scaled >> (64 * i)) & MASK for i in range(count)]


def tail_derivatives(center, order):
    """Taylor coefficients at `center` of R(x) = Q(x) exp(x^2/2).

    R' = x R - 1/sqrt(2 pi), and R^(n+1) = x R^(n) + n R^(n-1) for n >= 1. The
    recurrence cancels, so it runs with 3,000 bits.
    """
    with mp.workprec(3000):
        c = mp.mpf(center)
        values = [mp.erfc(c / mp.sqrt(2)) / 2 * mp.exp(c * c / 2)]
        values.append(c * values[0] - 1 / mp.sqrt(2 * mp.pi))
        for n in range(1, order):
            values.append(c * values[n] + n * values[n - 1])
        return [v / mp.factorial(n) for n, v in enumerate(values)]


def chebyshev_economize(taylor, degree):
    """The Chebyshev truncation to `degree` on [-1, 1] and a bound of its error."""
    n = len(taylor)
    # x^k in Chebyshev polynomials: 2^(1-k) sum_j C(k, j) T_(k-2j).
    cheb = [mp.mpf(0)] * n
    for k, a in enumerate(taylor):
        for j in range(k // 2 + 1):
            weight = mp.binomial(k, j) * mp.mpf(2) ** (1 - k)
            if k - 2 * j == 0:
                weight /= 2
            cheb[k - 2 * j] += a * weight
    error = sum(abs(c) for c in cheb[degree + 1:])
    # Back to monomials.
    previous, current = [mp.mpf(1)], [mp.mpf(0), mp.mpf(1)]
    out = [mp.mpf(0)] * (degree + 1)
    out[0] += cheb[0]
    out[1] += cheb[1]
    for k in range(2, degree + 1):
        following = [mp.mpf(0)] + [2 * v for v in current]
        for i, v in enumerate(previous):
            following[i] -= v
        previous, current = current, following
        for i, v in enumerate(current):
            out[i] += cheb[k] * v
    return out, error


TAIL_DEGREE = 18
TAIL_PAIRS = 11


def tail_intervals():
    """(center, half width) of the 16 intervals of [0, 1) and of each octave to 64."""
    out = [(mp.mpf(2 * i + 1) / 32, mp.mpf(1) / 32) for i in range(16)]
    for octave in range(6):
        half = mp.mpf(2) ** (octave - 5)
        out += [(mp.mpf(2) ** octave + (2 * i + 1) * half, half) for i in range(16)]
    return out


def tail_table():
    rows, worst, ratio = [], mp.mpf(0), mp.mpf(0)
    for center, half in tail_intervals():
        order = 60
        taylor = [v * half ** n for n, v in enumerate(tail_derivatives(center, order))]
        # |R^(n)(x)| / n! <= int t^n exp(-x t - t^2/2) dt / (n! sqrt(2 pi)) falls
        # with x, so the coefficient bound at the left end covers the remainder.
        left = tail_derivatives(center - half, order + 1)
        remainder = abs(left[order + 1]) * half ** (order + 1)
        economized, error = chebyshev_economize(taylor, TAIL_DEGREE)
        smallest = tail_derivatives(center + half, 1)[0]
        worst = max(worst, (error + remainder) / smallest)
        ratio = max(ratio, sum(abs(v) for v in economized[1:]) / abs(economized[0]))
        rows.append((economized[:TAIL_PAIRS], economized[TAIL_PAIRS:]))
    return rows, worst, ratio


def nearest_multiple(step, count):
    """A lower bound of |k step - m| over integers m and 0 < k <= count.

    For the convergent denominators q_n of `step`, ||k step|| >= ||q_n step||
    for every 0 < k < q_(n+1).
    """
    previous, current = (1, 0), (int(mp.floor(step)), 1)
    rest = step - mp.floor(step)
    while True:
        partial = int(mp.floor(1 / rest))
        rest = 1 / rest - partial
        following = (partial * current[0] + previous[0], partial * current[1] + previous[1])
        if following[1] > count:
            return abs(current[1] * step - current[0])
        previous, current = current, following


def nearest_quarter_turn():
    """A lower bound of |x - k pi/2|, k != 0, over the double-doubles |x| <= 2^30.

    With `hi` in [2^e, 2^(e+1)), `hi` alone stays at some distance d. Where
    |lo| < d/2, x stays at d/2. Any other `lo` in [2^j, 2^(j+1)) makes x a
    multiple of 2^(j-52), with j >= log2(d) - 2.
    """
    def distance(grid, count):
        scale = mp.mpf(2) ** -grid
        return nearest_multiple(mp.pi / 2 * scale, count) / scale

    smallest = mp.inf
    for e in range(0, 31):
        count = int(mp.floor(2 ** (e + 1) / (mp.pi / 2))) + 1
        alone = distance(e - 52, count)
        smallest = min(smallest, alone / 2)
        for j in range(int(mp.floor(mp.log(alone, 2))) - 2, e - 52):
            smallest = min(smallest, distance(j - 52, count))
    return smallest


def write_tables(path):
    mp.mp.prec = 6000
    ln2, pi = mp.log(2), mp.pi
    lines = [
        "//! Constants of the exact arithmetic, written by",
        "//! `fixtures-generators/generate_exact_math.py tables`.",
        "",
        "use super::dd::Dd;",
        "",
        "const fn dd(hi: u64, lo: u64) -> Dd {",
        "    Dd::new(f64::from_bits(hi), f64::from_bits(lo))",
        "}",
        "",
        "const fn row(c: u64, l1: u64, l2: u64, l3: u64) -> [f64; 4] {",
        "    [",
        "        f64::from_bits(c),",
        "        f64::from_bits(l1),",
        "        f64::from_bits(l2),",
        "        f64::from_bits(l3),",
        "    ]",
        "}",
        "",
    ]
    notes = []

    def scalar(name, value, doc):
        lines.extend([f"/// {doc}", f"pub(super) const {name}: f64 = f64::from_bits({hexed(value)});"])

    def constant(name, value, doc):
        lines.extend([f"/// {doc}", f"pub(super) const {name}: Dd = {pair(value)};"])

    def table(name, kind, rows, doc, attributes=()):
        lines.extend(["", f"/// {doc}", *attributes, f"pub(super) static {name}: [{kind}; {len(rows)}] = ["])
        lines.extend(f"    {row}," for row in rows)
        lines.append("];")

    # exp: x = k ln2/128 + r.
    step = ln2 / 128
    e1 = leading(step, -42)
    e2, e3 = words(step - mp.mpf(e1), 2)
    notes.append(("exp reduction, relative error of the three constants",
                  abs(step - mp.mpf(e1) - mp.mpf(e2) - mp.mpf(e3)) / step))
    scalar("EXP_INVERSE_STEP", float(1 / step), "`128 / ln 2`.")
    scalar("EXP_STEP_1", e1, "`ln 2 / 128` to a multiple of `2^-42`.")
    scalar("EXP_STEP_2", e2, "The next 53 bits of `ln 2 / 128`.")
    scalar("EXP_STEP_3", e3, "The 53 bits after those.")

    # ln: e ln2 + L_i.
    l1 = leading(ln2, -42)
    l2, l3 = words(ln2 - mp.mpf(l1), 2)
    scalar("LN2_1", l1, "`ln 2` to a multiple of `2^-42`.")
    scalar("LN2_2", l2, "The next 53 bits of `ln 2`.")
    scalar("LN2_3", l3, "The 53 bits after those.")

    # sin, cos: x = K pi/512 + r.
    s1, s2, s3, s4 = words(pi / 512, 4)
    scalar("SIN_INVERSE_STEP", float(512 / pi), "`512 / pi`.")
    scalar("SIN_STEP_1", s1, "`pi / 512` in four doubles.")
    scalar("SIN_STEP_2", s2, "Second double of `pi / 512`.")
    scalar("SIN_STEP_3", s3, "Third double of `pi / 512`.")
    scalar("SIN_STEP_4", s4, "Fourth double of `pi / 512`.")

    constant("PI", pi, "`pi`.")
    constant("HALF_PI", pi / 2, "`pi / 2`.")
    constant("SQRT_TWO_PI", mp.sqrt(2 * pi), "`sqrt(2 pi)`.")
    constant("INVERSE_SQRT_TWO_PI", 1 / mp.sqrt(2 * pi), "`1 / sqrt(2 pi)`.")
    for n in (3, 5, 6, 7, 24, 120):
        constant(f"ONE_OVER_{n}", mp.mpf(1) / n, f"`1/{n}`.")

    table("EXP_TABLE", "Dd", [pair(mp.mpf(2) ** (mp.mpf(j) / 128)) for j in range(128)],
          "`2^(j/128)`.")
    table("EXP_M1_TABLE", "Dd",
          [pair(mp.expm1(ln2 * j / 128)) for j in range(-64, 65)],
          "`2^(j/128) - 1` for `j` from -64 to 64.")

    rows, widest, farthest = [], mp.mpf(0), mp.mpf(0)
    low, high = mp.mpf(float.fromhex("0x1.6a09e667f3bccp-1")), mp.sqrt(2) * (1 + U)
    for i in range(181, 363):
        a, b = max(mp.mpf(i) / 256, low), min(mp.mpf(i + 1) / 256, high)
        c = mp.mpf(1) if i in (255, 256) else mp.nint(2048 * 2 / (a + b)) / 2048
        r = max(abs(c * a - 1), abs(c * b - 1))
        widest = max(widest, r)
        logarithm = -mp.log(c)
        if i not in (255, 256):
            nearest = min(abs(mp.log(a)), abs(mp.log(b)))
            farthest = max(farthest, r * r / 2 / nearest)
        first = leading(logarithm, -42)
        second, third = words(logarithm - mp.mpf(first), 2)
        rows.append("row(" + ", ".join(hexed(v) for v in (float(c), first, second, third)) + ")")
    notes.append(("ln, largest |r|", widest))
    notes.append(("ln, largest r^2/2 against |ln x| off the center", farthest))
    table("LN_TABLE", "[f64; 4]", rows,
          "`c` near `256/(i + 1/2)` and `-ln c` in three doubles, for `i` from 181 to 362.",
          ["#[rustfmt::skip]"])

    table("SIN_TABLE", "Dd", [pair(mp.sin(pi * j / 512)) for j in range(257)],
          "`sin(j pi/512)`.")
    table("ATAN_TABLE", "Dd", [pair(mp.atan(mp.mpf(j) / 256)) for j in range(257)],
          "`atan(j/256)`.")

    tail, worst, ratio = tail_table()
    assert worst < mp.mpf(2) ** -113, mp.nstr(mp.log(worst, 2), 8)
    notes.append(("normal tail, relative error of the polynomials", worst))
    notes.append(("normal tail, largest non-constant part", ratio))
    table("TAIL_LEADING", f"[Dd; {TAIL_PAIRS}]",
          ["[\n" + "".join(f"        {pair(v)},\n" for v in row[0]) + "    ]" for row in tail],
          "Low coefficients of `Q(x) exp(x^2/2)` on the intervals of the normal tail.")
    table("TAIL_TRAILING", f"[f64; {TAIL_DEGREE + 1 - TAIL_PAIRS}]",
          ["[\n" + "".join(f"        f64::from_bits({hexed(float(v))}),\n" for v in row[1]) + "    ]"
           for row in tail],
          "The other coefficients of `Q(x) exp(x^2/2)`.")

    # 1/2 - Q(x) = x/sqrt(2 pi) sum_n (-x^2/2)^n / (n! (2n + 1)), for x^2/2 <= 1/8.
    central = [mp.mpf(-1) ** n / (mp.factorial(n) * (2 * n + 1)) for n in range(18)]
    omitted = mp.mpf(8) ** -18 / (mp.factorial(18) * 37)
    assert omitted < mp.mpf(2) ** -111
    notes.append(("normal center, omitted part of the series", omitted))
    table("CENTRAL_LEADING", "Dd", [pair(v) for v in central[:10]],
          "`(-1)^n / (n! (2n + 1))` for `n` below 10.")
    table("CENTRAL_TRAILING", "f64", [f"f64::from_bits({hexed(float(v))})" for v in central[10:]],
          "`(-1)^n / (n! (2n + 1))` for `n` from 10 to 17.")

    for name, value, exponent in (("HALF_PI_LIMBS", pi / 2, 1), ("LN2_LIMBS", ln2, 0)):
        table(name, "u64", [f"0x{v:016x}" for v in limbs(value, exponent, 40)],
              f"`{'pi/2' if exponent else 'ln 2'}` times `2^{2560 - exponent}`, low limb first.")
    nearest = nearest_quarter_turn()
    assert nearest > mp.mpf(2) ** -150
    notes.append(("smallest distance of a double-double from a multiple of pi/2", nearest))
    path.write_text("\n".join(lines) + "\n")
    for name, value in notes:
        print(f"{name}: {mp.nstr(value, 6)} = 2^{mp.nstr(mp.log(value, 2), 7)}")


# --- Reference values -----------------------------------------------------


class Stream:
    """SplitMix64, and arguments made of its output with binary64 operations."""

    def __init__(self, seed):
        self.state = seed

    def next(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return z ^ (z >> 31)

    def unit(self):
        return float(self.next() >> 11) * 2.0 ** -53

    def low(self, hi, plain):
        """Appends a random low part, or none for `plain`."""
        fraction = self.unit() - 0.5
        if plain or hi == 0.0:
            return hi, 0.0
        lo = fraction * math.ldexp(1.0, math.frexp(hi)[1] - 53)
        s = hi + lo
        return s, lo - (s - hi)

    def uniform(self, a, b, plain):
        return self.low(a + (b - a) * self.unit(), plain)

    def power(self, first, last, plain):
        """Magnitude in [2^first, 2^last)."""
        exponent = first + self.next() % (last - first)
        return self.low(math.ldexp(1.0 + self.unit(), exponent), plain)

    def signed(self, first, last, plain):
        hi, lo = self.power(first, last, plain)
        return (-hi, -lo) if self.next() & 1 else (hi, lo)


def near(center, pair_value):
    """`center + hi + lo` as a normalized pair."""
    hi, lo = pair_value
    s = center + hi
    v = s - center
    e = (center - (s - v)) + (hi - v)
    t = e + lo
    r = s + t
    return r, t - (r - s)


def arguments(name, stream, index):
    """The arguments number `index`: pairs, or an integer for the exponent."""
    plain = index % 4 == 0
    kind = index // 4 % 3
    s = stream
    if name in ("exp", "exp_m1", "sinh", "cosh"):
        return [s.uniform(-620.0, 620.0, plain) if kind == 0 else s.signed(-60, 9, plain)]
    if name == "ln":
        return [[lambda: s.power(-900, 899, plain), lambda: s.uniform(0.5, 2.0, plain),
                 lambda: near(1.0, s.signed(-60, -2, plain))][kind]()]
    if name == "ln_1p":
        return [[lambda: s.uniform(-1.0, 1.0, plain), lambda: s.signed(-100, -1, plain),
                 lambda: s.power(0, 899, plain)][kind]()]
    if name == "pow":
        if kind == 0:
            return [s.power(-20, 20, plain), s.uniform(-40.0, 40.0, plain)]
        return [s.uniform(0.5, 2.0, plain), s.uniform(-600.0, 600.0, plain)]
    if name == "powi":
        return [s.signed(-20, 20, plain), s.next() % 61 - 30]
    if name in ("sin", "cos"):
        if kind == 0:
            return [s.uniform(-10.0, 10.0, plain)]
        if kind == 1:
            return [s.signed(-30, 30, plain)]
        k = float(s.next() % (1 << (index % 30)))
        return [s.low(k * float.fromhex("0x1.921fb54442d18p0"), plain)]
    if name == "atan2":
        if kind == 0:
            return [s.uniform(-1.0, 1.0, plain), s.uniform(-1.0, 1.0, plain)]
        return [s.signed(-30, 30, plain), s.signed(-30, 30, plain)]
    if name in ("asin", "acos"):
        if kind == 0:
            return [s.uniform(-1.0, 1.0, plain)]
        if kind == 1:
            return [s.signed(-60, -1, plain)]
        return [near(1.0 if index & 1 else -1.0,
                     (lambda v: (-v[0], -v[1]) if index & 1 else v)(s.power(-60, -1, plain)))]
    if name == "tanh":
        return [s.uniform(-30.0, 30.0, plain) if kind == 0 else s.signed(-60, 8, plain)]
    if name == "asinh":
        return [s.signed(-60, 100, plain)]
    if name == "normal_tail":
        return [s.uniform(-35.0, 35.0, plain) if kind == 0 else s.signed(-60, 5, plain)]
    if name == "ln_normal_tail":
        return [[lambda: s.uniform(-35.0, 35.0, plain), lambda: s.signed(-60, 5, plain),
                 lambda: s.power(5, 399, plain)][kind]()]
    if name == "normal_tail_inverse":
        return [[lambda: s.power(-890, -1, plain), lambda: s.uniform(0.0, 1.0, plain),
                 lambda: near(0.5, s.signed(-80, -3, plain))][kind]()]
    raise ValueError(name)


def tail(x):
    return mp.erfc(x / mp.sqrt(2)) / 2


def ln_tail(x):
    if x < 30:
        return mp.log1p(-tail(-x)) if x < 0 else mp.log(tail(x))
    # erfc(z) = exp(-z^2) U(1/2, 1/2, z^2) / sqrt(pi).
    half_square = x * x / 2
    return mp.log(mp.hyperu(0.5, 0.5, half_square) / (2 * mp.sqrt(mp.pi))) - half_square


def tail_inverse(p):
    if p > mp.mpf(1) / 2:
        return -tail_inverse(1 - p)
    if p == mp.mpf(1) / 2:
        return mp.mpf(0)
    if p > 0.45:
        x = (mp.mpf(1) / 2 - p) * mp.sqrt(2 * mp.pi)
    else:
        x = -mp.mpf(NormalDist().inv_cdf(float(p)))
    for _ in range(60):
        step = (tail(x) - p) * mp.sqrt(2 * mp.pi) * mp.exp(x * x / 2)
        step += x * step * step / 2
        x += step
        if abs(step) < abs(x) * mp.mpf(2) ** (-mp.mp.prec // 2):
            return x
    raise ArithmeticError(p)


FUNCTIONS = {
    "exp": mp.exp, "exp_m1": mp.expm1, "ln": mp.log, "ln_1p": mp.log1p,
    "pow": mp.power, "powi": lambda x, n: x ** n, "sin": mp.sin, "cos": mp.cos,
    "atan2": mp.atan2, "asin": mp.asin, "acos": mp.acos, "sinh": mp.sinh, "cosh": mp.cosh,
    "tanh": mp.tanh, "asinh": mp.asinh, "normal_tail": tail, "ln_normal_tail": ln_tail,
    "normal_tail_inverse": tail_inverse,
}
COUNT, BLOCK, DIGEST_BITS = 20_000, 1_000, 300

# Arguments whose exact results lie next to a midpoint of two doubles, the closest
# ones among the worst cases that CORE-MATH lists for its tests.
CORE_MATH = "8ef826f58b17e1577fcd0d2ed139fdd3d2739549"
HARD_CASES = {
    "exp": [
        "-0x1.12d31a20fb38bp+5",
        "0x1.accfbe46b4ef0p-1",
        "0x1.6a4d1af9cc989p-8",
        "0x1.e5ba92aa9b1efp-20",
        "0x1.282aae3169ee7p-20",
        "0x1.8ae823850230bp-5",
        "0x1.273c188aa7b14p+2",
        "-0x1.02393d5976769p+1",
        "-0x1.c507ca55367e4p-15",
        "0x1.005ae04256babp-1",
        "0x1.a02a866632735p-12",
        "0x1.d0c9d5bd3eadcp-17",
    ],
    "exp_m1": [
        "0x1.274bbf1efb1a2p-10",
        "0x1.51fce10251a48p-16",
        "-0x1.555b5316cb345p-17",
        "-0x1.d8db2b4e24465p-14",
        "-0x1.89a8c886e52f4p-10",
        "0x1.ef88480a44681p-9",
        "0x1.4297ec53f6b7fp-1",
        "-0x1.82b5dfaf59b4cp-2",
        "-0x1.789d025948efap-2",
        "-0x1.7b826def157b0p-9",
        "0x1.aca7ae8da5a7bp+0",
        "-0x1.483db127bbf8fp-9",
    ],
    "ln": [
        "0x1.fd15daa6ce332p+732",
        "0x1.be87838f1a47cp+774",
        "0x1.b7f71a488641ap+340",
        "0x1.6b3d29c0f9e6ep+543",
        "0x1.d6a413a59c7eap+502",
        "0x1.ad9cb1932cb03p+480",
        "0x1.1f19ae6db054ep+193",
        "0x1.5996e62e5753fp+186",
        "0x1.bbdf7dd7ac127p+331",
        "0x1.f2382637c71c2p+460",
        "0x1.d3da559aa99f5p+63",
        "0x1.6ab13075e3f2dp+457",
    ],
    "ln_1p": [
        "0x1.fd15daa6ce332p+732",
        "0x1.be87838f1a47cp+774",
        "0x1.b7f71a488641ap+340",
        "0x1.d6a413a59c7eap+502",
        "0x1.ad9cb1932cb03p+480",
        "0x1.5996e62e5753fp+186",
        "0x1.bbdf7dd7ac127p+331",
        "0x1.6ab13075e3f2dp+457",
        "0x1.dd6cee1a13ad7p+264",
        "0x1.123add2cfe736p+359",
        "0x1.6fda0b1009a70p+488",
        "0x1.b4870d2098262p+477",
    ],
    "sin": [
        "0x1.d98c4c612718dp-1",
        "0x1.3ed15577189e6p+9",
        "0x1.b45a64d1a44fbp+16",
        "0x1.ba2d809acd0a5p-17",
        "0x1.f575a6f14c8a1p+12",
        "0x1.803af6f1aa7edp-17",
        "0x1.3aba41b17b6edp-17",
        "0x1.56528834cf632p+17",
        "0x1.73502c736f407p+17",
        "0x1.004edcae1c648p+6",
        "0x1.a743d020a537cp-20",
        "0x1.d037cb27ee6dfp-3",
    ],
    "cos": [
        "0x1.34ec2f9fc9c00p+1",
        "0x1.bbc2483be7d7fp+16",
        "0x1.6f3480d49a5e9p+15",
        "0x1.6b8a6273d7c21p+0",
        "0x1.8652311819d81p+28",
        "0x1.a9f7d9c0991a2p+28",
        "0x1.16e534ee36580p-4",
        "0x1.45f8d04ed5f97p+28",
        "0x1.2842c0b84f504p+8",
        "0x1.e08483e377304p+1",
        "0x1.f849414ea93b6p-6",
        "0x1.7314bd6f7a669p+22",
    ],
    "asin": [
        "0x1.f317ce4e1019dp-7",
        "0x1.2231aea708e6ep-14",
        "0x1.3217783d70d1dp-14",
        "0x1.9a15c667f5cb6p-17",
        "0x1.9d34dd7faad08p-5",
        "0x1.af2a09dd5382fp-11",
        "0x1.f04242b4136e5p-11",
        "0x1.ba7275b7bfb15p-13",
        "0x1.8aec56b25bdf1p-7",
        "0x1.57c61ad53bc2cp-7",
        "0x1.1ed06d50f7e88p-1",
        "0x1.71b8724f3322ap-9",
    ],
    "acos": [
        "0x1.53ea6c7255e88p-4",
        "-0x1.52f06359672cdp-2",
        "-0x1.124411a0ec32ep-5",
        "-0x1.efdc1acd5970dp-6",
        "-0x1.1e26a517cd019p-7",
        "0x1.2c759e3848cc8p-13",
        "-0x1.ea05176fe09dap-7",
        "0x1.ae48c77beb466p-13",
        "0x1.dbd7b9e27ed71p-6",
        "0x1.59d20f7f204a5p-5",
        "0x1.7151512be14bep-19",
        "-0x1.95ad2c9877f0dp-4",
    ],
    "sinh": [
        "0x1.0dc68d5e8f959p-3",
        "0x1.0805c7b507885p-2",
        "0x1.e72460254649ap-19",
        "0x1.c7a8b9cdc1ba9p-11",
        "0x1.00a0a44cc45b0p-3",
        "0x1.7f0046225d651p+1",
        "0x1.b666fb2ba2350p-15",
        "0x1.8c154465149e0p-8",
        "0x1.1bd15d1670050p-11",
        "0x1.3b7b291d8e166p-3",
        "0x1.9b88da8cd4e51p-3",
        "0x1.74b9a44ea1d38p-9",
    ],
    "cosh": [
        "0x1.ea5f2f2e4b0c5p+1",
        "0x1.dea0b0c844078p-11",
        "0x1.a7880e4eee076p-13",
        "0x1.743d5609348acp+4",
        "0x1.0cf01d3f9f5e4p-11",
        "0x1.b44dba31c9521p-10",
        "0x1.03923f2b47c07p-1",
        "0x1.9a3b9a61b3839p-9",
        "0x1.12d0f92fb5032p-19",
        "0x1.2c1e030b5decdp+9",
        "0x1.52268c6359f0ep-1",
        "0x1.10d6a14c0d526p-9",
    ],
    "tanh": [
        "0x1.68000000017bbp-19",
        "0x1.ac343b179fec4p-3",
        "0x1.1375c272d441cp+1",
        "0x1.291c601a05276p-2",
        "0x1.0a90d36059a04p-6",
        "0x1.880072ccb1051p-11",
        "0x1.c3e1f9778db14p-14",
        "0x1.d37c75e733e5fp-13",
        "0x1.9ac41947f5c08p-8",
        "0x1.66f2616067472p-17",
        "0x1.c8d1452eec914p-5",
        "0x1.33dfeb0fa4bfep-1",
    ],
    "asinh": [
        "0x1.6b3d29c0f9e6ep+542",
        "0x1.dd6cee1a13ad7p+263",
        "0x1.123add2cfe736p+358",
        "0x1.04517520386e5p+136",
        "0x1.50d57691544d7p+243",
        "0x1.19aa3b9c3a117p+423",
        "0x1.ca3a239cc7ba3p+224",
        "0x1.dd44d6bd54122p+40",
        "0x1.25813392d8780p+133",
        "0x1.da4d4aee66e76p+673",
        "0x1.724f701c26e6cp+720",
        "0x1.dfdf9dfd2abddp+739",
    ],
    "pow": [
        "0x1.51682e1b169cbp+141,0x1.248abf43949a2p-57",
        "0x1.029aa018dd8afp-893,-0x1.a7842a849c1eep-63",
        "0x1.3b35bca7eaa0cp+400,0x1.d86348337e8f9p-62",
        "0x1.0d7410729281dp-538,0x1.5f8790cac8ac6p-63",
        "0x1.47a3d2a356f7cp+774,-0x1.e865de81c77d4p-64",
        "0x1.07e67682ddafdp-892,0x1.a8014647aa84cp-64",
        "0x1.8c281e47418ecp+241,-0x1.874b6480e8f28p-62",
        "0x1.be9df20500391p+849,-0x1.bd0981f15eff7p-64",
        "0x1.b6833762f52f9p+646,-0x1.db19343080f37p-60",
        "0x1.045eff0700b32p+401,-0x1.d788e0d649bc1p-63",
        "0x1.e34e60dfe0fddp-706,-0x1.2db6fd41f9199p-59",
        "0x1.baa1dddb7ff4ap+815,-0x1.04c54625ffcd0p-60",
    ],
    "atan2": [
        "0x1.200000000001bp-48,0x1.0000000000024p-1",
        "0x1.1ffffffffffe5p-47,0x1.fffffffffffb8p-1",
        "0x1.e00000000004bp-48,0x1.000000000003cp-1",
        "0x1.dffffffffffb5p-47,0x1.fffffffffff88p-1",
        "0x1.5000000000093p-46,0x1.00000000000a8p-1",
        "0x1.4ffffffffff6dp-45,0x1.ffffffffffeb0p-1",
        "0x1.b0000000000f3p-46,0x1.00000000000d8p-1",
        "0x1.affffffffff0dp-45,0x1.ffffffffffe50p-1",
        "0x1.080000000016bp-44,0x1.0000000000210p-1",
        "0x1.07ffffffffe95p-43,0x1.ffffffffffbe0p-1",
        "0x1.38000000001fbp-44,0x1.0000000000270p-1",
        "0x1.37ffffffffe05p-43,0x1.ffffffffffb20p-1",
    ],
}


def encoded(value, count):
    """Sign, exponent e and round(|value| 2^(count - e)) with |value| in [2^(e-1), 2^e)."""
    if value == 0:
        return bytes(9 + (count + 7) // 8)
    sign, man, exp, size = value._mpf_
    exponent = exp + size
    shift = size - count
    man = int(man)
    if shift > 0:
        man = (man + (1 << (shift - 1))) >> shift
        if man >> count:
            man >>= 1
            exponent += 1
    else:
        man <<= -shift
    return bytes([sign]) + struct.pack("<q", exponent) + man.to_bytes((count + 7) // 8, "little")


def exact(argument):
    if isinstance(argument, int):
        return argument
    return mp.mpf(argument[0]) + mp.mpf(argument[1])


def digests(job):
    name, seed = job
    mp.mp.prec = 1000
    stream = Stream(seed << 32)
    out = []
    for block in range(COUNT // BLOCK):
        digest = hashlib.sha256()
        for index in range(block * BLOCK, (block + 1) * BLOCK):
            values = [exact(a) for a in arguments(name, stream, index)]
            digest.update(encoded(FUNCTIONS[name](*values), DIGEST_BITS))
        out.append(digest.hexdigest())
    return name, out


def rounded_up(value):
    double = float(value)
    return math.nextafter(double, math.inf) if mp.mpf(double) < value else double


def write_reference(path):
    mp.mp.prec = 1000
    jobs = [(name, seed + 1) for seed, name in enumerate(FUNCTIONS)]
    with Pool(4) as pool:
        blocks = dict(pool.map(digests, jobs, chunksize=1))
    hard = {}
    for name, cases in HARD_CASES.items():
        hard[name] = []
        for case in cases:
            doubles = [float.fromhex(v) for v in case.split(",")]
            value = FUNCTIONS[name](*[mp.mpf(v) for v in doubles])
            hard[name].append({"arguments": [f"{bits(v):016x}" for v in doubles],
                               "nearest": f"{bits(float(value)):016x}",
                               "up": f"{bits(rounded_up(value)):016x}"})
    mp.mp.prec = 3000
    widest = {}
    for name, function in FUNCTIONS.items():
        stream = Stream((100 + len(widest)) << 32)
        values = [[exact(a) for a in arguments(name, stream, index)] for index in range(3, 12, 4)]
        digest = hashlib.sha256()
        for value in values:
            digest.update(encoded(function(*value), 2200))
        widest[name] = digest.hexdigest()
    document = {
        "provenance": {
            "generator": Path(__file__).name if HERE.name == "fixtures-generators"
            else "generate_exact_math.py",
            "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "command": "python3 crates/sidereon-core/fixtures-generators/generate_exact_math.py "
                       "reference",
            "mpmath_version": mp.__version__,
            "precision_bits": 1000,
            "hard_cases": "arguments from the lists of worst cases of CORE-MATH (MIT license), "
                          f"commit {CORE_MATH}",
        },
        "arguments_per_function": COUNT,
        "arguments_per_digest": BLOCK,
        "digest_bits": DIGEST_BITS,
        "digests": blocks,
        "digest_2200_bits": widest,
        "hard_cases": hard,
    }
    path.write_text(json.dumps(document, indent=1) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", choices=("tables", "reference"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if mp.__version__ != MPMATH_VERSION:
        parser.error(f"expected mpmath {MPMATH_VERSION}")
    if args.what == "tables":
        write_tables(args.output or TABLES)
    else:
        write_reference(args.output or FIXTURE)


if __name__ == "__main__":
    main()
