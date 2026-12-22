#!/usr/bin/env python3
"""Normal scores and reference values of the Shapiro-Wilk test (mpmath).

Run from the repository root with mpmath 1.4.1:

    python3 crates/sidereon-core/fixtures-generators/generate_shapiro_wilk.py table
    python3 crates/sidereon-core/fixtures-generators/generate_shapiro_wilk.py reference

`table` writes `src/quality/normality/shapiro_wilk_tables.rs`: the constants of the
test for samples of up to 50 values, and polynomials for the normal quantile. It
checks the error bound that `shapiro_wilk.rs` states for the polynomials.

`reference` writes `tests/fixtures/shapiro_wilk_mpmath.json`: samples with `W` and
`p`, each the exact value of the published equations rounded once. The
printed coefficients are exact decimals. Everything that depends on the sample
is an integer until the two quotients `W` and `1 - W` are formed.
"""

import argparse
import hashlib
import json
import math
import struct
from fractions import Fraction
from pathlib import Path

import mpmath as mp

HERE = Path(__file__).resolve().parent
CRATE = HERE.parent
TABLE = CRATE / "src/quality/normality/shapiro_wilk_tables.rs"
FIXTURE = CRATE / "tests/fixtures/shapiro_wilk_mpmath.json"
NORMALITY = CRATE / "tests/fixtures/normality.json"
MPMATH_VERSION = "1.4.1"
MASK = (1 << 64) - 1
U = mp.mpf(2) ** -53


def bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


# --- Equations ------------------------------------------------------------

# Royston (1992), as exact decimals.
LAST = ("0", "0.221157", "-0.147981", "-2.071190", "4.434685", "-2.706056")
LAST_BUT_ONE = ("0", "0.042981", "-0.293762", "-1.752461", "5.682633", "-3.582633")
SMALL_GAMMA = ("-2.273", "0.459")
SMALL_MU = ("0.5440", "-0.39978", "0.025054", "-0.0006714")
SMALL_LOG_SIGMA = ("1.3822", "-0.77857", "0.062767", "-0.0020322")
LARGE_MU = ("-1.5861", "-0.31082", "-0.083751", "0.0038915")
LARGE_LOG_SIGMA = ("-0.4803", "-0.082676", "0.0030302")


def polynomial(coefficients, x):
    return mp.fsum(mp.mpf(c) * x ** k for k, c in enumerate(coefficients))


def quantile(p):
    """The x with Q(x) = p, for p < 1/2."""
    return mp.sqrt(2) * mp.erfinv(1 - 2 * p)


def weights(n):
    """a_n, a_(n-1), ... down to the middle, for n >= 4."""
    scores = [quantile((j + mp.mpf(5) / 8) / (n + mp.mpf(1) / 4)) for j in range(n // 2)]
    square = 2 * mp.fsum(m * m for m in scores)
    u = 1 / mp.sqrt(n)
    out = [scores[0] / mp.sqrt(square) + polynomial(LAST, u)]
    if n > 5:
        out.append(scores[1] / mp.sqrt(square) + polynomial(LAST_BUT_ONE, u))
    phi = ((square - 2 * mp.fsum(m * m for m in scores[:len(out)]))
           / (1 - 2 * mp.fsum(a * a for a in out)))
    return out + [m / mp.sqrt(phi) for m in scores[len(out):]]


def transformation(n):
    """mu, sigma and gamma, which is None from n = 12 on."""
    if n <= 11:
        return (polynomial(SMALL_MU, n), mp.exp(polynomial(SMALL_LOG_SIGMA, n)),
                polynomial(SMALL_GAMMA, n))
    x = mp.log(n)
    return polynomial(LARGE_MU, x), mp.exp(polynomial(LARGE_LOG_SIGMA, x)), None


# --- Table ----------------------------------------------------------------

# Samples whose constants are listed.
SMALLEST, LARGEST = 4, 50

# Rows per octave of p, octaves, degree, and coefficients held in two doubles.
PARTS = 8
OCTAVES = 9
DEGREE = 17
PAIRS = 9
STATED_BOUND = mp.mpf(2) ** -91


def economized(center, half):
    """Monomial coefficients in (p - center) / half of the Chebyshev truncation.

    The second result bounds the truncation error by the coefficients left out;
    the ones after those are below 2^-60 of the first of them.
    """
    count = DEGREE + 16
    angles = [mp.pi * (2 * i + 1) / (2 * count) for i in range(count)]
    values = [quantile(center + half * mp.cos(a)) for a in angles]
    cheb = [2 * mp.fsum(v * mp.cos(k * a) for v, a in zip(values, angles)) / count
            for k in range(count)]
    cheb[0] /= 2
    left_out = [abs(c) for c in cheb[DEGREE + 1:]]
    assert left_out[-1] < left_out[0] * mp.mpf(2) ** -40
    previous, current = [mp.mpf(1)], [mp.mpf(0), mp.mpf(1)]
    out = [mp.mpf(0)] * (DEGREE + 1)
    out[0] += cheb[0]
    out[1] += cheb[1]
    for k in range(2, DEGREE + 1):
        following = [mp.mpf(0)] + [2 * v for v in current]
        for i, v in enumerate(previous):
            following[i] -= v
        previous, current = current, following
        for i, v in enumerate(current):
            out[i] += cheb[k] * v
    return out, mp.fsum(left_out)


def evaluation_bound(size):
    """The bound of the rounding errors of `scores_from_table`, see there."""
    trailing = mp.fsum((2 * (k - PAIRS) + 3) * U * size[k] + (k - PAIRS) * 16 * U * size[k]
                       for k in range(PAIRS, DEGREE + 1))
    # Sizes of the partial sums and of the low part after each step.
    partial = [mp.fsum(size[k:]) * (1 + 32 * U) for k in range(DEGREE + 2)]
    low, error = mp.mpf(0), trailing
    for k in reversed(range(PAIRS)):
        added = U * partial[k + 1] + U * partial[k] + U * size[k] + 16 * U * partial[k + 1]
        error += 16 * U * low + 5 * U * (low + added) + U * U * size[k]
        low += added
    assert low < 16 * U
    return error


def pair(value):
    high = float(value)
    return high, float(value - mp.mpf(high))


def words(values, width=4):
    values = list(values)
    return ["    " + " ".join(f"0x{bits(v):016x}," for v in values[i:i + width])
            for i in range(0, len(values), width)]


def write_table(path):
    mp.mp.prec = 600
    rows, worst, seen = [], mp.mpf(0), mp.mpf(0)
    for octave in range(-OCTAVES - 1, -1):
        low = mp.mpf(2) ** octave
        half = low / (2 * PARTS)
        for part in range(PARTS):
            center = low + (2 * part + 1) * half
            exact, omitted = economized(center, half)
            high = [float(c) for c in exact]
            rest = [float(c - mp.mpf(h)) for c, h in zip(exact[:PAIRS], high)]
            held = [mp.mpf(h) for h in high]
            for k, r in enumerate(rest):
                held[k] += mp.mpf(r)
            for i in range(41):
                t = mp.mpf(i - 20) / 20
                seen = max(seen, abs(mp.polyval(held[::-1], t) - quantile(center + half * t)))
            worst = max(worst, omitted + evaluation_bound([abs(c) for c in exact]))
            rows.append(high[:PAIRS] + rest + high[PAIRS:])
    # 6 u^2 for p itself: p / phi(x) is below 1.26.
    worst += 6 * U * U * mp.mpf("1.26")
    assert worst < STATED_BOUND, mp.nstr(mp.log(worst, 2), 8)
    width = PAIRS + DEGREE + 1
    lists = [weights(n) for n in range(SMALLEST, LARGEST + 1)]
    assert all(a > 0 for row in lists for a in row)
    held = [f"[0x{bits(high):016x}, 0x{bits(low):016x}]," for row in lists for high, low in map(pair, row)]
    constants = []
    for n in range(SMALLEST, LARGEST + 1):
        mu, sigma, gamma = transformation(n)
        constants.append(pair(mu) + pair(1 / sigma) + pair(gamma or mp.mpf(0)))
    lines = [
        "//! Constants of the Shapiro-Wilk test, written by",
        "//! `fixtures-generators/generate_shapiro_wilk.py table`, as the bits of doubles.",
        "",
        f"/// The weights `a_n, a_(n-1), ...` for `n` from {SMALLEST} to {LARGEST}, `n/2` of them each, in",
        "/// two doubles.",
        "#[rustfmt::skip]",
        f"pub(super) static WEIGHTS: [[u64; 2]; {len(held)}] = [",
        *("    " + " ".join(held[i:i + 2]) for i in range(0, len(held), 2)),
        "];",
        "",
        "/// `mu`, `1/sigma` and `gamma` for the same `n`, in two doubles each. There is no",
        "/// `gamma` from 12 on.",
        "#[rustfmt::skip]",
        f"pub(super) static TRANSFORMATIONS: [[u64; 6]; {len(constants)}] = [",
        *("    [" + " ".join(f"0x{bits(v):016x}," for v in row)[:-1] + "]," for row in constants),
        "];",
        "",
        f"/// A row covers an eighth of an octave of `p`, from `2^-{OCTAVES + 1}` to `1/2`. In",
        "/// `t`, which goes from -1 to 1 over the row, it holds the high and then the low",
        f"/// parts of the coefficients up to `t^{PAIRS - 1}`, and the coefficients up to `t^{DEGREE}`.",
        "#[rustfmt::skip]",
        f"pub(super) static SCORES: [[u64; {width}]; {len(rows)}] = [",
    ]
    for row in rows:
        lines.append("    [")
        lines.extend("    " + line for line in words(row))
        lines.append("    ],")
    lines.append("];")
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    print("polynomials against the quantile, largest difference seen: 2^"
          + mp.nstr(mp.log(seen, 2), 6))
    print("bound with the rounding errors of the evaluation: 2^" + mp.nstr(mp.log(worst, 2), 6))


# --- Reference values -----------------------------------------------------

REFERENCE_BITS = 400
# Weights are held as integer multiples of 2^-WEIGHT_BITS.
WEIGHT_BITS = 360


def nearest(value):
    """The double nearest to `value`, ties to even, subnormals included."""
    sign, man, exp, _ = value._mpf_
    exact = Fraction(int(man)) * Fraction(2) ** exp
    return float(-exact if sign else exact)


def three_values(gaps):
    """`W`, and `p = (6/pi)(asin(sqrt(W)) - pi/3)` where the difference cancels."""
    a, b = gaps
    squares = 4 * (a * a + a * b + b * b)
    w = mp.mpf(3 * (a + b) ** 2) / squares
    if a == 0 or b == 0:
        return w, mp.mpf(0)
    # The gaps have at most 2,100 bits each.
    with mp.workprec(REFERENCE_BITS + 5000):
        complement = mp.mpf((a - b) ** 2) / squares
        return w, 6 / mp.pi * (mp.asin(mp.sqrt(1 - complement)) - mp.pi / 3)


def shapiro_wilk(sample, cache={}):
    exact = sorted(Fraction(x) for x in sample)
    unit = max(x.denominator for x in exact)
    x = [int(v * unit) for v in exact]
    n = len(x)
    if n == 3:
        return [nearest(v) for v in three_values((x[1] - x[0], x[2] - x[1]))]
    if n not in cache:
        cache[n] = ([int(mp.nint(mp.ldexp(a, WEIGHT_BITS))) for a in weights(n)], transformation(n))
    held, (mu, sigma, gamma) = cache[n]
    spread = (n * sum(v * v for v in x) - sum(x) ** 2) << (2 * WEIGHT_BITS)
    square = n * sum(a * (x[n - 1 - j] - x[j]) for j, a in enumerate(held)) ** 2
    logarithm = mp.log(mp.mpf(spread - square) / spread)
    value = logarithm if gamma is None else -mp.log(gamma - logarithm)
    p = mp.erfc((value - mu) / sigma / mp.sqrt(2)) / 2
    return [nearest(mp.mpf(square) / spread), nearest(p)]


class Stream:
    """SplitMix64, and doubles made of its output."""

    def __init__(self, seed):
        self.state = seed

    def uniform(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return ((z ^ (z >> 31)) >> 11) * 2.0 ** -53

    def bell(self):
        """Close to a standard normal deviate."""
        total = 0.0
        for _ in range(12):
            total += self.uniform()
        return total - 6.0


SHAPES = {
    "bell": lambda s, i: s.bell(),
    "uniform": lambda s, i: s.uniform(),
    "heavy": lambda s, i: (lambda x: x * x * x)(s.bell()),
    "ties": lambda s, i: math.floor(4.0 * s.uniform()) if i else 9.0,
    "offset": lambda s, i: 1000000.0 + s.bell() / 1024.0,
    "outlier": lambda s, i: s.bell() / 1048576.0 if i else 1.0,
    "subnormal": lambda s, i: math.ldexp(s.bell(), -1060),
    "huge": lambda s, i: math.ldexp(s.bell(), 1021),
}
SIZES = [*range(3, 61), 75, 100, 128, 129, 200, 500, 639, 640, 1000, 2000, 5000, 6000]


def stream_sample(shape, n):
    stream = Stream(n)
    return [SHAPES[shape](stream, i) for i in range(n)]


def listed_samples():
    """Samples at the ends of the range of `W` and of the doubles."""
    tiny, top = 5e-324, 1.7976931348623157e308
    out = [
        [1.0, 1.0, 2.0], [0.0, 1.0, 2.0], [-1e308, 0.0, 1e308], [-1e308, -1e308, 1e308],
        [tiny, 2 * tiny, 3 * tiny], [0.0, 1e-12, 1.0], [0.0, 0.5 + 1e-12, 1.0],
        [0.0, 0.5 + 1e-13, 1.0], [-1e308, -1e308 + 1e292, 1e308], [0.0, tiny, top],
        [-tiny, 0.0, top], [-top, tiny, top], [0.0, 1e-160, 1.0], [0.1, 0.2, 0.3],
        [0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0], [1.0, 2.0, 3.0, 4.0],
        [1.0, 2.0, 3.0, 4.0, 6.0, 12.0], [-top, -1.0, tiny, top], [1e-300, 1e-150, 1.0, 1e150, 1e300],
        [-top, -top, top, top], [tiny, tiny, tiny, 2 * tiny],
        [0.0] * 8 + [1.0, 2.0, 10.0], [0.0] * 9 + [1.0, 2.0, 10.0], [0.0] * 59 + [1.0],
    ]
    # W next to 1: the weights as doubles, and the normal scores.
    for n in (4, 5, 6, 7, 11, 12, 20, 50, 51):
        upper = [float(a) for a in weights(n)]
        middle = [0.0] * (n % 2)
        out.append(upper + middle + [-a for a in reversed(upper)])
        upper = [float(quantile((j + mp.mpf(5) / 8) / (n + mp.mpf(1) / 4))) for j in range(n // 2)]
        out.append(upper + middle + [-a for a in reversed(upper)])
    return out


def write_reference(path):
    mp.mp.prec = REFERENCE_BITS

    def hexed(values):
        return [f"{bits(v):016x}" for v in values]

    listed = [{"values": hexed(x), "expected": hexed(shapiro_wilk(x))} for x in listed_samples()]
    streams = {shape: [[n, *hexed(shapiro_wilk(stream_sample(shape, n)))] for n in SIZES]
               for shape in SHAPES}
    # The samples of the moment tests.
    cases = json.loads(NORMALITY.read_text())["cases"]
    named = {case["name"]: hexed(shapiro_wilk(
        [struct.unpack("<d", struct.pack("<Q", int(v, 16)))[0] for v in case["values"]]))
        for case in cases}
    provenance = {
        "generator": Path(__file__).name,
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "command": "python3 crates/sidereon-core/fixtures-generators/generate_shapiro_wilk.py reference",
        "mpmath_version": MPMATH_VERSION,
        "precision_bits": REFERENCE_BITS,
    }
    lines = ["{", ' "provenance": ' + json.dumps(provenance) + ",", ' "listed": [']
    lines += ["  " + json.dumps(case) + "," for case in listed]
    lines[-1] = lines[-1][:-1]
    lines += [" ],", ' "normality_json": ' + json.dumps(named) + ",", ' "streams": {']
    for shape, rows in streams.items():
        lines += [f'  "{shape}": [', *("   " + json.dumps(row) + "," for row in rows)]
        lines[-1] = lines[-1][:-1]
        lines.append("  ],")
    lines[-1] = "  ]"
    lines += [" }", "}"]
    text = "\n".join(lines) + "\n"
    json.loads(text)
    path.write_text(text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["table", "reference"])
    what = parser.parse_args().what
    assert mp.__version__ == MPMATH_VERSION, mp.__version__
    if what == "table":
        write_table(TABLE)
    else:
        write_reference(FIXTURE)


if __name__ == "__main__":
    main()
