"""Galileo effective ionisation level, issue 1.2, Eq. 18."""

from fractions import Fraction

import mpmath
from mpmath.libmp import to_rational

from nequick_g_delay import bits, intercepted_calls


def main():
    cases = [
        ("pole_residual", "0x1p+0", "0x1.68p+1018", "-0x1p+1012", "0x1.68p+6"),
        ("subnormal_residual", "0x1p-1074", "0x1.68p+1018", "-0x1p+1012", "0x1.68p+6"),
        ("fractional_modip", "0x1.eep+6", "0x1.6500000000001p+1018", "-0x1p+1012",
         "0x1.6500000000001p+6"),
    ]
    iv = mpmath.iv
    iv.prec = 4096
    before = intercepted_calls()
    rows = []
    for name, *hex_inputs in cases:
        inputs = [float.fromhex(value) for value in hex_inputs]
        a0, a1, a2, modip = map(iv.mpf, inputs)
        interval = a0 + a1 * modip + a2 * modip**2
        endpoints = [Fraction(*to_rational(endpoint)) for endpoint in interval._mpi_]
        lower, upper = (bits(min(400, max(0, endpoint))) for endpoint in endpoints)
        if lower != upper:
            raise ValueError(f"ambiguous rounding for {name}")
        rows.append(" ".join([name, *(repr(value) for value in inputs), lower]))
    after = intercepted_calls()
    counts = {name: after[name] - before.get(name, 0) for name in after}
    calls = ", ".join(f"{name}={count}" for name, count in sorted(counts.items()) if count)
    print(f"# Galileo issue 1.2, Eq. 18; mpmath {mpmath.__version__}, {iv.prec} bits")
    print(f"# Intercepted libm calls: {calls or 'none'}")
    print("# Case, ai0, ai1, ai2, MODIP (degrees), nearest binary64 clamped flux (SFU)")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
