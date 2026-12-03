"""Binary64 upper endpoints of chi-square quantile brackets."""

import struct

import mpmath as mp


def upper_bracket_bits(probability, dof, *, upper_tail):
    """Find the least binary64 x at or above the root of the selected tail.

    At x/2, the regularized lower gamma increases through p and the regularized
    upper gamma decreases through p. Evaluate the selected tail at exact
    binary64 inputs, and bisect the ordered positive encodings until the
    endpoint satisfies the inequality and its predecessor fails it.
    """
    def value(bits):
        return struct.unpack(">d", struct.pack(">Q", bits))[0]

    def bracket(precision):
        with mp.workdps(precision):
            p = mp.mpf(probability)
            a = mp.mpf(dof) / 2

            def at_or_above(bits):
                x = mp.mpf(value(bits)) / 2
                if upper_tail:
                    return mp.gammainc(a, x, mp.inf, regularized=True) <= p
                return mp.gammainc(a, 0, x, regularized=True) >= p

            low, high = 0, 0x3ff0000000000000
            while not at_or_above(high):
                low, high = high, high + (1 << 52)
            while high - low > 1:
                mid = (low + high) // 2
                if at_or_above(mid):
                    high = mid
                else:
                    low = mid
            return high

    endpoint = bracket(100)
    if endpoint != bracket(200):
        raise ArithmeticError((probability, dof, upper_tail))
    return f"{endpoint:016x}"
