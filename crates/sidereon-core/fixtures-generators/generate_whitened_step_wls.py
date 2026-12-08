"""High-precision weighted least-squares references for the SPP whitened step.

Each case is a pseudorange design whose row k is [-e_k, 0, .., 1, .., 0] (the one
in clock column `columns[k]`), weighted by 1 / sigma_k^2, against residual r_k.
The cases are the stiff designs where binary64 normal equations overflow or
underflow and the step takes the extended-exponent clock-elimination path: a
light row with a huge residual beside a full-rank heavy tier, a weak outlier in
the same clock as small heavy residuals, and two clocks with orthogonal
geometry whose residuals differ by hundreds of decades.

Inputs are binary64 values. A line of sight given as (azimuth, elevation) in
degrees is [cos(el) sin(az), cos(el) cos(az), sin(el)] evaluated in mpmath and
rounded once to binary64; a residual given as a step is -e . dx + dclock
evaluated exactly on those binary64 components and rounded once. The fixture
stores the bits, so the test feeds the solver exactly the values solved here.

The reference x* is the exact weighted least-squares solution of the binary64
inputs, x* = (A^T A)^-1 A^T b with a_k = h_k / sigma_k and b_k = r_k / sigma_k,
evaluated at 1500 significant digits (the weights here span up to 10^800 and the
normal matrices up to 10^1600, so at least 700 digits of x* are exact).

Bound. The step is computed by clock elimination through weighted means
followed by a row- and column-pivoted Householder QR; both are row-wise
backward stable (Cox and Higham, "Stability of Householder QR factorization
for weighted least squares problems", 1998): the computed step is the exact
solution for rows perturbed as ||da_k|| <= eps ||a_k||, |db_k| <= eps |b_k|,
with eps <= c m n u for m rows, n parameters and unit roundoff u = 2^-53. The
weighted means add at most (2m + 1) u to eps, since each mean is a convex
combination anchored on the heaviest row. To first order, with P = (A^T A)^-1
and fit residual rho = b - A x*, perturbing row k moves component j by

    dx_j = da_k . (rho_k P_j - (P a_k)_j x*) + (P a_k)_j db_k,

so |x_j - x*_j| <= eps kappa_j with the row-wise condition number

    kappa_j = sum_k ||rho_k P_j - (P a_k)_j x*||_2 ||a_k||_2 + |(P a_k)_j| |b_k|.

The test allows |x_j - x*_j| <= 32 m n u kappa_j + u |x*_j|, the last term for
the final rounding to binary64 (c = 16 covers the Householder constant, and the
factor 2 the weighted means).

Where the design splits into blocks of rows and parameters that share no
nonzero entry, the sums run over the block that holds parameter j, with each
row perturbed only in its own nonzero columns. The solver keeps such blocks
apart exactly in every case here: each clock mean is taken over its own rows,
the heaviest tier spans all three axes so the position basis stays the
coordinate axes, and a Householder reflection leaves unchanged every row that
is zero in its pivot column.

Run: python3 generate_whitened_step_wls.py > ../tests/fixtures/spp_whitened_step_wls.json
"""

import json
import struct

import mpmath
from mpmath import mp, mpf

mp.dps = 1500
U = mpf(2) ** -53


def bits(value):
    return "0x%016x" % struct.unpack(">Q", struct.pack(">d", float(value)))[0]


def binary64(value):
    """The binary64 nearest an mpmath value, rounding once."""
    with mp.workprec(53):
        rounded = +value
    result = float(rounded)
    if mpf(result) != rounded:
        raise ValueError("rounding to binary64 was not exact")
    return result


def los_az_el(az_deg, el_deg):
    az = mpmath.radians(az_deg)
    el = mpmath.radians(el_deg)
    return [
        binary64(mpmath.cos(el) * mpmath.sin(az)),
        binary64(mpmath.cos(el) * mpmath.cos(az)),
        binary64(mpmath.sin(el)),
    ]


def residual(los, column, step):
    exact = -sum(mpf(e) * mpf(s) for e, s in zip(los, step[:3])) + mpf(step[column])
    return binary64(exact)


def solve(case):
    n = case["n_params"]
    rows = []
    for los, column, sigma, r in zip(
        case["los"], case["columns"], case["sigmas"], case["residuals"]
    ):
        h = [-mpf(e) for e in los] + [mpf(0)] * (n - 3)
        h[column] = mpf(1)
        s = mpf(sigma)
        rows.append(([v / s for v in h], mpf(r) / s))
    m = len(rows)
    ata = mpmath.matrix(n, n)
    atb = mpmath.matrix(n, 1)
    for a, b in rows:
        for i in range(n):
            atb[i] += a[i] * b
            for j in range(n):
                ata[i, j] += a[i] * a[j]
    p = mpmath.inverse(ata)
    x = p * atb
    # Blocks: parameters joined by a row with nonzero entries in both.
    block = list(range(n))

    def root(i):
        while block[i] != i:
            i = block[i]
        return i

    for a, _ in rows:
        cols = [i for i in range(n) if a[i] != 0]
        for i in cols[1:]:
            block[root(i)] = root(cols[0])
    kappa = [mpf(0)] * n
    for a, b in rows:
        rho = b - sum(a[i] * x[i] for i in range(n))
        pa = [sum(p[j, i] * a[i] for i in range(n)) for j in range(n)]
        a_norm = mpmath.sqrt(sum(v * v for v in a))
        row_block = root(next(i for i in range(n) if a[i] != 0))
        for j in range(n):
            if root(j) != row_block:
                continue
            g = [rho * p[j, i] - pa[j] * x[i] for i in range(n) if root(i) == row_block]
            g_norm = mpmath.sqrt(sum(v * v for v in g))
            kappa[j] += g_norm * a_norm + abs(pa[j]) * abs(b)
    bound = [32 * m * n * U * kappa[j] + U * abs(x[j]) for j in range(n)]
    return [x[j] for j in range(n)], bound


def case(name, design, los, columns, sigmas, residuals):
    n_params = 3 + len(set(columns))
    data = {
        "name": name,
        "design": design,
        "n_params": n_params,
        "columns": columns,
        "los": [[bits(v) for v in l] for l in los],
        "sigmas": [bits(s) for s in sigmas],
        "residuals": [bits(r) for r in residuals],
    }
    x, bound = solve(
        {
            "n_params": n_params,
            "los": los,
            "columns": columns,
            "sigmas": sigmas,
            "residuals": residuals,
        }
    )
    data["expected"] = [mpmath.nstr(v, 30, min_fixed=1, max_fixed=0) for v in x]
    data["bound"] = [mpmath.nstr(v, 6, min_fixed=1, max_fixed=0) for v in bound]
    return data


HEAVY = [los_az_el(0, 15), los_az_el(120, 15), los_az_el(240, 15), los_az_el(45, 80)]

cases = []

# A light row with a huge residual pulls a full-rank heavy tier through the
# right-hand side even though its weight is lost in the normal matrix.
for sigma_light, r_light in [(1e-190, 1e20), (1e-100, 1e250), (1e-30, 1e305)]:
    cases.append(
        case(
            "light_row_pull_sigma_%g" % sigma_light,
            "light row with a huge residual beside a full-rank heavy tier",
            HEAVY + [los_az_el(0, 15)],
            [3] * 5,
            [1e-200] * 4 + [sigma_light],
            [0.0] * 4 + [r_light],
        )
    )

# A weak outlier in the same clock as heavy rows with small residuals.
for scale, r_light in [(1e-100, 1e250), (1e-20, 1e305), (1e-10, 1e305)]:
    step = [scale, -2 * scale, 3 * scale, 5 * scale]
    cases.append(
        case(
            "same_clock_outlier_scale_%g" % scale,
            "weak outlier in the clock of heavy rows with small residuals",
            HEAVY + [los_az_el(0, 15)],
            [3] * 5,
            [1e-200] * 4 + [1e200],
            [residual(l, 3, step) for l in HEAVY] + [r_light],
        )
    )

# Two clocks with orthogonal geometry in one weight tier.
cases.append(
    case(
        "decoupled_clocks_uniform_sigma",
        "two clocks with orthogonal geometry and residuals 400 decades apart in one weight tier",
        [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
        [3, 3, 4, 4, 4],
        [1e-200] * 5,
        [-1e300, 1e300, -1e-100, 1e-100, -2e-100],
    )
)
# The light GPS row shares the 1e200 tier with the GLONASS rows.
cases.append(
    case(
        "decoupled_clocks_mixed_sigma",
        "light row with a huge residual in one clock, in the weight tier of a second clock with orthogonal geometry",
        [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, -1.0, 0.0]],
        [3, 3, 4, 4, 4],
        [1e-200, 1e200, 1e200, 1e200, 1e200],
        [1e-100, 1e250, -1e-100, 2e-100, 1e-100],
    )
)

print(
    json.dumps(
        {
            "provenance": {
                "generator": "fixtures-generators/generate_whitened_step_wls.py",
                "mpmath": mpmath.__version__,
                "dps": mp.dps,
                "bound": "32 m n u kappa_j + u |x_j|, u = 2^-53",
            },
            "cases": cases,
        },
        indent=1,
    )
)
