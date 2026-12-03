#!/usr/bin/env python3
"""Kalman gate, Joseph covariance, and Yang, Song, and Xu IGG-III weights."""

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path

import mpmath as mp
from cephes_reference import XSF_REVISION, cephes_build, cephes_reference
from statistics_arithmetic import bits, portable_math_provenance

HERE = Path(__file__).resolve()
OUT = HERE.parent.parent / "tests/fixtures/fusion_gate_oracles.json"
K0, K1 = 2.0, 5.0
mp.mp.dps = 60


def weight(a):
    if a <= K0:
        return 1.0
    if a <= K1:
        a = mp.mpf(a)
        return float(K0 / a * ((K1 - a) / (K1 - K0))**2)
    return 0.0


def grid(start, stop, count):
    step = (stop - start) / (count - 1)
    return [start + i * step for i in range(count - 1)] + [stop]


def diagonal(values):
    return [[value if i == j else 0.0 for j in range(len(values))]
            for i, value in enumerate(values)]


def gate_reference(threshold):
    innovation = [2.5, 2.5]
    covariance = [[1.0, -0.9], [-0.9, 1.0]]
    # Both innovations are in the eigenspace of the sum eigenvalue.
    nis = 2 * mp.mpf(innovation[0])**2 / (1 + mp.mpf(covariance[0][1]))
    return {
        "innovation": innovation, "S": covariance, "row_gate_threshold": 3.0,
        "row_gate_pass": True, "joint_d2_bits": bits(nis), "ukf_joint_d2_bits": bits(nis),
        "joint_threshold_bits": bits(threshold), "joint_pass": nis <= threshold,
    }


def joseph_reference():
    p = mp.diag([2, 3])
    h = mp.matrix([[1, 0], [0.5, 1]])
    r = mp.matrix([[1, 0.2], [0.2, 2]])
    innovation = mp.matrix([1.25, -4])
    s = h * p * h.T + r
    normalized = [abs(innovation[i]) / mp.sqrt(s[i, i]) for i in range(2)]
    retained = [i for i, z in enumerate(normalized) if z <= 1.5]
    hk = mp.matrix([list(h[i, :]) for i in retained])
    rk = mp.matrix([[r[i, j] for j in retained] for i in retained])
    yk = mp.matrix([innovation[i] for i in retained])
    sk = hk * p * hk.T + rk
    gain = p * hk.T * sk**-1
    dx = gain * yk
    factor = mp.eye(p.rows) - gain * hk
    post = factor * p * factor.T + gain * rk * gain.T
    return {
        "P": diagonal([2.0, 3.0]), "H": [[1.0, 0.0], [0.5, 1.0]],
        "R": [[1.0, 0.2], [0.2, 2.0]], "innovation": [1.25, -4.0], "threshold": 1.5,
        "normalized": list(map(float, normalized)), "accepted": retained,
        "state_delta_bits": [bits(x) for x in dx],
        "nominal_position_bits": bits(6378137 - dx[0]),
        "covariance_bits": [[bits(x) for x in row] for row in post.tolist()],
        "S_bits": [[bits(x) for x in row] for row in sk.tolist()],
        "K_bits": [[bits(x) for x in row] for row in gain.tolist()],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xsf-include", type=Path, required=True,
                        help=f"include directory from xsf {XSF_REVISION}")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as build:
        reference = cephes_reference(args.xsf_include, build)
        yang_chi2 = [bits(reference.chi2_ppf(0.99, n)) for n in range(1, 13)]
        correlated = gate_reference(reference.chi2_isf(0.01, 2))
    points = [math.nextafter(K0, 0.0), K0, math.nextafter(K0, math.inf), 3.0, 4.0,
              4.952790301466122, math.nextafter(K1, 0.0), K1,
              math.nextafter(K1, math.inf), 10.0]
    transition = grid(K0, K1, 301)
    scan = grid(4.9, 5.1, 41) + [10.0]
    mixed_v = [0.0, 0.0, 0.0, 0.2, 0.2, 0.2]
    variance = [100.0, 100.0, 100.0, 0.01, 0.01, 0.01]
    raw_innovation = [x * math.sqrt(2.0) for x in (6.0, 4.0, 6.0, 6.0, 6.0, 6.0)]
    raw_variance = [2.0] * 6
    update = joseph_reference()
    data = {
        "provenance": {
            "cephes": cephes_build(),
            "generator_sha256": hashlib.sha256(HERE.read_bytes()).hexdigest(),
            "mpmath": mp.__version__,
            "statistics_arithmetic_sha256": hashlib.sha256(
                HERE.with_name("statistics_arithmetic.py").read_bytes()).hexdigest(),
            "references": {"implementation": ["SciPy chi2"],
                           "specification": ["60-digit Joseph covariance and analytical NIS",
                                             "Yang, Song, Xu IGG III weight function"]},
            **portable_math_provenance(),
        },
        "inputs": {"k0": K0, "k1": K1},
        "weights": [[x, weight(x)] for x in points],
        "transition_grid": {"points": transition, "weights": [weight(x) for x in transition]},
        "applied_scale_scan": {"standardized": scan, "oracle_weights": [weight(x) for x in scan]},
        "raw_gate_after_igg_removal": {
            "innovation": raw_innovation, "S": diagonal(raw_variance),
            "raw_standardized": [abs(x / math.sqrt(2.0)) for x in raw_innovation],
            "retained_rows": [], "gate_threshold_sigma": 3.0,
        },
        "yang_mixed_units": {
            "innovation": mixed_v, "S": diagonal(variance),
            "module_trace_statistic": sum(x*x for x in mixed_v) / sum(variance),
            "unit_consistent_mean_squared_standardized":
                sum(x * x / v for x, v in zip(mixed_v, variance, strict=True)) / 6.0,
            "velocity_block_statistic": sum(x*x for x in mixed_v[3:]) / sum(variance[3:]),
        },
        "yang_chi2_0p99_bits": yang_chi2,
        "correlated_verdict": correlated,
        "update": update,
    }
    OUT.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
