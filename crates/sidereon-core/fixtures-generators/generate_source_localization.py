"""SciPy timing fits at fixed Schau–Robinson seeds.

The seeds in source_seeds.json have no implementation reference. Each is a
regression lock in position, origin time, RMS order, first for the full fit
and then with each sensor omitted in turn. The nearly collinear and coplanar
layouts include a 10 ns delay at sensor 4 and use a 1 ns Huber scale.
The timing equations use Euclidean distances and their analytic derivatives.
"""

import json
import os
import re
import struct
import subprocess
from pathlib import Path

import numpy as np
from scipy.linalg import svd
from scipy.optimize import least_squares
from scipy.optimize._lsq.least_squares import construct_loss_function

from generate_spp_trf_solution import verified_numerics
from statistics_arithmetic import bits, portable_math_provenance


HERE = Path(__file__).resolve().parent
SOLVER = dict(method="trf", tr_solver="exact", x_scale="jac", ftol=1e-8, xtol=1e-8,
              gtol=1e-10, max_nfev=None)


def decode(value):
    return struct.unpack(">d", bytes.fromhex(value))[0]


def verify_contraction():
    root = Path(os.environ["SOURCE_NETLIB_LIBDIR"]).resolve()
    flags = os.environ["SOURCE_NETLIB_FP_FLAGS"]
    if flags != "-ffp-contract=off -fno-fast-math":
        raise RuntimeError("source localization requires separate multiplication and addition")
    np.ones((2, 2)) @ np.ones((2, 2))
    svd(np.eye(2))
    loaded = {
        Path(fields[-1]) for line in Path("/proc/self/maps").read_text().splitlines()
        if len(fields := line.split(maxsplit=5)) == 6 and "libflexiblas" in fields[-1]
    }
    expected = {"libflexiblas.so.3.5", "libflexiblas_netlib.so", "libflexiblas_fallback_lapack.so"}
    if {p.name for p in loaded} != expected or any(not p.is_relative_to(root) for p in loaded):
        raise RuntimeError(f"unexpected FlexiBLAS libraries: {sorted(loaded)}")
    for path in sorted(loaded):
        assembly = subprocess.check_output(["objdump", "-d", "--no-show-raw-insn", path], text=True)
        if re.search(r"^\s*[0-9a-f]+:\s+(?:v?fn?m(?:add|sub)\w*|fml[as])\s", assembly, re.M):
            raise RuntimeError(f"fused multiply-add instruction in {path.name}")
    return flags


def distance(sensors, position):
    return np.linalg.norm(sensors - position, axis=1)


def weights(residuals, loss, scale):
    rho = construct_loss_function(len(residuals), loss, scale)
    return np.ones_like(residuals) if rho is None else rho(residuals)[1]


def solve(sensors, arrivals, speed, ref, seed, loss, scale):
    dim = sensors.shape[1]
    x0 = [decode(v) for v in seed[:dim + int(ref is None)]]

    def difference(v):
        return np.delete(v - v[ref], ref, axis=0)

    def residual(x):
        travel = distance(sensors, x[:dim]) / speed
        if ref is None:
            return x[dim] + travel - arrivals
        return difference(travel) - difference(arrivals)

    def jac(x):
        p = x[:dim]
        gradient = (p - sensors) / distance(sensors, p)[:, None] / speed
        if ref is None:
            return np.column_stack((gradient, np.ones(len(sensors))))
        return difference(gradient)

    result = least_squares(residual, x0, jac=jac, loss=loss, f_scale=scale, **SOLVER)
    if not result.success:
        raise ValueError(result.message)
    position = result.x[:dim]
    if ref is None:
        origin = result.x[dim]
    else:
        # TDOA has no time parameter. The reported time is a single
        # loss-weighted mean about the unweighted emission time.
        candidates = arrivals - distance(sensors, position) / speed
        mean = candidates.mean()
        origin = np.average(candidates, weights=weights(mean - candidates, loss, scale))
    return result, position, origin


def reference(layout, mode, loss, scale, sigma):
    sensors = np.array(layout["sensors"])
    arrivals = np.array([decode(v) for v in layout["times"]])
    speed = layout["speed"]
    ref = mode["reference"]
    seed, *subsets = mode["seeds"]
    fit, p, time = solve(sensors, arrivals, speed, ref, seed, loss, scale)
    m, n = fit.jac.shape
    _, s, vt = svd(fit.jac, full_matrices=False)
    rank = int(np.count_nonzero(s > np.finfo(float).eps * m * s[0]))
    if rank != n:
        raise ValueError("rank deficient timing design")
    cofactor = np.dot(vt.T / s**2, vt)
    condition = s[0] / s[-1]
    gdop = np.sqrt(np.trace(cofactor))
    tier = "Weak" if condition > 1e8 or gdop > 10 else "Nominal"

    full = time + distance(sensors, p) / speed - arrivals
    influence = []
    for index, (start, weight) in enumerate(zip(subsets, weights(full, loss, scale), strict=True)):
        keep = np.delete(np.arange(len(sensors)), index)
        subref = None if ref is None else (0 if ref == index else keep.tolist().index(ref))
        _, q, t = solve(sensors[keep], arrivals[keep], speed, subref, start, loss, scale)
        held = t + distance(sensors[index:index + 1], q)[0] / speed - arrivals[index]
        influence.append(dict(
            residual=bits(full[index]), held=bits(held), weight=bits(weight),
            position_delta=bits(distance(q[None, :], p)[0]), time_delta=bits(abs(t - time)),
            score=bits(np.maximum(abs(full[index]), abs(held)) / sigma),
        ))
    return dict(
        loss=loss, f_scale_s=bits(scale), timing_sigma_s=bits(sigma),
        position=list(map(bits, p)), origin=bits(time),
        covariance=[list(map(bits, row)) for row in cofactor * sigma**2],
        residuals=list(map(bits, fit.fun)), influence=influence,
        geometry=dict(rank=rank, redundancy=m - n, gdop=bits(gdop),
                      condition=bits(condition), tier=tier),
        status=int(fit.status), nfev=fit.nfev, njev=fit.njev,
        cost=bits(fit.cost), optimality=bits(fit.optimality),
    )


def main():
    numerics = verified_numerics()
    fp_flags = verify_contraction()
    cardinal = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.], [1., 0.], [1., 0.]])
    arrivals = np.array([0., 0., 0., 0., -1. / 17., -4. / 19.])
    cardinal_fit, _, _ = solve(cardinal, arrivals, 1., 0, [bits(0.)] * 2, "linear", 1.)
    layouts = json.loads((HERE / "source_seeds.json").read_text())
    # The origin solves every subset of the equal-arrival circle. The
    # eight-sensor fit exercises both NumPy reductions in the time estimate.
    circle = [[5., 0.], [-5., 0.], [0., 5.], [0., -5.],
              [3., 4.], [3., -4.], [-3., 4.], [-3., -4.]]
    seeds = [[bits(0.), bits(0.), bits(float(np.mean(np.full(n, -5./3.)))), bits(0.)]
             for n in [8] + [7] * 8]
    layouts.append(dict(name="circle", speed=3., sensors=circle, times=[bits(0.)] * 8,
                        modes=[dict(reference=0, seeds=seeds)]))
    for layout in layouts:
        if layout["name"] in ("near_line", "near_plane"):
            losses, scale, sigma = ["huber"], 1e-9, 2e-10
        else:
            losses, scale, sigma = ["huber", "soft_l1", "cauchy", "arctan"], 0.01, 0.002
        for mode in layout["modes"]:
            mode["fits"] = [reference(layout, mode, "linear", 1.0, 1.0)]
            mode["fits"].extend(reference(layout, mode, loss, scale, sigma) for loss in losses)
            if layout["name"] == "plane" and mode["reference"] is None:
                mode["fits"].append(reference(layout, mode, "linear", 1.0, 2.**-1023))
        layout["sensors"] = [list(map(bits, row)) for row in layout["sensors"]]
    data = dict(
        provenance=numerics | portable_math_provenance() | {
            "generator": "fixtures-generators/generate_source_localization.sh",
            "netlib_fp_flags": fp_flags,
            "solver": SOLVER, "jacobian": "analytic, C order",
            "covariance": "scipy.linalg.svd of least_squares jac, absolute timing sigma",
            "seeds": "Schau–Robinson regression locks, full then each sensor omitted",
        },
        cardinal_tdoa_cost=bits(cardinal_fit.cost),
        layouts=layouts,
    )
    path = HERE.parent / "tests" / "fixtures" / "source_localization.json"
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
