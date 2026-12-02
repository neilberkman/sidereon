"""Circular, eccentric and piecewise secular orbit fits and reference checks."""

import json
import math
import os
import shlex
import subprocess
import sys
from math import sqrt, tau
from pathlib import Path

import mpmath
import numpy as np
import scipy
from scipy.optimize import least_squares
import skyfield
from skyfield.api import load as skyfield_load
import skyfield.earthlib as sf_earth
import skyfield.framelib as sf_frame
import skyfield.functions as sf_fn
import skyfield.nutationlib as sf_nut
import skyfield.precessionlib as sf_prec
import skyfield.timelib as sf_time

from rust_libm_port import atan2, cos, sin
from statistics_arithmetic import portable_math_provenance


HERE = Path(__file__).resolve().parent
FIXTURES = HERE.parents[0] / "tests" / "fixtures"
OUTPUT = FIXTURES / "reduced_orbit_frames.json"

MU_EARTH_KM3_S2 = 398600.4418
RE_EARTH_KM = 6378.137
J2_EARTH = 1.08262668e-3
M_PER_KM = 1000.0


def hex_values(values):
    return [float(x).hex() for x in values]


def transform(matrix, vector):
    return [dot(row, vector) for row in matrix]


def read_values(sequence):
    return list(map(float.fromhex, sequence))


def dot(left, right):
    # Binary64 row products sum in coordinate order.
    accumulator = 0.0
    for a, b in zip(left, right, strict=True):
        accumulator += a * b
    return accumulator


def norm3(vector):
    return sqrt(vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2])


def cross3(a, b):
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def astropy_interpolate_eop(requests):
    """Run Astropy's IERS._interpolate for all EOP bracket requests."""
    cmd_env = os.environ.get("ASTROPY_PYTHON_CMD")
    if cmd_env:
        cmd = shlex.split(cmd_env) + [str(HERE / "astropy_iers_eop.py")]
    else:
        cmd = [sys.executable, str(HERE / "astropy_iers_eop.py")]
    env = {k: v for k, v in os.environ.items() if k != "PORTABLE_MATH_COUNTS_FILE"}
    raw = subprocess.check_output(
        cmd,
        input=json.dumps({"requests": requests}),
        text=True,
        env=env,
    )
    return json.loads(raw)


def earth_orientation(executable, epoch, interp, reverse=False):
    request = " ".join(
        (epoch, str(int(reverse)), interp["dut1_s"], interp["xp_rad"], interp["yp_rad"])
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("LD_PRELOAD", "PORTABLE_MATH_COUNTS_FILE")
    }
    result = subprocess.check_output(
        [executable], input=request, text=True, env=env
    ).splitlines()
    values, *matrix = [row.split() for row in result]
    return {
        "utc": values[:2],
        "tt": values[2:4],
        "ut1": values[4:6],
        "polar_motion_rad": values[6:],
        "gcrs_to_cirs": matrix[:3],
        "cirs_to_itrs": matrix[3:],
    }


def model(parameters, elapsed, with_velocity=False):
    """Binary64 secular orbit model used for regression-lock bit pins."""
    a, i, node, rate = parameters[:4]
    latitude, motion = parameters[-2:]
    raan = node + rate * elapsed
    longitude = latitude + motion * elapsed
    si, ci, sr, cr = sin(i), cos(i), sin(raan), cos(raan)
    h, k = parameters[4:6] if len(parameters) == 8 else (0.0, 0.0)
    e = sqrt(h * h + k * k)
    if e < 1e-12:
        sl, cl = sin(longitude), cos(longitude)
        x, y = a * cl, a * sl
        dx, dy = -a * sl * motion, a * cl * motion
    else:
        ap = atan2(h, k)
        mean = (longitude - ap) % tau
        anomaly = mean if e < 0.8 else tau / 2.0
        for _ in range(30):
            update = ((anomaly - e * sin(anomaly)) - mean) / (1.0 - e * cos(anomaly))
            anomaly -= update
            if abs(update) < 1e-14:
                break
        se, ce = sin(anomaly), cos(anomaly)
        beta = sqrt(1.0 - e * e)
        radius = a * (1.0 - e * ce)
        angle = ap + atan2(beta * se, ce - e)
        x, y = radius * cos(angle), radius * sin(angle)
        if with_velocity:
            derivative = motion / (1.0 - e * ce)
            sx, sy = a * (ce - e), a * beta * se
            vx, vy = -a * se * derivative, a * beta * ce * derivative
            so, co = sin(ap), cos(ap)
            x, y = co * sx - so * sy, so * sx + co * sy
            dx, dy = co * vx - so * vy, so * vx + co * vy
    yi = y * ci
    if with_velocity:
        dyi = dy * ci
        return (
            cr * dx - sr * dyi + rate * (-sr * x - cr * yi),
            sr * dx + cr * dyi + rate * (cr * x - sr * yi),
            dy * si,
        )
    return cr * x - sr * yi, sr * x + cr * yi, y * si


def mpmath_secular_state(parameters, elapsed):
    """Independent 80-digit mpmath evaluation of the secular orbit equations."""
    with mpmath.workdps(80):
        a = mpmath.mpf(parameters[0])
        inc = mpmath.mpf(parameters[1])
        node = mpmath.mpf(parameters[2])
        rate = mpmath.mpf(parameters[3])
        dt = mpmath.mpf(elapsed)
        raan = node + rate * dt
        lat0 = mpmath.mpf(parameters[-2])
        motion = mpmath.mpf(parameters[-1])
        lam = lat0 + motion * dt

        if len(parameters) == 8:
            h = mpmath.mpf(parameters[4])
            k = mpmath.mpf(parameters[5])
        else:
            h = mpmath.mpf(0)
            k = mpmath.mpf(0)
        e = mpmath.hypot(h, k)

        if e < mpmath.mpf("1e-12"):
            x_orb = a * mpmath.cos(lam)
            y_orb = a * mpmath.sin(lam)
            dx_orb = -a * motion * mpmath.sin(lam)
            dy_orb = a * motion * mpmath.cos(lam)
        else:
            omega = mpmath.atan2(h, k)
            two_pi = 2 * mpmath.pi
            mean = mpmath.fmod(lam - omega, two_pi)
            if mean < 0:
                mean += two_pi
            ecc_anom = mean if e < mpmath.mpf("0.8") else mpmath.pi
            for _ in range(80):
                step = (ecc_anom - e * mpmath.sin(ecc_anom) - mean) / (
                    1 - e * mpmath.cos(ecc_anom)
                )
                ecc_anom -= step
                if abs(step) < mpmath.mpf("1e-70"):
                    break
            se = mpmath.sin(ecc_anom)
            ce = mpmath.cos(ecc_anom)
            beta = mpmath.sqrt(1 - e * e)
            edot = motion / (1 - e * ce)
            x_pf = a * (ce - e)
            y_pf = a * beta * se
            vx_pf = -a * se * edot
            vy_pf = a * beta * ce * edot
            so, co = mpmath.sin(omega), mpmath.cos(omega)
            x_orb = co * x_pf - so * y_pf
            y_orb = so * x_pf + co * y_pf
            dx_orb = co * vx_pf - so * vy_pf
            dy_orb = so * vx_pf + co * vy_pf

        si, ci = mpmath.sin(inc), mpmath.cos(inc)
        sr, cr = mpmath.sin(raan), mpmath.cos(raan)
        pos = [
            float(cr * x_orb - sr * y_orb * ci),
            float(sr * x_orb + cr * y_orb * ci),
            float(y_orb * si),
        ]
        vel = [
            float(
                cr * dx_orb
                - sr * dy_orb * ci
                + rate * (-sr * x_orb - cr * y_orb * ci)
            ),
            float(
                sr * dx_orb
                + cr * dy_orb * ci
                + rate * (cr * x_orb - sr * y_orb * ci)
            ),
            float(dy_orb * si),
        ]
        return hex_values(pos), hex_values(vel)


def mpmath_j2_nodal_rate(a_m, inc, motion):
    """Independent 80-digit mpmath evaluation of the J2 nodal rate."""
    with mpmath.workdps(80):
        a_km = mpmath.mpf(a_m) / mpmath.mpf(M_PER_KM)
        re_km = mpmath.mpf(RE_EARTH_KM)
        j2 = mpmath.mpf(J2_EARTH)
        rate = (
            mpmath.mpf("-1.5")
            * mpmath.mpf(motion)
            * j2
            * (re_km / a_km) ** 2
            * mpmath.cos(mpmath.mpf(inc))
        )
        return float(rate).hex()


def configure_skyfield_deterministic():
    """Patch Skyfield's sin/cos and 3x3 products to libm 0.2.16 and binary64 order."""

    def v_sin(x):
        if np.ndim(x) == 0:
            return sin(float(x))
        return np.vectorize(sin, otypes=[np.float64])(x)

    def v_cos(x):
        if np.ndim(x) == 0:
            return cos(float(x))
        return np.vectorize(cos, otypes=[np.float64])(x)

    def plain_mxm(a, b):
        out = np.zeros((3, 3), dtype=np.float64)
        for i in range(3):
            for j in range(3):
                s = 0.0
                for k in range(3):
                    s += float(a[i, k]) * float(b[k, j])
                out[i, j] = s
        return out

    def kahan_mxmxm(a, b, c):
        out = np.zeros((3, 3), dtype=np.float64)
        for i in range(3):
            for l in range(3):
                s = 0.0
                comp = 0.0
                for j in range(3):
                    for k in range(3):
                        term = float(a[i, j]) * float(b[j, k]) * float(c[k, l])
                        y = term - comp
                        t = s + y
                        comp = (t - s) - y
                        s = t
                out[i, l] = s
        return out

    for mod in (sf_fn, sf_time, sf_frame, sf_nut, sf_prec, sf_earth):
        if hasattr(mod, "mxm"):
            mod.mxm = plain_mxm
        if hasattr(mod, "mxmxm"):
            mod.mxmxm = kahan_mxmxm
        if hasattr(mod, "sin"):
            mod.sin = v_sin
        if hasattr(mod, "cos"):
            mod.cos = v_cos
    return plain_mxm


def seed_params(gcrs):
    a_km = 0.0
    for _, r in gcrs:
        a_km += norm3(r)
    a_km /= len(gcrs)
    h = [0.0, 0.0, 0.0]
    for idx in range(len(gcrs) - 1):
        c = cross3(gcrs[idx][1], gcrs[idx + 1][1])
        h[0] += c[0]
        h[1] += c[1]
        h[2] += c[2]
    hn = norm3(h)
    hhat = [h[0] / hn, h[1] / hn, h[2] / hn]
    inc = math.acos(max(-1.0, min(1.0, hhat[2])))
    node = [-hhat[1], hhat[0], 0.0]
    node_n = norm3(node)
    raan0 = atan2(node[1], node[0])
    nhat = [node[0] / node_n, node[1] / node_n, 0.0]
    r0 = gcrs[0][1]
    cos_u = (r0[0] * nhat[0] + r0[1] * nhat[1] + r0[2] * nhat[2]) / norm3(r0)
    p_axis = cross3(hhat, nhat)
    sin_u = (r0[0] * p_axis[0] + r0[1] * p_axis[1] + r0[2] * p_axis[2]) / norm3(r0)
    arg_lat0 = atan2(sin_u, cos_u)
    motion = sqrt(MU_EARTH_KM3_S2 / (a_km * a_km * a_km))
    re_over_a = RE_EARTH_KM / a_km
    raan_rate = -1.5 * motion * J2_EARTH * re_over_a * re_over_a * cos(inc)
    return [a_km, inc, raan0, raan_rate, arg_lat0, motion]


def fit_default_frame(rows, eccentric, skyfield_rot):
    origin = float.fromhex(rows[0]["offset_s"])
    gcrs = []
    for row in rows:
        rot = skyfield_rot(row["epoch"])
        v = [float.fromhex(c) / M_PER_KM for c in row["ecef_m"]]
        pos = [
            float(rot[0, j]) * v[0] + float(rot[1, j]) * v[1] + float(rot[2, j]) * v[2]
            for j in range(3)
        ]
        gcrs.append((float.fromhex(row["offset_s"]) - origin, pos))

    seed_c = seed_params(gcrs)
    a_scale = seed_c[0]
    rate_scale = gcrs[-1][0] - gcrs[0][0]
    if eccentric:
        x0 = [
            1.0,
            seed_c[1],
            seed_c[2],
            seed_c[3] * rate_scale,
            0.0,
            0.0,
            seed_c[4],
            seed_c[5] * rate_scale,
        ]

        def residual(xs):
            p = [
                float(xs[0]) * a_scale,
                float(xs[1]),
                float(xs[2]),
                float(xs[3]) / rate_scale,
                float(xs[4]),
                float(xs[5]),
                float(xs[6]),
                float(xs[7]) / rate_scale,
            ]
            out = []
            for dt, obs in gcrs:
                calc = model(p, dt)
                out.extend((calc[0] - obs[0], calc[1] - obs[1], calc[2] - obs[2]))
            return np.array(out, dtype=np.float64)

    else:
        x0 = [
            seed_c[0] / a_scale,
            seed_c[1],
            seed_c[2],
            seed_c[3] * rate_scale,
            seed_c[4],
            seed_c[5] * rate_scale,
        ]

        def residual(xs):
            p = [
                float(xs[0]) * a_scale,
                float(xs[1]),
                float(xs[2]),
                float(xs[3]) / rate_scale,
                float(xs[4]),
                float(xs[5]) / rate_scale,
            ]
            out = []
            for dt, obs in gcrs:
                calc = model(p, dt)
                out.extend((calc[0] - obs[0], calc[1] - obs[1], calc[2] - obs[2]))
            return np.array(out, dtype=np.float64)

    tol = 1e-12
    solution = least_squares(
        residual,
        x0,
        method="trf",
        tr_solver="exact",
        ftol=tol,
        xtol=tol,
        gtol=tol,
        max_nfev=400,
    )
    if not solution.success:
        raise RuntimeError("default-frame orbit fit did not converge")

    if eccentric:
        p = [
            float(solution.x[0]) * a_scale,
            float(solution.x[1]),
            float(solution.x[2]),
            float(solution.x[3]) / rate_scale,
            float(solution.x[4]),
            float(solution.x[5]),
            float(solution.x[6]),
            float(solution.x[7]) / rate_scale,
        ]
        h, k, arg_lat, motion = p[4], p[5], p[6], p[7]
        eccentricity = sqrt(h * h + k * k)
        arg_perigee = 0.0 if eccentricity < 1e-12 else atan2(h, k)
    else:
        p = [
            float(solution.x[0]) * a_scale,
            float(solution.x[1]),
            float(solution.x[2]),
            float(solution.x[3]) / rate_scale,
            float(solution.x[4]),
            float(solution.x[5]) / rate_scale,
        ]
        h, k, arg_lat, motion = 0.0, 0.0, p[4], p[5]
        eccentricity = 0.0
        arg_perigee = 0.0

    re_over_a = RE_EARTH_KM / p[0]
    j2_rate = -1.5 * motion * J2_EARTH * re_over_a * re_over_a * cos(p[1])

    res = [float(x) for x in solution.fun]
    sumsq = 0.0
    maxsq = 0.0
    for idx in range(len(gcrs)):
        dx = res[3 * idx] * M_PER_KM
        dy = res[3 * idx + 1] * M_PER_KM
        dz = res[3 * idx + 2] * M_PER_KM
        e2 = dx * dx + dy * dy + dz * dz
        sumsq += e2
        if e2 > maxsq:
            maxsq = e2

    return {
        "epoch": rows[0]["epoch"],
        "a_m": (p[0] * M_PER_KM).hex(),
        "e": eccentricity.hex(),
        "i_rad": p[1].hex(),
        "raan_rad": p[2].hex(),
        "raan_rate_rad_s": p[3].hex(),
        "raan_rate_j2_rad_s": j2_rate.hex(),
        "arg_lat_rad": arg_lat.hex(),
        "mean_motion_rad_s": motion.hex(),
        "h": h.hex(),
        "k": k.hex(),
        "arg_perigee_rad": arg_perigee.hex(),
        "rms_m": sqrt(sumsq / len(gcrs)).hex(),
        "max_m": sqrt(maxsq).hex(),
        "n_samples": len(gcrs),
        "status": int(solution.status),
        "nfev": int(solution.nfev),
        "njev": int(solution.njev),
    }


def fit(case, samples, orientation):
    origin = float.fromhex(samples[0]["offset_s"])
    coordinates = []
    ecef = []
    for row in samples:
        matrices = orientation[row["epoch"]]
        celestial, terrestrial = (
            [read_values(r) for r in matrices[name]]
            for name in ("gcrs_to_cirs", "cirs_to_itrs")
        )
        elapsed = float.fromhex(row["offset_s"]) - origin
        r = read_values(row["ecef_m"])
        gcrs = transform(zip(*celestial), transform(zip(*terrestrial), r))
        coordinates.append((elapsed, gcrs))
        ecef.append(r)

    initial = read_values(case["truth_parameters"])
    initial[0] += 100.0
    initial[2] += initial[3] * origin + 2e-4
    initial[-2] += initial[-1] * origin - 1e-4
    scales = [2.5e7, 1.0, 1.0, 1e-5] + ([1.0, 1.0] if len(initial) == 8 else []) + [1.0, 1e-4]

    def residual(parameters):
        parameters = list(map(float, parameters))
        return [
            a - b
            for elapsed, target in coordinates
            for a, b in zip(model(parameters, elapsed), target)
        ]

    tolerances = {"xtol": 1e-14, "gtol": 1e-10, "ftol": 1e-12}
    solution = least_squares(
        residual,
        initial,
        x_scale=scales,
        method="trf",
        tr_solver="exact",
        **tolerances,
        max_nfev=400,
    )
    if not solution.success:
        raise RuntimeError("secular orbit fit did not converge")
    parameters = list(map(float, solution.x))
    residuals = list(map(float, solution.fun))
    squares = [dot(residuals[i : i + 3], residuals[i : i + 3]) for i in range(0, len(residuals), 3)]
    h, k = parameters[4:6] if len(parameters) == 8 else (0.0, 0.0)
    eccentricity = sqrt(h * h + k * k)
    perigee = 0.0 if eccentricity < 1e-12 else atan2(h, k)
    radius_ratio = RE_EARTH_KM / (parameters[0] / M_PER_KM)
    j2_rate = -1.5 * parameters[-1] * J2_EARTH * radius_ratio * radius_ratio * cos(parameters[1])
    return {
        "epoch": samples[0]["epoch"],
        "initial": hex_values(initial),
        "scales": hex_values(scales),
        "tolerances": {k: v.hex() for k, v in tolerances.items()},
        "parameters": hex_values(parameters),
        "eccentricity": eccentricity.hex(),
        "perigee_rad": perigee.hex(),
        "j2_nodal_rate_rad_s": j2_rate.hex(),
        "status": int(solution.status),
        "nfev": int(solution.nfev),
        "njev": int(solution.njev),
        "samples": [
            {
                "epoch": row["epoch"],
                "elapsed_s": elapsed.hex(),
                "ecef_m": hex_values(ground),
                "gcrs_m": hex_values(inertial),
            }
            for row, (elapsed, inertial), ground in zip(samples, coordinates, ecef)
        ],
        "rms_m": sqrt(dot(squares, [1.0] * len(squares)) / len(squares)).hex(),
        "max_m": sqrt(max(squares)).hex(),
    }


def evaluate(fitted, queries, orientation, base_offset=0.0):
    p = read_values(fitted["parameters"])
    rows = []
    for row in queries:
        elapsed = float.fromhex(row["offset_s"]) - base_offset
        gcrs = model(p, elapsed)
        velocity = model(p, elapsed, with_velocity=True)
        matrices = orientation[row["epoch"]]
        cirs = transform([read_values(r) for r in matrices["gcrs_to_cirs"]], gcrs)
        itrs = transform([read_values(r) for r in matrices["cirs_to_itrs"]], cirs)
        rows.append(
            {
                "epoch": row["epoch"],
                "elapsed_s": elapsed.hex(),
                "gcrs_m": hex_values(gcrs),
                "gcrs_m_s": hex_values(velocity),
                "ecef_m": hex_values(itrs),
            }
        )
    return rows


def main():
    executable = sys.argv[1]
    reduced = json.loads((FIXTURES / "reduced_orbit_golden.json").read_text())
    epochs = {
        row["epoch"]
        for case in reduced["cases"].values()
        for section in ("samples", "positions", "velocities")
        for row in case[section]
    }
    # Include the upper midnight of the [59024, 59025] EOP bracket (weight 1).
    epochs.add("2020-06-25T00:00:00.000000")
    sorted_epochs = sorted(epochs)

    base_rows = [
        {
            "mjd": 59024,
            "dut1_s": "-0x1.f2e48e8a71de7p-3",
            "polar_motion_arcsec": ["0x1.3b6805a2d7300p-3", "0x1.bd7e02645e4e7p-2"],
        },
        {
            "mjd": 59025,
            "dut1_s": "-0x1.f0ed22ada9f1dp-3",
            "polar_motion_arcsec": ["0x1.3e5d9e40c8473p-3", "0x1.bcde19fc2a887p-2"],
        },
    ]

    # Collect every Astropy IERS._interpolate request into one batch.
    eop_requests = []
    for ep in sorted_epochs:
        eop_requests.append({"kind": "epoch", "epoch": ep, "eop": base_rows, "reverse": False})

    bracket_specs = [
        (
            "2020-06-25T16:30:00.000000",
            {
                "eop": [
                    {
                        "mjd": 59024,
                        "dut1_s": (-0.2435726).hex(),
                        "polar_motion_arcsec": hex_values((0.153957, 0.435070)),
                    },
                    {
                        "mjd": 59026,
                        "dut1_s": (-0.2418664).hex(),
                        "polar_motion_arcsec": hex_values((0.156978, 0.433877)),
                    },
                ]
            },
            False,
        ),
        ("2016-12-31T23:59:60.250000", {"iers_b_mjds": [57753, 57754]}, True),
        ("2017-01-01T00:00:00.000000", {"iers_b_mjds": [57753, 57754]}, False),
        ("2017-01-01T15:00:00.000000", {"iers_b_mjds": [57754, 57755]}, False),
    ]
    for ep, spec, rev in bracket_specs:
        eop_requests.append({"kind": "bracket", "epoch": ep, **spec, "reverse": rev})

    pre_1972_specs = [
        (
            "1960-01-01T00:00:00.000000",
            {
                "eop": [
                    {
                        "mjd": 36934,
                        "dut1_s": (0.0421).hex(),
                        "polar_motion_arcsec": hex_values((0.052, 0.148)),
                    },
                    {
                        "mjd": 36935,
                        "dut1_s": (0.0408).hex(),
                        "polar_motion_arcsec": hex_values((0.051, 0.149)),
                    },
                ]
            },
            False,
        ),
        (
            "1960-06-15T12:30:00.000000",
            {
                "eop": [
                    {
                        "mjd": 37100,
                        "dut1_s": (0.0150).hex(),
                        "polar_motion_arcsec": hex_values((0.060, 0.190)),
                    },
                    {
                        "mjd": 37101,
                        "dut1_s": (0.0137).hex(),
                        "polar_motion_arcsec": hex_values((0.061, 0.191)),
                    },
                ]
            },
            False,
        ),
        (
            "1961-07-31T18:00:00.000000",
            {
                "eop": [
                    {
                        "mjd": 37511,
                        "dut1_s": (-0.0120).hex(),
                        "polar_motion_arcsec": hex_values((0.040, 0.210)),
                    },
                    {
                        "mjd": 37512,
                        "dut1_s": (-0.0133).hex(),
                        "polar_motion_arcsec": hex_values((0.041, 0.211)),
                    },
                ]
            },
            False,
        ),
        ("1965-03-01T12:00:00.000000", {"iers_b_mjds": [38820, 38821]}, False),
        ("1968-01-31T18:00:00.000000", {"iers_b_mjds": [39886, 39887]}, False),
        ("1971-12-31T23:59:59.500000", {"iers_b_mjds": [41316, 41317]}, True),
        ("1972-01-01T00:00:00.000000", {"iers_b_mjds": [41316, 41317]}, False),
    ]
    for ep, spec, rev in pre_1972_specs:
        eop_requests.append({"kind": "pre_1972", "epoch": ep, **spec, "reverse": rev})

    astropy_out = astropy_interpolate_eop(eop_requests)
    astropy_version = astropy_out["astropy"]

    orientation = {}
    brackets = []
    pre_1972 = []
    for req, interp in zip(eop_requests, astropy_out["results"], strict=True):
        entry = earth_orientation(executable, req["epoch"], interp, req["reverse"])
        if req["kind"] == "epoch":
            orientation[req["epoch"]] = entry
        elif req["kind"] == "bracket":
            brackets.append({"epoch": req["epoch"], "eop": interp["eop"], **entry})
        else:
            pre_1972.append({"epoch": req["epoch"], "eop": interp["eop"], **entry})

    cases = {}
    for name, case in reduced["cases"].items():
        fitted = fit(case, case["samples"], orientation)
        fitted["positions"] = evaluate(fitted, case["positions"], orientation)
        drift = []
        for row, estimate in zip(case["samples"], evaluate(fitted, case["samples"], orientation)):
            vector = [
                a - b
                for a, b in zip(read_values(estimate["ecef_m"]), read_values(row["ecef_m"]))
            ]
            drift.append(dot(vector, vector))
        fitted["drift"] = {
            "errors_m": hex_values(map(sqrt, drift)),
            "rms_m": sqrt(dot(drift, [1.0] * len(drift)) / len(drift)).hex(),
            "max_m": sqrt(max(drift)).hex(),
        }
        cases[name] = fitted

    eccentric = reduced["cases"]["eccentric"]
    pieces = []
    for index, segment in enumerate(reduced["piecewise"]["segments"]):
        candidates = [
            row for row in eccentric["samples"] if segment["t0"] <= row["epoch"] <= segment["t1"]
        ]
        fitted = fit(eccentric, candidates, orientation)
        queries = [
            row for row in reduced["piecewise"]["positions"] if row["segment_index"] == index
        ]
        by_epoch = {row["epoch"]: row["offset_s"] for row in eccentric["samples"]}
        queries = [{**row, "offset_s": by_epoch[row["epoch"]]} for row in queries]
        fitted["positions"] = evaluate(
            fitted, queries, orientation, float.fromhex(candidates[0]["offset_s"])
        )
        pieces.append(fitted)

    # Default-frame (Skyfield) fits solved by SciPy TRF under FlexiBLAS NETLIB.
    plain_mxm = configure_skyfield_deterministic()
    sf_ts = skyfield_load.timescale(builtin=True)
    rot_cache = {}

    def skyfield_rot(ep):
        if ep not in rot_cache:
            date, clock = ep.split("T")
            year, month, day = map(int, date.split("-"))
            hour, minute, sec = clock.split(":")
            t = sf_ts.utc(year, month, day, int(hour), int(minute), float(sec))
            rot_cache[ep] = plain_mxm(sf_fn.rot_z(-(float(t.gast) / 24.0 * tau)), t.M)
        return rot_cache[ep]

    default_fits = {
        "circular": fit_default_frame(reduced["cases"]["circular"]["samples"], False, skyfield_rot),
        "eccentric": fit_default_frame(
            reduced["cases"]["eccentric"]["samples"], True, skyfield_rot
        ),
        "segments": [
            fit_default_frame(
                [
                    row
                    for row in eccentric["samples"]
                    if segment["t0"] <= row["epoch"] <= segment["t1"]
                ],
                True,
                skyfield_rot,
            )
            for segment in reduced["piecewise"]["segments"]
        ],
    }

    # Independent 80-digit mpmath evaluation of the secular orbit equations and J2 rate.
    mpmath_secular = {"golden_fit_map": {}, "erfa_fitted": {}}
    for name, case in reduced["cases"].items():
        elem = case["fit"]["map"]["elements"]
        map_params = [
            float.fromhex(elem["a_m"]),
            float.fromhex(elem["i_rad"]),
            float.fromhex(elem["raan_rad"]),
            float.fromhex(elem["raan_rate_rad_s"]),
        ]
        if case["model"] == "eccentric_secular":
            map_params.extend([float.fromhex(elem["h"]), float.fromhex(elem["k"])])
        map_params.extend(
            [float.fromhex(elem["arg_lat_rad"]), float.fromhex(elem["mean_motion_rad_s"])]
        )
        mpmath_secular["golden_fit_map"][name] = {
            "j2_nodal_rate_rad_s": mpmath_j2_nodal_rate(
                map_params[0], map_params[1], map_params[-1]
            ),
            "states": [
                {
                    "epoch": row["epoch"],
                    "offset_s": row["offset_s"],
                    **dict(
                        zip(
                            ("gcrs_m", "gcrs_m_s"),
                            mpmath_secular_state(map_params, float.fromhex(row["offset_s"])),
                        )
                    ),
                }
                for row in case["positions"]
            ],
        }
        fit_params = read_values(cases[name]["parameters"])
        mpmath_secular["erfa_fitted"][name] = {
            "j2_nodal_rate_rad_s": mpmath_j2_nodal_rate(
                fit_params[0], fit_params[1], fit_params[-1]
            ),
            "states": [
                {
                    "epoch": row["epoch"],
                    "elapsed_s": row["elapsed_s"],
                    **dict(
                        zip(
                            ("gcrs_m", "gcrs_m_s"),
                            mpmath_secular_state(fit_params, float.fromhex(row["elapsed_s"])),
                        )
                    ),
                }
                for row in cases[name]["positions"]
            ],
        }

    doc = {
        "erfa": {
            "version": "2.0.1",
            "math": "libm 0.2.16",
            "fp_flags": ["-O2", "-ffp-contract=off", "-fno-fast-math"],
        },
        "eop_interpolation": {
            "astropy": astropy_version,
            "method": "astropy.utils.iers.IERS._interpolate",
        },
        "solver": {
            "scipy": scipy.__version__,
            "numpy": np.__version__,
            "skyfield": skyfield.__version__,
            "mpmath": mpmath.__version__,
            "blas_lapack": "FlexiBLAS NETLIB",
            "skyfield_math": (
                "Skyfield sin/cos use libm 0.2.16, 3x3 matrix products use "
                "binary64 coordinate order and Kahan N*P*B accumulation, and "
                "GAST radians use gast_hours / 24.0 * tau."
            ),
            "secular_model_note": (
                "Bit-exact pins on secular-model outputs are regression locks; "
                "mpmath_secular supplies 80-digit reference truth for derived-bound checks."
            ),
            **portable_math_provenance(),
        },
        "iers_eop": base_rows,
        "epochs": orientation,
        "multi_day_brackets": brackets,
        "pre_1972_epochs": pre_1972,
        "cases": cases,
        "segments": pieces,
        "default_fits": default_fits,
        "mpmath_secular": mpmath_secular,
    }
    OUTPUT.write_text(json.dumps(doc, indent=2) + "\n")


if __name__ == "__main__":
    main()
