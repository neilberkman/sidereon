"""Reference GPS L1 single-point-positioning residual and selection model.

Evaluates the reference SPP forward model used by the trace fixtures:
- SP3 position: RTKLIB preceph.c sliding-window degree-10 Neville with OMGE
  per-node Earth rotation into the query-epoch frame.
- SP3 clock: scipy.interpolate.CubicSpline (not-a-knot, split at E-flagged
  clock events) in native microseconds, converted to seconds once.
- Range: two-iteration geometric light-time and closed-form Z Sagnac rotation.
- Local frame: Skyfield three-iteration AU-internal WGS84 geodetic and ENU.
- Corrections: IS-GPS-200 Klobuchar ionosphere and Saastamoinen + Niell (1996)
  troposphere.
- Transcendentals: rust_libm_port (libm 0.2.16 operation order).
"""

from datetime import datetime, timezone
import math
from pathlib import Path
import struct

import numpy as np
from scipy.interpolate import CubicSpline

import rust_libm_port as libm


C_M_S = 299_792_458.0
OMEGA_E_DOT_RAD_S = 7.292_115_146_7e-5
AU_KM = 149_597_870.700
KM_TO_M = 1_000.0
US_TO_S = 1.0e-6
WGS84_A_M = 6_378_137.0
WGS84_A_KM = WGS84_A_M / KM_TO_M
WGS84_F = 1.0 / 298.257_223_563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)
SECONDS_PER_DAY = 86_400.0
DAYS_PER_JULIAN_YEAR = 365.25
PI = math.pi
TAU = math.tau
RAD_TO_DEG = 180.0 / PI

TRANSMIT_TIME_ITERATIONS = 2
NEVILLE_POINTS = 11
GAP_THRESHOLD_FACTOR = 1.5

ELEVATION_MASK_RAD = 10.0 * PI / 180.0
ERROR_MODEL_MIN_ELEVATION_RAD = 5.0 * (PI / 180.0)
CODE_PHASE_ERROR_RATIO = 300.0
PHASE_ERROR_BASE_M = 0.003
PHASE_ERROR_ELEVATION_M = 0.003
CODE_BIAS_ERROR_M = 0.3
UNCORRECTED_IONOSPHERE_ERROR_M = 5.0
BROADCAST_IONOSPHERE_ERROR_FACTOR = 0.5
UNCORRECTED_TROPOSPHERE_ERROR_M = 3.0
TROPOSPHERE_MODEL_ERROR_M = 0.3
SELECTION_STEP_TOL_M = 1.0e-4

MET_GATE_LOW_M = -100.0
MET_GATE_HI_M = 1.0e4

NIELL_AHT = (2.53e-5, 5.49e-3, 1.14e-3)
NIELL_COEF = (
    (1.2769934e-3, 1.2683230e-3, 1.2465397e-3, 1.2196049e-3, 1.2045996e-3),
    (2.9153695e-3, 2.9152299e-3, 2.9288445e-3, 2.9022565e-3, 2.9024912e-3),
    (62.610505e-3, 62.837393e-3, 63.721774e-3, 63.824265e-3, 64.258455e-3),
    (0.0000000e-0, 1.2709626e-5, 2.6523662e-5, 3.4000452e-5, 4.1202191e-5),
    (0.0000000e-0, 2.1414979e-5, 3.0160779e-5, 7.2562722e-5, 11.723375e-5),
    (0.0000000e-0, 9.0128400e-5, 4.3497037e-5, 84.795348e-5, 170.37206e-5),
    (5.8021897e-4, 5.6794847e-4, 5.8118019e-4, 5.9727542e-4, 6.1641693e-4),
    (1.4275268e-3, 1.5138625e-3, 1.4572752e-3, 1.5007428e-3, 1.7599082e-3),
    (4.3472961e-2, 4.6729510e-2, 4.3908931e-2, 4.4626982e-2, 5.4736038e-2),
)

J2000_ORIGIN = datetime(2000, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


def read_bits(value: str) -> float:
    return struct.unpack(">d", bytes.fromhex(value[2:]))[0]


def to_bits(value: float) -> str:
    return "0x" + struct.pack(">d", float(value)).hex()


def _parse_sp3_epoch_j2000_s(line: str) -> float:
    year = int(line[3:7])
    month = int(line[8:10])
    day = int(line[11:13])
    hour = int(line[14:16])
    minute = int(line[17:19])
    second = int(float(line[20:31]))
    dt = datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc)
    return float(int((dt - J2000_ORIGIN).total_seconds()))


class Sp3Ephemeris:
    """Parsed SP3 orbit and clock series with RTKLIB position and SciPy clock."""

    def __init__(self, path: Path):
        self.pos_nodes: dict[str, tuple[list[float], list[float], list[float], list[float]]] = {}
        self.clock_arcs: dict[str, list[tuple[list[float], CubicSpline]]] = {}
        raw_clock: dict[str, list[tuple[float, float, bool]]] = {}

        current_t = None
        for line in path.read_text().splitlines():
            if line.startswith("* "):
                current_t = _parse_sp3_epoch_j2000_s(line)
            elif line.startswith("P") and current_t is not None:
                sat = line[1:4].strip()
                x_km = float(line[4:18])
                y_km = float(line[18:32])
                z_km = float(line[32:46])
                clk_us = float(line[46:60])
                clk_event = len(line) > 74 and line[74] == "E"
                if not (x_km == 0.0 and y_km == 0.0 and z_km == 0.0):
                    xs, kx, ky, kz = self.pos_nodes.setdefault(sat, ([], [], [], []))
                    xs.append(current_t)
                    kx.append(x_km)
                    ky.append(y_km)
                    kz.append(z_km)
                if abs(clk_us) < 999_999.0:
                    raw_clock.setdefault(sat, []).append((current_t, clk_us, clk_event))

        for sat, nodes in raw_clock.items():
            arcs: list[tuple[list[float], CubicSpline]] = []
            current: list[tuple[float, float]] = []
            for t_s, clk_us, is_event in nodes:
                if is_event and current:
                    if len(current) >= 2:
                        ax = [p[0] for p in current]
                        ay = [p[1] for p in current]
                        arcs.append((ax, CubicSpline(ax, ay, bc_type="not-a-knot", extrapolate=True)))
                    current = []
                current.append((t_s, clk_us))
            if len(current) >= 2:
                ax = [p[0] for p in current]
                ay = [p[1] for p in current]
                arcs.append((ax, CubicSpline(ax, ay, bc_type="not-a-knot", extrapolate=True)))
            self.clock_arcs[sat] = arcs

    def position_clock_at(self, sat: str, t_j2000_s: float) -> tuple[tuple[float, float, float], float] | None:
        series = self.pos_nodes.get(sat)
        arcs = self.clock_arcs.get(sat)
        if series is None or not arcs:
            return None
        xs, kx, ky, kz = series
        n = len(xs)
        if n < NEVILLE_POINTS:
            return None
        nominal = min(xs[i] - xs[i - 1] for i in range(1, n) if xs[i] > xs[i - 1])
        if t_j2000_s < xs[0] - nominal or t_j2000_s > xs[-1] + nominal:
            return None

        gap_thresh = GAP_THRESHOLD_FACTOR * nominal
        pivot = 0
        while pivot + 1 < n and xs[pivot + 1] < t_j2000_s:
            pivot += 1
        if pivot + 1 < n and (xs[pivot + 1] - xs[pivot]) > gap_thresh and t_j2000_s >= xs[pivot + 1] - nominal:
            pivot += 1

        run_lo = pivot
        while run_lo > 0 and (xs[run_lo] - xs[run_lo - 1]) <= gap_thresh:
            run_lo -= 1
        run_hi = pivot + 1
        while run_hi < n and (xs[run_hi] - xs[run_hi - 1]) <= gap_thresh:
            run_hi += 1
        run_len = run_hi - run_lo
        if run_len < NEVILLE_POINTS:
            return None

        start = pivot - (NEVILLE_POINTS // 2)
        if start < run_lo:
            start = run_lo
        if start + NEVILLE_POINTS > run_hi:
            start = run_hi - NEVILLE_POINTS

        whole_s = math.floor(t_j2000_s)
        frac_s = t_j2000_s - whole_s
        t_off = [0.0] * NEVILLE_POINTS
        px = [0.0] * NEVILLE_POINTS
        py = [0.0] * NEVILLE_POINTS
        pz = [0.0] * NEVILLE_POINTS
        for j in range(NEVILLE_POINTS):
            k = start + j
            tj = (xs[k] - whole_s) - frac_s
            theta = OMEGA_E_DOT_RAD_S * tj
            s = libm.sin(theta)
            c = libm.cos(theta)
            t_off[j] = tj
            px[j] = c * kx[k] - s * ky[k]
            py[j] = s * kx[k] + c * ky[k]
            pz[j] = kz[k]

        pos_m = (
            _neville(t_off, px) * KM_TO_M,
            _neville(t_off, py) * KM_TO_M,
            _neville(t_off, pz) * KM_TO_M,
        )

        chosen_spline = None
        for ax, spline in arcs:
            if ax[0] <= t_j2000_s <= ax[-1]:
                chosen_spline = (ax, spline)
                break
        if chosen_spline is None:
            chosen_spline = min(
                arcs,
                key=lambda item: (
                    item[0][0] - t_j2000_s
                    if t_j2000_s < item[0][0]
                    else (t_j2000_s - item[0][-1] if t_j2000_s > item[0][-1] else 0.0)
                ),
            )
        ax, spline = chosen_spline
        clk_us = _eval_ppoly(ax, spline.c, t_j2000_s)
        return pos_m, clk_us * US_TO_S


def _neville(x: list[float], y: list[float]) -> float:
    n = len(y)
    c = list(y)
    for j in range(1, n):
        for i in range(n - j):
            c[i] = (x[i + j] * c[i] - x[i] * c[i + 1]) / (x[i + j] - x[i])
    return c[0]


def _eval_ppoly(ax: list[float], coeffs: np.ndarray, query: float) -> float:
    n = len(ax)
    last = n - 2
    if query < ax[0]:
        idx = 0
    elif query >= ax[-1]:
        idx = last
    else:
        lo, hi = 0, n - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if query >= ax[mid]:
                lo = mid
            else:
                hi = mid
        idx = lo
    dx = query - ax[idx]
    c0 = float(coeffs[0, idx])
    c1 = float(coeffs[1, idx])
    c2 = float(coeffs[2, idx])
    c3 = float(coeffs[3, idx])
    result = 0.0
    power = 1.0
    result += c3 * power
    power *= dx
    result += c2 * power
    power *= dx
    result += c1 * power
    power *= dx
    result += c0 * power
    return result


def _norm3(dx: float, dy: float, dz: float) -> float:
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _sagnac_rotate(pos: tuple[float, float, float], tau_s: float) -> tuple[float, float, float]:
    theta = OMEGA_E_DOT_RAD_S * tau_s
    c = libm.cos(theta)
    s = libm.sin(theta)
    return (c * pos[0] + s * pos[1], -s * pos[0] + c * pos[1], pos[2])


def skyfield_au_geodetic(ecef_m: tuple[float, float, float]) -> tuple[float, float, float]:
    x = ecef_m[0] / KM_TO_M
    y = ecef_m[1] / KM_TO_M
    z = ecef_m[2] / KM_TO_M
    x_au = x / AU_KM
    y_au = y / AU_KM
    z_au = z / AU_KM
    a_au = WGS84_A_KM / AU_KM
    r_xy = math.sqrt(x_au * x_au + y_au * y_au)

    lon_raw = libm.atan2(y_au, x_au)
    lon_shifted = math.fmod(lon_raw - PI, TAU)
    if lon_shifted < 0.0:
        lon_shifted += TAU
    lon = lon_shifted - PI

    lat = libm.atan2(z_au, r_xy)
    a_c = 0.0
    hyp = 0.0
    for _ in range(3):
        sin_lat = libm.sin(lat)
        e2_sin_lat = WGS84_E2 * sin_lat
        a_c = a_au / math.sqrt(1.0 - e2_sin_lat * sin_lat)
        hyp = z_au + a_c * e2_sin_lat
        lat = libm.atan2(hyp, r_xy)

    height_au = math.sqrt(hyp * hyp + r_xy * r_xy) - a_c
    height_m = height_au * AU_KM * KM_TO_M
    return lat, lon, height_m


def geodetic_enu_az_el(
    rx_ecef_m: tuple[float, float, float],
    sat_ecef_m: tuple[float, float, float],
) -> tuple[tuple[float, float, float], float, float]:
    lat_rad, lon_rad, height_m = skyfield_au_geodetic(rx_ecef_m)
    sin_lat = libm.sin(lat_rad)
    cos_lat = libm.cos(lat_rad)
    sin_lon = libm.sin(lon_rad)
    cos_lon = libm.cos(lon_rad)
    dx = sat_ecef_m[0] - rx_ecef_m[0]
    dy = sat_ecef_m[1] - rx_ecef_m[1]
    dz = sat_ecef_m[2] - rx_ecef_m[2]

    e = -sin_lon * dx + cos_lon * dy
    n = -sin_lat * cos_lon * dx - sin_lat * sin_lon * dy + cos_lat * dz
    u = cos_lat * cos_lon * dx + cos_lat * sin_lon * dy + sin_lat * dz

    rng = math.sqrt(e * e + n * n + u * u)
    el = math.asin(u / rng)
    az = libm.atan2(e, n)
    if az < 0.0:
        az += TAU
    return (lat_rad, lon_rad, height_m), az, el


def klobuchar_l1_m(
    phi_u_deg: float,
    lambda_u_deg: float,
    azimuth_deg: float,
    elevation_deg: float,
    t_gps_s: float,
    alpha: tuple[float, float, float, float],
    beta: tuple[float, float, float, float],
) -> float:
    a0, a1, a2, a3 = alpha
    b0, b1, b2, b3 = beta
    phi_u = phi_u_deg / 180.0
    lambda_u = lambda_u_deg / 180.0
    a = azimuth_deg * PI / 180.0
    e = elevation_deg / 180.0

    psi = 0.0137 / (e + 0.11) - 0.022
    phi_i = phi_u + psi * libm.cos(a)
    if phi_i > 0.416:
        phi_i = 0.416
    if phi_i < -0.416:
        phi_i = -0.416

    lambda_i = lambda_u + psi * libm.sin(a) / libm.cos(phi_i * PI)
    phi_m = phi_i + 0.064 * libm.cos((lambda_i - 1.617) * PI)
    t = 43200.0 * lambda_i + t_gps_s
    if t >= SECONDS_PER_DAY:
        t -= SECONDS_PER_DAY
    if t < 0.0:
        t += SECONDS_PER_DAY

    d = 0.53 - e
    cube = d * d * d
    f = 1.0 + 16.0 * cube

    amp = a0 + phi_m * (a1 + phi_m * (a2 + phi_m * a3))
    if amp < 0.0:
        amp = 0.0
    per = b0 + phi_m * (b1 + phi_m * (b2 + phi_m * b3))
    if per < 72000.0:
        per = 72000.0

    x = 2.0 * PI * (t - 50400.0) / per
    abs_x = -x if x < 0.0 else x
    if abs_x < 1.57:
        x2 = x * x
        x4 = x2 * x2
        t_iono = f * (5.0e-9 + amp * (1.0 - x2 / 2.0 + x4 / 24.0))
    else:
        t_iono = f * 5.0e-9
    return C_M_S * t_iono


def _interpc(coef: tuple[float, ...], lat_deg: float) -> float:
    i = int(lat_deg / 15.0)
    if i < 1:
        return coef[0]
    if i > 4:
        return coef[4]
    fi = float(i)
    return coef[i - 1] * (1.0 - lat_deg / 15.0 + fi) + coef[i] * (lat_deg / 15.0 - fi)


def _mapf(el_rad: float, a: float, b: float, c: float) -> float:
    sinel = libm.sin(el_rad)
    return (1.0 + a / (1.0 + b / (1.0 + c))) / (sinel + (a / (sinel + b / (sinel + c))))


def saastamoinen_niell_m(
    el_rad: float,
    lat_rad: float,
    height_m: float,
    pressure_hpa: float,
    temperature_k: float,
    relative_humidity: float,
    doy: float,
) -> float:
    if el_rad <= 0.0 or height_m < MET_GATE_LOW_M or height_m > MET_GATE_HI_M:
        return 0.0
    t = temperature_k
    e = 6.108 * relative_humidity * libm.exp((17.15 * t - 4684.0) / (t - 38.45))
    h_km = height_m / KM_TO_M
    denom = 1.0 - 0.00266 * libm.cos(2.0 * lat_rad) - 0.00028 * h_km
    zhd_m = 0.0022768 * pressure_hpa / denom
    zwd_m = 0.002277 * (1255.0 / t + 0.05) * e

    lat_deg = lat_rad * RAD_TO_DEG
    y = (doy - 28.0) / DAYS_PER_JULIAN_YEAR + (0.5 if lat_deg < 0.0 else 0.0)
    cosy = libm.cos(2.0 * PI * y)
    alat = abs(lat_deg)
    ah = [_interpc(NIELL_COEF[k], alat) - _interpc(NIELL_COEF[k + 3], alat) * cosy for k in range(3)]
    aw = [_interpc(NIELL_COEF[k + 6], alat) for k in range(3)]
    dm = (1.0 / libm.sin(el_rad) - _mapf(el_rad, NIELL_AHT[0], NIELL_AHT[1], NIELL_AHT[2])) * (height_m / KM_TO_M)
    mh = _mapf(el_rad, ah[0], ah[1], ah[2]) + dm
    mw = _mapf(el_rad, aw[0], aw[1], aw[2])
    return zhd_m * mh + zwd_m * mw


def sat_model(
    eph: Sp3Ephemeris,
    sat: str,
    rx_ecef_m: tuple[float, float, float],
    b_m: float,
    p_meas_m: float,
    t_rx_j2000_s: float,
    t_rx_sod_s: float,
    doy: float,
    iono_on: bool,
    tropo_on: bool,
    klobuchar_alpha: tuple[float, float, float, float],
    klobuchar_beta: tuple[float, float, float, float],
    met: tuple[float, float, float],
) -> dict | None:
    tau = p_meas_m / C_M_S
    t_tx = t_rx_j2000_s - tau
    sat_pos = (0.0, 0.0, 0.0)
    dt_sat = 0.0
    for _ in range(TRANSMIT_TIME_ITERATIONS):
        res = eph.position_clock_at(sat, t_tx)
        if res is None:
            return None
        sat_pos, dt_sat = res
        rho0 = _norm3(
            sat_pos[0] - rx_ecef_m[0],
            sat_pos[1] - rx_ecef_m[1],
            sat_pos[2] - rx_ecef_m[2],
        )
        tau = rho0 / C_M_S
        t_tx = t_rx_j2000_s - tau

    sat_rot = _sagnac_rotate(sat_pos, tau)
    rho = _norm3(
        sat_rot[0] - rx_ecef_m[0],
        sat_rot[1] - rx_ecef_m[1],
        sat_rot[2] - rx_ecef_m[2],
    )
    (lat_rad, lon_rad, height_m), az_rad, el_rad = geodetic_enu_az_el(rx_ecef_m, sat_rot)
    if rx_ecef_m[0] * rx_ecef_m[0] + rx_ecef_m[1] * rx_ecef_m[1] + rx_ecef_m[2] * rx_ecef_m[2] <= 0.0:
        az_rad = 0.0
        el_rad = PI / 2.0

    iono_gated = height_m < -1.0e3 or el_rad <= 0.0
    iono_m = 0.0
    if iono_on and not iono_gated:
        lat_deg = lat_rad * 180.0 / PI
        lon_deg = lon_rad * 180.0 / PI
        az_deg = az_rad * 180.0 / PI
        el_deg = el_rad * 180.0 / PI
        iono_m = klobuchar_l1_m(
            lat_deg, lon_deg, az_deg, el_deg, t_rx_sod_s, klobuchar_alpha, klobuchar_beta
        )

    tropo_m = 0.0
    if tropo_on:
        tropo_m = saastamoinen_niell_m(el_rad, lat_rad, height_m, met[0], met[1], met[2], doy)

    p_hat_m = rho + b_m - C_M_S * dt_sat + iono_m + tropo_m

    if iono_on:
        iono_var = 0.0 if iono_gated else (iono_m * BROADCAST_IONOSPHERE_ERROR_FACTOR) ** 2
    else:
        iono_var = UNCORRECTED_IONOSPHERE_ERROR_M * UNCORRECTED_IONOSPHERE_ERROR_M

    if tropo_on:
        tropo_std = TROPOSPHERE_MODEL_ERROR_M / (libm.sin(el_rad) + 0.1)
        tropo_var = tropo_std * tropo_std
    else:
        tropo_var = UNCORRECTED_TROPOSPHERE_ERROR_M * UNCORRECTED_TROPOSPHERE_ERROR_M

    el_clamped = ERROR_MODEL_MIN_ELEVATION_RAD if el_rad < ERROR_MODEL_MIN_ELEVATION_RAD else el_rad
    varr = PHASE_ERROR_BASE_M * PHASE_ERROR_BASE_M + PHASE_ERROR_ELEVATION_M * PHASE_ERROR_ELEVATION_M / libm.sin(el_clamped)
    varr *= CODE_PHASE_ERROR_RATIO * CODE_PHASE_ERROR_RATIO
    variance_m2 = 0.0 + CODE_BIAS_ERROR_M * CODE_BIAS_ERROR_M + iono_var + tropo_var + varr

    dx = sat_rot[0] - rx_ecef_m[0]
    dy = sat_rot[1] - rx_ecef_m[1]
    dz = sat_rot[2] - rx_ecef_m[2]
    n = math.sqrt(dx * dx + dy * dy + dz * dz)
    los = (dx / n, dy / n, dz / n)

    return {
        "tau_s": tau,
        "t_tx_j2000_s": t_tx,
        "sat_ecef_m": sat_pos,
        "dt_sat_s": dt_sat,
        "theta_rad": OMEGA_E_DOT_RAD_S * tau,
        "sat_rot_ecef_m": sat_rot,
        "rho_m": rho,
        "az_rad": az_rad,
        "el_rad": el_rad,
        "iono_m": iono_m,
        "tropo_m": tropo_m,
        "p_hat_m": p_hat_m,
        "variance_m2": variance_m2,
        "weight": 1.0 / variance_m2,
        "los": los,
    }


def invert_symmetric_pd(mat: list[list[float]]) -> list[list[float]]:
    p = len(mat)
    L = [[0.0] * p for _ in range(p)]
    for i in range(p):
        for j in range(i + 1):
            s = mat[i][j]
            for k in range(j):
                s -= L[i][k] * L[j][k]
            if i == j:
                L[i][j] = math.sqrt(s)
            else:
                L[i][j] = s / L[j][j]
    Li = [[0.0] * p for _ in range(p)]
    for i in range(p):
        Li[i][i] = 1.0 / L[i][i]
        for j in range(i):
            s = 0.0
            for k in range(j, i):
                s -= L[i][k] * Li[k][j]
            Li[i][j] = s / L[i][i]
    inv = [[0.0] * p for _ in range(p)]
    for i in range(p):
        for j in range(p):
            s = 0.0
            for k in range(p):
                s += Li[k][i] * Li[k][j]
            inv[i][j] = s
    return inv


def rtklib_step(
    los_list: list[tuple[float, float, float]],
    weights: list[float],
    residuals_m: list[float],
) -> list[float]:
    n_params = 4
    normal = [[0.0] * n_params for _ in range(n_params)]
    for los, w in zip(los_list, weights):
        row = (-los[0], -los[1], -los[2], 1.0)
        for i in range(n_params):
            for j in range(n_params):
                normal[i][j] += row[i] * w * row[j]
    q = invert_symmetric_pd(normal)
    rhs = [0.0] * n_params
    for los, w, r in zip(los_list, weights, residuals_m):
        row = (-los[0], -los[1], -los[2], 1.0)
        for i in range(n_params):
            rhs[i] += row[i] * w * r
    dx = []
    for q_row in q:
        s = 0.0
        for j in range(n_params):
            s += q_row[j] * rhs[j]
        dx.append(s)
    return dx
