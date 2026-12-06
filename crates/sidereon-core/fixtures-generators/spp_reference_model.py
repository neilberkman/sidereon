"""Reference GPS L1 single-point-positioning residual and selection model.

Evaluates the reference SPP forward model used by the trace fixtures:
- SP3 position: RTKLIB preceph.c sliding-window degree-10 Neville in metres
  with OMGE per-node Earth rotation into the query-epoch frame.
- SP3 clock: RTKLIB preceph.c linear interpolation between adjacent product
  epochs in seconds (endpoint hold outside the product, absent across clock
  events).
- Range: two-iteration geometric light-time and closed-form Z Sagnac rotation.
- Local frame: Skyfield three-iteration AU-internal WGS84 geodetic and ENU.
- Corrections: IS-GPS-200 Klobuchar ionosphere and Saastamoinen + Niell (1996)
  troposphere.
- Transcendentals: rust_libm_port (libm 0.2.16 operation order).
"""

import ctypes

from datetime import datetime, timezone
import math
import os

from pathlib import Path
import struct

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
    """Parsed SP3 orbit and clock series matching default RTKLIB pephpos evaluation."""

    def __init__(self, path: Path):
        self.epochs: list[float] = []
        self.records: list[dict[str, tuple[tuple[float, float, float] | None, float | None, bool]]] = []

        current_map: dict[str, tuple[tuple[float, float, float] | None, float | None, bool]] | None = None
        for line in path.read_text().splitlines():
            if line.startswith("* "):
                self.epochs.append(_parse_sp3_epoch_j2000_s(line))
                current_map = {}
                self.records.append(current_map)
            elif line.startswith("P") and current_map is not None:
                sat = line[1:4].strip()
                x_km = float(line[4:18])
                y_km = float(line[18:32])
                z_km = float(line[32:46])
                clk_us = float(line[46:60])
                clk_event = len(line) > 74 and line[74] == "E"
                if (
                    (x_km == 0.0 and y_km == 0.0 and z_km == 0.0)
                    or abs(x_km) >= 999_999.999_999
                    or abs(y_km) >= 999_999.999_999
                    or abs(z_km) >= 999_999.999_999
                ):
                    pos_m = None
                else:
                    pos_m = (x_km * KM_TO_M, y_km * KM_TO_M, z_km * KM_TO_M)
                clk_s = None if abs(clk_us - 999_999.999_999) < 1.0e-6 else clk_us * US_TO_S
                current_map[sat] = (pos_m, clk_s, clk_event)

    def position_clock_at(self, sat: str, t_j2000_s: float) -> tuple[tuple[float, float, float], float] | None:
        n = len(self.epochs)
        if n < NEVILLE_POINTS:
            return None
        whole_s = math.floor(t_j2000_s)
        frac_s = t_j2000_s - whole_s
        if (whole_s - self.epochs[0]) + frac_s < -900.0 or (whole_s - self.epochs[-1]) + frac_s > 900.0:
            return None

        k = 0
        while k < n - 1 and ((self.epochs[k] - whole_s) - frac_s) < 0.0:
            k += 1
        before = max(0, k - 1)
        start = min(max(0, before - (NEVILLE_POINTS // 2)), n - NEVILLE_POINTS)

        t_off = [0.0] * NEVILLE_POINTS
        px = [0.0] * NEVILLE_POINTS
        py = [0.0] * NEVILLE_POINTS
        pz = [0.0] * NEVILLE_POINTS
        for j in range(NEVILLE_POINTS):
            idx = start + j
            rec = self.records[idx].get(sat)
            if rec is None or rec[0] is None:
                return None
            x_m, y_m, z_m = rec[0]
            tj = (self.epochs[idx] - whole_s) - frac_s
            theta = OMEGA_E_DOT_RAD_S * tj
            s = libm.sin(theta)
            c = libm.cos(theta)
            t_off[j] = tj
            px[j] = c * x_m - s * y_m
            py[j] = s * x_m + c * y_m
            pz[j] = z_m

        pos_m = (
            _neville(t_off, px),
            _neville(t_off, py),
            _neville(t_off, pz),
        )

        rec0 = self.records[before].get(sat)
        rec1 = self.records[before + 1].get(sat)
        c0 = None if rec0 is None else rec0[1]
        c1 = None if rec1 is None else rec1[1]
        t0 = (whole_s - self.epochs[before]) + frac_s
        t1 = (whole_s - self.epochs[before + 1]) + frac_s
        if t0 <= 0.0:
            clk_s = c0
        elif t1 >= 0.0:
            clk_s = c1
        elif rec1 is not None and rec1[2]:
            clk_s = None
        elif c0 is None or c1 is None:
            clk_s = None
        else:
            clk_s = (c1 * t0 - c0 * t1) / (t0 - t1)
        if clk_s is None:
            return None
        return pos_m, clk_s


def _neville(x: list[float], y: list[float]) -> float:
    n = len(y)
    c = list(y)
    for j in range(1, n):
        for i in range(n - j):
            c[i] = (x[i + j] * c[i] - x[i] * c[i + 1]) / (x[i + j] - x[i])
    return c[0]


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


SPP_SYSTEM_ORDER = "GRECJIS"
RTKLIB_SYSTEM_ORDER = "GREJCIS"
L1_HZ = 1_575_420_000.0


def satellite_order(sat: str) -> tuple[int, int]:
    return SPP_SYSTEM_ORDER.index(sat[0]), int(sat[1:])


class RtklibLeastSquares:
    def __init__(self):
        self.library = ctypes.CDLL(os.environ["SPP_BROADCAST_STATES"])
        self.library.lsq.argtypes = [
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]

    def selection_step(self, rows, systems):
        design = []
        residuals = []
        for sat, model in rows.items():
            std = math.sqrt(model["variance_m2"])
            design.extend(-value / std for value in model["los"])
            design.extend(float(system == sat[0]) / std for system in systems)
            residuals.append(model["residual_m"] / std)
        count = 3 + len(systems)
        delta = (ctypes.c_double * count)()
        covariance = (ctypes.c_double * (count * count))()
        if self.library.lsq(
            (ctypes.c_double * len(design))(*design),
            (ctypes.c_double * len(residuals))(*residuals),
            count, len(residuals), delta, covariance,
        ) or not all(map(math.isfinite, delta)):
            raise ValueError("singular selection")
        return list(delta)


class BroadcastEphemeris(RtklibLeastSquares):
    """RTKLIB broadcast states and clocks at pseudorange transmit epochs."""

    def __init__(self, mixed_nav: Path, glonass_nav: Path):
        super().__init__()
        self.library.spp_read_navigation.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        self.library.spp_broadcast_state.argtypes = [
            ctypes.c_char_p, ctypes.POINTER(ctypes.c_double), ctypes.c_double,
            ctypes.POINTER(ctypes.c_double),
        ]
        self.library.spp_troposphere.argtypes = [
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ]
        self.library.spp_troposphere.restype = ctypes.c_double
        if not self.library.spp_read_navigation(os.fsencode(mixed_nav), os.fsencode(glonass_nav)):
            raise ValueError("invalid broadcast navigation")

    def state_at(self, sat, epoch, pseudorange):
        civil = (ctypes.c_double * 6)(*epoch)
        state = (ctypes.c_double * 5)()
        if self.library.spp_broadcast_state(sat.encode(), civil, pseudorange, state):
            return tuple(state[:3]), state[3], state[4]
        return None

    def troposphere(self, geodetic, az, el):
        pos = (ctypes.c_double * 3)(*geodetic)
        azel = (ctypes.c_double * 2)(az, el)
        return self.library.spp_troposphere(pos, azel)

def compact_galileo_regression_delay(geodetic, elevation, sod, doy, coefficients):
    """Binary64 regression lock for the compact Galileo correction."""
    lat, lon, _ = geodetic
    rad = PI / 180.0
    lat = (lat * 180.0 / PI) * rad
    lon_deg = lon * 180.0 / PI
    lon = lon_deg * rad
    pole_lat, pole_lon = 80.37 * rad, -72.62 * rad
    dip = math.asin(
        libm.sin(lat) * libm.sin(pole_lat)
        + libm.cos(lat) * libm.cos(pole_lat) * libm.cos(lon - pole_lon)
    )
    magnetic_dip = math.atan(2.0 * math.tan(dip))
    modip = math.atan(math.tan(magnetic_dip) / math.sqrt(max(libm.cos(lat), 1e-12))) * RAD_TO_DEG
    ai0, ai1, ai2 = coefficients
    effective = (
        63.7 if not any(coefficients)
        else min(400.0, max(0.0, ai0 + ai1 * modip + ai2 * modip * modip))
    )
    local = (sod / 3600.0 + lon_deg / 15.0) % 24.0
    diurnal = 0.35 + 0.65 * (0.5 + 0.5 * libm.cos((local - 14.0) * (TAU / 24.0)))
    seasonal = 1.0 + 0.08 * libm.cos((doy - 172.0) * (TAU / 365.25))
    ratio = modip / 22.0
    equatorial = 1.0 + 0.35 * libm.exp(-(ratio * ratio))
    vertical_tec = (2.5 + 0.135 * effective) * diurnal * seasonal * equatorial
    projected = (6_371_000.0 / 6_821_000.0) * libm.cos(max(0.1, elevation * 180.0 / PI) * rad)
    mapping = 1.0 / math.sqrt(1.0 - projected * projected)
    return vertical_tec * mapping * (40.3e16 / (L1_HZ * L1_HZ))


def broadcast_sat_model(eph, sat, state, rx, clock_m, code_m, config):
    """First-order Sagnac range, single-frequency atmosphere and code variance."""
    position, satellite_clock, orbit_variance = state
    delta = tuple(a - b for a, b in zip(position, rx))
    length = _norm3(*delta)
    rho = length + OMEGA_E_DOT_RAD_S * (position[0] * rx[1] - position[1] * rx[0]) / C_M_S
    geodetic, az, el = geodetic_enu_az_el(rx, position)
    if rx == (0.0, 0.0, 0.0):
        az, el = 0.0, PI / 2.0
    system = sat[0]
    frequency = {
        "C": 1_561_098_000.0,
        "R": 1_602_000_000.0 + 562_500.0 * config["channels"].get(sat, 0),
    }.get(system, L1_HZ)
    ratio = L1_HZ / frequency
    iono = 0.0
    if config["iono_on"]:
        if geodetic[2] >= -1e3 and el > 0.0:
            if system == "E" and config["galileo"]:
                iono = compact_galileo_regression_delay(
                    geodetic, el, config["sod"], config["doy"], config["galileo"],
                )
            else:
                iono = klobuchar_l1_m(
                    geodetic[0] * 180.0 / PI, geodetic[1] * 180.0 / PI,
                    az * 180.0 / PI, el * 180.0 / PI, config["sod"],
                    *config["klobuchar"],
                ) * (ratio * ratio)
        iono_std = iono * BROADCAST_IONOSPHERE_ERROR_FACTOR
        iono_variance = iono_std * iono_std
    else:
        iono_variance = UNCORRECTED_IONOSPHERE_ERROR_M ** 2 * ((ratio * ratio) * (ratio * ratio))
    tropo = 0.0
    if config["tropo_on"]:
        tropo = eph.troposphere(geodetic, az, el)
        tropo_std = TROPOSPHERE_MODEL_ERROR_M / (libm.sin(el) + 0.1)
        tropo_variance = tropo_std * tropo_std
    else:
        tropo_variance = UNCORRECTED_TROPOSPHERE_ERROR_M ** 2
    sin_el = libm.sin(max(ERROR_MODEL_MIN_ELEVATION_RAD, el))
    code_variance = (
        PHASE_ERROR_BASE_M * PHASE_ERROR_BASE_M
        + PHASE_ERROR_ELEVATION_M * PHASE_ERROR_ELEVATION_M / sin_el
    ) * (CODE_PHASE_ERROR_RATIO * CODE_PHASE_ERROR_RATIO)
    if system == "R":
        code_variance = (1.5 * 1.5) * code_variance
    variance = orbit_variance + CODE_BIAS_ERROR_M ** 2 + iono_variance + tropo_variance + code_variance
    return {
        "el_rad": el,
        "residual_m": code_m - (rho + clock_m - C_M_S * satellite_clock + iono + tropo),
        "variance_m2": variance,
        "los": tuple(value / length for value in delta),
    }
