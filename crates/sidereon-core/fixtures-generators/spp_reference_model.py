"""Reference single-point-positioning residual and selection model.

Evaluates the reference SPP forward model used by the trace fixtures and the
broadcast solutions:
- SP3 position: RTKLIB preceph.c sliding-window degree-10 Neville in metres
  with OMGE per-node Earth rotation into the query-epoch frame.
- SP3 clock: RTKLIB preceph.c linear interpolation between adjacent product
  epochs in seconds (endpoint hold outside the product, absent across clock
  events).
- Trace range and unit line of sight: two-iteration geometric light-time and
  closed-form Z Sagnac rotation, which no reference evaluates: a regression lock
  of the crate's formula.
- Broadcast range and unit line of sight: RTKLIB `geodist` (the first-order
  Sagnac term on the transmission-epoch position).
- Receiver geodetic position: Skyfield 1.54 `wgs84.geographic_position_of` on
  the ITRS position in kilometres, its elevation in kilometres times 1000.
- Look angles: RTKLIB `satazel` at that position on the unit line of sight
  RTKLIB `geodist` forms.
- Corrections and variances: RTKLIB `ionocorr` (IONOOPT_BRDC, the GPS broadcast
  coefficients for every system), `tropcorr` (TROPOPT_SAAS), `tropmapf` and
  `varerr`, from the RTKLIB build named by SPP_MEASUREMENT, with the two
  statements of `rescode` that carry the ionosphere delay and variance from L1 to
  the satellite's carrier.
- Supplied-meteorology Saastamoinen zenith delays, which no RTKLIB function
  takes: a regression lock of the crate's formula, mapped by RTKLIB `tropmapf`.
- Remaining transcendentals: rust_libm_port (libm 0.2.16 operation order), and
  the portable libm preload for the C library and Skyfield.
"""

import ctypes

from datetime import datetime, timezone
import math
import os

from pathlib import Path
import struct

import numpy as np

import rust_libm_port as libm
import skyfield_reference


C_M_S = 299_792_458.0
L1_HZ = 1_575_420_000.0
OMEGA_E_DOT_RAD_S = 7.292_115_146_7e-5
KM_TO_M = 1_000.0
US_TO_S = 1.0e-6
PI = math.pi

TRANSMIT_TIME_ITERATIONS = 2
NEVILLE_POINTS = 11
GAP_THRESHOLD_FACTOR = 1.5

ELEVATION_MASK_RAD = 10.0 * PI / 180.0
# RTKLIB `prange`'s code-bias variance, SQR(ERR_CBIAS).
CODE_BIAS_ERROR_M = 0.3
SELECTION_STEP_TOL_M = 1.0e-4

MET_GATE_LOW_M = -100.0
MET_GATE_HI_M = 1.0e4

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


_SKYFIELD = None


def _skyfield():
    """Skyfield 1.54 with its elementary functions evaluated by the C library."""
    global _SKYFIELD
    if _SKYFIELD is None:
        import skyfield
        if skyfield.__version__ != "1.54":
            raise RuntimeError(f"Skyfield 1.54 is required, found {skyfield.__version__}")
        skyfield_reference.configure()
        from skyfield.framelib import itrs
        from skyfield.toposlib import wgs84
        from skyfield.units import Distance
        _SKYFIELD = itrs, wgs84, Distance
    return _SKYFIELD


class _ItrsPosition:
    """A geocentric position held in the ITRS frame, as Skyfield reads one."""

    center = 399

    def __init__(self, distance):
        self._distance = distance

    def frame_xyz(self, frame):
        itrs, _, _ = _skyfield()
        if frame is not itrs:
            raise ValueError("only the ITRS frame is held")
        return self._distance


def geodetic(ecef_m: tuple[float, float, float]) -> tuple[float, float, float]:
    """Skyfield 1.54 geodetic latitude and longitude (rad) and height (m)."""
    _, wgs84, distance = _skyfield()
    position = _ItrsPosition(distance(km=np.array([value / KM_TO_M for value in ecef_m])))
    place = wgs84.geographic_position_of(position)
    return (
        float(place.latitude.radians),
        float(place.longitude.radians),
        float(place.elevation.km) * KM_TO_M,
    )


_MEASUREMENT = None


def _measurement():
    """The RTKLIB build (SPP_MEASUREMENT) of the pntpos.c measurement terms."""
    global _MEASUREMENT
    if _MEASUREMENT is None:
        library = ctypes.CDLL(os.environ["SPP_MEASUREMENT"])
        d3 = ctypes.POINTER(ctypes.c_double)
        library.spp_geodist.argtypes = [d3, d3, d3]
        library.spp_geodist.restype = ctypes.c_double
        library.spp_satazel.argtypes = [d3, d3, d3]
        library.spp_satazel.restype = ctypes.c_double
        library.spp_ionocorr.argtypes = [
            ctypes.c_double, ctypes.c_double, d3, d3, d3, ctypes.c_int, ctypes.c_double, d3,
        ]
        library.spp_ionocorr.restype = None
        library.spp_tropcorr.argtypes = [d3, d3, ctypes.c_int, d3]
        library.spp_tropcorr.restype = None
        library.spp_tropmapf.argtypes = [ctypes.c_double, ctypes.c_double, d3, d3, d3]
        library.spp_tropmapf.restype = ctypes.c_double
        library.spp_varerr.argtypes = [ctypes.c_char, ctypes.c_double, ctypes.c_int]
        library.spp_varerr.restype = ctypes.c_double
        _MEASUREMENT = library
    return _MEASUREMENT


def _doubles(*values):
    return (ctypes.c_double * len(values))(*values)


def geodist(
    sat_ecef_m: tuple[float, float, float],
    rx_ecef_m: tuple[float, float, float],
) -> tuple[float, tuple[float, float, float]]:
    """RTKLIB `geodist`: the range with the first-order Sagnac term, and the unit line of sight."""
    unit = _doubles(0.0, 0.0, 0.0)
    rho = _measurement().spp_geodist(_doubles(*sat_ecef_m), _doubles(*rx_ecef_m), unit)
    if rho <= 0.0:
        raise ValueError("geodist refuses the satellite position")
    return rho, (unit[0], unit[1], unit[2])


def satazel(
    position: tuple[float, float, float],
    unit: tuple[float, float, float],
) -> tuple[float, float]:
    """RTKLIB `satazel` at a geodetic position on a unit line of sight."""
    azel = _doubles(0.0, 0.0)
    _measurement().spp_satazel(_doubles(*position), _doubles(*unit), azel)
    return azel[0], azel[1]


def look_angles(
    rx_ecef_m: tuple[float, float, float],
    sat_ecef_m: tuple[float, float, float],
) -> tuple[tuple[float, float, float], float, float]:
    """Skyfield geodetic position and RTKLIB `satazel` on the `geodist` line of sight."""
    position = geodetic(rx_ecef_m)
    _, unit = geodist(sat_ecef_m, rx_ecef_m)
    az_rad, el_rad = satazel(position, unit)
    return position, az_rad, el_rad


def receive_epoch_j2000(t_rx_j2000_s: float) -> tuple[float, float]:
    """RTKLIB `gtime_t` of a binary receive epoch: whole J2000 seconds and fraction."""
    whole = math.floor(t_rx_j2000_s)
    return float(whole), t_rx_j2000_s - whole


def ionosphere(
    receive_epoch: tuple[float, float],
    position: tuple[float, float, float],
    az_rad: float,
    el_rad: float,
    klobuchar: tuple[tuple[float, ...], tuple[float, ...]],
    corrected: bool,
    frequency_hz: float = L1_HZ,
) -> tuple[float, float]:
    """RTKLIB `ionocorr` delay and variance, carried to the carrier as `rescode` does."""
    out = _doubles(0.0, 0.0)
    _measurement().spp_ionocorr(
        receive_epoch[0], receive_epoch[1], _doubles(*klobuchar[0], *klobuchar[1]),
        _doubles(*position), _doubles(az_rad, el_rad), int(corrected), frequency_hz, out,
    )
    return out[0], out[1]


def troposphere(position, az_rad, el_rad, corrected):
    """RTKLIB `tropcorr` delay and variance."""
    out = _doubles(0.0, 0.0)
    _measurement().spp_tropcorr(_doubles(*position), _doubles(az_rad, el_rad), int(corrected), out)
    return out[0], out[1]


def code_variance(system: str, el_rad: float) -> float:
    """RTKLIB `varerr` with `prcopt_default` for a single-frequency code."""
    return _measurement().spp_varerr(system.encode(), el_rad, 0)


def saastamoinen_niell_m(
    receive_epoch: tuple[float, float],
    position: tuple[float, float, float],
    az_rad: float,
    el_rad: float,
    pressure_hpa: float,
    temperature_k: float,
    relative_humidity: float,
) -> float:
    """Saastamoinen zenith delays of supplied meteorology mapped by RTKLIB `tropmapf`.

    RTKLIB `tropmodel` forms its zenith delays from the standard atmosphere and
    takes no supplied meteorology, so the zenith delays are a regression lock of
    the crate's formula, with the hydrostatic gravity term at a below-ellipsoid
    height taken as zero, as `tropmodel` forms it.
    """
    lat_rad, _, height_m = position
    if el_rad <= 0.0 or height_m < MET_GATE_LOW_M or height_m > MET_GATE_HI_M:
        return 0.0
    t = temperature_k
    e = 6.108 * relative_humidity * libm.exp((17.15 * t - 4684.0) / (t - 38.45))
    hgt = 0.0 if height_m < 0.0 else height_m
    denom = 1.0 - 0.00266 * libm.cos(2.0 * lat_rad) - 0.00028 * hgt / 1e3
    zhd_m = 0.0022768 * pressure_hpa / denom
    zwd_m = 0.002277 * (1255.0 / t + 0.05) * e
    wet = _doubles(0.0)
    hydrostatic = _measurement().spp_tropmapf(
        receive_epoch[0], receive_epoch[1], _doubles(*position), _doubles(az_rad, el_rad), wet,
    )
    return zhd_m * hydrostatic + zwd_m * wet[0]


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
    position, az_rad, el_rad = look_angles(rx_ecef_m, sat_rot)
    if rx_ecef_m[0] * rx_ecef_m[0] + rx_ecef_m[1] * rx_ecef_m[1] + rx_ecef_m[2] * rx_ecef_m[2] <= 0.0:
        az_rad = 0.0
        el_rad = PI / 2.0

    receive_epoch = receive_epoch_j2000(t_rx_j2000_s)
    iono_m, iono_var = ionosphere(
        receive_epoch, position, az_rad, el_rad, (klobuchar_alpha, klobuchar_beta), iono_on,
    )

    tropo_m = 0.0
    if tropo_on:
        tropo_m = saastamoinen_niell_m(receive_epoch, position, az_rad, el_rad, *met)
    _, tropo_var = troposphere(position, az_rad, el_rad, tropo_on)

    p_hat_m = rho + b_m - C_M_S * dt_sat + iono_m + tropo_m

    variance_m2 = 0.0 + CODE_BIAS_ERROR_M * CODE_BIAS_ERROR_M + iono_var + tropo_var
    variance_m2 += code_variance(sat[0], el_rad)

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
        if not self.library.spp_read_navigation(os.fsencode(mixed_nav), os.fsencode(glonass_nav)):
            raise ValueError("invalid broadcast navigation")

    def state_at(self, sat, epoch, pseudorange):
        civil = (ctypes.c_double * 6)(*epoch)
        state = (ctypes.c_double * 5)()
        if self.library.spp_broadcast_state(sat.encode(), civil, pseudorange, state):
            return tuple(state[:3]), state[3], state[4]
        return None

def broadcast_sat_model(eph, sat, state, rx, clock_m, code_m, config):
    """RTKLIB `geodist` range and line of sight, `rescode` atmosphere and code variance."""
    position, satellite_clock, orbit_variance = state
    rho, los = geodist(position, rx)
    place = geodetic(rx)
    az, el = satazel(place, los)
    if rx == (0.0, 0.0, 0.0):
        az, el = 0.0, PI / 2.0
    system = sat[0]
    frequency = {
        "C": 1_561_098_000.0,
        "R": 1_602_000_000.0 + 562_500.0 * config["channels"].get(sat, 0),
    }.get(system, L1_HZ)
    iono, iono_variance = ionosphere(
        config["receive_epoch"], place, az, el, config["klobuchar"], config["iono_on"], frequency,
    )
    tropo, tropo_variance = troposphere(place, az, el, config["tropo_on"])
    variance = orbit_variance + CODE_BIAS_ERROR_M ** 2 + iono_variance + tropo_variance
    variance += code_variance(system, el)
    return {
        "el_rad": el,
        "residual_m": code_m - (rho + clock_m - C_M_S * satellite_clock + iono + tropo),
        "variance_m2": variance,
        "los": los,
    }
