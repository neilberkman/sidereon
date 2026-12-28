#!/usr/bin/env python3
"""Write the made-up SP3 day of 2020-06-25: 90 satellites at 5 minutes.

Each orbit is one numerically integrated arc over the day, so it is as smooth as a
real one. Its initial state and radiation pressure terms are fitted to positions near
the truth: for GPS those of the IGS final combination, for the other systems those of
the broadcast records. GPS clocks are those of the IGS final combination less the
straight line that separates its time scale from broadcast GPS time, the others a
polynomial through the broadcast clocks. The result is no product of any analysis
center. The last epoch has no clocks.

    python3 made_up_day.py <folder with the inputs> ../../tests/fixtures

The inputs, from https://igs.bkg.bund.de/root_ftp/IGS, decompressed:
    products/orbits/2111/igs21114.sp3 igs21114.clk igs21115.sp3 igs21117.erp
    BRDC/2020/177/BRDC00WRD_R_20201770000_01D_MN.rnx
needs: numpy, scipy, pyerfa
"""

import math
import sys
from multiprocessing import Pool
from pathlib import Path

import erfa
import numpy as np
from scipy.integrate import solve_ivp

OUTPUT = "sp3/made_up_day_20201770000_01D_05M.sp3"
SATELLITES = (
    [f"G{n:02d}" for n in range(1, 33) if n != 23]
    + [f"R{n:02d}" for n in range(1, 27) if n not in (6, 10, 22, 25)]
    + [f"E{n:02d}" for n in (1, 2, 3, 4, 5, 7, 8, 9, 11, 12, 13, 14, 15, 18, 19, 21, 24, 25, 26, 27, 30, 31, 33, 36)]
    + [f"C{n:02d}" for n in (6, 7, 8, 9, 10, 11, 12, 13, 14, 16)]
    + ["J01", "J02", "J03"]
)
STEP_S = 300
EPOCHS = 289
# 2020-06-25 00:00:00 GPS time: day of the month, week and seconds of week.
DAY, WEEK, WEEK_SECONDS = 25, 2111, 345600
MJD = 59025
TT_MINUS_GPST, GPST_MINUS_UTC, GPST_MINUS_BDT = 51.184, 18.0, 14.0

LIGHT = 299792458.0
GM_EARTH, EARTH_RADIUS = 3.986004415e14, 6378136.3
GM_SUN, GM_MOON, AU = 1.32712440018e20, 4.902800066e12, 1.495978707e11
SUN_RADIUS = 6.957e8
DEGREE = 8
LOVE_NUMBER = 0.3
EARTH_RATE = {"G": 7.2921151467e-5, "J": 7.2921151467e-5, "E": 7.2921151467e-5, "C": 7.2921150e-5}
GM_BROADCAST = {"G": 3.9860050e14, "J": 3.9860050e14, "E": 3.986004418e14, "C": 3.986004418e14}


# --- inputs -----------------------------------------------------------------------


def sp3_positions(path):
    """Positions in metres by satellite and minute of the file's first day."""
    found, minute = {}, None
    for line in path.read_text().splitlines():
        if line.startswith("*"):
            minute = int(line[14:16]) * 60 + int(line[17:19])
        elif line.startswith("P"):
            position = [float(line[4 + 14 * i : 18 + 14 * i]) * 1e3 for i in range(3)]
            found.setdefault(line[1:4], {})[minute] = np.array(position)
    return found


def clk_clocks(path):
    """Satellite clocks in seconds by satellite and second of day, at 5 minutes."""
    found = {}
    for line in path.read_text().splitlines():
        if line.startswith("AS "):
            part = line.split()
            second = int(part[5]) * 3600 + int(part[6]) * 60 + float(part[7])
            if second % STEP_S == 0.0:
                found.setdefault(part[1], {})[second] = float(part[9])
    return found


def broadcast_records(path):
    """The records of the satellites: seconds of the day of the clock epoch in GPS time,
    the clock terms and the orbit terms."""
    lines = path.read_text().splitlines()
    index = next(i for i, line in enumerate(lines) if "END OF HEADER" in line) + 1
    length = {"G": 8, "R": 4, "E": 8, "C": 8, "J": 8, "S": 4, "I": 8}
    found = {}
    while index < len(lines):
        block = lines[index : index + length[lines[index][0]]]
        index += len(block)
        first = block[0]
        satellite = first[:3]
        if satellite not in SATELLITES:
            continue
        day, hour, minute, second = (int(first[a:b]) for a, b in ((12, 14), (15, 17), (18, 20), (21, 23)))
        epoch = (day - DAY) * 86400.0 + hour * 3600 + minute * 60 + second
        epoch += {"R": GPST_MINUS_UTC, "C": GPST_MINUS_BDT}.get(satellite[0], 0.0)
        number = lambda text: float(text.strip() or 0.0)
        clock = [number(first[23 + 19 * i : 42 + 19 * i]) for i in range(3)]
        orbit = [number(line[4 + 19 * i : 23 + 19 * i]) for line in block[1:] for i in range(4)]
        found.setdefault(satellite, []).append((epoch, clock, orbit))
    return found


def kepler_position(system, orbit, sow):
    """Earth-fixed position of a Keplerian record at a time of week of its system."""
    crs, delta_n, m0, cuc, ecc, cus, root_a, toe, cic, omega0, cis, i0, crc, omega, omega_dot, idot = orbit[1:17]
    rate, a = EARTH_RATE[system], root_a**2
    t = sow - toe
    mean = m0 + (math.sqrt(GM_BROADCAST[system] / a**3) + delta_n) * t
    anomaly = mean
    for _ in range(30):
        anomaly = mean + ecc * math.sin(anomaly)
    phi = math.atan2(math.sqrt(1 - ecc**2) * math.sin(anomaly), math.cos(anomaly) - ecc) + omega
    s2, c2 = math.sin(2 * phi), math.cos(2 * phi)
    u = phi + cus * s2 + cuc * c2
    r = a * (1 - ecc * math.cos(anomaly)) + crs * s2 + crc * c2
    i = i0 + idot * t + cis * s2 + cic * c2
    node = omega0 + (omega_dot - rate) * t - rate * toe
    x, y = r * math.cos(u), r * math.sin(u)
    return np.array(
        [
            x * math.cos(node) - y * math.cos(i) * math.sin(node),
            x * math.sin(node) + y * math.cos(i) * math.cos(node),
            y * math.sin(i),
        ]
    )


def broadcast_source(satellite, records):
    """Positions of the records at 15 minutes, and clocks for the ionosphere-free code."""
    system = satellite[0]
    records = sorted(records, key=lambda record: record[0])
    positions, clocks = {}, {}
    if system == "R":
        # The state vectors as they stand, at their own epochs.
        for epoch, clock, orbit in records:
            if 0.0 <= epoch <= 86400.0:
                positions[epoch] = np.array([orbit[0], orbit[4], orbit[8]]) * 1e3
                clocks[epoch] = clock[0]
        return positions, clocks
    shift = GPST_MINUS_BDT if system == "C" else 0.0
    toe = lambda record: record[2][8] - WEEK_SECONDS + shift
    for second in range(0, 86401, 900):
        record = min(records, key=lambda record: abs(toe(record) - second))
        epoch, (a0, a1, a2), orbit = record
        if abs(toe(record) - second) > 7200:
            continue
        positions[float(second)] = kepler_position(system, orbit, second + WEEK_SECONDS - shift)
        t = second - epoch
        clock = a0 + a1 * t + a2 * t * t
        if system == "C":
            # From B3I to the ionosphere-free code of B1I and B2I.
            f1, f2 = 1561.098**2, 1207.14**2
            clock -= (f1 * orbit[22] - f2 * orbit[23]) / (f1 - f2)
        clocks[float(second)] = clock
    return positions, clocks


# --- frames and forces ------------------------------------------------------------


class Model:
    """Forces on a satellite in the celestial frame, and the frame's rotation."""

    def __init__(self, gravity, earth_orientation):
        self.c, self.s = gravity
        self.xp, self.yp, self.dut1 = earth_orientation
        self.npb = [self._bias_precession_nutation(second) for second in (0.0, 86400.0)]
        # Sun and Moon at 10 minutes, for interpolation.
        self.grid = np.arange(-1200.0, 86400.0 + 1801.0, 600.0)
        self.sun = np.array([self._sun(second) for second in self.grid])
        self.moon = np.array([self._moon(second) for second in self.grid])

    @staticmethod
    def _tt(second):
        return 2400000.5 + MJD, (second + TT_MINUS_GPST) / 86400.0

    def _bias_precession_nutation(self, second):
        return erfa.c2ixys(*erfa.xys06a(*self._tt(second)))

    def _sun(self, second):
        heliocentric, _ = erfa.epv00(*self._tt(second))
        return -np.array(heliocentric["p"]) * AU

    def _moon(self, second):
        return np.array(erfa.moon98(*self._tt(second))["p"]) * AU

    @staticmethod
    def _interpolate(grid, table, second):
        k = min(max(int((second - grid[0]) // 600.0) - 1, 0), len(grid) - 4)
        t = (second - grid[k]) / 600.0
        weights = [
            -(t - 1) * (t - 2) * (t - 3) / 6,
            t * (t - 2) * (t - 3) / 2,
            -t * (t - 1) * (t - 3) / 2,
            t * (t - 1) * (t - 2) / 6,
        ]
        return sum(weight * table[k + i] for i, weight in enumerate(weights))

    def to_terrestrial(self, second):
        """The rotation from the celestial to the terrestrial frame."""
        part = second / 86400.0
        npb = self.npb[0] * (1 - part) + self.npb[1] * part
        ut1 = second - GPST_MINUS_UTC + self.dut1[0] + self.dut1[1] * part
        angle = erfa.era00(2400000.5 + MJD, ut1 / 86400.0)
        polar = erfa.pom00(self.xp[0] + self.xp[1] * part, self.yp[0] + self.yp[1] * part, 0.0)
        cos, sin = math.cos(angle), math.sin(angle)
        spin = np.array([[cos, sin, 0.0], [-sin, cos, 0.0], [0.0, 0.0, 1.0]])
        return polar @ spin @ npb

    def gravity(self, r):
        """Acceleration of the Earth's field at terrestrial positions, shape (n, 3)."""
        # Recursions of Cunningham.
        size = DEGREE + 2
        x, y, z = r.T
        r2 = x * x + y * y + z * z
        rho = EARTH_RADIUS**2 / r2
        x0, y0, z0 = (EARTH_RADIUS * axis / r2 for axis in (x, y, z))
        v = np.zeros((size, size, len(r)))
        w = np.zeros_like(v)
        v[0, 0] = EARTH_RADIUS / np.sqrt(r2)
        for m in range(size):
            if m > 0:
                v[m, m] = (2 * m - 1) * (x0 * v[m - 1, m - 1] - y0 * w[m - 1, m - 1])
                w[m, m] = (2 * m - 1) * (x0 * w[m - 1, m - 1] + y0 * v[m - 1, m - 1])
            for n in range(m + 1, size):
                v[n, m] = (2 * n - 1) / (n - m) * z0 * v[n - 1, m]
                w[n, m] = (2 * n - 1) / (n - m) * z0 * w[n - 1, m]
                if n > m + 1:
                    v[n, m] -= (n + m - 1) / (n - m) * rho * v[n - 2, m]
                    w[n, m] -= (n + m - 1) / (n - m) * rho * w[n - 2, m]
        total = np.zeros((3, len(r)))
        for n in range(DEGREE + 1):
            for m in range(n + 1):
                c, s = self.c[n, m], self.s[n, m]
                if m == 0:
                    total[0] -= c * v[n + 1, 1]
                    total[1] -= c * w[n + 1, 1]
                else:
                    factor = (n - m + 2) * (n - m + 1)
                    total[0] += 0.5 * (
                        -c * v[n + 1, m + 1] - s * w[n + 1, m + 1]
                        + factor * (c * v[n + 1, m - 1] + s * w[n + 1, m - 1])
                    )
                    total[1] += 0.5 * (
                        -c * w[n + 1, m + 1] + s * v[n + 1, m + 1]
                        + factor * (-c * w[n + 1, m - 1] + s * v[n + 1, m - 1])
                    )
                total[2] += (n - m + 1) * (-c * v[n + 1, m] - s * w[n + 1, m])
        return (total * GM_EARTH / EARTH_RADIUS**2).T

    def rates(self, second, flat, radiation):
        """Time derivatives of the states of several arcs of one satellite."""
        state = flat.reshape(-1, 6)
        r, v = state[:, :3], state[:, 3:]
        rotation = self.to_terrestrial(second)
        acceleration = self.gravity(r @ rotation.T) @ rotation
        sun = self._interpolate(self.grid, self.sun, second)
        moon = self._interpolate(self.grid, self.moon, second)
        distance = np.linalg.norm(r, axis=1)
        for body, gm in ((sun, GM_SUN), (moon, GM_MOON)):
            d = body - r
            away = np.linalg.norm(body)
            acceleration += gm * (d / np.linalg.norm(d, axis=1)[:, None] ** 3 - body / away**3)
            # The tide this body raises in the Earth.
            cosine = (r @ body / (distance * away))[:, None]
            size = 0.5 * LOVE_NUMBER * gm / away**3 * EARTH_RADIUS**5 / distance[:, None] ** 4
            acceleration += size * ((3 - 15 * cosine**2) * r / distance[:, None] + 6 * cosine * body / away)
        # The relativistic term of the Earth's field.
        term = 4 * GM_EARTH / distance - np.sum(v * v, axis=1)
        along = 4 * np.sum(r * v, axis=1)
        scale = (GM_EARTH / (LIGHT**2 * distance**3))[:, None]
        acceleration += scale * (term[:, None] * r + along[:, None] * v)
        # Radiation pressure along the Sun, the solar panels and the third axis.
        toward_sun = sun - r
        toward_sun /= np.linalg.norm(toward_sun, axis=1)[:, None]
        panels = np.cross(-r, toward_sun)
        panels /= np.linalg.norm(panels, axis=1)[:, None]
        third = np.cross(toward_sun, panels)
        normal = np.cross(r, v)
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        node = np.cross([0.0, 0.0, 1.0], normal)
        node /= np.linalg.norm(node, axis=1)[:, None]
        cos_u = np.sum(r * node, axis=1) / distance
        sin_u = np.sum(r * np.cross(normal, node), axis=1) / distance
        # The part of the Sun that the Earth leaves visible, linear in the overlap.
        angle = np.arccos(np.clip(np.sum(-r * toward_sun, axis=1) / distance, -1.0, 1.0))
        earth, disc = np.arcsin(EARTH_RADIUS / distance), SUN_RADIUS / AU
        lit = np.clip((angle - (earth - disc)) / (2 * disc), 0.0, 1.0)
        d0, y0, b0, bc, bs = radiation.T
        acceleration += (lit * d0)[:, None] * toward_sun + (lit * y0)[:, None] * panels
        acceleration += (lit * (b0 + bc * cos_u + bs * sin_u))[:, None] * third
        return np.hstack([v, acceleration]).ravel()

    def arcs(self, parameters, seconds):
        """Terrestrial positions of arcs, shape (arc, epoch, 3), from initial state
        (m, m/s) and radiation terms (nm/s²)."""
        radiation = parameters[:, 6:] * 1e-9
        solved = solve_ivp(
            lambda second, y: self.rates(second, y, radiation),
            (0.0, 86400.0),
            parameters[:, :6].ravel(),
            method="DOP853",
            t_eval=seconds,
            rtol=1e-11,
            atol=1e-5,
            max_step=600.0,
        )
        assert solved.success, solved.message
        inertial = solved.y.reshape(len(parameters), 6, len(seconds))[:, :3]
        out = np.empty((len(parameters), len(seconds), 3))
        for index, second in enumerate(seconds):
            out[:, index] = inertial[:, :, index] @ self.to_terrestrial(second).T
        return out


def fit(model, positions):
    """The positions of the arc nearest to `positions`, at the epochs of the file, and
    the RMS distance to them."""
    seconds = np.array(sorted(positions))
    observed = np.array([positions[second] for second in seconds])
    inertial = np.array([p @ model.to_terrestrial(t) for t, p in zip(seconds, observed)])
    # The first state from a polynomial through the first positions.
    count = 8
    scale = seconds[count - 1] - seconds[0]
    terms = np.polynomial.polynomial.polyfit((seconds[:count] - seconds[0]) / scale, inertial[:count], count - 1)
    at = -seconds[0] / scale
    start = np.polynomial.polynomial.polyval(at, terms)
    velocity = np.polynomial.polynomial.polyval(at, np.polynomial.polynomial.polyder(terms)) / scale
    parameters = np.concatenate([start, velocity, [-90.0, 0.0, 0.0, 0.0, 0.0]])
    steps = np.array([10.0] * 3 + [1e-3] * 3 + [1.0] * 5)
    grid = np.unique(np.concatenate([seconds, np.arange(EPOCHS) * float(STEP_S)]))
    chosen = np.searchsorted(grid, seconds)
    for _ in range(5):
        batch = np.vstack([parameters, parameters + np.diag(steps)])
        arcs = model.arcs(batch, grid)[:, chosen]
        residual = (observed - arcs[0]).ravel()
        design = ((arcs[1:] - arcs[0]).reshape(len(steps), -1) / steps[:, None]).T
        norm = np.linalg.norm(design, axis=0)
        change = np.linalg.lstsq(design / norm, residual, rcond=1e-10)[0] / norm
        parameters = parameters + change
        if np.linalg.norm(change[:3]) < 1e-4:
            break
    arc = model.arcs(parameters[None, :], grid)[0]
    distance = np.linalg.norm(arc[chosen] - observed, axis=1)
    out = arc[np.searchsorted(grid, np.arange(EPOCHS) * float(STEP_S))]
    return out, math.sqrt(np.mean(distance**2)), parameters


# --- output -----------------------------------------------------------------------


def smooth_clocks(clocks):
    """A parabola through broadcast clocks, without the ones far from it."""
    seconds = np.array(sorted(clocks))
    values = np.array([clocks[second] for second in seconds])
    keep = np.ones(len(seconds), bool)
    for _ in range(4):
        terms = np.polynomial.polynomial.polyfit(seconds[keep] / 86400.0, values[keep], 2)
        residual = values - np.polynomial.polynomial.polyval(seconds / 86400.0, terms)
        keep = np.abs(residual) <= max(4.0 * np.std(residual[keep]), 1e-9)
    return np.polynomial.polynomial.polyval(np.arange(EPOCHS) * STEP_S / 86400.0, terms)


def time_scale_line(igs_clocks, records):
    """Line in seconds, by day, from broadcast GPS time to the time scale of the IGS
    clocks: a fit to the medians over the satellites."""
    differences = {}
    for satellite, series in igs_clocks.items():
        if satellite in records:
            for second, value in broadcast_source(satellite, records[satellite])[1].items():
                if second in series:
                    differences.setdefault(second, []).append(series[second] - value)
    seconds = np.array(sorted(differences))
    medians = [np.median(differences[second]) for second in seconds]
    return np.polynomial.polynomial.polyfit(seconds / 86400.0, medians, 1)


def file_text(orbits, clocks):
    lines = [
        f"#dP2020  6 25  0  0  0.00000000{EPOCHS:8d} ORBIT IGb14 FIT  TST",
        f"## {WEEK} {WEEK_SECONDS:.8f} {STEP_S:14.8f} {MJD} 0.0000000000000",
    ]
    rows = [SATELLITES[i : i + 17] for i in range(0, len(SATELLITES), 17)]
    for index, row in enumerate(rows):
        count = f"+  {len(SATELLITES):3d}   " if index == 0 else "+        "
        lines.append(count + "".join(row) + "  0" * (17 - len(row)))
    for row in rows:
        # Exponents of 2 in millimetres: 13 cm for GPS, 1 m for the other systems.
        accuracy = "".join("  7" if name[0] == "G" else " 10" for name in row)
        lines.append("++       " + accuracy + "  0" * (17 - len(row)))
    lines += [
        "%c M  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc",
        "%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc",
        "%f  1.2500000  1.025000000  0.00000000000  0.000000000000000",
        "%f  0.0000000  0.000000000  0.00000000000  0.000000000000000",
        "%i    0    0    0    0      0      0      0      0         0",
        "%i    0    0    0    0      0      0      0      0         0",
        "/* MADE-UP DAY: ARCS FITTED TO THE IGS FINAL COMBINATION (GPS)",
        "/* AND TO BROADCAST RECORDS (OTHER SYSTEMS). NOT A PRODUCT OF",
        "/* ANY ANALYSIS CENTER.",
        "/*",
    ]
    for index in range(EPOCHS):
        minutes = index * STEP_S // 60
        day, minutes = DAY + minutes // 1440, minutes % 1440
        lines.append(f"*  2020  6 {day:2d} {minutes // 60:2d} {minutes % 60:2d}  0.00000000")
        for satellite in SATELLITES:
            x, y, z = orbits[satellite][index] / 1e3
            clock = clocks[satellite][index] * 1e6 if index < EPOCHS - 1 else 999999.999999
            lines.append(f"P{satellite}{x:14.6f}{y:14.6f}{z:14.6f}{clock:14.6f}")
    return "\n".join(lines) + "\nEOF\n"


def gravity_field(path):
    """Coefficients without normalisation."""
    c, s = np.zeros((DEGREE + 1, DEGREE + 1)), np.zeros((DEGREE + 1, DEGREE + 1))
    for line in path.read_text().splitlines():
        part = line.replace("D", "e").split()
        if part and part[0] == "gfc" and int(part[1]) <= DEGREE:
            n, m = int(part[1]), int(part[2])
            factor = math.sqrt((2 * n + 1) * (2 - (m == 0)) * math.factorial(n - m) / math.factorial(n + m))
            c[n, m], s[n, m] = float(part[3]) * factor, float(part[4]) * factor
    c[0, 0] = 1.0
    return c, s


def earth_orientation(path):
    """Pole (radians) and UT1-UTC (seconds) at the start of the day and their change
    over it, from the daily values of an IGS ERP file."""
    rows = {}
    for line in path.read_text().splitlines():
        part = line.split()
        if len(part) > 5 and part[0].startswith("5902"):
            rows[float(part[0])] = np.array([float(part[1]), float(part[2]), float(part[3])])
    before, after, next_day = rows[MJD - 0.5], rows[MJD + 0.5], rows[MJD + 1.5]
    start, end = (before + after) / 2, (after + next_day) / 2
    arcsecond = math.pi / 648000 * 1e-6
    units = (arcsecond, arcsecond, 1e-7)
    return [(a * unit, (b - a) * unit) for a, b, unit in zip(start, end, units)]


def one(job):
    satellite, model, positions = job
    return satellite, *fit(model, positions)


def main():
    source, fixtures = Path(sys.argv[1]), Path(sys.argv[2])
    model = Model(gravity_field(fixtures / "icgem/egm96_d36.gfc"), earth_orientation(source / "igs21117.erp"))
    igs, following = (sp3_positions(source / name) for name in ("igs21114.sp3", "igs21115.sp3"))
    igs_clocks = clk_clocks(source / "igs21114.clk")
    records = broadcast_records(source / "BRDC00WRD_R_20201770000_01D_MN.rnx")
    line = time_scale_line(igs_clocks, records)
    print("IGS clocks less broadcast GPS time:", line * LIGHT, "m")
    jobs, clocks = [], {}
    for satellite in SATELLITES:
        if satellite[0] == "G":
            positions = {60.0 * minute: p for minute, p in igs[satellite].items()}
            positions[86400.0] = following[satellite][0]
            known = np.array(sorted(igs_clocks[satellite]))
            values = np.array([igs_clocks[satellite][second] for second in known])
            seconds = np.arange(EPOCHS) * STEP_S
            clocks[satellite] = np.interp(seconds, known, values)
            clocks[satellite] -= np.polynomial.polynomial.polyval(seconds / 86400.0, line)
        else:
            positions, broadcast = broadcast_source(satellite, records[satellite])
            clocks[satellite] = smooth_clocks(broadcast)
        jobs.append((satellite, model, positions))
    orbits = {}
    with Pool() as pool:
        for satellite, orbit, rms, parameters in pool.imap(one, jobs):
            orbits[satellite] = orbit
            print(satellite, f"{rms:.3f} m", np.round(parameters[6:], 1), flush=True)
    (fixtures / OUTPUT).write_text(file_text(orbits, clocks))


if __name__ == "__main__":
    main()
