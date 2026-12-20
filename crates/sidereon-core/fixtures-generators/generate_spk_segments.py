"""Write SPK kernels and state references for CSPICE N0067."""
import argparse
import ctypes as ct
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import struct

import spiceypy as sp

from cspice_portable import verify_cspice_portable

FRAMES = {"J2000": 1, "B1950": 2, "ECLIPJ2000": 17}
ARCHIVE_SHA256 = "0deae048443e11ca4d093cac651d9785d4f2594631a183d85a3d58949f4d0aa9"
GALILEO_SOURCE = "https://naif.jpl.nasa.gov/pub/naif/GLL/kernels/spk/s960730a.bsp"
GALILEO_SHA256 = "1ec42df2a16dc1c51ed369a570a969f1f7b06a95c2ed0e36132f44ea7e64f633"


def integers(values):
    return (ct.c_int * len(values))(*values)


def doubles(values):
    return (ct.c_double * len(values))(*values)


def writer_args(handle, target, center, frame, start, stop, label):
    return [
        ct.byref(ct.c_int(handle)), ct.byref(ct.c_int(target)),
        ct.byref(ct.c_int(center)), frame.encode(), ct.byref(ct.c_double(start)),
        ct.byref(ct.c_double(stop)), label.encode(),
    ]


def write_type1(args, epochs, lines):
    handle, target, center, frame, start, stop, label = args
    fn = sp.utils.libspicehelper.libspice.spkw01_
    fn(*writer_args(*args), ct.byref(ct.c_int(len(epochs))),
       doubles([word for line in lines for word in line]), doubles(epochs),
       ct.c_int(len(frame)), ct.c_int(len(label)))
    sp.check_for_spice_error(fn)


def write_type19(args, subtypes, degrees, bounds, epochs, packets, select_later):
    _, _, _, frame, _, _, label = args
    fn = sp.utils.libspicehelper.libspice.spkw19_
    fn(*writer_args(*args), ct.byref(ct.c_int(len(subtypes))),
       integers([len(times) for times in epochs]), integers(subtypes), integers(degrees),
       doubles([x for part in packets for row in part for x in row]),
       doubles([x for times in epochs for x in times]), doubles(bounds),
       ct.byref(ct.c_int(select_later)), ct.c_int(len(frame)), ct.c_int(len(label)))
    sp.check_for_spice_error(fn)


def samples(n, uneven=True):
    return [80.0 + 2.5 * i + (0.125 * (i % 5) if uneven else 0.0) for i in range(n)]


def packets(n, width=6, seed=0):
    return [
        [0.17 * (j + 1) * (i + 1) + 0.031 * ((i + j * 3 + seed) % 7) ** 2
         for j in range(width)]
        for i in range(n)
    ]


def around(t):
    return [math.nextafter(t, -math.inf), t, math.nextafter(t, math.inf)]


def request_epochs(start, stop, times):
    probes = [start, stop, (start + stop) * 0.5]
    for j in {0, 1, 2, 98, 99, 100, len(times) - 1}:
        if j < len(times):
            probes.extend(around(times[j]))
            if j + 1 < len(times):
                probes.extend(around((times[j] + times[j + 1]) * 0.5))
    return sorted({t for t in probes if start <= t <= stop})


def synthetic(path):
    path.unlink(missing_ok=True)
    handle = sp.spkopn(str(path), "SPK state records", 0)
    cases = []

    def segment(dtype, start, stop, times, frame="J2000", center=0, extra=()):
        target = 71000 + len(cases)
        label = f"Type {dtype} target {target}"
        cases.append((dtype, target, center, frame, sorted(set(request_epochs(start, stop, times) + list(extra)))))
        return (handle, target, center, frame, start, stop, label)

    for n in [1, 100, 103]:
        times = samples(n)
        lines = [
            [t] + [1.0 + 0.125 * j for j in range(15)]
            + packets(n)[i] + [(j + 1) * 1e-6 for j in range(45)]
            + ([2.0, 1.0, 1.0, 1.0] if n == 1 else [15.0, 14.0, 8.0, 6.0])
            for i, t in enumerate(times)
        ]
        args = segment(1, times[0] - 1.0, times[-1], times)
        write_type1(args, times, lines)

    for n, speed in [(1, 11.5), (100, 7.45), (103, 7.65)]:
        times = samples(n)
        start = times[0] - 1800.0
        stop = times[-1] + 2100.0
        args = segment(5, start, stop, times)
        states = [[7000.0 + i * 1.25, 20.0 * i, 20.0, 0.013, speed, 0.025]
                  for i in range(n)]
        sp.spkw05(*args, 398600.43, n, states, times)

    for dtype, choices in [(8, [(1, 2), (2, 6), (27, 30)]),
                           (9, [(1, 2), (2, 103), (27, 30)]),
                           (12, [(1, 2), (3, 6), (27, 15)]),
                           (13, [(1, 2), (5, 103), (27, 15)])]:
        writer = getattr(sp, f"spkw{dtype:02}")
        equal = dtype in (8, 12)
        for degree, n in choices:
            times = samples(n, not equal)
            args = segment(dtype, times[0], times[-1], times)
            writer(*args, degree, n, packets(n), *( (times[0], 2.5) if equal else (times,) ))

    for degree, n in [(0, 1), (2, 103), (31, 1)]:
        times = samples(n)
        stop = times[-1] + 3.0
        args = segment(14, times[0], stop, times)
        _, target, center, frame, start, stop, label = args
        sp.spk14b(handle, label, target, center, frame, start, stop, degree)
        rows = []
        for i, t in enumerate(times):
            end = times[i + 1] if i + 1 < n else stop
            rows.extend([(t + end) * 0.5, (end - t) * 0.5])
            rows.extend(packets(1, 6 * (degree + 1), i)[0])
        sp.spk14a(handle, n, rows, times)
        sp.spk14e(handle)

    for frame, eccentricity in [("J2000", 0.0), ("B1950", 0.2), ("ECLIPJ2000", 0.899)]:
        args = segment(17, 75.0, 150.0, [100.0, 124.0], frame)
        sp.spkw17(*args, 100.0, [11400.0, eccentricity, 0.0, 0.73, 0.11, -0.23,
                                 0.00071, 0.012, -0.00011], 0.45, 1.05)

    for flag, eccentricity in [(0, 0.24), (1, 0.03), (2, 0.0), (3, 0.25), (0, 1.3), (0, 1.0)]:
        args = segment(15, -21500.0, 17700.0, [100.0, 124.0])
        sp.spkw15(*args, 100.0, [0.0, -0.37, 0.87], [1.0, 0.0, 0.0], 12000.0,
                  eccentricity, flag, [0.023, -0.035, 0.99], 398600.43, 0.00108263, 6378.0)

    for subtype, width, degrees in [(0, 12, (3, 15)), (1, 6, (1, 15))]:
        for degree, n in [(degrees[0], 2), (degrees[1], 2), (degrees[1], 103)]:
            times = samples(n)
            frame = "ECLIPJ2000" if subtype else "B1950"
            args = segment(18, times[0], times[-1], times, frame)
            sp.spkw18(args[0], subtype, *args[1:], degree, packets(n, width), times)

    for select_later in (False, True):
        bounds = [80.0, 300.0, 600.0, 1000.0]
        subtypes = [0, 1, 2]
        degrees = [27, 27, 27] if select_later else [3, 1, 3]
        times = [[a + (b - a) * j / (n - 1) for j in range(n)]
                 for (a, b), n in zip(zip(bounds, bounds[1:]), [103, 30, 16])]
        rows = [packets(len(ts), width, i) for i, (ts, width) in enumerate(zip(times, [12, 6, 6]))]
        probes = [x for t in bounds[1:-1] for x in around(t)]
        args = segment(19, bounds[0], bounds[-1], [t for ts in times for t in ts], extra=probes)
        write_type19(args, subtypes, degrees, bounds, times, rows, select_later)

    bounds = samples(102, False)
    times = [[a, b] for a, b in zip(bounds, bounds[1:])]
    for select_later in (False, True):
        args = segment(19, bounds[0], bounds[-1], bounds)
        write_type19(args, [1] * len(times), [1] * len(times), bounds, times,
                     [packets(2, seed=i) for i in range(len(times))], select_later)

    # Two legs in different inertial frames, with an overlapping final segment.
    base = segment(8, 80.0, 82.5, [80.0, 82.5], "ECLIPJ2000")
    sp.spkw08(*base, 1, 2, packets(2), 80.0, 2.5)
    leg = segment(9, 80.0, 82.5, [80.0, 82.5], "B1950", center=base[1])
    sp.spkw09(*leg, 1, 2, packets(2, seed=1), [80.0, 82.5])
    sp.spkw09(*leg, 1, 2, packets(2, seed=2), [80.0, 82.5])
    sp.spkcls(handle)

    sp.furnsh(str(path))
    output = []
    for dtype, target, center, native, times in cases:
        observers = [center] if center == 0 else [center, 0]
        for observer in observers:
            for frame in dict.fromkeys([native, "J2000"] if center == 0 else FRAMES):
                for et in times:
                    result, _ = sp.spkgeo(target, et, frame, observer)
                    output.append([dtype, target, observer, FRAMES[frame], hex_bits(et),
                                   *[hex_bits(x) for x in result]])
    sp.kclear()
    return output


def hex_bits(x):
    return struct.pack(">d", x).hex()


def galileo(source, path):
    source_digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if source_digest != GALILEO_SHA256:
        raise ValueError(f"unexpected Galileo kernel SHA-256: {source_digest}")
    handle = sp.dafopr(str(source))
    sp.dafbfs(handle)
    while sp.daffna():
        descriptor = sp.dafgs()[:5]
        coverage, (target, center, frame, dtype, first, last) = sp.dafus(descriptor, 2, 6)
        if (target, center, dtype) == (-344, 5, 1):
            break
    else:
        raise ValueError("Galileo type-1 segment missing")
    words = sp.dafgda(handle, int(first), int(last))
    count = int(words[-1])
    index = 10
    n = 4
    epochs = words[71 * count + index:71 * count + index + n]
    start = max(float(coverage[0]), math.nextafter(words[71 * count + index - 1], math.inf))
    stop = min(float(coverage[1]), float(epochs[-1]))
    lines = words[71 * index:71 * (index + n)].reshape(n, 71)
    native = sp.frmnam(int(frame))
    path.unlink(missing_ok=True)
    excerpt = sp.spkopn(str(path), "SIDEREON GALILEO EXCERPT", 1024)
    sp.dafac(excerpt, [
        "Excerpt prepared by Neil Berkman, Sidereon.",
        f"Source data from {GALILEO_SOURCE}",
        f"Source SHA-256 {GALILEO_SHA256}",
    ])
    args = (excerpt, target, center, native, start, stop, "GALILEO S960730A TYPE 1")
    write_type1(args, epochs, lines)
    sp.spkcls(excerpt)
    cases = []
    for et in request_epochs(start, stop, epochs):
        ref, result, body = sp.spkpvn(handle, descriptor, et)
        assert (ref, body) == (frame, center)
        cases.append([1, target, center, frame, hex_bits(et), *map(hex_bits, result)])
    sp.dafcls(handle)
    sp.furnsh(str(source))
    for et in request_epochs(start, stop, epochs):
        for name, frame in FRAMES.items():
            result, _ = sp.spkgeo(int(target), et, name, int(center))
            cases.append([1, target, center, frame, hex_bits(et), *map(hex_bits, result)])
    sp.kclear()
    return cases


def big_endian(data):
    """Rewrite DAF numeric words with the opposite byte order."""
    out = bytearray(data)
    for offset in (8, 12, 76, 80, 84):
        out[offset:offset + 4] = data[offset:offset + 4][::-1]
    out[88:96] = b"BIG-IEEE"
    record = struct.unpack_from("<i", data, 76)[0]
    while record:
        base = (record - 1) * 1024
        next_record, _, count = struct.unpack_from("<3d", data, base)
        for offset in (base, base + 8, base + 16):
            out[offset:offset + 8] = data[offset:offset + 8][::-1]
        for i in range(int(count)):
            summary = base + 24 + 40 * i
            begin, end = struct.unpack_from("<2i", data, summary + 32)
            for offset in [summary, summary + 8]:
                out[offset:offset + 8] = data[offset:offset + 8][::-1]
            for offset in range(summary + 16, summary + 40, 4):
                out[offset:offset + 4] = data[offset:offset + 4][::-1]
            for offset in range((begin - 1) * 8, end * 8, 8):
                out[offset:offset + 8] = data[offset:offset + 8][::-1]
        record = int(next_record)
    return bytes(out)


def _unit(v):
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return [c / n for c in v]


def _rand_unit(rng):
    while True:
        v = [rng.gauss(0.0, 1.0) for _ in range(3)]
        n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        if n > 1e-6:
            return [c / n for c in v]


def _rand_ortho_pair(rng):
    tp = _rand_unit(rng)
    while True:
        w = _rand_unit(rng)
        dot = tp[0] * w[0] + tp[1] * w[1] + tp[2] * w[2]
        pa = [w[i] - dot * tp[i] for i in range(3)]
        n = math.sqrt(pa[0] * pa[0] + pa[1] * pa[1] + pa[2] * pa[2])
        if n > 1e-3:
            return tp, [c / n for c in pa]


def _make_conic_state(rng, gm, ecc):
    tp, pa = _rand_ortho_pair(rng)
    vdir = [
        tp[1] * pa[2] - tp[2] * pa[1],
        tp[2] * pa[0] - tp[0] * pa[2],
        tp[0] * pa[1] - tp[1] * pa[0],
    ]
    rp = 10.0 ** rng.uniform(2.5, 8.0)
    speed = math.sqrt(gm * (1.0 + ecc) / rp)
    pos = [rp * c for c in pa]
    vel = [speed * c for c in vdir]
    return pos + vel, rp


def _rand_epochs(rng, n, start, base_step, uneven=True):
    ts = [start]
    t = start
    for _ in range(1, n):
        factor = rng.uniform(0.25, 4.0) if uneven else 1.0
        dt = base_step * factor
        nxt = t + dt
        if nxt <= t:
            nxt = math.nextafter(t, math.inf)
        ts.append(nxt)
        t = nxt
    return ts


def _rand_packets(rng, n, width, amp=1e5, rate=1e2):
    rows = []
    for _ in range(n):
        row = []
        for j in range(width):
            scale = amp if (j % 6) < 3 else rate
            row.append(rng.uniform(-scale, scale))
        rows.append(row)
    return rows


def _step_ulps(t, steps):
    if steps == 0 or not math.isfinite(t):
        return t
    if abs(steps) <= 4:
        val = t
        target = math.inf if steps > 0 else -math.inf
        for _ in range(abs(steps)):
            val = math.nextafter(val, target)
        return val
    # O(1) IEEE 754 binary64 ULP offset via sign-magnitude <-> ordered integer map.
    bits = struct.unpack(">Q", struct.pack(">d", t))[0]
    ordered = (bits ^ 0xFFFFFFFFFFFFFFFF) if (bits >> 63) else (bits | 0x8000000000000000)
    shifted = max(0, min(0xFFFFFFFFFFFFFFFF, ordered + steps))
    out_bits = (shifted ^ 0xFFFFFFFFFFFFFFFF) if (shifted < 0x8000000000000000) else (shifted & 0x7FFFFFFFFFFFFFFF)
    return struct.unpack(">d", struct.pack(">Q", out_bits))[0]


def _sample_edge_pool(start, stop, anchors):
    pool = [start, stop]
    seen = {start, stop}
    for t in anchors:
        for delta in (-1, 0, 1):
            v = _step_ulps(t, delta) if delta else t
            if start <= v <= stop and v not in seen:
                seen.add(v)
                pool.append(v)
    return pool


def _rand_tiny(rng):
    """Draw a zero, subnormal, near-underflow normal, or ordinary value."""
    kind = rng.randrange(12)
    sign = -1.0 if rng.randrange(2) else 1.0
    if kind == 0:
        return 0.0
    if kind == 1:
        return sign * struct.unpack(">d", struct.pack(">Q", rng.randint(1, 32)))[0]
    if kind == 2:
        return sign * math.ldexp(rng.uniform(0.5, 1.0), rng.randint(-1070, -1023))
    if kind == 3:
        return sign * math.ldexp(rng.uniform(0.5, 1.0), rng.randint(-1022, -1000))
    if kind in (4, 5):
        return sign * (10.0 ** rng.uniform(-307.0, -152.0))
    if kind == 6:
        return sign * (10.0 ** rng.uniform(-151.0, -20.0))
    return rng.uniform(-1e4, 1e4)


def _rand_tiny_pos(rng):
    v = abs(_rand_tiny(rng))
    if v == 0.0:
        return math.ldexp(1.0, rng.randint(-1070, -1022))
    return v


def _rand_tiny_packets(rng, n, width, amp=1e4, rate=10.0):
    rows = []
    for _ in range(n):
        row = []
        for j in range(width):
            if rng.randrange(3) != 0:
                row.append(_rand_tiny(rng))
            else:
                scale = amp if (j % 6) < 3 else rate
                row.append(rng.uniform(-scale, scale))
        rows.append(row)
    return rows


def _add_subnormal_segments(dtype, handle, rng, frame_names, add_sub_seg):
    """Add segments with subnormal, zero, and near-underflow fields up to centuries."""
    if dtype == 1:
        counts = [1, 2, 5, 17, 101]
        for s in range(30):
            target = 90100 + s
            frame = frame_names[s % 3]
            n = counts[s % len(counts)]
            mode = s % 5
            if mode == 0:
                base_step = math.ldexp(1.0, rng.randint(-1068, -1030))
                t0 = 0.0 if s % 2 == 0 else -base_step * 4.0
            elif mode == 1:
                base_step = 10.0 ** rng.uniform(-305.0, -160.0)
                t0 = -base_step * 2.0
            elif mode == 2:
                base_step = 10.0 ** rng.uniform(0.0, 5.0)
                t0 = 0.0
            else:
                # Century-scale epochs with subnormal/near-underflow record fields.
                base_step = 10.0 ** rng.uniform(5.0, 7.5)
                t0 = rng.uniform(-3.15e9, 3.15e9)
            times = _rand_epochs(rng, n, t0, base_step, uneven=True)
            start = times[0] - base_step * rng.uniform(0.1, 0.8)
            if start >= times[0]:
                start = math.nextafter(times[0], -math.inf)
            stop = times[-1]
            lines = []
            for i, t in enumerate(times):
                kqmax1 = 1 if (s % 6 == 0) else (2 if (s % 6 == 1) else rng.randint(1, 15))
                kqs = [0 if rng.randrange(4) == 0 else rng.randint(0, kqmax1 - 1) for _ in range(3)]
                sign = -1.0 if (i % 3 == 0) else 1.0
                if kqmax1 <= 2 and s % 3 == 0:
                    g = [0.0] * 15
                else:
                    g = [sign * base_step * (1.0 + 0.13 * j) for j in range(15)]
                rv = [_rand_tiny(rng) for _ in range(6)]
                dt_arr = [_rand_tiny(rng) for _ in range(45)]
                lines.append([t] + g + rv + dt_arr + [float(kqmax1)] + [float(k) for k in kqs])
            write_type1((handle, target, 0, frame, start, stop, f"T1S-{s}"), times, lines)
            anchors = [start, stop] + list(times)
            add_sub_seg(target, frame, start, stop, anchors)

    elif dtype == 5:
        ecc_choices = [0.0, 1e-200, 1e-160, 1e-6, 0.05, 0.25, 0.7, 0.95, 1.0, 1.5]
        for s in range(36):
            target = 90500 + s
            frame = frame_names[s % 3]
            n = [1, 2, 3, 5, 101][s % 5]
            ecc = ecc_choices[s % len(ecc_choices)]
            if s < 6:
                # Ordinary LEO orbits with subnormal/near-underflow coordinate perturbations
                # evaluated over days to centuries (thousands to hundreds of thousands of orbits).
                gm = 398600.43
                tiny = [1e-307, 1e-310, struct.unpack(">d", struct.pack(">Q", 1))[0], 1e-200, 1e-160, 0.0][s]
                r0 = [7000.0, 0.0 if s % 2 == 0 else tiny, tiny if s % 2 == 0 else 0.0]
                v_circ = math.sqrt(gm / 7000.0) * math.sqrt(1.0 + min(ecc, 0.5))
                v0 = [tiny, v_circ, 0.0 if s % 3 == 0 else -tiny]
                base_state = r0 + v0
                t0 = 0.0
                step = [86400.0, 86400.0 * 30.0, 86400.0 * 365.25, 3.15e8, 3.15e9, 3.15e9][s]
                times = _rand_epochs(rng, n, t0, step / max(n, 2), uneven=True)
                states = [list(base_state) for _ in range(n)]
                start = times[0] - step
                stop = times[-1] + step
            elif s % 6 == 0:
                # Single-record subnormal dt and subnormal z-component on unit circular orbit.
                n = 1
                gm = 1.0
                base_state = [1.0, 0.0, math.ldexp(1.0, -1060), 0.0, 1.0, 0.0]
                step = math.ldexp(1.0, rng.randint(-1065, -1030))
                times = [0.0]
                states = [list(base_state)]
                start = -step
                stop = step
            elif s % 6 == 1:
                # Near-underflow tiny physical scale where h2 stays finite positive.
                gm = 1e-200
                r_sc = 1e-100
                v_sc = math.sqrt(gm * (1.0 + ecc) / r_sc)
                base_state = [r_sc, 0.0, 0.0, 0.0, v_sc, 0.0]
                char_t = math.sqrt(r_sc ** 3 / gm)
                step = char_t * rng.uniform(0.1, 2.0)
                times = _rand_epochs(rng, n, 0.0, step, uneven=True)
                states = [list(base_state) for _ in range(n)]
                start = times[0] - step
                stop = times[-1] + step
            else:
                # General conic orbits with zero/subnormal/near-underflow coordinate entries,
                # propagated over multi-orbit to century time spans.
                gm = 398600.43 if s % 2 == 0 else 1.3271244e11
                rp = rng.uniform(6600.0, 50000.0) if s % 2 == 0 else rng.uniform(1e7, 5e8)
                speed = math.sqrt(gm * (1.0 + ecc) / rp)
                tz = _rand_tiny(rng)
                if abs(tz) > 1e-150:
                    tz = math.ldexp(1.0, rng.randint(-1074, -1000))
                tv = _rand_tiny(rng)
                if abs(tv) > 1e-150:
                    tv = math.ldexp(1.0, rng.randint(-1074, -1000))
                base_state = [rp, 0.0, tz, tv, speed, 0.0]
                char_t = math.sqrt(rp ** 3 / gm)
                span = min(char_t * rng.uniform(10.0, 50000.0), 3.15e9) if ecc < 1.0 else min(char_t * rng.uniform(0.5, 50.0), 1e8)
                t0 = rng.uniform(-1.5e9, 1.5e9)
                step = span / max(n, 2)
                times = _rand_epochs(rng, n, t0, step, uneven=True)
                states = []
                for idx in range(n):
                    st = list(base_state)
                    if idx > 0 and ecc < 1.0:
                        try:
                            st = list(sp.prop2b(gm, base_state, min(times[idx] - times[0], 1e6)))
                        except Exception:
                            pass
                    states.append(st)
                start = times[0] - span * 0.5
                stop = times[-1] + span * 0.5
            sp.spkw05(handle, target, 0, frame, start, stop, f"T5S-{s}", gm, n, states, times)
            anchors = [start, stop] + list(times)
            add_sub_seg(target, frame, start, stop, anchors)

    elif dtype in (8, 9, 12, 13):
        writer = getattr(sp, f"spkw{dtype:02}")
        equal = dtype in (8, 12)
        degrees = [1, 2, 3, 5, 10, 15, 27] if dtype in (8, 9) else [1, 3, 5, 11, 27]
        for s in range(30):
            target = 90000 + dtype * 100 + s
            frame = frame_names[s % 3]
            deg = degrees[s % len(degrees)]
            win = deg + 1 if dtype in (8, 9) else (deg + 1) // 2
            n = 101 if s % 7 == 0 else max(win + 2, rng.randint(win, win + 12))
            mode = s % 5
            if mode == 0:
                step = math.ldexp(1.0, rng.randint(-1068, -1030))
                t0 = 0.0 if s % 2 == 0 else -step * 3.0
            elif mode == 1:
                step = 10.0 ** rng.uniform(-305.0, -160.0)
                t0 = 0.0
            elif mode == 2:
                step = 10.0 ** rng.uniform(-2.0, 4.0)
                t0 = 0.0
            else:
                step = 10.0 ** rng.uniform(5.0, 7.5)
                t0 = rng.uniform(-3.15e9, 3.15e9)
            pkts = _rand_tiny_packets(rng, n, 6)
            if equal:
                times = [t0 + i * step for i in range(n)]
                start, stop = times[0], times[-1]
                writer(handle, target, 0, frame, start, stop, f"T{dtype}S-{s}", deg, n, pkts, t0, step)
            else:
                times = _rand_epochs(rng, n, t0, step, uneven=True)
                start, stop = times[0], times[-1]
                writer(handle, target, 0, frame, start, stop, f"T{dtype}S-{s}", deg, n, pkts, times)
            anchors = [start, stop] + list(times)
            add_sub_seg(target, frame, start, stop, anchors)

    elif dtype == 14:
        degrees = [0, 1, 2, 5, 15, 31]
        for s in range(30):
            target = 91400 + s
            frame = frame_names[s % 3]
            deg = degrees[s % len(degrees)]
            n = 101 if s % 8 == 0 else [1, 2, 5, 12][s % 4]
            mode = s % 5
            if mode == 0:
                step = math.ldexp(1.0, rng.randint(-1068, -1030))
                t0 = 0.0
            elif mode == 1:
                # Underflowing normalized argument `s = (et - mid) / radius`!
                step = 1e-200
                t0 = 0.0
            elif mode == 2:
                step = 10.0 ** rng.uniform(-305.0, -160.0)
                t0 = -step
            else:
                step = 10.0 ** rng.uniform(5.0, 7.5)
                t0 = rng.uniform(-3.15e9, 3.15e9)
            times = _rand_epochs(rng, n, t0, step, uneven=True)
            stop = times[-1] + step
            start = times[0]
            sp.spk14b(handle, f"T14S-{s}", target, 0, frame, start, stop, deg)
            rows = []
            for i, t in enumerate(times):
                end = times[i + 1] if i + 1 < n else stop
                mid = 0.5 * (t + end)
                rad = 1e200 if mode == 1 else max(0.5 * (end - t), math.ldexp(1.0, -1070))
                rows.extend([mid, rad])
                rows.extend([_rand_tiny(rng) for _ in range(6 * (deg + 1))])
            sp.spk14a(handle, n, rows, times)
            sp.spk14e(handle)
            anchors = [start, stop] + list(times)
            add_sub_seg(target, frame, start, stop, anchors)

    elif dtype == 15:
        tiny_eccs = [0.0, struct.unpack(">d", struct.pack(">Q", 1))[0], math.ldexp(1.0, -1050),
                     1e-308, 1e-200, 1e-160, 0.02, 0.24, 0.95, 1.0, 1.5]
        tiny_j2s = [0.0, struct.unpack(">d", struct.pack(">Q", 1))[0], -math.ldexp(1.0, -1055),
                    1e-308, 1e-200, 1e-160, 0.00108263, -0.00108263]
        for s in range(48):
            target = 91500 + s
            frame = frame_names[s % 3]
            flag = float(s % 4)
            ecc = tiny_eccs[s % len(tiny_eccs)]
            j2 = tiny_j2s[(s // 4) % len(tiny_j2s)]
            p = 7000.0 if s % 3 != 2 else 10.0 ** rng.uniform(3.5, 6.5)
            gm = 398600.43 if s % 3 != 2 else 10.0 ** rng.uniform(4.0, 9.0)
            peri = p / (1.0 + ecc)
            rad_mode = s % 8
            if rad_mode == 0:
                radius = 0.0
            elif rad_mode == 1:
                radius = struct.unpack(">d", struct.pack(">Q", 1))[0]
            elif rad_mode == 2:
                radius = 1e-308
            elif rad_mode == 3:
                radius = 1e-160
            elif rad_mode == 4:
                radius = peri * 1.1
            elif rad_mode == 5:
                radius = peri
            else:
                radius = min(6378.0, peri * 0.9)
            vec_mode = s % 6
            if vec_mode == 0:
                # Subnormal tp/pa/pole vectors (vnorm rounds in subnormal range).
                sc = math.ldexp(1.0, -1060)
                tp = [sc, sc, sc]
                pa = [sc, -sc, 0.0]
                pole = [0.0, 0.0, sc]
            elif vec_mode == 1:
                # Single subnormal component in tp and near-polar pole.
                tp = [0.0, 1e-310, 1.0]
                pa = [1.0, 0.0, 0.0]
                pole = [0.0, 1.0, 1e-200]
            elif vec_mode == 2:
                tp = [0.0, 0.0, 1.0]
                pa = [1.0, 0.0, 0.0]
                pole = [0.0, 1.0, struct.unpack(">d", struct.pack(">Q", 1))[0]]
            elif vec_mode == 3:
                sc = math.ldexp(1.0, -1074)
                tp = [sc, sc, 0.0]
                pa = [0.0, 0.0, sc]
                pole = [0.0, sc, sc]
            else:
                tp_u, pa_u = _rand_ortho_pair(rng)
                pole_u = _rand_unit(rng)
                sc = 10.0 ** rng.uniform(-305.0, -160.0) if vec_mode == 4 else 1.0
                tp = [c * sc for c in tp_u]
                pa = [c * sc for c in pa_u]
                pole = [c * sc for c in pole_u]
            epoch = 0.0 if s % 2 == 0 else rng.uniform(-1.5e9, 1.5e9)
            if ecc < 1.0:
                # Centuries / thousands of orbits (up to 3.15e9 s).
                span = [86400.0, 3.15e7, 3.15e8, 3.15e9][s % 4]
            else:
                char_t = math.sqrt(peri ** 3 / gm)
                span = min(char_t * rng.uniform(0.5, 20.0), 1e8)
            start = epoch - span
            stop = epoch + span
            sp.spkw15(handle, target, 0, frame, start, stop, f"T15S-{s}", epoch, tp, pa, p, ecc, flag, pole, gm, j2, radius)
            anchors = [start, stop, epoch, epoch + math.ldexp(1.0, -1050), epoch - math.ldexp(1.0, -1050),
                       epoch + 86400.0, epoch - 86400.0]
            add_sub_seg(target, frame, start, stop, anchors)

    elif dtype == 17:
        sub1 = struct.unpack(">d", struct.pack(">Q", 1))[0]
        sub50 = math.ldexp(1.0, -1050)
        for s in range(48):
            target = 91700 + s
            frame = frame_names[s % 3]
            if s == 0:
                # Subnormal mean longitude with large equinoctial h (h=0.8).
                a, h0, k0, lon = 10000.0, 0.8, 0.0, sub1
                p0, q0, pr, lr, nr, ra, dec = 0.0, 0.0, 0.0, 1e-3, 0.0, 0.0, 0.0
                epoch, span = 0.0, 3.15e9
            elif s == 1:
                # Large semimajor axis with moderate k0 and subnormal longitude
                # (`a=1e308, k0=0.4, lon=2^-1074, lr=1e-308`).
                a, h0, k0, lon = 1e308, 0.0, 0.4, sub1
                p0, q0, pr, lr, nr, ra, dec = 0.0, 0.0, 0.0, 1e-308, 0.0, 0.0, 0.0
                epoch, span = 0.0, 1e4
            else:
                a = [sub50, 1e-308, 1e-200, 1e-160, 10000.0, 1e7][s % 6]
                hk_choices = [(0.0, 0.0), (sub1, 0.0), (0.0, sub50), (1e-308, -1e-308),
                              (1e-200, 1e-160), (0.4, 0.0), (0.5, 0.3), (0.8, 0.0)]
                h0, k0 = hk_choices[s % len(hk_choices)]
                lon_choices = [0.0, sub1, -sub50, 1e-308, 1e-200, 0.5, 1e12]
                lon = lon_choices[(s // 2) % len(lon_choices)]
                pq_choices = [(0.0, 0.0), (sub1, sub1), (sub50, -sub50), (1e-308, 1e-200),
                              (1e-160, 0.0), (0.2, -0.3), (1e50, -1e50)]
                p0, q0 = pq_choices[(s // 3) % len(pq_choices)]
                lr_choices = [sub50, -1e-308, 1e-200, 1e-160, 1e-3, -1e-5]
                lr = lr_choices[(s // 4) % len(lr_choices)]
                pr = 0.0 if abs(lr) < 1e-150 else [0.0, sub1, 1e-308, 1e-200, 1e-5][s % 5]
                nr = [0.0, -sub1, 1e-308, -1e-200, -2e-5][s % 5]
                ra = [0.0, sub1, -sub50, 1e-308, 1e-200, 0.45, 1e17][s % 7]
                dec = [0.0, -sub1, sub50, -1e-308, 1e-200, 1.05, -1e17][(s // 2) % 7]
                epoch = 0.0 if s % 2 == 0 else rng.uniform(-1.5e9, 1.5e9)
                span = [1.0, 86400.0, 3.15e7, 3.15e9][s % 4]
            start, stop = epoch - span, epoch + span
            sp.spkw17(handle, target, 0, frame, start, stop, f"T17S-{s}", epoch,
                      [a, h0, k0, lon, p0, q0, pr, lr, nr], ra, dec)
            anchors = [start, stop, epoch, epoch + sub50, epoch - sub50,
                       epoch + sub1, epoch - sub1]
            add_sub_seg(target, frame, start, stop, anchors)

    elif dtype == 18:
        specs = [(0, 12, 3), (0, 12, 15), (1, 6, 1), (1, 6, 7), (1, 6, 15)]
        for s in range(30):
            target = 91800 + s
            frame = frame_names[s % 3]
            subtyp, width, deg = specs[s % len(specs)]
            n = 101 if s % 8 == 0 else [2, 4, 9, 18][s % 4]
            mode = s % 5
            if mode == 0 and subtyp == 0:
                # Discarded Hermite derivative overflows while CSPICE returns finite state!
                times = _rand_epochs(rng, n, 0.0, 1e-200, uneven=True)
                pkts = [[(1e200 if i % 2 else 0.0), 0.0, 0.0, 0.0, 0.0, 0.0,
                         1.0, 2.0, 3.0, 0.0, 0.0, 0.0] for i in range(n)]
            else:
                if mode == 0:
                    step, t0 = math.ldexp(1.0, rng.randint(-1068, -1030)), 0.0
                elif mode == 1:
                    step, t0 = 10.0 ** rng.uniform(-305.0, -160.0), 0.0
                elif mode == 2:
                    step, t0 = 10.0 ** rng.uniform(-1.0, 4.0), 0.0
                else:
                    step, t0 = 10.0 ** rng.uniform(5.0, 7.5), rng.uniform(-3.15e9, 3.15e9)
                times = _rand_epochs(rng, n, t0, step, uneven=True)
                pkts = _rand_tiny_packets(rng, n, width)
            start, stop = times[0], times[-1]
            sp.spkw18(handle, subtyp, target, 0, frame, start, stop, f"T18S-{s}", deg, pkts, times)
            anchors = [start, stop] + list(times)
            add_sub_seg(target, frame, start, stop, anchors)

    elif dtype == 19:
        deg02 = [3, 11, 27]
        deg1 = [1, 7, 27]
        for s in range(24):
            target = 91900 + s
            frame = frame_names[s % 3]
            select_later = bool(s % 2)
            n_ivl = 3
            mode = s % 4
            if mode == 0:
                step, t0 = math.ldexp(1.0, rng.randint(-1068, -1035)), 0.0
            elif mode == 1:
                step, t0 = 10.0 ** rng.uniform(-305.0, -160.0), 0.0
            elif mode == 2:
                step, t0 = 10.0 ** rng.uniform(0.0, 4.0), 0.0
            else:
                step, t0 = 10.0 ** rng.uniform(5.0, 7.5), rng.uniform(-3.15e9, 3.15e9)
            bounds = [t0]
            subtypes, degrees, all_times, all_packets, anchors = [], [], [], [], []
            for iv in range(n_ivl):
                sub = (s + iv) % 3
                deg = deg1[(s + iv) % len(deg1)] if sub == 1 else deg02[(s + iv) % len(deg02)]
                width = 12 if sub == 0 else 6
                npkt = [2, 5, 16][(s + iv) % 3]
                if mode == 1 and sub == 0 and iv == 0:
                    ts = _rand_epochs(rng, npkt, bounds[-1], 1e-200, uneven=True)
                    pkts = [[(1e200 if i % 2 else 0.0), 0.0, 0.0, 0.0, 0.0, 0.0,
                             1.0, 2.0, 3.0, 0.0, 0.0, 0.0] for i in range(npkt)]
                else:
                    ts = _rand_epochs(rng, npkt, bounds[-1], step, uneven=True)
                    pkts = _rand_tiny_packets(rng, npkt, width)
                bounds.append(ts[-1])
                subtypes.append(sub)
                degrees.append(deg)
                all_times.append(ts)
                all_packets.append(pkts)
                anchors.extend(ts)
            anchors.extend(bounds)
            start, stop = bounds[0], bounds[-1]
            write_type19((handle, target, 0, frame, start, stop, f"T19S-{s}"),
                         subtypes, degrees, bounds, all_times, all_packets, select_later)
            add_sub_seg(target, frame, start, stop, anchors)


def _write_sweep_type(dtype, out_dir, per_type, subnormal_per_type, seed):
    rng = random.Random(seed + dtype * 10007)
    sub_rng = random.Random(seed + dtype * 30011 + 999)
    bsp_path = out_dir / f"sweep_t{dtype}.bsp"
    bin_path = out_dir / f"sweep_t{dtype}.bin"
    bsp_path.unlink(missing_ok=True)
    frame_names = ["J2000", "B1950", "ECLIPJ2000"]
    handle = sp.spkopn(str(bsp_path), f"SWEEP TYPE {dtype}", 0)
    seg_specs = []  # (target, center, native_frame, start, stop, anchors, edge_pool)
    sub_specs = []

    def add_seg(target, frame, start, stop, anchors):
        uniq = sorted({t for t in anchors if start <= t <= stop})
        seg_specs.append((target, 0, frame, start, stop, uniq, _sample_edge_pool(start, stop, uniq)))

    def add_sub_seg(target, frame, start, stop, anchors):
        uniq = sorted({t for t in anchors if start <= t <= stop})
        sub_specs.append((target, 0, frame, start, stop, uniq, _sample_edge_pool(start, stop, uniq)))

    if dtype == 1:
        counts = [1, 2, 3, 5, 17, 99, 100, 101, 103, 200, 205]
        for s in range(44):
            target = 81000 + s
            frame = frame_names[s % 3]
            n = counts[s % len(counts)]
            base_step = 10.0 ** rng.uniform(0.0, 6.0)
            t0 = rng.uniform(-3.0e9, 3.0e9)
            times = _rand_epochs(rng, n, t0, base_step, uneven=True)
            start = times[0] - base_step * rng.uniform(0.1, 0.9)
            stop = times[-1]
            lines = []
            for i, t in enumerate(times):
                kqmax1 = rng.randint(1, 15)
                kqs = [rng.randint(0, kqmax1 - 1) for _ in range(3)]
                sign = -1.0 if (i % 3 == 0) else 1.0
                g = [sign * base_step * (1.0 + 0.17 * j) for j in range(15)]
                rv = [rng.uniform(-1e6, 1e6) if j % 2 == 0 else rng.uniform(-50.0, 50.0) for j in range(6)]
                dt_arr = [rng.uniform(-1e-3, 1e-3) * (0.2 ** (j % 15)) for j in range(45)]
                lines.append([t] + g + rv + dt_arr + [float(kqmax1)] + [float(k) for k in kqs])
            write_type1((handle, target, 0, frame, start, stop, f"T1-{s}"), times, lines)
            anchors = [start, stop] + list(times) + [0.5 * (times[i] + times[i + 1]) for i in range(n - 1)]
            add_seg(target, frame, start, stop, anchors)

    elif dtype == 5:
        counts = [1, 2, 3, 5, 19, 99, 100, 101, 205]
        ecc_choices = [0.0, 1e-6, 0.05, 0.25, 0.7, 0.95, 0.9999, 1.0, 1.0001, 1.8, 4.0, 25.0]
        for s in range(60):
            target = 85000 + s
            frame = frame_names[s % 3]
            n = counts[s % len(counts)]
            gm = 10.0 ** rng.uniform(0.0, 9.0)
            ecc = ecc_choices[s % len(ecc_choices)]
            base_state, rp = _make_conic_state(rng, gm, ecc)
            char_t = math.sqrt(rp ** 3 / gm)
            # Propagate base_state off periapsis so initial states have both signs of r.v.
            if s % 3 != 0:
                dt_shift = (1.0 if s % 2 == 0 else -1.0) * char_t * rng.uniform(0.05, 1.5)
                try:
                    base_state = list(sp.prop2b(gm, base_state, dt_shift))
                except Exception:
                    pass
            step = char_t * rng.uniform(0.05, 0.8)
            t0 = rng.uniform(-3.0e9, 3.0e9)
            times = _rand_epochs(rng, n, t0, step, uneven=True)
            states = [list(base_state)]
            cur_t = times[0]
            cur_s = list(base_state)
            for t in times[1:]:
                dt_prop = t - cur_t
                if abs(dt_prop) > 10.0 * char_t and ecc >= 1.0:
                    cur_s, _ = _make_conic_state(rng, gm, ecc)
                else:
                    try:
                        cur_s = list(sp.prop2b(gm, cur_s, dt_prop))
                    except Exception:
                        cur_s, _ = _make_conic_state(rng, gm, ecc)
                states.append([c * (1.0 + rng.uniform(-1e-4, 1e-4)) for c in cur_s])
                cur_t = t
            pad = min(char_t * rng.uniform(0.1, 2.0), 1e8)
            start = times[0] - pad
            stop = times[-1] + pad
            sp.spkw05(handle, target, 0, frame, start, stop, f"T5-{s}", gm, n, states, times)
            anchors = [start, stop] + list(times) + [0.5 * (times[i] + times[i + 1]) for i in range(n - 1)]
            add_seg(target, frame, start, stop, anchors)

    elif dtype in (8, 9, 12, 13):
        writer = getattr(sp, f"spkw{dtype:02}")
        equal = dtype in (8, 12)
        degrees = list(range(1, 28)) if dtype in (8, 9) else list(range(1, 28, 2))
        extra_counts = [99, 100, 101, 205]
        for s in range(54):
            target = 80000 + dtype * 100 + s
            frame = frame_names[s % 3]
            deg = degrees[s % len(degrees)]
            win = deg + 1 if dtype in (8, 9) else (deg + 1) // 2
            min_n = max(2, win)
            n = extra_counts[s % len(extra_counts)] if s % 4 == 0 else rng.randint(min_n, max(min_n + 10, 40))
            step = 10.0 ** rng.uniform(-2.0, 6.5)
            t0 = rng.uniform(-3.0e9, 3.0e9)
            if equal:
                times = [t0 + i * step for i in range(n)]
                start, stop = times[0], times[-1]
                writer(handle, target, 0, frame, start, stop, f"T{dtype}-{s}", deg, n, _rand_packets(rng, n, 6), t0, step)
            else:
                times = _rand_epochs(rng, n, t0, step, uneven=True)
                start, stop = times[0], times[-1]
                writer(handle, target, 0, frame, start, stop, f"T{dtype}-{s}", deg, n, _rand_packets(rng, n, 6), times)
            anchors = [start, stop] + list(times) + [0.5 * (times[i] + times[i + 1]) for i in range(n - 1)]
            add_seg(target, frame, start, stop, anchors)

    elif dtype == 14:
        degrees = [0, 1, 2, 3, 5, 8, 12, 19, 27, 31]
        counts = [1, 2, 5, 17, 99, 100, 101, 205]
        for s in range(44):
            target = 81400 + s
            frame = frame_names[s % 3]
            deg = degrees[s % len(degrees)]
            n = counts[s % len(counts)]
            step = 10.0 ** rng.uniform(0.0, 6.5)
            t0 = rng.uniform(-3.0e9, 3.0e9)
            times = _rand_epochs(rng, n, t0, step, uneven=True)
            stop = times[-1] + step * rng.uniform(0.5, 2.0)
            start = times[0]
            sp.spk14b(handle, f"T14-{s}", target, 0, frame, start, stop, deg)
            rows = []
            for i, t in enumerate(times):
                end = times[i + 1] if i + 1 < n else stop
                rows.extend([0.5 * (t + end), 0.5 * (end - t)])
                rows.extend([rng.uniform(-1e5, 1e5) / (1.0 + (j % (deg + 1)) ** 2) for j in range(6 * (deg + 1))])
            sp.spk14a(handle, n, rows, times)
            sp.spk14e(handle)
            anchors = [start, stop] + list(times) + [
                0.5 * (times[i] + (times[i + 1] if i + 1 < n else stop)) for i in range(n)
            ]
            add_seg(target, frame, start, stop, anchors)

    elif dtype == 15:
        ecc_choices = [0.0, 1e-6, 0.02, 0.15, 0.24, 0.65, 0.95, 0.9999, 1.0, 1.0001, 1.8, 3.5]
        for s in range(96):
            target = 81500 + s
            frame = frame_names[s % 3]
            flag = float(s % 4)
            ecc = ecc_choices[s % len(ecc_choices)]
            tp_u, pa_u = _rand_ortho_pair(rng)
            if s % 8 == 0:
                pole_u = list(tp_u)
            elif s % 8 == 1:
                pole_u = [-c for c in tp_u]
            elif s % 8 == 2:
                pole_u = list(pa_u)
            elif s % 8 == 3:
                vdir = [tp_u[1]*pa_u[2]-tp_u[2]*pa_u[1], tp_u[2]*pa_u[0]-tp_u[0]*pa_u[2], tp_u[0]*pa_u[1]-tp_u[1]*pa_u[0]]
                ci = 1.0 / math.sqrt(5.0)
                si = math.sqrt(1.0 - ci * ci)
                pole_u = [ci * tp_u[k] + si * vdir[k] for k in range(3)]
            else:
                pole_u = _rand_unit(rng)
            s_tp, s_pa, s_po = (10.0 ** rng.uniform(-3.0, 3.0) for _ in range(3))
            tp = [c * s_tp for c in tp_u]
            pa = [c * s_pa for c in pa_u]
            pole = [c * s_po for c in pole_u]
            p = 10.0 ** rng.uniform(3.0, 7.0)
            gm = 10.0 ** rng.uniform(2.0, 9.0)
            j2 = 0.0 if s % 12 == 0 else rng.uniform(-0.05, 0.05)
            peri = p / (1.0 + ecc)
            radius = 0.0 if s % 16 == 0 else (peri * 1.1 if s % 16 == 1 else (peri if s % 16 == 2 else peri * rng.uniform(0.1, 0.9)))
            epoch = rng.uniform(-3.0e9, 3.0e9)
            if ecc < 1.0:
                dmdt = (1.0 - ecc * ecc) / p * math.sqrt(gm * (1.0 - ecc * ecc) / p)
                period = 2.0 * math.pi / dmdt
                span = min(max(period * rng.uniform(2.0, 5000.0), 100.0), 3.15e9)
            else:
                char_t = math.sqrt(peri ** 3 / gm)
                span = min(char_t * rng.uniform(0.5, 10.0), 1e8)
            start = epoch - span
            stop = epoch + span
            sp.spkw15(handle, target, 0, frame, start, stop, f"T15-{s}", epoch, tp, pa, p, ecc, flag, pole, gm, j2, radius)
            anchors = [start, stop, epoch]
            if ecc < 1.0:
                for k in range(1, 80):
                    dt_k = (k - 0.5) * math.pi / dmdt
                    if dt_k <= span:
                        anchors.extend([epoch - dt_k, epoch + dt_k])
                    dt_m = k * math.pi / dmdt
                    if dt_m <= span:
                        anchors.extend([epoch - dt_m, epoch + dt_m])
                for scale in (100, 333, 1000, 5000, 50000):
                    dt_k = (scale + 0.5) * math.pi / dmdt
                    if dt_k <= span:
                        anchors.extend([epoch - dt_k, epoch + dt_k])
            else:
                for frac in (1e-6, 1e-4, 1e-2, 0.1, 0.25, 0.5, 0.75, 0.99):
                    anchors.extend([epoch - frac * span, epoch + frac * span])
            add_seg(target, frame, start, stop, anchors)

    elif dtype == 17:
        ecc_choices = [0.0, 1e-8, 1e-4, 0.05, 0.25, 0.6, 0.85, 0.899999]
        for s in range(96):
            target = 81700 + s
            frame = frame_names[s % 3]
            ecc = ecc_choices[s % len(ecc_choices)]
            phi = rng.uniform(-math.pi, math.pi)
            h0, k0 = ecc * math.sin(phi), ecc * math.cos(phi)
            a = 10.0 ** rng.uniform(2.5, 8.0)
            pq_mag = 0.0 if s % 10 == 0 else (10.0 ** rng.uniform(50.0, 120.0) if s % 16 == 1 else 10.0 ** rng.uniform(-4.0, 3.5))
            om = rng.uniform(-math.pi, math.pi)
            p0, q0 = pq_mag * math.sin(om), pq_mag * math.cos(om)
            lr = (1.0 if s % 2 == 0 else -1.0) * (10.0 ** rng.uniform(-7.0, -2.0))
            pr = 0.0 if s % 5 == 0 else (lr if s % 15 == 1 else rng.uniform(-1e-4, 1e-4))
            nr = 0.0 if s % 7 == 0 else (pr if s % 21 == 2 else rng.uniform(-1e-4, 1e-4))
            if s % 12 == 0:
                ra = (1.0 if s % 24 == 0 else -1.0) * (10.0 ** rng.uniform(10.0, 307.5))
                dec = (1.0 if s % 36 == 0 else -1.0) * (10.0 ** rng.uniform(10.0, 307.5))
                lon = rng.uniform(-1e12, 1e12)
            elif s == 95:
                ra = 1.7976931348623157e308
                dec = -1.7976931348623157e308
                lon = 1.0e15
            else:
                ra = rng.uniform(-math.pi, math.pi)
                dec = rng.uniform(-0.5 * math.pi, 0.5 * math.pi)
                lon = rng.uniform(-10.0, 10.0)
            epoch = rng.uniform(-3.0e9, 3.0e9)
            span = 10.0 ** rng.uniform(1.0, 9.5)
            start, stop = epoch - span, epoch + span
            sp.spkw17(handle, target, 0, frame, start, stop, f"T17-{s}", epoch,
                      [a, h0, k0, lon, p0, q0, pr, lr, nr], ra, dec)
            anchors = [start, stop, epoch]
            if abs(lr) > 0:
                for k in range(1, 60):
                    dt_k = k * (0.5 * math.pi) / abs(lr)
                    if dt_k <= span:
                        anchors.extend([epoch - dt_k, epoch + dt_k])
                for mult in (100, 1000, 100000):
                    dt_k = mult * math.pi / abs(lr)
                    if dt_k <= span:
                        anchors.extend([epoch - dt_k, epoch + dt_k])
            add_seg(target, frame, start, stop, anchors)

    elif dtype == 18:
        specs = [(0, 12, d) for d in (3, 7, 11, 15)] + [(1, 6, d) for d in (1, 3, 5, 7, 9, 11, 13, 15)]
        counts = [2, 3, 5, 9, 18, 99, 100, 101, 205]
        for s in range(48):
            target = 81800 + s
            frame = frame_names[s % 3]
            subtyp, width, deg = specs[s % len(specs)]
            n = counts[s % len(counts)]
            step = 10.0 ** rng.uniform(-1.0, 6.0)
            t0 = rng.uniform(-3.0e9, 3.0e9)
            times = _rand_epochs(rng, n, t0, step, uneven=True)
            start, stop = times[0], times[-1]
            sp.spkw18(handle, subtyp, target, 0, frame, start, stop, f"T18-{s}", deg, _rand_packets(rng, n, width), times)
            anchors = [start, stop] + list(times) + [0.5 * (times[i] + times[i + 1]) for i in range(n - 1)]
            add_seg(target, frame, start, stop, anchors)

    elif dtype == 19:
        deg02 = [3, 7, 11, 15, 19, 23, 27]
        deg1 = [1, 3, 5, 7, 9, 11, 13, 15, 19, 23, 27]
        for s in range(40):
            target = 81900 + s
            frame = frame_names[s % 3]
            select_later = bool(s % 2)
            n_ivl = [1, 2, 3, 5, 101][s % 5]
            step = 10.0 ** rng.uniform(0.0, 5.0)
            t0 = rng.uniform(-2.0e9, 2.0e9)
            bounds = [t0]
            subtypes, degrees, all_times, all_packets = [], [], [], []
            anchors = []
            for iv in range(n_ivl):
                sub = (s + iv) % 3
                deg = deg1[(s + iv) % len(deg1)] if sub == 1 else deg02[(s + iv) % len(deg02)]
                width = 12 if sub == 0 else 6
                if n_ivl > 10:
                    npkt = 2 if iv % 25 != 0 else 4
                else:
                    npkt = [2, 3, 7, 18, 99, 100, 101, 205][(s + iv) % 8]
                ts = _rand_epochs(rng, npkt, bounds[-1], step, uneven=True)
                bounds.append(ts[-1])
                subtypes.append(sub)
                degrees.append(deg)
                all_times.append(ts)
                all_packets.append(_rand_packets(rng, npkt, width))
                anchors.extend(ts)
                anchors.extend(0.5 * (ts[i] + ts[i + 1]) for i in range(npkt - 1))
            anchors.extend(bounds)
            start, stop = bounds[0], bounds[-1]
            write_type19((handle, target, 0, frame, start, stop, f"T19-{s}"),
                         subtypes, degrees, bounds, all_times, all_packets, select_later)
            add_seg(target, frame, start, stop, anchors)

    if subnormal_per_type > 0:
        _add_subnormal_segments(dtype, handle, sub_rng, frame_names, add_sub_seg)

    sp.spkcls(handle)

    sp.erract("SET", 16, "RETURN")
    sp.errprt("SET", 16, "NONE")
    sp.furnsh(str(bsp_path))
    lib = sp.utils.libspicehelper.libspice
    spkgeo = lib.spkgeo_
    failed_fn = lib.failed_
    failed_fn.restype = ct.c_int
    reset_fn = lib.reset_
    obs_c = ct.c_int(0)
    et_c = ct.c_double()
    st_c = (ct.c_double * 6)()
    lt_c = ct.c_double()
    fr_bytes = {name: (name.encode(), ct.c_int(len(name)), FRAMES[name]) for name in frame_names}
    packer = struct.Struct("<iiiid6d")

    n_seg = len(seg_specs)
    normal_counts = [per_type // n_seg + (1 if i < per_type % n_seg else 0) for i in range(n_seg)]
    edge_counts = [per_type // n_seg + (1 if i < per_type % n_seg else 0) for i in range(n_seg)]
    n_written_norm = 0
    n_written_edge = 0

    with bin_path.open("wb") as fh:
        for seg_idx, (target, center, native, start, stop, anchors, edge_pool) in enumerate(seg_specs):
            targ_c = ct.c_int(target)
            query_frames = [native, "J2000"] if native != "J2000" else ["J2000", "ECLIPJ2000"]
            got_norm = 0
            attempts = 0
            need_norm = normal_counts[seg_idx]
            while got_norm < need_norm and attempts < need_norm * 4:
                attempts += 1
                et = rng.uniform(start, stop)
                fname = query_frames[got_norm & 1]
                fb, flen, fid = fr_bytes[fname]
                et_c.value = et
                spkgeo(ct.byref(targ_c), ct.byref(et_c), fb, ct.byref(obs_c), st_c, ct.byref(lt_c), flen)
                if failed_fn():
                    reset_fn()
                    continue
                if not all(math.isfinite(st_c[k]) for k in range(6)):
                    continue
                fh.write(packer.pack(target, center, fid, 0, et, st_c[0], st_c[1], st_c[2], st_c[3], st_c[4], st_c[5]))
                got_norm += 1
            n_written_norm += got_norm

            # Build distinct edge probes: exact anchors, +/-1 ULP, and wider ULP offsets around anchors.
            need_edge = edge_counts[seg_idx]
            got_edge = 0
            ulp_radius = 2
            idx_pool = 0
            n_anc = len(anchors)
            max_edge_attempts = need_edge * 8 + len(edge_pool)
            edge_attempts = 0
            while got_edge < need_edge and edge_attempts < max_edge_attempts:
                edge_attempts += 1
                if idx_pool < len(edge_pool):
                    et = edge_pool[idx_pool]
                    idx_pool += 1
                else:
                    k = idx_pool - len(edge_pool)
                    idx_pool += 1
                    anchor = anchors[(k // 2) % n_anc]
                    sign = -1 if (k & 1) == 0 else 1
                    et = _step_ulps(anchor, sign * ulp_radius)
                    if (k + 1) % (2 * n_anc) == 0:
                        ulp_radius += 1
                    if not (start <= et <= stop):
                        continue
                fname = query_frames[got_edge & 1]
                fb, flen, fid = fr_bytes[fname]
                et_c.value = et
                spkgeo(ct.byref(targ_c), ct.byref(et_c), fb, ct.byref(obs_c), st_c, ct.byref(lt_c), flen)
                if failed_fn():
                    reset_fn()
                    continue
                if not all(math.isfinite(st_c[k]) for k in range(6)):
                    continue
                fh.write(packer.pack(target, center, fid, 1, et, st_c[0], st_c[1], st_c[2], st_c[3], st_c[4], st_c[5]))
                got_edge += 1
            n_written_edge += got_edge

        n_written_sub = 0
        if sub_specs and subnormal_per_type > 0:
            n_sub = len(sub_specs)
            sub_counts = [subnormal_per_type // n_sub + (1 if i < subnormal_per_type % n_sub else 0)
                          for i in range(n_sub)]
            carry = 0
            for seg_idx, (target, center, native, start, stop, anchors, edge_pool) in enumerate(sub_specs):
                targ_c = ct.c_int(target)
                query_frames = [native, "J2000"] if native != "J2000" else ["J2000", "ECLIPJ2000"]
                need_sub = sub_counts[seg_idx] + carry
                got_sub = 0
                attempts = 0
                idx_pool = 0
                max_attempts = need_sub * 10 + len(edge_pool)
                while got_sub < need_sub and attempts < max_attempts:
                    attempts += 1
                    if idx_pool < len(edge_pool) and (got_sub < len(edge_pool)):
                        et = edge_pool[idx_pool]
                        idx_pool += 1
                    else:
                        et = sub_rng.uniform(start, stop)
                    fname = query_frames[got_sub & 1]
                    fb, flen, fid = fr_bytes[fname]
                    et_c.value = et
                    spkgeo(ct.byref(targ_c), ct.byref(et_c), fb, ct.byref(obs_c), st_c, ct.byref(lt_c), flen)
                    if failed_fn():
                        reset_fn()
                        continue
                    if not all(math.isfinite(st_c[k]) for k in range(6)):
                        continue
                    fh.write(packer.pack(target, center, fid, 2, et, st_c[0], st_c[1], st_c[2], st_c[3], st_c[4], st_c[5]))
                    got_sub += 1
                carry = need_sub - got_sub
                n_written_sub += got_sub
    sp.kclear()
    return n_written_norm, n_written_edge, n_written_sub


def run_sweep(out_dir, per_type, subnormal_per_type, seed, types):
    meta = verify_cspice_portable(sp, ("log", "cosh", "sinh"))
    meta["build_flags"] += " (-DORACLE_MATH_LOG -DORACLE_MATH_SPK)"
    meta["cspice_archive_sha256"] = ARCHIVE_SHA256
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"meta": meta, "seed": seed, "types": {}}
    for dtype in types:
        n_norm, n_edge, n_sub = _write_sweep_type(dtype, out_dir, per_type, subnormal_per_type, seed)
        summary["types"][str(dtype)] = {"normal": n_norm, "edge": n_edge, "subnormal": n_sub}
        print(
            f"type {dtype:2d}: generated {n_norm} normal + {n_edge} edge + {n_sub} subnormal/underflow states",
            flush=True,
        )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--galileo", type=Path)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--per-type", type=int, default=100_000)
    parser.add_argument("--subnormal-per-type", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--types", type=int, nargs="*", default=[1, 5, 8, 9, 12, 13, 14, 15, 17, 18, 19])
    args = parser.parse_args()
    if args.sweep:
        run_sweep(args.output, args.per_type, args.subnormal_per_type, args.seed, args.types)
        return
    meta = verify_cspice_portable(sp, ("log", "cosh", "sinh"))
    meta["build_flags"] += " (-DORACLE_MATH_LOG -DORACLE_MATH_SPK)"
    meta["cspice_archive_sha256"] = ARCHIVE_SHA256
    args.output.mkdir(parents=True, exist_ok=True)
    little = args.output / "segment_types.bsp"
    cases = synthetic(little)
    raw = little.read_bytes()
    for stem, data in [("segment_types", raw), ("segment_types_big", big_endian(raw))]:
        meta[stem + "_sha256"] = hashlib.sha256(data).hexdigest()
        (args.output / (stem + ".bsp.gz")).write_bytes(gzip.compress(data, mtime=0))
    little.unlink()
    header = json.dumps(meta, sort_keys=True)
    rows = [" ".join(map(str, case)) for case in cases]
    (args.output / "segment_types.txt").write_text("\n".join([header, *rows, ""]))
    if args.galileo:
        path = args.output / "galileo_type1.bsp"
        cases = galileo(args.galileo, path)
        meta.update(source=GALILEO_SOURCE, source_sha256=GALILEO_SHA256,
                    source_date="2026-12-20", excerpt_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    redistribution_terms="https://naif.jpl.nasa.gov/naif/rules.html")
        rows = [" ".join(map(str, case)) for case in cases]
        (args.output / "galileo_type1.txt").write_text(
            "\n".join([json.dumps(meta, sort_keys=True), *rows, ""]))


if __name__ == "__main__":
    main()
