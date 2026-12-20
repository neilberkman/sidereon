"""One day of output epochs on both time scales.

TDB epochs every 60 s for one day from 646,315,200 s past J2000 TDB
(2020-06-25 12:00 TDB), and the TT instant of each from the Astronomical
Almanac TDB - TT series solved in 80-digit mpmath, as the committed Orekit
numerical propagation fixture builds its epochs
(crates/sidereon-core/fixtures-generators/orekit_numerical_oracle/epochs.py).

Prints `epoch <TDB bits> <TT seconds> <TT attoseconds> <elapsed TT bits>`.
"""

import struct

from mpmath import __version__, mp

if __version__ != "1.4.1":
    raise RuntimeError("mpmath 1.4.1 is required")

mp.dps = 80

# Astronomical Almanac, section B, TDB - TT in seconds (Julian centuries of TT).
TERMS = [
    ("0.001657", "628.3076", "6.2401"),
    ("0.000022", "575.3385", "4.2970"),
    ("0.000014", "1256.6152", "6.1969"),
    ("0.000005", "606.9777", "4.0212"),
    ("0.000005", "52.9691", "0.4444"),
    ("0.000002", "21.3299", "5.5431"),
]
SERIES = [tuple(map(mp.mpf, term)) for term in TERMS]
START_TDB = 646_315_200
STEP_S = 60
DAY_S = 86_400


def tdb(tt):
    t = tt / 3_155_760_000
    return tt + mp.fsum(
        [amplitude * mp.sin(frequency * t + phase) for amplitude, frequency, phase in SERIES]
        + [mp.mpf("0.000010") * t * mp.sin(mp.mpf("628.3076") * t + mp.mpf("4.2490"))]
    )


def tt_epoch(tdb_seconds):
    target = mp.mpf(tdb_seconds)
    return mp.findroot(lambda tt: tdb(tt) - target, (target - 1, target + 1))


def bits(value):
    return format(struct.unpack("<Q", struct.pack("<d", value))[0], "x")


origin = tt_epoch(START_TDB)
origin_ticks = int(mp.nint(origin * 10**18))
for offset in range(0, DAY_S + 1, STEP_S):
    tdb_seconds = START_TDB + offset
    tt = tt_epoch(tdb_seconds)
    ticks = origin_ticks + int(mp.nint((tt - origin) * 10**18))
    seconds, attoseconds = divmod(ticks, 10**18)
    print("epoch", bits(float(tdb_seconds)), seconds, attoseconds, bits(float(tt - origin)))
