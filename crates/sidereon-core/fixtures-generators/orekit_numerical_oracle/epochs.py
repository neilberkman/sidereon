"""Split TT epochs from the Astronomical Almanac TDB−TT series."""

from mpmath import __version__, mp


if __version__ != "1.4.1":
    raise RuntimeError("mpmath 1.4.1 is required")

mp.dps = 80

# Astronomical Almanac, section B, TDB−TT in seconds (Julian centuries of TT).
# Columns are the amplitude, frequency and phase of each sinusoid.
terms = [
    ("0.001657", "628.3076", "6.2401"),
    ("0.000022", "575.3385", "4.2970"),
    ("0.000014", "1256.6152", "6.1969"),
    ("0.000005", "606.9777", "4.0212"),
    ("0.000005", "52.9691", "0.4444"),
    ("0.000002", "21.3299", "5.5431"),
]
series = [tuple(map(mp.mpf, term)) for term in terms]


def tdb(tt):
    t = tt / 3_155_760_000
    return tt + mp.fsum(
        [amplitude * mp.sin(frequency * t + phase) for amplitude, frequency, phase in series]
        + [mp.mpf("0.000010") * t * mp.sin(mp.mpf("628.3076") * t + mp.mpf("4.2490"))]
    )


def tt_epoch(tdb_seconds):
    target = mp.mpf(tdb_seconds)
    return mp.findroot(lambda tt: tdb(tt) - target, (target - 1, target + 1))


dense = [0, 17.25, 120, 601.75, 1200, 2400, 3600, 5400]
short = [0, 0.003, 0.0078125, 0.015625, 0.5, 1]
millisecond = [0, 0.001, 0.0078125, 0.015625]
for group, start, offsets in [
    ("j2000", 0, dense),
    ("j2", 0, range(0, 5401, 600)),
    ("modern", 646_315_200, dense),
    ("backward", 646_315_200, [-offset for offset in dense]),
    ("short", 646_315_200, short),
    ("short_backward", 646_315_200, [-offset for offset in short]),
    ("millisecond", 646_056_000, millisecond),
    ("millisecond_backward", 646_056_000, [-offset for offset in millisecond]),
    ("slow_short", 646_315_200, [0, 15, 45]),
    ("radial", 646_315_200, [0, 17.25, 120, 600]),
]:
    origin = tt_epoch(start)
    origin_ticks = int(mp.nint(origin * 10**18))
    for offset in offsets:
        tdb_seconds = start + offset
        tt = tt_epoch(tdb_seconds)
        ticks = origin_ticks + int(mp.nint((tt - origin) * 10**18))
        seconds, attoseconds = divmod(ticks, 10**18)
        print(group, tdb_seconds, seconds, attoseconds, float(tt - origin).hex())
